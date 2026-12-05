# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @austxu
- Branch of the public fork that holds the final code: work

## What changed and why

Seven new changes and four from the first version of this submission make the one-GPU LoRA SFT of Muse Glimmer 30B
faster with the same batches. Nine sit behind knobs that default on, and `0` restores the base's path. The two changes
to AdamWBF16 have no knob and step the same bits as the base's optimizer.

New here. The frozen head and the cross-entropy run in row chunks on an original Triton kernel that folds the softcap,
the loss, the accuracy and the entropy and writes the logits' gradient in place, so no full-vocabulary plane exists and
backward multiplies nothing (`halo/kernels/head_cross_entropy.py`, `HALO_SFT_FUSED_HEAD_LOSS`). Selective recompute:
the config still sets `gradient_checkpointing: true`, and part of its recompute pass is reimplemented. The first pass
caches each LoRA layer's frozen output and the recompute replays it, and the last layers run unchecked, inside a budget
the run measures on a fully checkpointed step and checks again against every step's peak
(`halo/models/gradient_checkpointing.py`, `halo/models/lora_update.py`, `HALO_SELECTIVE_RECOMPUTE`). The MLP's
`silu(gate) * up` runs on an original Triton kernel, one launch per direction (`halo/kernels/gated_product.py`,
`HALO_MUSE_GLIMMER_GATE_KERNEL`). Under selective recompute the frozen layer stacks of the media towers, 3.4 GiB a
text row never multiplies, wait on the host while the run trains, and the plan spends that memory; the first media row
brings them back (`halo/models/host_weights.py`, `HALO_HOST_MEDIA_TOWERS`). The loop clips and clears gradients over
the trainable parameters, listed once, and enters train mode once, in place of three walks of the module tree per step
(`HALO_SFT_TRAINABLE_PARAMETER_LIST`). Each adapted layer over a frozen base is one autograd node that draws the stock
dropout mask and accumulates the frozen weight's product into the low-rank input gradient, where autograd summed two
planes per layer (`halo/models/lora_update.py`, `HALO_LORA_FUSED_INPUT_GRADIENT`). The rotary position embedding of the
query and the key runs on an original Triton kernel, one launch per direction and bit for bit the eager ops
(`halo/kernels/rotary_embedding.py`, `HALO_MUSE_GLIMMER_ROTARY_KERNEL`).

From the first version. The decoder's sandwich norms and its query and key norm are dispatched to Halo's existing
grouped RMS-norm kernel, which Halo shipped for Qwen3.8-Flash-Next and which this submission reuses and did not write
(`HALO_MUSE_GLIMMER_NORM_KERNELS`). The LoRA update accumulates inside the `lora_B` GEMM (`HALO_LORA_FUSED_UPDATE`).
AdamWBF16 steps many tensors per launch on Hopper and places its moments when it is built.

## Result

1,689.5 to 3,221.8 tokens/s/GPU, the geometric mean over the reference row's points that both sides fit: one H100,
meta-models/Muse-Glimmer-30B, 25 steps, seed 42, 3 interleaved repeats per side, base and head in one job. Every check
of the kit passed on every repeat. Peak memory differs by design: 78.0 to 74.5 GiB at the largest batches, and higher
at batch 1, where the plan spends measured free memory up to a 4% margin of the card.

- seq 1k, batch 1: 1,087.5 to 2,232.7
- seq 1k, largest batch that fits (6): 1,891.8 to 3,640.1
- seq 2k, batch 1: 1,790.4 to 3,208.2
- seq 2k, largest batch that fits (3): 1,758.5 to 3,594.1
- seq 4k, batch 1 (also its largest batch): 2,124.9 to 3,704.3
- seq 8k and 16k, batch 1: fit on the head only, so not counted. 32k fits on neither side on 80 GB

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One GPU, measured on an H100, 7 minutes from an empty scratch root with the model download and the data build.

## What it builds on

Nothing beyond Halo and its pinned dependencies.

## Limits

- Measured on one H100 only. The numbers are the one run of the kit on this head, and the gain moves with the
  container more than with the last change: earlier heads gave 1,656.5 to 3,181.4, 1,922.2 to 3,275.5 and
  1,645.6 to 3,126.9. Losses are equal up to rounding, not bit for bit.
- The step-1 gradient norm at the two largest-batch points differs from the base's while the run's median and the
  losses agree. One step per variant on the 2k batch 3 batch shows the norm kernels alone cause it, in the lower 20
  layers, and that the kernel's gradient sits with upstream's formula in fp64 while upstream's fp32 norms land apart.
  The manifest's notes hold the figures.
- The head loss, selective recompute, the media tower layers on the host and the trainable parameter list run in
  single-process runs only. Selective recompute stands down beside
  `gradient_checkpointing_plan: auto`. Its kept layers overlap in idea with that existing Halo plan. The replayed LoRA
  outputs and the measured budget are what is new.
- Selective recompute restarts the device's peak-memory statistic at each step, and a module that writes in place to a
  LoRA layer's output raises at the replay. The head loss scores a label outside the vocabulary without the stock
  loss's error.
- While the run trains, the parameters sit on two devices and the host holds about 3.5 GiB more. The first media row
  moves the tower layers back with a warning. A parameter unfrozen after the first step is neither clipped nor cleared.
  The one-node adapted layer supports no second derivative.
- What is left: at 4k and the largest batches the GPU is busy 97% to 99% of a profiled step and memory holds only part
  of the frozen outputs, so the rest is recomputed. At 1k batch 1 the GPU is busy about half of a profiled step.
- Not run: any multi-GPU run, a Blackwell card, the 2-GPU test of the fused optimizer and any resume with the reserved
  moments on a GPU.
- Under context parallelism the query and key norm stays on upstream's forward. The fused LoRA update leaves DoRA,
  `lora_bias`, a merged or disabled adapter and a non-Linear base layer on PEFT's forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
