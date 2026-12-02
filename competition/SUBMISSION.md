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

Four changes make the one-GPU LoRA SFT of Muse Glimmer 30B faster with the same batches and the same peak memory.
Each decoder layer's four sandwich norms and its query and key norm run on Halo's existing grouped RMS-norm Triton
kernel, one launch forward and one backward, where upstream's forward runs about eight elementwise kernels over fp32
copies (`halo/models/families/muse_glimmer.py`, `HALO_MUSE_GLIMMER_NORM_KERNELS`). PEFT's LoRA `Linear` lets its
`lora_B` GEMM accumulate the scaled update into the base output, which drops a scaled copy and a sum per adapter
(`halo/models/lora_update.py`, `HALO_LORA_FUSED_UPDATE`).

AdamWBF16 steps many tensors per launch on Hopper as it already did on Blackwell. It also takes its moments' memory when it is built, which keeps the largest batches fitting
on a card they fill to within 2 MiB (`halo/optimizers/adamw_bf16.py`). Losses move by rounding only, and there is no
new config key, dependency or kernel.

## Result

1,964.5 to 2,553.9 tokens/s/GPU, the geometric mean over the reference row's points that both sides
fit: one H100, meta-models/Muse-Glimmer-30B, 25 steps, seed 42, 3 interleaved repeats per side, base
and head in one job. Every check of the kit passed on every repeat, and peak memory is the same on both sides.

- seq 1k, batch 1: 1,552.2 to 1,926.9
- seq 1k, largest batch that fits (6): 2,105.7 to 2,716.9
- seq 2k, batch 1: 1,988.2 to 2,747.7
- seq 2k, largest batch that fits (3): 2,027.1 to 2,589.1
- seq 4k, batch 1: 2,221.4 to 2,917.4
- seq 4k, largest batch that fits (1): 2,221.4 to 2,917.4
- seq 8k, 16k and 32k, batch 1: fit on neither side on 80 GB

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One GPU, measured on an H100, 7 minutes from an empty scratch root with the model download and the data build.

## What it builds on

Nothing beyond Halo and its pinned dependencies.

## Limits

- Measured on one H100 only. The 8k, 16k and 32k rows fit on neither side on 80 GB.
- Losses are equal up to rounding, not bit for bit.
- The largest-batch points still fill the card: they fit by where the allocator places the optimizer's moments, not
  by a lower peak.
- Not run: the 2-GPU test of the fused optimizer, any multi-GPU run, and any resume with the reserved moments on a GPU.
- Under context parallelism the query and key norm stays on upstream's forward, and a layer that is not on CUDA when
  the model is finalized is not warmed.
- The fused LoRA update leaves DoRA, `lora_bias`, a merged or disabled adapter and a non-Linear base layer on PEFT's
  forward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
