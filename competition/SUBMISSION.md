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

Chunking the frozen output head avoids materializing logits for every token at once. A Triton kernel computes
softcapped cross-entropy, accuracy, entropy and the logits gradient. Frozen media layers wait on the host until
the first media row. The trainer spends the freed memory on cached LoRA outputs and on keeping late layers
out of recomputation. Fused LoRA, gate and rotary operations, grouped RMS normalization, a shorter trainable
parameter loop and batched AdamWBF16 updates reduce work per step.

## Result

**1.907× step throughput** (1,689.5 to 3,221.8 tokens/s/GPU) across the five points that fit on both sides.
One H100 ran base `f954f04c` and head `de300d4c` in one job, with three interleaved repeats per side,
25 steps and seed 42. All reference checks passed. Peak memory fell from 78.0 to 74.5 GiB at the largest
batches and rose at batch one, where the planner used spare memory to avoid recomputation.

| Tokens × batch | Base tokens/s | Head tokens/s |
|---|---:|---:|
| 1,024 × 1 | 1,087.5 | 2,232.7 |
| 1,024 × 6 | 1,891.8 | 3,640.1 |
| 2,048 × 1 | 1,790.4 | 3,208.2 |
| 2,048 × 3 | 1,758.5 | 3,594.1 |
| 4,096 × 1 | 2,124.9 | 3,704.3 |

At batch one, 8k and 16k fit on the head alone. Both sides exhausted memory at 32k.

From trainer launch to exit, including initialization and all 25 steps, the geometric mean speedup was 1.20×.
The 4k run fell from 119.0 to 103.8 seconds with cached weights and prepared data.

## How to reproduce

Run on both checkouts in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for the 4k point.
The full sweep is in `competition/artifacts/result.json`. To read it without a GPU, run
`python scripts/benchmarks/reference/compare.py report competition/artifacts` on the submission branch.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Allow 7 minutes for a cold command on one H100. With the model cached, two commands per side from fresh clones
took 514.5 seconds in total, including the initial data build. All four runs processed identical batches.

## What it builds on

This entry builds on Halo and its pinned dependencies. Our Gemma entry reuses the LoRA, rotary and media placement work.

## Limits

Only single-H100 training was measured. The two largest batches show a first-step gradient-norm difference
traced to the norm kernels. Within each measured point, even the farthest-apart base and head repeats
used at most 70.6% of the kit's allowance for mean loss. Host placement uses about 3.5 GiB more host
memory. After the sweep, a rotary fallback for mixed batch shapes matched upstream outputs and gradients on
all four tested layouts. The revised 4k run reached 3,719.4 tokens/s/GPU against a stored base median of 2,157.5.
A subsequent startup check preserves the placement of media stacks that share tensors or span devices.
LoRA layers with customized child calls now use PEFT’s forward. The H100 timings precede both guards.
Unfreezing a parameter after the first step and labels outside the vocabulary differ from base behavior.
The manifest records the gradient comparison, fallback paths, memory limits and untested configurations.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
