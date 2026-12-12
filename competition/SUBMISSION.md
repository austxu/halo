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

The frozen output head computes cross-entropy in row chunks. Its Triton kernel folds in softcap, accuracy, entropy
and the logits gradient. Selective recompute replays cached LoRA outputs and keeps the last layers within a memory
budget measured during training. Frozen media layers wait on the host until the first media row. Fused LoRA, MLP
gate and rotary operations, Halo's grouped RMS-norm kernel, a shorter trainable-parameter loop and batched AdamWBF16
updates reduce the work per step. The Gemma 4 LoRA entry also uses the same rotary kernel. After measurement,
we added a fallback for cosine and sine tables with different batch shapes. On an H100, all four table-batch
combinations matched upstream outputs and gradients exactly. The revised head ran 4k at 3,719.4 tokens/s/GPU
against the stored base median of 2,157.5, with identical batches.

## Result

1,689.5 to 3,221.8 tokens/s/GPU, the geometric mean over the reference row's points that both sides fit: one H100,
meta-models/Muse-Glimmer-30B, 25 steps, seed 42, 3 interleaved repeats per side, base and head in one job. Every check
of the kit passed on every repeat. Peak memory differs by design: 78.0 to 74.5 GiB at the largest batches, and higher
at batch 1, where the plan spends measured free memory up to a 4% margin of the card.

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

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Allow 7 minutes for a cold command on one H100. With the model cached, two commands per side from fresh clones
took 514.5 seconds in total, including the initial data build. All four runs processed identical batches.

## What it builds on

This entry builds on Halo and its pinned dependencies.

## Limits

Only single-H100 training was measured. The two largest batches show a first-step gradient-norm difference
traced to the norm kernels. Within each measured point, even the farthest-apart base and head repeats
used at most 70.6% of the kit's allowance for mean loss. Host placement uses about 3.5 GiB more host
memory. A subsequent startup check preserves the placement of media stacks that share tensors or span devices.
LoRA layers with customized child calls now use PEFT’s forward. The H100 timings precede both guards.
Unfreezing a parameter after the first step and labels outside the vocabulary differ from base behavior.
The manifest records the gradient comparison, fallback paths, memory limits and untested configurations.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
