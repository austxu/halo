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

[Public writeup](https://huggingface.co/spaces/austxu/halo-glimmer)

## What changed and why

We compute loss in chunks, reserve optimizer memory before training and keep unused media layers on the
host. A planner uses spare GPU memory to cache LoRA outputs and skip repeated work in whole layers.
Fused gate, rotary and LoRA operations, grouped normalization and batched AdamWBF16 updates shorten each step.

## Result

**1.907× step throughput**, from 1,689.5 to 3,221.8 tokens/s/GPU across five shared configurations.
We compared `f954f04c` with `de300d4c` on one H100, alternating three 25-step runs per version at seed 42.
All reference checks passed. Including startup, the geometric mean speedup was **1.20×**.

Peak memory rose at batch one as the planner cached more results. At the largest batches it fell from
78.0 to 74.5 GiB. Only the revision fit 8k and 16k at batch one. Neither fit 32k.
[Full results by configuration](artifacts/report.log)

## How to reproduce

Run on each checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Allow 7 minutes per cold launch.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

For the full sweep, the [Modal runner](modal_glimmer.py) stages weights and data on a Volume and compares
both revisions on one H100. To read the archived report without a GPU, run
`python scripts/benchmarks/reference/compare.py report competition/artifacts` on the submission branch.

## What it builds on

Halo and its pinned dependencies, including Halo’s grouped RMS normalization kernel. Our Gemma entry
reuses the planner, LoRA, rotary, optimizer and media placement work.

## Limits

Grouped normalization changed the first-step gradient norm at both largest batches.
[Gradient comparison](artifacts/gradient-first-step.log) and [full limitations](submission.yaml)
cover the observed differences. The sweep predates guards for mixed rotary tables, shared media weights
and custom LoRA hooks. Only the rotary guard received a follow-up H100 timing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
