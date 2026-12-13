# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @austxu
- Branch of the public fork that holds the final code: feature/gemma-step-time

[Public writeup](https://huggingface.co/spaces/austxu/halo-gemma)

## What changed and why

Gemma 4 replaces spaces before its space splitter runs, so ordinary text reaches BPE in one piece.
Workers split only where no vocabulary token can span the cut, reuse token IDs and pack rows in parallel.
The parent writes each group in input order. For LoRA, we adapted the planner to Gemma’s expert layers,
fixed a leak in how our planner retained shared key/value states and accelerated attention.

## Result

**7.065× CPU data processing throughput**, from 2,454.3 to 17,340.0 rows/s. The full command fell from
69.2 to 32.4 seconds. We alternated three runs per version after warm-up on 16 pinned CPUs using FineWeb-Edu
(`f954f04c` vs. `ba37890d`). All four checks passed. A [clean rerun](artifacts/fresh-cpu-equivalence.json)
matched all 22,159 packed rows across eight archived launches.

**Supplemental LoRA tests on one H100.** A [single-launch sweep](artifacts/report-lora-step-time.txt)
at `e33dfe4f` gave 1.6836× throughput across seven shared configurations. Only the revision fit 16,384 and 32,768 tokens.
[Three paired runs](artifacts/raw-text-lora-joint.json) at `a5941524` gave **1.218×** from 128 raw documents
through 25 steps. Batch digests matched. The first pair exceeded the step-two loss tolerance.
The loss checks passed after recalibration using all three baselines.

## How to reproduce

Run on both checkouts in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with 16 CPUs available.

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

[CPU report](artifacts/report-data-processing.txt) · [LoRA sweep helper](gemma_lora_bench.py) · [Joint timing helper](measure_raw_text_lora.py)

## What it builds on

Halo and its pinned dependencies. We credit our opt-meta (Glimmer) entry for the recomputation planner,
fused head loss, LoRA forward pass, rotary kernel, trainable-parameter list, AdamWBF16 and media placement.

## Limits

The LoRA trials do not measure full-weight EP2 or EP8 training. The revision used more GPU memory at
batch one. The [manifest](submission.yaml) lists compatibility guards added after timing. We also removed
the Glimmer-only model patch and gate kernel, neither of which ran on Gemma. The long-context softmax
kernel now warms at load. We have not timed this startup change on GPU.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
