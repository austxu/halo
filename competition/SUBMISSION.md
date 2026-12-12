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
- Branch of the public fork that holds the final code: `feature/gemma-step-time` (planned)

## What changed and why

Gemma 4’s tokenizer treats a whole document as one BPE word. Forked workers now encode batches, split
words only where no vocabulary token can span the cut, and stream packed Arrow tables into the output.
The reference kit checks that the resulting rows and batch digests match. The GPU work adds selective
recomputation for Gemma’s expert layers, releases shared key/value states after each step, and speeds up
sliding and global attention. Shared LoRA, rotary-kernel and frozen media-stack placement work is credited to this team’s opt-meta entry.

## Result

**CPU data processing** improved from **2,454.3 to 17,340.0 rows/s** on 16 pinned CPUs. The official
FineWeb-Edu row used three interleaved repeats per side after warm-up. All four checks passed.
Median launch-to-exit time fell from 69.2 to 32.4 seconds. The CPU code was measured at `ba37890d`
against `f954f04c`. Eight supplemental encoding checks matched the original row map.

**Supplementary H100 training measurement.** One launch per side at each of seven configurations
gave a geometric mean of 1.6836× token throughput and 1.4410× faster full 25-step trainer launches.
Data and ordered batch digests matched at all seven points. The candidate also trained at 16,384
and 32,768 tokens, where the base ran out of memory. The artifact reports each point, including
memory use, against the same base at code revision `e33dfe4f`.

**Joint raw-text workload.** We prepared 128 FineWeb-Edu documents and trained for 25 steps on each side's output. Three H100 pairs gave a geometric mean of 1.218× for preparation plus training. Preparation alone improved 1.4952× and the full trainer launch improved 1.1183×. Steps 6–25 processed the same 20,480 tokens at 1.8036× the baseline throughput. The packed data and all batch digests matched. The first pair exceeded the step-2 loss tolerance. With three baselines, the kit's stepwise and mean loss checks passed. The raw recordings are in `competition/artifacts/raw-text-lora-joint.json`.

## How to reproduce

Run the CPU command from each checkout in the Halo 1.3.0 image:

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

For the supplementary comparison, copy `competition/gemma_lora_bench.py`, `competition/gemma_lora_row.yaml`
and `competition/gemma4-26b-a4b-sft-lora-1gpu.yaml` from this branch into the base checkout too. On one H100:

```bash
python competition/gemma_lora_bench.py compare.py measure gemma4-26b-a4b-sft-lora-1gpu --point 2048x1
```

For the joint workload, fetch the pinned 128-row sample and run the same helper on the base and head, each in a fresh output directory. Use a locally cached snapshot at the pinned Gemma revision. The helper verifies the ordered text digest across parquet writers.

```bash
python -c "from pathlib import Path; from scripts.benchmarks.reference.preparation import fetch_sample; fetch_sample(Path('raw.parquet'), rows=128)"
python competition/measure_raw_text_lora.py "$CHECKOUT" "$MODEL_SNAPSHOT" raw.parquet "$OUTPUT"
```

## What it builds on

This entry builds on Halo and its pinned dependencies, including the tokenizer and dataset libraries.

## Limits

The original CPU and GPU sweeps predate the guards for transformed datasets and mixed rotary-table batch sizes. The joint workload includes both guards. Its preparation share applies to this short workload. These timings predate the final guards for mutable attention masks, partial gradients, nonstandard tokenizers, transformed conversations, LoRA child hooks and shared media weights. The earlier seven-point H100 sweep used this entry’s custom row and has one observation per side at each point. Some short runs
are host-bound. At batch size one the candidate used more GPU memory. The largest absolute difference
in final loss was 0.0155 at `4096x1`. Full-weight EP2 and EP8 training remain unmeasured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
