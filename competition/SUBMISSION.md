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

## What changed and why

Gemma 4’s tokenizer treats a whole document as one BPE word. Forked workers now encode batches, split
words only where no vocabulary token can span the cut, and stream packed Arrow tables into the output.
The reference kit checks that the resulting rows and batch digests match. The GPU work adds selective
recomputation for Gemma’s expert layers, releases shared key/value states after each step, and speeds up
sliding and global attention. Shared LoRA, rotary-kernel and frozen media-stack placement work is credited to this team’s opt-meta entry.

## Result

**CPU data processing improved 7.065×**, from 2,454.3 to 17,340.0 rows/s on 16 pinned CPUs. The official
FineWeb-Edu row used three interleaved repeats per side after warm-up. All four checks passed.
Median launch-to-exit time fell from 69.2 to 32.4 seconds. The CPU code was measured at `ba37890d`
against `f954f04c`. A later clean run at `edf91796` produced the same 22,159 packed rows as the base and
all eight original launches, including warm-ups. The base needed a retry at 13 GiB after running out of
memory at 11 GiB. See `competition/artifacts/fresh-cpu-equivalence.json` for the hashes and limits.

**Supplementary H100 training measurement.** One launch per side at each of seven configurations
gave a geometric mean of 1.6836× token throughput and 1.4410× faster full 25-step trainer launches.
Data and ordered batch digests matched at all seven points. The candidate also trained at 16,384
and 32,768 tokens, where the base ran out of memory. The artifact reports each point, including
memory use, against the same base at code revision `e33dfe4f`.

**Joint raw-text workload.** At `a5941524`, three H100 pairs measured **1.218×** from preparing 128 FineWeb-Edu
documents through 25 training steps on each side's output. Steps 6–25 processed the same 20,480 tokens at
1.8036× the baseline throughput. Packed data and all batch digests matched. The first pair exceeded the step-2
loss tolerance. With three baselines, the stepwise and mean loss checks passed. The recordings are in
`competition/artifacts/raw-text-lora-joint.json`.

## How to reproduce

Run the CPU command from each checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with 16 CPUs available.

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

For the supplementary comparison, copy `competition/gemma_lora_bench.py`, `competition/gemma_lora_row.yaml`
and `competition/gemma4-26b-a4b-sft-lora-1gpu.yaml` from this branch into the base checkout too. On one H100:

```bash
python competition/gemma_lora_bench.py compare.py measure gemma4-26b-a4b-sft-lora-1gpu --point 2048x1
```

For the joint workload, run from the submission root. Set `MODEL_SNAPSHOT` to the cached Gemma revision named
in `competition/measure_raw_text_lora.py`. Fetch the sample once. Run the helper twice with `CHECKOUT` pointing
to the base and then the candidate, using a new `OUTPUT` directory each time.

```bash
python -c "from pathlib import Path; from scripts.benchmarks.reference.preparation import fetch_sample; fetch_sample(Path('raw.parquet'), rows=128)"
python competition/measure_raw_text_lora.py "$CHECKOUT" "$MODEL_SNAPSHOT" raw.parquet "$OUTPUT"
```

## What it builds on

This entry builds on Halo and its pinned dependencies, including the tokenizer and dataset libraries.

## Limits

The CPU and GPU sweeps predate the guards for transformed datasets and mixed rotary-table batch sizes.
The joint run includes both guards. Its preparation share applies only to that short workload. The timings
predate the final guards for mutable masks, partial gradients, nonstandard tokenizers, conversation transforms,
LoRA hooks and shared media weights. The seven-point sweep used a custom row. Some short runs were host-bound.
At batch size one the candidate used more GPU memory. The largest absolute difference
in final loss was 0.0155 at `4096x1`. Full-weight EP2 and EP8 training remain unmeasured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
