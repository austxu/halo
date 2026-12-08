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
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

The packed raw-text bake of `scripts/before_training/prepare_dataset.py` mapped and filtered row by row. Gemma 4's
tokenizer has no pre-tokenizer, so that path merged every document as one BPE word. Forked workers now encode runs of
rows, through the tokenizer's Rust batch encoder or piecewise through its BPE model where no vocabulary token spans a
cut, close and pack the rows as arrays and write Arrow that the parent streams into the saved file
(`halo/data/pipeline/text_encoding.py`, `bpe_pieces.py`, `forked_tables.py`, `halo/data/preprocessed/tokenization.py`).
The tool also parses `tokenizer.json` once per load. The rows, their ids and the saved data file are the base's, and the
path is chosen by tokenizer type, so other models' tokenizers take it too. The branch also shortens a launch that
prepares raw conversations; no reference row measures that part.

A second part is step time for a single-GPU attention LoRA of the same model. Selective recompute now starts on a model
whose expert layers enable gradient checkpointing themselves (`halo/trainers/sft.py`) and charges each kept layer what
it held itself, measured once per token count, and detaches what a kept layer leaves in Gemma 4's shared key/value
states, which leaked a layer's keys and the masks each step (`halo/models/gradient_checkpointing.py`). A training step's
causal global attention, at a head width no flash kernel takes, and its sliding layers within their window run a new
kernel: the backward rebuilds each chunk of scores with a
tensor-core GEMM and folds the softmax and its gradient in one Triton pass, and from 4,096 positions the forward runs
on GEMMs too (`halo/kernels/causal_attention_backward.py`). The other single-process LoRA step levers are shared with
this team's opt-meta entry and claimed there.

## Result

2454.3 rows/s without the change and 17340.0 rows/s with it, on the reference row
`gemma4-26b-a4b-data-processing-cpu16`: CPU only, 16 map workers on 16 pinned CPUs, the whole pinned FineWeb-Edu
sample cold per launch, 3 interleaved repeats per side after one warm-up launch each, base
`f954f04cc568610049f7ce008da531ad5d620661`. The kit's four checks passed on every repeat.

- whole sample: 2454.3 rows/s to 17340.0 rows/s

Step time, on this entry's own row `gemma4-26b-a4b-sft-lora-1gpu` (no reference row trains Gemma 4 on one GPU), one
H100, two launches per side and point, each length at batch 1 and at the base's largest batch that fits, mean
tokens/s/GPU: 1024x1 2694.6 to 4838.7, 1024x13 9423.2 to 13231.0, 2048x1 4628.9 to 8966.2, 2048x6 9476.0 to 11982.1,
4096x1 7737.0 to 12480.3, 4096x3 8398.6 to 11674.8, 8192x1 6482.8 to 11120.9; geometric mean 1.5723. At 16384x1 and
32768x1 the base runs out of memory and this branch trains at 9283.9 and 6625.1 tokens/s/GPU.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

No GPU. Measured on a Modal CPU container with 16 pinned CPUs; one call takes 3 minutes with a fresh data root.
The step-time row, on one H100: `python competition/gemma_lora_bench.py compare.py measure gemma4-26b-a4b-sft-lora-1gpu --point 2048x1`.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The preparation change shows on the CPU preparation rows only. The step-time part is two launches per side on an own row,
raises batch-1 peak memory from 50.6-65.9 GiB to 53.8-71.8 GiB on the 80 GB card, its 1,024- and 2,048-token batch-1
points are host-bound (an earlier sweep on a faster host read 1.42 overall), and from 4,096 tokens its global attention output is not SDPA's bit for bit. Unigram models, slow tokenizers and a tokenizer class that overrides the call path keep the row map. The
launch-side changes were timed only with a CPU harness that stops before the trainer is built; no train step was run
for that part. A forked worker's failure raises `RuntimeError` with the traceback where the row map raised the
original exception, and the tokenizer's over-length warning is no longer logged for rows over `max_length`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
