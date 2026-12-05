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

## Result

2454.3 rows/s without the change and 17340.0 rows/s with it, on the reference row
`gemma4-26b-a4b-data-processing-cpu16`: CPU only, 16 map workers on 16 pinned CPUs, the whole pinned FineWeb-Edu
sample cold per launch, 3 interleaved repeats per side after one warm-up launch each, base
`f954f04cc568610049f7ce008da531ad5d620661`. The kit's four checks passed on every repeat.

- whole sample: 2454.3 rows/s to 17340.0 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

No GPU. Measured on a Modal CPU container with 16 pinned CPUs; one call takes 3 minutes with a fresh data root.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

It shows on the CPU preparation rows only: the SFT rows train token rows the kit bakes before the launch, so no step
time changes. Unigram models, slow tokenizers and a tokenizer class that overrides the call path keep the row map. The
launch-side changes were timed only with a CPU harness that stops before the trainer is built; no train step was run
and no GPU was used. A forked worker's failure raises `RuntimeError` with the traceback where the row map raised the
original exception, and the tokenizer's over-length warning is no longer logged for rows over `max_length`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @austxu, 2026-12-02
