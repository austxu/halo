"""Compare the bulk raw-text path with Halo's original row map on two pinned tokenizer snapshots."""

import hashlib
import json
import sys
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: E402
from halo.data.pipeline.text_encoding import (  # noqa: E402
    build_bulk_encoder,
    encode_text_rows,
    supports_bulk_text_encoding,
)
from halo.data.pipeline.text_rows import build_text_row_processor  # noqa: E402

SNAPSHOTS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": "fb3313d27dd71163eb24636a1845883489b542f2",
}
TEXTS = [
    None,
    "",
    "  ",
    "\r\n\t",
    "first line\n\nsecond line",
    "élève",
    "e\u0301le\u0300ve",
    "أهلا 世界",
    "😀👩🏽‍🔬",
    "\x00control\x0b",
    "1.2e-09, ▁ leading",
    "x    y",
    "a" * 301,
    ("证🙂 abc\t" * 123),
    "def f(x):\n    return x**2",
]


def compare(name: str, revision: str) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    texts = [*TEXTS, tokenizer.eos_token, f"before{tokenizer.eos_token}after"]
    data = Dataset.from_dict({"text": texts}).select(range(len(texts) - 1, -1, -1))
    if not supports_bulk_text_encoding(tokenizer, data, "text"):
        raise RuntimeError(f"Bulk encoding unavailable for {name}")
    comparisons = []
    with TemporaryDirectory() as scratch:
        for truncate, append_eos in product([False, True], repeat=2):
            options = {"max_length": 17, "truncate": truncate, "append_eos": append_eos}
            row_map = build_text_row_processor(tokenizer, **options)
            expected = [result for row in data if is_valid_example(result := row_map(row))]
            actual = encode_text_rows(
                data,
                tokenizer,
                text_field="text",
                num_proc=2,
                path_stem=f"{scratch}/rows-{len(comparisons)}",
                **options,
            )
            if actual is None or list(actual) != expected:
                raise ValueError(f"Token rows differ for {name} with {options}")
            digest = hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":")).encode())
            comparisons.append(
                {
                    **options,
                    "output_rows": len(expected),
                    "output_tokens": sum(len(row["input_ids"]) for row in expected),
                    "row_sha256": digest.hexdigest(),
                }
            )
    return {
        "model": name,
        "revision": revision,
        "tokenizer_class": type(tokenizer).__name__,
        "encoder": type(build_bulk_encoder(tokenizer)).__name__,
        "input_rows": len(texts),
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    result = {
        "versions": {p: version(p) for p in ("transformers", "tokenizers", "datasets", "pyarrow")},
        "tokenizers": [compare(name, rev) for name, rev in SNAPSHOTS.items()],
    }
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
