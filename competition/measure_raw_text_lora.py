"""Time raw FineWeb preparation and a 25-step Gemma LoRA run on its output in a selected Halo checkout.

Requires a local pinned model snapshot, a fresh output directory, and the organizer's `preparation.fetch_sample`
prefix (128 rows). Run once on each revision. Use a new container with reversed order for a second pair.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

MODEL_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def measure(tree: Path, model: Path, raw: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for shard in sorted(model.glob("*.safetensors")):
        subprocess.run(["cat", str(shard)], stdout=subprocess.DEVNULL, check=True)
    packed = output / "prepared"
    environment = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_CACHE": str(output / "datasets"),
        "PYTHONPATH": str(tree),
        "HALO_IN_CONTAINER": "1",
        "HALO_DATASET_NUM_PROC": "8",
        "REF_OUT": str(output / "recording.json"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRITON_CACHE_DIR": str(output / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(output / "inductor"),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    prepare = {
        "input": str(raw),
        "output": str(packed),
        "model_name_or_path": str(model),
        "mode": "text",
        "text_field": "text",
        "append_eos": True,
        "pack_sequences": True,
        "packing_strategy": "bfd",
        "max_length": 1024,
        "tokenizer_backend": "hf",
        "test_size": 0,
    }
    train = yaml.safe_load(Path(__file__).with_name("gemma4-26b-a4b-sft-lora-1gpu.yaml").read_text())
    del train["assistant_message_template"]
    train.update(
        model_name_or_path=str(model),
        dataset=str(packed),
        max_length=1024,
        per_device_train_batch_size=1,
        max_steps=25,
        output_dir=str(output / "out"),
        train_on_completions_only=False,
    )
    phases = [
        ("prepare", prepare, ["scripts/before_training/prepare_dataset.py"]),
        ("train", train, ["scripts/benchmarks/reference/recording.py", "scripts/training/sft.py"]),
    ]
    elapsed = {}
    for name, config, scripts in phases:
        path = output / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config))
        with (output / f"{name}.log").open("w") as log:
            start = time.monotonic()
            subprocess.run(
                [sys.executable, *scripts, str(path)],
                cwd=tree,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
            elapsed[name] = time.monotonic() - start
    (output / "wall_seconds.json").write_text(json.dumps(elapsed, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree", "model", "raw", "output"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    if args.model.name != MODEL_REV:
        parser.error(f"expected the cached Gemma 4 snapshot at {MODEL_REV}")
    # Writers can produce different parquet bytes from the same rows. Verify the texts in training order.
    import pyarrow.parquet as pq

    texts = pq.read_table(args.raw, columns=["text"]).column("text").to_pylist()
    digest = hashlib.sha256()
    for text in texts:
        data = text.encode("utf-8")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    if len(texts) != 128 or digest.hexdigest() != "feb2c2f9d44a9595e358699d09a5d75409a96c398914c61faa3d797368f32b87":
        parser.error("input differs from the measured 128-row sample")
    measure(args.tree, args.model, args.raw, args.output)
