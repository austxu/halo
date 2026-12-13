"""Public version of the Glimmer sweep runner. Run `modal run competition/modal_glimmer.py` from the work branch.

This launches a paid CPU preparation job and a full three-repeat H100 sweep. The original private bundle is
replaced by the timed commit from the public fork. The judge's single-point command needs no Modal account.
"""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import modal

BASE = "f954f04cc568610049f7ce008da531ad5d620661"
HEAD = "de300d4c4d6df206b8fba8fbea645ec37d506cfd"
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ROW = "muse-glimmer-30b-sft-lora-1gpu"
KIT = "scripts/benchmarks/reference/compare.py"
CACHE = Path("/mnt/glimmer")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
image = image.env({"HALO_IN_CONTAINER": "1", "PYTHONDONTWRITEBYTECODE": "1"})
volume = modal.Volume.from_name("glimmer-reference", create_if_missing=True, version=2)
app = modal.App("glimmer-reference", image=image, volumes={str(CACHE): volume})


@app.function(cpu=8, memory=32768, timeout=10800, image=image.env({"HF_HOME": str(CACHE / "hf")}))
def prepare():
    """Stage the public weights, base-built data and measured Git history before allocating a GPU."""
    with TemporaryDirectory() as tmp:
        tree = Path(tmp) / "halo"
        clone = ["git", "clone", "-b", "work", "--single-branch", "https://github.com/austxu/halo.git", tree]
        subprocess.run(clone, check=True)
        subprocess.run(["git", "checkout", "--detach", HEAD], cwd=tree, check=True)
        subprocess.run(["git", "bundle", "create", CACHE / "measured.bundle", "HEAD"], cwd=tree, check=True)
        subprocess.run(["git", "checkout", "--detach", BASE], cwd=tree, check=True)
        subprocess.run(["hf", "download", MODEL, "--revision", REVISION], check=True)
        subprocess.run(["python", KIT, "data", ROW, "--root", CACHE / "reference"], cwd=tree, check=True)
    volume.commit()


@app.function(gpu="H100!", cpu=8, memory=98304, ephemeral_disk=512 * 1024, timeout=36000)
def sweep():
    """Run the unchanged kit on local disk. Each invocation starts with fresh result directories."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        tree = root / "halo"
        volume.reload()
        subprocess.run(["git", "clone", CACHE / "measured.bundle", tree], check=True)
        subprocess.run(["git", "checkout", "--detach", HEAD], cwd=tree, check=True)
        shutil.copytree(CACHE / "hf/hub", root / "hf/hub", symlinks=True)
        scratch = shutil.copytree(CACHE / "reference", root / "reference")
        out = scratch / "results" / ROW
        command = ["env", f"HF_HOME={root}/hf", "HF_HUB_OFFLINE=1", "python", KIT]
        args = ["run", ROW, "--base", BASE, "--root", scratch, "--repeats", "3"]
        subprocess.run([*command, *args], cwd=tree, check=True)
        subprocess.run([*command, "report", out], cwd=tree, check=True)
        return (out / "result.json").read_bytes()


@app.local_entrypoint()
def main():
    result = Path(mkdtemp(prefix="glimmer-results-")) / "result.json"
    prepare.remote()
    result.write_bytes(sweep.remote())
    sys.stdout.write(f"Saved {result}\n")
