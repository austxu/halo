"""Runs a reference-kit script over the kit's rows plus this entry's single-GPU Gemma 4 LoRA rows
(``gemma_lora_row.yaml``): ``python competition/gemma_lora_bench.py compare.py measure <row> --point 1024x1``."""

import runpy
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmarks.reference import rows  # noqa: E402

merged = Path(tempfile.mkdtemp()) / rows.ROWS_FILE.name
merged.write_text(
    rows.ROWS_FILE.read_text().rstrip("\n") + "\n" + (Path(__file__).parent / "gemma_lora_row.yaml").read_text()
)
rows.ROWS_FILE = merged
rows.load_rows.__defaults__ = (merged, rows.REPO_ROOT)
script = rows.KIT_DIR / sys.argv[1]
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(str(script), run_name="__main__")
