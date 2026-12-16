"""
run_pipeline.py
Chay tron ven pipeline thuc nghiem IE233 Device-Cloud GNN tu buoc 01 den buoc 05.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source_code"

PIPELINE_SCRIPTS = [
    SRC / "01_prepare_data.py",
    SRC / "02_sna_analysis.py",
    SRC / "03_cloud_pyg_models.py",
    SRC / "04_device_tflite.py",
    SRC / "05_evaluate_and_plot.py",
]


def run_step(script_path: Path) -> None:
    print(f"\n{'=' * 72}\n>>> RUNNING: {script_path.relative_to(ROOT)}\n{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run([sys.executable, "-u", str(script_path)], cwd=str(ROOT))
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Script {script_path.name} failed with exit code {res.returncode}")
    print(f"<<< FINISHED {script_path.name} in {dt:.1f}s", flush=True)


def main() -> None:
    t_all = time.perf_counter()
    for sp in PIPELINE_SCRIPTS:
        run_step(sp)
    print(f"\n[PIPELINE DONE] Completed all steps in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
