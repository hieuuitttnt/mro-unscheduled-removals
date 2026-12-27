"""Repeat every experiment and rebuild REPORT.docx. Works on Windows, macOS and Linux. Run: python run_all.py"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "out"
SPLITS = "0 1 2 3 4 5"
STEPS = [  # (command, file in out/ that keeps the printed result)
    ("eda.py", "eda.txt"),
    ("experiments.py balance", "balance.txt"),
    ("experiments.py features", "features.txt"),
    ("experiments.py models", "models.txt"),
    (f"compare.py run {SPLITS}", None),
    ("compare.py report", "compare.txt"),
    (f"final.py run {SPLITS}", None),
    ("final.py report", "final.txt"),
    ("explain.py", "explain.txt"),
    ("make_report.py", None),
]

OUT.mkdir(exist_ok=True)
for i, (command, target) in enumerate(STEPS, 1):
    print(f"[{i}/{len(STEPS)}] {command}", end=" ", flush=True)
    start = time.time()
    script, *args = command.split()
    done = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / script), *args], cwd=ROOT, stdout=subprocess.PIPE,
                          encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if done.returncode:
        sys.exit(f"failed\n{done.stdout}")
    if target:
        (OUT / target).write_text(done.stdout, encoding="utf-8")
    print(f"done in {time.time() - start:.0f} s")
