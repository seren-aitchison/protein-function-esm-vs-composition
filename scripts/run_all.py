"""Reproduce every result from the committed embeddings (offline, no ESM needed)."""
import subprocess, sys, time
from pathlib import Path
STEPS=["scripts/01_classify_esm_vs_composition.py","scripts/02_plot_metrics.py"]
root=Path(__file__).resolve().parents[1]
for s in STEPS:
    print(f">>> {s}"); t0=time.time()
    if subprocess.run([sys.executable,s],cwd=root).returncode!=0: raise SystemExit(f"Failed: {s}")
    print(f"    done in {time.time()-t0:.0f}s\n")
print("All results regenerated.")
