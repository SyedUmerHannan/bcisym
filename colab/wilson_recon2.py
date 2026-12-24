"""Second reconnaissance for a head-to-head comparison: prints (and saves to OUT/wilson_recon2.txt) the FULL source of the authors' stabilizer test script, HMM test script and the loading/scoring
helpers they call, so the label-free alignment of this project can be wrapped as one more 'method' evaluated with their data loading and scoring.
Usage: python colab/wilson_recon2.py REPO_DIR OUT_DIR"""
import os, sys, glob, re
REPO, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); L = []
def out(s=""): print(s); L.append(str(s))
def dump(path, maxlines=450):
    out(f"\n=================== {os.path.relpath(path, REPO)} ===================")
    try:
        lines = open(path, errors="ignore").read().splitlines()
        for i, ln in enumerate(lines[:maxlines], 1): out(f"{i:4d}  {ln}")
        if len(lines) > maxlines: out(f"... ({len(lines) - maxlines} more lines not shown)")
    except Exception as e: out(f"(could not read: {e})")
def find(name): return sorted(glob.glob(os.path.join(REPO, "**", name), recursive=True))
for name in ("testStabilizer.py", "testHMM.py"):
    for p in find(name): dump(p, 400)
for name in ("sweep_utils.py", "recalibration_utils.py", "session_utils.py", "resampling.py"):
    for p in find(name): dump(p, 450)
for p in find("preprocess.py"):
    out(f"\n=================== class/def index of {os.path.relpath(p, REPO)} ===================")
    for i, ln in enumerate(open(p, errors="ignore"), 1):
        if re.match(r"\s*(def|class)\s+\w+", ln) or re.match(r"[A-Z_]+\s*=", ln): out(f"{i:4d}  {ln.rstrip()[:170]}")
open(os.path.join(OUT, "wilson_recon2.txt"), "w").write("\n".join(L)); print("\nsaved", os.path.join(OUT, "wilson_recon2.txt"), f"({len(L)} lines)")
