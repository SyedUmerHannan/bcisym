"""Reconnaissance of the Wilson et al. (2025) repository and of the precomputed method results, so a baseline runner can be written without guessing.
Prints (and saves to OUT/wilson_recon.txt) function/class signatures of the recalibration modules, the heads of the test scripts, the first code cells of the Figure 1/3 notebooks,
the DATA_DIR/FIG_DIR lines of preprocess.py, and the structure of one precomputed scores_ID_*.npy per method.
Usage: python colab/wilson_recon.py REPO_DIR DATA_ROOT OUT_DIR"""
import os, sys, re, glob, json
import numpy as np
L = []
def out(s=""): print(s); L.append(str(s))
def head(path, n=70):
    out(f"\n----- {os.path.relpath(path, REPO)} (first {n} lines) -----")
    try: out("".join(open(path, errors="ignore").readlines()[:n]).rstrip())
    except Exception as e: out(f"(could not read: {e})")
def sigs(path):
    out(f"\n----- signatures in {os.path.relpath(path, REPO)} -----")
    try:
        for ln in open(path, errors="ignore"):
            if re.match(r"\s*(def|class)\s+\w+", ln): out(ln.rstrip()[:160])
    except Exception as e: out(f"(could not read: {e})")
def nb_cells(path, n=10, maxlines=30):
    out(f"\n----- first {n} code cells of {os.path.relpath(path, REPO)} -----")
    try:
        nb = json.load(open(path)); k = 0
        for c in nb["cells"]:
            if c["cell_type"] != "code": continue
            src = "".join(c["source"]).splitlines(); out(f"[cell {k}]"); out("\n".join(src[:maxlines])); k += 1
            if k >= n: break
    except Exception as e: out(f"(could not read: {e})")
def describe(o, depth=0, maxd=3, name="obj"):
    pad = "  " * depth
    if isinstance(o, dict):
        out(f"{pad}{name}: dict with {len(o)} keys {list(o.keys())[:12]}")
        if depth < maxd:
            for k in list(o.keys())[:6]: describe(o[k], depth + 1, maxd, str(k))
    elif isinstance(o, (list, tuple)):
        out(f"{pad}{name}: {type(o).__name__} of length {len(o)}")
        if depth < maxd and len(o): describe(o[0], depth + 1, maxd, name + "[0]")
    elif isinstance(o, np.ndarray):
        out(f"{pad}{name}: array {o.shape} {o.dtype}" + (f" values {np.round(o.ravel()[:6].astype(float), 4).tolist()}" if o.dtype.kind in "fiu" and o.size else ""))
        if o.dtype == object and depth < maxd and o.size: describe(o.ravel()[0], depth + 1, maxd, name + "[0]")
    else: out(f"{pad}{name}: {type(o).__name__} {str(o)[:80]}")
if __name__ == "__main__":
    REPO, ROOT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True)
    out(f"repo: {REPO}\nT5 data root: {ROOT}")
    for m_ in ("utils/preprocessing/preprocess.py",):
        p = os.path.join(REPO, m_); out("\n----- DATA_DIR / FIG_DIR lines -----")
        for i, ln in enumerate(open(p, errors="ignore")):
            if re.match(r"\s*(DATA_DIR|FIG_DIR)\s*=", ln): out(f"{m_}:{i + 1}: {ln.rstrip()}")
    for m_ in ("utils/recalibration/stabilizer_utils.py", "utils/recalibration/hmm_utils.py", "utils/recalibration/hmm.py", "utils/recalibration/recalibration_utils.py", "utils/preprocessing/session_utils.py"): sigs(os.path.join(REPO, m_))
    for m_ in ("sweep_scripts/testStabilizer.py", "sweep_scripts/testHMM.py", "sweep_scripts/test_HMM-Stabilizer.py"): head(os.path.join(REPO, m_), 60)
    for m_ in ("notebooks/Figure1_NeuralDriftCharacteristics.ipynb", "notebooks/Fig_3_and_Supp_Figs_3_4.ipynb"): nb_cells(os.path.join(REPO, m_))
    out("\n===== precomputed method results (T5/methods) =====")
    for meth in ("Stabilizer", "HMM", "HMM-Stabilizer", "ADAN"):
        fs = sorted(glob.glob(os.path.join(ROOT, "T5", "methods", meth, "**", "scores_ID_*.npy"), recursive=True))[:1]
        out(f"\n[{meth}] {len(glob.glob(os.path.join(ROOT, 'T5', 'methods', meth, '**', 'scores_ID_*.npy'), recursive=True))} score files")
        for f in fs:
            out(os.path.relpath(f, ROOT))
            try: describe(np.load(f, allow_pickle=True), name="scores")
            except Exception as e: out(f"(could not load: {e})")
    open(os.path.join(OUT, "wilson_recon.txt"), "w").write("\n".join(L)); print("\nsaved", os.path.join(OUT, "wilson_recon.txt"))
