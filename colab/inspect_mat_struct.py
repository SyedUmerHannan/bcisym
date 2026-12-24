"""Inspect the T5 (Wilson et al. 2025) data: print the README 'Data formatting' section, the recursive field layout of the MATLAB `dataset`
struct in a few sessions, and an auto-probe of target layouts across ALL raw_data/historical and raw_data/new sessions.
Output goes to the screen and to <data_dir>/t5_struct_summary.txt (short enough to upload/paste).
Usage: python colab/inspect_mat_struct.py DATA_DIR      (DATA_DIR = .../BCI/data)"""
import os, sys, re, glob
import numpy as np

LINES = []
def out(s=""):
    print(s); LINES.append(s)

def describe(obj, name, depth=0, max_depth=5):
    from scipy.io.matlab import mat_struct
    pad = "  " * depth
    if isinstance(obj, mat_struct):
        out(f"{pad}{name}: struct with fields {list(obj._fieldnames)[:40]}")
        if depth < max_depth:
            for f in obj._fieldnames: describe(getattr(obj, f), f, depth + 1, max_depth)
    elif isinstance(obj, np.ndarray):
        if obj.dtype == object:
            out(f"{pad}{name}: object array shape {obj.shape}")
            if depth < max_depth:
                for i, el in enumerate(obj.ravel()[:2]): describe(el, f"{name}[{i}]", depth + 1, max_depth)
        else:
            extra = ""
            if obj.size and obj.dtype.kind in "iufb":
                u = np.unique(obj[: 200000])
                extra = f" min={np.nanmin(obj):.4g} max={np.nanmax(obj):.4g}" + (f" values={u[:12].tolist()}" if len(u) <= 12 else "")
            elif obj.dtype.kind in "US":
                extra = f" sample={obj.ravel()[:3].tolist()}"
            out(f"{pad}{name}: array {obj.shape} {obj.dtype}{extra}")
    else:
        out(f"{pad}{name}: {type(obj).__name__} {str(obj)[:80]}")

def walk(obj, path=""):
    from scipy.io.matlab import mat_struct
    if isinstance(obj, mat_struct):
        for f in obj._fieldnames: yield from walk(getattr(obj, f), f"{path}.{f}" if path else f)
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        for i, el in enumerate(obj.ravel()[:50]): yield from walk(el, f"{path}[{i}]")
    elif isinstance(obj, np.ndarray):
        yield path, obj

def probe_targets(ds):
    """Report unique 2-D target positions (and count) for any array whose field name contains 'target'."""
    res = []
    for p, a in walk(ds):
        if "target" in p.lower() and a.ndim == 2 and 2 in a.shape and a.dtype.kind in "iuf" and a.size:
            A = a if a.shape[1] == 2 else a.T
            U, c = np.unique(np.round(A[np.isfinite(A).all(1)], 2), axis=0, return_counts=True)
            res.append((p, len(U), U[:10].tolist() if len(U) <= 12 else f"{len(U)} unique positions"))
    return res

def main(data_dir):
    from scipy.io import loadmat
    root = [d for d in glob.glob(os.path.join(data_dir, "**", "T5"), recursive=True)]
    rd = glob.glob(os.path.join(data_dir, "**", "README*.md"), recursive=True)
    for r in rd:
        if "Wilson" in r or "PRIT" in r:
            txt = open(r, errors="ignore").read(); i = txt.lower().find("data formatting")
            out(f"===== {os.path.relpath(r, data_dir)}: 'Data formatting' section ====="); out(txt[i:i + 3500] if i >= 0 else "(no 'Data formatting' heading found)"); break
    if not root: raise SystemExit("no T5 folder found under " + data_dir)
    raw = os.path.join(root[0], "raw_data")
    files = sorted(glob.glob(os.path.join(raw, "new", "*.mat"))) + sorted(glob.glob(os.path.join(raw, "historical", "*.mat")))
    out(f"\n===== {len(files)} session .mat files (new + historical) =====")
    for f in files[:1] + files[-1:]:
        out(f"\n--- layout of {os.path.relpath(f, raw)} ---")
        ds = loadmat(f, squeeze_me=True, struct_as_record=False)
        describe(ds["dataset"] if "dataset" in ds else ds, "dataset")
    out("\n===== target-layout probe per session =====")
    for f in files:
        try:
            ds = loadmat(f, squeeze_me=True, struct_as_record=False); ds = ds["dataset"] if "dataset" in ds else ds
            pr = probe_targets(ds)
            out(f"{os.path.basename(f)}: " + ("; ".join(f"{p}: {n} unique {u if isinstance(u, str) else ''}" for p, n, u in pr[:4]) if pr else "no 2-D 'target' field found"))
        except Exception as e:
            out(f"{os.path.basename(f)}: could not load ({type(e).__name__}: {e})")
    csvs = sorted(glob.glob(os.path.join(raw, "one_month_recal", "*", "Data", "TaskData", "FittsTask", "*.csv")))
    out(f"\n===== Fitts (2022) csv blocks: {len(csvs)} files; first: {os.path.relpath(csvs[0], raw) if csvs else 'none'} =====")
    open(os.path.join(data_dir, "t5_struct_summary.txt"), "w").write("\n".join(LINES)); print(f"\nSaved {os.path.join(data_dir, 't5_struct_summary.txt')}")

if __name__ == "__main__":
    import glob
    main(sys.argv[1])
