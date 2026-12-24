"""Third reconnaissance: how the authors BUILD the session-pair data (notebook cells), the DataStruct loader, and getBlockConstraints, so this project's alignment can be evaluated
on exactly their pairs with their splits and scoring. Usage: python colab/wilson_recon3.py REPO_DIR OUT_DIR   (writes OUT_DIR/wilson_recon3.txt)"""
import os, sys, re, glob, json
REPO, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); L = []
def out(s=""): print(s); L.append(str(s))
def nb_dump(path, maxcell=90, maxcells=60):
    out(f"\n=================== all code cells of {os.path.relpath(path, REPO)} ===================")
    try:
        nb = json.load(open(path)); k = 0
        for c in nb["cells"]:
            if c["cell_type"] != "code": continue
            src = "".join(c["source"]).splitlines(); out(f"[cell {k}]"); out("\n".join(src[:maxcell]))
            if len(src) > maxcell: out(f"... ({len(src) - maxcell} more lines)")
            k += 1
            if k >= maxcells: out("... (more cells not shown)"); break
    except Exception as e: out(f"(could not read: {e})")
def grep_def(name, ctx=60):
    for p in sorted(glob.glob(os.path.join(REPO, "**", "*.py"), recursive=True)):
        lines = open(p, errors="ignore").read().splitlines()
        for i, ln in enumerate(lines):
            if re.match(rf"\s*(def|class)\s+{name}\b", ln):
                out(f"\n=================== {name} in {os.path.relpath(p, REPO)} (line {i + 1}) ===================")
                for j in range(i, min(i + ctx, len(lines))): out(f"{j + 1:4d}  {lines[j]}")
for p in sorted(glob.glob(os.path.join(REPO, "notebooks", "make_*.ipynb"))): nb_dump(p)
for nm, ctx in (("DataStruct", 160), ("getBlockConstraints", 50), ("getTrainTest", 70)): grep_def(nm, ctx)
open(os.path.join(OUT, "wilson_recon3.txt"), "w").write("\n".join(L)); print("\nsaved", os.path.join(OUT, "wilson_recon3.txt"), f"({len(L)} lines)")
