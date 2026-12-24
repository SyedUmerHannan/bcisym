"""Run the authors' own offline-comparison notebooks (Figure 1, then Figure 3) on the downloaded T5 data and save the executed notebooks and figures.
Steps: copy the repository to a work dir; point DATA_DIR/FIG_DIR in utils/preprocessing/preprocess.py at the data root and a figure dir; install dependencies (version pins stripped, per-package,
failures reported); pip install -e . without dependencies; execute the notebooks with nbconvert (errors allowed so partial results are saved).
Environment: by default a Python 3.9 virtual environment is created with uv and the repository's pinned requirements are installed there (the authors' notebooks use modules removed from newer Python,
e.g. `imp`, and old numpy/scipy/sklearn APIs). With --env current the notebooks run in the current interpreter with a small `imp` shim and unpinned packages (fragile).
Usage: python colab/run_wilson_notebooks.py REPO_DIR DATA_ROOT OUT_DIR [--notebooks NB1 NB2 ...] [--env uv39|current] [--skip-install]"""
import os, sys, re, shutil, subprocess, argparse, glob, json

def patch_preprocess(path, data_root, fig_dir):
    txt = open(path, errors="ignore").read(); seen = {}
    def rep(name, val):
        nonlocal txt
        new, n = re.subn(rf"(?m)^(\s*){name}\s*=.*$", rf"\1{name} = {val!r}", txt, count=1); txt = new; seen[name] = n
    rep("DATA_DIR", data_root.rstrip("/") + "/"); rep("FIG_DIR", fig_dir.rstrip("/") + "/")
    open(path, "w").write(txt); return seen

def install_deps(repo):
    req = os.path.join(repo, "requirements.txt"); failed = []
    if os.path.exists(req):
        for ln in open(req):
            ln = ln.strip()
            if not ln or ln.startswith("#") or re.match(r"(?i)(cupy|nvidia|torch\+|-e |git\+)", ln): continue
            pkg = re.split(r"[=<>~! ;]", ln)[0]
            if pkg.lower() in ("pathtools",): continue
            if pkg.lower() == "sklearn": pkg = "scikit-learn"
            if subprocess.call([sys.executable, "-m", "pip", "install", "-q", pkg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0: failed.append(pkg)
    subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", repo], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.call([sys.executable, "-m", "pip", "install", "-q", "nbconvert", "ipykernel", "nbformat"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return failed


IMP_SHIM = """# compatibility shim for the removed stdlib module `imp`
import sys, importlib, importlib.util
from importlib import reload
def load_source(name, pathname, file=None):
    spec = importlib.util.spec_from_file_location(name, pathname); mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod
def new_module(name):
    import types; return types.ModuleType(name)
"""

def util_dirs(work):
    ds = {work, os.path.join(work, "utils")}
    for dp, dn, fns in os.walk(os.path.join(work, "utils")):
        dn[:] = [d for d in dn if not d.startswith(".") and d != "__pycache__"]
        if any(f.endswith(".py") for f in fns): ds.add(dp)
    return sorted(ds)

def filtered_requirements(work, dst):
    keep = []
    for ln in open(os.path.join(work, "requirements.txt")):
        t = ln.strip()
        if not t or t.startswith("#") or re.match(r"(?i)(cupy|nvidia|-e |git\+)", t): continue
        keep.append("scikit-learn" if re.match(r"(?i)sklearn(\b|[=<>~])", t) else t)
    open(dst, "w").write("\n".join(keep) + "\n"); return keep

KERNEL = "wilson39"

def make_env_uv39(work, out_dir):
    venv = "/content/wil39" if os.path.isdir("/content") else os.path.join(out_dir, "_wil39"); py = os.path.join(venv, "bin", "python"); marker = os.path.join(venv, ".ready")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
    if os.path.exists(marker) and os.path.exists(py):
        print("  reusing the existing Python 3.9 environment", venv); failed = []
    else:
        subprocess.check_call([sys.executable, "-m", "uv", "venv", venv, "--python", "3.9", "--seed", "--clear"])
        req = os.path.join(out_dir, "requirements_filtered.txt"); keep = filtered_requirements(work, req)
        rc = subprocess.call([sys.executable, "-m", "uv", "pip", "install", "--python", py, "-r", req])
        failed = []
        if rc != 0:                                              # fall back to one package at a time, keeping pins
            print("  pinned install failed as a whole; installing package by package ...")
            for t in keep:
                if subprocess.call([sys.executable, "-m", "uv", "pip", "install", "--python", py, t], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0: failed.append(t)
        subprocess.call([sys.executable, "-m", "uv", "pip", "install", "--python", py, "nbconvert", "ipykernel", "notebook", "nbformat"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        open(marker, "w").write("ok")
    subprocess.call([sys.executable, "-m", "uv", "pip", "install", "--python", py, "--no-deps", "-e", work], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chk = subprocess.run([py, "-c", "import sys, imp; print('environment python', sys.version.split()[0], '(imp available)')"], capture_output=True, text=True); print("  ", (chk.stdout + chk.stderr).strip()[:200])
    return py, failed

def setup_current(work):
    import site
    for d in [os.path.join(work, "notebooks")] + site.getsitepackages(): 
        try: open(os.path.join(d, "imp.py"), "w").write(IMP_SHIM)
        except Exception: pass

def run_nb(repo, nb, out_dir, timeout, py=None):
    """Runs the notebook's code cells directly with the chosen interpreter (colab/exec_notebook.py); no Jupyter kernel is needed."""
    nbpath = os.path.join(repo, "notebooks", nb); log = os.path.join(out_dir, nb.replace(".ipynb", ".log"))
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=os.pathsep.join(util_dirs(repo) + [os.environ.get("PYTHONPATH", "")]))
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exec_notebook.py")
    with open(log, "w") as lf: rc = subprocess.call([py or sys.executable, "-u", runner, nbpath, os.path.join(repo, "notebooks")], cwd=os.path.join(repo, "notebooks"), stdout=lf, stderr=subprocess.STDOUT, env=env)
    errs = 0
    for ln in open(log, errors="ignore"):
        if re.match(r"\[cell \d+\] ERROR", ln): errs += 1; print("   ", ln.strip()[:200])
    tail = [l for l in open(log, errors="ignore").read().splitlines() if l.startswith("FINISHED")]
    if tail: print("   ", tail[-1])
    return rc, errs

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("data_root"); ap.add_argument("out"); ap.add_argument("--notebooks", nargs="+", default=["Figure1_NeuralDriftCharacteristics.ipynb", "Fig_3_and_Supp_Figs_3_4.ipynb"])
    ap.add_argument("--timeout", type=int, default=-1); ap.add_argument("--skip-install", action="store_true"); ap.add_argument("--env", default="uv39", choices=["uv39", "current"]); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); work = "/tmp/wilson_code_work" if os.path.isdir("/content") else os.path.join(a.out, "wilson_code_work")
    shutil.rmtree(work, ignore_errors=True); shutil.copytree(a.repo, work, ignore=shutil.ignore_patterns(".ipynb_checkpoints", ".git"))
    fig_dir = os.path.join(a.out, "figures"); os.makedirs(fig_dir, exist_ok=True)
    for sub in ("SNR", "comparisons", "distortion", "comparisons/performance_with_decoder_angle"): os.makedirs(os.path.join(fig_dir, sub), exist_ok=True)   # the notebooks savefig into these without creating them
    print("patched preprocess.py:", patch_preprocess(os.path.join(work, "utils", "preprocessing", "preprocess.py"), a.data_root, fig_dir))
    py = None
    if not a.skip_install:
        if a.env == "uv39":
            print("creating a Python 3.9 environment with uv and installing the pinned requirements (5-10 minutes) ...", flush=True)
            try: py, failed = make_env_uv39(work, a.out); print("pinned packages that failed to install:", failed or "none")
            except Exception as e: print("uv environment failed:", repr(e), "-> falling back to the current interpreter"); py = None
        if py is None:
            print("installing dependencies into the current interpreter (unpinned; fragile) ..."); failed = install_deps(work); setup_current(work); print("packages that failed to install:", failed or "none")
    for nb in a.notebooks:
        print("executing", nb, "...", flush=True); rc, errs = run_nb(work, nb, a.out, a.timeout, py); print(f"   finished rc={rc}, error outputs={errs}")
    print("figures written:", len(glob.glob(os.path.join(fig_dir, '**', '*.*'), recursive=True)), "files in", fig_dir)
