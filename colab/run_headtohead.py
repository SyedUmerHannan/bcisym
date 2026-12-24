"""Run experiments/wilson_headtohead.py inside the authors' Python 3.9 environment (the one built by run_wilson_notebooks.py; reused if it already exists).
Usage: python colab/run_headtohead.py REPO_DIR DATA_ROOT OUT_DIR [--wilson-pairs OUT_DIR/wilson_scores_pairs.csv] [--max-pairs N]
Writes headtohead_pairs.csv, headtohead_summary.csv, reproduction_check.json and headtohead.log into OUT_DIR."""
import os, sys, shutil, subprocess, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_wilson_notebooks import patch_preprocess, make_env_uv39, util_dirs

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("data_root"); ap.add_argument("out"); ap.add_argument("--wilson-pairs", default=None); ap.add_argument("--max-pairs", type=int, default=None); ap.add_argument("--max-days", type=float, default=None); ap.add_argument("--include-project", action="store_true"); ap.add_argument("--tag", default=""); ap.add_argument("--script", default="headtohead", choices=["headtohead", "latent", "symmetry"]); ap.add_argument("--ks", type=int, nargs="+", default=None); ap.add_argument("--temporal", action="store_true"); ap.add_argument("--orient-only", dest="orient_only", action="store_true"); ap.add_argument("--design", default="none"); ap.add_argument("--trial-level", dest="trial_level", action="store_true"); ap.add_argument("--no-density", dest="no_density", action="store_true"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); work = "/tmp/wilson_code_work" if os.path.isdir("/content") else os.path.join(a.out, "wilson_code_work")
    shutil.rmtree(work, ignore_errors=True); shutil.copytree(a.repo, work, ignore=shutil.ignore_patterns(".ipynb_checkpoints", ".git"))
    print("patched preprocess.py:", patch_preprocess(os.path.join(work, "utils", "preprocessing", "preprocess.py"), a.data_root, os.path.join(a.out, "figures")))
    py, failed = make_env_uv39(work, a.out); print("pinned packages that failed to install:", failed or "none", flush=True)
    here = os.path.dirname(os.path.abspath(__file__)); proj = os.path.join(here, ".."); script = os.path.join(proj, "experiments", {"headtohead": "wilson_headtohead.py", "latent": "wilson_latent_alignment.py", "symmetry": "wilson_symmetry.py"}[a.script])
    cmd = [py, "-u", script, "--repo-work", work, "--root", a.data_root, "--out", a.out] + (["--wilson-pairs", a.wilson_pairs] if a.wilson_pairs else []) + (["--max-pairs", str(a.max_pairs)] if a.max_pairs else []) + (["--max-days", str(a.max_days)] if a.max_days is not None else []) + (["--include-project"] if a.include_project else []) + (["--tag", a.tag] if a.tag else []) + (["--ks"] + [str(k) for k in a.ks] if a.ks else []) + (["--temporal"] if a.temporal and a.script == "latent" else []) + (["--orient-only"] if a.orient_only and a.script == "latent" else []) + (["--design", a.design] if a.design != "none" and a.script == "latent" else []) + (["--trial-level"] if a.trial_level and a.script == "latent" else []) + (["--no-density"] if a.no_density and a.script == "latent" else [])
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=os.pathsep.join(util_dirs(work) + [os.path.join(proj, "src")]))
    # our code needs only numpy/scipy/scikit-learn/pandas, which the authors' environment provides; pandas is added if missing
    subprocess.call([sys.executable, "-m", "uv", "pip", "install", "--python", py, "pandas", "scipy", "scikit-learn"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(os.path.join(a.out, f"headtohead{a.tag}.log"), "w") as lf:
        p = subprocess.Popen(cmd, cwd=os.path.join(work, "notebooks"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        for line in p.stdout: print(line, end=""); lf.write(line)
        rc = p.wait()
    print("finished rc =", rc)
