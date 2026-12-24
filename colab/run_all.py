"""Orchestrator: run tests/experiments in a fast local work dir, sync everything to the Drive folder after every step, optionally download datasets.
Usage (inside the package root):  python colab/run_all.py --base /content/drive/MyDrive/Research/Physics/BCI --mode quick --download both
  --mode  none | quick | full      (quick: tests + tables/figures from shipped results, ~2 min; full: re-run every experiment, roughly 30-60 min on Colab)
  --download none | wilson | nomad | both"""
import argparse, os, sys, shutil, subprocess, time, datetime, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUICK = [("tests", "tests/test_theorem.py"), ("e6_theoremB", "experiments/e6_theoremB.py"), ("analyze", "experiments/analyze.py"), ("make_tables", "experiments/make_tables.py")]
FULL = [("tests", "tests/test_theorem.py"), ("e1_tradeoff", "experiments/e1_tradeoff.py"), ("e2_layouts", "experiments/e2_layouts.py"),
        ("e3_sessions", "experiments/e3_sessions.py"), ("e4_3d", "experiments/e4_3d.py"), ("e6_theoremB", "experiments/e6_theoremB.py"),
        ("e5_mismatch", "experiments/e5_mismatch.py"), ("e5c_diagnose", "experiments/e5c_diagnose.py"), ("e5d_affine", "experiments/e5d_affine.py"),
        ("e5b_weightfree", "experiments/e5b_weightfree.py"), ("e7_letters", "experiments/e7_letters.py"), ("e8_optimize", "experiments/e8_optimize.py"),
        ("e8b_validate", "experiments/e8b_validate.py"), ("analyze", "experiments/analyze.py"), ("make_tables", "experiments/make_tables.py")]
SYNC_DIRS = ["src", "experiments", "tests", "colab", "results", "logs"]
SYNC_FILES = ["README.md", "requirements.txt"]


def sync(work, base):
    if os.path.abspath(work) == os.path.abspath(base): return
    for d in SYNC_DIRS:
        if os.path.isdir(os.path.join(work, d)):
            shutil.copytree(os.path.join(work, d), os.path.join(base, d), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    for f in SYNC_FILES:
        if os.path.exists(os.path.join(work, f)): shutil.copy2(os.path.join(work, f), os.path.join(base, f))


def run_step(name, script, work, base):
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    log = os.path.join(work, "logs", f"{name}.log"); t0 = time.time()
    print(f"[{datetime.datetime.now():%H:%M:%S}] {name} ...", flush=True)
    with open(log, "w") as lf:
        rc = subprocess.call([sys.executable, script], cwd=work, stdout=lf, stderr=subprocess.STDOUT)
    print(f"    {'ok' if rc == 0 else 'FAILED (rc=%d)' % rc} in {time.time() - t0:.0f}s  (log: logs/{name}.log)", flush=True)
    sync(work, base)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/content/drive/MyDrive/Research/Physics/BCI")
    ap.add_argument("--work", default=ROOT)
    ap.add_argument("--mode", default="quick", choices=["none", "quick", "full"])
    ap.add_argument("--download", default="none", choices=["none", "wilson", "nomad", "both"])
    a = ap.parse_args()
    os.makedirs(a.base, exist_ok=True); work = a.work
    data_dir = os.path.join(a.base, "data"); os.makedirs(data_dir, exist_ok=True)
    sync(work, a.base)
    summary = dict(started=str(datetime.datetime.now()), mode=a.mode, download=a.download, steps={})
    if a.download != "none":                                   # data first: large, resumable, goes straight to Drive
        print("== downloading datasets into", data_dir, flush=True)
        rc = subprocess.call([sys.executable, "-u", os.path.join(work, "colab", "get_data.py"), data_dir, a.download])
        subprocess.call([sys.executable, os.path.join(work, "colab", "inspect_data.py"), data_dir])
        summary["download_rc"] = rc
    steps = {"none": [], "quick": QUICK, "full": FULL}[a.mode]
    for name, script in steps:
        summary["steps"][name] = run_step(name, script, work, a.base)
    summary["finished"] = str(datetime.datetime.now())
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    json.dump(summary, open(os.path.join(work, "logs", "run_summary.json"), "w"), indent=2); sync(work, a.base)
    bad = [k for k, v in summary["steps"].items() if v != 0]
    print("\nAll outputs are in:", a.base)
    print("Failed steps:", bad if bad else "none")
    if a.download != "none": print("Dataset download:", "ok" if summary.get("download_rc") == 0 else "FAILED or partial; see data/*/download_status.json for the manual download page")
    print("Next: open", os.path.join(a.base, "results"), "; real-data manifest:", os.path.join(data_dir, "manifest.json"))


if __name__ == "__main__":
    main()
