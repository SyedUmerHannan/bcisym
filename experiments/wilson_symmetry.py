"""Direction-symmetry check (experiments/symmetry_check.py) of every T5 session, loaded with the authors' code exactly as in wilson_headtohead.py (trial boundaries from session_arrays).
Run through colab/run_headtohead.py REPO ROOT OUT --script symmetry (Python 3.9 environment of the authors), or directly with the authors' repo prepared as in run_headtohead.
Writes symmetry_sessions_t5.csv (one row per session: n trials, TV and p-value per symmetry, 16-bin direction histogram) and symmetry_summary_t5.csv."""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from wilson_headtohead import load_authors_code, session_arrays, build_sessions_and_pairs
from symmetry_check import profile_session, summarize

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-work"); ap.add_argument("--root"); ap.add_argument("--out"); ap.add_argument("--tag", default="_t5"); a, _ = ap.parse_known_args()
    os.makedirs(a.out, exist_ok=True); ns = load_authors_code(a.repo_work); files, pairs, bc, has_hist = build_sessions_and_pairs(ns, a.root); print(f"{len(files)} sessions", flush=True); rows = []
    for i, f in enumerate(files):
        try: S = session_arrays(ns, f, bc)
        except Exception as e: print("skipped", os.path.basename(f), type(e).__name__, e, flush=True); continue
        Y = np.concatenate([S["train_y"], S["test_y"]]); L = np.concatenate([S["train_lens"], S["test_lens"]])
        rows.append(profile_session(S["date"], Y, L, label=os.path.basename(f)))
        if i % 10 == 0: print(f"  {i + 1}/{len(files)} {S['date']} n={rows[-1]['n']} consistent with {rows[-1]['consistent_with']}", flush=True)
    summarize(pd.DataFrame(rows), a.out, a.tag)
