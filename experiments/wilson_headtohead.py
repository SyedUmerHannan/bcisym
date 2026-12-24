"""Head-to-head: this project's label-free alignment evaluated INSIDE the authors' pipeline (Wilson et al. 2025, github.com/guyhwilson/nonstationarities).

Everything that defines the task comes from their code and their settings, taken from notebooks/make_T5_optimization_dataset.ipynb:
  session list     get_Sessions(files, min_nblocks=2, block_constraints=getBlockConstraints(...)), pairs = get_SessionPairs(files, max_ndays=inf), no transfer filter (min_r = -inf)
  loading          DataStruct(file, alignScreens=True, causal_filter=2), getTrainTest(train_size=0.5, blocks=<no-head-still blocks>, returnFlattened=True)
  features         threshold crossings, block-wise mean subtraction (train: own block mean; test: previous block's mean)
  target           cursor-to-target vector (targetPos - cursorPos), 2-D
  decoder          LinearRegression(fit_intercept=False) fitted on session A
  scores           Pearson r on flattened outputs and sklearn r2_score on session B's held-out blocks
  baselines        no recalibration, mean recalibration, supervised recalibration (fitted on B's training blocks), recomputed here
The released scores of HMM, Stabilizer, HMM-Stabilizer and ADAN (T5/methods/*/test) are merged in by file name when --wilson-pairs is given, so every method is scored on the same pairs.

Our method uses only session B's unlabeled neural training data. The decoded 2-D output of A's decoder on B is whitened, the reference intent density P is the whitened distribution of A's cursor-to-target vectors,
the rotation/reflection Q maximising the likelihood of the decoded output under P is found (bcisym.estimate_Q_2d), and the decoder output is mapped back with Q and A's covariance.
Variants: global search over O(2); continuity-restricted search (proper rotations within +-22 degrees of the identity, a stabilizer-like prior); whitening only (Q = I); oracle rotation (uses B's labels; ceiling for any rotation-only method).

Run through colab/run_headtohead.py (Python 3.9 environment with the authors' pinned packages), or directly:
  python experiments/wilson_headtohead.py --root <PRITpaper2025> --out <dir> [--wilson-pairs wilson_scores_pairs.csv] [--max-pairs 5]
Self-test of the evaluation core with synthetic arrays (no data needed):  python experiments/wilson_headtohead.py --selftest
"""
import os, sys, glob, json, argparse, re, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from bcisym import estimate_Q_2d, rot_err
from bcisym.align import _cands2
from real_data_protocol import grid_from_samples_2d

SIGMA, TRAIN_SIZE, MIN_NBLOCKS = 2, 0.5, 2          # as in make_T5_optimization_dataset.ipynb
STEP = 2.0                                           # degrees, candidate rotations


def sym_sqrt(C, inv=False):
    w, V = np.linalg.eigh(C); w = np.maximum(w, 1e-12)
    return (V * (w ** (-0.5 if inv else 0.5))) @ V.T


def whiten(Y, ref=None):
    mu = Y.mean(0); C = np.cov(Y.T); return (Y - mu) @ sym_sqrt(C, inv=True), mu, C


def lstsq_nointercept(X, Y):
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def scores(y, p):
    return dict(pearson_r=float(pearsonr(y.flatten(), p.flatten())[0]), R2_score=float(r2_score(y, p)))


def eval_pair(A, B, bw=0.2, n_max=4000, seed=0, continuity_deg=22.0):
    """A, B: dicts with train_x, test_x (blockwise mean-subtracted neural), train_y, test_y (cursor-to-target vectors), train_mean_raw (mean raw TX of A's training blocks), test_x_stale (B's raw test TX minus A's training mean).
    Returns {method: {pearson_r, R2_score}} plus diagnostics."""
    A = {k: np.asarray(v, dtype=np.float64) for k, v in A.items() if k != "date"}; B = {k: np.asarray(v, dtype=np.float64) for k, v in B.items() if k != "date"}   # sessions are cached as float32
    rng = np.random.default_rng(seed)
    dec = lstsq_nointercept(A["train_x"], A["train_y"])                      # LinearRegression(fit_intercept=False)
    pred = lambda X: X @ dec
    out = {}
    out["norecal"] = scores(B["test_y"], pred(B["test_x_stale"]))
    out["meanrecal"] = scores(B["test_y"], pred(B["test_x"]))
    decB = lstsq_nointercept(B["train_x"], B["train_y"])
    out["suprecal"] = scores(B["test_y"], B["test_x"] @ decB)
    # --- label-free alignment: B's unlabeled training neural data only
    yB = pred(B["train_x"]); sel = rng.choice(len(yB), min(n_max, len(yB)), replace=False)
    ZB, muB, _ = whiten(yB); ZB = ZB[sel]
    ZA, muA, CA = whiten(A["train_y"]); SA = sym_sqrt(CA); grid = grid_from_samples_2d(ZA, noise=bw)
    Wb = sym_sqrt(np.cov(yB.T), inv=True)
    Zt = (pred(B["test_x"]) - muB) @ Wb                                       # B's held-out decoded output, whitened with B's training statistics
    back = lambda Z, Q: (Z @ Q) @ SA + muA                                     # data = z Q^T  =>  z = data Q
    Qg, v = estimate_Q_2d(ZB, grid, step_deg=STEP, return_scores=True)
    out["align_global"] = scores(B["test_y"], back(Zt, Qg))
    Qs = _cands2(STEP); ph = np.degrees(np.arctan2(Qs[:, 1, 0], Qs[:, 0, 0])); proper = np.linalg.det(Qs) > 0
    ok = proper & (np.abs((ph + 180) % 360 - 180) <= continuity_deg); kc = np.where(ok)[0][np.argmax(v[ok])]
    out["align_continuity"] = scores(B["test_y"], back(Zt, Qs[kc]))
    out["whiten_only"] = scores(B["test_y"], back(Zt, np.eye(2)))
    ZBy, muBy, _ = whiten(B["train_y"]); Zby_dec = (B["train_x"] @ dec - muB) @ Wb
    U, _, Vt = np.linalg.svd(Zby_dec.T @ ZBy); Qo = U @ Vt                      # oracle: best orthogonal map from decoded to true intent (row form z = data Qo)
    out["oracle_rotation"] = scores(B["test_y"], back(Zt, Qo))
    # --- decoder-scale variants (fair R2): reference density = A's own decoded output on A, whitened; output returned in decoder-output units, so scale and offset match mean recalibration
    yA = A["train_x"] @ dec; ZAd, muAd, CAd = whiten(yA); SAd = sym_sqrt(CAd); gridd = grid_from_samples_2d(ZAd, noise=bw)
    backd = lambda Z, Q: (Z @ Q) @ SAd + muAd
    Qd, vd = estimate_Q_2d(ZB, gridd, step_deg=STEP, return_scores=True)
    out["dec_global"] = scores(B["test_y"], backd(Zt, Qd))
    out["dec_continuity"] = scores(B["test_y"], backd(Zt, Qs[np.where(ok)[0][np.argmax(vd[ok])]]))
    out["dec_whiten_only"] = scores(B["test_y"], backd(Zt, np.eye(2)))
    out["dec_oracle_rotation"] = scores(B["test_y"], backd(Zt, Qo))
    ang = lambda Q: float(np.degrees(np.arctan2(Q[1, 0], Q[0, 0]))) if np.linalg.det(Q) > 0 else float("nan")
    diag = dict(est_angle_deg=ang(Qg), est_is_reflection=int(np.linalg.det(Qg) < 0), oracle_angle_deg=ang(Qo), oracle_is_reflection=int(np.linalg.det(Qo) < 0),
                rot_err_global_vs_oracle=rot_err(Qg, Qo), recovered=int(rot_err(Qg, Qo) < 0.3), dec_recovered=int(rot_err(Qd, Qo) < 0.3), dec_est_is_reflection=int(np.linalg.det(Qd) < 0), n_train_A=len(A["train_y"]), n_train_B=len(B["train_y"]), n_test_B=len(B["test_y"]))
    return out, diag


# ------------------------------------------------------------------ loading through the authors' code
def load_authors_code(repo_work):
    """Make the authors' utils importable exactly as their notebooks do (all util directories on sys.path, cwd = notebooks/ so '../utils/misc_data' resolves)."""
    import importlib
    os.chdir(os.path.join(repo_work, "notebooks"))
    sys.path.insert(0, repo_work)
    for dp, dn, fns in os.walk(os.path.join(repo_work, "utils")):
        dn[:] = [d for d in dn if not d.startswith(".") and d != "__pycache__"]
        if any(f.endswith(".py") for f in fns): sys.path.append(dp)
    ns = {}
    for mod in ("preprocess", "session_utils", "recalibration_utils"):
        m = importlib.import_module(mod); ns.update({k: getattr(m, k) for k in dir(m) if not k.startswith("_")})
    if "get_BlockwiseMeanSubtracted" not in ns:                               # current repository HEAD no longer defines it; identical to subtractMeans(method='blockwise')
        ns["get_BlockwiseMeanSubtracted"] = lambda tr, te, concatenate=True: ns["subtractMeans"](tr, te, method="blockwise", concatenate=concatenate)
    return ns


def session_arrays(ns, file, block_constraints):
    """Per-session arrays exactly as in the authors' dataset notebook (their cell 3, session A or B part)."""
    day = ns["DataStruct"](file, alignScreens=True, causal_filter=SIGMA)
    d = ns["getTrainTest"](day, fields=["TX", "cursorPos", "targetPos"], train_size=TRAIN_SIZE, blocks=block_constraints[file], task=None, returnFlattened=True)
    tr_x, te_x = ns["get_BlockwiseMeanSubtracted"](d["train_TX"], d["test_TX"], concatenate=True)
    # With returnFlattened=True every list entry is one BLOCK (its trials stacked), so trial boundaries come from the unflattened call; same blocks, same order (shuffle is off).
    dt_ = ns["getTrainTest"](day, fields=["targetPos"], train_size=TRAIN_SIZE, blocks=block_constraints[file], task=None, returnFlattened=False)
    lens = {part: np.array([len(tr) for blk in dt_[f"{part}_targetPos"] for tr in blk], dtype=np.int32) for part in ("train", "test")}
    assert lens["train"].sum() == sum(len(b) for b in d["train_targetPos"]) and lens["test"].sum() == sum(len(b) for b in d["test_targetPos"]), "trial lengths do not add up to the block lengths"
    f32 = lambda a: np.asarray(a, dtype=np.float32)          # 73 sessions are cached; float32 keeps this within Colab memory, everything is cast back to float64 when used
    return dict(date=day.date, train_x=f32(tr_x), test_x=f32(te_x), train_y=np.concatenate(d["train_targetPos"]) - np.concatenate(d["train_cursorPos"]),
                test_y=np.concatenate(d["test_targetPos"]) - np.concatenate(d["test_cursorPos"]), train_lens=lens["train"], test_lens=lens["test"], train_mean=np.concatenate(d["train_TX"]).mean(0), test_TX=f32(np.concatenate(d["test_TX"])))


def build_sessions_and_pairs(ns, root):
    file_dir = os.path.join(root, "T5", "raw_data") + "/"
    filelist = glob.glob(file_dir + "historical/*"); filelist.extend(glob.glob(file_dir + "new/*"))
    bc = ns["getBlockConstraints"](file_dir)
    files = ns["get_Sessions"](filelist, MIN_NBLOCKS, block_constraints=bc)
    pairs = ns["get_SessionPairs"](files, max_ndays=np.inf)
    return files, pairs, bc, ("historical" in " ".join(filelist))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-work"); ap.add_argument("--root"); ap.add_argument("--out"); ap.add_argument("--wilson-pairs", default=None)
    ap.add_argument("--max-pairs", type=int, default=None); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-days", type=float, default=None, help="only pairs at most this many days apart (plus the 2021 project pairs if --include-project)"); ap.add_argument("--include-project", action="store_true"); ap.add_argument("--tag", default="", help="suffix for output file names"); a = ap.parse_args()
    if a.selftest: return selftest()
    os.makedirs(a.out, exist_ok=True); ns = load_authors_code(a.repo_work)
    files, pairs, bc, has_hist = build_sessions_and_pairs(ns, a.root)
    print(f"{len(files)} sessions with >= {MIN_NBLOCKS} usable blocks, {len(pairs)} pairs (historical folder present: {has_hist})", flush=True)
    cache, rows, t0 = {}, [], time.time()
    get = lambda f: cache.setdefault(f, session_arrays(ns, f, bc))
    dt = lambda f: re.search(r"(\d{4}\.\d{2}\.\d{2})", os.path.basename(f)).group(1)
    if a.max_days is not None:
        keep = lambda fa, fb: ns["daysBetween"](dt(fa), dt(fb)) <= a.max_days or (a.include_project and dt(fa).startswith("2021") and dt(fb).startswith("2021"))
        pairs = [p for p in pairs if keep(*p)]; print(f"subset: {len(pairs)} pairs", flush=True)
    for i, (fa, fb) in enumerate(pairs):
        if a.max_pairs and i >= a.max_pairs: break
        A, B = get(fa), get(fb); B = dict(B, test_x_stale=B["test_TX"].astype(np.float64) - A["train_mean"])
        res, diag = eval_pair(A, B)
        row = dict(A=A["date"], B=B["date"], days_apart=int(ns["daysBetween"](A["date"], B["date"])), **diag)
        for m, s in res.items():
            for k, v in s.items(): row[f"{m}_{k}"] = v
        rows.append(row)
        if i % 200 == 199:
            import pandas as pd; pd.DataFrame(rows).to_csv(os.path.join(a.out, f"headtohead{a.tag}_pairs_partial.csv"), index=False)
        if i % 100 == 0: print(f"  pair {i + 1}/{len(pairs)}  {A['date']} -> {B['date']}  meanrecal r {row['meanrecal_pearson_r']:.2f}  align_global r {row['align_global_pearson_r']:.2f}  sup r {row['suprecal_pearson_r']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    if a.wilson_pairs and os.path.exists(a.wilson_pairs):
        w = pd.read_csv(a.wilson_pairs); w["A"] = w["dates"].apply(lambda s: eval(s)[0]); w["B"] = w["dates"].apply(lambda s: eval(s)[1])
        keep = ["A", "B"] + [c for c in w.columns if re.search(r"^(HMM|Stabilizer|HMM-Stabilizer|ADAN)_(pearson_r|R2_score)$", c)] + [c for c in ("norecal_pearson_r", "meanrecal_pearson_r", "suprecal_pearson_r", "norecal_R2_score", "meanrecal_R2_score", "suprecal_R2_score") if c in w.columns]
        w = w[keep].rename(columns={c: "released_" + c for c in keep if c not in ("A", "B") and not re.match(r"^(HMM|Stabilizer|HMM-Stabilizer|ADAN)_", c)})
        df = df.merge(w, on=["A", "B"], how="left")
        # reproduction check of the baselines against the released scores
        chk = {m: float(np.nanmedian(np.abs(df[f"{m}_pearson_r"] - df[f"released_{m}_pearson_r"]))) for m in ("norecal", "meanrecal", "suprecal") if f"released_{m}_pearson_r" in df}
        print("\nReproduction check, median |ours - released| Pearson r on the same pairs:", {k: round(v, 3) for k, v in chk.items()})
        json.dump(chk, open(os.path.join(a.out, f"reproduction_check{a.tag}.json"), "w"))
    df.to_csv(os.path.join(a.out, f"headtohead{a.tag}_pairs.csv"), index=False)
    summarize(df, a.out, a.tag)


METHODS = ["norecal", "meanrecal", "whiten_only", "align_global", "align_continuity", "oracle_rotation", "dec_whiten_only", "dec_global", "dec_continuity", "dec_oracle_rotation", "HMM", "Stabilizer", "HMM-Stabilizer", "ADAN"]
def summarize(df, out, tag=""):
    import pandas as pd
    groups = {"all pairs": np.ones(len(df), bool), "<= 30 days": (df.days_apart <= 30).values, "31-90 days": ((df.days_apart > 30) & (df.days_apart <= 90)).values, "> 90 days": (df.days_apart > 90).values, "2021 project": (df.A.str.startswith("2021") & df.B.str.startswith("2021")).values}
    rows = []
    for g, m in groups.items():
        sub = df[m]
        if sub.empty: continue
        for metric in ("pearson_r", "R2_score"):
            for meth in METHODS:
                col = f"{meth}_{metric}"
                if col not in sub: continue
                frac = np.maximum(sub[col] / sub[f"suprecal_{metric}"], 0).replace([np.inf, -np.inf], np.nan).dropna()
                rows.append(dict(group=g, metric=metric, method=meth, n_pairs=len(frac), median_score=round(float(sub[col].median()), 3), median_fraction_of_supervised=round(float(frac.median()), 3),
                                 q25=round(float(frac.quantile(.25)), 3), q75=round(float(frac.quantile(.75)), 3)))
        rows.append(dict(group=g, metric="recovery", method="global alignment within 0.3 of oracle rotation", n_pairs=len(sub), median_score=round(float(sub.recovered.mean()), 3)))
    s = pd.DataFrame(rows); s.to_csv(os.path.join(out, f"headtohead{tag}_summary.csv"), index=False)
    for met in ("pearson_r", "R2_score"):
        print(f"\nFraction of supervised recalibration ({met}, median):")
        print(s[s.metric == met].pivot_table(index="method", columns="group", values="median_fraction_of_supervised").reindex([m for m in METHODS if m in set(s.method)]).round(2).to_string())
    print("\nFraction of pairs where the label-free rotation is within 0.3 of the oracle rotation:\n", s[s.metric == "recovery"][["group", "median_score"]].to_string(index=False))


# ------------------------------------------------------------------ synthetic self-test of eval_pair
def selftest():
    rng = np.random.default_rng(0); N = 96
    def make(W, n=6000):
        ang = rng.choice(np.arange(8) * np.pi / 4 + 0.15 * rng.normal(size=8).clip(-1, 1) * 0, n); r = rng.uniform(100, 400, n)
        y = np.c_[r * np.cos(ang), r * np.sin(ang)]; x = y @ W.T / 100 + rng.normal(0, 0.7, (n, N)); return x - x.mean(0), y
    W0 = rng.normal(size=(N, 2)); th = np.radians(70); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); W1 = W0 @ R
    # skewed design so that the rotation is identifiable
    def draw_design(n, p):
        k = rng.choice(8, n, p=p); a = k * np.pi / 4; r = rng.uniform(100, 400, n); return np.c_[r * np.cos(a), r * np.sin(a)]
    p = np.array([.3, .05, .2, .05, .1, .1, .1, .1]); p /= p.sum()
    def sess(W):
        out = {}
        for part, n in (("train", 6000), ("test", 3000)):
            y = draw_design(n, p); x = y @ W.T / 100 + rng.normal(0, 0.7, (n, N)); out[f"{part}_x"] = x - x.mean(0); out[f"{part}_y"] = y
        out["train_mean_raw"] = np.zeros(N); out["test_x_stale"] = out["test_x"]; return out
    res, diag = eval_pair(sess(W0), sess(W1))
    for k, v in res.items(): print(f"{k:18s} r {v['pearson_r']:.3f}  R2 {v['R2_score']:.3f}")
    print(diag)
    assert res["align_global"]["pearson_r"] > res["meanrecal"]["pearson_r"] + 0.2, "alignment should beat mean recalibration on a pure rotation with an identifiable design"
    assert res["align_global"]["pearson_r"] <= res["suprecal"]["pearson_r"] + 0.02
    print("selftest ok")


if __name__ == "__main__":
    main()
