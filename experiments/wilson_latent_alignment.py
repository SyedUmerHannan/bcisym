"""Label-free alignment of the INTENT PLANE inside a k-dimensional whitened latent, scored in the authors' pipeline (Wilson et al. 2025).

Motivation (paper, Section 5): the two-dimensional decoded output is a rank-deficient projection, and global alignment there fails, but in session-specific whitened latents of k >= 4 dimensions
the best (supervised) orthogonal map recovers ~92% of the within-session ceiling. Here the designed-statistics idea is applied inside that latent without labels on the later session.

Per pair (A = reference, B = later; the authors' pairs, split, preprocessing and scores, as in wilson_headtohead.py):
  1. own latent: top-k principal components of each session's own (unlabeled) training data, whitened.
  2. reference readout: ridge map W_A (k x 2) from A's latent to the cursor-to-target vector; W_A = C_A G with C_A (k x 2) orthonormal (A's intent plane) and G (2 x 2).
  3. reference density P = density of A's latent projected on its intent plane, z_A C_A (identity covariance by construction).
  4. label-free estimate of B's intent plane: C_B (k x 2, orthonormal columns) maximizing sum log P(z_B C_B) over B's unlabeled training data, by coordinate ascent with Givens rotations from random starts (projection pursuit against the designed density).
  5. prediction on B's held-out blocks: z_B C_B G.
Variants: own-latent global search (above); the same plane with its in-plane orientation fitted on B's labels ("planeorient", separates the two identification stages); shared-latent continuity search (A's components applied to B, B whitened in that subspace, search started at C_A and limited to small rotations, a stabilizer-like prior);
shared latent without any map; oracle orthogonal map in each latent (Procrustes fitted on B's labels; ceiling for orthogonal-drift models).
Diagnostics: principal-angle cosines and the distance between the estimated and the oracle plane.

Run through colab/run_headtohead.py --script latent (Python 3.9 environment), or: python experiments/wilson_latent_alignment.py --root R --out O --repo-work W [--wilson-pairs csv] [--max-days 90 --include-project] [--ks 4 6]
Self-test with synthetic latents (no data needed): python experiments/wilson_latent_alignment.py --selftest
"""
import os, sys, re, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
import numpy as np
from scipy.ndimage import map_coordinates
from real_data_protocol import grid_from_samples_2d
from bcisym.align import _cands2
from wilson_headtohead import scores, sym_sqrt, load_authors_code, session_arrays, build_sessions_and_pairs


def pca_white(X, k, ref=None):
    """Top-k principal components of X (rows = samples, already mean-subtracted blockwise) with whitening. Returns projector P (d x k) such that z = X @ P has identity covariance on X."""
    C = np.cov(X.T); w, V = np.linalg.eigh(C); o = np.argsort(w)[::-1][:k]
    return V[:, o] / np.sqrt(np.maximum(w[o], 1e-12))


def fit_plane(Z, grid, rng, k, n_starts=8, sweeps=(60, 25, 10), n_theta=21, n_sub=1200, C0=None):
    """Maximise mean log P(Z C) over C in the Stiefel manifold V_2(R^k) by coordinate ascent with Givens rotations.
    C0 given -> a single start at C0 (angles limited to sweeps, in degrees); otherwise n_starts random orthonormal starts with the sweep schedule."""
    n = len(Z); Zs = Z[rng.choice(n, min(n_sub, n), replace=False)]
    L, dx, logp = grid["L"], grid["dx"], grid["logp"]
    ev = lambda P: map_coordinates(logp, [(P[..., 0] + L) / dx, (P[..., 1] + L) / dx], order=1, mode="nearest").mean(-1)
    starts = [C0] if C0 is not None else [np.linalg.qr(rng.normal(size=(k, 2)))[0] for _ in range(n_starts)]
    best, bestf = None, -np.inf
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    Qs = _cands2(4.0)
    def inplane(C, P):                                                                     # best O(2) change of coordinates inside the current plane (resolves orientation exactly)
        Pq = np.einsum("nj,kji->kni", P, Qs); v = ev(Pq); q = Qs[int(np.argmax(v))]
        return C @ q, P @ q
    for C in starts:
        C = C.copy(); P = Zs @ C
        if C0 is None: C, P = inplane(C, P)
        for amp in sweeps:
            th = np.radians(np.linspace(-amp, amp, n_theta)); c, s = np.cos(th), np.sin(th)
            for i, j in pairs:
                ri, rj = C[i].copy(), C[j].copy()
                nri = c[:, None] * ri - s[:, None] * rj; nrj = s[:, None] * ri + c[:, None] * rj          # T x 2
                Pn = P[None] + Zs[None, :, i, None] * (nri - ri)[:, None, :] + Zs[None, :, j, None] * (nrj - rj)[:, None, :]  # T x n x 2
                f = ev(Pn); t = int(np.argmax(f))
                if f[t] > ev(P[None])[0] + 1e-12:
                    C[i], C[j] = nri[t], nrj[t]; P = Pn[t]
            if C0 is None: C, P = inplane(C, P)
        f = ev(P[None])[0]
        if f > bestf: best, bestf = C.copy(), f
    return best, bestf


def plane_diag(Ce, Co):
    sv = np.linalg.svd(Ce.T @ Co, compute_uv=False)
    return float(sv.min()), float(sv.mean()), float(np.linalg.norm(Ce - Co))


def eval_pair_latent(A, B, ks=(4, 6), seed=0, bw=0.2, cont_deg=25.0, n_starts=8):
    A = {kk: np.asarray(v, dtype=np.float64) for kk, v in A.items() if kk != "date"}; B = {kk: np.asarray(v, dtype=np.float64) for kk, v in B.items() if kk != "date"}
    rng = np.random.default_rng(seed); out, diag = {}, {}
    for k in ks:
        PA = pca_white(A["train_x"], k); zA = A["train_x"] @ PA
        WA = np.linalg.lstsq(zA, A["train_y"], rcond=None)[0]                                   # k x 2
        CA, G = np.linalg.qr(WA); sg = np.sign(np.diag(G)); sg[sg == 0] = 1; CA, G = CA * sg, G * sg[:, None]
        grid = grid_from_samples_2d(zA @ CA, noise=bw)
        yB, yBt = B["train_y"], B["test_y"]
        # ---- own latent
        PB = pca_white(B["train_x"], k); zB, zBt = B["train_x"] @ PB, B["test_x"] @ PB
        Rm = np.linalg.svd(zB.T @ (yB @ np.linalg.pinv(WA)))                                    # Procrustes with the labeled target pushed into the latent
        Ro = Rm[0] @ Rm[2]; Co = Ro @ CA                                                         # oracle plane of B in own latent
        Ce, fe = fit_plane(zB, grid, rng, k, n_starts=n_starts)
        U, _, Vt = np.linalg.svd((zB @ Ce).T @ (yB @ np.linalg.inv(G))); Qp = U @ Vt                  # estimated plane, orientation inside it fitted with labels (separates plane recovery from orientation recovery)
        out[f"own{k}_planeorient"] = scores(yBt, zBt @ Ce @ Qp @ G)
        out[f"own{k}_global"] = scores(yBt, zBt @ Ce @ G); out[f"own{k}_oracle"] = scores(yBt, zBt @ Co @ G)
        dg = plane_diag(Ce, Co); diag[f"own{k}_planecos_min"], diag[f"own{k}_planecos_mean"], diag[f"own{k}_planedist"] = dg
        diag[f"own{k}_recovered"] = int(dg[2] < 0.6)
        # ---- shared latent: A's components applied to B, whitened in that subspace by B's own covariance
        XB, XBt = B["train_x"] @ PA, B["test_x"] @ PA; Wh = sym_sqrt(np.cov(XB.T), inv=True); zB2, zBt2 = XB @ Wh, XBt @ Wh
        out[f"shared{k}_nomap"] = scores(yBt, zBt2 @ CA @ G)
        Cc, _ = fit_plane(zB2, grid, rng, k, sweeps=(cont_deg, cont_deg / 2, cont_deg / 4), C0=CA)
        out[f"shared{k}_continuity"] = scores(yBt, zBt2 @ Cc @ G)
        Rm2 = np.linalg.svd(zB2.T @ (yB @ np.linalg.pinv(WA))); out[f"shared{k}_oracle"] = scores(yBt, zBt2 @ (Rm2[0] @ Rm2[2]) @ WA)
        diag[f"shared{k}_cont_moved"] = float(np.linalg.norm(Cc - CA))
    return out, diag


DESIGNS = {"irregular5": (0, 1, 2, 5, 7), "uniform8": tuple(range(8))}                  # direction indices in units of 45 degrees; irregular5 has no rotational or reflection symmetry (gaps 1,1,3,2,1)


def emulate_design(S, dirs, seed, n=6000, qmin=0.25, min_per_dir=30):
    """Resamples the bins of a session so that the cursor-to-target direction takes only the listed directions, equally often (train and test separately; bins whose cursor-to-target distance is in the lowest quarter are dropped
    because their direction is ill-defined). The designs are emulated by resampling, as in the semi-real test of the paper; temporal order is destroyed, so only criteria that do not use time can be run. Returns None when a direction has too few bins."""
    rng = np.random.default_rng(seed); out = {"date": S["date"]}
    for part in ("train", "test"):
        y = np.asarray(S[f"{part}_y"], dtype=np.float64); r = np.hypot(y[:, 0], y[:, 1]); d = np.round(np.arctan2(y[:, 1], y[:, 0]) / (np.pi / 4)).astype(int) % 8; ok = r >= np.quantile(r, qmin); idx = []
        for k in dirs:
            c = np.where(ok & (d == k))[0]
            if len(c) < min_per_dir: return None
            idx.append(rng.choice(c, n // len(dirs), replace=True))
        idx = np.concatenate(idx); out[f"{part}_x"] = np.asarray(S[f"{part}_x"])[idx]; out[f"{part}_y"] = y[idx]
    return out


_SKIPS = [0]


def emulate_design_trials(S, dirs, seed, per_dir=None, min_trials=5, head=0.25):
    """Trial-level version of emulate_design: whole trials are resampled (with replacement) so that the cursor-to-target direction at the start of the trial takes only the listed directions, equally often. Bins stay in time order inside every trial,
    so the lagged autocorrelation is intact; trial lengths are returned as train_lens/test_lens. The direction of a trial is that of the mean cursor-to-target vector over its first `head` fraction of bins. Returns None when a direction has fewer than `min_trials` trials."""
    rng = np.random.default_rng(seed); out = {"date": S["date"]}
    for part in ("train", "test"):
        if f"{part}_lens" not in S: raise KeyError("session arrays carry no trial lengths; rebuild them with the current wilson_headtohead.session_arrays")
        lens = np.asarray(S[f"{part}_lens"]); st = np.concatenate([[0], np.cumsum(lens)]); X, Y = np.asarray(S[f"{part}_x"]), np.asarray(S[f"{part}_y"], dtype=np.float64)
        d = []
        for i in range(len(lens)):
            y0 = Y[st[i]:st[i] + max(1, int(round(head * lens[i])))].mean(0); d.append(int(np.round(np.arctan2(y0[1], y0[0]) / (np.pi / 4))) % 8)
        d = np.array(d); cnt = [int((d == k).sum()) for k in dirs]
        if min(cnt) < min_trials:
            _SKIPS[0] += 1
            if _SKIPS[0] <= 5: print(f"  skipped a session ({part}: {len(lens)} trials, median length {int(np.median(lens))}, trials per requested direction {cnt}, all directions {np.bincount(d, minlength=8).tolist()})", flush=True)
            return None
        n = per_dir or max(min_trials, int(np.median(cnt))); idx = np.concatenate([rng.choice(np.where(d == k)[0], n, replace=True) for k in dirs])
        rng.shuffle(idx)
        out[f"{part}_x"] = np.concatenate([X[st[i]:st[i + 1]] for i in idx]); out[f"{part}_y"] = np.concatenate([Y[st[i]:st[i + 1]] for i in idx]); out[f"{part}_lens"] = lens[idx].astype(np.int32)
    return out


def local_baselines(A, B):
    """Mean recalibration (reference decoder on the later session's mean-subtracted data) and supervised recalibration (decoder refitted on the later session's training half), on the emulated design."""
    decA = np.linalg.lstsq(np.asarray(A["train_x"], dtype=np.float64), A["train_y"], rcond=None)[0]; decB = np.linalg.lstsq(np.asarray(B["train_x"], dtype=np.float64), B["train_y"], rcond=None)[0]
    return {"meanrecal": scores(B["test_y"], np.asarray(B["test_x"], dtype=np.float64) @ decA), "suprecal": scores(B["test_y"], np.asarray(B["test_x"], dtype=np.float64) @ decB)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo-work"); ap.add_argument("--root"); ap.add_argument("--out"); ap.add_argument("--wilson-pairs", default=None)
    ap.add_argument("--max-pairs", type=int, default=None); ap.add_argument("--max-days", type=float, default=None); ap.add_argument("--include-project", action="store_true")
    ap.add_argument("--ks", type=int, nargs="+", default=[4, 6]); ap.add_argument("--starts", type=int, default=8); ap.add_argument("--tag", default="_latent"); ap.add_argument("--design", default="none", choices=["none"] + list(DESIGNS), help="emulate a target design by resampling bins by direction (baselines are then recomputed on the emulated data)"); ap.add_argument("--trial-level", dest="trial_level", action="store_true", help="with --design: resample whole trials (temporal order inside trials kept) instead of single bins"); ap.add_argument("--no-density", dest="no_density", action="store_true", help="skip the density finder (use with --temporal)"); ap.add_argument("--orient-only", dest="orient_only", action="store_true", help="only the orientation diagnostic (plane from labels, orientation from the density)"); ap.add_argument("--temporal", action="store_true", help="also run the temporal and combined plane finders (experiments/latent_plane_finders.py)"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest: return selftest()
    import pandas as pd
    os.makedirs(a.out, exist_ok=True); ns = load_authors_code(a.repo_work)
    files, pairs, bc, has_hist = build_sessions_and_pairs(ns, a.root)
    dt = lambda f: re.search(r"(\d{4}\.\d{2}\.\d{2})", os.path.basename(f)).group(1)
    if a.max_days is not None:
        pairs = [p for p in pairs if ns["daysBetween"](dt(p[0]), dt(p[1])) <= a.max_days or (a.include_project and dt(p[0]).startswith("2021") and dt(p[1]).startswith("2021"))]
    print(f"{len(pairs)} pairs (historical folder present: {has_hist})", flush=True)
    cache, rows, t0 = {}, [], time.time(); get = lambda f: cache.setdefault(f, session_arrays(ns, f, bc))
    for i, (fa, fb) in enumerate(pairs):
        if a.max_pairs and i >= a.max_pairs: break
        A, B = get(fa), get(fb); base = {}
        if a.design != "none":
            emu = emulate_design_trials if a.trial_level else emulate_design
            A, B = emu(A, DESIGNS[a.design], seed=i), emu(B, DESIGNS[a.design], seed=10000 + i)
            if A is None or B is None: continue
            base = local_baselines(A, B)
        if a.orient_only:
            from latent_plane_finders import eval_pair_orientation
            res, diag = eval_pair_orientation(A, B, ks=a.ks)
        elif a.no_density:
            res, diag = {}, {}
        else:
            res, diag = eval_pair_latent(A, B, ks=a.ks, n_starts=a.starts)
        if a.temporal:
            from latent_plane_finders import eval_pair_temporal
            r2_, d2_ = eval_pair_temporal(A, B, ks=a.ks, n_starts=a.starts); res.update(r2_); diag.update(d2_)
        row = dict(A=A["date"], B=B["date"], days_apart=int(ns["daysBetween"](A["date"], B["date"])), **diag)
        for m, s in base.items():
            for kk, v in s.items(): row[f"{m}_{kk}"] = v
        for m, s in res.items():
            for kk, v in s.items(): row[f"{m}_{kk}"] = v
        rows.append(row)
        if i % 25 == 0: print(f"  pair {i + 1}/{len(pairs)} {A['date']} -> {B['date']}  " + "  ".join(f"{m} r {row[m + '_pearson_r']:.2f}" for m in list(res)[:3]) + f"  ({time.time() - t0:.0f}s)", flush=True)
        if i % 100 == 99: pd.DataFrame(rows).to_csv(os.path.join(a.out, f"headtohead{a.tag}_pairs_partial.csv"), index=False)
    if not rows: raise SystemExit(f"no pair could be evaluated (sessions skipped by the design emulation: {_SKIPS[0]}); see the skip messages above")
    print(f"evaluated {len(rows)} pairs, design-emulation skips: {_SKIPS[0]}", flush=True)
    df = pd.DataFrame(rows)
    # supervised/mean/released baselines of the same pairs come from the earlier head-to-head outputs
    for nm in (("headtohead_r2_pairs.csv", "headtohead_pairs.csv") if a.design == "none" else ()):
        p = os.path.join(a.out, nm)
        if os.path.exists(p):
            b = pd.read_csv(p); keep = [c for c in b.columns if c in ("A", "B") or re.match(r"^(norecal|meanrecal|suprecal|HMM|Stabilizer|HMM-Stabilizer|ADAN)_(pearson_r|R2_score)$", c)]
            df = df.merge(b[keep].drop_duplicates(["A", "B"]), on=["A", "B"], how="left"); break
    df.to_csv(os.path.join(a.out, f"headtohead{a.tag}_pairs.csv"), index=False); summarize(df, a.out, a.ks, a.tag)


def summarize(df, out, ks, tag):
    import pandas as pd
    grp = {"<= 30 days": df.days_apart <= 30, "31-90 days": (df.days_apart > 30) & (df.days_apart <= 90), "2021 project": df.A.str.startswith("2021") & df.B.str.startswith("2021")}
    meths = ["norecal", "meanrecal"] + [f"{p}{k}_{v}" for k in ks for p, v in (("own", "global"), ("own", "planeorient"), ("shared", "nomap"), ("shared", "continuity"), ("own", "oracle"), ("shared", "oracle"), ("own", "temporal"), ("own", "temporal_planeorient"), ("own", "combined"), ("own", "combined_planeorient"), ("own", "oracleplane_density"))] + ["HMM", "Stabilizer", "HMM-Stabilizer", "ADAN"]
    rows = []
    for g, m in grp.items():
        sub = df[m]
        if sub.empty or "suprecal_pearson_r" not in sub: continue
        sub = sub.dropna(subset=["suprecal_pearson_r"])
        for metric in ("pearson_r", "R2_score"):
            for meth in meths:
                col = f"{meth}_{metric}"
                if col not in sub: continue
                f = np.maximum(sub[col] / sub[f"suprecal_{metric}"], 0).replace([np.inf, -np.inf], np.nan).dropna()
                rows.append(dict(group=g, n=len(f), metric=metric, method=meth, median_fraction_of_supervised=round(float(f.median()), 3), q25=round(float(f.quantile(.25)), 3), q75=round(float(f.quantile(.75)), 3)))
        for k in ks:
            for fn in ("temporal", "combined"):
                if f"own{k}_{fn}_recovered" in sub:
                    rows.append(dict(group=g, n=len(sub), metric="recovery", method=f"own{k}_{fn} plane within 0.6 of oracle", median_fraction_of_supervised=round(float(sub[f"own{k}_{fn}_recovered"].mean()), 3)))
                    rows.append(dict(group=g, n=len(sub), metric="planecos", method=f"own{k}_{fn} median min principal cosine", median_fraction_of_supervised=round(float(sub[f"own{k}_{fn}_planecos_min"].median()), 3)))
            if f"own{k}_recovered" in sub:
                rows.append(dict(group=g, n=len(sub), metric="recovery", method=f"own{k}_global plane within 0.6 of oracle", median_fraction_of_supervised=round(float(sub[f"own{k}_recovered"].mean()), 3)))
                rows.append(dict(group=g, n=len(sub), metric="planecos", method=f"own{k}_global median min principal cosine", median_fraction_of_supervised=round(float(sub[f"own{k}_planecos_min"].median()), 3)))
            if f"own{k}_orient_ok" in sub:
                rows.append(dict(group=g, n=len(sub), metric="orientation", method=f"own{k} orientation within 22.5 deg, no reflection", median_fraction_of_supervised=round(float(sub[f"own{k}_orient_ok"].mean()), 3)))
                rows.append(dict(group=g, n=len(sub), metric="orientation", method=f"own{k} orientation reflection rate", median_fraction_of_supervised=round(float(sub[f"own{k}_orient_reflection"].mean()), 3)))
    s = pd.DataFrame(rows); s.to_csv(os.path.join(out, f"headtohead{tag}_summary.csv"), index=False)
    for met in ("pearson_r", "R2_score"):
        print(f"\nFraction of supervised recalibration ({met}, median):")
        print(s[s.metric == met].pivot_table(index="method", columns="group", values="median_fraction_of_supervised").reindex([m for m in meths if m in set(s.method)]).round(2).to_string())
    print("\nIntent-plane recovery, principal cosine and orientation:\n", s[s.metric.isin(["recovery", "planecos", "orientation"])][["group", "method", "median_fraction_of_supervised"]].to_string(index=False))


def selftest():
    rng = np.random.default_rng(1); d, k_true, nn = 24, 6, 8000
    def design(n):
        p = np.array([.3, .05, .2, .05, .1, .1, .1, .1]); p /= p.sum(); kk = rng.choice(8, n, p=p); a = kk * np.pi / 4; r = rng.uniform(.5, 1.5, n)
        return np.c_[r * np.cos(a), r * np.sin(a)]
    M0 = rng.normal(size=(d, k_true)); M0[:, :2] *= 2.0                                           # intent carried by the first two latent dims, stronger than the rest
    Rd = np.linalg.qr(rng.normal(size=(k_true, k_true)))[0]; M1 = M0 @ Rd                         # drift = orthogonal map of the latent (own bases are arbitrary anyway)
    def sess(M):
        out = {}
        for part, n in (("train", nn), ("test", 3000)):
            y = design(n); lat = np.c_[y, rng.normal(size=(n, k_true - 2))]; x = lat @ M.T + rng.normal(0, 0.3, (n, d)); out[f"{part}_x"] = x - x.mean(0); out[f"{part}_y"] = y * 200
        return out
    t0 = time.time(); A, B = sess(M0), sess(M1)
    for ks in ((4, 6),):
        res, diag = eval_pair_latent(A, B, ks=ks)
        for m, s in res.items(): print(f"{m:22s} r {s['pearson_r']:.3f}  R2 {s['R2_score']:.3f}")
        print({kk: round(v, 3) for kk, v in diag.items()}, f"{time.time() - t0:.0f}s")
    assert res["own6_global"]["pearson_r"] > 0.85 and diag["own6_recovered"] == 1, "label-free plane search should recover the plane when the signal dominates and the design is skewed"
    assert res["own6_oracle"]["pearson_r"] > 0.9
    print("selftest ok")


if __name__ == "__main__":
    main()
