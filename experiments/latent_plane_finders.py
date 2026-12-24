"""Plane finders for label-free alignment of the intent plane inside a whitened latent, and a synthetic benchmark with structured nuisance.

Why: experiments/wilson_latent_alignment.py maximises the likelihood of the projected latent under the reference intent density. On T5 it finds the intent plane in 0-1% of pairs. The search can only
succeed if the intent plane is the most 'designed' (most non-Gaussian) 2-D projection of the latent. Here the density criterion is combined with a temporal criterion: the lagged autocorrelation of the projected
latent must match the reference session's intent plane (intent is smooth within a trial, and decays towards the target). Neither criterion uses labels of the later session.

Finders (A = reference with labels, B = later session, unlabeled; z = session-own whitened PCA latent, k dims):
  density   : maximise mean log P(z_B C)                        (previous experiment)
  temporal  : minimise sum_tau (tr(C' L_tau(z_B) C)/2 - a_tau)^2, a_tau = same statistic on A's intent plane, then resolve the in-plane orientation with the density (exact O(2) step)
  combined  : maximise mean log P(z_B C) - lam * sum_tau (...)^2   (coordinate ascent as in the density finder)
tr(C' L_tau C)/2 is the mean lag-tau autocovariance of the two projected coordinates; it is invariant to the in-plane rotation, so it fixes the plane only; the orientation is fixed by the density.

Synthetic benchmark (no data needed):  python experiments/latent_plane_finders.py --bench [--reps 12]
Regimes: gaussian (Gaussian nuisance, fast dynamics: control), distinct (non-Gaussian nuisance with dynamics different from intent), matched (non-Gaussian nuisance with the SAME within-trial decay as intent and its own 2-D 'targets':
the hardest case, nuisance that looks like intent in time and in distribution), matched_same_design (nuisance with the intent's own design: not identifiable by any statistic of this kind).
"""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np
from scipy.ndimage import map_coordinates
from real_data_protocol import grid_from_samples_2d
from bcisym.align import _cands2
from wilson_latent_alignment import pca_white, fit_plane, plane_diag

TAUS = (1, 2, 3, 5, 8, 12)


def lag_mats(Z, taus=TAUS, trial_len=None, lens=None):
    """Symmetrised lagged covariances (k x k) of Z (rows are consecutive time bins, trials concatenated). Pairs of bins that straddle a trial boundary are ignored when the trial structure is known:
    `lens` gives the length of every trial, `trial_len` a common length; with neither, all pairs are kept."""
    if lens is not None:
        lens = np.asarray(lens).astype(int); assert lens.sum() == len(Z), (lens.sum(), len(Z)); rem = np.concatenate([l - np.arange(l) for l in lens])           # bins left in the trial including this one
    out = []
    for t in taus:
        a, b = Z[:-t], Z[t:]
        if lens is not None:
            ok = rem[:-t] > t; a, b = a[ok], b[ok]
        elif trial_len is not None:
            idx = np.arange(len(a)); ok = (idx % trial_len) + t < trial_len; a, b = a[ok], b[ok]
        M = a.T @ b / len(a); out.append((M + M.T) / 2)
    return np.array(out)


def lag_stat(C, L):
    return np.einsum("ki,tkl,li->t", C, L, C) / 2.0                                    # tr(C' L_t C)/2 for each lag


def fit_plane_temporal(L, a, rng, k, n_starts=30, iters=300, step=0.5):
    """Minimise sum_t (tr(C' L_t C)/2 - a_t)^2 over orthonormal C (k x 2) by Riemannian gradient descent with QR retraction from random starts."""
    best, bestf = None, np.inf
    for _ in range(n_starts):
        C = np.linalg.qr(rng.normal(size=(k, 2)))[0]; lr = step
        f = np.sum((lag_stat(C, L) - a) ** 2)
        for _ in range(iters):
            r = lag_stat(C, L) - a
            G = np.einsum("t,tkl,li->ki", r, L, C)                                         # gradient of 0.5*sum r^2 w.r.t. C
            G = G - C @ (C.T @ G + G.T @ C) / 2                                            # tangent projection
            Cn = np.linalg.qr(C - lr * G)[0]; fn = np.sum((lag_stat(Cn, L) - a) ** 2)
            if fn < f: C, f = Cn, fn
            else:
                lr *= 0.5
                if lr < 1e-6: break
        if f < bestf: best, bestf = C, f
    return best, bestf


def inplane_orient(C, Z, grid, seed=0, n_sub=2000):
    """Best O(2) basis inside the plane of C by the designed density."""
    rng = np.random.default_rng(seed); Zs = Z[rng.choice(len(Z), min(n_sub, len(Z)), replace=False)] @ C
    L, dx, logp = grid["L"], grid["dx"], grid["logp"]; Qs = _cands2(2.0)
    ev = lambda P: map_coordinates(logp, [(P[..., 0] + L) / dx, (P[..., 1] + L) / dx], order=1, mode="nearest").mean(-1)
    v = ev(np.einsum("nj,kji->kni", Zs, Qs)); return C @ Qs[int(np.argmax(v))]


def fit_plane_combined(Z, grid, L, a, lam, rng, k, n_starts=8, sweeps=(60, 25, 10), n_theta=21, n_sub=1500, C0s=None):
    """Coordinate ascent (Givens rotations) on  mean log P(Z C) - lam * sum_t (tr(C' L_t C)/2 - a_t)^2 ."""
    Zs = Z[rng.choice(len(Z), min(n_sub, len(Z)), replace=False)]
    Lg, dx, logp = grid["L"], grid["dx"], grid["logp"]
    ev = lambda P: map_coordinates(logp, [(P[..., 0] + Lg) / dx, (P[..., 1] + Lg) / dx], order=1, mode="nearest").mean(-1)
    pen = lambda Cs: lam * np.sum((np.einsum("...ki,tkl,...li->...t", Cs, L, Cs) / 2.0 - a) ** 2, axis=-1)
    starts = list(C0s) if C0s is not None else [np.linalg.qr(rng.normal(size=(k, 2)))[0] for _ in range(n_starts)]
    best, bestf = None, -np.inf; pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]; Qs = _cands2(4.0)
    for C in starts:
        C = C.copy(); P = Zs @ C
        def inplane(C, P):
            Pq = np.einsum("nj,kji->kni", P, Qs); v = ev(Pq); q = Qs[int(np.argmax(v))]; return C @ q, P @ q
        C, P = inplane(C, P); F = ev(P[None])[0] - pen(C[None])[0]
        for amp in sweeps:
            th = np.radians(np.linspace(-amp, amp, n_theta)); c, s = np.cos(th), np.sin(th)
            for i, j in pairs:
                ri, rj = C[i].copy(), C[j].copy(); nri = c[:, None] * ri - s[:, None] * rj; nrj = s[:, None] * ri + c[:, None] * rj
                Pn = P[None] + Zs[None, :, i, None] * (nri - ri)[:, None, :] + Zs[None, :, j, None] * (nrj - rj)[:, None, :]
                Cn = np.repeat(C[None], len(th), 0); Cn[:, i], Cn[:, j] = nri, nrj
                f = ev(Pn) - pen(Cn); t = int(np.argmax(f))
                if f[t] > F + 1e-12: C, P, F = Cn[t], Pn[t], f[t]
            C, P = inplane(C, P); F = ev(P[None])[0] - pen(C[None])[0]
        if F > bestf: best, bestf = C.copy(), F
    return best, bestf


# ------------------------------------------------------------------ synthetic benchmark
def _design(rng, n, kind):
    if kind == "radial8":
        a = rng.integers(0, 8, n) * np.pi / 4; r = rng.uniform(.5, 1.5, n)
    elif kind == "skew":
        p = np.array([.3, .05, .2, .05, .1, .1, .1, .1]); a = rng.choice(8, n, p=p / p.sum()) * np.pi / 4; r = rng.uniform(.5, 1.5, n)
    elif kind == "three":
        a = rng.choice([0.4, 2.3, 4.2], n) + rng.normal(0, .15, n); r = rng.uniform(.6, 1.4, n)
    elif kind == "ring_wide":
        a = rng.uniform(0, 2 * np.pi, n); r = rng.uniform(.3, 1.7, n)
    else:
        raise ValueError(kind)
    return np.c_[r * np.cos(a), r * np.sin(a)]


def _decay_block(rng, n_tr, T, kind, tau):
    tg = _design(rng, n_tr, kind); t = np.arange(T); env = np.exp(-t / tau)
    x = tg[:, None, :] * env[None, :, None] + rng.normal(0, .05, (n_tr, T, 2))
    return x.reshape(-1, 2)                                                                   # trials concatenated, time order inside a trial


def _ar_block(rng, n_tr, T, phi, nonG):
    out = np.zeros((n_tr * T, 1)); e = rng.standard_t(3, n_tr * T) if nonG else rng.normal(size=n_tr * T)
    for i in range(1, len(e)):
        out[i, 0] = phi * out[i - 1, 0] + e[i]
    z = out[:, 0]
    return (np.sign(z) * np.abs(z) ** 1.6 if nonG else z)[:, None]


def simulate_session(rng, regime, n_tr, T=30, tau=8.0, k=6, M=None):
    """Latent time series (n x k): columns 0-1 intent (target-minus-cursor with exponential decay inside each trial), 2..k-1 nuisance. Returns lat, y (intent labels), whitened by its own covariance."""
    y = _decay_block(rng, n_tr, T, "skew", tau); cols = [y]
    if regime == "gaussian":
        cols += [_ar_block(rng, n_tr, T, .5, False) for _ in range(k - 2)]
    elif regime == "distinct":
        cols += [_ar_block(rng, n_tr, T, .5, True) for _ in range(k - 2)]
    elif regime in ("matched", "matched_same_design"):
        kinds = ["ring_wide", "three"] if regime == "matched" else ["skew", "skew"]
        for kd, tn in zip(kinds, (tau * 1.2, tau * .8)):
            cols.append(_decay_block(rng, n_tr, T, kd, tn))
        cols += [_ar_block(rng, n_tr, T, .5, True) for _ in range(k - 2 - 4)]
    else:
        raise ValueError(regime)
    lat = np.hstack(cols); lat = lat[:, :k] if lat.shape[1] >= k else np.hstack([lat, np.zeros((len(lat), k - lat.shape[1]))])
    return lat, y


def make_pair(rng, regime, k=6, n_tr=300, T=30):
    latA, yA = simulate_session(rng, regime, n_tr, T, k=k); latB, yB = simulate_session(rng, regime, n_tr, T, k=k); latBt, yBt = simulate_session(rng, regime, n_tr // 3, T, k=k)
    Q = np.linalg.qr(rng.normal(size=(k, k)))[0]; rot = lambda L: L @ Q.T
    A = dict(train_x=latA, train_y=yA); B = dict(train_x=rot(latB), train_y=yB, test_x=rot(latBt), test_y=yBt); Ct = Q[:, :2]                      # true intent plane of B (in its raw coordinates)
    return A, B, Ct, T


def run_pair(A, B, Ct, T, k=6, seed=0, lams=(10.0, 100.0), bw=0.2):
    rng = np.random.default_rng(seed); out, diag = {}, {}
    PA = pca_white(A["train_x"], k); zA = A["train_x"] @ PA
    WA = np.linalg.lstsq(zA, A["train_y"], rcond=None)[0]; CA, G = np.linalg.qr(WA); sg = np.sign(np.diag(G)); sg[sg == 0] = 1; CA, G = CA * sg, G * sg[:, None]
    grid = grid_from_samples_2d(zA @ CA, noise=bw); LA = lag_mats(zA, trial_len=T); a = lag_stat(CA, LA)
    PB = pca_white(B["train_x"], k); zB, zBt = B["train_x"] @ PB, B["test_x"] @ PB; LB = lag_mats(zB, trial_len=T)
    # the readout plane of B in its whitened latent: y = z W^-1[:, :2] with W = Q' PB, so the plane is spanned by inv(PB) @ Q[:, :2]
    Cw = np.linalg.qr(np.linalg.inv(PB) @ Ct)[0]
    cands = {}
    cands["density"], _ = fit_plane(zB, grid, rng, k)
    Ct_, _ = fit_plane_temporal(LB, a, rng, k); cands["temporal"] = inplane_orient(Ct_, zB, grid)
    for lam in lams:
        cands[f"combined{int(lam)}"], _ = fit_plane_combined(zB, grid, LB, a, lam, rng, k)
    yBt = B["test_y"]
    for nm, C in cands.items():
        pc = plane_diag(C, Cw)
        p = zBt @ C @ G; r = np.corrcoef(yBt.flatten(), p.flatten())[0, 1]
        out[nm] = r; diag[nm + "_cos"] = pc[0]; diag[nm + "_rec"] = int(pc[0] > 0.9)
    U, _, Vt = np.linalg.svd((zB @ Cw).T @ (B["train_y"] @ np.linalg.inv(G))); Qp = U @ Vt
    out["oracle"] = np.corrcoef(yBt.flatten(), (zBt @ Cw @ Qp @ G).flatten())[0, 1]
    out["noalign"] = np.corrcoef(yBt.flatten(), (zBt @ CA @ G).flatten())[0, 1]
    return out, diag


def bench(reps=12, regimes=("gaussian", "distinct", "matched", "matched_same_design"), k=6):
    import pandas as pd
    rows = []
    for rg in regimes:
        for s in range(reps):
            rng = np.random.default_rng(1000 + s); A, B, Ct, T = make_pair(rng, rg, k=k)
            o, d = run_pair(A, B, Ct, T, k=k, seed=s); rows.append(dict(regime=rg, rep=s, **o, **d))
        print(rg, "done", flush=True)
    df = pd.DataFrame(rows); pd.set_option("display.width", 200)
    cols = [c for c in df.columns if c not in ("regime", "rep")]
    print(df.groupby("regime")[[c for c in cols if not c.endswith("_cos") and not c.endswith("_rec")]].median().round(2).to_string())
    print(df.groupby("regime")[[c for c in cols if c.endswith("_rec")]].mean().round(2).to_string())
    print(df.groupby("regime")[[c for c in cols if c.endswith("_cos")]].median().round(2).to_string())
    return df



# ------------------------------------------------------------------ real-data hook (called from wilson_latent_alignment.py --temporal)
REAL_TAUS = (2, 4, 8, 16, 25, 40)                                                        # bins; trials last 1-2 s, so lags up to ~0.8 s separate intent from faster nuisance


def eval_pair_temporal(A, B, ks=(6,), seed=0, bw=0.2, taus=REAL_TAUS, lam=100.0, n_starts=8):
    """Same pair format as eval_pair_latent: arrays train_x/test_x/train_y/test_y (consecutive time bins, trials concatenated). Returns (scores-dict by method, diagnostics)."""
    from wilson_headtohead import scores
    A = {kk: np.asarray(v, dtype=np.float64) for kk, v in A.items() if kk != "date"}; B = {kk: np.asarray(v, dtype=np.float64) for kk, v in B.items() if kk != "date"}
    rng = np.random.default_rng(seed); out, diag = {}, {}
    for k in ks:
        PA = pca_white(A["train_x"], k); zA = A["train_x"] @ PA
        WA = np.linalg.lstsq(zA, A["train_y"], rcond=None)[0]; CA, G = np.linalg.qr(WA); sg = np.sign(np.diag(G)); sg[sg == 0] = 1; CA, G = CA * sg, G * sg[:, None]
        grid = grid_from_samples_2d(zA @ CA, noise=bw); a = lag_stat(CA, lag_mats(zA, taus, lens=A.get("train_lens")))
        PB = pca_white(B["train_x"], k); zB, zBt = B["train_x"] @ PB, B["test_x"] @ PB; LB = lag_mats(zB, taus, lens=B.get("train_lens")); yB, yBt = B["train_y"], B["test_y"]
        Rm = np.linalg.svd(zB.T @ (yB @ np.linalg.pinv(WA))); Co = (Rm[0] @ Rm[2]) @ CA                                   # oracle plane of B (uses labels; diagnostic and ceiling only)
        out[f"own{k}_oracle"] = scores(yBt, zBt @ Co @ G)
        Ct_, ft = fit_plane_temporal(LB, a, rng, k); cands = {"temporal": inplane_orient(Ct_, zB, grid)}
        cands["combined"], _ = fit_plane_combined(zB, grid, LB, a, lam, rng, k, n_starts=n_starts)
        for nm, C in cands.items():
            out[f"own{k}_{nm}"] = scores(yBt, zBt @ C @ G); dg = plane_diag(C, Co)
            diag[f"own{k}_{nm}_planecos_min"], diag[f"own{k}_{nm}_planecos_mean"], diag[f"own{k}_{nm}_planedist"] = dg; diag[f"own{k}_{nm}_recovered"] = int(dg[2] < 0.6)
            U, _, Vt = np.linalg.svd((zB @ C).T @ (yB @ np.linalg.inv(G))); out[f"own{k}_{nm}_planeorient"] = scores(yBt, zBt @ C @ (U @ Vt) @ G)
        diag[f"own{k}_temporal_misfit"] = float(ft); diag[f"own{k}_ref_fingerprint_oracle_misfit"] = float(np.sum((lag_stat(Co, LB) - a) ** 2))      # misfit of the TRUE plane: if it is not smaller than the found one the criterion cannot identify it
    return out, diag

def eval_pair_orientation(A, B, ks=(4, 6), seed=0, bw=0.2):
    """Isolates the in-plane orientation step: the plane is B's label-fitted plane (oracle, labels used for the plane only) and the orientation inside it is chosen by the reference density without labels.
    Returns scores of that decoder and the angle between its frame and the label-fitted frame (reflection flag included). If this fails, the orientation is not identifiable from the latent even when the plane is known."""
    from wilson_headtohead import scores
    A = {kk: np.asarray(v, dtype=np.float64) for kk, v in A.items() if kk != "date"}; B = {kk: np.asarray(v, dtype=np.float64) for kk, v in B.items() if kk != "date"}
    out, diag = {}, {}
    for k in ks:
        PA = pca_white(A["train_x"], k); zA = A["train_x"] @ PA
        WA = np.linalg.lstsq(zA, A["train_y"], rcond=None)[0]; CA, G = np.linalg.qr(WA); sg = np.sign(np.diag(G)); sg[sg == 0] = 1; CA, G = CA * sg, G * sg[:, None]
        grid = grid_from_samples_2d(zA @ CA, noise=bw)
        PB = pca_white(B["train_x"], k); zB, zBt = B["train_x"] @ PB, B["test_x"] @ PB; yB, yBt = B["train_y"], B["test_y"]
        Rm = np.linalg.svd(zB.T @ (yB @ np.linalg.pinv(WA))); Co = (Rm[0] @ Rm[2]) @ CA                                   # B's labelled frame (plane and orientation)
        Cd = inplane_orient(Co, zB, grid)                                                                                 # same plane, orientation from the density alone
        out[f"own{k}_oracleplane_density"] = scores(yBt, zBt @ Cd @ G); out[f"own{k}_oracle"] = scores(yBt, zBt @ Co @ G)
        Qr = Co.T @ Cd; refl = np.linalg.det(Qr) < 0; ang = np.degrees(np.arctan2(Qr[1, 0], Qr[0, 0])) if not refl else np.degrees(np.arctan2(Qr[1, 0], Qr[0, 0]))
        diag[f"own{k}_orient_abs_angle_deg"] = float(abs((ang + 180) % 360 - 180)); diag[f"own{k}_orient_reflection"] = int(refl)
        diag[f"own{k}_orient_ok"] = int((not refl) and diag[f"own{k}_orient_abs_angle_deg"] <= 22.5)
    return out, diag


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--bench", action="store_true"); ap.add_argument("--reps", type=int, default=12); ap.add_argument("--out", default=None); a = ap.parse_args()
    if a.selftest:
        rng = np.random.default_rng(5); A, B, Ct, T = make_pair(rng, "distinct"); out, diag = eval_pair_temporal(A, B, ks=(6,), taus=TAUS, n_starts=4)
        print({kk: (round(v["pearson_r"], 2)) for kk, v in out.items()}, {kk: round(v, 2) for kk, v in diag.items()})
        assert out["own6_temporal"]["pearson_r"] > 0.9 and diag["own6_temporal_recovered"] == 1 and diag["own6_temporal_misfit"] < diag["own6_ref_fingerprint_oracle_misfit"] + 1e-3; print("selftest ok")
    if a.bench:
        df = bench(a.reps)
        if a.out: df.to_csv(a.out, index=False)
