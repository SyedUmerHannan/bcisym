"""Real-data test of the symmetry-breaking mechanism on the NoMAD sessions (monkey center-out reaching, 192 channels, 20 ms bins).

Question: when a session-1 decoder is applied to session 2 (real day-to-day drift), can the 2-D decoded-velocity space be re-aligned
WITHOUT labels by matching its distribution to session 1's velocity distribution, and does that depend on the symmetry of the target design?
Ground truth for scoring only (never used by the label-free estimator): the supervised Procrustes map between session-2 decoded velocity and session-2 true velocity.

Designs are emulated by resampling real movement bins per target with chosen visit frequencies (natural = empirical; skewed; irregular subset of targets).
Usage:  python experiments/real_nomad_test.py --data-dir DATA/Karpowicz2025_NoMAD --out results/real_nomad [--reps 60] [--n 1500]
        python experiments/real_nomad_test.py --synthetic        # self-test on simulated sessions in the same format (no files needed)
Needs h5py to read .nwb. The reader follows the manifest structure (acquisition/binned_spikes|cursor_vel, intervals/trials/*); result code of a successful trial is
taken as the most frequent code and printed so you can check it."""
import os, sys, json, csv, argparse, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import gaussian_filter1d
from bcisym import Design2D, dihedral, estimate_Q_2d, rot_err, skew_weights, design_audit
from bcisym.align import estimate_affine_2d
from real_data_protocol import grid_from_samples_2d, ambiguity_index

# ------------------------------------------------------------------ data
def load_nwb(path):
    import h5py
    with h5py.File(path, "r") as f:
        g = lambda k: f[k][()]
        trials = {k: np.asarray(g("intervals/trials/" + k)) for k in ("start_time", "stop_time", "tgt_x", "tgt_y", "result", "is_calibration", "block_num", "cond_id") if ("intervals/trials/" + k) in f}
        return dict(spikes=np.asarray(g("acquisition/binned_spikes/data"), float), t=np.asarray(g("acquisition/binned_spikes/timestamps"), float),
                    vel=np.asarray(g("acquisition/cursor_vel/data"), float), trials=trials)

def synthetic_sessions(seed=0, N=192, m=8, n_trials=420, drift_rad=0.7):
    """Simulated center-out sessions in the same dict format (only for testing the code path)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(N, 2)) * 0.35; b = np.log(0.25) + 0.0 * rng.normal(size=N)
    out = []
    for s in range(2):
        if s == 1:
            c, sn = np.cos(drift_rad), np.sin(drift_rad); W = (W @ np.array([[c, -sn], [sn, c]])) * (1 + 0.1 * rng.normal(size=(N, 1))) + 0.08 * rng.normal(size=(N, 2))
        ang = 2 * np.pi * np.arange(m) / m; T_tr = 70; T = n_trials * T_tr
        V = np.zeros((T, 2)); st, sp, tx, ty = [], [], [], []
        for k in range(n_trials):
            a = ang[rng.integers(m)]; env = np.zeros(T_tr); env[15:55] = np.sin(np.linspace(0, np.pi, 40)) ** 2
            V[k * T_tr:(k + 1) * T_tr] = np.outer(env, [np.cos(a), np.sin(a)]) * rng.uniform(0.8, 1.2) + 0.03 * rng.normal(size=(T_tr, 2))
            st.append(k * T_tr * 0.02); sp.append((k + 1) * T_tr * 0.02); tx.append(np.cos(a)); ty.append(np.sin(a))
        rate = np.exp(b + V @ W.T); S = rng.poisson(rate).astype(float)
        out.append(dict(spikes=S, t=np.arange(T) * 0.02, vel=V, trials=dict(start_time=np.array(st), stop_time=np.array(sp), tgt_x=np.array(tx), tgt_y=np.array(ty), result=np.ones(n_trials, dtype=np.uint8))))
    return out

def prepare(sess, sigma=2.0, lag=3, speed_frac=0.25, label=""):
    """Smoothed sqrt-spikes X, velocity V, target index per movement bin, target angles/centre/frequencies."""
    S, t, V, tr = sess["spikes"], sess["t"], sess["vel"], sess["trials"]
    X = gaussian_filter1d(np.sqrt(np.maximum(S, 0)), sigma, axis=0)
    codes, cnt = np.unique(tr["result"], return_counts=True); ok_code = codes[np.argmax(cnt)]
    print(f"  [{label}] trials={len(tr['result'])}, result codes {dict(zip(codes.tolist(), cnt.tolist()))} -> using code {ok_code}")
    tgt = np.round(np.c_[tr["tgt_x"], tr["tgt_y"]], 3); uniq = np.unique(tgt, axis=0)
    if len(uniq) > 40: raise SystemExit(f"{len(uniq)} distinct target positions: this does not look like a center-out task")
    centre = 0.5 * (uniq.max(0) + uniq.min(0))
    key = (np.round(np.degrees(np.arctan2(tgt[:, 1] - centre[1], tgt[:, 0] - centre[0])) / 5.0) * 5.0) % 360     # targets at the same angle (different radii) are one direction
    keys, inv = np.unique(key, return_inverse=True); sel0 = (tr["result"] == ok_code)
    fr = np.bincount(inv[sel0], minlength=len(keys)) / max(sel0.sum(), 1); keep_k = np.where(fr >= 0.03)[0]            # drop rare targets (< 3% of trials)
    order = keep_k[np.argsort(keys[keep_k])]; remap = -np.ones(len(keys), int); remap[order] = np.arange(len(order))
    tid = remap[inv]; ang_u = np.radians(((keys[order] + 180) % 360) - 180); uniq = ang_u
    print(f"  [{label}] direction clusters {np.round(keys, 0).astype(int).tolist()} with frequencies {np.round(fr, 3).tolist()}; kept {len(order)} main directions")
    sel = (tr["result"] == ok_code) & (tid >= 0)
    bins, tgts, trials_ = [], [], []
    for i in np.where(sel)[0]:
        a, b = np.searchsorted(t, tr["start_time"][i]), np.searchsorted(t, tr["stop_time"][i])
        if b - a < 5: continue
        bins.append(np.arange(max(a, lag), b)); tgts.append(np.full(b - max(a, lag), tid[i])); trials_.append(np.full(b - max(a, lag), i))
    bins = np.concatenate(bins); tgts = np.concatenate(tgts); trials_ = np.concatenate(trials_)
    speed = np.linalg.norm(V[bins], axis=1); thr = speed_frac * np.percentile(speed, 90); mv = speed > thr
    d = dict(X=X[bins[mv] - lag], V=V[bins[mv]], tgt=tgts[mv], trial=trials_[mv], angles=ang_u, centre=centre, m=len(uniq),
             freq=np.bincount(tid[sel], minlength=len(uniq)) / sel.sum(), n_bins=int(mv.sum()))
    print(f"  [{label}] {d['m']} targets at angles(deg) {np.round(np.degrees(ang_u), 1).tolist()}, natural frequencies {np.round(d['freq'], 3).tolist()}, movement bins {d['n_bins']}")
    return d

def fit_decoder(d, rng, lams=(1e-1, 1, 10, 100, 1e3, 1e4)):
    tr_ids = np.unique(d["trial"]); rng.shuffle(tr_ids); cut = int(0.8 * len(tr_ids)); tr_m = np.isin(d["trial"], tr_ids[:cut])
    A = np.c_[d["X"], np.ones(len(d["X"]))]; best = None
    for lam in lams:
        R = lam * np.eye(A.shape[1]); R[-1, -1] = 0
        Wd = np.linalg.solve(A[tr_m].T @ A[tr_m] + R, A[tr_m].T @ d["V"][tr_m]); pred = A[~tr_m] @ Wd
        r2 = 1 - ((d["V"][~tr_m] - pred) ** 2).sum() / ((d["V"][~tr_m] - d["V"][~tr_m].mean(0)) ** 2).sum()
        if best is None or r2 > best[0]: best = (r2, lam)
    R = best[1] * np.eye(A.shape[1]); R[-1, -1] = 0
    return np.linalg.solve(A.T @ A + R, A.T @ d["V"]), best

# ------------------------------------------------------------------ helpers
def whiten(Z, mu=None, S12=None):
    mu = Z.mean(0) if mu is None else mu
    if S12 is None:
        w, U = np.linalg.eigh(np.cov(Z.T)); S12 = U @ np.diag(w ** 0.5) @ U.T
    Wm = np.linalg.inv(S12); return (Z - mu) @ Wm.T, mu, S12

def r2(V, Vh): return float(1 - ((V - Vh) ** 2).sum() / ((V - V.mean(0)) ** 2).sum())

def draw(d, idx_by_t, p, n, rng):
    ks = rng.choice(len(p), size=n, p=p / p.sum()); out = np.empty(n, int)
    for k in np.unique(ks):
        sel = ks == k; pool = idx_by_t[k]
        out[sel] = rng.choice(pool, size=int(sel.sum()), replace=True)
    return out

def has_symmetry(gaps):
    g = list(gaps); m = len(g)
    return any(g[i:] + g[:i] == g for i in range(1, m)) or any(list(reversed(g))[i:] + list(reversed(g))[:i] == g for i in range(m))

def irregular_subset(angles_idx_m, size, rng):
    for _ in range(2000):
        S = sorted(rng.choice(angles_idx_m, size=size, replace=False))
        gaps = [(S[(j + 1) % size] - S[j]) % angles_idx_m for j in range(size)]
        if not has_symmetry(gaps): return S
    return None

def polar_profile_rel(scores, Qtrue, step=2):
    K = len(scores) // 2; ang = np.arange(0, 360, step); sgn = 1 if np.linalg.det(Qtrue) > 0 else -1
    prof = scores[:K] if sgn == 1 else scores[K:]
    true_angle = np.degrees(np.arctan2(Qtrue[1, 0], Qtrue[0, 0])) % 360
    return np.roll(prof - prof.max(), -int(round(true_angle / step)) % K)

# ------------------------------------------------------------------ main
def run(s1, s2, out, reps=60, n=1500, bw=0.2, seed=0):
    rng = np.random.default_rng(seed); os.makedirs(out, exist_ok=True)
    d1, d2 = prepare(s1, label="session1"), prepare(s2, label="session2")
    if d1["m"] != d2["m"]: print("WARNING: different target counts in the two sessions", d1["m"], d2["m"])
    m = min(d1["m"], d2["m"])
    D1, (r2_dec, lam) = fit_decoder(d1, rng); print(f"session-1 decoder: held-out R2={r2_dec:.3f} (ridge {lam})")
    dec2 = np.c_[d2["X"], np.ones(len(d2["X"]))] @ D1
    r2_unal = r2(d2["V"], dec2); M, *_ = np.linalg.lstsq(np.c_[dec2, np.ones(len(dec2))], d2["V"], rcond=None)
    r2_orc = r2(d2["V"], np.c_[dec2, np.ones(len(dec2))] @ M)
    print(f"session-2 true velocity predicted by session-1 decoder: R2 unaligned={r2_unal:.3f}, supervised-affine oracle={r2_orc:.3f}")
    i1 = [np.where(d1["tgt"] == k)[0] for k in range(m)]; i2 = [np.where(d2["tgt"] == k)[0] for k in range(m)]
    p_nat = np.array([len(i2[k]) for k in range(m)], float); p_nat /= p_nat.sum()
    designs = [("natural (all targets, empirical frequencies)", p_nat), ("uniform over all targets", np.ones(m) / m)]
    for eps in (0.4, 0.8): designs.append((f"frequency skew eps={eps}", skew_weights(m, eps)))
    if m == 8: designs.append(("optimized skew (0.15 bits)", np.array([0.043, 0.098, 0.130, 0.248, 0.092, 0.096, 0.176, 0.117])))
    sub = irregular_subset(m, max(4, int(round(0.62 * m))), rng)
    if sub is not None:
        w = np.zeros(m); w[sub] = 1.0; designs.append((f"irregular subset of targets {[int(x) for x in sub]}", w / w.sum()))
    rows, profiles = [], {}
    for name, p in designs:
        p = np.where(p > 0, p, 0.0); ent = float(-(p[p > 0] / p.sum() * np.log2(p[p > 0] / p.sum())).sum()); ok = []; prof = []
        for rep in range(reps):
            a1 = draw(d1, i1, p, n, rng); a2 = draw(d2, i2, p, n, rng)
            Z1, mu1, S12_1 = whiten(d1["V"][a1]); grid = grid_from_samples_2d(Z1, noise=bw)
            Vd = dec2[a2]; Vt = d2["V"][a2]; Zh, _, _ = whiten(Vd); Zt, _, _ = whiten(Vt)
            U, _, Vh = np.linalg.svd(Zh.T @ Zt); Qtrue = U @ Vh
            Qh, sc = estimate_Q_2d(Zh, grid, step_deg=2, return_scores=True)
            e = rot_err(Qh, Qtrue); amb = ambiguity_index(Zh, grid)
            v_lf = (Zh @ Qh) @ S12_1 + mu1
            try:
                fmap, _ = estimate_affine_2d(Zh, grid); v_af = fmap(Zh) @ S12_1 + mu1; r2_af = r2(Vt, v_af)
            except Exception: r2_af = float("nan")
            ang_err = float(np.degrees(np.arccos(np.clip((np.trace(Qh.T @ Qtrue) - (0 if np.linalg.det(Qh.T @ Qtrue) > 0 else 0)) / 2, -1, 1)))) if np.linalg.det(Qh.T @ Qtrue) > 0 else float("nan")
            rows.append(dict(design=name, entropy_bits=round(ent, 3), rep=rep, rot_err=e, success=int(e < 0.3), angle_err_deg=ang_err, ambiguity_index=amb,
                             r2_unaligned=r2(Vt, Vd), r2_labelfree_orth=r2(Vt, v_lf), r2_labelfree_affine=r2_af, r2_oracle=r2_orc))
            prof.append(polar_profile_rel(sc, Qtrue))
        profiles[name] = np.mean(prof, 0)
        sr = np.mean([r["success"] for r in rows if r["design"] == name]); print(f"  {name:55s} H={ent:.2f} bits  success={sr:.2f}", flush=True)
    keys = list(rows[0].keys())
    with open(os.path.join(out, "real_nomad_reps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    summ = []
    for name, _ in designs:
        r = [x for x in rows if x["design"] == name]; sc = np.array([x["success"] for x in r]); lo, hi = np.percentile([np.mean(np.random.default_rng(b).choice(sc, len(sc))) for b in range(400)], [2.5, 97.5])
        summ.append(dict(design=name, entropy_bits=r[0]["entropy_bits"], success=round(sc.mean(), 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                         median_angle_err_deg=round(float(np.nanmedian([x["angle_err_deg"] for x in r])), 1), ambiguity_index=round(float(np.mean([x["ambiguity_index"] for x in r])), 4),
                         r2_unaligned=round(float(np.mean([x["r2_unaligned"] for x in r])), 3), r2_labelfree_orth=round(float(np.mean([x["r2_labelfree_orth"] for x in r])), 3),
                         r2_labelfree_affine=round(float(np.nanmean([x["r2_labelfree_affine"] for x in r])), 3), r2_oracle=round(r2_orc, 3)))
    with open(os.path.join(out, "real_nomad_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    json.dump(dict(r2_decoder_heldout_s1=r2_dec, r2_session2_unaligned=r2_unal, r2_session2_oracle=r2_orc, n_targets=m, angles_deg=np.degrees(d2["angles"]).tolist(),
                   natural_freq_s1=d1["freq"].tolist(), natural_freq_s2=d2["freq"].tolist(), reps=reps, n=n), open(os.path.join(out, "real_nomad_meta.json"), "w"), indent=1)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
        ax[0].barh(range(len(summ)), [s["success"] for s in summ], xerr=[[s["success"] - s["ci_lo"] for s in summ], [s["ci_hi"] - s["success"] for s in summ]], color="#1f77b4")
        ax[0].set_yticks(range(len(summ))); ax[0].set_yticklabels([s["design"][:38] for s in summ], fontsize=7); ax[0].invert_yaxis(); ax[0].set_xlabel("fraction of resamples with correct label-free rotation"); ax[0].set_title("Real data (NoMAD sessions): recovery by design")
        a = np.arange(0, 360, 2)
        for name, pr in profiles.items(): ax[1].plot(a, pr / n, label=name[:30])
        ax[1].set_xlabel("candidate rotation relative to the true one (deg)"); ax[1].set_ylabel("log-likelihood per sample, relative to best"); ax[1].legend(fontsize=6); ax[1].set_title("Mode-score profile (peaks away from 0 = wrong modes)")
        plt.tight_layout(); plt.savefig(os.path.join(out, "real_nomad.png"), dpi=140)
    except Exception as e: print("plot failed:", e)
    return summ

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--out", default="results/real_nomad"); ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--n", type=int, default=1500); ap.add_argument("--bw", type=float, default=0.2); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--session1", default="session1.nwb"); ap.add_argument("--session2", default="session2.nwb"); a = ap.parse_args()
    if a.synthetic: s1, s2 = synthetic_sessions()
    else: s1, s2 = load_nwb(os.path.join(a.data_dir, a.session1)), load_nwb(os.path.join(a.data_dir, a.session2))
    run(s1, s2, a.out, reps=a.reps, n=a.n, bw=a.bw)
