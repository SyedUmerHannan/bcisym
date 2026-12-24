"""Real-data test of the symmetry-breaking mechanism on T5 radial-8 sessions (Wilson et al. 2025; 9 distinct targets = centre + 8 outer).
For a reference session (day 0) and each later session: fit a ridge decoder on the reference session (intent proxy = unit vector from cursor to target),
apply it unchanged to the later session (real day-to-day drift), then try to re-align the decoded 2-D velocity space WITHOUT labels by matching its
distribution to the reference session's decoded-velocity distribution. Ground truth for scoring only: the supervised Procrustes map between the later
session's decoded velocity and its intent proxy. Designs are emulated by resampling real movement bins per direction sector (natural, uniform, skewed, irregular subset).
Usage:  python experiments/real_t5_test.py --data-dir BCI/data --out BCI/results/real_t5 [--folder new] [--reps 40] [--n 1500]
        python experiments/real_t5_test.py --synthetic            # self-test with simulated .mat files in the same format"""
import os, sys, glob, json, csv, argparse, tempfile, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.io import loadmat, savemat
from scipy.ndimage import gaussian_filter1d
from bcisym import estimate_Q_2d, rot_err, skew_weights
from real_data_protocol import grid_from_samples_2d, ambiguity_index
from real_nomad_test import fit_decoder, whiten, r2, draw, irregular_subset, polar_profile_rel

M = 8
def load_t5(path):
    d = loadmat(path, squeeze_me=True, struct_as_record=False)["dataset"]
    g = lambda k: np.asarray(getattr(d, k))
    return dict(TX=g("TX").astype(float), cur=g("cursorPos").astype(float), tgt=g("targetPos").astype(float), onT=g("onTarget"),
                ep=np.atleast_2d(g("trialEpochs")).astype(int), ok=np.atleast_1d(g("isSuccessful")))

def prepare(s, sigma=2.0, lag=3, min_dist=60.0, stride=2, label=""):
    X = gaussian_filter1d(np.sqrt(np.maximum(s["TX"], 0) / 50.0), sigma, axis=0)
    uniq = np.unique(np.round(s["tgt"], 0), axis=0)
    idx, vi, tid, trial, outw, phase = [], [], [], [], [], []
    for i, (a, b) in enumerate(s["ep"]):
        if i < len(s["ok"]) and s["ok"][i] != 1: continue
        a, b = max(a - 1, lag), min(b, len(X))
        if b - a < 6: continue
        t = np.arange(a, b, stride); dvec = s["tgt"][t] - s["cur"][t]; dist = np.linalg.norm(dvec, axis=1)
        keep = (dist > min_dist) & (s["onT"][t] == 0); t, dvec, dist = t[keep], dvec[keep], dist[keep]
        if len(t) == 0: continue
        v = dvec / dist[:, None]; ang = np.arctan2(v[:, 1], v[:, 0]); sec = np.round(ang / (2 * np.pi / M)).astype(int) % M
        idx.append(t); vi.append(v); tid.append(sec); trial.append(np.full(len(t), i)); outw.append(np.linalg.norm(s["tgt"][t], axis=1) > 100); phase.append((t - a) / max(b - a, 1))
    idx, V, sec, trial, outw, phase = np.concatenate(idx), np.concatenate(vi), np.concatenate(tid), np.concatenate(trial), np.concatenate(outw), np.concatenate(phase)
    d = dict(X=X[idx - lag], Xall=X, V=V, tgt=sec, trial=trial, out=outw, phase=phase, m=M, n_bins=len(idx), n_unique_targets=len(uniq), freq=np.bincount(sec[outw], minlength=M) / max(outw.sum(), 1))
    print(f"  [{label}] distinct targets {len(uniq)}, bins {len(idx)}, outward-phase sector frequencies {np.round(d['freq'], 3).tolist()}, outward share {outw.mean():.2f}")
    return d

def designs_for(m, p_nat, sub):
    ds = [("pooled out+return phases, natural", p_nat, "all"), ("outward phase only, natural", p_nat, "out"), ("outward only, uniform", np.ones(m) / m, "out"),
          ("outward only, skew eps=0.4", skew_weights(m, 0.4), "out"), ("outward only, skew eps=0.8", skew_weights(m, 0.8), "out"),
          ("outward only, optimized skew (0.15 bits)", np.array([0.043, 0.098, 0.130, 0.248, 0.092, 0.096, 0.176, 0.117]), "out")]
    if sub is not None:
        w = np.zeros(m); w[sub] = 1.0; ds.append((f"outward only, irregular subset {[int(x) for x in sub]}", w / w.sum(), "out"))
    return ds

def run_pair(d1, D1, d2, designs, reps, n, bw, rng, dec1_cache):
    dec2 = np.c_[d2["X"], np.ones(len(d2["X"]))] @ D1
    pools = {"all": ([np.where(d1["tgt"] == k)[0] for k in range(M)], [np.where(d2["tgt"] == k)[0] for k in range(M)]),
             "out": ([np.where((d1["tgt"] == k) & d1["out"])[0] for k in range(M)], [np.where((d2["tgt"] == k) & d2["out"])[0] for k in range(M)])}
    rows, profs = [], {}
    for name, p, pool in designs:
        i1, i2 = pools[pool]
        p = np.where([len(i1[k]) > 5 and len(i2[k]) > 5 for k in range(M)], p, 0.0); 
        if p.sum() <= 0: continue
        pp = p / p.sum(); ent = float(-(pp[pp > 0] * np.log2(pp[pp > 0])).sum()); prof = []
        for rep in range(reps):
            a1 = draw(d1, i1, p, n, rng); a2 = draw(d2, i2, p, n, rng)
            Z1, _, _ = whiten(dec1_cache[a1]); grid = grid_from_samples_2d(Z1, noise=bw)
            Zh, _, _ = whiten(dec2[a2]); Zt, _, _ = whiten(d2["V"][a2])
            U, _, Vh = np.linalg.svd(Zh.T @ Zt); Qt = U @ Vh
            Qh, sc = estimate_Q_2d(Zh, grid, step_deg=2, return_scores=True); e = rot_err(Qh, Qt)
            Mx = Qh.T @ Qt; ang_err = float(np.degrees(np.arctan2(Mx[1, 0], Mx[0, 0]))) if np.linalg.det(Mx) > 0 else float("nan")
            rows.append(dict(design=name, entropy_bits=round(ent, 3), success=int(e < 0.3), rot_err=e, angle_err_deg=ang_err, ambiguity_index=ambiguity_index(Zh, grid)))
            prof.append(polar_profile_rel(sc, Qt))
        profs[name] = np.mean(prof, 0)
    V = d2["V"]; A, *_ = np.linalg.lstsq(np.c_[dec2, np.ones(len(dec2))], V, rcond=None)
    r2o = r2(V, np.c_[dec2, np.ones(len(dec2))] @ A); sv = np.linalg.svd(A[:2], compute_uv=False)
    Uq, _, Vq = np.linalg.svd(A[:2]); R = Uq @ Vq; ai = np.arctan2(V[:, 1], V[:, 0])
    c_raw = float(np.mean(np.cos(np.arctan2(dec2[:, 1], dec2[:, 0]) - ai))); vr = dec2 @ R; c_rot = float(np.mean(np.cos(np.arctan2(vr[:, 1], vr[:, 0]) - ai)))
    return rows, profs, dict(r2_unaligned=r2(V, dec2), r2_oracle_affine=r2o, sv1=float(sv[0]), sv2=float(sv[1]), cos_raw=c_raw, cos_after_oracle_rot=c_rot,
                             oracle_rot_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) if np.linalg.det(R) > 0 else float("nan"))

def run(mat_dir, out, folder_files, reps=40, n=1500, bw=0.2, seed=0, ref_index=0, max_pairs=None):
    rng = np.random.default_rng(seed); os.makedirs(out, exist_ok=True)
    files = sorted(folder_files)
    ok_files = []
    for f in files:
        s = load_t5(f); d = prepare(s, label=os.path.basename(f))
        if d["n_unique_targets"] == 9: ok_files.append((f, d))
    if len(ok_files) < 2: raise SystemExit("fewer than two radial-8 sessions (9 distinct targets) found")
    fref, dref = ok_files[ref_index]; D1, (r2_dec, lam) = fit_decoder(dref, rng)
    dec1 = np.c_[dref["X"], np.ones(len(dref["X"]))] @ D1
    print(f"reference {os.path.basename(fref)}: held-out R2 of intent-direction decoder = {r2_dec:.3f} (ridge {lam})")
    sub_fixed = irregular_subset(M, 5, rng)
    rows, pairs, profs_all, quality = [], [], {}, []
    date = lambda f: __import__("datetime").date(*map(int, re.findall(r"t5\.(\d+)\.(\d+)\.(\d+)", os.path.basename(f))[0]))
    for j, (f, d2) in enumerate(ok_files):
        if j == ref_index or (max_pairs and len(pairs) >= max_pairs): continue
        lag_days = (date(f) - date(fref)).days
        designs = designs_for(M, d2["freq"], sub_fixed)
        r, pr, meta = run_pair(dref, D1, d2, designs, reps, n, bw, rng, dec1)
        for x in r: x.update(session=os.path.basename(f), lag_days=lag_days, r2_unaligned=meta["r2_unaligned"])
        rows += r; pairs.append((os.path.basename(f), lag_days, meta["r2_unaligned"])); quality.append(dict(session=os.path.basename(f), lag_days=lag_days, **meta))
        for k, v in pr.items(): profs_all.setdefault(k, []).append(v)
        pooled = np.mean([x["success"] for x in r if x["design"].startswith("pooled")]); sk = np.mean([x["success"] for x in r if "optimized" in x["design"]])
        print(f"  {os.path.basename(f)} lag {lag_days:4d} d  R2 unaligned {meta['r2_unaligned']:.2f}  success pooled-phases {pooled:.2f}  outward-optimized-skew {sk:.2f}", flush=True)
    keys = list(rows[0].keys())
    with open(os.path.join(out, "real_t5_reps.csv"), "w", newline="") as f_:
        w = csv.DictWriter(f_, keys); w.writeheader(); w.writerows(rows)
    names = list(dict.fromkeys(x["design"] for x in rows)); summ = []
    for nm in names:
        r = [x for x in rows if x["design"] == nm]; sc = np.array([x["success"] for x in r])
        sess_means = [np.mean([x["success"] for x in r if x["session"] == s_]) for s_ in dict.fromkeys(x["session"] for x in r)]
        lo, hi = np.percentile([np.mean(rng.choice(sess_means, len(sess_means))) for _ in range(400)], [2.5, 97.5])
        summ.append(dict(design=nm, entropy_bits=r[0]["entropy_bits"], success=round(float(np.mean(sess_means)), 3), ci_lo=round(float(lo), 3), ci_hi=round(float(hi), 3),
                         ambiguity_index=round(float(np.mean([x["ambiguity_index"] for x in r])), 4), n_session_pairs=len(sess_means),
                         median_abs_angle_err_deg=round(float(np.nanmedian(np.abs([x["angle_err_deg"] for x in r]))), 1),
                         within15=round(float(np.nanmean(np.abs([x["angle_err_deg"] for x in r]) < 15)), 3), within30=round(float(np.nanmean(np.abs([x["angle_err_deg"] for x in r]) < 30)), 3)))
    with open(os.path.join(out, "real_t5_summary.csv"), "w", newline="") as f_:
        w = csv.DictWriter(f_, list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    with open(os.path.join(out, "real_t5_decode_quality.csv"), "w", newline="") as f_:
        w = csv.DictWriter(f_, list(quality[0].keys())); w.writeheader(); w.writerows(quality)
    print("\nGround-truth quality (how informative is the supervised alignment itself?):")
    print("  median R2 unaligned %.2f, oracle-affine %.2f; median singular values of decoded->intent map %.2f / %.2f; mean cos(angle err) raw %.2f, after oracle rotation %.2f" % tuple(np.median([q[k] for q in quality]) for k in ("r2_unaligned", "r2_oracle_affine", "sv1", "sv2", "cos_raw", "cos_after_oracle_rot")))
    json.dump(dict(reference=os.path.basename(fref), r2_decoder_heldout_ref=r2_dec, pairs=pairs, reps=reps, n=n), open(os.path.join(out, "real_t5_meta.json"), "w"), indent=1)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        ax[0].barh(range(len(summ)), [s["success"] for s in summ], xerr=[[s["success"] - s["ci_lo"] for s in summ], [s["ci_hi"] - s["success"] for s in summ]], color="#1f77b4")
        ax[0].set_yticks(range(len(summ))); ax[0].set_yticklabels([s["design"][:34] for s in summ], fontsize=7); ax[0].invert_yaxis(); ax[0].set_xlabel("fraction of resamples with correct label-free rotation (mean over sessions)")
        a = np.arange(0, 360, 2)
        for nm, v in profs_all.items(): ax[1].plot(a, np.mean(v, 0) / n, label=nm[:28])
        ax[1].set_xlabel("candidate rotation relative to true (deg)"); ax[1].set_ylabel("log-lik per sample, relative to best"); ax[1].legend(fontsize=6); ax[1].set_title("Mode-score profile (peaks away from 0 = wrong modes)")
        for nm in names[:1] + [x for x in names if "optimized" in x][:1]:
            by = {}; [by.setdefault(x["lag_days"], []).append(x["success"]) for x in rows if x["design"] == nm]
            L = sorted(by); ax[2].plot(L, [np.mean(by[l]) for l in L], "o-", label=nm[:28])
        ax[2].set_xlabel("days since reference session"); ax[2].set_ylabel("success"); ax[2].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(os.path.join(out, "real_t5.png"), dpi=140)
    except Exception as e: print("plot failed:", e)
    run.ok_files = ok_files
    return summ


def cv_predictions(d, rng, lam, folds=5):
    A = np.c_[d["X"], np.ones(len(d["X"]))]; trials = np.unique(d["trial"]); rng.shuffle(trials); pred = np.zeros_like(d["V"])
    for part in np.array_split(trials, folds):
        te = np.isin(d["trial"], part); R = lam * np.eye(A.shape[1]); R[-1, -1] = 0
        W = np.linalg.solve(A[~te].T @ A[~te] + R, A[~te].T @ d["V"][~te]); pred[te] = A[te] @ W
    return pred

def run_semireal(ok_files, out, reps=40, n=1500, bw=0.2, seed=1, ref_index=0):
    """Semi-real test: each session's 2-D latent = cross-validated within-session decoder output (a faithful intent-space latent from REAL neural data).
    A known random rotation/reflection is imposed on the later session; the label-free estimator must recover it from the reference session's latent distribution.
    Isolates 'real distribution shape and noise' from 'drift is not a rotation'."""
    rng = np.random.default_rng(seed); fref, dref = ok_files[ref_index]; _, (r2_ref, lam) = fit_decoder(dref, rng)
    P = {f: cv_predictions(d, rng, lam) for f, d in ok_files}; r2s = {f: r2(d["V"], P[f]) for f, d in ok_files}
    print(f"\nSEMI-REAL TEST: within-session cross-validated R2 of the 2-D latent: median {np.median(list(r2s.values())):.2f}, min {min(r2s.values()):.2f}, max {max(r2s.values()):.2f}")
    sub = irregular_subset(M, 5, rng); rows = []
    for j, (f, d2) in enumerate(ok_files):
        if j == ref_index: continue
        pools = {"all": ([np.where(dref["tgt"] == k)[0] for k in range(M)], [np.where(d2["tgt"] == k)[0] for k in range(M)]),
                 "out": ([np.where((dref["tgt"] == k) & dref["out"])[0] for k in range(M)], [np.where((d2["tgt"] == k) & d2["out"])[0] for k in range(M)])}
        for name, p, pool in designs_for(M, d2["freq"], sub):
            i1, i2 = pools[pool]; p = np.where([len(i1[k]) > 5 and len(i2[k]) > 5 for k in range(M)], p, 0.0)
            if p.sum() <= 0: continue
            ok = []
            for rep in range(reps):
                a1 = draw(dref, i1, p, n, rng); a2 = draw(d2, i2, p, n, rng)
                Z1, _, _ = whiten(P[fref][a1]); grid = grid_from_samples_2d(Z1, noise=bw); Z2, _, _ = whiten(P[f][a2])
                ph = rng.uniform(0, 2 * np.pi); sg = rng.choice([1, -1]); Q = np.array([[np.cos(ph), -np.sin(ph) * sg], [np.sin(ph), np.cos(ph) * sg]])
                ok.append(int(rot_err(estimate_Q_2d(Z2 @ Q.T, grid, step_deg=2), Q) < 0.3))
            rows.append(dict(design=name, session=os.path.basename(f), success=float(np.mean(ok))))
    names = list(dict.fromkeys(x["design"] for x in rows)); summ = []
    for nm in names:
        sm = [x["success"] for x in rows if x["design"] == nm]; lo, hi = np.percentile([np.mean(rng.choice(sm, len(sm))) for _ in range(400)], [2.5, 97.5])
        summ.append(dict(design=nm, success=round(float(np.mean(sm)), 3), ci_lo=round(float(lo), 3), ci_hi=round(float(hi), 3), n_sessions=len(sm), r2_latent_median=round(float(np.median(list(r2s.values()))), 3)))
        print(f"  {nm:55s} success {summ[-1]['success']:.2f}  [{summ[-1]['ci_lo']:.2f}, {summ[-1]['ci_hi']:.2f}]")
    with open(os.path.join(out, "real_t5_semireal_summary.csv"), "w", newline="") as f_:
        w = csv.DictWriter(f_, list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    return summ

def make_synthetic(dirpath, n_sessions=4, seed=0, drift=(0.3, 0.9)):
    rng = np.random.default_rng(seed); os.makedirs(dirpath, exist_ok=True)
    ang = np.arange(8) * np.pi / 4; outer = np.c_[409 * np.cos(ang), 409 * np.sin(ang)]; outer[np.abs(outer) < 1] = 0
    W = rng.normal(size=(192, 2)) * 0.8; b = np.log(0.08)
    for s in range(n_sessions):
        if s: th = rng.uniform(*drift); c, sn = np.cos(th), np.sin(th); W = (W @ np.array([[c, -sn], [sn, c]])) * (1 + 0.1 * rng.normal(size=(192, 1))) + 0.1 * rng.normal(size=(192, 2))
        legs = []; pos = np.zeros(2); cur = np.zeros((0, 2)); tg = np.zeros((0, 2)); ep = []; T = 0
        for k in range(150):
            target = np.zeros(2) if k % 2 else outer[rng.integers(8)]
            prof = (1 - np.cos(np.linspace(0, np.pi, 60))) / 2; path = pos + np.outer(prof, target - pos)
            cur = np.vstack([cur, path]); tg = np.vstack([tg, np.tile(target, (60, 1))]); ep.append((T + 1, T + 60)); T += 60; pos = target
        vel = np.gradient(cur, axis=0); intent = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9)
        TX = rng.poisson(np.exp(b + 3.0 * intent @ W.T * np.linalg.norm(vel, axis=1, keepdims=True) / 25 + 0.2 * intent @ W.T)).astype(np.uint16) * 50
        ds = dict(blockNums=np.ones(T, np.uint8), cursorPos=cur, targetPos=tg.astype(np.int16), onTarget=np.zeros(T, np.uint8), TX=TX, trialEpochs=np.array(ep, np.int32), isSuccessful=np.ones(len(ep), np.uint8))
        savemat(os.path.join(dirpath, f"t5.2021.0{4 + s}.0{1 + s}.mat"), {"dataset": ds})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--out", default="results/real_t5"); ap.add_argument("--folder", default="new")
    ap.add_argument("--reps", type=int, default=40); ap.add_argument("--n", type=int, default=1500); ap.add_argument("--bw", type=float, default=0.2)
    ap.add_argument("--max-pairs", type=int, default=None); ap.add_argument("--mat-dir", default=None); ap.add_argument("--semi-real", action="store_true"); ap.add_argument("--synthetic", action="store_true"); a = ap.parse_args()
    if a.synthetic:
        tmp = tempfile.mkdtemp(); make_synthetic(tmp); files = glob.glob(os.path.join(tmp, "t5.*.mat"))
    else:
        if a.mat_dir: cands = [a.mat_dir]
        else: cands = sorted(glob.glob(os.path.join(a.data_dir, "**", "raw_data", a.folder), recursive=True))
        print("raw_data folders searched:", cands)
        files = sorted({f for c in cands for f in glob.glob(os.path.join(c, "**", "t5.*.mat"), recursive=True)})
        print(len(files), "session files found")
        if not files:
            print("No t5.*.mat files found. Top-level contents of", a.data_dir, ":", sorted(os.listdir(a.data_dir))[:30])
            print("Hint: run   !find <data dir> -name 't5.2021*.mat' | head   and pass the folder with --mat-dir")
            raise SystemExit(1)
    run(None, a.out, files, reps=a.reps, n=a.n, bw=a.bw, max_pairs=a.max_pairs)
    if a.semi_real: run_semireal(run.ok_files, a.out, reps=a.reps, n=a.n, bw=a.bw)
