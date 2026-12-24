"""EXPERIMENTAL - FAILED SIMULATED VALIDATION (see README.md in this folder); not recommended for real data.
Higher-dimensional version of the T5 end-to-end test: label-free DECODER ADAPTATION in a k-D latent (DAD-style), real drift, no labels in the adaptation step.
Per session: latent = projection of smoothed spikes onto the REFERENCE session's top-k PCs (shared channel space, no labels). Reference session: ridge decoder latent -> intent.
Later session: learn a k x 2 readout W by EM / self-training against the KNOWN design mixture (target directions and visit frequencies of the emulated design; soft-assign outputs to design directions, refit by ridge). Two ways to start the optimisation: (a) 'continuity' = from the reference decoder; (b) 'initialisation-free' = best of several random starts. Scoring only (labels): R2 against intent.
Baselines: reference decoder unchanged; supervised re-fit in the later session (upper bound, in-sample). Designs emulated by resampling real bins by direction as in real_t5_test.py.
Mechanism prediction: (b) depends on the symmetry of the design (symmetric designs have equivalent modes), (a) need not.
Usage: python experiments/real_t5_manifold.py --data-dir BCI/data --out BCI/results/real_t5_manifold [--k 8] [--reps 3] [--n 1000] [--max-pairs N]
       python experiments/real_t5_manifold.py --synthetic"""
import os, sys, glob, csv, argparse, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from real_t5_test import load_t5, prepare, designs_for, make_synthetic, M
from real_nomad_test import whiten, r2, draw, irregular_subset

def pca_basis(Xall, k):
    mu = Xall.mean(0); _, _, Vt = np.linalg.svd(Xall - mu, full_matrices=False); return mu, Vt[:k].T

def em_adapt(Zs_w, p, W0, rng, n_random=8, iters=30, kappa=10.0, lam=50.0):
    """Self-training / EM decoder adaptation with the KNOWN design mixture (directions alpha_q = q*2pi/M, visit frequencies p): centre the session latent, centre the outputs on the
    design's mean intent, soft-assign output directions to the design directions, refit the k x 2 readout by ridge regression to the expected unit vector, repeat.
    Returns the readout with the best mixture log-likelihood among the starts."""
    n, k = Zs_w.shape; al = np.arange(M) * 2 * np.pi / M; U = np.c_[np.cos(al), np.sin(al)]; pq = p / p.sum(); use = pq > 0
    mu_d = (pq[:, None] * U).sum(0); Zc = Zs_w - Zs_w.mean(0); G = np.linalg.inv(Zc.T @ Zc + lam * np.eye(k)) @ Zc.T
    def estep(W):
        O = Zc @ W + mu_d; th = np.arctan2(O[:, 1], O[:, 0]); lw = np.log(np.where(use, pq, 1e-300))[None] + kappa * np.cos(th[:, None] - al[None])
        lw -= lw.max(1, keepdims=True); R = np.exp(lw); return R / R.sum(1, keepdims=True), th
    def fit(W):
        for _ in range(iters):
            R, _ = estep(W); T = R @ U; W = G @ (T - T.mean(0))
        _, th = estep(W); ll = np.log((np.where(use, pq, 0)[None] * np.exp(4.0 * (np.cos(th[:, None] - al[None]) - 1))).sum(1) + 1e-300).mean()
        return W, ll
    res = {"continuity": fit(W0)}; best = (None, -np.inf)
    for _ in range(n_random):
        W, ll = fit(rng.normal(size=(k, 2)) / np.sqrt(k))
        if ll > best[1]: best = (W, ll)
    res["free"] = best; return res

def out_to_velocity(O, Vref_stats):
    C = np.cov(O.T) + 1e-9 * np.eye(2); ev, U = np.linalg.eigh(C); Oh = (O - O.mean(0)) @ (U @ np.diag(ev ** -0.5) @ U.T)
    mu, S12 = Vref_stats; return Oh @ S12 + mu

def run(files, out, k=8, reps=3, n=1000, seed=0, max_pairs=None, bw=0.2):
    rng = np.random.default_rng(seed); os.makedirs(out, exist_ok=True); ok = []
    for f in sorted(files):
        d = prepare(load_t5(f), label=os.path.basename(f))
        if d["n_unique_targets"] == 9: ok.append((f, d))
    if len(ok) < 2: raise SystemExit("fewer than two radial-8 sessions found")
    fref, dref = ok[0]; mu_r, B_r = pca_basis(dref["Xall"], k); Zr_all = (dref["X"] - mu_r) @ B_r
    sub = irregular_subset(M, 5, rng); keep = ("outward phase only, natural", "outward only, uniform", "outward only, skew eps=0.8", "outward only, irregular"); rows = []; t0 = time.time()
    for j, (f, d2) in enumerate(ok[1:]):
        if max_pairs and j >= max_pairs: break
        Zs_all = (d2["X"] - mu_r) @ B_r
        i1 = [np.where((dref["tgt"] == q) & dref["out"])[0] for q in range(M)]; i2 = [np.where((d2["tgt"] == q) & d2["out"])[0] for q in range(M)]
        for name, p, pool in designs_for(M, d2["freq"], sub):
            if pool != "out" or not name.startswith(keep): continue
            p = np.where([len(i1[q]) > 5 and len(i2[q]) > 5 for q in range(M)], p, 0.0)
            if p.sum() <= 0: continue
            for rep in range(reps):
                a1, a2 = draw(dref, i1, p, n, rng), draw(d2, i2, p, n, rng)
                Zr_w, mr, Sr = whiten(Zr_all[a1]); Vr = dref["V"][a1]; Vt = d2["V"][a2]
                Ar = np.c_[Zr_w, np.ones(len(Zr_w))]; Wd = np.linalg.solve(Ar.T @ Ar + 1.0 * np.eye(k + 1), Ar.T @ Vr)
                Zs_raw = Zs_all[a2]; pred_ref = np.c_[(Zs_raw - mr) @ np.linalg.inv(Sr).T, np.ones(len(Zs_raw))] @ Wd          # reference decoder unchanged
                Zs_w = (Zs_raw - mr) @ np.linalg.inv(Sr).T          # reference whitening: the reference decoder applies unchanged in these coordinates
                ev, U = np.linalg.eigh(np.cov(Vr.T)); vstats = (Vr.mean(0), U @ np.diag(ev ** 0.5) @ U.T)
                ad = em_adapt(Zs_w, p, Wd[:k], rng)
                As = np.c_[Zs_raw, np.ones(len(Zs_raw))]; Wsup = np.linalg.solve(As.T @ As + 10.0 * np.eye(k + 1), As.T @ Vt)
                rows.append(dict(session=os.path.basename(f), design=name, rep=rep, r2_reference_decoder=r2(Vt, pred_ref),
                                 r2_adapt_continuity=r2(Vt, out_to_velocity(Zs_w @ ad["continuity"][0], vstats)), r2_adapt_free=r2(Vt, out_to_velocity(Zs_w @ ad["free"][0], vstats)),
                                 r2_supervised_refit=r2(Vt, As @ Wsup), ll_continuity=ad["continuity"][1], ll_free=ad["free"][1]))
        print(f"  {os.path.basename(f)}: done ({time.time() - t0:.0f}s)", flush=True)
    names = list(dict.fromkeys(x["design"] for x in rows)); summ = []
    cols = ["r2_reference_decoder", "r2_adapt_continuity", "r2_adapt_free", "r2_supervised_refit"]
    for nm in names:
        r = [x for x in rows if x["design"] == nm]; sess = list(dict.fromkeys(x["session"] for x in r)); s = dict(design=nm, n_sessions=len(sess), k=k)
        for c in cols: s[c] = round(float(np.mean([x[c] for x in r])), 3)
        for c in ("r2_adapt_continuity", "r2_adapt_free"):
            g = [np.mean([x[c] - x["r2_reference_decoder"] for x in r if x["session"] == q]) for q in sess]
            lo, hi = np.percentile([np.mean(rng.choice(g, len(g))) for _ in range(400)], [2.5, 97.5]); s[c.replace("r2_", "gain_")] = round(float(np.mean(g)), 3); s[c.replace("r2_", "gain_") + "_ci"] = f"[{lo:+.3f}, {hi:+.3f}]"
        summ.append(s); print(f"  {nm:46s} " + "  ".join(f"{c[3:]}={s[c]:.2f}" for c in cols))
    with open(os.path.join(out, "real_t5_manifold_reps.csv"), "w", newline="") as f_:
        w = csv.DictWriter(f_, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, "real_t5_manifold_summary.csv"), "w", newline="") as f_:
        w = csv.DictWriter(f_, list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    return summ

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--out", default="results/real_t5_manifold"); ap.add_argument("--folder", default="new")
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--mat-dir", default=None); ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--synthetic-drift", default="0.3,0.9"); a = ap.parse_args()
    if a.synthetic: tmp = tempfile.mkdtemp(); make_synthetic(tmp, drift=tuple(float(x) for x in a.synthetic_drift.split(','))); files = glob.glob(os.path.join(tmp, "t5.*.mat"))
    else:
        cands = [a.mat_dir] if a.mat_dir else sorted(glob.glob(os.path.join(a.data_dir, "**", "raw_data", a.folder), recursive=True))
        files = sorted({f for c in cands for f in glob.glob(os.path.join(c, "**", "t5.*.mat"), recursive=True)}); print(len(files), "session files found")
        if not files: raise SystemExit("no t5.*.mat files found; pass --mat-dir")
    run(files, a.out, k=a.k, reps=a.reps, n=a.n, max_pairs=a.max_pairs)
