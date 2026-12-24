"""Step 2 diagnostic: in WHICH latent space is day-to-day drift in T5 close to an orthogonal map?
For each reference/later session pair and each latent type and dimension k, a map from the later session's latent to the reference latent is fitted on condition-averaged
(direction x movement-phase) means of TRAINING trials, and the reference decoder (latent -> intent) is applied to HELD-OUT trials of the later session after
  (i) no map, (ii) the best orthogonal map (Procrustes), (iii) the best general linear map (ridge). A within-session cross-validated decoder gives the ceiling.
If R2(orthogonal) is close to R2(general linear) and well above R2(no map) in some (latent type, k), an orthogonal-drift model is plausible there and label-free alignment is worth attempting in that space.
Labels are used here only for diagnosis.
Latent types: shared_raw  (reference-session PCs applied to both sessions, no whitening)
              shared_white (same, then each session whitened)
              own_white   (each session's own PCs, whitened)
Usage: python experiments/t5_orthogonality_diagnostic.py --data-dir BCI/data --out BCI/results/t5_orthogonality [--ks 2 4 6 8] [--max-pairs N]
       python experiments/t5_orthogonality_diagnostic.py --synthetic"""
import os, sys, glob, csv, argparse, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from real_t5_test import load_t5, prepare, make_synthetic, M
from real_nomad_test import r2

NPH = 5
def pca(Xall, k):
    mu = Xall.mean(0); _, _, Vt = np.linalg.svd(Xall - mu, full_matrices=False); return mu, Vt[:k].T
def whiten_fit(Z):
    mu = Z.mean(0); w, U = np.linalg.eigh(np.cov(Z.T) + 1e-9 * np.eye(Z.shape[1])); return mu, U @ np.diag(w ** -0.5) @ U.T
def cond_idx(d, mask):
    ph = np.minimum((d["phase"] * NPH).astype(int), NPH - 1); return np.where(mask, d["tgt"] * NPH + ph, -1)
def cond_means(Z, c):
    out = np.full((M * NPH, Z.shape[1]), np.nan)
    for q in range(M * NPH):
        s = c == q
        if s.sum() >= 3: out[q] = Z[s].mean(0)
    return out
def ridge(A, B, lam): return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)

def latents(kind, k, dref, dsess):
    if kind == "own_white":
        (mr, Br), (ms, Bs) = pca(dref["Xall"], k), pca(dsess["Xall"], k)
    else:
        mr, Br = pca(dref["Xall"], k); ms, Bs = mr, Br
    Zr, Zs = (dref["X"] - mr) @ Br, (dsess["X"] - ms) @ Bs
    if kind in ("shared_white", "own_white"):
        o = dref["out"]; mur, Wr = whiten_fit(Zr[o]); mus, Ws = whiten_fit(Zs[dsess["out"]]); Zr, Zs = (Zr - mur) @ Wr, (Zs - mus) @ Ws
    return Zr, Zs

def run(files, out, ks=(2, 4, 6, 8), max_pairs=None, seed=0, kinds=("shared_raw", "shared_white", "own_white"), reps=3):
    rng = np.random.default_rng(seed); os.makedirs(out, exist_ok=True); ok = []
    for f in sorted(files):
        d = prepare(load_t5(f), label=os.path.basename(f))
        if d["n_unique_targets"] == 9: ok.append((f, d))
    if len(ok) < 2: raise SystemExit("fewer than two radial-8 sessions found")
    fref, dref = ok[0]; rows = []
    for j, (f, d2) in enumerate(ok[1:]):
        if max_pairs and j >= max_pairs: break
        for kind in kinds:
            for k in ks:
                Zr, Zs = latents(kind, k, dref, d2); o1, o2 = dref["out"], d2["out"]
                cr = cond_idx(dref, o1); Mr = cond_means(Zr, cr)
                Ar = np.c_[Zr[o1], np.ones(o1.sum())]; Wd = ridge(Ar, dref["V"][o1], 1.0)
                trials = np.unique(d2["trial"][o2])
                for rep in range(reps):
                    rng.shuffle(trials); tr_t = set(trials[: len(trials) // 2].tolist()); tr = np.array([t in tr_t for t in d2["trial"]]) & o2; te = (~np.array([t in tr_t for t in d2["trial"]])) & o2
                    Ms = cond_means(Zs, cond_idx(d2, tr)); ok_c = ~np.isnan(Mr).any(1) & ~np.isnan(Ms).any(1)
                    A_, B_ = Ms[ok_c] - Ms[ok_c].mean(0), Mr[ok_c] - Mr[ok_c].mean(0)
                    U, _, Vh = np.linalg.svd(A_.T @ B_); O = U @ Vh; L = ridge(A_, B_, 1e-3 * np.linalg.norm(A_) ** 2 / k)
                    sv = np.linalg.svd(L, compute_uv=False); cs, cr_ = Zs[tr].mean(0), Zr[o1].mean(0)
                    def dec(map_): Zm = (Zs[te] - cs) @ map_ + cr_; return r2(d2["V"][te], np.c_[Zm, np.ones(te.sum())] @ Wd)
                    # within-session ceiling (train half -> test half)
                    At = np.c_[Zs[tr], np.ones(tr.sum())]; Wc = ridge(At, d2["V"][tr], 1.0); ceil = r2(d2["V"][te], np.c_[Zs[te], np.ones(te.sum())] @ Wc)
                    rows.append(dict(session=os.path.basename(f), kind=kind, k=k, rep=rep, r2_nomap=dec(np.eye(k)), r2_orthogonal=dec(O), r2_linear=dec(L), r2_ceiling=ceil, sv_ratio=float(sv[-1] / sv[0]), n_cond=int(ok_c.sum())))
        print(f"  {os.path.basename(f)} done", flush=True)
    with open(os.path.join(out, "t5_orthogonality_reps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summ = []
    for kind in kinds:
        for k in ks:
            r = [x for x in rows if x["kind"] == kind and x["k"] == k]; sess = list(dict.fromkeys(x["session"] for x in r)); s = dict(kind=kind, k=k, n_sessions=len(sess))
            for c in ("r2_nomap", "r2_orthogonal", "r2_linear", "r2_ceiling", "sv_ratio"):
                per = [np.mean([x[c] for x in r if x["session"] == q]) for q in sess]; lo, hi = np.percentile([np.mean(rng.choice(per, len(per))) for _ in range(400)], [2.5, 97.5])
                s[c] = round(float(np.mean(per)), 3); s[c + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"
            summ.append(s); print(f"  {kind:13s} k={k}: no map {s['r2_nomap']:.2f}  orthogonal {s['r2_orthogonal']:.2f}  linear {s['r2_linear']:.2f}  ceiling {s['r2_ceiling']:.2f}  sv ratio {s['sv_ratio']:.2f}")
    with open(os.path.join(out, "t5_orthogonality_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.4), sharey=True)
        for a_, kind in zip(np.atleast_1d(ax), kinds):
            for c, col, lab in (("r2_nomap", "#999999", "no map"), ("r2_orthogonal", "#1b5e9e", "orthogonal"), ("r2_linear", "#c0392b", "general linear"), ("r2_ceiling", "k", "within-session ceiling")):
                a_.plot(ks, [next(x[c] for x in summ if x["kind"] == kind and x["k"] == k) for k in ks], "o-", color=col, label=lab)
            a_.set_title(kind); a_.set_xlabel("latent dimension k"); a_.axhline(0, color="k", lw=0.4)
        np.atleast_1d(ax)[0].set_ylabel("held-out R2 of reference decoder"); np.atleast_1d(ax)[-1].legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(out, "t5_orthogonality.png"), dpi=140)
    except Exception as e: print("plot failed", e)
    return summ

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--out", default="results/t5_orthogonality"); ap.add_argument("--folder", default="new")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6, 8]); ap.add_argument("--max-pairs", type=int, default=None); ap.add_argument("--mat-dir", default=None); ap.add_argument("--synthetic", action="store_true"); a = ap.parse_args()
    if a.synthetic: tmp = tempfile.mkdtemp(); make_synthetic(tmp, n_sessions=4, drift=(0.1, 0.3)); files = glob.glob(os.path.join(tmp, "t5.*.mat"))
    else:
        cands = [a.mat_dir] if a.mat_dir else sorted(glob.glob(os.path.join(a.data_dir, "**", "raw_data", a.folder), recursive=True))
        files = sorted({f for c in cands for f in glob.glob(os.path.join(c, "**", "t5.*.mat"), recursive=True)}); print(len(files), "session files found")
        if not files: raise SystemExit("no t5.*.mat files found; pass --mat-dir")
    run(files, a.out, ks=tuple(a.ks), max_pairs=a.max_pairs)
