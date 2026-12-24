"""E3: day-to-day arbitrary latent rotation (re-implant / overnight shift) + additive drift, full pipeline from channel data x.
Label-free self-calibration under three designs vs second-order-only vs supervised recalibration. -> results/e3_sessions.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
from bcisym.designs import Design2D

N, d, sig, DAYS, n_unl = 64, 2, 1.0, 150, 300
rng = np.random.default_rng(31)

def day_data(W, design, n):
    Z = design.sample_z(n, rng)
    return Z @ W.T + sig * rng.normal(size=(n, W.shape[0])) + 0.5, Z       # constant baseline offset removed by centering

def gram(X, dd):
    S = np.cov(X, rowvar=False); w, U = np.linalg.eigh(S); i = np.argsort(w)[::-1]; w, U = w[i], U[:, i]
    s2 = w[dd:].mean(); return U[:, :dd] * np.sqrt(np.maximum(w[:dd] - s2, 0))

def sup_decoder(W, design, L, lam):
    X, Z = day_data(W, design, L); X = X - X.mean(0); Zc = Z - Z.mean(0)
    return np.linalg.solve(X.T @ X + lam * np.eye(N), X.T @ Zc).T

designs = {"regular uniform (8)": Design2D(regular_angles(8)),
           "irregular geometry (8)": Design2D(irregular_angles(8, 5)),
           "regular + freq skew 0.3 (8)": Design2D(regular_angles(8), skew_weights(8, 0.3))}
grids = {k: make_grid_2d(v) for k, v in designs.items()}
rec = {}
W0 = rng.normal(size=(N, d)) / np.sqrt(d) * 2.0
W = W0.copy()
for day in range(DAYS):
    W = W + 0.05 * rng.normal(size=(N, d)) / np.sqrt(d)
    ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1])
    Qd = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
    Wd = W @ Qd                                                          # arbitrary latent rotation/reflection today
    for name, dz in designs.items():
        X, _ = day_data(Wd, dz, n_unl); Xc = X - X.mean(0)
        Wt = gram(X, d); Zh = Xc @ np.linalg.pinv(Wt).T
        Qh = estimate_Q_2d(Zh, grids[name])
        D = Qh.T @ np.linalg.pinv(Wt)
        rec.setdefault(("label-free, " + name, 0), []).append(np.linalg.norm(D @ Wd - np.eye(d)))
    Xs, _ = day_data(Wd, designs["irregular geometry (8)"], n_unl); Wt = gram(Xs, d)
    D = np.linalg.pinv(Wt)                                               # second-order only: arbitrary Q (identity guess)
    rec.setdefault(("second-order only", 0), []).append(np.linalg.norm(D @ Wd - np.eye(d)))
    for L in (10, 20, 50, 100, 200):
        best = min(np.linalg.norm(sup_decoder(Wd, designs["irregular geometry (8)"], L, lam) @ Wd - np.eye(d)) for lam in (0.1, 1.0, 10.0, 100.0))
        rec.setdefault(("supervised daily recal", L), []).append(best)
with open("results/e3_sessions.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "labels_per_day", "mean_err", "median_err", "frac_catastrophic_gt_0.5", "days"])
    for (m, L), v in rec.items():
        v = np.array(v); w.writerow([m, L, f"{v.mean():.4f}", f"{np.median(v):.4f}", f"{(v > 0.5).mean():.3f}", len(v)])
        print(m, L, round(v.mean(), 3), round(np.median(v), 3), round((v > 0.5).mean(), 3))
