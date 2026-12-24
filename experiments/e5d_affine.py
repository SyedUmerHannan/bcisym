"""E5d: affine-refined alignment under changed visit frequencies (whitening distortion). Success = RMSE of recovered reference-frame intent < 0.35.
-> results/e5d_affine.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
from bcisym.align import estimate_affine_2d
rng = np.random.default_rng(101); TR, n = 40, 400
def rand_Q():
    ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); return np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
d = Design2D(irregular_angles(8, 5)); g = make_grid_2d(d)
with open("results/e5d_affine.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["freq_change_sigma", "estimator", "success", "median_rmse"])
    for sf in (0.0, 0.25, 0.5, 1.0):
        res = {"orthogonal only": [], "affine-refined": []}
        for t in range(TR):
            td = d if sf == 0 else Design2D(d.a, d.p * np.exp(sf * rng.normal(size=len(d.p))), kappa=d.kappa, n_norm=100_000, seed=t)
            Q = rand_Q(); U = td._sample_u(n, rng); Zown = (U - td.mu) @ td.Wh.T; Zref = (U - d.mu) @ d.Wh.T
            Zh = Zown @ Q.T + 0.1 * rng.normal(size=(n, 2))
            Qh = estimate_Q_2d(Zh, g); res["orthogonal only"].append(np.sqrt(np.mean(np.sum((Zh @ Qh - Zref) ** 2, 1))))
            fmap, _ = estimate_affine_2d(Zh, g); res["affine-refined"].append(np.sqrt(np.mean(np.sum((fmap(Zh) - Zref) ** 2, 1))))
        for k, v in res.items():
            v = np.array(v); w.writerow([sf, k, round(float((v < 0.35).mean()), 3), round(float(np.median(v)), 3)]); print(sf, k, round(float((v < 0.35).mean()), 3), round(float(np.median(v)), 3), flush=True)
