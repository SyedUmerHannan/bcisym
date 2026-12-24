"""E5c: why does the irregular layout fail when visit frequencies change? Separate the whitening-distortion effect from the weight-mismatch effect.
 (1) own-whitening, fixed weights   (what a real pipeline does)
 (2) design-whitening, fixed weights (only weights mismatched; not available in practice)
 (3) design-whitening, weight-free EM
 (4) own-whitening, oracle density (grid built from the changed law itself)  -> results/e5c_diagnose.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
rng = np.random.default_rng(91); TR, n = 60, 400
def rand_Q():
    ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); return np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
d = Design2D(irregular_angles(8, 5)); g, cg = make_grid_2d(d), make_comp_grid_2d(d)
with open("results/e5c_diagnose.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["sigma_f", "case", "success"])
    for sf in (0.25, 0.5, 1.0):
        res = {k: 0 for k in ("1 own-whitening, fixed weights", "2 design-whitening, fixed weights", "3 design-whitening, weight-free", "4 own-whitening, oracle density")}
        for t in range(TR):
            wts = d.p * np.exp(sf * rng.normal(size=len(d.p))); td = Design2D(d.a, wts, kappa=d.kappa, n_norm=100_000, seed=t)
            Q = rand_Q(); U = td._sample_u(n, rng)
            Zown = (U - td.mu) @ td.Wh.T; Zdes = (U - d.mu) @ d.Wh.T
            noise = 0.1 * rng.normal(size=(n, 2))
            res["1 own-whitening, fixed weights"] += rot_err(estimate_Q_2d(Zown @ Q.T + noise, g), Q) < 0.3
            res["2 design-whitening, fixed weights"] += rot_err(estimate_Q_2d(Zdes @ Q.T + noise, g), Q) < 0.3
            res["3 design-whitening, weight-free"] += rot_err(estimate_Q_2d_wfree(Zdes @ Q.T + noise, cg), Q) < 0.3
            res["4 own-whitening, oracle density"] += rot_err(estimate_Q_2d(Zown @ Q.T + noise, make_grid_2d(td)), Q) < 0.3
        for k, v in res.items(): w.writerow([sf, k, round(v / TR, 3)]); print(sf, k, round(v / TR, 3), flush=True)
