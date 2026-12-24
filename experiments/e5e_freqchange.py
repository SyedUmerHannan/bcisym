"""E5e: visit-frequency change with many independent perturbation draws (20 draws x 20 trials per cell) and bootstrap intervals over draws. -> results/e5e_freqchange.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
rng = np.random.default_rng(55); DRAWS, TR, n = 20, 20, 400
D = {"Regular, uniform": Design2D(regular_angles(8)), "Irregular geometry": Design2D(irregular_angles(8, 5)), "Regular, skew eps=0.3": Design2D(regular_angles(8), skew_weights(8, 0.3))}
grids = {k: make_grid_2d(v) for k, v in D.items()}
with open("results/e5e_freqchange.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "sigma", "mean", "ci_lo", "ci_hi", "draws"])
    for name, d in D.items():
        for sg in (0.0, 0.25, 0.5, 1.0):
            per = []
            for k in range(DRAWS if sg > 0 else 1):
                td = d if sg == 0 else Design2D(d.a, d.p * np.exp(sg * rng.normal(size=len(d.p))), kappa=d.kappa, n_norm=100_000, seed=k)
                ok = 0
                for _ in range(TR if sg > 0 else 100):
                    ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); Q = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
                    Z = td.sample_z(n, rng); ok += rot_err(estimate_Q_2d(Z @ Q.T + 0.1 * rng.normal(size=Z.shape), grids[name], step_deg=2), Q) < 0.3
                per.append(ok / (TR if sg > 0 else 100))
            per = np.array(per); lo, hi = np.percentile([np.mean(rng.choice(per, len(per))) for _ in range(500)], [2.5, 97.5])
            w.writerow([name, sg, f"{per.mean():.3f}", f"{lo:.3f}", f"{hi:.3f}", len(per)]); f.flush(); print(name, sg, round(per.mean(), 3), round(lo, 3), round(hi, 3), flush=True)
