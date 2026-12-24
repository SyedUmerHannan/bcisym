"""E16: composite layouts when the user's visit frequencies change (protocol of e5e: n=400, 20 draws x 20 trials).
Frequencies are perturbed within each context (contexts stay equally long); whitening uses the pooled changed data. -> results/e16_composite_freq.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
from bcisym.composite import *

with open("results/e16_composite_freq.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "sigma", "mean", "ci_lo", "ci_hi", "draws"])
    for pi, (m, n) in enumerate([(3, 4), (4, 5)]):
        nom = [Design2D(regular_angles(m), seed=0), Design2D(regular_angles(n, np.deg2rad(90.0 / np.lcm(m, n))), seed=0)]
        grids = [make_grid_2d(d) for d in nom]
        for si, sg in enumerate((0.0, 0.25, 0.5, 1.0)):
            nd, tr = (20, 20) if sg > 0 else (1, 100); per = []
            for k in range(nd):
                xr = np.random.default_rng([655, pi, si, k]); rng = np.random.default_rng([656, pi, si, k])
                td = [Design2D(d.a, d.p * np.exp(sg * xr.normal(size=len(d.p))), n_norm=100_000, seed=0) for d in nom]
                U = np.vstack([d._sample_u(200_000, np.random.default_rng(3)) for d in td])
                mu = U.mean(0); ev, V = np.linalg.eigh(np.cov(U.T)); Wh = V @ np.diag(ev ** -0.5) @ V.T
                ok = 0
                for _ in range(tr):
                    Q = orth(rng.uniform(0, 360), rng.choice([1, -1])); counts = rng.multinomial(400, [0.5, 0.5])
                    Zs = [(d._sample_u(c, rng) - mu) @ Wh.T @ Q.T + 0.1 * rng.normal(size=(c, 2)) for d, c in zip(td, counts)]
                    ok += rot_err(estimate_Q_joint(Zs, grids), Q) < 0.3
                per.append(ok / tr)
            per = np.array(per); b = np.random.default_rng(9).choice(len(per), (2000, len(per))); lo, hi = np.percentile(per[b].mean(1), [2.5, 97.5])
            w.writerow([f"{m}+{n}", sg, f"{per.mean():.3f}", f"{lo:.3f}", f"{hi:.3f}", len(per)]); f.flush(); print(m, n, sg, per.mean().round(3), lo.round(3), hi.round(3), flush=True)
