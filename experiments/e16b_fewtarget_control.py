"""E16b: control for E16 - single irregular layouts with few targets under the same frequency changes. -> results/e16b_fewtarget_control.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *

def min_gap(a):
    s = np.sort(a % (2 * np.pi)); return np.degrees(np.diff(np.r_[s, s[0] + 2 * np.pi]).min())

with open("results/e16b_fewtarget_control.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["m", "layout_seed", "sigma", "mean", "draws", "angles_deg"])
    for m in (3, 4, 5):
        for ls in (5, 1, 2):                       # three jittered layouts per size; seed 5 is the paper's choice
            d = Design2D(irregular_angles(m, ls)); g = make_grid_2d(d)
            for si, sg in enumerate((0.0, 0.25, 0.5, 1.0)):
                nd, tr = (20, 20) if sg > 0 else (1, 100); per = []
                for k in range(nd):
                    xr = np.random.default_rng([755, m, si, k]); rng = np.random.default_rng([756, m, ls, si, k])
                    td = d if sg == 0 else Design2D(d.a, d.p * np.exp(sg * xr.normal(size=m)), n_norm=100_000, seed=0)
                    ok = 0
                    for _ in range(tr):
                        ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); Q = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
                        Z = td.sample_z(400, rng); ok += rot_err(estimate_Q_2d(Z @ Q.T + 0.1 * rng.normal(size=Z.shape), g), Q) < 0.3
                    per.append(ok / tr)
                w.writerow([m, ls, sg, f"{np.mean(per):.3f}", nd, " ".join(f"{x:.1f}" for x in np.degrees(d.a))]); f.flush()
                print(m, ls, sg, round(float(np.mean(per)), 3), round(float(min_gap(d.a)), 1), flush=True)
