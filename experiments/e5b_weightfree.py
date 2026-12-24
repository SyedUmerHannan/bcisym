"""E5b: frequency-robust (weight-free) alignment vs the fixed-weight estimator when the user's visit frequencies change. -> results/e5b_weightfree.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
rng = np.random.default_rng(81); TR, n = 60, 400
def rand_Q():
    ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); return np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
D = {"irregular geometry (8)": Design2D(irregular_angles(8, 5)), "regular + freq skew 0.3 (8)": Design2D(regular_angles(8), skew_weights(8, 0.3))}
with open("results/e5b_weightfree.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "freq_change_sigma", "estimator", "success"])
    for name, d in D.items():
        g, cg = make_grid_2d(d), make_comp_grid_2d(d)
        for sf in (0.0, 0.25, 0.5, 1.0, 1.5):
            ok_fix = ok_wf = 0
            for t in range(TR):
                td = d if sf == 0 else Design2D(d.a, d.p * np.exp(sf * rng.normal(size=len(d.p))), kappa=d.kappa, n_norm=100_000, seed=t)
                Q = rand_Q(); Z = td.sample_z(n, rng); Zh = Z @ Q.T + 0.1 * rng.normal(size=Z.shape)
                ok_fix += rot_err(estimate_Q_2d(Zh, g, step_deg=2), Q) < 0.3
                ok_wf += rot_err(estimate_Q_2d_wfree(Zh, cg), Q) < 0.3
            w.writerow([name, sf, "fixed weights", ok_fix / TR]); w.writerow([name, sf, "weight-free (EM)", ok_wf / TR]); f.flush()
            print(name, sf, ok_fix / TR, ok_wf / TR, flush=True)
