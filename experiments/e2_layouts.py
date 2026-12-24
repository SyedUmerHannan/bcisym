"""E2: label-free rotation recovery vs layout and n; then robustness to off-target intents. -> results/e2_layouts.csv, e2_contam.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *

rng = np.random.default_rng(21)
TR = 60
def trial(d, g, n, rng, noise=0.1, contam=0.0):
    ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1])
    Q = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
    Z = d.sample_z(n, rng)
    if contam > 0:
        k = rng.random(n) < contam
        th = rng.uniform(0, 2 * np.pi, k.sum()); r = rng.uniform(0.6, 1.4, k.sum())
        Z[k] = (np.c_[r * np.cos(th), r * np.sin(th)] - d.mu) @ d.Wh.T
    Zh = Z @ Q.T + noise * rng.normal(size=Z.shape)
    return rot_err(estimate_Q_2d(Zh, g, step_deg=2), Q)

with open("results/e2_layouts.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["m", "layout", "n", "success", "mean_err"])
    for m in (3, 4, 6, 8, 12):
        lays = [("regular uniform", Design2D(regular_angles(m))),
                ("irregular geometry", Design2D(irregular_angles(m, 5))),
                ("regular + freq skew 0.3", Design2D(regular_angles(m), skew_weights(m, 0.3)))]
        for name, d in lays:
            g = make_grid_2d(d)
            for n in (50, 100, 200, 400):
                e = np.array([trial(d, g, n, rng) for _ in range(TR)])
                w.writerow([m, name, n, f"{(e < 0.3).mean():.3f}", f"{e.mean():.3f}"]); f.flush()
        print("m", m, flush=True)

with open("results/e2_contam.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["layout", "contam", "eps0_in_model", "success"])
    lays = [("regular uniform", Design2D(regular_angles(8))), ("irregular geometry", Design2D(irregular_angles(8, 5))),
            ("regular + freq skew 0.3", Design2D(regular_angles(8), skew_weights(8, 0.3)))]
    for name, d in lays:
        for eps0 in (0.0, 0.3):
            g = make_grid_2d(d, eps0=eps0)
            for c in (0.0, 0.1, 0.2, 0.4, 0.6):
                e = np.array([trial(d, g, 400, rng, contam=c) for _ in range(TR)])
                w.writerow([name, c, eps0, f"{(e < 0.3).mean():.3f}"]); f.flush()
print("E2 done")
