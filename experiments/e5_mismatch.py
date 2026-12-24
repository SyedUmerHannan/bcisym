"""E5: robustness of label-free alignment to model mismatch. (a) reference density estimated from n_ref labeled day-0 samples instead of known analytically;
(b) user's visit frequencies or angular spread differ at test time from the design. -> results/e5_mismatch.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.ndimage import gaussian_filter
from bcisym import *

rng = np.random.default_rng(51); TR, n = 60, 400
def rand_Q():
    ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); return np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
def run(test_design, grid):
    ok = 0
    for _ in range(TR):
        Q = rand_Q(); Z = test_design.sample_z(n, rng); Zh = Z @ Q.T + 0.1 * rng.normal(size=Z.shape)
        ok += rot_err(estimate_Q_2d(Zh, grid, step_deg=2), Q) < 0.3
    return ok / TR
def emp_grid(design, n_ref, L=4.0, ng=161, noise=0.15):
    Z = design.sample_z(n_ref, rng); edges = np.linspace(-L, L, ng + 1); dx = edges[1] - edges[0]
    H, _, _ = np.histogram2d(Z[:, 0], Z[:, 1], bins=[edges, edges]); p = gaussian_filter(H, sigma=noise / dx, mode="constant"); p /= p.sum() * dx * dx
    return dict(logp=np.log(p + 1e-6), p=p, L=L, dx=dx)
base = {"regular uniform (8)": ([0] * 8, None), "irregular geometry (8)": (None, "irr"), "regular + freq skew 0.3 (8)": (None, "skew")}
D = {"regular uniform (8)": Design2D(regular_angles(8)), "irregular geometry (8)": Design2D(irregular_angles(8, 5)), "regular + freq skew 0.3 (8)": Design2D(regular_angles(8), skew_weights(8, 0.3))}
with open("results/e5_mismatch.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["test", "design", "level", "success"])
    for name, d in D.items():
        for nref in (100, 300, 1000, 5000):
            w.writerow(["reference estimated from labeled day-0 samples", name, nref, run(d, emp_grid(d, nref))]); f.flush()
        g = make_grid_2d(d)
        for sf in (0.0, 0.25, 0.5, 1.0):                                  # lognormal multiplicative change in visit frequencies
            wts = d.p * np.exp(sf * rng.normal(size=len(d.p))); t = Design2D(d.a, wts, kappa=d.kappa)
            r = np.mean([run(Design2D(d.a, d.p * np.exp(sf * rng.normal(size=len(d.p))), kappa=d.kappa, n_norm=100_000), g) for _ in range(4)]) if sf > 0 else run(d, g)
            w.writerow(["visit-frequency change (lognormal sigma)", name, sf, round(float(r), 3)]); f.flush()
        for k_t in (8, 20, 50):
            t = Design2D(d.a, d.p, kappa=k_t, n_norm=100_000)
            w.writerow(["angular concentration kappa at test (design 20)", name, k_t, run(t, g)]); f.flush()
        print(name, flush=True)
