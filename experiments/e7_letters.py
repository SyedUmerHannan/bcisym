"""E7: natural usage statistics as free symmetry breaking: a radial 26-item menu with English letter frequencies (illustrative). -> results/e7_letters.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
freq = np.array([8.2, 1.5, 2.8, 4.3, 12.7, 2.2, 2.0, 6.1, 7.0, 0.15, 0.8, 4.0, 2.4, 6.7, 7.5, 1.9, 0.10, 6.0, 6.3, 9.1, 2.8, 1.0, 2.4, 0.15, 2.0, 0.07])  # A..Z, percent
rng = np.random.default_rng(71)
G = dihedral(26)
with open("results/e7_letters.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arrangement", "A_G_nats", "H2_min", "n_necessary", "n_sufficient", "entropy_bits", "n", "success"])
    for name, perm in [("alphabetical order", np.arange(26)), ("random order (seed 1)", np.random.default_rng(1).permutation(26))]:
        d = Design2D(regular_angles(26), freq[perm], kappa=60.0)
        a = design_audit(d, G, noise=0.1); g = make_grid_2d(d)
        for n in (200, 800, 3200):
            ok = 0
            for _ in range(40):
                ph = rng.uniform(0, 2 * np.pi); s = rng.choice([1, -1]); Q = np.array([[np.cos(ph), -np.sin(ph) * s], [np.sin(ph), np.cos(ph) * s]])
                Z = d.sample_z(n, rng); ok += rot_err(estimate_Q_2d(Z @ Q.T + 0.1 * rng.normal(size=Z.shape), g, step_deg=2), Q) < 0.3
            w.writerow([name, f"{a['A_G_nats']:.4f}", f"{a['H2_min']:.5f}", f"{a['n_necessary']:.0f}", f"{a['n_sufficient']:.0f}", f"{a['entropy_bits']:.3f}", n, ok / 40]); f.flush()
            print(name, n, ok / 40, flush=True)
