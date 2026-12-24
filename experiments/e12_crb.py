"""E12: local accuracy of the rotation estimate versus the Cramer-Rao bound from the Fisher information about the rotation angle. -> results/e12_crb.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.ndimage import map_coordinates
from bcisym import *
rng = np.random.default_rng(12); rows = []
def rot(a): return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
for name, d in [("Irregular geometry", Design2D(irregular_angles(8, 3))), ("Regular, skew eps=0.8", Design2D(regular_angles(8), skew_weights(8, 0.8)))]:
    g = make_grid_2d(d, noise=0.1, ng=321); L, dx = g["L"], g["dx"]
    def logp(Z): idx = (Z + L) / dx; return map_coordinates(g["logp"], [idx[:, 0], idx[:, 1]], order=1, mode="nearest")
    Zs = d.sample_z(200_000, rng) + 0.1 * rng.normal(size=(200_000, 2)); h = np.radians(0.5)
    score = (logp(Zs @ rot(h)) - logp(Zs @ rot(-h))) / (2 * h); J = float(np.mean(score ** 2))
    for n in (200, 400, 800):
        errs = []
        for _ in range(300):
            ph = rng.uniform(-np.pi, np.pi); Q = rot(ph); Z = d.sample_z(n, rng); Zh = Z @ Q.T + 0.1 * rng.normal(size=Z.shape)
            Qh = estimate_Q_2d(Zh, g, step_deg=0.5); e = np.degrees(np.arctan2((Qh.T @ Q)[1, 0], (Qh.T @ Q)[0, 0])); errs.append(e)
        errs = np.array(errs); robust = 1.4826 * np.median(np.abs(errs - np.median(errs)))
        rows.append([name, n, f"{J:.1f}", f"{np.degrees(1 / np.sqrt(n * J)):.2f}", f"{robust:.2f}", f"{np.std(errs):.2f}"]); print(rows[-1], flush=True)
with open("results/e12_crb.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "n", "fisher_info_per_rad2", "crb_std_deg", "empirical_std_deg_robust", "empirical_std_deg"]); w.writerows(rows)
