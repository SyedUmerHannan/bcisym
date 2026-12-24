"""E11: continuity (stabilizer-style) baseline. A search restricted to a window around the previous calibration succeeds for ANY design when the rotation is small;
a global search needs the design to break the symmetry. -> results/e11_continuity.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
rng = np.random.default_rng(111); TR, n, WIN = 100, 400, 22.0
designs = {"Regular, uniform": Design2D(regular_angles(8)), "Irregular geometry": Design2D(irregular_angles(8, 3)), "Regular, skew eps=0.8": Design2D(regular_angles(8), skew_weights(8, 0.8))}
grids = {k: make_grid_2d(v) for k, v in designs.items()}
ang = np.arange(0, 360, 2); K = len(ang)
mask_local = (np.minimum(ang, 360 - ang) <= WIN)
rows = []
for th in (5, 10, 15, 20, 25, 30, 45, 90, 180):
    for name, d in designs.items():
        g_ok = l_ok = 0
        for _ in range(TR):
            s = rng.choice([-1, 1]); ph = np.radians(s * th); Q = np.array([[np.cos(ph), -np.sin(ph)], [np.sin(ph), np.cos(ph)]])
            Z = d.sample_z(n, rng); Zh = Z @ Q.T + 0.1 * rng.normal(size=Z.shape)
            Qg, v = estimate_Q_2d(Zh, grids[name], step_deg=2, return_scores=True)
            g_ok += rot_err(Qg, Q) < 0.3
            vr = v[:K].copy(); vr[~mask_local] = -np.inf; k = int(np.argmax(vr)); a = np.radians(ang[k]); Ql = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            l_ok += rot_err(Ql, Q) < 0.3
        rows.append([th, name, g_ok / TR, l_ok / TR]); print(rows[-1], flush=True)
with open("results/e11_continuity.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["rotation_deg", "design", "global_search", "continuity_search"]); w.writerows(rows)
