"""E4: three-dimensional intent (e.g. 3-D cursor / 3 DoF): octahedral (6 axis targets, symmetry group of order 48) vs irregular vs skewed. -> results/e4_3d.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.spatial.transform import Rotation
from bcisym import *

rng = np.random.default_rng(41)
octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
irr = rng.normal(size=(6, 3)); irr_w = None
w_skew = np.array([1.5, 0.6, 1.2, 0.8, 1.0, 0.9])
designs = [("octahedron uniform", Design3D(octa)), ("octahedron freq-skewed", Design3D(octa, w_skew)), ("irregular 6 directions", Design3D(irr))]
TR, n = 30, 400
with open("results/e4_3d.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "n", "success", "mean_err", "median_err"])
    for name, dz in designs:
        g = make_grid_3d(dz)
        e = []
        for _ in range(TR):
            Q = Rotation.random(random_state=int(rng.integers(1_000_000_000))).as_matrix() * rng.choice([1, -1])
            Z = dz.sample_z(n, rng); Zh = Z @ Q.T + 0.1 * rng.normal(size=Z.shape)
            e.append(rot_err(estimate_Q_3d(Zh, g, rng), Q))
        e = np.array(e); w.writerow([name, n, f"{(e < 0.5).mean():.3f}", f"{e.mean():.3f}", f"{np.median(e):.3f}"]); f.flush()
        print(name, (e < 0.5).mean(), e.mean(), flush=True)
