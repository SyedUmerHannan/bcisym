"""Theorem 1 with measurement noise: for P_s = P * N(0, s^2 I) and g in G,
H^2(P_s, g#P_s) <= 2 A_G(P_s),  A_G(P_s) <= A_G(P),  H^2(P_s, g#P_s) <= H^2(P, g#P)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from bcisym import *

L, NG = 3.0, 601
xs = np.linspace(-L, L, NG); dx = xs[1] - xs[0]
pts = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2)
G = dihedral(8)

def quantities(p):
    images = np.array([map_coordinates(p, ((pts @ g + L) / dx).T, order=1).reshape(NG, NG) for g in G])
    images /= images.sum((1, 2), keepdims=True)
    P = p / p.sum(); avg = images.mean(0); keep = P > 0
    A = float((P[keep] * np.log(P[keep] / np.maximum(avg[keep], 1e-300))).sum())
    h2 = np.array([1 - np.sqrt(P * q).sum() for q in images])
    return A, h2

rng = np.random.default_rng(5)
for trial in range(8):
    d = Design2D(irregular_angles(8, trial), rng.dirichlet(3 * np.ones(8)))
    p = np.exp(d.logp_z(pts)).reshape(NG, NG)
    A0, h0 = quantities(p)
    for noise in (0.1, 0.3):
        A, h = quantities(gaussian_filter(p, noise / dx, mode="constant"))
        assert A <= A0 * 1.001 + 1e-6, (trial, noise, A, A0)
        assert np.all(h <= 2 * A + 1e-6), (trial, noise)
        assert np.all(h <= h0 + 1e-4), (trial, noise)
    print(f"design {trial}: A_G(P) {A0:.4f}  A_G(P_s, 0.3) {A:.4f}")
print("ALL TESTS PASSED")
