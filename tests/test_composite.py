"""Proposition 3 (reflection cap for two symmetric contexts), checked by quadrature, with a negative control."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
from bcisym.composite import *
rng = np.random.default_rng(3)
for m1, m2 in [(3, 4), (3, 5), (4, 5)]:
    delta = 180 / np.lcm(m1, m2)
    base = [images_h2_all(make_grid_2d(Design2D(regular_angles(m)), ng=161)) for m in (m1, m2)]
    cap = min(0.5 * v[(d == 1) & (np.abs((p + 180) % 360 - 180) <= delta + 1e-9)].max() for p, d, v in base)
    for beta in list(rng.uniform(0, 360, 3)) + [delta / 2]:
        p, d, b = images_h2_all(make_grid_2d(Design2D(regular_angles(m2, np.deg2rad(beta))), ng=161))
        refl = margins([base[0][2], b], (0.5, 0.5), p, d)[1]
        assert refl <= cap * 1.03 + 1e-4, (m1, m2, beta, refl, cap)
    print(m1, m2, "cap holds; margin", round(refl, 4), "cap", round(cap, 4))
p, d, a = images_h2_all(make_grid_2d(Design2D(regular_angles(4)), ng=161))
b = images_h2_all(make_grid_2d(Design2D(regular_angles(8, 0.2)), ng=161))[2]
assert margins([a, b], (0.5, 0.5), p, d)[0] < 1e-3
print("control 4+8: shared quarter-turn leaves no rotation margin\nALL TESTS PASSED")
