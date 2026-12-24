"""Global margins of single layouts, for comparison with E14. -> results/e14_reference.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from bcisym import *
from bcisym.composite import *
with open("results/e14_reference.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "rot_margin", "refl_margin"])
    for name, d in [("irregular 8", Design2D(irregular_angles(8, 5))), ("skew 0.3", Design2D(regular_angles(8), skew_weights(8, 0.3)))]:
        phi, det, v = images_h2_all(make_grid_2d(d, ng=241)); rm, fm = margins([v], (1,), phi, det)
        w.writerow([name, f"{rm:.6f}", f"{fm:.6f}"]); print(name, rm, fm)
