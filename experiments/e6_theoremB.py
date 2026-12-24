"""E6: two-sided sample complexity (Theorem B) vs measured n95 for the E1 designs. -> results/e6_theoremB.csv"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from bcisym import *
rows = list(csv.DictReader(open("results/e1_tradeoff.csv")))
by = {}
for r in rows: by.setdefault(r["design"], []).append(r)
G8 = dihedral(8)
dz = {"regular uniform": Design2D(regular_angles(8)),
      **{f"regular skew eps={e}": Design2D(regular_angles(8), skew_weights(8, e)) for e in (0.03, 0.06, 0.1, 0.2, 0.4, 0.8)},
      "irregular uniform": Design2D(irregular_angles(8, 3))}
with open("results/e6_theoremB.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["design", "H2_min", "H2_max", "n_necessary", "n_sufficient", "n95_measured"])
    for name, d in dz.items():
        a = design_audit(d, G8, noise=0.1)
        n95 = next((int(r["n"]) for r in by[name] if float(r["success"]) >= 0.95), "")
        w.writerow([name, f"{a['H2_min']:.5f}", f"{a['H2_max']:.5f}", f"{a['n_necessary']:.1f}", f"{a['n_sufficient']:.1f}", n95])
        print(name, round(a["H2_min"], 5), round(a["n_necessary"], 1), round(a["n_sufficient"], 1), n95, flush=True)
