"""Design audit: symmetry-breaking information and two-sided sample-complexity prediction for a 2-D intent design.

Theorem B (this package): for a finite group G of ambiguity modes and the law P_s of the noisy whitened estimate,
 let H2min = min over g != e of H^2(P_s, g#P_s). Then, at error level delta,
   necessary:  n >= ln(1 / (2 sqrt(delta (1 - delta)))) / (-ln(1 - H2min))          (Le Cam, hardest pair)
   sufficient: n >= ln((|G| - 1) / delta) / (-ln(1 - H2min))                         (ML + union Bhattacharyya bound)
 so the unlabeled sample requirement is Omega(1 / H2min) (necessary) and O(log|G| / H2min) (sufficient), at fixed delta.
 The two differ by the factor log|G|; no matching lower bound containing log|G| is claimed."""
import argparse
import numpy as np
from scipy.ndimage import map_coordinates
from .designs import Design2D, dihedral
from .align import make_grid_2d


def images_h2(design, G, noise=0.1, n=40_000, seed=7, grid=None):
    g = make_grid_2d(design, noise=noise) if grid is None else grid
    rng = np.random.default_rng(seed)
    z = design.sample_z(n, rng) + noise * rng.normal(size=(n, 2))
    def dens(Z):
        idx = (Z + g["L"]) / g["dx"]
        return map_coordinates(g["p"], [idx[:, 0], idx[:, 1]], order=1, mode="constant", cval=0.0)
    p0 = dens(z); ok = p0 > 1e-9
    out = []
    for h in G:
        if np.allclose(h, np.eye(2)):
            continue
        ph = dens(z @ h)
        out.append(1.0 - float(np.mean(np.sqrt(ph[ok] / p0[ok]))))
    return np.array(out)


def images_h2_quad(design, G, noise=0.1, ng=401, L=4.0):
    """Deterministic squared Hellinger distances to the images g_#P_s by quadrature on the density grid (no Monte-Carlo floor)."""
    g = make_grid_2d(design, L=L, ng=ng, noise=noise); p = g["p"]; dx = g["dx"]
    xs = np.linspace(-L, L, ng); X, Y = np.meshgrid(xs, xs, indexing="ij"); pts = np.c_[X.ravel(), Y.ravel()]; p0 = p.ravel(); out = []
    for h in G:
        if np.allclose(h, np.eye(2)):
            continue
        idx = (pts @ h + L) / dx
        ph = map_coordinates(p, [idx[:, 0], idx[:, 1]], order=1, mode="constant", cval=0.0)
        out.append(1.0 - float(np.sum(np.sqrt(p0 * ph)) * dx * dx))
    return np.array(out)


def design_audit(design, G, noise=0.1, delta=0.05, n=40_000, method="quad"):
    h2 = images_h2_quad(design, G, noise=noise) if method == "quad" else images_h2(design, G, noise=noise, n=n)
    H2min, H2max = float(h2.min()), float(h2.max())
    def n_of(c): return float("inf") if H2min <= 1e-9 else c / (-np.log1p(-min(H2min, 0.999999)))
    c_lo = np.log(1.0 / (2 * np.sqrt(delta * (1 - delta)))); c_hi = np.log((len(G) - 1) / delta)
    return dict(group_order=len(G), A_G_nats=design.sym_info(G, 100_000), H2_min=H2min, H2_max=H2max,
                n_necessary=n_of(c_lo), n_sufficient=n_of(c_hi), entropy_bits=design.target_entropy_bits())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Audit a 2-D target design for label-free rotation identifiability")
    ap.add_argument("--angles-deg", type=float, nargs="+", required=True)
    ap.add_argument("--weights", type=float, nargs="+", default=None)
    ap.add_argument("--kappa", type=float, default=20.0)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--group", default="dihedral:auto", help="dihedral:k (k = rotational order) or dihedral:auto (k = number of targets)")
    a = ap.parse_args()
    ang = np.deg2rad(a.angles_deg); k = len(ang) if a.group.endswith("auto") else int(a.group.split(":")[1])
    r = design_audit(Design2D(ang, a.weights, kappa=a.kappa), dihedral(k), noise=a.noise)
    for key, v in r.items():
        print(f"{key:16s} {v:.5g}" if isinstance(v, float) else f"{key:16s} {v}")
