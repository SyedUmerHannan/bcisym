"""Composite symmetry breaking: several task contexts c (known to the interface), each with its own intent law P_c,
collected with proportions rho_c.  For the joint law of (c, z) the Bhattacharyya coefficient is the rho-average, so
H^2(joint, g#joint) = sum_c rho_c H^2(P_c, g#P_c)  and  Stab(joint) = intersection of Stab(P_c) over rho_c > 0."""
import numpy as np
from scipy.ndimage import map_coordinates
from .align import make_grid_2d, _cands2

NEAR_DEG = 2 * np.degrees(np.arcsin(0.3 / (2 * np.sqrt(2))))     # rotation angle at Frobenius error 0.3


def orth(phi_deg, s):
    c, sn = np.cos(np.deg2rad(phi_deg)), np.sin(np.deg2rad(phi_deg))
    return np.array([[c, -sn * s], [sn, c * s]])


def images_h2_all(grid, step=0.5):
    """H^2(P, g#P) by quadrature for g on a fine grid of O(2). Returns (angle_deg, det, h2)."""
    p, L, dx = grid["p"], grid["L"], grid["dx"]
    xs = np.linspace(-L, L, len(p)); X, Y = np.meshgrid(xs, xs, indexing="ij")
    keep = p.ravel() > 1e-12
    pts = np.c_[X.ravel(), Y.ravel()][keep]; sq = np.sqrt(p.ravel()[keep])
    phi = np.arange(0, 360, step); out = []
    for s in (1, -1):
        for ph in phi:
            idx = (pts @ orth(ph, s) + L) / dx
            v = map_coordinates(p, [idx[:, 0], idx[:, 1]], order=1, mode="constant", cval=0.0)
            out.append(max(0.0, 1.0 - float(np.dot(sq, np.sqrt(v)) * dx * dx)))
    return np.tile(phi, 2), np.repeat([1, -1], len(phi)), np.array(out)


def margins(h2_list, rho, phi, det):
    """Smallest joint H^2 over wrong rotations (beyond the recovery tolerance) and over all reflections."""
    h = sum(r * v for r, v in zip(rho, h2_list))
    dist = np.abs((phi + 180) % 360 - 180)
    return float(h[(det == 1) & (dist > NEAR_DEG)].min()), float(h[det == -1].min())


def estimate_Q_joint(Zs, grids, step_deg=2):
    """Maximum likelihood over O(2) with a separate designed density per known context."""
    Qs = _cands2(step_deg); total = 0.0
    for Z, g in zip(Zs, grids):
        if len(Z) == 0:
            continue
        idx = (np.einsum("nj,kji->kni", Z, Qs).reshape(-1, 2) + g["L"]) / g["dx"]
        total = total + map_coordinates(g["logp"], [idx[:, 0], idx[:, 1]], order=1, mode="nearest").reshape(len(Qs), len(Z)).sum(1)
    return Qs[int(np.argmax(total))]


def pooled_grid(grids, rho):
    """Density used when the context is NOT known: the mixture over contexts."""
    p = sum(r * g["p"] for r, g in zip(rho, grids))
    return dict(p=p, logp=np.log(p + 1e-6), L=grids[0]["L"], dx=grids[0]["dx"])
