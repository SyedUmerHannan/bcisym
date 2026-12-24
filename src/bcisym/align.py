"""Label-free recovery of the unknown latent orthogonal map Q from whitened estimates zhat = Q z + noise,
by maximum likelihood under the KNOWN designed intent distribution."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation


def rot_err(Qhat, Q):
    """Frobenius distance of Qhat^T Q from identity (0 = perfect)."""
    return float(np.linalg.norm(Qhat.T @ Q - np.eye(Q.shape[0])))


# ---------------- 2-D ----------------
def make_grid_2d(design, L=4.0, ng=161, noise=0.1, eps0=0.0):
    xs = np.linspace(-L, L, ng); dx = xs[1] - xs[0]
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    p = np.exp(design.logp_z(np.c_[X.ravel(), Y.ravel()])).reshape(ng, ng)
    p = gaussian_filter(p, sigma=noise / dx, mode="constant")
    p = p / (p.sum() * dx * dx)
    p = (1 - eps0) * p + eps0 / (2 * L) ** 2
    return dict(logp=np.log(p + 1e-6), p=p, L=L, dx=dx)


_CAND2 = {}
def _cands2(step_deg):
    if step_deg not in _CAND2:
        Qs = []
        for s in (1, -1):
            for ph in np.deg2rad(np.arange(0, 360, step_deg)):
                c, sn = np.cos(ph), np.sin(ph)
                Qs.append(np.array([[c, -sn * s], [sn, c * s]]))
        _CAND2[step_deg] = np.array(Qs)
    return _CAND2[step_deg]


def estimate_Q_2d(Zhat, grid, step_deg=2, return_scores=False):
    Qs = _cands2(step_deg)                                   # K x 2 x 2
    K, n = len(Qs), len(Zhat)
    Zr = np.einsum("nj,kji->kni", Zhat, Qs)                  # rows: zhat^T Q'
    idx = (Zr.reshape(-1, 2) + grid["L"]) / grid["dx"]
    v = map_coordinates(grid["logp"], [idx[:, 0], idx[:, 1]], order=1, mode="nearest").reshape(K, n).sum(1)
    k = int(np.argmax(v))
    return (Qs[k], v) if return_scores else Qs[k]


# ---------------- 3-D ----------------
def make_grid_3d(design, L=3.5, ng=49, noise=0.12, n_samples=500_000, seed=3, eps0=0.0):
    z = design.sample_z(n_samples, np.random.default_rng(seed))
    edges = np.linspace(-L, L, ng + 1)
    H, _ = np.histogramdd(z, bins=[edges] * 3)
    dx = edges[1] - edges[0]
    p = gaussian_filter(H, sigma=noise / dx, mode="constant")
    p = p / (p.sum() * dx ** 3)
    p = (1 - eps0) * p + eps0 / (2 * L) ** 3
    return dict(logp=np.log(p + 1e-5), L=L, dx=dx, ng=ng)


def _score3(Zhat, Qs, grid):
    K, n = len(Qs), len(Zhat)
    Zr = np.einsum("nj,kji->kni", Zhat, Qs)
    idx = (Zr.reshape(-1, 3) + grid["L"]) / grid["dx"] - 0.5
    return map_coordinates(grid["logp"], [idx[:, 0], idx[:, 1], idx[:, 2]], order=1, mode="nearest").reshape(K, n).sum(1)


def estimate_Q_3d(Zhat, grid, rng, n_cand=3000, n_refine=4, sub=300):
    from scipy.optimize import minimize
    Zs = Zhat[:sub] if len(Zhat) > sub else Zhat
    R = Rotation.random(n_cand, random_state=int(rng.integers(1_000_000_000))).as_matrix()
    sgn = rng.integers(0, 2, n_cand) * 2 - 1
    Qs = R * sgn[:, None, None]                                # det = sgn
    sc = _score3(Zs, Qs, grid)
    best, best_val = None, -np.inf
    for k in np.argsort(sc)[::-1][:n_refine]:
        Q0, s = R[k], sgn[k]
        f = lambda w: -_score3(Zhat, (Rotation.from_rotvec(w).as_matrix() @ Q0 * s)[None], grid)[0]
        r = minimize(f, np.zeros(3), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=200))
        if -r.fun > best_val:
            best_val, best = -r.fun, Rotation.from_rotvec(r.x).as_matrix() @ Q0 * s
    return best


# ---------------- weight-free (frequency-robust) 2-D estimator ----------------
def make_comp_grid_2d(design, L=4.0, ng=161, noise=0.1):
    xs = np.linspace(-L, L, ng); dx = xs[1] - xs[0]
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    comp = np.exp(design.component_logp_z(np.c_[X.ravel(), Y.ravel()])).T.reshape(len(design.a), ng, ng)
    comp = np.stack([gaussian_filter(c, sigma=noise / dx, mode="constant") for c in comp])
    comp = comp / (comp.sum(axis=(1, 2), keepdims=True) * dx * dx)
    return dict(p=comp, L=L, dx=dx)


def estimate_Q_2d_wfree(Zhat, cgrid, step_deg=4, em_iters=6):
    """Profile maximum likelihood over O(2) with the mixture weights treated as unknown nuisance parameters (EM).
    Uses only the target GEOMETRY of the design, so it is robust to changes in the user's visit frequencies."""
    Qs = _cands2(step_deg); K, n = len(Qs), len(Zhat); m = cgrid["p"].shape[0]
    Zr = np.einsum("nj,kji->kni", Zhat, Qs).reshape(-1, 2)
    idx = (Zr + cgrid["L"]) / cgrid["dx"]
    dens = np.stack([map_coordinates(cgrid["p"][i], [idx[:, 0], idx[:, 1]], order=1, mode="constant", cval=0.0) for i in range(m)], axis=-1)
    dens = dens.reshape(K, n, m) + 1e-8
    w = np.full((K, m), 1.0 / m)
    for _ in range(em_iters):
        resp = dens * w[:, None, :]; resp /= resp.sum(2, keepdims=True); w = resp.mean(1)
    ll = np.log((dens * w[:, None, :]).sum(2)).sum(1)
    return Qs[int(np.argmax(ll))]


# ---------------- affine-refined estimator (robust to whitening distortion from changed intent statistics) ----------------
def estimate_affine_2d(Zhat, grid, step_deg=4, n_starts=6, maxiter=250):
    """Start from the top distinct orthogonal candidates, then refine a full map Zr = (Zhat - b) @ (Q0 expm(S)) with S symmetric
    (6 parameters) by maximum likelihood under the designed density. Returns (function mapping Zhat -> reference coordinates, mean log-lik)."""
    from scipy.linalg import expm
    from scipy.optimize import minimize
    Qs = _cands2(step_deg)
    _, v = estimate_Q_2d(Zhat, grid, step_deg=step_deg, return_scores=True)
    ang = np.tile(np.arange(0, 360, step_deg), 2)[: len(v)]; sgn = np.repeat([1, -1], len(v) // 2)
    order = np.argsort(v)[::-1]; starts = []
    for k in order:
        if all((sgn[k] != sgn[j]) or abs(((ang[k] - ang[j] + 180) % 360) - 180) > 25 for j in starts):
            starts.append(k)
        if len(starts) >= n_starts: break
    def build(th, Q0):
        S = np.array([[th[0], th[1]], [th[1], th[2]]]); return (lambda Z: (Z - th[3:5]) @ (Q0 @ expm(S)))
    def nll(th, Q0):
        Zr = build(th, Q0)(Zhat); idx = (Zr + grid["L"]) / grid["dx"]
        return -map_coordinates(grid["logp"], [idx[:, 0], idx[:, 1]], order=1, mode="nearest").mean() + 5.0 * (np.sum(th[:3] ** 2))
    best = None
    for k in starts:
        r = minimize(nll, np.zeros(5), args=(Qs[k],), method="Nelder-Mead", options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-5))
        if best is None or r.fun < best[0]: best = (r.fun, build(r.x, Qs[k]))
    return best[1], -best[0]
