"""Loader, downloader and synthetic stand-in for the Sabes lab reaching dataset
(O'Doherty, Cardoso, Makin, Sabes, "Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex Electrophysiology", Zenodo 583331, CC BY 4.0).

Why this dataset: self-paced reaching on a grid of targets gives ~500 reaches per session, 37 sessions of monkey Indy over ~10 months and 10 of monkey Loco over ~1 month, with the cursor-to-target
vector available at every sample. Whole reaches can therefore be resampled to a designed direction layout with roughly 30 distinct reaches per direction in each half of a session (the T5 radial-8 sessions give ~10 trials per direction, so about 3x more; the experiment script reports the actual count),
and every reach keeps its temporal order. The layout is still emulated by resampling, not imposed during recording.

Subcommands
  download  --out DIR [--monkey indy|loco|all] [--max-files N] [--record 583331]   fetch the .mat files from Zenodo (resumable; run it where the network allows, e.g. Colab)
  inspect   FILE                                                                      print the HDF5 structure of one file (check the field names and shapes against load_raw)
  mock      --out DIR [--sessions 6] [--minutes 8] [--seed 0]                          write synthetic sessions in the same HDF5 layout (pipeline test only; NOT real data)

Assumed file layout (HDF5 / MATLAB v7.3, as in the dataset's own examples): t (1 x T seconds), cursor_pos (T x 2), target_pos (T x 2), chan_names (cell of strings, e.g. 'M1 001'),
spikes (cell array units x channels of spike-time vectors in seconds; unit 0 is unsorted threshold crossings). load_raw orients arrays by matching the time axis and the channel axis by length, and pools all
units of a channel into one multi-unit train (threshold-crossing-like, as in the T5 features).
"""
import os, re, sys, argparse, json
import numpy as np

ZENODO_RECORD = "583331"
AREA_RE = re.compile(r"^\s*(M1|S1)", re.I)


# ------------------------------------------------------------------ download
def list_zenodo_files(record=ZENODO_RECORD):
    import requests
    r = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60); r.raise_for_status(); out = []
    for f in r.json().get("files", []):
        links = f.get("links", {}); out.append(dict(name=f.get("key") or f.get("filename"), size=f.get("size"), url=links.get("self") or links.get("download")))
    return [o for o in out if o["name"] and o["name"].endswith(".mat")]


def download(url, dest, size=None, chunk=1 << 22):
    import requests
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if size and have == size: return
    hdr = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, headers=hdr, stream=True, timeout=120) as r:
        if r.status_code == 416: return
        r.raise_for_status()
        with open(dest, "ab" if (have and r.status_code == 206) else "wb") as fh:
            for b in r.iter_content(chunk): fh.write(b)


def cmd_download(a):
    os.makedirs(a.out, exist_ok=True); files = list_zenodo_files(a.record)
    if a.monkey != "all": files = [f for f in files if f["name"].lower().startswith(a.monkey)]
    files = sorted(files, key=lambda f: f["name"])
    if a.max_files: files = files[: a.max_files]
    print(f"{len(files)} files, {sum(f['size'] or 0 for f in files) / 1e9:.1f} GB", flush=True)
    for i, f in enumerate(files):
        download(f["url"], os.path.join(a.out, f["name"]), f["size"]); print(f"  [{i + 1}/{len(files)}] {f['name']}", flush=True)


# ------------------------------------------------------------------ reading
def _str_from_ref(f, ref):
    return "".join(chr(int(c)) for c in np.asarray(f[ref]).ravel())


def _orient(a, T, name):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1: a = a[:, None]
    if a.shape[0] == T: return a
    if a.shape[1] == T: return a.T
    raise ValueError(f"{name}: shape {a.shape} matches none of the {T} time samples")


def file_info(path):
    m = re.search(r"([A-Za-z]+)_(\d{8})_(\d+)", os.path.basename(path))
    return dict(monkey=m.group(1).lower(), date=m.group(2), run=int(m.group(3))) if m else dict(monkey="unknown", date="00000000", run=0)


def load_raw(path):
    import h5py
    with h5py.File(path, "r") as f:
        t = np.asarray(f["t"]).ravel().astype(float)
        cur = _orient(f["cursor_pos"][()], len(t), "cursor_pos")[:, :2]; tgt = _orient(f["target_pos"][()], len(t), "target_pos")[:, :2]
        names = [_str_from_ref(f, r) for r in np.asarray(f["chan_names"]).ravel()]; sp = f["spikes"]; shp = sp.shape; n = len(names)
        if len(shp) != 2: raise ValueError(f"spikes has shape {shp}, expected a 2-D cell array")
        ch_axis = 0 if (shp[0] == n and shp[1] != n) else (1 if shp[1] == n else None)
        if ch_axis is None: raise ValueError(f"spikes shape {shp} has no axis of length {n} (number of channels)")
        spikes = []
        for c in range(n):
            trains = []
            for u in range(shp[1 - ch_axis]):
                a = np.asarray(f[sp[c, u] if ch_axis == 0 else sp[u, c]])
                if a.dtype.kind == "f" and a.size >= 1: trains.append(a.ravel().astype(float))      # empty cells are stored as a uint64 [0, 0] marker
            spikes.append(np.sort(np.concatenate(trains)) if trains else np.zeros(0))
    return dict(t=t, cursor=cur, target=tgt, chan_names=names, spikes=spikes, **file_info(path))


def cmd_inspect(a):
    import h5py
    with h5py.File(a.file, "r") as f:
        def show(name, obj):
            if isinstance(obj, h5py.Dataset) and not name.startswith("#refs#"): print(f"{name:20s} shape {obj.shape} dtype {obj.dtype}")
        f.visititems(show)
    raw = load_raw(a.file); T = len(raw["t"])
    print(f"\nparsed: {T} samples ({T / max(1, round(1 / np.median(np.diff(raw['t'])))):.0f} s at {1 / np.median(np.diff(raw['t'])):.0f} Hz), {len(raw['chan_names'])} channels, first names {raw['chan_names'][:3]}, "
          f"areas {sorted({m.group(1).upper() for n in raw['chan_names'] if (m := AREA_RE.match(n))})}, spikes per channel (median) {int(np.median([len(s) for s in raw['spikes']]))}")
    nt = np.any(np.abs(np.diff(raw["target"], axis=0)) > 1e-9, axis=1).sum(); print(f"target changes (reaches): {nt}; target range {np.nanmin(raw['target'], 0)} .. {np.nanmax(raw['target'], 0)}")


# ------------------------------------------------------------------ binning and reach segmentation
def causal_gaussian(x, sigma_bins):
    if sigma_bins <= 0: return x
    from scipy.signal import lfilter
    w = np.exp(-0.5 * (np.arange(int(4 * sigma_bins) + 1) / sigma_bins) ** 2); w /= w.sum()
    return lfilter(w, [1.0], x, axis=0)


def session_arrays_sabes(path, bin_ms=20.0, sigma_bins=2.0, areas=("M1",), lag_bins=0, min_bins=10, max_bins=150, min_dist_q=0.2, train_frac=0.5, raw=None):
    """One session as arrays in the format of the T5 pipeline: train_x/test_x (bins x channels, mean-subtracted with the training mean), train_y/test_y (cursor-to-target vector per bin),
    train_lens/test_lens (bins per reach; reaches are consecutive in time order, first `train_frac` of the reaches train, the rest test). Returns a dict with `chan_names` and `n_reaches` in addition.
    lag_bins > 0 pairs the neural bin at time t with the intent at t + lag (neural activity leads movement); 0 reproduces the same-time pairing used for T5."""
    raw = raw or load_raw(path); t, bin_s = raw["t"], bin_ms / 1000.0
    keep = [i for i, n in enumerate(raw["chan_names"]) if (not any(AREA_RE.match(x) for x in raw["chan_names"])) or ((m := AREA_RE.match(n)) and m.group(1).upper() in {a.upper() for a in areas})]
    edges = np.arange(t[0], t[-1] + bin_s, bin_s); nb = len(edges) - 1
    X = np.stack([np.histogram(raw["spikes"][i], bins=edges)[0] for i in keep], 1).astype(float); X = causal_gaussian(X, sigma_bins)
    ctr = edges[:-1] + bin_s / 2; cur = np.c_[np.interp(ctr, t, raw["cursor"][:, 0]), np.interp(ctr, t, raw["cursor"][:, 1])]
    tgt = raw["target"][np.clip(np.searchsorted(t, ctr), 0, len(t) - 1)]; Y = tgt - cur
    if lag_bins: X, Y, tgt = X[: nb - lag_bins], Y[lag_bins:], tgt[: nb - lag_bins]; nb -= lag_bins
    chg = np.any(np.abs(np.diff(tgt, axis=0)) > 1e-9, axis=1); st = np.r_[0, np.where(chg)[0] + 1]; en = np.r_[st[1:], nb]
    reaches = [(s, e) for s, e in zip(st, en) if min_bins <= e - s <= max_bins and np.isfinite(Y[s:e]).all()]
    d0 = np.array([np.hypot(*Y[s:s + max(1, (e - s) // 4)].mean(0)) for s, e in reaches]); reaches = [r for r, d in zip(reaches, d0) if d >= np.quantile(d0, min_dist_q)]
    ntr = int(round(train_frac * len(reaches))); out = dict(date=raw["date"], monkey=raw["monkey"], chan_names=[raw["chan_names"][i] for i in keep], n_reaches=len(reaches))
    parts = {"train": reaches[:ntr], "test": reaches[ntr:]}; mu = None
    for part, rs in parts.items():
        if not rs: return None
        x = np.concatenate([X[s:e] for s, e in rs]); y = np.concatenate([Y[s:e] for s, e in rs])
        if part == "train": mu = x.mean(0)
        out[f"{part}_x"] = (x - mu).astype(np.float32); out[f"{part}_y"] = y; out[f"{part}_lens"] = np.array([e - s for s, e in rs], dtype=np.int32)
    return out


def days_between(d1, d2):
    from datetime import datetime
    f = lambda s: datetime.strptime(s, "%Y%m%d"); return abs((f(d2) - f(d1)).days)


def build_pairs(sessions, max_days=90, min_common=40):
    """sessions: list of dicts from session_arrays_sabes, in recording order (monkey, date, run). Pairs (A earlier, B later) of the same monkey at most max_days apart; the common channels (by name) are returned as column indices."""
    pairs = []
    for i, A in enumerate(sessions):
        for B in sessions[i + 1:]:
            if A["monkey"] != B["monkey"] or days_between(A["date"], B["date"]) > max_days: continue
            common = [n for n in A["chan_names"] if n in set(B["chan_names"])]
            if len(common) >= min_common: pairs.append((A, B, common))
    return pairs


NUMERIC = ("train_x", "test_x", "train_y", "test_y", "train_lens", "test_lens")


def restrict(S, names):
    """Numeric arrays of S restricted to the given channel names (order of `names`), in the dict format the evaluation functions expect (no strings)."""
    idx = [S["chan_names"].index(n) for n in names]
    return dict(date=S["date"], train_x=S["train_x"][:, idx], test_x=S["test_x"][:, idx], **{k: S[k] for k in ("train_y", "test_y", "train_lens", "test_lens")})


# ------------------------------------------------------------------ synthetic sessions in the same HDF5 layout (pipeline test only)
def make_mock_session(path, seed, base_seed=1234, n_chan=96, minutes=8.0, k=6, n_units=3, drift=False, transposed_spikes=False):
    """Random-target reaching on an 8x8 grid (minimum-jerk reaches, new target appears when the previous one is reached), 96 channels of Poisson spikes whose log-rate is linear in a k-dimensional latent:
    two dimensions carry the cursor-to-target vector (scaled to unit variance), the rest are slow non-Gaussian nuisance processes. The channel mixing is shared across sessions up to a random orthogonal map of the
    latent (the 'drift'), so the true intent plane moves between sessions. Written in the same HDF5 layout as the real files."""
    import h5py
    rng = np.random.default_rng(seed); base = np.random.default_rng(base_seed); fs = 250.0; T = int(minutes * 60 * fs); t = np.arange(T) / fs
    gx, gy = np.meshgrid(np.arange(8), np.arange(8)); grid = np.c_[gx.ravel(), gy.ravel()] * 10.0                 # 8x8 grid, 10-unit spacing
    cur = np.zeros((T, 2)); tgt = np.zeros((T, 2)); pos = grid[rng.integers(64)].copy(); i = 0
    while i < T:
        new = grid[rng.integers(64)]
        if np.allclose(new, pos): continue
        dur = int(rng.uniform(0.5, 0.9) * fs); delay = int(rng.uniform(0.1, 0.2) * fs); n = delay + dur; e = min(T, i + n)
        tau = np.clip((np.arange(e - i) - delay) / dur, 0, 1); s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        cur[i:e] = pos + (new - pos) * s[:, None] + rng.normal(0, 0.05, (e - i, 2)); tgt[i:e] = new; pos = new; i = e
    y = tgt - cur; sd = y.std(0).mean(); z = np.zeros((T, k)); z[:, :2] = y / sd
    for j in range(2, k):                                                                                    # slow non-Gaussian nuisance
        from scipy.signal import lfilter
        zz = lfilter([0.1], [1, -0.995], rng.standard_t(3, T))
        z[:, j] = np.sign(zz) * np.abs(zz) ** 1.3 / np.std(zz)
    M0 = base.normal(size=(n_chan, k)) / np.sqrt(k); b = base.normal(0, 0.5, n_chan)
    Q = np.linalg.qr(rng.normal(size=(k, k)))[0] if drift else np.eye(k); M = M0 @ Q
    z = np.clip(z, -3, 3); rate = np.clip(np.exp(np.log(15.0) + b + 0.9 * z @ M.T), 0, 150)                                                            # Hz, T x n_chan
    names = [f"M1 {c + 1:03d}" for c in range(n_chan)]; trains = []
    for c in range(n_chan):
        nspk = rng.poisson(rate[:, c] / fs); ts = np.repeat(t, nspk) + rng.uniform(0, 1 / fs, nspk.sum()); trains.append(np.sort(ts))
    with h5py.File(path, "w") as f:
        f["t"] = t[None, :]; f["cursor_pos"] = cur.T; f["target_pos"] = tgt.T                                  # MATLAB-style (2 x T) storage
        rg = f.create_group("#refs#"); ref_t = h5py.special_dtype(ref=h5py.Reference)
        cn = f.create_dataset("chan_names", (n_chan, 1), dtype=ref_t)
        for c, nm in enumerate(names): d = rg.create_dataset(f"n{c}", data=np.array([ord(ch) for ch in nm], dtype=np.uint16)[:, None]); cn[c, 0] = d.ref
        shape = (n_units, n_chan) if transposed_spikes else (n_chan, n_units); sp = f.create_dataset("spikes", shape, dtype=ref_t)
        for c in range(n_chan):
            for u in range(n_units):
                d = rg.create_dataset(f"s{c}_{u}", data=trains[c][:, None] if u == 0 else np.zeros((2, 1), dtype=np.uint64))
                sp[(u, c) if transposed_spikes else (c, u)] = d.ref
    return Q


def cmd_mock(a):
    os.makedirs(a.out, exist_ok=True); dates = ["20160601", "20160603", "20160610", "20160615", "20160701", "20160720", "20160801", "20160901"]
    for i in range(a.sessions):
        p = os.path.join(a.out, f"indy_{dates[i % len(dates)]}_{i // len(dates) + 1:02d}.mat"); make_mock_session(p, seed=a.seed + i, minutes=a.minutes, drift=bool(i), transposed_spikes=bool(a.transposed)); print("wrote", p, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download"); p.add_argument("--out", required=True); p.add_argument("--monkey", default="indy", choices=["indy", "loco", "all"]); p.add_argument("--max-files", type=int, default=None); p.add_argument("--record", default=ZENODO_RECORD); p.set_defaults(fn=cmd_download)
    p = sub.add_parser("inspect"); p.add_argument("file"); p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("mock"); p.add_argument("--out", required=True); p.add_argument("--sessions", type=int, default=6); p.add_argument("--minutes", type=float, default=8.0); p.add_argument("--seed", type=int, default=0); p.add_argument("--transposed", action="store_true"); p.set_defaults(fn=cmd_mock)
    a = ap.parse_args(); a.fn(a)
