"""Describe every file under a data directory and write manifest.json (+ manifest_summary.txt, easy to paste/upload).
Also unpacks .zip/.tar archives it finds. Reads only headers/metadata, never whole arrays.
Usage: python colab/inspect_data.py DATA_DIR      (or import and call main(DATA_DIR) from a notebook cell)"""
import os, sys, json, zipfile, tarfile
import numpy as np


def _npy_header(fobj):
    ver = np.lib.format.read_magic(fobj)
    rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    shape, _, dtype = rd(fobj)
    return tuple(shape), str(dtype)


def describe(path):
    ext = os.path.splitext(path)[1].lower(); info = {}
    try:
        with open(path, "rb") as fh: magic = fh.read(8)
        if ext in (".h5", ".hdf5", ".nwb") or magic[:4] == b"\x89HDF":
            import h5py
            with h5py.File(path, "r") as f:
                items = []
                def visit(name, obj):
                    if len(items) < 200:
                        items.append((name, tuple(obj.shape), str(obj.dtype)) if hasattr(obj, "shape") else (name, "group"))
                f.visititems(visit); info["h5_items"] = items
        elif ext == ".mat":
            from scipy.io import whosmat
            info["mat_vars"] = [(n, s, t) for n, s, t in whosmat(path)][:200]
        elif ext == ".npz":
            with zipfile.ZipFile(path) as z:
                info["npz"] = {}
                for n in z.namelist()[:200]:
                    with z.open(n) as m: info["npz"][n] = _npy_header(m)
        elif ext == ".npy":
            with open(path, "rb") as m: info["npy"] = _npy_header(m)
        elif ext in (".csv", ".txt", ".tsv", ".json", ".md"):
            info["head"] = open(path, "r", errors="ignore").read(600)
        elif ext == ".pkl":
            info["note"] = "pickle: not opened (may execute code); describe its contents yourself"
    except ImportError as e:
        info["error"] = f"missing library: {e} (pip install h5py)"
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def unpack_archives(root):
    done = []
    for dp, dn, fns in os.walk(root):
        dn[:] = [d for d in dn if not d.startswith("unzipped_") and d != ".git"]
        for fn in fns:
            p = os.path.join(dp, fn); out = os.path.join(dp, "unzipped_" + fn.rsplit(".", 1)[0].replace(".tar", ""))
            if os.path.isdir(out): continue
            try:
                if fn.lower().endswith(".zip"):
                    with zipfile.ZipFile(p) as z: z.extractall(out)
                elif fn.lower().endswith((".tar", ".tar.gz", ".tgz")):
                    with tarfile.open(p) as t: t.extractall(out)
                else: continue
                done.append(os.path.relpath(p, root)); print("unpacked", os.path.relpath(p, root))
            except Exception as e:
                print("could not unpack", fn, type(e).__name__, e)
    return done


def main(root, unpack=True):
    if not os.path.isdir(root): raise SystemExit(f"{root} does not exist: upload the data there first")
    if unpack: unpack_archives(root)
    man = []
    for dp, dn, fns in os.walk(root):
        dn[:] = [d for d in dn if d != ".git"]
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            if fn.endswith(".part") or fn in ("manifest.json", "manifest_summary.txt") or fn.startswith("download_status"): continue
            e = dict(path=os.path.relpath(p, root), size_mb=round(os.path.getsize(p) / 1e6, 3)); e.update(describe(p)); man.append(e)
    json.dump(man, open(os.path.join(root, "manifest.json"), "w"), indent=1, default=str)
    lines = [f"{len(man)} files under {root}"]
    for e in man:
        lines.append(f"{e['size_mb']:>10.2f} MB  {e['path']}")
        for k in ("mat_vars", "h5_items", "npz", "npy", "note", "error"):
            if k in e:
                v = e[k]; v = list(v.items()) if isinstance(v, dict) else v
                lines.append(f"      {k}: " + ("; ".join(map(str, v[:25])) + (f"  ... (+{len(v)-25} more)" if isinstance(v, list) and len(v) > 25 else "") if isinstance(v, list) else str(v)))
        if "head" in e: lines.append("      head: " + e["head"][:200].replace("\n", " | "))
    open(os.path.join(root, "manifest_summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines[:80])); print(f"\nWrote {os.path.join(root, 'manifest.json')} and manifest_summary.txt  ({len(man)} files)")
    return man


if __name__ == "__main__":
    main(sys.argv[1])
