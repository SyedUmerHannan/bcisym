"""Download the public datasets used for the real-data test (Dryad) into <data_dir>. Resumable, fails soft.
Usage: python colab/get_data.py DATA_DIR [wilson|nomad|both]
NOTE: written without network access to test against; if Dryad changes its API or blocks scripted downloads, the script
prints the manual dataset page to download from and records the outcome in DATA_DIR/download_status.json."""
import os, sys, json, time, shutil, zipfile, subprocess, urllib.parse
try:
    import requests
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "requests"]); import requests

UA = {"User-Agent": "Mozilla/5.0 (research data fetch for bci_symbreak)"}
SITE = "https://datadryad.org"
API = SITE + "/api/v2"
DATASETS = {
    "wilson": dict(doi="10.5061/dryad.1jwstqk6g", folder="Wilson2025_T5_cursor_unsupervised_recalibration", approx_gb=1.7,
                   note="Wilson et al. 2025 (Nat Biomed Eng): cursor-control sessions incl. radial-8, grid and random-target tasks"),
    "nomad": dict(doi="10.5061/dryad.q83bk3jtp", folder="Karpowicz2025_NoMAD", approx_gb=0.25,
                  note="Karpowicz et al. 2025 (Nat Commun): NoMAD example sessions (center-out reaching, 8 targets)"),
}
CODE_REPOS = {"wilson": "https://github.com/guyhwilson/nonstationarities"}


def _get(url, **kw):
    return requests.get(url, headers=UA, timeout=kw.pop("timeout", 90), **kw)


def list_files(doi):
    enc = urllib.parse.quote("doi:" + doi, safe="")
    r = _get(f"{API}/datasets/{enc}"); r.raise_for_status()
    meta = r.json()
    href = meta["_links"]["stash:version"]["href"]
    url = SITE + href + "/files"; files = []
    while url:
        r = _get(url); r.raise_for_status(); j = r.json()
        for f in j.get("_embedded", {}).get("stash:files", []):
            files.append(dict(name=f.get("path") or f.get("name"), size=int(f.get("size", 0) or 0), href=f["_links"]["stash:download"]["href"]))
        nxt = j.get("_links", {}).get("next", {}).get("href")
        url = (SITE + nxt) if nxt else None
    return files


def download(url, dest, expected=None, retries=4):
    """Resumable streaming download."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if expected and os.path.exists(dest) and os.path.getsize(dest) == expected:
        print(f"  have {os.path.basename(dest)} ({expected/1e6:.1f} MB), skipping"); return True
    part = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            hdr = dict(UA); 
            if have: hdr["Range"] = f"bytes={have}-"
            with requests.get(url, headers=hdr, stream=True, timeout=120, allow_redirects=True) as r:
                if r.status_code == 416:                                   # already complete
                    os.replace(part, dest); return True
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                if mode == "wb": have = 0
                done, t0, last = have, time.time(), have
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk); done += len(chunk)
                        if done - last > 200e6:
                            print(f"    {done/1e6:.0f} MB ({(done-have)/1e6/max(time.time()-t0,1e-6):.1f} MB/s)"); last = done
            os.replace(part, dest); print(f"  saved {os.path.basename(dest)} ({os.path.getsize(dest)/1e6:.1f} MB)"); return True
        except Exception as e:
            print(f"  attempt {attempt}/{retries} failed: {type(e).__name__}: {e}"); time.sleep(3 * attempt)
    return False


def fetch(key, data_dir):
    cfg = DATASETS[key]; out = os.path.join(data_dir, cfg["folder"]); os.makedirs(out, exist_ok=True)
    status = dict(dataset=key, doi=cfg["doi"], page=f"{SITE}/dataset/doi:{cfg['doi']}", ok=False, files=[], error=None)
    print(f"\n== {key}: {cfg['note']} (about {cfg['approx_gb']} GB)")
    try:
        files = list_files(cfg["doi"]); print(f"  {len(files)} files listed")
        ok = True
        for f in files:
            ok &= download(SITE + f["href"], os.path.join(out, f["name"]), f["size"] or None)
            status["files"].append(f["name"])
        status["ok"] = bool(ok)
    except Exception as e:
        status["error"] = f"listing failed: {type(e).__name__}: {e}"; print("  ", status["error"])
        print("  trying whole-dataset zip download ...")
        enc = urllib.parse.quote("doi:" + cfg["doi"], safe="")
        zp = os.path.join(out, "dataset_full.zip")
        status["ok"] = bool(download(f"{API}/datasets/{enc}/download", zp)); status["files"] = ["dataset_full.zip"] if status["ok"] else []
    if not status["ok"]:
        print(f"  !! automatic download did not work. Download manually from {status['page']} and put the files in:\n     {out}")
    for fn in os.listdir(out):                                             # unzip archives
        if fn.endswith(".zip") and not os.path.isdir(os.path.join(out, "unzipped_" + fn[:-4])):
            try:
                with zipfile.ZipFile(os.path.join(out, fn)) as z: z.extractall(os.path.join(out, "unzipped_" + fn[:-4]))
                print("  unzipped", fn)
            except Exception as e: print("  could not unzip", fn, e)
    if key in CODE_REPOS and shutil.which("git"):
        dst = os.path.join(data_dir, f"{key}_code")
        if not os.path.isdir(dst):
            rc = subprocess.call(["git", "clone", "--depth", "1", CODE_REPOS[key], dst]); status["code_repo_cloned"] = (rc == 0)
    json.dump(status, open(os.path.join(out, "download_status.json"), "w"), indent=2)
    return status


if __name__ == "__main__":
    data_dir = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else "both"
    keys = list(DATASETS) if which == "both" else [which]
    res = [fetch(k, data_dir) for k in keys]
    json.dump(res, open(os.path.join(data_dir, "download_status_all.json"), "w"), indent=2)
    print("\nSummary:", {r["dataset"]: r["ok"] for r in res})
    sys.exit(0 if all(r["ok"] for r in res) else 1)
