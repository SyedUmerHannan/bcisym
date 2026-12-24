"""Execute the code cells of a notebook directly in the CURRENT interpreter (no Jupyter kernel), continuing after cell errors.
Used to run the authors' notebooks inside a Python 3.9 virtual environment where starting a Jupyter kernel is unreliable.
Magics (%, %%) and shell lines (!) are removed; get_ipython() and display() are stubbed; matplotlib uses the Agg backend (figures saved by the notebook's own savefig calls are kept).
Usage: python exec_notebook.py NOTEBOOK.ipynb WORKDIR [LOGFILE]"""
import sys, os, json, traceback, builtins, time
nbpath, cwd = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.environ.setdefault("MPLBACKEND", "Agg"); os.chdir(cwd); sys.path.insert(0, cwd)
class _IP:
    def run_line_magic(self, *a, **k): return None
    def run_cell_magic(self, *a, **k): return None
    def magic(self, *a, **k): return None
    def system(self, cmd): return os.system(cmd)
    def getoutput(self, cmd): return os.popen(cmd).read().splitlines()
builtins.get_ipython = lambda: _IP()
builtins.display = lambda *a, **k: print(*a)
nb = json.load(open(nbpath)); g = {"__name__": "__main__"}; n_err = 0; t0 = time.time()
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    src = "".join(c["source"]); lines = [l for l in src.splitlines() if not l.lstrip().startswith(("%", "!"))]
    if not "".join(lines).strip(): continue
    print(f"[cell {i}] running ({time.time() - t0:.0f}s elapsed)", flush=True)
    try: exec(compile("\n".join(lines), f"<cell {i}>", "exec"), g)
    except BaseException as e:
        n_err += 1; print(f"[cell {i}] ERROR {type(e).__name__}: {str(e)[:300]}", flush=True); traceback.print_exc(limit=4)
        if isinstance(e, KeyboardInterrupt): break
print(f"FINISHED {os.path.basename(nbpath)}: {n_err} cell errors in {time.time() - t0:.0f}s", flush=True)
