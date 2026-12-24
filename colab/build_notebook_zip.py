"""Rebuild colab/bci_symbreak.zip (top folder bci_symbreak/, as the notebooks expect) from the current repository."""
import os, zipfile
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(root, "colab", "bci_symbreak.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in (".git", "__pycache__"))
        for f in sorted(files):
            p = os.path.join(d, f)
            if p != out and not f.endswith(".pyc"):
                z.write(p, os.path.join("bci_symbreak", os.path.relpath(p, root)))
print("wrote", out)
