"""
smoke_test.py: executes the whole notebook on CPU with tiny data (LAB_SMOKE=1) to catch code errors
before class. It does not check quality; the real run needs a GPU (Colab T4).

    .venv/bin/python smoke_test.py [workdir]          # tiny dry-run (~3 min)
    .venv/bin/python smoke_test.py [workdir] --full   # full data on CPU/MPS in fp32 (~30-60 min): checks quality
"""
import os, sys, time, tempfile
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = "--full" in sys.argv
args = [a for a in sys.argv[1:] if a != "--full"]
work = args[0] if args else tempfile.mkdtemp(prefix="lora-smoke-")
os.makedirs(work, exist_ok=True)
nb = nbformat.read(os.path.join(HERE, "LoRA_Structured_Extraction_LW4_S1.ipynb"), as_version=4)
for c in nb.cells:
    if "colab-only" in c.get("metadata", {}).get("tags", []):
        c.source = "print('skipped colab-only cell')"
os.environ["LAB_SMOKE"] = "0" if FULL else "1"
t0 = time.time()
NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": work}}).execute()
out = os.path.join(work, "executed.ipynb")
nbformat.write(nb, out)
print(f"✅ all cells executed in {time.time()-t0:.0f}s -> {out}")
