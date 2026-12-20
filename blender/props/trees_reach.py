"""trees_kit.reach() for all looks of a kind, in a Python of its own: Blender's scipy crashes on it.  venv/bin/python trees_reach.py in.pkl out.npz"""
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import trees_kit as K

PYTHON = Path(os.environ.get("SF_SCRATCH", Path.home() / "scratch-ref/sf-drive")) / "venv/bin/python"


def one(job):
    return K.reach(*job)


def all_looks(jobs):
    """jobs: what reach() takes, for each look -> what it returns, for each look"""
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "in.pkl", Path(d) / "out.npz"
        a.write_bytes(pickle.dumps(jobs))
        subprocess.run([PYTHON, "-B", __file__, a, b], check=True)
        z = np.load(b)
        return [({**j[0], **{k.split(".", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}.")}}, int(z["tubes"][i])) for i, j in enumerate(jobs)]


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(4) as p:
        done = p.map(one, pickle.loads(Path(sys.argv[1]).read_bytes()), 1)
    np.savez(sys.argv[2], tubes=[n for _, n in done], **{f"{i}.{k}": m[k] for i, (m, _) in enumerate(done) for k in ("pos", "nrm", "uv", "col", "idx")})
