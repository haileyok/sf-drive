"""Atomic writes: readers in other processes see the old file or the new one, never half of one."""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

from common import OUT


def put(path: Path, v, **kw):
    """Arrays to .npy, PIL images by suffix, bytes and str as they are, anything else pickled."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".part" + path.suffix)
    if path.suffix == ".npy":
        np.save(tmp, v)
    elif isinstance(v, bytes):
        tmp.write_bytes(v)
    elif isinstance(v, str):
        tmp.write_text(v)
    elif hasattr(v, "save"):
        v.save(tmp, **kw)
    else:
        with open(tmp, "wb") as f:
            pickle.dump(v, f)
    tmp.replace(path)


def tile_file(name):
    """public/data/ground/{name}, or the same in $SF_GROUND for trying things out."""
    return Path(os.environ.get("SF_GROUND") or OUT / "ground") / name
