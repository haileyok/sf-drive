"""One file of the light that the landmarks' own lamps throw on the ground: WORK/landmark_light.npz, read by nightlight.py.

  python landmark_light.py [folder]      with the files of `blender/landmarks/<name>.py -- --ground` (groundlight.py), by default scratch-ref/sf-drive/work/landmarks/ground

cell (n, 2): floor(x), floor(z) in world metres; lux (n, 3): linear RGB. Lights of two buildings on one spot are added.
"""
import sys
from pathlib import Path

import numpy as np

from common import WORK

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "scratch-ref/sf-drive/work/landmarks/ground"
z = [np.load(f) for f in sorted(folder.glob("*.npz"))]
cell, at = np.unique(np.concatenate([q["cell"] for q in z]), axis=0, return_inverse=True)
lux = np.zeros((len(cell), 3), np.float32)
np.add.at(lux, at.ravel(), np.concatenate([q["lux"] for q in z]))
np.savez_compressed(WORK / "landmark_light.npz", cell=cell.astype(np.int32), lux=lux)
print(len(z), "landmarks,", len(cell), "cells, brightest", lux.max().round(), "lux, over 32 lux:", int((lux.max(1) > 32).sum()), "->", WORK / "landmark_light.npz")
