"""North of the city's tiles (z 2560 on): the sandbox's heights made round7's wherever round7 has them, so that BUILDINGS' houses there (which
stand on round7's ground_h_final plus the kerb) and the tiles agree. Round7's grid ends at z 2860 (its core plus 300 m); from 2851 to 2859
the two are blended, beyond that the sandbox's own surface (the same lidar, the same steps) goes on alone. The canopy (which needs the city's
footprints) is round7's too, and nothing beyond its grid, where only the waterfront is.

  SF_WORK=<sandbox work> python heights.py <round7 work> [canopy]      after ground.py ... drops, before ground_mesh / ground_far
"""
import sys
from pathlib import Path

import numpy as np

R7X0, R7Z0 = -3584 - 300, -3328 - 300          # round7's core less its margin
BLEND = (2851.0, 2859.0)
KEYS = ("street", "road", "lot", "lower", "upper", "deck", "final")


def main(r7, work):
    from heightfield import X0, Z0, NX, NZ
    for k in KEYS:
        A = np.load(Path(r7) / f"ground_h_{k}.npy", mmap_mode="r")
        f, own = Path(work) / f"ground_h_{k}.npy", Path(work) / f"ground_h_{k}_own.npy"
        if not own.exists():                                    # the sandbox's own surface, kept so that this step can run again
            own.write_bytes(f.read_bytes())
        B = np.load(own)
        z = (Z0 + np.arange(NZ)).astype(int)
        x = (X0 + np.arange(NX)).astype(int)
        rows = np.flatnonzero((z - R7Z0 >= 0) & (z - R7Z0 < A.shape[0]) & (z < BLEND[1]))
        cols = np.flatnonzero((x - R7X0 >= 0) & (x - R7X0 < A.shape[1]))
        a = np.asarray(A[np.ix_(z[rows] - R7Z0, x[cols] - R7X0)], np.float64)
        w = np.clip((BLEND[1] - z[rows]) / (BLEND[1] - BLEND[0]), 0, 1)[:, None]
        b = B[np.ix_(rows, cols)]
        d = a - b
        B[np.ix_(rows, cols)] = (w * a + (1 - w) * b).astype(B.dtype)
        np.save(f, B)
        print(f"{k}: {len(rows)} rows from round7; moved by p1/50/99 {np.round(np.percentile(d, [1, 50, 99]), 3)} m", flush=True)
    canopy(r7, work)


def canopy(r7, work):
    from heightfield import X0, Z0, NX, NZ
    A = np.load(Path(r7) / "canopy.npy", mmap_mode="r")
    C = np.zeros((NZ, NX), np.float32)
    z = (Z0 + np.arange(NZ)).astype(int)
    x = (X0 + np.arange(NX)).astype(int)
    rows = np.flatnonzero((z - R7Z0 >= 0) & (z - R7Z0 < A.shape[0]))
    cols = np.flatnonzero((x - R7X0 >= 0) & (x - R7X0 < A.shape[1]))
    C[np.ix_(rows, cols)] = A[np.ix_(z[rows] - R7Z0, x[cols] - R7X0)]
    np.save(Path(work) / "canopy.npy", C)
    print(f"canopy: {len(rows)} rows from round7, covers {(C > 0).mean():.1%}", flush=True)


if __name__ == "__main__":
    import os
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))
    if sys.argv[2:] == ["canopy"]:
        canopy(sys.argv[1], os.environ["SF_WORK"])
    else:
        main(sys.argv[1], os.environ["SF_WORK"])
