"""The ground's tiles in their small form, for the download: python tools/squeeze_ground.py <data folder of a copy> [out]   (tools/play.sh runs it on every copy)

data/ground, data/markings and data/wear: positions to 4 mm (2 mm in height), the coarse tiles to 16 mm (8 mm), corners in the order in which the card
wants them, everything as differences (pipeline/sfm_small.py). Packed they are half as large, wear and paint a third. What is kept in WORK/squeeze is only made
again when it changes. The workshop's own files stay as they are: no script that works on them should meet rounded numbers."""
import hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import sfm  # noqa: E402
import sfm_small  # noqa: E402

WAY = b"1"                                                            # another number when a file is made in another way
KEEP = Path(os.environ.get("SF_WORK", Path.home() / "scratch-ref/sf-drive/work")) / "squeeze/ground"


def form(m, far, over):
    """`over`: laid over the ground and lets something through, so what comes later has to stay on top"""
    return sfm_small.tight(m, 1 / 64, 1 / 128, 1 / 128) if far else sfm_small.tight(m, sort=not over)


def one(job):
    src, dst = job
    raw = src.read_bytes()
    kept = KEEP / hashlib.sha256(WAY + raw).hexdigest()[:24]
    if not kept.exists():
        t = kept.with_name(f"tmp{os.getpid()}")
        L = [m for m in sfm.read(src) if len(m["index"])]
        sfm.write(t, [form(m, src.stem.endswith("_far"), src.parent.name == "wear") for m in L])
        os.replace(t, kept)
    t = dst.with_name(f".{dst.name}")
    t.write_bytes(kept.read_bytes())
    os.replace(t, dst)
    return len(raw), dst.stat().st_size


def small(f):
    with open(f, "rb") as h:
        return b'"type":"z16"' in h.read(4096)


if __name__ == "__main__":
    data = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else data
    assert out != (ROOT / "public/data").resolve() and not (out / "ground").is_symlink(), "only in a copy"
    jobs = []
    for d in ("ground", "markings", "wear"):
        (out / d).mkdir(parents=True, exist_ok=True)
        jobs += [(f, out / d / f.name) for f in sorted((data / d).glob("*.sfm")) if not small(f)]
    KEEP.mkdir(parents=True, exist_ok=True)
    if jobs:
        first = one(jobs[0])                                          # numba writes its machine code down once, not twelve times
        with ProcessPoolExecutor(int(os.environ.get("SF_PROCS", 12))) as ex:
            L = [first, *ex.map(one, jobs[1:], chunksize=8)]
        print(f"ground, paint and wear: {len(L)} files, {sum(a for a, _ in L) / 1e6:.0f} -> {sum(b for _, b in L) / 1e6:.0f} MB before packing")
