"""Writer (and small reader) for the SFM1 mesh container described in docs/ARCHITECTURE.md."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def _conv(name: str, a: np.ndarray):
    a = np.asarray(a)
    if name == "normal":
        b = np.zeros((len(a), 4), np.int8)
        b[:, :3] = np.clip(np.rint(a[:, :3] * 127), -127, 127)
        return b, "i8n", 4
    if name == "color":
        c = np.asarray(a)
        if c.dtype != np.uint8:
            c = np.clip(np.rint(c * 255), 0, 255).astype(np.uint8)
        if c.shape[1] == 3:
            c = np.column_stack([c, np.full(len(c), 255, np.uint8)])
        return c, "u8n", 4
    if a.ndim == 1:
        a = a[:, None]
    if a.dtype in (np.uint8, np.int8) and a.shape[1] == 4:      # bytes stay bytes: 0..1 or -1..1 in the shader
        return a, "u8n" if a.dtype == np.uint8 else "i8n", 4
    a = a.astype(np.float32)
    return a, "f32", a.shape[1]


def write(path, meshes: list[dict]):
    """meshes: [{name, material, position (n,3), index (m,3) or flat, normal?, color?, uv?, <custom>?}]"""
    head, bufs, off = [], [], 0

    def put(b: bytes) -> int:
        nonlocal off
        at = off
        b += b"\0" * (-len(b) % 4)
        bufs.append(b)
        off += len(b)
        return at

    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for m in meshes:
        if "vertices" in m:                                     # made by sfm_small
            head.append({"name": m["name"], "material": m["material"], "vertices": m["vertices"], "indices": m["indices"]})
            if "blocks" in m:
                head[-1]["blocks"] = m["blocks"] | {"data": {k: put(b) for k, b in m["data"].items()}}
            else:
                head[-1] |= {"attributes": {k: d | {"offset": put(b)} for k, (d, b) in m["attributes"].items()}, "index": m["index"][0] | {"offset": put(m["index"][1])}}
            lo, hi = np.minimum(lo, m["box"][0]), np.maximum(hi, m["box"][1])
            continue
        pos = np.asarray(m["position"], np.float32)
        idx = np.asarray(m["index"], np.uint32).reshape(-1)
        if not len(idx):
            continue
        assert idx.max() < len(pos), f"{path}: index out of range in {m['name']}"
        assert np.isfinite(pos).all(), f"{path}: non-finite position in {m['name']}"
        lo, hi = np.minimum(lo, pos.min(0)), np.maximum(hi, pos.max(0))
        attrs = {}
        for k, v in m.items():
            if k in ("name", "material", "index"):
                continue
            a, t, s = _conv(k, v)
            assert len(a) == len(pos), f"{path}: {k} has {len(a)} rows for {len(pos)} vertices"
            attrs[k] = {"offset": put(a.tobytes()), "type": t, "size": s}
        head.append({"name": m["name"], "material": m["material"], "vertices": len(pos), "indices": len(idx),
                     "attributes": attrs, "index": {"offset": put(idx.tobytes()), "type": "u32"}})
    b = [round(float(v), 3) for v in (*lo, *hi)] if head else [0] * 6
    js = json.dumps({"meshes": head, "bounds": b}, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"SFM1" + struct.pack("<I", len(js)) + js + b"".join(bufs))


def read(path) -> list[dict]:
    raw = Path(path).read_bytes()
    assert raw[:4] == b"SFM1"
    n = struct.unpack_from("<I", raw, 4)[0]
    js, base = json.loads(raw[8:8 + n]), 8 + n
    dt = {"f32": np.float32, "i8n": np.int8, "u8n": np.uint8, "u32": np.uint32}
    out = []
    for m in js["meshes"]:
        if "blocks" in m or m["index"]["type"] != "u32":
            import sfm_small
            assert "blocks" not in m, f"{path}: outlines of houses, not a mesh"
            out.append(sfm_small.unfold(m, raw, base))
            continue
        r = {"name": m["name"], "material": m["material"]}
        for k, a in m["attributes"].items():
            r[k] = np.frombuffer(raw, dt[a["type"]], m["vertices"] * a["size"], base + a["offset"]).reshape(-1, a["size"])
        r["index"] = np.frombuffer(raw, np.uint32, m["indices"], base + m["index"]["offset"]).reshape(-1, 3)
        out.append(r)
    return out
