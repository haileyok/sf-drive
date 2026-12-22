"""House numbers for the doors of engine/export/houses.ts (entrances): the city's lot of each building (pipeline caches bld_final.pkl and bld_parcels.pkl in work/)
gives the first and last number of its address and the street.

  ~/scratch-ref/sf-drive/venv/bin/python -I engine/export/houses_addr.py

Writes ~/scratch-ref/sf-drive/work/houses/addresses.json: building id -> [first number, last number, street]. Buildings whose lot has no number (0) are left out.
"""
import json
import os
import pickle
import re

WORK = os.path.expanduser("~/scratch-ref/sf-drive/work/")


def num(v):
    m = re.match(r"\s*(\d+)", str(v or ""))
    return int(m.group(1)) if m else 0


with open(WORK + "bld_parcels.pkl", "rb") as h:
    lots = pickle.load(h)
with open(WORK + "bld_final.pkl", "rb") as h:
    recs = pickle.load(h)
out = {}
for r in recs:
    a = r.get("addr") or ""
    m = re.match(r"(\d+)\s+(.+)", a)
    if not m or int(m.group(1)) == 0:
        continue
    first = int(m.group(1))
    p = lots.get(r.get("mbl")) if r.get("mbl") else None
    last = num(p.get("to")) if p else 0
    if last < first or last - first > 200 or (last - first) % 2:
        last = first
    out[str(r["id"])] = [first, last, m.group(2).title()]
os.makedirs(WORK + "houses", exist_ok=True)
with open(WORK + "houses/addresses.json", "w") as h:
    json.dump(out, h, separators=(",", ":"))
spans = sum(1 for v in out.values() if v[1] > v[0])
print("addresses:", len(out), "of", len(recs), "buildings;", spans, "with more than one number")
