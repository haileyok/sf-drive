"""Lists recordings on archive.org that are in the public domain.   python -I pipeline/sound/seek.py "<query>" [rows]"""
import json, sys, urllib.parse, urllib.request
q, rows = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "50"
u = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode([("q", f"({q}) AND mediatype:audio AND (licenseurl:*zero* OR licenseurl:*publicdomain*)"), ("rows", rows), ("output", "json")] + [("fl[]", f) for f in ("identifier", "title", "licenseurl", "item_size")])
d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "asset-fetch/1.0"}), timeout=90))["response"]
print(d["numFound"])
for x in d["docs"]:
    print(x["identifier"], "|", str(x.get("title"))[:110], "|", ("zero" if "zero" in x["licenseurl"] else "mark"), "|", (x.get("item_size") or 0) >> 20, "MB")
