"""File names of archive.org items.   python -I pipeline/sound/listing.py <cache folder> <item> ..."""
import json, os, sys, time, urllib.request
cache = sys.argv[1]
for item in sys.argv[2:]:
    at = os.path.join(cache, item + ".json")
    if not os.path.exists(at):
        time.sleep(1)
        open(at, "wb").write(urllib.request.urlopen(urllib.request.Request("https://archive.org/metadata/" + item, headers={"User-Agent": "asset-fetch/1.0"}), timeout=90).read())
    d = json.load(open(at)); m = d.get("metadata", {})
    print("==", item, "|", m.get("licenseurl"), "|", m.get("creator"))
    for f in d.get("files", []):
        if f.get("source") == "original" and f["name"].lower().endswith((".wav", ".flac", ".mp3", ".aif", ".aiff", ".ogg")):
            print("  ", f["name"], "|", f.get("length"), "|", int(f.get("size", 0)) >> 10, "KB")
