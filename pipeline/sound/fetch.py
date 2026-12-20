"""Fetches recordings that are in the public domain, each into its own folder, with a note of what they are.

    python -I pipeline/sound/fetch.py <raw folder> fsd:113216 fsd:99630 ...               clips of FSD50K (zenodo.org/records/4060432), only those marked CC0
    python -I pipeline/sound/fetch.py <raw folder> "ia:SSE_Library_VEHICLES/RACING/x.wav"  a file of an archive.org item, only if the item is CC0 or public domain

Writes <raw>/<name>/{sound.*,about.json}. fsd needs <raw>/fsd_meta/cc0.json (made from the dataset's own metadata).
"""
import json, os, re, sys, time, urllib.parse, urllib.request

UA = {"User-Agent": "asset-fetch/1.0"}


def ask(url):
    for t in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                return r.read()
        except Exception as e:
            if t == 3: raise
            time.sleep(4 * (t + 1))


raw = sys.argv[1]
cc0 = json.load(open(raw + "/fsd_meta/cc0.json"))
for what in sys.argv[2:]:
    kind, name = what.split(":", 1)
    if kind == "fsd":
        c = cc0.get(name)
        if not c: print(name, "isn't CC0"); continue
        to, url, ext = f"{raw}/fsd_{name}", f"https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/{c['set']}/{name}.wav", "wav"
        about = {"source": f"freesound.org sound {name} by {c['uploader']}, from FSD50K", "licence": "CC0 1.0", "title": c["title"], "about": re.sub("<[^>]+>", " ", c["description"])[:600]}
    else:
        item, path = name.split("/", 1)
        m = json.loads(ask("https://archive.org/metadata/" + item))["metadata"]
        if not re.search("publicdomain", m.get("licenseurl", "")): print(item, "isn't in the public domain"); continue
        to, url, ext = f"{raw}/ia_" + re.sub(r"[^A-Za-z0-9]+", "_", item + "_" + os.path.splitext(os.path.basename(path))[0])[:110], f"https://archive.org/download/{item}/" + urllib.parse.quote(path), path.rsplit(".", 1)[1]
        about = {"source": "archive.org/details/" + item, "licence": m["licenseurl"], "title": path, "about": str(m.get("title"))}
    if os.path.exists(to): continue
    body = ask(url)
    os.makedirs(to)
    open(f"{to}/sound.{ext}", "wb").write(body)
    json.dump(about, open(to + "/about.json", "w"), indent=1)
    print(os.path.basename(to), len(body) >> 10, "KB", about["title"], flush=True)
    time.sleep(0.4)
