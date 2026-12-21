"""Puts what people.json of one folder names into another, people.json last:  py stage.py <from> <to> [clean]
clean: pictures and forms in <to> that are no longer named go, each by its name (only files that end in .<hash>.webp, .avif or .bin)."""
import json, os, re, shutil, sys


def named(d): L = d["looks"]; return [d["files"]["crowd"], d["files"]["moves"]] + [p for q in d["files"].get("cloth", {}).values() for p in q.values()] + [p for l in L for p in l["pictures"].values()] + [p for l in L if l["forms"][0] for p in (l["forms"][0]["file"], *l["forms"][0]["pictures"].values())]


if __name__ == "__main__":
    a, b = sys.argv[1:3]; names = named(json.load(open(a + "/people.json"))); os.makedirs(b + "/look", exist_ok=True)
    for n in names:
        if not os.path.exists(f"{b}/{n}"): shutil.copyfile(f"{a}/{n}", f"{b}/{n}.part"); os.replace(f"{b}/{n}.part", f"{b}/{n}")
    for n in ("moves.json", "people.json"): shutil.copyfile(f"{a}/{n}", f"{b}/{n}.part"); os.replace(f"{b}/{n}.part", f"{b}/{n}")
    old = [n for s in ("", "look/") for n in (s + f for f in os.listdir(b + "/" + s)) if re.search(r"\.[0-9a-f]{10}\.(webp|avif|bin)$", n) and n not in names]
    if "clean" in sys.argv[3:]:
        for n in old: os.remove(f"{b}/{n}")
    print(len(names), "files,", sum(os.path.getsize(f"{b}/{n}") for n in names) // 1000, "kB;", len(old), "old ones", "gone" if "clean" in sys.argv[3:] else "left")
