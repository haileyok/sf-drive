"""Where the coupe stands, on round7's ground: venv/bin/python engine/export/people_coupe.py [stage folder]
Each wheel rests where its tyre meets the road (the highest of a few points across the tread, so that a wheel by the gutter does not sink into it);
the body follows the four in height, pitch and roll. Writes coupe.json into the stage folder for people_coupe.mjs."""
import json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import people_world as world  # noqa: E402

STAGE = Path.home() / "scratch-ref/sf-drive/work/player/engine/stage"
MANIFEST = world.ROUND / "assets/props/manifest.json"
KEY = "car.v11"
# The kerb by the player's corner is no place to park: a stop line, the scramble crossing and three lanes where the traffic queues (props puts its stopped
# cars there); east of it a driveway (x 855..862) and round7's parked rows, full up to x 880 on the south side. So: the next free stall of the south
# row, Broadway eastbound, nose east, one stall on from round7's last car there (878.48, 2181.36).
AT = dict(x=884.55, z=2182.30, heading=1.40)               # the kerb at z 2181.0 here; 0.3 m from the tyres to it
PAINT = 0x6E0D10                                            # the coupe's red, as src/game/drive.ts has it


def place(ground, kind, x, z, h):
    right, fwd = np.array([math.cos(h), -math.sin(h)]), np.array([math.sin(h), math.cos(h)])
    half = kind["size"][0] / 2
    contact = []
    for hx, hy, hz in kind["wheels"]:
        # across the tread (a tyre is about 0.2 m wide) and a little before and behind the hub
        pts = [np.array([x, z]) + (hx + a) * right + (hz + b) * fwd for a in (-.08, 0, .08) for b in (-.05, 0, .05)]
        y = ground.at([p[0] for p in pts], [p[1] for p in pts])
        contact.append((hx, hz, np.nanmax(y)))
    c = np.array(contact)
    # a plane through the four: y = y0 + a*x + b*z in the car's frame
    A = np.c_[np.ones(4), c[:, 0], c[:, 1]]
    y0, a, b = np.linalg.lstsq(A, c[:, 2], rcond=None)[0]
    pitch = -math.atan(b)                                   # nose down is positive pitch in Babylon's yaw-pitch-roll (props.mjs matrix)
    roll = math.atan(a)
    return dict(y=float(y0), pitch=pitch, roll=roll, wheels=c.tolist(), half=half)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else STAGE
    kinds = json.load(open(MANIFEST))["kinds"]
    ground = world.Ground()
    p = place(ground, kinds[KEY], AT["x"], AT["z"], AT["heading"])
    j = dict(key=KEY, x=AT["x"], z=AT["z"], heading=AT["heading"], paint=PAINT, **p)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(j, open(out / "coupe.json", "w"), indent=1)
    print(json.dumps(j))


if __name__ == "__main__":
    main()
