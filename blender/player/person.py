"""What makes one person: everything the other scripts read. A second person is a second dictionary."""
import json, os
import numpy as np

WORK = os.path.expanduser("~/scratch-ref/sf-drive/work/player")


def _girl():
    # a mix of the 100 shapes of ICT-FaceKit, found on contact sheets of random mixes; nobody in particular
    r = np.random.default_rng(7); c = r.normal(0, .85, (24, 100)); c[:, 0] = r.uniform(1.3, 2.3, 24)
    q = np.random.default_rng(3); base = c[0] * .6 + c[8] * .6; base[0] = 1.75
    base = (base + q.normal(0, .45, 100)) * .8 + c[12] * .35; base[0] = 1.4
    return base


PEOPLE = {
    "girl": dict(
        identity=_girl,
        # how the face is at rest: shares of ICT's expressions
        rest={"eyeBlink_L": .15, "eyeBlink_R": .15, "eyeSquint_L": .06, "eyeSquint_R": .06, "mouthSmile_L": .11, "mouthSmile_R": .14, "mouthShrugLower": .20, "mouthRollLower": .05},
        jaw=.95,                                          # width at the corners of the jaw
        head_scale=1.02, stature=1.025,                 # of the head in the body's space (1.64 m); of the whole
        skin=dict(melanin=.37, blood=.32, freckles=1.0, seed=11),
        iris=(.115, .165, .125),
        hair=dict(color=(.36, .098, .022), seed=5),
    ),
}


def identity(name):
    return np.asarray(PEOPLE[name]["identity"](), np.float64)
