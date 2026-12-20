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
        rest={"eyeBlink_L": .03, "eyeBlink_R": .03, "eyeSquint_L": .06, "eyeSquint_R": .06, "mouthSmile_L": .11, "mouthSmile_R": .14, "mouthShrugLower": .20, "mouthRollLower": .05},
        touch=dict(nose=.13, lips=.16, chin=.17, brow=1.3),
        jaw=.905, taper=.055,                              # width at the corners of the jaw; how much narrower between them and the chin
        head_scale=1.02, stature=1.025,                 # of the head in the body's space (1.64 m); of the whole
        skin=dict(melanin=.38, blood=.26, freckles=1.0, seed=11),
        iris=(.118, .150, .115),
        hair=dict(color=(.37, .118, .034), seed=5, lift=.0085, loose=10, wisps=3),
        # linear colours; dye: from fresh to worn; base: how worn the cloth is where nothing rubs; fade: more at knees, thighs, shoulders, elbows
        clothes=dict(
            jacket=dict(dye=((.012, .022, .050), (.034, .064, .125), (.085, .145, .235), (.190, .270, .360), (.36, .43, .49)), base=.34, fade=.14, thread=(.30, .150, .045)),
            jeans=dict(dye=((.008, .008, .010), (.017, .017, .019), (.036, .036, .039), (.080, .079, .080), (.17, .165, .16)), base=.30, fade=.20, thread=(.050, .048, .046)),
            tee=dict(color=(.62, .585, .52)),
        ),
    ),
}


def identity(name):
    return np.asarray(PEOPLE[name]["identity"](), np.float64)
