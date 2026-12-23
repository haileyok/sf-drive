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


def _cafe():
    # the woman at the café table on Columbus: another mix, a softer jaw, nobody in particular
    r = np.random.default_rng(29); c = r.normal(0, .70, 100); c[0] = 1.55
    return c


class People(dict):
    """the two above, and the near crowd: blender/people/heads.py writes one file each (WORK/near_<look>.json) with the same numbers"""
    def __missing__(self, name):
        f = os.path.join(WORK, name + ".json")
        if not os.path.exists(f):
            raise KeyError(name)
        d = json.load(open(f)); c = np.array(d.pop("coeffs"), np.float64); d["identity"] = lambda: c
        self[name] = d
        return d


PEOPLE = People({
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
            # mid-blue denim, less saturated than a fresh dye (the weave's white weft makes it greyer where it shows), worn paler at the edges and folds
            jacket=dict(dye=((.014, .021, .042), (.038, .060, .108), (.090, .132, .200), (.195, .250, .315), (.37, .41, .45)), base=.33, fade=.20, wear=.26, thread=(.36, .165, .045)),
            jeans=dict(dye=((.008, .008, .010), (.017, .017, .019), (.036, .036, .039), (.080, .079, .080), (.17, .165, .16)), base=.30, fade=.20, thread=(.050, .048, .046)),
            tee=dict(color=(.62, .585, .52)),
        ),
    ),
    "cafe": dict(
        identity=_cafe,
        rest={"eyeBlink_L": .05, "eyeBlink_R": .05, "eyeSquint_L": .10, "eyeSquint_R": .08, "mouthSmile_L": .22, "mouthSmile_R": .20, "mouthShrugLower": .10},
        touch=dict(nose=.13, lips=.16, chin=.17, brow=1.3),
        jaw=.93, taper=.05,
        head_scale=1.0, stature=.995,
        skin=dict(melanin=.55, blood=.22, freckles=.12, seed=23),
        iris=(.040, .026, .017),
        hair=dict(color=(.030, .020, .015), seed=9, lift=.0075, loose=6, wisps=2),
        clothes=dict(
            # a waxed cotton jacket, olive; mid-blue jeans; a navy tee
            jacket=dict(dye=((.014, .016, .008), (.030, .034, .018), (.060, .066, .036), (.110, .115, .070), (.20, .20, .14)), base=.30, fade=.10, thread=(.10, .095, .06)),
            jeans=dict(dye=((.010, .018, .042), (.025, .045, .095), (.060, .100, .175), (.140, .190, .270), (.30, .36, .44)), base=.38, fade=.22, thread=(.30, .26, .20)),
            tee=dict(color=(.030, .038, .065)),
        ),
    ),
})


def identity(name):
    return np.asarray(PEOPLE[name]["identity"](), np.float64)
