"""The street trees of part `trees`: one tree grown from a species, a height and a seed (engine/export/trees.py places them).

How a tree is made
  crown     points to grow towards, in clumps inside the species' outline, with what the city prunes taken away: lifted over the walk (2.4 m) and
            the road (4.2 m, side +x is the kerb), cut back from the house front (side -x)
  limbs     space colonisation (Runions 2007) from the trunk's top and from a few scaffold limbs: every point pulls the nearest bud, every bud
            grows a step towards the mean of its points plus the species' lean towards the light or the ground; radii by the pipe model
  bark      tubes along the limbs with as many sides as their thickness wants; the trunk and the big limbs carry the species' relief (flutes,
            buttresses, twist, furrows), flare into roots at the foot and go 15 cm into the bed; old cuts leave stubs with pale wood
  twigs     at every growing tip a few shoots, with the leaves on them as the species sets them (alternate, opposite, in whorls, on spurs)
  leaves    a little mesh of their own (2 or 4 triangles, folded along the midrib, bent), turned towards the light, several sizes, colour per
            tree, shoot and leaf; new ones lighter at the tips, some yellow, brown or eaten; the outline comes from the species' leaf picture
  young     two stakes with rubber ties

Frame: metres, y up, the trunk's foot at the origin, the kerb towards +x. Everything comes out as pieces: {material: dict(pos, nrm, uv, col, idx)}.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TAU = 2 * math.pi


# ------------------------------------------------------------------ noise
def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint64) * np.uint64(73856093)) ^ (iy.astype(np.uint64) * np.uint64(19349663)) ^ (iz.astype(np.uint64) * np.uint64(83492791)) ^ np.uint64((seed * 2654435761) & 0xffffffff)
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    h = h ^ (h >> np.uint64(16))
    return (h & np.uint64(0xffffff)).astype(np.float64) / 0xffffff


def vnoise(P, scale=1.0, seed=0, octaves=1):
    """value noise 0..1 at points P (n, 3)"""
    P = np.atleast_2d(np.asarray(P, float)) / scale
    out, amp, tot = np.zeros(len(P)), 1.0, 0.0
    for o in range(octaves):
        Q = P * (2 ** o) + o * 17.31
        i = np.floor(Q).astype(np.int64)
        f = Q - i
        f = f * f * (3 - 2 * f)
        v = np.zeros(len(P))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                    v += w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed + 101 * o)
        out += amp * v
        tot += amp
        amp *= .5
    return out / tot


def norm(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def srgb8(c):
    """linear rgb (n, 3) -> sRGB bytes"""
    c = np.clip(np.asarray(c, float), 0, 1)
    s = np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
    return np.round(s * 255).astype(np.uint8)


def lin(hexstr):
    c = [int(hexstr[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return np.array([x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c])


def leaf_top(sp):
    """the upper side's mean reflectance (linear): leaf_top as a photograph shows it, brought up to a green of at least 0.09 (a leaf's
    reflectance in the sun is about 0.05 / 0.12 / 0.03; the hex colours are what a leaf looks like in the crown's shade)"""
    c = lin(sp.leaf_top)
    c = c * (float(np.clip(.09 / max(c[1], 1e-4), 1, 2.6)) if c[1] >= c[0] else 1.3)          # red and purple leaves only a little
    return c * np.array([.95, .85, .8])                     # seen in the engine's sun: a little less green, a little more yellow


# ------------------------------------------------------------------ species
@dataclass
class Species:
    name: str
    ref: float                       # a usual height, metres
    shape: str = "round"             # round | oval | vase | spread | column | dome | cone | irregular
    width: float = .85               # crown width / height
    clear: float = .32               # lowest limbs, share of the height
    lead: float = .2                 # how far a leader goes on up the middle (0 decurrent .. 1 excurrent)
    limbs: tuple = (3, 5)            # scaffold limbs where the trunk ends
    limb_up: float = 50              # their angle from the horizontal, degrees
    stems: int = 1                   # trunks from the ground
    lean: float = 4                  # degrees the trunk leans
    up: float = .12                  # how much shoots turn up (negative: they hang)
    clumps: int = 60                 # lumps of foliage in the crown
    clump: float = .16               # their size, share of the crown's width
    shell: float = .55               # how much the points keep to the outside (0 even .. 1 only the skin)
    gaps: float = .25                # share of lumps left out
    dbh: float = .035                # trunk diameter per metre of height
    pipe: float = 2.4                # pipe model exponent
    bark: str = "chinese_hackberry_bark"
    bark_tile: float = .8            # metres of bark per picture
    bark_tint: str = "#807a70"        # the bark's mean colour (the picture is brought to it)
    relief: str = "smooth"           # smooth | flutes | twist | furrows | fibre | mottled
    flare: float = .6                # root flare
    twig_tint: str = "#6b5a48"
    twig_len: tuple = (.12, .3)
    twigs: tuple = (2, 4)            # shoots per growing tip
    twig_angle: float = 40
    leaf: str = "elliptic"           # the leaf picture
    leaf_tris: int = 2
    leaf_len: float = .08            # blade, metres
    leaf_wid: float = .035
    arrange: str = "alt"             # alt | opp | whorl | spur
    spacing: float = .02             # between leaves along a shoot
    per_shoot: tuple = (6, 12)
    petiole: float = .01
    droop: float = .25               # how much a blade bends down
    fold: float = .15                # V of the blade
    face_light: float = .7           # how much blades turn to the light
    leaf_top: str = "#2f4a22"        # sRGB of the upper side, mean
    leaf_new: str = "#7fa04a"        # new growth at the tips
    leaf_under: str = "#6f8a55"      # underside (the surface program reads it from the material)
    under_mix: float = .6
    gloss: float = .35               # roughness of the upper side
    coat: float = .3                 # wax on it
    through: float = .3              # share of light that passes
    yellow: float = .02              # yellow leaves
    brown: float = .01               # dead ones
    eaten: float = .05
    autumn: tuple = ()               # extra colours of the season with their shares: (("#c0702a", .08), ...)
    leaves: int = 40000              # leaves of a tree of ref height
    fruit: str = ""                  # "" | balls | capsules | figs | cones
    tip_r: float = .004              # radius of a growing tip
    spray: int = 0                   # leaves on one little card with its twiglet (0: one leaf a card); leaf_len and leaf_wid are then the card's
    sleaf: tuple = (.035, .017)      # length and width of a leaf on such a card
    spray_ang: tuple = ()            # angle of the spray's leaves from its twiglet at its foot and at its tip, degrees (default by arrangement)
    spray_from: float = 0.0          # where along the twiglet the leaves start (0: default)
    spray_twig: float = .8           # the twiglet's length, share of the card
    compound: tuple = ()             # (branchlets a side, their angle, metres between needles): a card of branchlets, each with its needles or scales
    palm: str = ""                   # queen | canary: a palm (trees_grow.Palm), not a branching tree


SPECIES = {
    "ficus": Species("ficus", 9, shape="oval", width=.9, clear=.3, lead=.15, limbs=(4, 6), limb_up=55, clumps=100, clump=.14, shell=.62, gaps=.06, dbh=.04,
                     bark="chinese_hackberry_bark", bark_tint="#8e8b84", relief="flutes", flare=.9, twig_tint="#7d7466", twig_len=(.1, .22), twigs=(2, 4),
                     leaf="ficus", leaf_len=.075, leaf_wid=.034, arrange="alt", spacing=.012, per_shoot=(7, 13), petiole=.008, droop=.12, fold=.18,
                     leaf_top="#1f3a17", leaf_new="#8fae4a", leaf_under="#5f7c3c", under_mix=.55, gloss=.22, coat=.6, through=.22,
                     yellow=.015, brown=.006, eaten=.03, leaves=125000, fruit="figs"),
    "pittosporum": Species("pittosporum", 7, shape="round", width=.95, clear=.3, lead=.25, limbs=(3, 5), limb_up=55, clumps=70, clump=.16, shell=.65, gaps=.15,
                           dbh=.035, bark="chinese_hackberry_bark", bark_tint="#7d7a72", relief="smooth", flare=.5, twig_tint="#6d6a5c", twig_len=(.08, .2),
                           leaf="pittosporum", leaf_len=.11, leaf_wid=.034, arrange="whorl", spacing=.01, per_shoot=(6, 11), petiole=.012, droop=.3, fold=.22,
                           leaf_top="#2c4d1f", leaf_new="#86a848", leaf_under="#6e8d4c", under_mix=.5, gloss=.25, coat=.5, through=.28,
                           yellow=.02, brown=.008, eaten=.03, leaves=60000, fruit="capsules"),
    "olive": Species("olive", 6, shape="irregular", width=1.05, clear=.32, lead=.1, limbs=(3, 4), limb_up=45, stems=1, lean=7, up=.08, clumps=55, clump=.18,
                     shell=.6, gaps=.3, dbh=.06, bark="bark_willow_02", bark_tint="#77736a", relief="twist", flare=.7, twig_tint="#8a8577", twig_len=(.12, .3),
                     leaf="olive", leaf_len=.16, leaf_wid=.085, arrange="opp", spacing=.018, per_shoot=(3, 6), petiole=.004, droop=.1, fold=.12,
                     leaf_top="#4e5a3c", leaf_new="#7d8c5a", leaf_under="#9fa596", under_mix=.85, gloss=.45, coat=.25, through=.18,
                     yellow=.02, brown=.01, eaten=.01, leaves=34000, spray=10, sleaf=(.055, .011)),
    "cherry": Species("cherry", 6, shape="vase", width=1.1, clear=.3, lead=.05, limbs=(3, 5), limb_up=48, clumps=50, clump=.17, shell=.55, gaps=.3, dbh=.04,
                      bark="sakura_bark", bark_tint="#6b4c42", relief="smooth", flare=.5, twig_tint="#5d4033", twig_len=(.15, .35), twigs=(2, 3),
                      leaf="cherry", leaf_tris=4, leaf_len=.1, leaf_wid=.05, arrange="alt", spacing=.03, per_shoot=(4, 8), petiole=.02, droop=.35, fold=.18,
                      leaf_top="#3d5a24", leaf_new="#7c9a3c", leaf_under="#738c55", under_mix=.5, gloss=.45, coat=.15, through=.36,
                      yellow=.06, brown=.02, eaten=.07, autumn=(("#b8611f", .03), ("#9c2f1c", .015), ("#c9a12f", .03)), leaves=26000),
    "elm": Species("elm", 9, shape="spread", width=1.15, clear=.3, lead=.1, limbs=(3, 5), limb_up=40, up=-.08, clumps=70, clump=.15, shell=.55, gaps=.25,
                   dbh=.04, bark="japanese_zelkova_bark", bark_tint="#7f7364", relief="mottled", flare=.6, twig_tint="#5f5245", twig_len=(.2, .45), twigs=(2, 4),
                   twig_angle=45, leaf="elm", leaf_len=.14, leaf_wid=.075, arrange="alt", spacing=.016, per_shoot=(3, 6), petiole=.004, droop=.15, fold=.1,
                   leaf_top="#2f4d1d", leaf_new="#7ea33e", leaf_under="#6c8a4c", under_mix=.5, gloss=.3, coat=.2, through=.3,
                   yellow=.03, brown=.01, eaten=.03, leaves=42000, spray=9, sleaf=(.034, .016)),
    "brisbane": Species("brisbane", 8, shape="oval", width=.8, clear=.33, lead=.35, limbs=(3, 4), limb_up=60, clumps=60, clump=.16, shell=.6, gaps=.2, dbh=.04,
                        bark="bark_bluegum", bark_tint="#7a6656", relief="fibre", flare=.6, twig_tint="#6b5a4a", twig_len=(.1, .25),
                        leaf="brisbane", leaf_len=.11, leaf_wid=.04, arrange="whorl", spacing=.008, per_shoot=(5, 9), petiole=.015, droop=.3, fold=.15,
                        leaf_top="#284520", leaf_new="#89a64e", leaf_under="#6e8758", under_mix=.6, gloss=.3, coat=.4, through=.25,
                        yellow=.02, brown=.012, eaten=.04, autumn=(("#a8452a", .015),), leaves=50000),
    "magnolia": Species("magnolia", 7, shape="cone", width=.75, clear=.22, lead=.6, limbs=(4, 6), limb_up=40, clumps=60, clump=.15, shell=.7, gaps=.15, dbh=.04,
                        bark="chinese_hackberry_bark", bark_tint="#837f78", relief="smooth", flare=.55, twig_tint="#5d5546", twig_len=(.1, .22),
                        leaf="magnolia", leaf_tris=4, leaf_len=.17, leaf_wid=.075, arrange="alt", spacing=.025, per_shoot=(5, 9), petiole=.02, droop=.25, fold=.2,
                        leaf_top="#1e3816", leaf_new="#6f8f38", leaf_under="#6e4a30", under_mix=.55, gloss=.18, coat=.7, through=.12,
                        yellow=.03, brown=.02, eaten=.02, leaves=16000, fruit="cones"),
    "plane": Species("plane", 11, shape="round", width=.95, clear=.3, lead=.25, limbs=(3, 5), limb_up=50, clumps=55, clump=.18, shell=.55, gaps=.25, dbh=.045,
                     bark="japanese_sycamore", bark_tint="#8f8b78", relief="mottled", flare=.6, twig_tint="#7b6a52", twig_len=(.2, .45), twigs=(2, 3),
                     leaf="plane", leaf_tris=4, leaf_len=.17, leaf_wid=.19, arrange="alt", spacing=.06, per_shoot=(3, 6), petiole=.05, droop=.3, fold=.12,
                     leaf_top="#46632a", leaf_new="#89a84a", leaf_under="#7e9562", under_mix=.5, gloss=.5, coat=.1, through=.35,
                     yellow=.06, brown=.06, eaten=.05, autumn=(("#9a7a33", .08), ("#b59a3e", .05)), leaves=18000, fruit="balls"),
    "ginkgo": Species("ginkgo", 9, shape="cone", width=.6, clear=.28, lead=.75, limbs=(4, 6), limb_up=45, up=.25, clumps=45, clump=.15, shell=.5, gaps=.35,
                      dbh=.035, bark="bark_willow_02", bark_tint="#6f665a", relief="furrows", flare=.45, twig_tint="#6e6452", twig_len=(.15, .35), twigs=(1, 3),
                      leaf="ginkgo", leaf_tris=4, leaf_len=.06, leaf_wid=.07, arrange="spur", spacing=.05, per_shoot=(3, 6), petiole=.035, droop=.2, fold=.05,
                      leaf_top="#4d7028", leaf_new="#9cb84a", leaf_under="#7f985a", under_mix=.4, gloss=.45, coat=.15, through=.35,
                      yellow=.05, brown=.008, eaten=.02, autumn=(("#c4b236", .12), ("#a9a540", .1)), leaves=28000),
    "plum": Species("plum", 6, shape="round", width=1.0, clear=.3, lead=.1, limbs=(3, 5), limb_up=55, clumps=55, clump=.16, shell=.55, gaps=.22, dbh=.04,
                    bark="sakura_bark", bark_tint="#4f4440", relief="furrows", flare=.45, twig_tint="#4a3430", twig_len=(.12, .28),
                    leaf="plum", leaf_len=.055, leaf_wid=.03, arrange="alt", spacing=.02, per_shoot=(6, 11), petiole=.008, droop=.2, fold=.15,
                    leaf_top="#4a1e22", leaf_new="#8a3a2e", leaf_under="#5a3a3a", under_mix=.5, gloss=.4, coat=.25, through=.25,
                    yellow=.01, brown=.02, eaten=.04, autumn=(("#7a3b20", .06),), leaves=50000),
    "metrosideros": Species("metrosideros", 7, shape="dome", width=1.25, clear=.22, lead=.05, limbs=(3, 5), limb_up=40, stems=3, lean=10, clumps=70, clump=.16,
                            shell=.65, gaps=.15, dbh=.03, bark="trident_maple_bark", bark_tint="#6f675d", relief="fibre", flare=.6, twig_tint="#6e665a",
                            twig_len=(.08, .18), leaf="metrosideros", leaf_len=.075, leaf_wid=.036, arrange="opp", spacing=.012, per_shoot=(8, 14), petiole=.006,
                            droop=.15, fold=.2, leaf_top="#2d4626", leaf_new="#8c9e72", leaf_under="#c7c9bf", under_mix=.9, gloss=.35, coat=.4, through=.15,
                            yellow=.02, brown=.01, eaten=.02, leaves=100000),
    # conifers and gums: the redwoods beside the Pyramid, Washington Square and the hill's wood, the rows' pines, cypresses and gums
    "redwood": Species("redwood", 26, shape="cone", width=.3, clear=.32, lead=1.0, limbs=(5, 8), limb_up=-5, up=-.04, clumps=90, clump=.12, shell=.75,
                       gaps=.18, dbh=.029, pipe=2.6, bark="metasequoia_bark", bark_tile=1.0, bark_tint="#7c4f39", relief="fibre", flare=1.0,
                       twig_tint="#6a4a34", twig_len=(.15, .35), twigs=(2, 4), twig_angle=55, leaf="redwood", leaf_len=.32, leaf_wid=.16, arrange="alt",
                       per_shoot=(3, 6), petiole=.004, droop=.25, fold=.04, face_light=.55, leaf_top="#2b3d22", leaf_new="#6f8a3e", leaf_under="#5d7055",
                       under_mix=.6, gloss=.5, coat=.15, through=.12, yellow=0, brown=.05, eaten=0, leaves=22000, spray=22, sleaf=(.017, .0028),
                       spray_ang=(78, 62), spray_from=.06, compound=(6, 58, .0042)),
    "cypress": Species("cypress", 14, shape="spread", width=1.15, clear=.15, lead=.3, limbs=(4, 7), limb_up=25, up=.15, stems=1, lean=8, clumps=70,
                       clump=.2, shell=.75, gaps=.32, dbh=.05, pipe=2.7, bark="chinese_cedar_bark", bark_tint="#6f5b4b", relief="fibre", flare=1.0,
                       twig_tint="#5a4636", twig_len=(.12, .3), leaf="cypress", leaf_len=.26, leaf_wid=.16, arrange="alt", per_shoot=(4, 8),
                       petiole=.004, droop=.1, fold=.08, face_light=.45, leaf_top="#29391f", leaf_new="#5d7a34", leaf_under="#3d4c32", under_mix=.5,
                       gloss=.55, coat=.1, through=.08, yellow=0, brown=.06, eaten=0, leaves=26000, spray=14, sleaf=(.03, .0042), spray_ang=(50, 35), compound=(5, 48, .007),
                       fruit="balls"),
    "pine": Species("pine", 18, shape="irregular", width=.8, clear=.38, lead=.4, limbs=(4, 6), limb_up=35, up=.25, clumps=55, clump=.2, shell=.8,
                    gaps=.32, dbh=.05, bark="pine_bark", bark_tint="#5c4a3d", relief="furrows", flare=.8, twig_tint="#6b5640", twig_len=(.15, .35),
                    leaf="pine", leaf_len=.26, leaf_wid=.21, arrange="alt", per_shoot=(2, 4), petiole=.004, droop=.05, fold=.05, face_light=.35,
                    leaf_top="#2f4426", leaf_new="#6e8a3c", leaf_under="#3b5032", under_mix=.4, gloss=.45, coat=.25, through=.1, yellow=.02,
                    brown=.05, eaten=0, leaves=22000, spray=64, sleaf=(.14, .0016), spray_ang=(38, 8), spray_from=.15, spray_twig=.35, fruit="pinecones"),
    "eucalyptus": Species("eucalyptus", 20, shape="irregular", width=.6, clear=.42, lead=.5, limbs=(3, 5), limb_up=58, up=.1, clumps=45, clump=.18,
                          shell=.6, gaps=.42, dbh=.045, bark="bark_bluegum", bark_tint="#a69e8e", relief="smooth", flare=.8, twig_tint="#8a6a4a",
                          twig_len=(.2, .45), leaf="eucalyptus", leaf_tris=4, leaf_len=.2, leaf_wid=.03, arrange="alt", spacing=.04, per_shoot=(5, 10),
                          petiole=.02, droop=.9, fold=.05, face_light=.15, leaf_top="#5b6b55", leaf_new="#8a9a6a", leaf_under="#6f7f68", under_mix=.7,
                          gloss=.4, coat=.4, through=.2, yellow=.04, brown=.05, eaten=.05, autumn=(("#9a5a3a", .03),), leaves=56000, fruit="capsules"),
    "poplar": Species("poplar", 16, shape="column", width=.32, clear=.08, lead=.9, limbs=(6, 9), limb_up=75, up=.6, clumps=60, clump=.14, shell=.6,
                      gaps=.2, dbh=.038, bark="bark_brown_01", bark_tint="#7a7468", relief="furrows", flare=.7, twig_tint="#7a6a50", twig_len=(.1, .25),
                      leaf="poplar", leaf_tris=4, leaf_len=.07, leaf_wid=.07, arrange="alt", spacing=.02, per_shoot=(6, 12), petiole=.035, droop=.3,
                      fold=.1, face_light=.5, leaf_top="#3f5a26", leaf_new="#8aa848", leaf_under="#75905a", under_mix=.6, gloss=.35, coat=.2,
                      through=.35, yellow=.12, brown=.04, eaten=.05, autumn=(("#c8a832", .12), ("#a8902a", .06)), leaves=45000),
    # palms (trees_grow.Palm): leaf_len and leaf_wid are a leaflet's
    "palm_queen": Species("palm_queen", 9, bark="palm_tree_bark", bark_tile=.9, bark_tint="#9a958a", relief="rings", leaf="palmlet", leaf_len=.5,
                          leaf_wid=.028, petiole=.004, droop=.7, fold=.25, leaf_top="#3a5a26", leaf_new="#7a9a48", leaf_under="#5f7a48", under_mix=.6,
                          gloss=.35, coat=.3, through=.25, yellow=.03, brown=.04, eaten=.02, twig_tint="#8a8058", palm="queen"),
    "palm_fan": Species("palm_fan", 14, bark="palm_tree_bark", bark_tile=.9, bark_tint="#857a6a", relief="rings", leaf="palmlet", leaf_len=.95,
                        leaf_wid=.07, petiole=.004, droop=.55, fold=.3, leaf_top="#4a6a2c", leaf_new="#86a652", leaf_under="#66804e", under_mix=.55,
                        gloss=.42, coat=.4, through=.22, yellow=.03, brown=.03, eaten=.01, twig_tint="#9a7c4e", palm="fan"),
    "palm_canary": Species("palm_canary", 10, bark="palm_bark", bark_tile=1.1, bark_tint="#6f6048", relief="diamonds", leaf="palmlet", leaf_len=.4,
                           leaf_wid=.022, petiole=.004, droop=.2, fold=.5, leaf_top="#3c5226", leaf_new="#768f42", leaf_under="#55693f", under_mix=.6,
                           gloss=.3, coat=.4, through=.15, yellow=.04, brown=.05, eaten=.01, twig_tint="#a08a50", palm="canary"),
}
YOUNG = ["ginkgo", "brisbane", "cherry", "plane"]          # what the city plants now, one look each of tree_young


# ------------------------------------------------------------------ the crown's outline
def inside(sp: Species, P, H, W, seed=None):
    """how far inside the species' outline each point is (<1 inside); y from the crown's foot (0) to its top (1)"""
    yb = sp.clear * H
    t = (P[:, 1] - yb) / max(H - yb, 1e-3)
    r = np.hypot(P[:, 0], P[:, 2]) / (W / 2)
    if seed is not None:                                     # no crown is a ball: its outline bulges and dents
        lump = vnoise(P / np.array([W, H, W]) * 2.2, 1, seed, 2) - .5
        r = r * (1 - .55 * lump)
    if sp.shape == "oval":
        q = (np.abs(t - .52) / .52) ** 2 + r ** 2
    elif sp.shape == "round":
        q = (np.abs(t - .5) / .5) ** 2 + r ** 2
    elif sp.shape == "dome":
        q = np.where(t < .3, ((t - .3) / .3) ** 2 + r ** 2, ((t - .3) / .7) ** 2 + r ** 2)
    elif sp.shape == "spread":
        q = (np.abs(t - .58) / .45) ** 2.4 + r ** 2.2
    elif sp.shape == "vase":
        wv = .55 + .45 * np.clip(t * 1.4, 0, 1)                     # narrow at the foot, widest high up
        q = (np.abs(t - .55) / .5) ** 2 + (r / wv) ** 2
    elif sp.shape == "cone":
        wv = np.clip(1.05 - .75 * t, .08, 1) * np.clip(t * 4 + .35, 1e-3, 1)
        q = np.maximum((np.abs(t - .5) / .5) ** 4, (r / wv) ** 2)
    elif sp.shape == "column":
        q = (np.abs(t - .5) / .5) ** 4 + (r / .6) ** 2
    else:  # irregular: a round crown with lumps
        q = (np.abs(t - .5) / .5) ** 2 + r ** 2
    return q


def pruned(P, H, kerb=.75, house=-2.9, walk=2.4, road=4.2):
    """what the city cuts: True where nothing may grow (kerb towards +x)"""
    over_road = P[:, 0] > kerb
    low = np.where(over_road, P[:, 1] < road + .25 * (P[:, 0] - kerb), P[:, 1] < walk)
    return low | (P[:, 0] < house) | (P[:, 1] > H)


# ------------------------------------------------------------------ the tree
@dataclass
class Node:
    p: np.ndarray
    parent: int
    r: float = 0.0
    kids: list = field(default_factory=list)


class Tree:
    def __init__(self, sp: Species, height: float, seed: int, young=False, kerb=.75, house=-2.9):
        self.sp, self.H, self.seed, self.young = sp, height, seed, young
        self.g = np.random.default_rng(seed)
        s = height / sp.ref
        self.W = sp.width * height * (self.g.uniform(.88, 1.12))
        self.kerb, self.house = kerb, house
        if young:
            self.W *= .7
        self.D = float(np.clip(height / 70, .06, .16))                # step of the limbs
        self.P = []                                                     # positions
        self.par = []                                                   # parents
        self.trunk_top = 0
        self.leafiness = s ** 1.6

    # -------------------------------------------------- limbs
    def grow(self):
        from scipy.spatial import cKDTree          # not in Blender's python, which only reads SPECIES
        sp, g, H, W, D = self.sp, self.g, self.H, self.W, self.D
        yb = sp.clear * H * (g.uniform(.9, 1.1))
        if self.young:
            yb = max(1.6, .45 * H)
        # the points: clumps inside the outline, more near its skin
        n_cl = max(12, int(sp.clumps * (.6 + .4 * H / sp.ref)))
        C = []
        while len(C) < n_cl:
            q = np.column_stack([g.uniform(-.6, .6, 400) * W, g.uniform(yb, H, 400), g.uniform(-.6, .6, 400) * W])
            v = inside(sp, q, H, W, self.seed)
            ok = (v < 1) & (g.random(400) < (np.clip(v, 0, 1) ** (sp.shell * 2) + .08))
            C += list(q[ok])
        C = np.array(C[:n_cl])
        C = C[g.random(len(C)) > sp.gaps * .6]
        npts = int(np.clip(5500 * (H / 9) ** 1.5, 1200, 12000))
        if self.young:
            npts = int(npts * .55)
        sig = sp.clump * W * g.uniform(.7, 1.3, len(C))
        k = g.integers(0, len(C), npts * 2)
        A = C[k] + g.normal(0, 1, (npts * 2, 3)) * sig[k, None] * np.array([1, .8, 1])
        A = A[(inside(sp, A, H, W, self.seed) < 1.05) & ~pruned(A, H, self.kerb, self.house, max(2.4, yb - .2), max(4.2, yb + .5)) & (A[:, 1] > yb)]
        A = A[:npts]
        self.attract = A
        # the trunk(s)
        P, par = [], []
        stems = 1 if self.young else sp.stems
        tops = []
        for st in range(stems):
            lean = math.radians(sp.lean * g.uniform(.3, 1.2) + (14 if stems > 1 else 0))
            az = g.uniform(0, TAU) if stems == 1 else st / stems * TAU + g.uniform(-.4, .4)
            d0 = np.array([math.sin(lean) * math.cos(az), math.cos(lean), math.sin(lean) * math.sin(az)])
            ht = yb * (g.uniform(.85, 1.0) if stems == 1 else g.uniform(.55, .8)) * (1 + .2 * (sp.lead > .5))
            p = np.array([0.0, -.25, 0.0]) + (np.array([g.uniform(-.06, .06), 0, g.uniform(-.06, .06)]) if stems > 1 else 0)
            P.append(p.copy())
            par.append(-1 if st == 0 else 0)
            steps = max(3, int((ht + .25) / D))
            for i in range(steps):
                w = g.normal(0, .07, 3)
                d = norm(d0 + w * np.array([1, 0, 1]) + np.array([0, .15 * i / steps, 0]))
                p = p + d * (ht + .25) / steps
                P.append(p.copy())
                par.append(len(P) - 2)
            tops.append(len(P) - 1)
        self.trunk_top = tops[0]
        # scaffold limbs from the top of each trunk, and a leader on if the species has one
        for t in tops:
            n = int(g.integers(sp.limbs[0], sp.limbs[1] + 1)) if not self.young else int(g.integers(2, 4))
            az0 = g.uniform(0, TAU)
            for i in range(n):
                az = az0 + i / n * TAU + g.uniform(-.35, .35)
                el = math.radians(sp.limb_up + g.uniform(-12, 12))
                d = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])
                L = (H - yb) * g.uniform(.12, .22) * (1 - .5 * sp.lead)
                j = t - int(g.integers(0, 3))
                p = np.array(P[j])
                for s_ in range(max(2, int(L / D))):
                    d = norm(d + g.normal(0, .08, 3) + np.array([0, .04, 0]))
                    p = p + d * D
                    P.append(p.copy())
                    par.append(j if s_ == 0 else len(P) - 2)
            if sp.lead > .1:
                p, j = np.array(P[t]), t
                for s_ in range(int((H - yb) * sp.lead * .7 / D)):
                    p = p + norm(np.array([0, 1, 0]) + g.normal(0, .06, 3)) * D
                    P.append(p.copy())
                    par.append(j if s_ == 0 else len(P) - 2)
        P = np.array(P)
        par = list(par)
        # space colonisation
        di, dk = 7 * D, 1.4 * D
        alive = np.ones(len(A), bool)
        up = np.array([0, 1.0, 0])
        grown = np.zeros(len(P), int)            # how often a bud has grown (a bud stops after a few side shoots)
        for it in range(400):
            idx = np.nonzero(alive)[0]
            if not len(idx):
                break
            tr = cKDTree(P)
            dist, near = tr.query(A[idx], distance_upper_bound=di)
            ok = np.isfinite(dist)
            if not ok.any():                                 # nothing in reach yet: the buds feel further
                if di > 2 * W:
                    break
                di *= 1.6
                continue
            di = max(7 * D, di * .9)
            near, pts = near[ok], A[idx[ok]]
            dirs = norm(pts - P[near])
            acc = np.zeros((len(P), 3))
            cnt = np.zeros(len(P))
            np.add.at(acc, near, dirs)
            np.add.at(cnt, near, 1)
            buds = np.nonzero(cnt > 0)[0]
            buds = buds[grown[buds] < 4]
            if not len(buds):
                break
            d = norm(acc[buds] / cnt[buds, None])
            prev = norm(P[buds] - P[np.maximum(np.array(par)[buds], 0)])
            d = norm(d * .75 + prev * .25 + up * sp.up + g.normal(0, .06, (len(buds), 3)))
            new = P[buds] + d * D
            # no two shoots into the same place
            keep = np.ones(len(new), bool)
            if len(P) > 1:
                dd, _ = tr.query(new)
                keep &= dd > D * .45
            new, buds = new[keep], buds[keep]
            if not len(new):
                break
            grown[buds] += 1
            P = np.vstack([P, new])
            par += list(buds)
            grown = np.concatenate([grown, np.zeros(len(new), int)])
            # the points reached are used up
            tr2 = cKDTree(new)
            hit = tr2.query_ball_point(A[idx], dk)
            used = np.array([len(h) > 0 for h in hit])
            alive[idx[used]] = False
            if len(P) > 60000:
                break
        self.P, self.par = P, np.array(par)
        self._radii()
        self._smooth()
        return self

    def _radii(self):
        sp = self.sp
        n = len(self.P)
        kids = [[] for _ in range(n)]
        for i, p in enumerate(self.par):
            if p >= 0:
                kids[p].append(i)
        self.kids = kids
        r = np.zeros(n)
        e = sp.pipe
        order = np.argsort(-self.depth()) if n else []
        for i in order:
            if kids[i]:
                r[i] = sum(r[k] ** e for k in kids[i]) ** (1 / e)
            else:
                r[i] = sp.tip_r
        # the trunk as thick as the species gets at this height
        want = sp.dbh * self.H / 2 * (.55 if self.young else 1) * self.g.uniform(.85, 1.15)
        at = self.trunk_top // 3
        k = want / max(r[at], 1e-4)
        r = sp.tip_r + (r - sp.tip_r) * k
        self.R = r

    def depth(self):
        d = np.zeros(len(self.P), int)
        for i in range(len(self.P)):
            p = self.par[i]
            d[i] = 0 if p < 0 else d[p] + 1
        return d

    def _smooth(self):
        """the zigzag of the steps taken out, the foot kept"""
        P = self.P.copy()
        for _ in range(3):
            Q = P.copy()
            for i in range(len(P)):
                p = self.par[i]
                if p < 0 or i <= self.trunk_top or not self.kids[i]:
                    continue
                main = max(self.kids[i], key=lambda k: self.R[k])
                Q[i] = .5 * P[i] + .25 * (P[p] + P[main])
            P = Q
        self.P = P

    # -------------------------------------------------- chains of limbs
    def chains(self):
        """runs along the thickest child: [(node indices)]; a side chain starts at its parent's node"""
        out = []
        start = [0]
        seen = set()
        while start:
            i = start.pop()
            ch = [self.par[i]] if self.par[i] >= 0 else []
            while True:
                ch.append(i)
                seen.add(i)
                ks = self.kids[i]
                if not ks:
                    break
                ks = sorted(ks, key=lambda k: -self.R[k])
                start += ks[1:]
                i = ks[0]
            out.append(ch)
        return out


# ------------------------------------------------------------------ meshes
class Pieces:
    """triangles gathered per material"""

    def __init__(self):
        self.m = {}

    def add(self, mat, pos, nrm, uv, col, idx):
        d = self.m.setdefault(mat, dict(pos=[], nrm=[], uv=[], col=[], idx=[], n=0))
        d["pos"].append(np.asarray(pos, np.float32))
        d["nrm"].append(np.asarray(nrm, np.float32))
        d["uv"].append(np.asarray(uv, np.float32))
        col = np.asarray(col, np.uint8)
        if col.shape[1] == 3:
            col = np.column_stack([col, np.full(len(col), 255, np.uint8)])
        assert len(col) == len(pos), (mat, len(col), len(pos))
        d["col"].append(col)
        d["idx"].append(np.asarray(idx, np.int64) + d["n"])
        d["n"] += len(pos)

    def done(self):
        out = {}
        for k, d in self.m.items():
            if not d["pos"]:
                continue
            out[k] = {a: np.concatenate(d[a]) for a in ("pos", "nrm", "uv", "col", "idx")}
            out[k]["idx"] = out[k]["idx"].astype(np.uint32)
        return out


def frames(P):
    """tangents and a normal carried along a polyline without twisting"""
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    T = norm(T)
    N = np.zeros_like(P)
    a = np.array([0, 0, 1.0]) if abs(T[0][1]) > .9 else np.array([0, 1.0, 0])
    N[0] = norm(np.cross(T[0], a))
    for i in range(1, len(P)):
        n = N[i - 1] - T[i] * (N[i - 1] @ T[i])
        N[i] = norm(n) if np.linalg.norm(n) > 1e-6 else N[i - 1]
    B = np.cross(T, N)
    return T, N, B


def grid_normals(pos, rings, sides):
    """vertex normals of a tube grid (rings x (sides+1)), the seam made one"""
    G = pos.reshape(rings, sides + 1, 3)[:, :sides]
    du = np.roll(G, -1, 1) - np.roll(G, 1, 1)
    dv = np.zeros_like(G)
    dv[1:-1] = G[2:] - G[:-2]
    dv[0] = G[1] - G[0]
    dv[-1] = G[-1] - G[-2]
    n = norm(np.cross(dv, du))
    n = np.concatenate([n, n[:, :1]], 1)
    return n.reshape(-1, 3)


def tube_idx(rings, sides, flip=False):
    i = np.arange(rings - 1)[:, None] * (sides + 1) + np.arange(sides)[None]
    a, b, c, d = i, i + 1, i + sides + 1, i + sides + 2
    t = np.stack([np.stack([a, c, b], -1), np.stack([b, c, d], -1)], 2).reshape(-1, 3)
    return t[:, ::-1] if flip else t


class Mesher:
    def __init__(self, tree: Tree):
        self.t = tree
        self.sp = tree.sp
        self.g = np.random.default_rng(tree.seed + 7)
        self.out = Pieces()
        self.seed = tree.seed
        self.leaf_k = 1.0
        self.fewer = 1.0
        self.plain = None            # the plain finish: the species' cluster cards (trees_city.plain_species), and coarse limbs
        self.card_k = 1.0            # and how much larger its cards are than the sheet's
        self.coarse = None           # coarse limbs with the cluster cards (None: when plain); False: the fine limbs under cluster cards
        self.leaf_scale = 1.0        # leaves for a crown larger than the species' usual one (its surface grows with the height squared)
        self.bark_budget = None      # triangles of bark at most (fine limbs: fewer sides and rings, the thinnest left to the cards)

    # -------------------------------------------------- bark
    def relief(self, Q, A, R, y, s, base):
        """radius factor of the bark at ring points: Q positions, A angles, R radius, y height, s length along"""
        sp, sd = self.sp, self.seed
        k = np.ones(len(Q))
        big = np.clip((R - .02) / .1, 0, 1)
        u = np.column_stack([np.cos(A), np.sin(A)])
        if sp.relief == "flutes":
            n3 = vnoise(np.column_stack([u * 1.6, y * .35]), 1, sd, 2)
            k += big * (.07 * np.sin(8 * A + 4 * n3) * (1 + 1.5 * np.exp(-np.maximum(y, 0) / .8)) + .05 * (vnoise(np.column_stack([u * 3, y * .5]), 1, sd + 3, 3) - .5))
        elif sp.relief == "twist":
            tw = A + y * .9
            ut = np.column_stack([np.cos(tw), np.sin(tw)])
            k += big * (.22 * (vnoise(np.column_stack([ut * 1.4, y * .6]), 1, sd, 3) - .5) - .16 * np.abs(vnoise(np.column_stack([ut * 2.6, y * .9]), 1, sd + 5, 2) - .5) ** .6
                        + .1 * np.sin(5 * tw))
        elif sp.relief == "furrows":
            k += big * (-.045 * np.abs(np.sin(9 * A + 3 * vnoise(np.column_stack([u * 2, y * .8]), 1, sd, 2))) ** .5 + .02)
        elif sp.relief == "fibre":
            k += big * (.035 * (vnoise(np.column_stack([u * 6, y * .25]), 1, sd, 2) - .5) + .02 * np.sin(14 * A + 2 * vnoise(np.column_stack([u, y]), 1, sd + 1)))
        elif sp.relief == "rings":                                  # a queen palm: the scars of old fronds as low rings
            k += .02 * np.clip(np.sin(y * TAU / .11 + 2 * vnoise(np.column_stack([u, y * .3]), 1, sd, 1)), 0, 1) ** 4 - .008
        elif sp.relief == "diamonds":                               # a date palm: the cut leaf bases in a lattice
            k += .07 * (np.abs(np.sin(A * 8 + y * 7.5)) + np.abs(np.sin(A * 8 - y * 7.5)) - 1.1) + .02 * (vnoise(np.column_stack([u * 4, y]), 1, sd, 2) - .5)
        elif sp.relief == "mottled":
            k += big * .03 * (vnoise(np.column_stack([u * 1.5, y * .7]), 1, sd, 2) - .5)
        else:
            k += big * .025 * (vnoise(np.column_stack([u * 1.4, y * .6]), 1, sd, 2) - .5)
        if base:                                                    # the foot flares into roots
            nl = int(self.g.integers(4, 8)) if not hasattr(self, "_nl") else self._nl
            self._nl = nl
            ph = self.seed % 7
            lobes = np.maximum(0, np.cos(nl * A + ph + .6 * np.sin(3 * A))) ** 2.2
            f = sp.flare * np.exp(-np.maximum(y + .2, 0) / .32)
            k += f * (.35 + 1.4 * lobes)
        return k

    def tube(self, P, R, mat, tint, sides=None, relief=False, base=False, tile=None, uv0=0.0, NB=None, round_=None):
        """NB: the frames of a longer run this is a piece of, so that the bark's relief goes on over the cut; round_: how often the bark's picture goes round it"""
        P, R = np.asarray(P, float), np.asarray(R, float)
        if len(P) < 2:
            return uv0
        N, B = NB if NB is not None else frames(P)[1:]
        r0 = R.max()
        if sides is None:
            sides = int(np.clip(round(TAU * r0 / .03), 3, 40))
        tile = tile or self.sp.bark_tile
        a = np.arange(sides + 1) / sides * TAU
        ca, sa = np.cos(a), np.sin(a)
        dirs = ca[None, :, None] * N[:, None] + sa[None, :, None] * B[:, None]
        Q = P[:, None] + dirs * R[:, None, None]
        if relief:
            y = np.repeat(P[:, 1], sides + 1)
            s = np.repeat(np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]), sides + 1)
            A = np.tile(a, len(P))
            k = self.relief(Q.reshape(-1, 3), A, np.repeat(R, sides + 1), y, s, base).reshape(len(P), sides + 1)
            k[:, -1] = k[:, 0]
            Q = P[:, None] + dirs * (R[:, None] * k)[..., None]
        pos = Q.reshape(-1, 3)
        nrm = grid_normals(pos, len(P), sides)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        circ = round_ or max(1, round(TAU * r0 / tile))
        uv = np.column_stack([np.tile(a / TAU * circ, len(P)), np.repeat((uv0 + L) / tile, sides + 1)])
        col = np.repeat(np.atleast_2d(tint), len(pos), 0) if np.ndim(tint) == 1 else np.repeat(tint, sides + 1, 0)
        self.out.add(mat, pos, nrm, uv, col, tube_idx(len(P), sides))
        return uv0 + L[-1]

    def cap(self, c, n, r, mat, tint, sides=10):
        """a flat disc (a pruning cut)"""
        n = norm(n)
        a = np.array([0, 1.0, 0]) if abs(n[1]) < .9 else np.array([1.0, 0, 0])
        u = norm(np.cross(n, a))
        v = np.cross(n, u)
        ang = np.arange(sides) / sides * TAU
        ring = c + (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v) * r
        pos = np.vstack([c, ring])
        nrm = np.repeat(n[None], len(pos), 0)
        uv = np.vstack([[.5, .5], np.column_stack([.5 + .5 * np.cos(ang), .5 + .5 * np.sin(ang)])])
        idx = np.column_stack([np.zeros(sides, int), 1 + (np.arange(sides) + 1) % sides, 1 + np.arange(sides)])
        self.out.add(mat, pos, nrm, uv, np.repeat(np.atleast_2d(tint), len(pos), 0), idx)

    def bark_tint(self, P):
        """colour of the bark per point: green-grey on the side the wet comes from, darker where soil splashes"""
        n = vnoise(P, .7, self.seed + 11, 2)
        t = np.ones(3)[None] * (.72 + .28 * n[:, None])
        foot = np.clip(1 - (P[:, 1] + .1) / .5, 0, 1)[:, None]
        t = t * (1 - .35 * foot)
        return srgb8(t)

    def limbs(self):
        t, sp = self.t, self.sp
        g = self.g
        chains = t.chains()
        if self.plain is not None and self.coarse is not False:
            return self.limbs_plain(chains)
        qk, thin = 1.0, .0045
        if self.bark_budget:                                     # a dry run: fewer sides and rings, the thinnest limbs gone, until it fits
            out = self.out
            for _ in range(10):
                self.out = Pieces()
                self._limbs_fine(chains, qk, thin)
                n = sum(len(d["idx"]) for d in self.out.done().values())
                if n <= self.bark_budget:
                    break
                qk, thin = qk * 1.15, thin * 1.35
            self.out = out
        self._limbs_fine(chains, qk, thin)
        self.stubs()
        self.roots()

    def forked(self, ch, P, R):
        """The radii along a run of limb as a tree has them: at a fork a limb tapers over some three times its thickness, not from one step to the next, and a side limb
        begins inside its parent, no thicker than itself but for a collar where it comes out (it used to begin as thick as the parent: a disc that stuck out of the fork)"""
        R = np.array(R, float)
        if len(R) < 3:
            if ch[0] != 0:
                R[0] = min(R[0], R[1] * 1.2)
            return R
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        side, rp = ch[0] != 0, R[0]
        if side:
            R[0] = R[1]
        if R.max() > .012:
            sig = np.clip(1.7 * R, .03, .45)[:, None]
            w = np.exp(-.5 * ((s[None] - s[:, None]) / sig) ** 2)
            R = (w * R[None]).sum(1) / w.sum(1)
        if side:
            rc = R[0]
            R *= 1 + (np.clip(.82 * rp / rc, 1, 1.35) - 1) * np.exp(-np.maximum(s - .8 * rp, 0) / (1.3 * rc + .01))
            R = np.minimum(R, np.where(s < .9 * rp, .86 * rp, np.inf))
        return R

    def from_below(self, ch):
        """A limb with all that carries it down to the ground, its radii a hair less than those of what it lies in below the fork: (points, radii, how far along it is drawn from), or None"""
        t, path = self.t, [ch[0]]
        while t.par[path[-1]] >= 0:
            path.append(t.par[path[-1]])
        k0, rp = len(path) - 1, t.R[ch[0]]
        if k0 < 3:
            return None
        full = np.r_[path[::-1], ch[1:]]
        P = t.P[full].copy()
        for _ in range(5):
            a, b = max(1, k0 - 1), min(len(P) - 1, k0 + 6)
            P[a:b] = .5 * P[a:b] + .25 * (P[a - 1:b - 1] + P[a + 1:b + 1])
        R = self.forked(np.r_[0, full[1:]], P, t.R[full])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        x = np.clip((s - s[k0]) / (1.6 * rp + .05), 0, 1)
        R = R * (1 - .035 * (1 - x * x * (3 - 2 * x)))
        return P, R, max(s[k0] - 2 * rp - .1, min(.35 * s[k0], .4))

    def _limbs_fine(self, chains, qk=1.0, twig_r=.0045):
        t, sp = self.t, self.sp
        for ch in chains:
            ch = np.array(ch)
            R = t.R[ch]
            if R.max() < twig_r * .8:
                continue
            P = t.P[ch].copy()
            begin = None
            if ch[0] != 0 and len(ch) > 3 and R[0] > .03 and R[1] > .42 * R[0]:
                begin = self.from_below(ch)
            if begin is not None:                                    # nearly as thick as what it leaves: it comes up within it from below and parts from it slowly, bark and all
                P, R, begin = begin
            else:
                R = self.forked(ch, P, R)
            # finer steps along the thick ones, so that the relief has room
            q = max(1.0, t.H / 10) * qk                              # a big tree: fewer sides and rings on its limbs, or its bark eats the budget
            if R.max() > .04 * q and len(P) > 2:
                k = max(1, int(t.D / .05 / q))
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                ss = np.linspace(0, s[-1], (len(P) - 1) * k + 1)
                P = np.column_stack([np.interp(ss, s, P[:, i]) for i in range(3)])
                R = np.interp(ss, s, R)
            if R[1:].max() < .06 * q and len(P) > 3:                 # thin limbs need no ring at every step
                st = (3 if R[1:].max() < .04 else 2) + int(q > 1.6) + int(q > 2.4)
                keep = np.r_[0, np.arange(1, len(P) - 1)[st - 1::st], len(P) - 1]
                P, R = P[keep], R[keep]
            first = ch[0] == 0
            if first:                                            # the trunk goes down into the bed and its foot is finer
                P = np.vstack([P[0] + [0, -.08, 0], P])
                R = np.concatenate([[R[0] * 1.05], R])
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                ss = np.concatenate([np.linspace(0, min(1.2, s[-1]), 30), s[s > 1.2]])
                P = np.column_stack([np.interp(ss, s, P[:, i]) for i in range(3)])
                R = np.interp(ss, s, R)
            # cut the chain where it gets thin enough for fewer sides
            sides = np.clip(np.round(TAU * R / (np.where(R < .04, .045, .04) * q)), 3, 36).astype(int)
            if first:
                sides[:] = max(sides.max(), 28)
            start, uv0, thick = 0, 0.0, R[0]
            _, N, B = frames(P)
            if begin is not None:
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                start, uv0 = min(int(np.searchsorted(s, begin)), len(P) - 3), .08
                uv0 += s[start]
                for r in R[:start]:
                    thick = r if r < .45 * thick else thick
            while start < len(P) - 1:
                end = start + 1
                while end < len(P) - 1 and sides[end] >= sides[start] * .6:
                    end += 1
                seg = slice(start, end + 1)
                if R[start] < .45 * thick:                          # the picture of the bark goes round it as often as before until the limb is half as thick
                    thick = R[start]
                uv0 = self.tube(P[seg], R[seg], f"{sp.name} bark", self.bark_tint(P[seg]), sides=int(sides[start]), relief=R[start] > .03, base=first and start == 0, uv0=uv0,
                                NB=(N[seg], B[seg]), round_=max(1, round(TAU * thick / sp.bark_tile)))
                start = end

    def limbs_plain(self, chains, budget=8000):
        """The plain finish's limbs, the same skeleton as the fine one's: what is thinner than rmin the cards carry (their painted twigs);
        a ring every 0.4 m on thick limbs, 0.6 and 0.9 m on thinner ones, at most 14 sides (the trunk 12 or more), the foot's flare in 7 rings;
        no stubs, no roots over the ground, no twigs. A big tree's skeleton has many more limbs: rmin and the steps grow until its bark has at
        most `budget` triangles"""
        t, sp = self.t, self.sp
        rmin = max(.014, t.H * .0016)
        q = max(1.0, t.H / 12)
        for _ in range(12):
            tubes = []
            for ch in chains:
                ch = np.array(ch)
                R = t.R[ch]
                keep = R >= rmin * .65
                if R.max() < rmin or keep.sum() < 2:
                    continue
                n = int(np.argmin(keep)) if not keep.all() else len(ch)
                P, R = t.P[ch[:max(n, 2)]].copy(), R[:max(n, 2)]
                R = self.forked(ch, P, R)
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                step = (.4 if R.max() > .08 else .6 if R.max() > .025 else .9) * q ** .5
                idx = np.unique(np.r_[0, np.searchsorted(s, np.arange(step, s[-1], step)), len(P) - 1])
                P, R = P[idx], R[idx]
                first = ch[0] == 0
                if first:                                        # into the bed, the foot in 7 rings for its flare
                    P = np.vstack([P[0] + [0, -.08, 0], P])
                    R = np.concatenate([[R[0] * 1.05], R])
                    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                    ss = np.concatenate([np.linspace(0, min(1.2, s[-1]), 7), s[s > 1.25]])
                    P = np.column_stack([np.interp(ss, s, P[:, i]) for i in range(3)])
                    R = np.interp(ss, s, R)
                sides = np.clip(np.round(TAU * R / (.1 * q)), 3, 14).astype(int)
                if first:
                    sides[:] = max(int(sides.max()), 12)
                tubes.append((P, R, sides, first))
            tris = sum(2 * int(sd[:-1].sum()) for _, _, sd, _ in tubes)
            if tris <= budget:
                break
            rmin *= 1.25
            q *= 1.12
        for P, R, sides, first in tubes:
            start = 0
            while start < len(P) - 1:
                end = start + 1
                while end < len(P) - 1 and sides[end] >= sides[start] * .6:
                    end += 1
                seg = slice(start, end + 1)
                self.tube(P[seg], R[seg], f"{sp.name} bark", self.bark_tint(P[seg]), sides=int(sides[start]), relief=R[start] > .03, base=first and start == 0)
                start = end

    def stubs(self):
        """old cuts: short stubs with pale wood where the city took limbs off the trunk and the low limbs"""
        t, g, sp = self.t, self.g, self.sp
        if t.young:
            return
        idx = [i for i in range(len(t.P)) if .03 < t.R[i] and t.P[i][1] > 1.2 and t.P[i][1] < t.H * .55]
        n = int(g.integers(2, 6))
        for i in g.choice(idx, min(n, len(idx)), replace=False) if idx else []:
            p = t.P[i]
            r = t.R[i] * g.uniform(.35, .6)
            out = norm(np.array([g.normal(), g.uniform(-.1, .5), g.normal()]))
            if p[1] < 3 and g.random() < .6:                       # the low ones were taken off over the walk
                out = norm(out + np.array([0, .3, 0]))
            L = g.uniform(.04, .16)
            # the bark swells round the wound and rolls over its edge
            L = L * .5 + .01
            along = np.array([.45 * t.R[i], .8 * t.R[i], t.R[i] + L * .15, t.R[i] + L * .55, t.R[i] + L * .9, t.R[i] + L, t.R[i] + L * .93])
            Pp = p + out * along[:, None]
            Rr = r * np.array([1.5, 1.42, 1.26, 1.14, 1.1, 1.0, .84])
            self.tube(Pp, Rr, f"{sp.name} bark", self.bark_tint(Pp), sides=max(10, int(TAU * r / .02)), relief=False)
            wood = srgb8(lin("#b59b78")[None] * g.uniform(.55, .9))[0] if g.random() < .5 else srgb8(lin("#6e6254")[None])[0]
            self.cap(Pp[-1], out, r * .86, f"{sp.name} cut", wood, sides=max(6, int(TAU * r / .015)))

    def roots(self):
        """roots over the bed's edge for the big ones"""
        t, g, sp = self.t, self.g, self.sp
        r0 = t.R[0]
        if r0 < .09 or t.young:
            return
        n = int(g.integers(3, 7))
        for i in range(n):
            az = i / n * TAU + g.uniform(-.4, .4)
            L = g.uniform(.45, 1.1) * (r0 / .15) ** .5
            d = np.array([math.cos(az), 0, math.sin(az)])
            m = 8
            s = np.linspace(0, 1, m)
            wig = np.cross(d, [0, 1, 0]) * (vnoise(np.column_stack([s * 3, np.full(m, i), np.zeros(m)]), 1, self.seed + i) - .5)[:, None] * .25
            P = d[None] * (r0 * .7 + s[:, None] * L) + wig
            # they dive as they leave the trunk: on level ground one sees the first half metre, on a slope they stay in it (they lay flat, and stood out of every hillside)
            P[:, 1] = .045 - .6 * L * s ** 1.15
            R = r0 * .42 * (1 - s) ** 1.1 + .006
            self.tube(P, R, f"{sp.name} bark", self.bark_tint(P), relief=False)

    # -------------------------------------------------- shoots and leaves
    def shoots(self):
        """[(points (3,3), radius)] of the shoots at the tips, and the leaves' frames on them"""
        t, sp, g = self.t, self.sp, self.g
        P, par, R = t.P, t.par, t.R
        tips = [i for i in range(len(P)) if not t.kids[i] and P[i][1] > 1.0]
        low = max(1.5, sp.clear * t.H * .8)
        thin = [i for i in range(len(P)) if t.kids[i] and P[i][1] > low and ((R[i] < .015 and g.random() < .85) or (R[i] < .03 and g.random() < .25))]
        src = tips + thin
        S = []
        for i in src:
            d = norm(P[i] - P[max(par[i], 0)])
            tip = not t.kids[i]
            n = int(g.integers(sp.twigs[0], sp.twigs[1] + 1)) if tip else 1
            for k in range(n):
                ax = norm(np.cross(d, g.normal(0, 1, 3)))
                ang = math.radians(sp.twig_angle * g.uniform(.4, 1.2)) * (0 if (tip and k == 0) else 1)
                sd = norm(d * math.cos(ang) + norm(np.cross(ax, d)) * math.sin(ang) + np.array([0, sp.up, 0]))
                L = g.uniform(*sp.twig_len) * (.6 if not tip else 1) * (.7 if t.young else 1)
                bend = np.array([0, -.25 * L * (1 if sp.up < 0 else .4), 0])
                a = P[i]
                pts = np.array([a, a + sd * L + bend])
                S.append((pts, L))
                if tip:                                          # side twigs along the shoot: the leaves spread over a spray, not a tuft
                    for _ in range(int(g.integers(1, 4))):
                        u = g.uniform(.25, .85)
                        q = pts[0] + (pts[1] - pts[0]) * u
                        ax = norm(np.cross(sd, g.normal(0, 1, 3)))
                        an = math.radians(g.uniform(35, 65))
                        d2 = norm(sd * math.cos(an) + ax * math.sin(an) + np.array([0, sp.up * .5, 0]))
                        l2 = L * g.uniform(.45, .75)
                        S.append((np.array([q, q + d2 * l2 + bend * .3]), l2))
        return S

    def leaves(self):
        t, sp, g = self.t, self.sp, self.g
        S = self.shoots()
        own = outlined(sp)
        self.fewer = 1.0 if own is None else min(1.0, len(template(sp)["tris"]) / len(own[1]))     # never more leaves than the template's
        cap = (sp.leaves * 1.15, 125000) if self.plain is None else (1e9, 1e9)     # a plain tree's budget holds it by larger cards instead
        want = int(min(sp.leaves * t.leafiness, *cap) * self.leaf_scale * (.35 if t.young else 1) * self.leaf_k * self.fewer)
        # leaves per shoot so that the tree has about as many as it should
        per = np.array([g.integers(sp.per_shoot[0], sp.per_shoot[1] + 1) for _ in S], float)
        k = want / max(per.sum(), 1)
        if k < 1:                                            # too many: fewer shoots, the outer ones kept
            keep = g.random(len(S)) < k
            S = [s for s, q in zip(S, keep) if q]
            per = per[keep]
        else:
            per = np.round(per * min(k, 3.0))
        # twigs
        tw = lin(sp.twig_tint)
        for pts, L in S:
            if L < (.12 if sp.spray else .07) or self.plain is not None:   # a spray card has its twiglet painted, a plain card its twigs
                continue
            self.tube(pts, np.array([.003, .0014]) if L > .15 else np.array([.002, .0011]), f"{sp.name} twig",
                      srgb8(tw[None] * g.uniform(.8, 1.2))[0], sides=3, tile=.3)
        # leaf frames
        A, Bd, Lsz, tipness = [], [], [], []
        for (pts, L), n in zip(S, per):
            n = int(n)
            if n <= 0:
                continue
            seg = pts[1:] - pts[:-1]
            def at(u, m=len(seg)):
                u = np.clip(u, 0, .999) * m
                j = u.astype(int)
                return pts[j] + seg[j] * (u - j)[:, None], norm(seg[j])
            if sp.arrange == "alt":
                u = np.linspace(.18, 1, n)
                phi = np.arange(n) * 2.4 + g.uniform(0, TAU)
                alpha = np.full(n, 55.0)
            elif sp.arrange == "opp":
                m = (n + 1) // 2
                u = np.repeat(np.linspace(.2, 1, m), 2)[:n]
                phi = np.repeat(np.arange(m) * math.pi / 2, 2)[:n] + np.tile([0, math.pi], m)[:n] + g.uniform(0, TAU)
                alpha = np.full(n, 50.0)
            elif sp.arrange == "whorl":
                u = 1 - np.abs(g.normal(0, .14, n))
                phi = np.arange(n) * TAU / max(n, 1) * 1.07 + g.uniform(0, TAU)
                alpha = 55 + 25 * (1 - u) / .3
            else:  # spur: little clusters along the shoot
                m = max(1, -(-n // 4))
                c = np.linspace(.3, 1, m)
                u = np.repeat(c, 4)[:n] + g.uniform(-.02, .02, n)
                phi = g.uniform(0, TAU, n)
                alpha = g.uniform(25, 75, n)
            p, d = at(u)
            ax0 = norm(np.cross(d, np.array([0, 1.0, 0]) + 1e-3))
            ax1 = np.cross(d, ax0)
            side = np.cos(phi)[:, None] * ax0 + np.sin(phi)[:, None] * ax1
            al = np.radians(alpha + g.normal(0, 12, n))
            b = norm(d * np.cos(al)[:, None] + side * np.sin(al)[:, None])
            A.append(p)
            Bd.append(b)
            sz = g.uniform(.72, 1.15, n)
            tipn = np.clip((u - .82) / .18, 0, 1) if sp.arrange != "whorl" else np.clip((u - .93) / .07, 0, 1)
            sz *= 1 - .35 * tipn
            Lsz.append(sz)
            tipness.append(tipn)
        if not A:
            return
        A, Bd, Lsz, tipness = np.vstack(A), np.vstack(Bd), np.concatenate(Lsz), np.concatenate(tipness)
        n = len(A)
        Bd = norm(Bd + np.array([0, -sp.droop * .6, 0]))
        # turned to the light: up and out of the crown
        out = A * np.array([1, 0, 1])
        out = norm(out + 1e-4)
        hgt = np.clip((A[:, 1] - sp.clear * t.H) / max(t.H * (1 - sp.clear), 1), 0, 1)
        Lv = norm(np.array([0, 1.0, 0]) * (.7 + .4 * hgt[:, None]) + out * .55 + g.normal(0, .35, (n, 3)))
        n0 = norm(Lv - Bd * np.sum(Lv * Bd, 1, keepdims=True))
        rnd = norm(np.cross(Bd, g.normal(0, 1, (n, 3))))
        Nl = norm(n0 * sp.face_light + rnd * (1 - sp.face_light))
        flip = np.sum(Nl * Lv, 1) < 0
        Nl[flip] *= -1
        Sd = np.cross(Bd, Nl)
        self.leaf_mesh(A, Bd, Nl, Sd, Lsz, tipness)
        if self.plain is None:
            self.fruit(S)

    def leaf_mesh(self, A, Bd, Nl, Sd, sz, tipn, cell_is=None):
        sp, g, t = self.sp, self.g, self.t
        n = len(A)
        tpl = template(sp)
        TR = np.array(tpl["tris"])
        lcell = (sp.petiole + sp.leaf_len) * sz
        wcell = sp.leaf_wid * tpl["w"] * sz
        bk = g.uniform(.4, 1.4, n)
        # which picture: healthy ones, eaten, yellowed, dry
        r = g.random(n)
        cell = g.integers(0, 12, n)
        cell = np.where(r < sp.eaten, g.integers(12, 14, n), cell)
        cell = np.where((r >= sp.eaten) & (r < sp.eaten + sp.yellow), 14, cell)
        cell = np.where((r >= sp.eaten + sp.yellow) & (r < sp.eaten + sp.yellow + sp.brown), 15, cell)
        if cell_is is not None:
            cell = np.full(n, cell_is)
        # the card: the template's, or drawn tight round the blade of its cell (CELLS, trees_tex.leaf_outlines: corners from the lowest round),
        # so that rays meet less of it empty; such a blade sits on the shoot without its stalk, larger, and there are fewer (outlined()). A
        # spray's card is cut into pieces along its twiglet (trees_tex.leaf_strips), its foot where the template's is
        if self.card_k != 1.0:                              # a tree held to its budget by fewer cards: each as much larger
            lcell, wcell = lcell * self.card_k, wcell * self.card_k
        U0 = np.array(tpl["uv"], float)
        own = outlined(sp)
        if own is not None:
            U, TR = own[0][cell], own[1]
            g_ = 1 / math.sqrt(self.fewer)
            lcell, wcell = lcell * g_, wcell * g_
            V = U[..., 1] if sp.spray else U[..., 1] - U[:, :1, 1]
        else:
            U = np.broadcast_to(U0, (n, *U0.shape))
            V = U[..., 1]
        du = U[..., 0] - .5
        # folded along the midrib, bent down towards the tip
        fold = sp.fold * np.abs(du) * wcell[:, None]
        bend = -sp.droop * .35 * (U[..., 1] ** 2) * lcell[:, None] * bk[:, None]
        pos = (A[:, None] + Bd[:, None] * (V * lcell[:, None])[..., None] + Sd[:, None] * (du * wcell[:, None])[..., None]
               + Nl[:, None] * (fold + bend)[..., None])
        # normals from the folded shape
        F = pos[:, TR]                                     # n, tris, 3, 3
        fn = np.cross(F[:, :, 1] - F[:, :, 0], F[:, :, 2] - F[:, :, 0])
        vn = np.zeros_like(pos)
        for j, tr in enumerate(TR):
            for c in tr:
                vn[:, c] += fn[:, j]
        vn = norm(vn)
        vn[np.sum(vn * Nl[:, None], 2) < 0] *= -1
        cu, cv = cell % 4, cell // 4
        uv = np.stack([(cu[:, None] + U[..., 0]) / 4, (cv[:, None] + 1 - U[..., 1]) / 4], -1)
        # colour: tree, shoot (neighbours alike), leaf
        top = leaf_top(sp)
        tree_k = np.exp(g.normal(0, .08, 3)) * g.uniform(.9, 1.1)
        shoot = vnoise(A, .35, self.seed + 21, 1)[:, None]
        leafk = np.exp(g.normal(0, .1, (n, 1))) * np.exp(g.normal(0, .04, (n, 3)))
        c = top[None] * tree_k[None] * (.8 + .4 * shoot) * leafk
        newg = (tipn > .4) & (g.random(n) < .25)
        c = np.where(newg[:, None], c * .3 + lin(sp.leaf_new)[None] * g.uniform(.5, 1, (n, 1)), c)
        for hexc, share in sp.autumn:                       # the season's colours, by lumps of the crown
            pick = (g.random(n) < share * 2) & (vnoise(A, 1.2, self.seed + len(hexc), 1) > .5)
            c = np.where(pick[:, None], lin(hexc)[None] * np.exp(g.normal(0, .12, (n, 1))), c)
        c = np.where((cell >= 14)[:, None], .5, c)          # those pictures carry their own colour
        col = srgb8(np.repeat(c[:, None], U.shape[1], 1).reshape(-1, 3))
        col = np.column_stack([col, np.full(len(col), 255, np.uint8)])
        idx = (np.arange(n)[:, None, None] * U.shape[1] + TR[None]).reshape(-1, 3)
        self.out.add(f"{sp.name} leaves", pos.reshape(-1, 3), vn.reshape(-1, 3), uv.reshape(-1, 2), col, idx)

    def fruit(self, S):
        sp, g = self.sp, self.g
        if not sp.fruit or self.t.young or not S:
            return
        kind = {"figs": ("#3a2230", .006, 150, 0), "capsules": ("#c8742a", .007, 160, 0), "balls": ("#6b5a3a", .013, 110, .07), "cones": ("#7a3a26", .035, 24, 0), "pinecones": ("#6a4a30", .045, 40, 0)}[sp.fruit]
        tint, r, n, hang = kind
        n = int(n * self.t.leafiness)
        ico = _ico()
        for j in g.choice(len(S), min(n, len(S)), replace=len(S) < n):
            pts, L = S[j]
            p = pts[-1] - norm(pts[-1] - pts[0]) * g.uniform(.0, .3) * L
            if hang:
                q = p + np.array([0, -hang * g.uniform(.6, 1.3), 0])
                self.tube(np.array([p, q]), np.array([.0012, .001]), f"{sp.name} twig", srgb8(lin(sp.twig_tint)[None])[0], sides=3, tile=.3)
                p = q
            s = np.array([1, 1.6, 1]) if sp.fruit in ("cones", "pinecones") else np.ones(3)
            V = p + ico * r * s * g.uniform(.8, 1.2)
            self.out.add(f"{sp.name} fruit", V, norm(ico * s), np.zeros((len(V), 2)), np.repeat(np.atleast_2d(np.append(srgb8(lin(tint)[None] * g.uniform(.7, 1.2))[0], 255)), len(V), 0), ICO_F)

    def stakes(self):
        """two stakes and rubber ties for a young tree"""
        g = self.g
        wood = srgb8(lin("#a08463")[None] * g.uniform(.7, 1.0))[0]
        for s in (-1, 1):
            b = np.array([g.uniform(-.04, .04), -.3, s * g.uniform(.28, .34)])
            top = b + np.array([g.uniform(-.03, .03), 2.55, g.uniform(-.03, .03)])
            P = np.array([b, (b + top) / 2, top])
            if self.plain is not None:
                self.tube(P, np.array([.027, .027, .027]), "stake", wood, sides=8, tile=.5)
                self.cap(top, np.array([0, 1.0, 0]), .027, "stake", wood, sides=8)
            else:                                          # fine: weathered pine with its grain and cracks, splashed dark near the soil
                P = np.array([b + (top - b) * f for f in np.linspace(0, 1, 6)])
                grey = np.clip(g.uniform(.8, 1.0) * (1 - .4 * np.clip(1 - (P[:, 1] + .3) / .6, 0, 1)), 0, 1)
                self.tube(P, np.full(len(P), .029), "stake w", srgb8(np.repeat(grey[:, None], 3, 1)), sides=10, tile=.35)
                self.cap(top, np.array([0, 1.0, 0]), .029, "stake w", srgb8(np.array([[.62, .6, .57]]))[0], sides=10)
            # the tie: a loop of rubber from the stake round the trunk and back
            h = 1.45 + g.uniform(-.1, .1)
            c = np.array([0, h, 0])
            st = np.array([P[1][0], h, P[1][2]])
            a = np.linspace(0, TAU, 14)
            d = norm(st - c)
            q = np.cross(d, [0, 1, 0])
            loop = c + (d[None] * (np.cos(a)[:, None] * .5 + .5) * (np.linalg.norm(st - c)) + q[None] * np.sin(a)[:, None] * .045)
            loop[:, 1] += .01 * np.sin(2 * a)
            self.tube(loop, np.full(len(loop), .006), "tie", np.array([28, 28, 30, 255], np.uint8)[:3], sides=4, tile=.3)

    def build(self):
        self.limbs()
        if self.plain is not None:                          # the plain cards: the variant's sheet, spray template, one or two a shoot
            own, self.sp = self.sp, self.plain
            self.leaves()
            self.sp = own
        else:
            self.leaves()
        if self.t.young:
            self.stakes()
        return self.out.done()


class Palm:
    """a palm: a trunk and a crown of fronds, each a rachis with its leaflets (a little mesh each, material '<palm> leaves')"""

    def __init__(self, sp: Species, height: float, seed: int, plain=False):
        self.sp, self.H, self.seed, self.plain = sp, height, seed, plain
        self.g = np.random.default_rng(seed)

    def build(self):
        from types import SimpleNamespace
        sp, g, H = self.sp, self.g, self.H
        if sp.palm == "fan":
            return self.fan()
        m = Mesher(SimpleNamespace(sp=sp, seed=self.seed, young=False, H=H, leafiness=1.0))
        q = sp.palm == "queen"
        pl = self.plain                                            # plain: the same palm with fewer, broader leaflets and a coarser trunk
        crown = 3.4 if q else 3.0                                  # how far the fronds stand above the trunk's top
        ht = max(1.5, H - crown)
        # trunk: queen slender and grey with rings, canary thick with its lattice of cut leaf bases and a knob under the crown
        n = max(12, int(ht / (.4 if pl else .12)))
        y = np.linspace(-.25, ht, n)
        lean = g.normal(0, .04, 2) * (ht / 8)
        t = np.clip(y / ht, 0, 1)
        P = np.column_stack([lean[0] * t ** 1.5, y, lean[1] * t ** 1.5])
        if q:
            R = .16 + .04 * np.exp(-np.maximum(y, 0) / .5) + .025 * np.sin(math.pi * t) * g.uniform(.5, 1.2)
        else:
            R = .38 + .12 * np.exp(-np.maximum(y, 0) / .7) + .14 * np.clip((t - .82) / .18, 0, 1) ** 1.5
        m.tube(P, R, f"{sp.name} bark", m.bark_tint(P), sides=(12 if q else 16) if pl else 26 if q else 34, relief=True, base=True)
        top = P[-1] + np.array([0, .25 if q else .35, 0])
        m.cap(P[-1] + np.array([0, .02, 0]), np.array([0, 1.0, 0]), R[-1] * .9, f"{sp.name} bark", srgb8(lin(sp.twig_tint)[None] * .6)[0], sides=16)
        # fronds
        nf = int(g.integers(14, 19)) if q else int(g.integers(60, 80))
        if pl and not q:
            nf = int(nf * .65)
        fl = (3.2, 4.6) if q else (3.6, 5.0)
        A, Bd, Nl, Sd, SZ, dead = [], [], [], [], [], []
        for i in range(nf):
            az = i * 2.39996 + g.normal(0, .08)
            age = (i + .5) / nf                                    # 0 the youngest, upright in the middle; 1 the oldest, low
            el = math.radians(8 + 95 * age ** (.8 if q else 1.1) + g.normal(0, 6))
            is_dead = q and age > .92 and g.random() < .7
            if is_dead:
                el = math.radians(g.uniform(150, 170))
            L = g.uniform(*fl) * (1 - .25 * (age < .12))
            d0 = np.array([math.sin(el) * math.cos(az), math.cos(el), math.sin(el) * math.sin(az)])
            sag = (.35 if q else .18) * math.sin(el) ** 1.5 * L
            s = np.linspace(0, 1, 7 if pl else 12)
            base = top + d0 * .15 + np.array([0, -.1 * age, 0])
            C = base[None] + d0[None] * (L * s)[:, None] - np.array([0, 1.0, 0])[None] * (sag * s ** 2)[:, None]
            m.tube(C, np.linspace(.035 if q else .05, .006, len(C)), f"{sp.name} frond", srgb8(lin(sp.twig_tint)[None] * g.uniform(.8, 1.1))[0], sides=3 if pl else 4, tile=.5)
            # leaflets both sides from 0.12 on, shorter at both ends
            k = int((150 if q else 95) * L / 4 * ((.8 if q else .5) if pl else 1))
            u = np.linspace(.12, .985, k)
            j = np.minimum((u * (len(C) - 1)).astype(int), len(C) - 2)
            f = u * (len(C) - 1) - j
            pt = C[j] + (C[j + 1] - C[j]) * f[:, None]
            tg = norm(C[j + 1] - C[j])
            side0 = norm(np.cross(tg, np.array([0, 1.0, 0])) + 1e-4)
            up0 = norm(np.cross(side0, tg))
            for sgn in (-1, 1):
                if q:                                              # plumose: leaflets in several planes
                    v = np.radians(g.choice([-35, 10, 45], k) + g.normal(0, 10, k))
                else:                                              # a stiff V
                    v = np.radians(32 + g.normal(0, 6, k))
                side = sgn * side0 * np.cos(v)[:, None] + up0 * np.sin(v)[:, None]
                fw = np.radians(55 - 20 * u + g.normal(0, 5, k))
                b = norm(tg * np.cos(fw)[:, None] + side * np.sin(fw)[:, None])
                nn = norm(np.cross(b, tg) * sgn + up0 * .4)
                nn[np.sum(nn * up0, 1) < 0] *= -1
                ln = np.sin(math.pi * (u * .88 + .1)) ** .6 * g.uniform(.85, 1.1, k)
                A.append(pt), Bd.append(b), Nl.append(nn), Sd.append(np.cross(b, nn)), SZ.append(ln), dead.append(np.full(k, is_dead))
        A, Bd, Nl, Sd, SZ, dead = map(np.concatenate, (A, Bd, Nl, Sd, SZ, dead))
        live = ~dead
        if pl:                                                     # as many fewer leaflets as broader: the frond as full
            import dataclasses
            m.sp = dataclasses.replace(sp, leaf_wid=sp.leaf_wid * (1.2 if q else 1.75))
        m.leaf_mesh(A[live], Bd[live], Nl[live], Sd[live], SZ[live], np.zeros(live.sum()))
        if dead.any():
            m.leaf_mesh(A[dead], Bd[dead], Nl[dead], Sd[dead], SZ[dead], np.zeros(dead.sum()), cell_is=15)
        return m.out.done()

    def fan(self):
        """A Mexican fan palm: a slender grey trunk ringed by old leaf scars, a dense round head of fan leaves on short stalks (the youngest
        upright, the oldest hanging under the horizontal; each fan raised in a shallow V along its stalk, its segments free and drooping at
        the tips) and under it, by the palm, nothing (trimmed clean), a boot of cut stalks, or a skirt of dead fans hanging flat against the
        trunk in one to four tiers"""
        from types import SimpleNamespace
        sp, g, H, pl = self.sp, self.g, self.H, self.plain
        m = Mesher(SimpleNamespace(sp=sp, seed=self.seed, young=False, H=H, leafiness=1.0))
        crown = 2.2
        ht = max(2.0, H - crown)
        n = max(10, int(ht / (.45 if pl else .14)))
        y = np.linspace(-.25, ht, n)
        t = np.clip(y / ht, 0, 1)
        lean = g.normal(0, .05, 2) * (ht / 8)
        bow = g.normal(0, .03, 2) * (ht / 8)
        P = np.column_stack([lean[0] * t ** 1.3 + bow[0] * np.sin(math.pi * t), y, lean[1] * t ** 1.3 + bow[1] * np.sin(math.pi * t)])
        R = .15 + .13 * np.exp(-np.maximum(y, 0) / .7) - .015 * t + .07 * np.clip((y - (ht - 1.6)) / 1.6, 0, 1) ** .7
        m.tube(P, R, f"{sp.name} bark", m.bark_tint(P), sides=12 if pl else 26, relief=True, base=True)
        top = P[-1] + np.array([0, .2, 0])
        m.cap(P[-1] + np.array([0, .02, 0]), np.array([0, 1.0, 0]), R[-1] * .9, f"{sp.name} bark", srgb8(lin(sp.twig_tint)[None] * .6)[0], sides=10)
        stalk = lambda k: srgb8(lin(sp.twig_tint)[None] * k)[0]
        # under the head: trimmed, a boot of cut stalks, or a skirt of dead fans (one to four tiers), by the palm
        u = g.random()
        skirt = 0 if u < .3 else (1 if u < .55 else int(g.integers(2, 5)))
        boot = u < .55 and g.random() < .7
        nf = int(g.integers(26, 33)) if pl else int(g.integers(36, 45))
        nseg = 32 if pl else 58
        A, Bd, Nl, Sd, SZ, dead = [], [], [], [], [], []

        def fan(h, de, up, spread, ln, nseg, lift, is_dead):
            side = norm(np.cross(de, up) + 1e-5)
            nrm = norm(np.cross(side, de))
            if nrm @ up < 0:
                nrm = -nrm
            phi = np.linspace(-spread, spread, nseg) + g.normal(0, .015, nseg)
            b = norm(np.cos(phi)[:, None] * de[None] + np.sin(phi)[:, None] * side[None] + nrm[None] * (lift * np.abs(np.sin(phi)) + .04)[:, None])
            fold = np.where(np.arange(nseg) % 2 == 0, 1, -1) * math.radians(16)
            nn = norm(nrm[None] * np.cos(fold)[:, None] + np.cross(b, nrm[None]) * np.sin(fold)[:, None])
            L = ln * (.7 + .3 * np.cos(phi * .75) ** .8) * g.uniform(.93, 1.06, nseg)
            A.append(h[None] + b * .05), Bd.append(b), Nl.append(nn), Sd.append(np.cross(b, nn)), SZ.append(L), dead.append(np.full(nseg, is_dead))

        for i in range(nf):                                   # the head, youngest first
            a = (i + .5) / nf
            az = i * 2.39996 + g.normal(0, .12)
            el = math.radians(np.clip(8 + 118 * a ** 1.1 + g.normal(0, 6), 4, 135))
            d0 = np.array([math.sin(el) * math.cos(az), math.cos(el), math.sin(el) * math.sin(az)])
            Lp = (.65 + .5 * a) * g.uniform(.9, 1.1)
            sag = .14 * math.sin(el) ** 1.5 * Lp
            s_ = np.linspace(0, 1, 4 if pl else 6)
            base = top + d0 * .1 - np.array([0, .4 * a, 0])
            C = base[None] + d0[None] * (Lp * s_)[:, None] - np.array([0, 1.0, 0])[None] * (sag * s_ ** 2)[:, None]
            m.tube(C, np.linspace(.03, .016, len(C)), f"{sp.name} frond", stalk(g.uniform(.8, 1.1)), sides=3 if pl else 4, tile=.5)
            de = norm(C[-1] - C[-2])
            fan(C[-1], de, np.array([0, 1.0, 0]), math.radians(g.uniform(100, 115)), g.uniform(.85, 1.05), nseg, .32, False)
        if boot:                                             # cut stalks crossing under the head
            for k in range(int(g.integers(14, 24))):
                az = g.uniform(0, 2 * math.pi)
                yb = ht - g.uniform(.1, 1.1)
                j = int(np.clip(np.searchsorted(P[:, 1], yb), 0, len(P) - 1))
                o = np.array([math.cos(az), 0, math.sin(az)])
                p0 = P[j] + o * R[j] * .8
                p1 = p0 + norm(o * .6 + np.array([0, g.uniform(.5, .9), 0])) * g.uniform(.15, .3)
                m.tube(np.array([p0, p1]), np.array([.035, .028]), f"{sp.name} frond", stalk(g.uniform(.45, .65)), sides=3, tile=.5)
        for tier in range(skirt):                            # dead fans, flat against the trunk, each tier older and lower
            k = int(g.integers(11, 16)) if not pl else int(g.integers(8, 11))
            yt = ht - .05 - .42 * tier
            j = int(np.clip(np.searchsorted(P[:, 1], yt), 0, len(P) - 1))
            for q in range(k):
                az = (q + g.uniform(-.3, .3)) * 2 * math.pi / k + tier * .7
                o = np.array([math.cos(az), 0, math.sin(az)])
                down = norm(np.array([0, -1.0, 0]) + o * g.uniform(.05, .16))
                Lp = g.uniform(.45, .75)
                p0 = P[j] + o * (R[j] + .03 + .05 * tier)
                C = np.array([p0, p0 + down * Lp])
                m.tube(C, np.array([.024, .016]), f"{sp.name} frond", stalk(g.uniform(.45, .7)), sides=3, tile=.5)
                fan(C[-1], down, o, math.radians(g.uniform(14, 24)), g.uniform(.7, .95), max(6, nseg // 4), -.1, True)
        A, Bd, Nl, Sd, SZ, dead = map(np.concatenate, (A, Bd, Nl, Sd, SZ, dead))
        if pl:
            import dataclasses
            m.sp = dataclasses.replace(sp, leaf_wid=sp.leaf_wid * 1.8)
        live = ~dead
        m.leaf_mesh(A[live], Bd[live], Nl[live], Sd[live], SZ[live], np.zeros(live.sum()))
        if dead.any():
            m.leaf_mesh(A[dead], Bd[dead], Nl[dead], Sd[dead], SZ[dead], np.zeros(dead.sum()), cell_is=15)
        return m.out.done()


def _ico():
    t = (1 + 5 ** .5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    return norm(V)


ICO_F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])[:, ::-1]

# leaf meshes in their picture's cell: u across (0..1), v from the petiole's start (0) to the tip (1); w = cell width / blade width
TEMPLATES = {
    2: dict(uv=[(.5, 0), (0, .56), (.5, 1), (1, .56)], tris=[(0, 2, 1), (0, 3, 2)], w=2.1, outline=[0, 1, 2, 3]),
    4: dict(uv=[(.5, 0), (0, .52), (.5, .52), (.5, 1), (1, .52)], tris=[(0, 2, 1), (2, 3, 1), (0, 4, 2), (2, 4, 3)], w=2.0, outline=[0, 1, 3, 4]),
    "fan": dict(uv=[(.5, 0), (0, .42), (.06, .95), (.5, 1), (.94, .95), (1, .42)], tris=[(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 5, 4)], w=1.12, outline=[0, 1, 2, 3, 4, 5]),
    "palm": dict(uv=[(.5, 0), (0, .35), (1, .35), (0, .75), (1, .75), (.5, 1)], tris=[(0, 2, 1), (1, 2, 4), (1, 4, 3), (3, 4, 5)], w=1.35,
                 outline=[0, 2, 4, 5, 3, 1]),
    "spray": dict(uv=[(.5, 0), (.12, .2), (0, .62), (.3, 1), (.7, 1), (1, .62), (.88, .2)], tris=[(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 5, 4), (0, 6, 5)],
                  w=1.0, outline=[0, 1, 2, 3, 4, 5, 6]),
}


CELLS = {}      # species -> the outlines of the blades of its 16 cells, k corners each (a spray's: its strip): trees.py fills it from trees_tex


def outlined(sp):
    """(16, k, 2) corners of the species' blades and their triangles, or None: then the template's card. A blade (a fan of k corners)
    has k - 2 triangles, a spray cut into P pieces along its twiglet (a strip, trees_tex.strip) 2 P, where the template's has t: so the
    tree has t / that as many leaves (never more), each as much larger, and the same leaf area (Mesher.fewer)"""
    c = CELLS.get(sp.name)
    if c is None or sp.compound or template(sp) is TEMPLATES["palm"]:
        return None
    if sp.spray:
        c = np.asarray(c, float)
        if c.ndim != 3 or c.shape[1] % 2 or c.shape[1] < 4:
            return None
        return c, np.array(strip_tris(c.shape[1] // 2 - 1))
    if any(q is None for q in c) or len({len(q) for q in c}) != 1:
        return None
    c = np.array(c, float)
    return c, np.array([(0, i, i + 1) for i in range(1, c.shape[1] - 1)])


def strip_tris(P):
    """the triangles of a spray's strip of P pieces (trees_tex.strip): two to a piece, turning as the template's do"""
    return [t for j in range(P) for t in ((2 * j, 2 * j + 1, 2 * j + 3), (2 * j, 2 * j + 3, 2 * j + 2))]


def template(sp):
    return TEMPLATES["spray" if sp.spray else "palm" if sp.leaf == "palmlet" else "fan" if sp.leaf in ("plane", "ginkgo") else sp.leaf_tris]


def grow(species: str, height: float, seed: int, young=False, leaf_k=1.0, park=False):
    sp = SPECIES[species]
    if sp.palm:
        return None, Palm(sp, height, seed).build()
    t = Tree(sp, height, seed, young=young, kerb=1e9 if park else .75, house=-1e9 if park else -2.9).grow()
    m = Mesher(t)
    m.leaf_k = leaf_k
    return t, m.build()
