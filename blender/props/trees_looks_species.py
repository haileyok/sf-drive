"""Species of the many-looks generator (trees_looks.py). Lengths in metres; `sheet` = the leaf atlas, `looks` = what makes one tree differ from the next."""

# 2K atlas: 12 thirds of whorls, 4 leafy twigs, 2 dead twigs, 4 clumps for LOD1
CELLS = [dict(type="fan", box=(x * 512, y * 340, 512, 340), **k) for (x, y), k in zip(
    [(x, y) for y in range(3) for x in range(4)],
    [{}, {}, dict(old=.3), dict(tag="young", young=.9), {}, dict(old=.2), dict(tag="fruit", fruit=4), dict(tag="young", young=.55), dict(n=4), {}, dict(tag="old", old=1.0), dict(tag="young", young=.75)])] + [
    dict(type="side", box=(0, 1024, 512, 640)), dict(type="side", box=(512, 1024, 512, 640), old=.4), dict(type="side", tag="young", box=(1024, 1024, 512, 640), young=.7), dict(type="side", tag="old", box=(1536, 1024, 512, 640), old=.9, n=9),
    dict(type="dead", tag="dead", part=0, upside=True, box=(0, 1664, 170, 384), high=.42), dict(type="dead", tag="dead", part=1, box=(170, 1664, 292, 384), high=.40), dict(type="wood", box=(468, 1664, 44, 384)),
    dict(type="mass", box=(512, 1664, 384, 384)), dict(type="mass", tag="young", box=(896, 1664, 384, 384), young=.7), dict(type="mass", box=(1280, 1664, 384, 384)), dict(type="mass", tag="old", box=(1664, 1664, 384, 384), whorls=40),
]


def look(base, about, seed, H, **t):
    """One tree of a species: `base` grown to the height H, then changed by the traits t. A trait called x_name multiplies the grown value.
    Lengths and numbers follow the height; leaves and bark keep their size, so an old tree has more leaves, not bigger ones."""
    f = H / base["H"]
    clip = lambda x, a, b: int(min(b, max(a, x)))
    d = dict(H=H, R=base["R"] * f ** .95, hb=min(base["hb"] + max(0, H - base["H"]) * .18, max(1.25, .37 * H)), r0=base["r0"] * f ** 1.25, fork=base["fork"] * min(1.25, f ** .8),
             masses=clip(base["masses"] * f ** 1.1, 9, base.get("massmax", 46)), mass=tuple(m * f ** -.30 for m in base["mass"]), whorls=clip(base["whorls"] * f ** 1.7, 300, 3900), twigs=clip(base["twigs"] * f ** 1.5, 200, 2600),
             fill=clip(base.get("fill", 420) * f ** 1.9, 40, 1300), wood=clip(9000 * f, 4000, 9500), budget=clip(58000 * f ** 1.2, 20000, 59000), masses1=clip(2700 * f ** .9, 1100, 2900),
             limbs=base.get("limbs", 4))
    if f > 1.3:                                                      # a very big crown would run out of triangles: longer sprays, they hang high up
        g = min(1.6, (f / 1.3) ** .9)
        d |= dict(leaf=base.get("leaf", 1.0) * g, size1=base.get("size1", .60) * g)
    for k, v in t.items():
        if k.startswith("x_"):
            k = k[2:]
            a = d.get(k, base.get(k))
            v = type(a)(a * v)
        d[k] = v
    return dict(about=about, seed=seed, **d)


# The habits a street tree falls into, for any broadleaf species: (what it looks like, height as a share of the species' usual one, traits)
OVAL = [(0, .55), (.2, .92), (.45, 1.0), (.75, .72), (1, .25)]
FLATTOP = [(0, .55), (.2, .85), (.55, 1.0), (.85, .95), (1, .72)]
UMBRELLA = [(0, .80), (.25, 1.0), (.6, .92), (1, .45)]
BALL = [(0, .60), (.12, .84), (.3, .97), (.5, 1.0), (.7, .92), (.88, .66), (1, .34)]
HABITS = {
    "broad": ("old, broad dome, forks low", 1.0, dict(x_R=1.03, x_r0=1.05, masses=34, trunk=(.06, -.03), lean=(.25, .1), sawn=[(1.25, 200, .042, .05, False)])),
    "stems": ("several leaning stems, lopsided", .92, dict(fork=.62, limbs=4, forkzone=.5, fang=(20, 42), x_r0=1.3, trunk=(.10, .05), lean=(1.05, .35), uneven=(.20, .14, .08, .05), cuts=[(-1, 0, .1, 1.7)], roots=7, lwob=.06)),
    "oval": ("young, upright oval, limb sawn off", .95, dict(x_R=.68, fork=2.1, forkzone=.35, fang=(16, 34), x_r0=.6, trunk=(-.05, .03), lean=(-.15, 0), masses=22, mass=(.32, .48), prof=OVAL, sawn=[(1.7, 40, .026, .03, True)], knots=3, roots=5, flare=.30)),
    "veteran": ("veteran: thick trunk, heavy limbs, wide dense crown", 1.38, dict(x_R=1.10, x_r0=1.35, x_fork=.85, limbs=5, forkzone=.4, fang=(26, 48), lwob=.075, knots=9, roots=9, flare=.55, deadwood=12, uneven=(.18, .13, .10, .07), sawn=[(1.5, 120, .075, .07, False), (2.2, 290, .05, .05, False), (2.9, 20, .045, .06, True)])),
    "wires": ("topped flat below the wires", .86, dict(x_R=1.12, prof=FLATTOP, lean=(.1, -.2), sawn=[(4.0, 60, .035, .05, True), (4.2, 230, .03, .06, True)], limbs=5, fang=(26, 46), shoots=.22)),
    "lean": ("bent by the wind from the ocean", .80, dict(trunk=(.30, .06), lean=(1.35, .2), leanpow=1.2, x_R=.94, uneven=(.26, .10, .07, .04), fang=(16, 36), twob=.03, x_r0=1.1)),
    "sick": ("thin and sick, dead branches", 1.03, dict(x_whorls=.40, x_twigs=.45, x_fill=.05, deadmass=.22, deadclump=.16, deadwood=22, yellow=.12, x_R=.9, shoots=.02, uneven=(.22, .18, .12, .08), x_masses1=.5)),
    "child": ("a few years old, thin stem", .60, dict(x_R=.82, x_r0=.80, x_fork=1.25, limbs=3, prof=OVAL, mass=(.38, .55), masses=10, knots=1, roots=4, flare=.22, twob=.03)),
    "umbrella": ("low umbrella on two stems", .76, dict(x_R=1.25, fork=.9, limbs=3, forkzone=.15, fang=(24, 40), prof=UMBRELLA, x_r0=1.3, flat=.55, lean=(.2, -.35))),
    "notched": ("V sawn out round the wires", 1.24, dict(notch=[(10, 4.9, 34, .25)], x_R=1.04, limbs=5, fang=(24, 46), sawn=[(4.6, 100, .04, .05, True), (4.3, 280, .035, .05, True)], shoots=.18)),
    "wall": ("one side sawn flat along a house", 1.12, dict(cuts=[(0, 1, 0, 1.05)], lean=(0, -.55), trunk=(0, -.05), uneven=(.16, .12, .08, .05), sawn=[(3.2, 80, .04, .05, True)], x_masses=1.2, x_fill=1.8)),
    "ball": ("clipped round by hand, dents and new shoots", .82, dict(x_R=.82, prof=BALL, uneven=(.08, .08, .06, .04), sheared=True, mingap=.32, shoots=0, x_masses=1.1, hollow=.45, limbs=6, fang=(20, 44), x_r0=.95, x_fill=1.2, lean=(.16, .08), dents=(10, .27, .4), under=.6, gaps=(5, .5), regrow=(70, .25, .75))),
    "shaggy": ("clipped a year ago, shoots all over", .92, dict(x_R=.86, prof=[(0, .52), (.14, .82), (.34, 1.0), (.55, .98), (.78, .84), (.92, .60), (1, .34)], uneven=(.12, .10, .07, .05), sheared=True, mingap=.34, shoots=0, x_masses=1.0, hollow=.4, limbs=5, fang=(20, 44), x_r0=1.0, x_fill=1.0, lean=(-.22, .15), dents=(9, .3, .42), under=.8, gaps=(6, .5), regrow=(220, .35, 1.1))),
    "cap": ("clipped to a flat cap, one side eaten away by trucks", .72, dict(x_R=1.0, prof=[(0, .86), (.12, 1.0), (.38, .98), (.62, .84), (.84, .58), (1, .26)], uneven=(.10, .09, .07, .04), sheared=True, mingap=.32, shoots=0, x_masses=1.05, hollow=.45, limbs=5, fang=(28, 52), x_r0=1.05, x_fill=1.2, lean=(.20, -.25), dents=(9, .28, .38), under=.7, gaps=(5, .45), regrow=(90, .25, .8), cuts=[(-.86, .5, .06, 2.5)])),
    "egg": ("clipped to an egg, a hole where a limb was taken out", 1.0, dict(x_R=.72, prof=[(0, .50), (.12, .80), (.30, 1.0), (.5, .96), (.72, .76), (.9, .46), (1, .18)], uneven=(.10, .07, .06, .05), sheared=True, mingap=.32, shoots=0, x_masses=1.05, hollow=.42, limbs=5, fang=(16, 36), x_r0=.95, x_fill=1.1, lean=(.10, .20), dents=(9, .27, .36), under=.7, gaps=(4, .65), regrow=(100, .25, .8), sawn=[(2.7, 60, .05, .06, True)])),
    "box": ("clipped to a box with a flat top", .80, dict(x_R=.92, prof=[(0, .90), (.08, .98), (.5, 1.0), (.92, .98), (1, .93)], uneven=(.05, .06, .04, .04), sheared=True, mingap=.32, shoots=0, x_masses=1.1, hollow=.5, x_fill=1.2, lean=(.08, .05), dents=(8, .18, .34), under=.5, gaps=(4, .48), regrow=(90, .2, .65))),
    "bush": ("small, bushy, branches from low down", .52, dict(x_R=1.15, hb=.95, fork=.5, limbs=5, forkzone=.4, fang=(24, 48), x_r0=1.25, prof=BALL, roots=4, masses=13, mass=(.34, .50), lowest=.1)),
    "tall": ("tall, crown in two storeys", 1.60, dict(x_R=.90, fork=2.9, limbs=4, fang=(12, 30), prof=[(0, .70), (.14, .95), (.30, .72), (.44, .62), (.62, .92), (.84, .74), (1, .3)], x_r0=.92, uneven=(.16, .14, .09, .06))),
    "topped": ("beheaded years ago, thick stubs, dense new shoots", .74, dict(x_R=.92, x_r0=1.55, limbs=5, fork=1.7, fang=(24, 46), masses=16, mass=(.34, .50), clumps=8, shoots=.55, knots=8, roots=8, flare=.5, x_fill=1.8, sawn=[(2.5, 30, .055, .10, False), (2.7, 150, .05, .08, False), (2.9, 260, .05, .10, False), (2.4, 310, .045, .07, False)])),
    "gap": ("tall and uneven, lost a limb", 1.46, dict(x_R=.88, uneven=(.30, .24, .12, .08), limbs=3, lean=(-.5, .3), trunk=(-.06, .05), sawn=[(3.1, 330, .085, .22, False)], mingap=.55, x_masses=.8, prof=[(0, .5), (.2, .8), (.5, 1.0), (.75, .9), (1, .4)])),
    "pyramid": ("young, straight leader, pointed crown", .88, dict(x_R=.74, x_r0=.72, fork=5.4, forkzone=.62, limbs=8, fang=(42, 66), rise=.2, prof=[(0, .80), (.14, 1.0), (.4, .80), (.7, .48), (.9, .22), (1, .06)], masses=26, mass=(.26, .40), uneven=(.08, .07, .06, .04), roots=5, flare=.28, knots=6, lean=(.05, .05), alpha=.30)),
    "twin": ("forks at knee height into two stems", 1.08, dict(x_R=1.0, fork=.95, limbs=2, forkzone=.05, fang=(13, 21), x_r0=1.18, uneven=(.18, .16, .10, .06), roots=6, trunk=(-.03, .04), sawn=[(2.6, 140, .045, .06, True)], lwob=.05)),
    "thinned": ("pruned hard last winter, leaves only at the ends of the limbs", 1.10, dict(x_R=.96, x_masses=.62, x_fill=.45, x_whorls=.66, x_twigs=.55, hollow=.42, mingap=.62, shoots=.16, sawn=[(3.4, 70, .05, .05, True), (3.9, 200, .04, .06, True), (4.6, 320, .05, .05, True), (5.2, 120, .035, .05, True)], uneven=(.20, .16, .10, .07))),
}
# the first eight get rows of their own in the atlas for far away
ALL = ("broad", "stems", "oval", "veteran", "wires", "lean", "sick", "child", "umbrella", "notched", "wall", "ball", "bush", "tall", "topped", "gap")


def looks(base, seed, *names, **change):
    """looks of a species from the habits; change = {habit: traits that differ for this species}"""
    out = []
    for i, n in enumerate(names):
        about, h, t = HABITS[n]
        t = {**t, **change.get(n, {})}
        out.append(look(base, about, t.pop("seed", seed + 12 * i), round(base["H"] * t.pop("h", h), 2), **t))
    return out


SPECIES = {
    "tree_pittosporum": dict(
        H=7.0,
        sheet=dict(source="island", front="#435d2e", contrast=.42, blotch=.16, back="#7d8c5b", vein="#a9b070", young="#7f9645", old="#9a8a3c", cells=CELLS, seed=4, len=.112, whorl=(12, 17), wide=.60, wave=.055, curl=.55, fold=10,
                   odds=[.2, .2, .1, .15, .12, .1, .08, .05], twig=.33, shoots=(4, 6), rough=.8, shade=.72, shade_dist=.05, jitter=(.014, .07, .27), bark="#75664f", green="#8a9a4c", mass=.45),
        bark=dict(src="chinese_hackberry_bark", real=(1.5, 1.5), wide=.75, high=1.4, size=(1024, 2048), color="#675e52", tint=.9, sat=.55, contrast=1.1, bump=1.5, bright=1.5),
        R=3.0, hb=2.45, prof=[(0, .62), (.15, .92), (.42, 1.0), (.72, .82), (1, .38)], masses=30, mass=(.24, .38), mingap=.40, flat=.72, clumps=10, cflat=.62, flecks=30, whorls=3900, twigs=2500, fill=420, wood=9000, fang=(18, 40), fork=1.45, r0=.155, limbs=4,
    ),
    # London plane: big lobed leaves on long stalks, flaking bark, few strong limbs that rise, seed balls
    "tree_plane": dict(
        H=11.0,
        sheet=dict(source="maple", front="#506a2f", contrast=.55, blotch=.25, back="#87966a", vein="#a5b070", young="#7d9a48", old="#a08c3e", cells=[{**c, **({"whorls": 24} if c.get("whorls") else {})} for c in CELLS], seed=6, len=.150, wide=1.0, wave=.05, curl=.6, fold=8,
                   alternate=True, stalk=.36, droop=.35, crowd=.11, fan=(4, 6), open=(74, 40, 4), twig=.52, shoots=(3, 5), loose=3, clump=30, ball=.0135, fruit="#7c7340", rough=1.0, shade=.66, shade_dist=.08, jitter=(.012, .08, .24), bark="#7a6a50", green="#94a05a", mass=.50),
        bark=dict(src="sycamore", wide=1.0, high=2.0, sat=.88),
        R=3.9, hb=3.0, prof=[(0, .60), (.14, .90), (.38, 1.0), (.68, .84), (.88, .55), (1, .28)], masses=34, mass=(.25, .40), mingap=.40, flat=.86, clumps=10, clump=(.38, .60), cflat=.78, flecks=26, whorls=2300, twigs=900, fill=420, ext=.40, starve=(.03, .13), wood=9000, fang=(18, 40), fork=3.0, forkzone=.34, rise=.55,
        r0=.175, limbs=4, soft=True, lumps=(.045, 0), knots=3, roots=5, flare=.34, flare_h=.34, twob=.009, side=.3, lwob=.04, lowest=.5,
    ),
}
SMALL = [{**c, **({"n": 14} if c.get("tag") == "old" and c["type"] == "side" else {}), **({"n": 8} if c.get("n") == 4 else {})} for c in CELLS]        # for species with many small leaves
SPECIES |= {
    # Indian laurel fig: very dense dark dome on heavy smooth grey limbs, roots that lift the sidewalk
    "tree_ficus": dict(
        H=9.0,
        sheet=dict(source="oblong", pick=[1, 2, 3, 5], front="#34502a", contrast=.35, blotch=.10, back="#6f8650", vein="#7f9a55", young="#7f9a42", old="#a59a3c", cells=SMALL, seed=8, fruit="#8a6a3a", len=.078, wide=1.05, wave=.03, curl=.35, fold=16,
                   alternate=True, loosen=1.8, stalk=.14, droop=.1, crowd=.11, fan=(8, 12), open=(66, 44, 6), twig=.30, shoots=(5, 8), loose=4, clump=62, rough=.55, shade=.74, shade_dist=.05, jitter=(.010, .06, .26), bark="#7c776c", green="#7d8a4a", mass=.42),
        bark=dict(src="fever_tree_bark", real=(1.36, 1.36), wide=1.3, high=1.36, size=(1024, 1024), color="#8b867c", tint=1.0, contrast=.9, sat=.35, bump=1.3),
        R=4.1, hb=2.5, prof=[(0, .70), (.15, .94), (.40, 1.0), (.70, .85), (1, .42)], masses=46, mass=(.25, .36), mingap=.25, flat=.80, clumps=11, cflat=.72, hollow=.24, flecks=34, whorls=3900, twigs=2500, fill=1100, fillsize=.95, wood=9000, fang=(24, 50), forkzone=.32,
        fork=2.1, r0=.235, limbs=6, lumps=(.075, .026), knots=4, roots=9, flare=.62, rootmax=.72, surface=.45, lwob=.05,
    ),
    # flowering cherry and pears: a vase of straight limbs from one graft, banded bark
    "tree_cherry": dict(
        H=6.0,
        sheet=dict(source="serrate", front="#57763a", contrast=.45, blotch=.12, back="#8a9c68", vein="#a3b070", young="#93a552", old="#b0863a", cells=CELLS, seed=12, fruit="#6e2c22", len=.092, wide=1.0, wave=.05, curl=.55, fold=12,
                   alternate=True, stalk=.24, droop=.45, crowd=.12, fan=(5, 9), open=(64, 42, 6), twig=.36, shoots=(4, 6), loose=4, clump=46, rough=.85, shade=.68, shade_dist=.05, jitter=(.013, .08, .25), bark="#6d5546", green="#8a7a4c", mass=.42),
        bark=dict(src="sakura_bark", real=(1.0, 1.0), wide=.7, high=.95, size=(1024, 1024), color="#73594b", tint=.9, contrast=1.15, sat=.8, bump=1.3),
        R=2.3, hb=2.1, prof=[(0, .34), (.22, .70), (.52, 1.0), (.80, .86), (1, .42)], masses=24, mass=(.24, .38), mingap=.38, flat=.86, clumps=8, cflat=.76, flecks=26, whorls=2600, twigs=1700, fill=260, wood=9000, fang=(20, 36), forkzone=.12, rise=.5,
        fork=1.75, r0=.105, limbs=5, lumps=(.035, .018), knots=4, roots=6, flare=.34, lowest=.5,
    ),
    # olive: silver grey, open clumps on a gnarled trunk
    "tree_olive": dict(
        H=6.0,
        sheet=dict(source="island", front="#66744f", contrast=.40, blotch=.10, back="#b4b9a4", vein="#a0a884", young="#8f9d68", old="#a3964e", cells=SMALL, seed=14, fruit="#3b3038", len=.062, wide=.46, wave=.02, curl=.25, fold=16,
                   alternate=True, stalk=.06, crowd=.20, fan=(16, 24), open=(48, 36, 6), twig=.34, shoots=(5, 8), loose=6, clump=60, rough=.85, shade=.60, shade_dist=.04, jitter=(.010, .08, .24), bark="#857c6c", green="#99a07c", mass=.42),
        bark=dict(src="bark_willow_02", real=(1.0, 1.0), wide=.8, high=1.0, size=(1024, 1024), color="#7a7062", tint=1.0, contrast=1.0, sat=.45, bump=1.4),
        R=2.6, hb=1.95, prof=[(0, .55), (.18, .88), (.45, 1.0), (.75, .84), (1, .40)], masses=24, mass=(.22, .36), mingap=.48, flat=.80, clumps=8, cflat=.70, flecks=30, whorls=3300, twigs=2100, fill=180, wood=9500, fang=(24, 48), forkzone=.4,
        fork=1.35, r0=.150, limbs=4, lumps=(.12, .05), knots=10, roots=8, flare=.55, lwob=.075, twob=.035,
    ),
    # Chinese elm: long arching limbs, small leaves on hanging twigs, light comes through; mottled bark
    "tree_elm": dict(
        H=9.0,
        sheet=dict(source="hornbeam", pick=[0, 1, 2, 3, 4, 5], front="#50703a", contrast=.55, blotch=.10, back="#87996a", vein="#94a566", young="#84a04a", old="#ac9440", cells=SMALL, seed=16, fruit="#9a8a55", len=.058, wide=1.0, wave=.04, curl=.35, fold=12,
                   alternate=True, stalk=.08, crowd=.10, fan=(16, 24), open=(60, 48, 8), twig=.36, shoots=(6, 9), loose=4, clump=72, rough=.9, shade=.62, shade_dist=.045, jitter=(.012, .08, .25), bark="#75664f", green="#8a8a52", mass=.46),
        bark=dict(src="japanese_zelkova_bark", real=(1.0, 1.0), wide=.9, high=1.0, size=(1024, 1024), color="#8a7a68", tint=.7, contrast=1.05, sat=.9, bump=1.2),
        R=4.1, hb=2.7, prof=[(0, .55), (.20, .86), (.52, 1.0), (.80, .88), (1, .50)], masses=46, mass=(.24, .36), mingap=.30, flat=.66, clumps=11, cflat=.60, flecks=34, whorls=4000, twigs=2500, fill=700, wood=9000, fang=(22, 40), forkzone=.25, rise=.75,
        fork=2.2, r0=.165, limbs=4, lumps=(.04, .022), knots=4, roots=6, flare=.36, lwob=.05, trop=-.10, hang=.45, rtip=.0028,
    ),
    # Brisbane box: upright oval, big glossy leaves crowded at the shoot ends, smooth salmon bark
    "tree_brisbane": dict(
        H=8.0,
        sheet=dict(source="oblong", pick=[1, 2, 3, 5], front="#476530", contrast=.42, blotch=.14, back="#87986a", vein="#a3b070", young="#8aa04c", old="#b08a3a", cells=CELLS, seed=18, fruit="#6a5f3a", len=.125, wide=.92, wave=.04, curl=.45, fold=12,
                   stalk=.18, crowd=.06, fan=(4, 7), whorl=(7, 11), twig=.36, shoots=(4, 6), clump=42, rough=.6, shade=.70, shade_dist=.06, jitter=(.012, .07, .26), bark="#8a6650", green="#8a9a4c", mass=.45),
        bark=dict(src="bark_bluegum", real=(1.2, 1.2), wide=.9, high=1.2, size=(1024, 1024), color="#8b7665", tint=1.0, contrast=.9, sat=.5, bump=1.0),
        R=2.25, hb=2.5, prof=[(0, .55), (.16, .88), (.40, 1.0), (.70, .80), (.9, .48), (1, .20)], masses=28, mass=(.26, .42), mingap=.40, flat=.95, clumps=9, cflat=.85, flecks=26, whorls=2700, twigs=1700, fill=360, wood=8800, fang=(16, 34), forkzone=.5, rise=.6,
        fork=2.6, r0=.125, limbs=5, lumps=(.03, .016), knots=5, roots=6, flare=.36, lowest=.55,
    ),
    # New Zealand Christmas tree: grey-green dome on several stems, felted leaves, dark red brushes in early summer
    "tree_metrosideros": dict(
        H=7.0,
        sheet=dict(source="beech", pick=[0, 1, 2, 3, 4, 5], front="#526848", contrast=.35, blotch=.08, back="#b3b7a4", vein="#93a07c", young="#8d9c74", old="#96803e", cells=[{**c, **({"fruit": 1} if c.get("fruit") else {})} for c in SMALL], seed=22, fruit="#8a1f1d", len=.058, wide=.80, wave=.02, curl=.30, fold=12,
                   alternate=True, stalk=.06, crowd=.16, fan=(11, 17), open=(60, 42, 8), twig=.32, shoots=(5, 8), loose=5, clump=62, ball=.028, tuft=90, rough=.75, shade=.70, shade_dist=.045, jitter=(.010, .07, .25), bark="#7a7062", green="#a3a68c", mass=.42),
        bark=dict(src="trident_maple_bark", real=(1.0, 1.0), wide=.85, high=1.0, size=(1024, 1024), color="#776d61", tint=1.0, contrast=1.0, sat=.45, bump=1.3),
        R=3.0, hb=2.1, prof=[(0, .66), (.16, .93), (.42, 1.0), (.72, .82), (1, .38)], masses=36, mass=(.22, .34), mingap=.34, flat=.76, clumps=10, cflat=.66, flecks=28, whorls=3700, twigs=2300, fill=620, wood=9200, fang=(18, 42),
        fork=1.25, r0=.170, limbs=5, forkzone=.4, lumps=(.07, .03), knots=6, roots=7, flare=.45, lwob=.055,
    ),
    # southern magnolia: big leathery leaves, rust below, dense pyramid
    "tree_magnolia": dict(
        H=7.0,
        sheet=dict(source="oblong", pick=[1, 2, 3, 5], front="#3c5829", contrast=.45, blotch=.10, back="#8a6844", vein="#9aac62", young="#7f9a48", old="#ab8a3c", cells=CELLS, seed=24, fruit="#6f4f3a", len=.185, wide=.98, wave=.03, curl=.45, fold=18,
                   alternate=True, stalk=.12, droop=.2, crowd=.13, fan=(5, 8), open=(66, 44, 8), twig=.40, shoots=(3, 5), loose=3, clump=32, ball=.024, rough=.45, shade=.72, shade_dist=.08, jitter=(.010, .06, .26), bark="#7a6a58", green="#7a7a48", mass=.48),
        bark=dict(src="chinese_hackberry_bark", real=(1.5, 1.5), wide=.80, high=1.4, size=(1024, 2048), color="#827b6f", tint=1.0, sat=.4, contrast=1.0, bump=1.3, bright=1.5),
        R=2.35, hb=2.3, prof=[(0, .74), (.14, 1.0), (.42, .92), (.72, .62), (.92, .30), (1, .12)], masses=30, mass=(.28, .44), mingap=.36, flat=.88, clumps=9, cflat=.80, flecks=22, whorls=1700, twigs=900, fill=420, wood=8800, fang=(34, 58), forkzone=.55, rise=.35,
        fork=3.6, r0=.120, limbs=7, lumps=(.03, .016), knots=5, roots=6, flare=.36,
    ),
    # ginkgo: narrow, few steep limbs, fans on spurs close along the wood, gold in November
    "tree_ginkgo": dict(
        H=9.0,
        sheet=dict(source="ginkgo", front="#7b9548", contrast=.8, blotch=0, back="#86a054", vein="#93ab5c", young="#a3b562", old="#d9ae35", cells=CELLS, seed=26, fruit="#c9a25a", len=.062, wide=1.0, wave=.10, curl=.35, fold=6,
                   alternate=True, stalk=.75, droop=.35, crowd=.17, fan=(9, 14), open=(76, 62, 20), twig=.36, shoots=(4, 6), loose=7, clump=62, rough=1.0, shade=.60, shade_dist=.05, jitter=(.010, .07, .22), bark="#8a7a64", green="#a09a60", mass=.42),
        bark=dict(src="bark_brown_01", real=(1.0, 1.0), wide=.8, high=1.0, size=(1024, 1024), color="#867b6b", tint=1.0, contrast=1.0, sat=.35, bump=1.4),
        R=2.05, hb=2.6, prof=[(0, .50), (.18, .90), (.42, 1.0), (.70, .72), (.9, .38), (1, .12)], masses=26, mass=(.26, .42), mingap=.44, flat=1.0, clumps=8, cflat=.9, flecks=24, whorls=2500, twigs=1500, fill=170, wood=9500, fang=(30, 48), forkzone=.6, rise=.8,
        fork=5.0, r0=.120, limbs=7, lumps=(.05, .03), knots=6, roots=5, flare=.30, lwob=.035, trop=.2,
    ),
    # purple-leaf plum: burgundy round head
    "tree_plum": dict(
        H=5.5,
        sheet=dict(source="serrate", front="#4a2c31", contrast=.55, blotch=.05, back="#6b4148", vein="#7d5055", young="#80403f", old="#7a5638", cells=CELLS, seed=28, fruit="#4b1f2a", len=.066, wide=1.08, wave=.05, curl=.5, fold=12,
                   alternate=True, stalk=.18, droop=.25, crowd=.14, fan=(7, 11), open=(62, 44, 8), twig=.34, shoots=(5, 7), loose=5, clump=54, rough=.9, shade=.62, shade_dist=.05, jitter=(.020, .10, .28), bark="#55433c", green="#6a3a38", mass=.42),
        bark=dict(src="sakura_bark", real=(1.0, 1.0), wide=.7, high=.95, size=(1024, 1024), color="#574940", tint=1.0, contrast=1.2, sat=.7, bump=1.4, x0=.6),
        R=2.25, hb=1.95, prof=[(0, .48), (.2, .84), (.45, 1.0), (.75, .80), (1, .32)], masses=30, mass=(.18, .36), mingap=.30, flat=.88, clumps=8, cflat=.78, flecks=26, whorls=2700, twigs=1700, fill=320, wood=9000, fang=(20, 40), forkzone=.14, rise=.5,
        fork=1.65, r0=.105, limbs=5, lumps=(.05, .03), knots=7, roots=6, flare=.36, twob=.026,
    ),
    # any tree in its first years: a thin stem tied to stakes
    "tree_young": dict(
        H=3.5,
        sheet=dict(source="serrate", front="#5f7f3c", contrast=.40, blotch=.12, back="#8ea06c", vein="#a3b070", young="#93aa50", old="#ad923e", cells=CELLS, seed=20, fruit="#6e2c22", len=.080, wide=1.02, wave=.05, curl=.5, fold=12,
                   alternate=True, stalk=.22, droop=.35, crowd=.11, fan=(5, 8), open=(64, 42, 6), twig=.32, shoots=(4, 6), loose=4, clump=46, rough=.8, shade=.64, shade_dist=.05, jitter=(.014, .08, .25), bark="#76604c", green="#8a8f50", mass=.40),
        bark=dict(src="chinese_hackberry_bark", real=(1.5, 1.5), wide=.40, high=.8, size=(512, 1024), color="#776a59", tint=.9, sat=.6, contrast=1.0, bump=1.2, bright=1.6),
        R=.74, hb=1.7, prof=[(0, .55), (.2, .90), (.42, 1.0), (.75, .66), (1, .18)], masses=9, mass=(.40, .58), mingap=.42, flat=1.0, clumps=7, cflat=.85, flecks=16, whorls=420, twigs=260, fill=45, fillsize=.7, wood=3600, fang=(18, 36), forkzone=.35, rise=.55,
        fork=1.85, r0=.026, limbs=4, lumps=(.02, .012), knots=2, roots=3, flare=.22, voxel=.0065, weld=.016, rtip=.0024, rootmax=.12, surface=0, twob=.012,
    ),
    # ---- parks
    # Monterey cypress: heavy limbs under dark flat layers, shaped by the wind
    "tree_cypress": dict(
        H=13.0, trans=dict(k=.18, tint=(1.0, 1.0, .5)), calm=.65,
        sheet=dict(source="spray", front="#40593a", contrast=.75, blotch=.12, back="#4c6340", vein="#6f8650", young="#728f4c", old="#80603a", cells=CELLS, seed=30, fruit="#6b5a48", len=.175, wide=.95, wave=.02, curl=.45, fold=8, nstr=1.0,
                   alternate=True, stalk=.02, droop=.0, crowd=.17, fan=(5, 8), open=(50, 34, 6), twig=.42, shoots=(4, 6), loose=3, clump=40, ball=.016, rough=1.1, shade=.72, shade_dist=.05, jitter=(.012, .10, .28), bark="#6d5d4d", green="#5a6a40", mass=.48, cutoff=.38),
        bark=dict(src="chinese_cedar_bark", real=(1.0, 2.0), wide=1.0, high=2.0, size=(1024, 2048), color="#7f7365", tint=1.0, sat=.45, contrast=1.05, bump=1.5),
        R=5.4, hb=3.2, prof=[(0, .46), (.2, .70), (.5, .90), (.8, 1.0), (.93, .92), (1, .70)], masses=36, massmax=52, mass=(.24, .44), mingap=.34, flat=.19, clumps=11, clump=(.40, .68), cflat=.30, leaf=1.22, shoots=.10, hollow=.14, flecks=17, whorls=3900, twigs=2200, fill=700, fillsize=1.0, wood=9500, fang=(26, 50), forkzone=.40,
        fork=3.2, r0=.34, limbs=8, soft=True, lumps=(.085, 0), knots=3, roots=9, flare=.45, flare_h=.40, twob=.012, rootmax=1.0, lwob=.075, trop=.02, deadwood=16, masses1=2900, size1=.72,
    ),
    # Monterey pine: dark deep-cracked bark, whorls of limbs, needles in brushes at the ends
    "tree_pine": dict(
        H=14.0, trans=dict(k=.15, tint=(1.0, 1.0, .5)), calm=.65, stem=.95,
        sheet=dict(source="brush", front="#506c3a", contrast=.8, blotch=0, back="#506c3a", vein="#7d9455", young="#7f9a50", old="#96703c", cells=CELLS, seed=32, fruit="#7a5f44", len=.185, wide=1.0, wave=0, curl=.25, fold=10, nstr=.8,
                   alternate=True, stalk=.02, crowd=.18, fan=(4, 7), open=(58, 40, 0), twig=.44, shoots=(3, 5), loose=2, clump=30, ball=.036, rough=1.0, shade=.66, shade_dist=.05, jitter=(.012, .08, .26), bark="#6f5d4a", green="#7a7048", mass=.50, cutoff=.34),
        bark=dict(src="pine_bark", real=(1.0, 1.0), wide=1.0, high=1.0, size=(1024, 1024), color="#5f544b", tint=1.0, sat=.55, contrast=1.0, bump=1.4),
        R=4.0, hb=4.6, prof=[(0, .60), (.14, .94), (.40, 1.0), (.66, .88), (.86, .64), (1, .30)], masses=44, massmax=64, mass=(.17, .34), mingap=.36, flat=.42, clumps=9, clump=(.38, .62), cflat=.50, leaf=1.12, shoots=.25, hollow=.36, flecks=17, whorls=3800, twigs=1700, fill=520, fillsize=1.0, wood=9500, level=.14, fang=(58, 82), rise=.25,
        fork=11.6, r0=.27, limbs=26, lumps=(.05, .025), knots=5, roots=6, twob=.007, flare=.32, rootmax=.8, lwob=.07, trop=.14, deadwood=20, lowest=-.2, masses1=2800, size1=.72,
    ),
    # blue gum: tall pale stem, bark in ribbons, sickle leaves that hang in clumps high up
    "tree_eucalyptus": dict(
        H=18.0,
        sheet=dict(source="sickle", pick=[0, 1, 2, 3, 4], front="#5d7250", contrast=.45, blotch=.12, back="#687c58", vein="#93a070", young="#92a868", old="#a07f45", cells=CELLS, seed=34, fruit="#8a8570", len=.175, wide=.95, wave=.02, curl=.55, fold=6,
                   alternate=True, stalk=.14, droop=.5, crowd=.20, fan=(6, 10), open=(52, 40, 10), twig=.48, shoots=(4, 6), loose=4, clump=44, rough=.8, shade=.58, shade_dist=.07, jitter=(.012, .08, .24), bark="#8a6f58", green="#a08a5c", mass=.50),
        bark=dict(src="gum", wide=1.6, high=4.8), run=dict(stock=1.6, loop=2.8, high=4.8, line=1.12, ribbon=4.45), soft=True, ribbons=34, twob=.005, side=.3,
        R=4.9, hb=6.2, prof=[(0, .45), (.2, .80), (.5, 1.0), (.8, .85), (1, .42)], masses=56, massmax=76, mass=(.15, .41), mingap=.15, flat=1.2, clumps=10, clump=(.42, .84), cflat=1.2, leaf=1.08, shoots=.60, hollow=.13, flecks=20, whorls=3600, twigs=2100, fill=720, fillsize=1.1, wood=9500, fang=(16, 34), forkzone=.35, rise=.85,
        fork=5.6, r0=.33, limbs=4, lumps=(.035, 0), knots=2, roots=7, flare=.50, flare_h=.50, rootmax=.9, lwob=.045, hang=.75, trop=-.05, deadwood=14, masses1=2800, size1=.75,
    ),
    # coast redwood: straight cone, short limbs that sag, thick red bark
    "tree_redwood": dict(
        H=20.0, trans=dict(k=.18, tint=(1.0, 1.0, .5)),
        sheet=dict(source="comb", front="#43603a", contrast=.7, blotch=0, back="#6b8060", vein="#6f8650", young="#7d9a52", old="#94663a", cells=CELLS, seed=36, fruit="#6b5a48", len=.135, wide=1.0, wave=0, curl=.35, fold=6, nstr=.8,
                   alternate=True, stalk=.02, crowd=.20, fan=(6, 10), open=(56, 46, 6), twig=.46, shoots=(4, 6), loose=4, clump=46, ball=.012, rough=1.0, shade=.70, shade_dist=.05, jitter=(.010, .08, .26), bark="#7a5a44", green="#7a7a48", mass=.50, cutoff=.36),
        bark=dict(src="metasequoia_bark", real=(1.0, 1.0), wide=1.0, high=1.0, size=(1024, 1024), color="#6b5446", tint=1.0, contrast=1.0, sat=.55, bump=1.5),
        R=3.1, hb=2.4, prof=[(0, .92), (.10, 1.0), (.45, .70), (.80, .32), (1, .05)], masses=74, massmax=92, mass=(.20, .42), mingap=.20, flat=.46, clumps=8, cflat=.46, hollow=.22, flecks=28, whorls=3800, twigs=1900, fill=800, level=-.12, fillsize=1.0, wood=8500, fang=(62, 88), forkzone=.90, rise=.05,
        fork=18.6, r0=.38, limbs=64, lumps=(.05, .02), knots=0, roots=9, flare=.55, rootmax=1.0, lwob=.03, twob=.004, hang=.35, trop=-.12, deadwood=12, lowest=-1, masses1=2900, size1=.80,
    ),
}
_p = SPECIES["tree_pittosporum"]
_p["looks"] = looks(_p, 11, *ALL, wall=dict(seed=138))
_l = SPECIES["tree_plane"]
_l["looks"] = looks(_l, 1011, "broad", "oval", "veteran", "pyramid", "wires", "sick", "child", "topped", "twin", "tall", "notched", "thinned", "lean", "wall", "gap", "stems",
                    wires=dict(sawn=[(5.4, 60, .035, .05, True), (5.8, 230, .03, .06, True)]), notched=dict(notch=[(10, 7.0, 32, .25)], sawn=[(6.1, 100, .05, .05, True), (5.7, 280, .045, .05, True)]),
                    oval=dict(fork=3.2), tall=dict(fork=4.3), stems=dict(fork=.9, limbs=3), child=dict(h=.46), topped=dict(h=.68, fork=2.6, sawn=[(3.3, 30, .07, .10, False), (3.6, 150, .06, .08, False), (3.8, 260, .065, .10, False), (3.2, 310, .05, .07, False)]))
_f = SPECIES["tree_ficus"]
_f["looks"] = looks(_f, 2011, "broad", "veteran", "ball", "oval", "wires", "topped", "child", "twin", "umbrella", "notched", "wall", "tall", "sick", "gap", "lean", "box", "shaggy", "cap", "egg",
                    oval=dict(fork=2.3, x_R=.62), child=dict(h=.55), notched=dict(notch=[(10, 6.0, 34, .25)]), broad=dict(masses=46, sawn=[(1.6, 200, .06, .06, False)]), topped=dict(x_r0=1.3))
_c = SPECIES["tree_cherry"]
_c["looks"] = looks(_c, 3011, "broad", "oval", "veteran", "child", "wires", "sick", "gap", "umbrella", "lean", "topped", "tall", "ball", "twin", "thinned",
                    broad=dict(fork=1.6, masses=26), oval=dict(fork=1.8, x_R=.74), umbrella=dict(fork=1.35, x_R=1.2), tall=dict(fork=2.5, h=1.72, x_R=.85), twin=dict(fork=.7), gap=dict(h=1.3), wires=dict(sawn=[(3.2, 60, .03, .05, True)]), thinned=dict(sawn=[(2.4, 70, .04, .05, True), (2.8, 200, .035, .06, True)]))
_o = SPECIES["tree_olive"]
_o["looks"] = looks(_o, 4011, "broad", "stems", "veteran", "twin", "ball", "topped", "umbrella", "child", "lean", "sick", "gap", "bush", "wires", "wall", "tall",
                    topped=dict(fork=1.3, sawn=[(1.9, 30, .05, .10, False), (2.1, 150, .045, .08, False), (2.2, 260, .05, .10, False)]), tall=dict(fork=2.3, h=1.78, x_R=.88), wires=dict(sawn=[(3.0, 60, .03, .05, True)]), gap=dict(sawn=[(2.4, 330, .07, .2, False)]), veteran=dict(sawn=[(1.1, 120, .07, .06, False), (1.9, 290, .05, .05, False)]))
_e = SPECIES["tree_elm"]
_e["looks"] = looks(_e, 5011, "broad", "umbrella", "oval", "veteran", "sick", "child", "twin", "wires", "tall", "lean", "gap", "stems", "notched", "wall", "thinned",
                    umbrella=dict(fork=1.9, h=.72), oval=dict(fork=2.6, x_R=.72), child=dict(h=.5), notched=dict(notch=[(10, 6.2, 34, .25)]), stems=dict(limbs=3), tall=dict(fork=3.2, h=1.5), wires=dict(sawn=[(4.6, 60, .035, .05, True)]))
_b = SPECIES["tree_brisbane"]
_b["looks"] = looks(_b, 6011, "oval", "broad", "pyramid", "tall", "sick", "child", "wires", "twin", "topped", "notched", "lean", "gap", "ball", "thinned", "wall",
                    oval=dict(fork=2.9, x_R=.85, x_r0=.8), pyramid=dict(fork=4.2, h=.95), child=dict(h=.55), tall=dict(fork=3.4, h=1.55), notched=dict(notch=[(10, 5.4, 32, .25)]))
_y = SPECIES["tree_young"]
_two = lambda az, h=2.05, a=0, b=0: [(az, .38, h, a), (az + 180, .36, h + .04, b)]                # azimuth, distance, height, lean outwards
_y["looks"] = [look(_y, about, 7011 + 7 * i, H, **{"hb": round(.5 * H, 2), "whorls": w, "twigs": int(w * .6), "fill": int(w * .1), **t}) for i, (about, H, w, t) in enumerate([
    ("two stakes, two ties", 3.5, 430, dict(stakes=dict(at=_two(8), ties=[1.12, 1.72]))),
    ("just planted, few leaves", 3.1, 170, dict(x_R=.72, stakes=dict(at=_two(95, 2.2), ties=[1.45]))),
    ("wide young crown, one tie left", 4.0, 640, dict(x_R=1.25, x_r0=1.25, x_masses=1.4, stakes=dict(at=_two(20, 2.0, .10), ties=[1.6]))),
    ("slim, straight leader", 4.3, 480, dict(x_R=.70, fork=2.5, prof=[(0, .7), (.15, 1.0), (.5, .7), (.8, .35), (1, .08)], limbs=6, stakes=dict(at=_two(172), ties=[1.2, 1.75]))),
    ("one stake, stem leans away", 3.6, 380, dict(trunk=(.10, .03), lean=(.30, .1), uneven=(.24, .12, .08, .05), stakes=dict(at=[(190, .30, 1.9, .03)], ties=[1.4]))),
    ("three stakes", 3.8, 520, dict(x_r0=1.2, stakes=dict(at=[(0, .40, 2.1, 0), (120, .40, 2.05, .02), (240, .40, 2.15, -.02)], ties=[1.65]))),
    ("free, stakes gone, bushy", 3.3, 560, dict(x_R=1.2, hb=1.35, fork=1.3, x_r0=1.3, limbs=5, masses=12)),
    ("vase of five shoots", 3.9, 520, dict(fork=1.5, hb=1.75, limbs=5, forkzone=.08, fang=(16, 28), prof=[(0, .35), (.3, .75), (.65, 1.0), (.9, .8), (1, .4)], x_R=1.15, x_r0=1.25, stakes=dict(at=_two(140), ties=[1.3]))),
    ("dying, dry twigs", 3.2, 110, dict(x_R=.85, deadmass=.35, deadclump=.35, deadwood=16, yellow=.25, stakes=dict(at=_two(60, 2.0, .16, -.05), ties=[1.5]))),
    ("round head, tall stem", 4.4, 620, dict(hb=2.2, fork=2.3, prof=BALL, x_R=1.1, x_r0=1.35, x_masses=1.3, stakes=dict(at=_two(40, 2.3), ties=[1.9, 1.2]))),
    ("two leaders, one stake broken off", 3.7, 440, dict(fork=1.25, limbs=2, forkzone=.05, fang=(10, 18), x_r0=1.2, stakes=dict(at=[(10, .37, 2.05, .02), (190, .36, .62, .05)], ties=[1.55]))),
    ("low and wide after losing its top", 2.9, 420, dict(x_R=1.35, prof=FLATTOP, fork=1.45, hb=1.4, x_r0=1.25, sawn=[(1.7, 60, .014, .03, True)], stakes=dict(at=_two(110, 1.8), ties=[1.3]))),
])]
_m = SPECIES["tree_metrosideros"]
_m["looks"] = looks(_m, 8011, "broad", "stems", "veteran", "ball", "wires", "lean", "child", "umbrella", "oval", "notched", "wall", "twin", "bush", "sick", "topped", "tall",
                    broad=dict(fruit=.30), umbrella=dict(fruit=.10), oval=dict(fork=2.2), tall=dict(fork=2.4, h=1.5), topped=dict(fork=1.5))
_g = SPECIES["tree_magnolia"]
_g["looks"] = looks(_g, 9011, "pyramid", "broad", "oval", "veteran", "wires", "child", "sick", "twin", "tall", "notched", "lean", "gap", "wall", "ball",
                    pyramid=dict(fork=3.8, h=1.0, x_R=.9), broad=dict(fork=2.4, limbs=5), oval=dict(fork=3.0), wires=dict(fork=2.4), child=dict(fork=1.9), tall=dict(fork=5.2, h=1.5), notched=dict(notch=[(10, 4.9, 34, .25)], fork=2.6), gap=dict(fork=3.4), lean=dict(fork=2.4), wall=dict(fork=3), ball=dict(fork=2.2))
_n = SPECIES["tree_ginkgo"]
_n["looks"] = looks(_n, 10011, "oval", "broad", "pyramid", "veteran", "sick", "child", "wires", "tall", "twin", "gap", "topped", "lean", "thinned", "notched",
                    oval=dict(fork=5.0, x_R=.9, x_r0=.85), broad=dict(yellow=.95), pyramid=dict(fork=5.6), veteran=dict(x_fork=.7), child=dict(fork=2.6), tall=dict(fork=6.8, h=1.45, x_R=.8, yellow=.5), twin=dict(yellow=.95), wires=dict(fork=2.8), notched=dict(notch=[(10, 6.0, 30, .25)], fork=3.0), topped=dict(fork=3.0))
_q = SPECIES["tree_plum"]
_q["looks"] = looks(_q, 11011, "broad", "oval", "veteran", "ball", "child", "wires", "sick", "gap", "umbrella", "lean", "topped", "tall", "twin", "thinned",
                    broad=dict(fork=1.5), oval=dict(fork=1.75), umbrella=dict(fork=1.3), tall=dict(fork=2.3, h=1.7, x_R=.85), twin=dict(fork=.7), gap=dict(h=1.3), topped=dict(fork=1.4))
_PARK = dict(sawn=[], shoots=.05)                                    # nobody prunes for trucks in a park
# (city trees of these three are 6 to 32 m tall: looks reach from .4 to 2 times the usual height)
# Conifers have habits of their own: cypresses carry their green in flat shelves on rising limbs, pines in tiers round one stem with bare wood between them
_CONE = [(0, .86), (.10, 1.0), (.4, .74), (.7, .42), (.9, .18), (1, .05)]
_own = lambda sp, seed, *l: [look(sp, about, seed + 12 * i, H, **t) for i, (about, H, t) in enumerate(l)]
_x = SPECIES["tree_cypress"]
_x["looks"] = _own(_x, 12011,
    ("old, flat shelves, forks low", 13.0, {}), ("low and wide, table top", 9.5, dict(x_R=1.45, fork=1.5, hb=2.6, flat=.15, fang=(34, 60))),
    ("bent by the wind from the ocean", 11.0, dict(lean=(3.6, .5), trunk=(.42, .08), x_R=1.1, uneven=(.24, .10, .07, .04))), ("veteran, heavy limbs, crown in storeys", 20.0, dict(x_R=1.0, x_r0=.9, limbs=9, fork=4.2, hb=5.5, masses=46, sawn=[(2.2, 120, .13, .15, False), (3.6, 290, .10, .12, False)])),
    ("young, dense cone", 8.0, dict(roots=5, flare=.26, rootmax=.4, prof=_CONE, x_R=.72, fork=7.2, hb=.9, limbs=30, level=.45, fang=(40, 60), flat=.55, cflat=.55, masses=44, mingap=.18, x_whorls=1.4, x_fill=1.6)), ("tall, bare below, a cap of shelves", 24.0, dict(fork=11.0, hb=12.5, x_R=.80, x_r0=.72, limbs=8)),
    ("uneven, lost a limb, dead wood", 17.0, dict(x_R=.95, x_r0=.85, uneven=(.32, .24, .12, .08), masses=28, deadwood=30, deadmass=.12, sawn=[(3.9, 330, .16, .5, False)])), ("two stems from the ground", 15.0, dict(fork=1.2, limbs=3, forkzone=.05, fang=(12, 24), x_R=1.0, x_r0=1.05)),
    ("several leaning stems, lopsided", 12.0, dict(fork=.9, limbs=5, forkzone=.5, fang=(22, 46), x_r0=1.15, lean=(1.3, .4), uneven=(.22, .14, .08, .05))), ("half grown, pointed, open below", 12.0, dict(prof=[(0, .62), (.2, 1.0), (.5, .84), (.8, .50), (1, .18)], x_R=.72, fork=8.6, limbs=20, level=.40, fang=(38, 60), flat=.34, cflat=.40, mingap=.26, masses=40)),
    ("a few years old, narrow", 5.2, dict(roots=5, flare=.26, rootmax=.4, prof=_CONE, x_R=.80, fork=4.6, hb=.45, limbs=18, level=.5, fang=(36, 54), flat=.6, cflat=.6, mingap=.15, masses=24, x_whorls=1.9, x_twigs=1.7, x_fill=2.0)), ("small, bushy, wide", 7.0, dict(fork=.8, hb=.9, limbs=6, x_R=1.15, fang=(28, 54), masses=26, x_whorls=1.6, x_twigs=1.5, x_fill=1.8)))
_z = SPECIES["tree_pine"]
_z["looks"] = _own(_z, 13011,
    ("old, round top, bare limbs below", 14.0, dict(sawn=[(3.4, 60, .05, .10, False), (4.0, 220, .04, .12, False)])), ("young, full cone", 9.0, dict(prof=_CONE, fork=8.4, hb=1.3, limbs=34, x_R=1.0, hollow=.2, mingap=.26, masses=48, x_whorls=1.3)),
    ("bent by the wind from the ocean", 11.0, dict(lean=(2.4, .4), trunk=(.22, .05), fork=8.4, limbs=20, uneven=(.26, .10, .07, .04))), ("veteran, heavy limbs, broad open top", 20.0, dict(fork=13.5, hb=7.5, limbs=20, x_R=1.10, level=.35, prof=[(0, .55), (.2, .85), (.5, 1.0), (.8, .92), (1, .55)], masses=52, sawn=[(4.6, 120, .09, .15, False), (6.2, 290, .07, .3, False)])),
    ("tall, bare stem, crown at the top", 27.0, dict(fork=24.0, hb=15.0, limbs=26, x_R=.74, x_r0=.72)), ("uneven, gaps, dead limbs", 18.0, dict(fork=15.5, hb=5.5, limbs=24, uneven=(.32, .24, .12, .08), masses=36, mingap=.48, deadwood=40, deadmass=.10, x_R=.9, sawn=[(6.4, 330, .10, .5, False)])),
    ("a few years old", 5.0, dict(prof=_CONE, fork=4.6, hb=.55, limbs=18, x_R=1.05, hollow=.15, mingap=.2, masses=26, x_whorls=1.8, x_twigs=1.6, x_fill=2.0)), ("umbrella on a bare stem", 12.0, dict(fork=8.6, hb=7.6, limbs=12, level=.5, x_R=1.30, flat=.30, cflat=.40, prof=[(0, .78), (.3, 1.0), (.7, .84), (1, .5)], hollow=.2)),
    ("narrow, tiers up a straight stem", 16.0, dict(prof=[(0, .80), (.12, 1.0), (.5, .84), (.8, .56), (1, .16)], fork=15.0, hb=3.6, limbs=42, x_R=.66, flat=.34, mingap=.40, masses=60, massmax=70, mass=(.24, .40), hollow=.25)), ("two tops", 15.0, dict(fork=6.0, hb=5.0, limbs=18, level=.55, forkzone=.2, fang=(18, 40))),
    ("low, forked near the ground", 10.0, dict(fork=1.8, limbs=5, forkzone=.4, fang=(22, 44), hb=2.6, x_R=1.15, x_r0=1.15, level=.9, hollow=.2)))
_u = SPECIES["tree_eucalyptus"]
_u["looks"] = looks(_u, 14011, "broad", "tall", "lean", "veteran", "gap", "sick", "child", "twin", "oval", "stems", "umbrella", "topped", "bush",
                    broad=dict(masses=58, **_PARK), tall=dict(h=1.75, fork=12.0, hb=14.0, x_r0=.8, x_R=.85), lean=dict(lean=(2.4, .4), trunk=(.20, .05), h=.9), veteran=dict(h=1.4, x_R=1.0, sawn=[(3.6, 120, .13, .15, False), (6.0, 290, .10, .4, False)]), gap=dict(h=1.25, sawn=[(6.8, 330, .15, .6, False)]), child=dict(h=.46, fork=3.4, hb=2.4),
                    twin=dict(fork=2.0), oval=dict(fork=7.5, x_R=.72), stems=dict(h=.8, fork=1.2), umbrella=dict(h=.8, fork=5.0, x_R=1.3), topped=dict(h=.62, fork=5.0, sawn=[(5.6, 30, .11, .2, False), (6.0, 150, .10, .2, False)]), bush=dict(h=.55, hb=1.6, fork=1.2))
_r = SPECIES["tree_redwood"]
_cone = lambda about, H, **t: (about, H, t)
_r["looks"] = [look(_r, about, 15011 + 12 * i, H, **{"fork": .93 * H, "hb": 2.2, **t}) for i, (about, H, t) in enumerate([
    _cone("full cone to the ground", 20.0, hb=1.2), _cone("bare below, old", 27.0, hb=8.0, x_r0=1.25, x_R=.95), _cone("young, slim, pointed", 11.0, x_R=.95, hb=.7),
    _cone("thin crown, dry top", 23.0, x_whorls=.5, x_twigs=.5, x_fill=.3, deadmass=.12, deadwood=24), _cone("wide, limbs that sag", 18.0, x_R=1.28, trop=-.25, hang=.55, fang=(75, 100)),
    _cone("two tops", 22.0, fork=9.0, limbs=26, forkzone=.75, level=.5), _cone("one side bare", 21.0, cuts=[(0, 1, 0, .9)]), _cone("small, dense", 8.0, x_R=1.1, hb=.5, x_fill=1.6)])]

# Palms: 2K atlas. Feather: four long fronds; fan: four blades and two dead ones, folded. `wood` = the strip of bark for LOD1 (trees_far.bark_strip)
FEATHER = [dict(type="feather", box=(0, 0, 430, 2048)), dict(type="feather", box=(430, 0, 430, 2048), gaps=12), dict(type="feather", box=(860, 0, 430, 2048), gaps=3),
           dict(type="feather", tag="dead", box=(1290, 0, 430, 2048), gaps=16), dict(type="fruit", box=(1720, 0, 328, 800)), dict(type="pad", box=(1720, 800, 328, 420)),
           dict(type="rachis", box=(1720, 1240, 96, 800)), dict(type="wood", box=(1900, 1240, 128, 800))]
FAN = [dict(type="fan", box=(0, 0, 680, 680)), dict(type="fan", box=(680, 0, 680, 680)), dict(type="fan", box=(0, 680, 680, 680)), dict(type="fan", tag="old", box=(680, 680, 680, 680)),
       dict(type="fan", tag="dead", box=(1360, 0, 344, 860)), dict(type="fan", tag="dead", box=(1704, 0, 344, 860)), dict(type="fruit", box=(1360, 860, 344, 860)), dict(type="pad", box=(1704, 860, 328, 420)),
       dict(type="rachis", box=(0, 1376, 96, 660)), dict(type="wood", box=(1900, 1300, 128, 740))]

# Palms (trees_palms.py). `H` of the first look is the reference height of pipeline/streets_trees.py; one look per height, the game picks the nearest.
# r = radius at half height, flen = length of a frond or of a blade, elev/bend = how high the leaves leave and how far they sink, from the youngest to the oldest
_strip = lambda front, back, vein, w, **t: dict(w=w, a=.22, b=.45, front=front, back=back, vein=vein, midk=.35, seck=0, fold=22, curl=.10, petiole=0, tipbrown=.6, **t)


def palms(base, seed, *l):
    return [dict(base, about=about, seed=seed + 17 * i, H=H, **t) for i, (about, H, t) in enumerate(l)]


SPECIES |= {
    # Canary Island date palm: the Embarcadero, Dolores Street. Thick trunk in diamonds, a round head of a hundred stiff fronds
    "palm_canary": dict(
        palm="feather", H=11, trans=dict(k=.26, tint=(1.0, 1.0, .5)),
        bark=dict(make="diamonds", wide=1.24, high=1.2, scars=(6, 22), size=(1024, 1024), colors=("#7d7062", "#2e261e", "#9c9080")),
        sheet=dict(w=.92, h=4.2, seed=2, boot="#756250", boot2="#8c7a62", fruit="#a8702c", date="#8a5a26", len=.52, pairs=150, rr=.030, bare=.09, thorns=16, spread=(.010, .10, .16), shade=.6, rough=.48, leaf=_strip("#55703a", "#6d8450", "#8a9a5c", .046), dead=_strip("#8f744c", "#a08860", "#7d6645", .040), cells=FEATHER)),
    # Mexican fan palm, with some of its fat Californian cousin: tall thin trunk, small head, often a skirt of dead leaves
    "palm_fan": dict(
        palm="fan", H=14, trans=dict(k=.30, tint=(1.0, 1.0, .5)),
        bark=dict(src="palm_bark", real=(1.86, 1.86), wide=1.1, high=1.86, size=(1024, 1536), x0=.0, color="#84786a", tint=.9, contrast=1.25, sat=.6, bump=1.2),
        sheet=dict(w=1.6, h=1.0, seed=4, boot="#7a6650", boot2="#8f7d64", fruit="#a3905e", date="#5a452c", len=.92, segs=54, rr=.02, spread=(.012, .10, .16), shade=.5, shade_dist=.05, rough=.5, leaf=_strip("#6a8c48", "#7f9a5c", "#a3b274", .05), old=_strip("#9a9a4c", "#a6a35e", "#b3ab70", .05), dead=_strip("#9a8157", "#a89066", "#86704c", .05), cells=FAN)),
    # Queen palm: smooth grey trunk with rings, long limp fronds that look combed by the wind
    "palm_queen": dict(
        palm="feather", H=9, trans=dict(k=.32, tint=(1.0, 1.0, .5)),
        bark=dict(src="palm_tree_bark", real=(1.3, 1.3), wide=1.0, high=1.15, size=(1024, 1024), color="#938b7e", tint=.7, contrast=1.05, sat=.8, bump=1.2),
        sheet=dict(w=1.0, h=3.4, seed=6, boot="#7a6a50", boot2="#93836a", fruit="#ab8440", date="#b0702c", len=.58, pairs=120, rr=.022, bare=.16, ajit=13, fan=(74, 58, 26), lprof=(.45, .75, .95, 1, .82, .55, .40), spread=(.012, .12, .16), shade=.55, rough=.45, leaf=_strip("#4f7436", "#688850", "#8fa062", .034), dead=_strip("#927a50", "#a38c62", "#806a48", .030), cells=FEATHER)),
}
_c = dict(palm="feather", boots=True, scars=(6, 22), booto=.034, bootf=.11, fresh=.45, r=.36, flen=4.2, fronds=96, seg=13, wings=((12, 1.0), (46, .9)), droop=.16, foot=1.35, neck=1.0, crownr=1.42, shaft=2.4, stubs=140, stubz=2.1, bump=.022, ring=.14, sides=24, fruit=5, spreadz=.75, ext=.42,
          elev=([0, .15, .45, .8, 1], [84, 68, 42, 10, -16]), bend=([0, .15, .5, 1], [18, 46, 66, 58]), lean=(.12, .05))
SPECIES["palm_canary"]["looks"] = palms(
    _c, 16011,
    ("round head, cut leaf bases under it like a pineapple", 11.0, {}),
    ("low and wide", 8.0, dict(r=.42, flen=4.4, fronds=108, fruit=7, lean=(-.1, .1))),
    ("old, tall, small head", 14.6, dict(r=.31, flen=3.7, fronds=78, bow=(.18, .06), lean=(.35, .1), fruit=3, stubs=110)),
    ("nobody cut it: brown fronds hang down", 11.6, dict(dead=26, deadz=.7, fronds=100, stubs=0, crownr=1.7, fruit=6)),
    ("young, fronds down to the lawn", 6.2, dict(r=.44, flen=3.9, fronds=84, foot=1.15, fruit=0, stubs=70, stubz=.8, shaft=.9, elev=([0, .15, .5, 1], [84, 66, 38, 2]))),
    ("cut hard, only upright fronds left", 12.6, dict(fronds=52, elev=([0, .2, .6, 1], [84, 72, 54, 30]), stubs=170, stubz=2.6, shaft=2.8, crownr=1.55, fruit=0)),
    ("thick, much fruit", 9.5, dict(r=.46, flen=4.4, fronds=112, fruit=10, stubs=150, lean=(.05, -.2))),
    ("very old and tall, ragged", 16.8, dict(r=.30, flen=3.8, fronds=70, dead=9, bow=(-.35, .15), lean=(.5, -.2), fruit=2, stubs=90, stubz=1.6)),
    ("very young, no trunk yet", 4.4, dict(r=.30, flen=3.1, fronds=56, foot=1.1, fruit=0, stubs=36, stubz=.35, shaft=.4, seg=11, elev=([0, .2, .6, 1], [84, 66, 40, 8]))),
    ("leans, thin head, a few dead fronds", 10.2, dict(r=.33, fronds=58, dead=7, lean=(1.3, .3), bow=(-.25, 0), stubs=60, fruit=3)))
_f = dict(palm="fan", boots=True, split_base=True, booto=.026, bootf=.065, boott=.022, bootw=1.15, bootl=1.5, bootn=.9, bootc=.42, r=.17, flen=.92, pet=1.15, fronds=44, foot=1.9, neck=.88, crownr=1.45, shaft=.8, stubs=60, stubz=.7, bump=.012, ring=.24, sides=20, fruit=3, fruitl=1.2, spreadz=.45, ext=.5,
          cup=.36, limp=.30, elev=([0, .15, .5, .85, 1], [84, 64, 34, 2, -24]), bend=([0, .2, 1], [10, 24, 44]), dead=8, deadz=.5, lean=(.15, .05), bow=(.10, .02))
SPECIES["palm_fan"]["looks"] = palms(
    _f, 17011,
    ("clean trunk, a few dead leaves under the head", 14.0, {}),
    ("tall and slender", 19.0, dict(r=.155, fronds=38, bow=(.45, -.1), lean=(.5, .1), dead=5)),
    ("very tall, bent, tiny head", 23.6, dict(r=.16, fronds=32, bow=(-.7, .25), lean=(1.1, -.2), foot=2.2, dead=4, flen=.85)),
    ("fat trunk, skirt of three metres", 12.0, dict(r=.36, flen=1.05, pet=1.25, fronds=52, skirt=3.0, skirtn=15, foot=1.3, crownr=1.1, stubs=0, dead=14, fruit=4)),
    ("old leaf bases criss-cross down the trunk", 9.2, dict(r=.19, stubs=150, stubz=2.6, foot=1.4, fronds=46)),
    ("young, wide head close to the ground", 6.4, dict(r=.20, flen=1.0, pet=1.3, fronds=40, stubs=110, stubz=3.0, foot=1.3, dead=10, fruit=0)),
    ("long shaggy skirt", 16.4, dict(r=.17, skirt=5.0, skirtn=10, dead=16, stubs=0, fronds=40, bow=(.2, .1))),
    ("just trimmed, a feather duster", 17.6, dict(r=.16, fronds=18, dead=0, fruit=0, stubs=46, elev=([0, .3, 1], [84, 66, 36]), bow=(.3, .2))),
    ("leans over the street", 11.0, dict(r=.18, lean=(1.7, .3), bow=(-.35, 0), skirt=1.2, skirtn=11, dead=12)),
    ("small, shaggy, thick fibre", 4.8, dict(r=.13, flen=.62, pet=1.1, fronds=34, stubs=120, stubz=2.6, foot=1.15, dead=9, fruit=0, shaft=.5)),
    ("twenty metres, half its skirt fallen off", 20.8, dict(r=.17, skirt=2.6, skirtn=8, dead=12, fronds=36, bow=(-.25, -.3), lean=(-.6, .2))))
_q2 = dict(palm="feather", r=.145, flen=3.3, fronds=20, seg=14, wings=((-22, .95), (16, 1.0), (56, .85)), droop=.75, foot=1.45, neck=.95, crownr=1.35, shaft=1.1, stubs=10, stubz=.8, stubw=.08, stubt=.05, stubl=1.9, stubup=(58, 74), bump=0, ring=.5, sides=18,
           fruit=2, fruitl=.9, spreadz=.5, petr=.75, ext=.5, elev=([0, .15, .5, 1], [84, 72, 52, 12]), bend=([0, .2, .6, 1], [30, 74, 100, 92]), lean=(.1, .05), dead=1, wide1=1.2)
SPECIES["palm_queen"]["looks"] = palms(
    _q2, 18011,
    ("limp fronds, one dead", 9.0, {}),
    ("tall", 12.4, dict(r=.14, flen=3.5, bow=(.2, .05), lean=(.25, .1), fronds=18)),
    ("young, dense", 7.0, dict(r=.13, flen=2.9, fronds=22, dead=0, fruit=0)),
    ("orange fruit, dead fronds hang on", 10.6, dict(fruit=5, dead=6, deadz=.4, fronds=22)),
    ("small", 5.2, dict(r=.12, flen=2.3, fronds=17, dead=0, fruit=0, foot=1.3)),
    ("leans, wind has combed it to one side", 8.2, dict(lean=(.9, .2), bow=(-.2, 0), fronds=16, dead=2)),
    ("very tall, thin head", 14.2, dict(r=.15, flen=3.3, fronds=13, dead=3, bow=(-.3, .1), lean=(.3, -.3))),
    ("three winters old, hardly a trunk", 3.6, dict(r=.09, flen=1.9, fronds=13, dead=0, fruit=0, stubs=5, stubz=.3, shaft=.35, foot=1.2)))

# Which looks may stand in a sidewalk: those are pruned from below, higher on the side of the kerb (trees_grow.clear), and slim: the number is the trunk's
# width in metres at 1.3 m of a tree of 9 m. The others branch from low down or are thick with age: they belong in parks and yards.
STREET = {"tree_pittosporum": .35, "tree_plane": .36, "tree_ficus": .43, "tree_cherry": .34, "tree_olive": .37, "tree_elm": .37, "tree_brisbane": .33, "tree_metrosideros": .38, "tree_magnolia": .33, "tree_ginkgo": .32,
          "tree_plum": .34, "tree_eucalyptus": .36, "tree_pine": .37, "tree_cypress": .42}
_LOW = {HABITS[n][0] for n in ("bush", "umbrella", "stems", "veteran")} | {"young, dense cone", "a few years old, narrow", "small, bushy, wide", "low and wide, table top", "young, full cone", "a few years old", "two stems from the ground"}
for _k, _w in STREET.items():
    for _s in SPECIES[_k]["looks"]:
        if _s["about"] in _LOW or _s["H"] > 19:
            continue
        _h = _s["H"]
        _s["street"], _s["hb"] = True, max(_s["hb"], min(2.6 + .11 * max(0, _h - 5), .57 * _h))
        _s["r0"] = min(_s["r0"], _w * (_h / 9) ** .9 / 2.25 * (1.12 if _s["about"] == HABITS["topped"][0] else 1))
        if _s["about"] != HABITS["twin"][0]:                        # the trunk goes up to two metres and parts there into a few limbs
            _s["fork"] = max(_s["fork"], min(2.0, .36 * _h))
            if _s["fork"] < 3.0:
                _s["limbs"] = min(_s.get("limbs", 4), 4)
for _s in SPECIES["tree_young"]["looks"]:                            # beside their stakes: the crown is small and begins at the height of a face or above
    _s["floor"] = round(min(1.95, .53 * _s["H"]), 2)
    _s["hb"] = max(_s["hb"], _s["floor"] + .05)
