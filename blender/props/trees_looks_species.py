"""Species of the many-looks generator (trees_looks.py). Lengths in metres; `sheet` = the leaf atlas, `looks` = what makes one tree differ from the next."""

# 2K atlas: 12 thirds of whorls, 4 leafy twigs, 2 dead twigs, 4 clumps for LOD1
CELLS = [dict(type="fan", box=(x * 512, y * 340, 512, 340), **k) for (x, y), k in zip(
    [(x, y) for y in range(3) for x in range(4)],
    [{}, {}, dict(old=.3), dict(tag="young", young=.9), {}, dict(old=.2), dict(tag="fruit", fruit=4), dict(tag="young", young=.55), dict(n=4), {}, dict(tag="old", old=1.0), dict(tag="young", young=.75)])] + [
    dict(type="side", box=(0, 1024, 512, 640)), dict(type="side", box=(512, 1024, 512, 640), old=.4), dict(type="side", tag="young", box=(1024, 1024, 512, 640), young=.7), dict(type="side", tag="old", box=(1536, 1024, 512, 640), old=.9, n=9),
    dict(type="dead", tag="dead", part=0, upside=True, box=(0, 1664, 170, 384), high=.42), dict(type="dead", tag="dead", part=1, box=(170, 1664, 342, 384), high=.40),
    dict(type="mass", box=(512, 1664, 384, 384)), dict(type="mass", tag="young", box=(896, 1664, 384, 384), young=.7), dict(type="mass", box=(1280, 1664, 384, 384)), dict(type="mass", tag="old", box=(1664, 1664, 384, 384), whorls=40),
]

SPECIES = {
    "tree_pittosporum": dict(
        H=7.0,
        sheet=dict(source="island", front="#435d2e", contrast=.42, blotch=.16, back="#7d8c5b", vein="#a9b070", young="#7f9645", old="#9a8a3c", cells=CELLS, seed=4, len=.112, whorl=(12, 17), wide=.60, wave=.055, curl=.55, fold=10,
                   odds=[.2, .2, .1, .15, .12, .1, .08, .05], twig=.33, shoots=(4, 6), rough=.8, shade=.72, shade_dist=.05, jitter=(.014, .07, .27), bark="#75664f", green="#8a9a4c", mass=.45),
        bark=dict(src="chinese_hackberry_bark", real=(1.5, 1.5), wide=.75, high=1.4, size=(1024, 2048), color="#675e52", tint=.9, sat=.55, contrast=1.1, bump=1.5, bright=1.5),
        R=3.0, hb=2.45, prof=[(0, .62), (.15, .92), (.42, 1.0), (.72, .82), (1, .38)], masses=30, mass=(.24, .38), mingap=.40, flat=.72, clumps=10, cflat=.62, flecks=30, whorls=3900, twigs=2500, wood=9000, fang=(18, 40),
        looks=[
            dict(about="old, broad dome, forks at 1.4 m", seed=11, R=3.1, fork=1.45, limbs=4, r0=.165, trunk=(.06, -.03), lean=(.25, .1), masses=34, sawn=[(1.25, 200, .042, .05, False)]),
            dict(about="several leaning stems, lopsided", seed=23, H=6.4, R=3.0, hb=2.3, fork=.62, limbs=4, forkzone=.5, fang=(20, 42), r0=.185, trunk=(.10, .05), lean=(1.05, .35), masses=30, uneven=(.20, .14, .08, .05),
                 cuts=[(-1, 0, .1, 1.7)], roots=7, lwob=.06),
            dict(about="young, upright oval, limb sawn off", seed=35, H=6.7, R=1.95, hb=2.35, fork=2.1, limbs=4, forkzone=.35, fang=(16, 34), r0=.088, trunk=(-.05, .03), lean=(-.15, 0), masses=22, mass=(.32, .48),
                 prof=[(0, .55), (.2, .92), (.45, 1.0), (.75, .72), (1, .25)], sawn=[(1.7, 40, .026, .03, True)], whorls=3300, twigs=2300, knots=3, roots=5, flare=.30),
        ],
    ),
}
