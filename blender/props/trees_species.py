"""The order list: one entry per kind. Lengths in metres. Reference heights and crown widths are those of docs/PROPS.md."""
import trees_palms as T

PLANE = dict(polar="palmate", lobes=[(0, 1.0, .50), (.80, .90, .46), (-.80, .90, .46), (1.66, .62, .5), (-1.66, .62, .5)], core=.46, front="#66853a", back="#83955a",
             vein="#a3ad68", petiole=.35, petr=.0016, petcol=.7, curl=.25, cup=.1)

SPECIES = {
    "tree_plane": dict(
        H=11, R=4.1, hb=2.9, fork=2.9, r0=.19, prof=[(0, .55), (.18, .92), (.45, 1.0), (.75, .80), (1, .35)], lobe=(.30, .46), flat=.85, nlobes=18, mingap=.34, hollow=.12, bites=7,
        limbs=5, fang=(26, 48), zone=.9, lwob=.022, mantle=.35, dens=5.5, dk=.42, inset=.55, card=(.92,), cards=(1500, 680), scale=(.95, 1.4), rtip=.006,
        bark=dict(src="japanese_sycamore", real=(1.1, 2.2), wide=1.1, high=2.2, color="#a39b80", tint=.8, contrast=1.15),
        leaves=dict(layout="alternate", w=.62, h=.92, seed=3, len=.15, gap=.075, shoots=5, sang=(35, 55), lang=(45, 75), zjit=.3, leaf=PLANE)),
    "tree_ficus": dict(
        H=9, R=4.35, hb=2.5, fork=2.35, r0=.23, prof=[(0, .70), (.15, .95), (.40, 1.0), (.70, .84), (1, .40)], lobe=(.26, .40), flat=.78, nlobes=30, mingap=.26, hollow=.25, bites=4, bite=(.14, .26),
        limbs=7, fang=(28, 58), zone=.8, lwob=.03, mantle=.7, dens=6.5, dk=.40, inset=.55, card=(.62,), cards=(1750, 800), scale=(.95, 1.38), rtip=.005, wood=4200, smooth=3,
        orient=dict(up=.35, nout=1.0, nup=.35), prune=(.08, .26), ext=.6, rough=.42, spec=.55, trans=dict(k=.28, tint=(1, 1, .5)), buttress=6, flare=.7,
        bark=dict(src="fever_tree_bark", real=(1.36, 1.36), wide=1.3, high=1.36, color="#8d8a82", tint=1.0, contrast=.9, sat=.35),
        leaves=dict(layout="alternate", w=.50, h=.62, seed=5, len=.075, gap=.030, shoots=7, sang=(30, 55), lang=(35, 65), zjit=.45, backs=.05, spread=(.010, .10, .20), shade=.62, shade_dist=.07, green="#6b7a45",
                    leaf=dict(w=.46, a=.62, b=.62, front="#3f5f2a", back="#6f8650", vein="#7f9a55", midk=.6, seck=.12, fold=14, curl=.12, petiole=.12, petr=.0011, petcol=.6))),
    "palm_canary": dict(
        build="feather", H=11, head=8.0, lean=.10, fronds=74, flen=4.15, trunk=[(-.3, .62), (0, .56), (.25, .47), (.7, .41), (2, .385), (5, .38), (6.6, .40), (7.0, .47), (7.5, .54), (7.9, .50), (8.25, .30)],
        shaft=(6.75, 8.0), stubs=84, rings=30, tbump=.012, fruit=5,
        elev=([0, .15, .45, .8, 1], [84, 66, 40, 8, -14]), bend=([0, .15, .5, 1], [18, 50, 72, 62]), ringr=([0, .3, 1], [.04, .22, .46]), ringz=([0, .4, 1], [.25, .12, -.22]),
        cells=dict(good=[0, 1], old=[2], bits=3), oldfrom=.90, wings=((14, 1.0), (50, .9)), to=(50, 130, 2000), rough=.5, trans=dict(k=.3, tint=(1, 1, .55)),
        bark=dict(make=T.diamond_bark, wide=1.24, high=1.2, scars=(6, 14), size=(512, 512), colors=("#8b7c6a", "#33291f", "#a89a86")),
        leaves=dict(layout="feather", w=.86, h=4.2, seed=2, grid=(4, 1), kinds=[0, 0, 0, 1], len=.52, pairs=105, rr=.030, bare=.10, spread=(.010, .10, .14), shade=.6, shade_dist=.08, cutoff=.4,
                    leaf=dict(w=.052, a=.22, b=.45, front="#55703a", back="#6d8450", vein="#8a9a5c", midk=.35, seck=0, fold=22, curl=.10, petiole=0, tipbrown=.5))),
}
