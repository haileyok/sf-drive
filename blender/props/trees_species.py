"""The order list: one entry per kind. Lengths in metres. Reference heights and crown widths are those of docs/PROPS.md."""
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
}
