"""The table: who walks here. Body types first (the clips belong to them), then one line per look."""
TYPES = [
    dict(name="woman", wide=0., body=dict(sex=0, age=33, muscle=.45)),
    dict(name="man", wide=1.5, body=dict(sex=1, age=35, muscle=.55)),
]
_ = lambda *a: [list(x) for x in a]

LOOKS = [
    dict(name="w01", body="woman", age=33, face=(("nose/nose-scale-horiz-decr", .3), ("mouth/mouth-lowerlip-volume-incr", .5), ("mouth/mouth-upperlip-volume-incr", .4), ("cheek/l-cheek-volume-incr", .35), ("cheek/r-cheek-volume-incr", .35), ("head/head-oval", .5), ("chin/chin-width-decr", .3)),
         skin=dict(blush=1.), shoes=("sneaker", {}), hair=("bob", dict(seed=3)),
         wear=[dict(cut="trousers", cloth="denim", look=dict(worn=.6), fit=dict(waist=.985, hem=.052, seat=.008, thigh=.010, knee=.014, calf=.018, ankle=.016, taper=.08, long=1.045)),
               dict(cut="top", cloth="knit", neckband=dict(wide=.022, thick=.003), fit=dict(waist=.036, chest=.016, hip=.036, drape=.08, bend=1.2e-4, long=1.05, sleeve=2.0, upper=.012, elbow=.014, cuff=.010, cuffed=.2, band=.0, hem=.885, thick=.004, weight=.32, give=8, mu=.14), look=dict()),
               dict(cut="top", cloth="wool", part=3, edge=.006, collar=dict(brk=.98), buttons=dict(y=(.95, .84), colour=(.035, .02, .012), r=.012), fit=dict(kind="coat", waist=.045, chest=.032, hip=.042, drape=.06, bend=2e-4, long=1.0, sleeve=1.94, upper=.026, elbow=.026, cuff=.024, hem=.56, thick=.007, weight=.55, give=16, front=.055, neck=(.012, -.105), wide=.088, mu=.25), look=dict(fleck=.10))],
         tall=(1.58, 1.76), kind=("street", "office", "home"), share=1., pace=1.35,
         tint=dict(skin=_((.62, .40, .30), (.52, .32, .22), (.70, .48, .38), (.36, .20, .13)), hair=_((.045, .025, .015), (.10, .055, .028), (.02, .013, .010), (.22, .13, .06)), top=_((.62, .57, .47), (.30, .06, .05), (.10, .13, .17), (.42, .42, .40), (.14, .20, .14)), jacket=_((.36, .22, .11), (.055, .055, .06), (.20, .19, .18), (.10, .12, .09), (.045, .06, .10)), legs=_((.075, .105, .175), (.035, .045, .07), (.16, .21, .29), (.03, .03, .032)), shoes=_((.66, .65, .61), (.05, .05, .05), (.45, .30, .20)))),
]
