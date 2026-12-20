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
               dict(cut="top", cloth="knit", neckband=dict(wide=.022, thick=.003), fit=dict(waist=.034, chest=.014, hip=.026, drape=.08, bend=1.2e-4, long=1.05, sleeve=2.0, upper=.012, elbow=.014, cuff=.010, cuffed=.2, band=.0, hem=.885, thick=.004, weight=.32, give=8, mu=.14), look=dict()),
               dict(cut="top", cloth="wool", part=3, edge=.006, collar=dict(brk=.98, stand=.018), buttons=dict(y=(.95, .84), colour=(.035, .02, .012), r=.012), fit=dict(kind="coat", waist=.034, chest=.018, hip=.022, drape=.06, bend=2e-4, long=1.0, sleeve=1.94, upper=.011, elbow=.011, cuff=.013, hem=.56, thick=.007, weight=.55, give=16, front=.055, neck=(.012, -.105), wide=.088, mu=.25), look=dict(fleck=.10))],
         tall=(1.58, 1.76), kind=("street", "office", "home"), share=1., pace=1.35,
         tint=dict(skin=_((.62, .40, .30), (.52, .32, .22), (.70, .48, .38), (.36, .20, .13)), hair=_((.045, .025, .015), (.10, .055, .028), (.02, .013, .010), (.22, .13, .06)), top=_((.62, .57, .47), (.30, .06, .05), (.10, .13, .17), (.42, .42, .40), (.14, .20, .14)), jacket=_((.36, .22, .11), (.055, .055, .06), (.20, .19, .18), (.10, .12, .09), (.045, .06, .10)), legs=_((.075, .105, .175), (.035, .045, .07), (.16, .21, .29), (.03, .03, .032)), shoes=_((.66, .65, .61), (.05, .05, .05), (.45, .30, .20)))),
    dict(name="m01", body="man", age=41, face=(("nose/nose-hump-incr", .35), ("chin/chin-width-incr", .3), ("head/head-rectangular", .5), ("cheek/l-cheek-bones-incr", .3), ("cheek/r-cheek-bones-incr", .3), ("eyebrows/eyebrows-trans-down", .3)),
         skin=dict(blush=.8, beard=.55), shoes=("boot", {}), hair=("short", dict(seed=5, rec=.006)),
         wear=[dict(cut="trousers", cloth="twill", look=dict(worn=.4), fit=dict(kind="chino", waist=1.0, hem=.060, seat=.012, thigh=.014, knee=.012, calf=.011, ankle=.006, taper=.09, long=1.04, bend=5e-5, weight=.28)),
               dict(cut="top", cloth="jersey", neckband=dict(wide=.018, thick=.002), fit=dict(waist=.028, chest=.013, hip=.018, drape=.12, bend=1.2e-5, long=1.04, sleeve=.78, upper=.012, elbow=.012, hem=.90, thick=.003, weight=.18, give=0, mu=.2), look=dict()),
               dict(cut="top", cloth="twill", part=3, edge=.004, collar=dict(brk=1.33, lapel=.030, notch=-.05, wide=.066, stand=.024), buttons=dict(y=(1.22, 1.12, 1.02, .92), colour=(.05, .035, .022), r=.0085), fit=dict(kind="jacket", waist=.030, chest=.014, hip=.018, drape=.06, bend=6e-5, long=1.04, sleeve=1.97, upper=.011, elbow=.013, cuff=.011, cuffed=.12, hem=.80, thick=.004, weight=.40, give=14, front=.050, neck=(.018, -.055), wide=.082, mu=.25), look=dict(worn=.5))],
         tall=(1.70, 1.90), kind=("street", "office", "home", "tourist"), share=1., pace=1.40,
         tint=dict(skin=_((.60, .38, .28), (.50, .30, .20), (.34, .19, .12), (.68, .46, .36)), hair=_((.035, .022, .014), (.09, .055, .032), (.018, .013, .011), (.20, .18, .165)), top=_((.30, .30, .30), (.62, .61, .58), (.035, .04, .05), (.18, .06, .05)), jacket=_((.075, .085, .060), (.045, .055, .085), (.24, .17, .10), (.05, .05, .052), (.16, .085, .045)), legs=_((.26, .20, .135), (.055, .06, .075), (.10, .095, .08), (.035, .035, .036)), shoes=_((.13, .065, .032), (.030, .028, .027), (.22, .14, .08)))),
]
