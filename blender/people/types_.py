"""The body types of the crowd, at most eight: each has its own bones in moves.bin; whoever is modelled on one gets joints that fit exactly."""
TYPES = [
    dict(name="woman", body=dict(sex=0., age=33, muscle=.45), wide=0.),
    dict(name="man", body=dict(sex=1., age=35, muscle=.55), wide=1.5),
]
TI = {t["name"]: i for i, t in enumerate(TYPES)}
