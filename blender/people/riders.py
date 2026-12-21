"""The table of those who ride: a line as in looks.py, with the bicycle (number in the bicycles' contacts.json), their size and how they sit. Adults only, nobody real, no real company."""
from looks import ASH, BROWN, CHESTNUT, DARK, INK, LIGHT, OLIVE, ROSY, SABLE, SILVER, anyone, as_, like

STREET = ("street",)
JEANS = dict(knee=.012, calf=.008, ankle=.006, long=1.06, hem=.062)

RIDERS = [
    like("r01", "m01", wear=[("m07", 0, dict(look=dict(worn=.5)), dict(knee=.013, calf=.010, ankle=.006)), ("m08", 1), ("m05", 2, dict(look=dict(step=9., rough=.60)), dict(hem=.80, long=1.05))], body="man", age=29, **as_(.15, .35, .5), mood="calm", face=anyone(101), hair=("short", dict(seed=101)), shoes=("sneaker", {}),
         things=(dict(what="hard", model="town", colour=(.030, .031, .034)), dict(what="straps"), dict(what="crate", colour=(.62, .10, .035), text="BAO\nBOLT", ink=(.86, .82, .72))), ride=dict(bike=6, size=1.76),
         tint=dict(skin=(OLIVE, BROWN, LIGHT), hair=(INK, SABLE), top=((.30, .30, .31), (.05, .05, .055)), jacket=((.050, .060, .075), (.030, .031, .034), (.10, .13, .08)), legs=((.040, .050, .080), (.022, .023, .026)))),
    like("r02", "w01", wear=[("w01", 0, dict(look=dict(worn=.45)), JEANS), ("w01", 1), ("w06", 2, {}, dict(hem=.88, front=.045))], body="woman", age=31, **as_(.1, .1, .8), mood="calm", face=anyone(102), hair=("lob", dict(seed=102)), shoes=("canvas", {}),
         things=(dict(what="hard", model="town", colour=(.60, .56, .46), rim=(.10, .05, .03)), dict(what="straps"), dict(what="ankle", colour=(.55, .62, .06))), ride=dict(bike=1, size=1.72),
         tint=dict(skin=(ROSY, LIGHT, OLIVE), hair=(CHESTNUT, SABLE, ASH), top=((.58, .53, .44), (.28, .07, .06), (.09, .12, .17)), jacket=((.075, .115, .19), (.16, .15, .10), (.045, .05, .065)), legs=((.032, .036, .050), (.10, .14, .22)))),
    like("r03", "m04", wear=[("w07", 0, {}, dict(kind="tights", hem=.165, waist=.985)), ("w07", 1, dict(look=dict(print_=dict(kind="bar", colour=(.70, .70, .68), y=-.06, size=.20))), dict(kind="jersey", hem=.875, waist=.012, hip=.012, sleeve=1.96))], body="man_slim", age=38, **as_(.05, .1, .85), mood="stern", face=anyone(103), hair=("short", dict(seed=103)), shoes=("runner", {}), glasses=dict(dark=True, colour=(.02, .02, .022)),
         things=(dict(what="hard", model="road", colour=(.66, .66, .64), second=(.02, .02, .022)), dict(what="straps")), ride=dict(bike=0, size=1.86),
         tint=dict(skin=(ROSY, LIGHT), hair=(SABLE, ASH), top=((.04, .12, .28), (.42, .06, .05), (.05, .055, .06)), legs=((.016, .016, .018),))),
]
