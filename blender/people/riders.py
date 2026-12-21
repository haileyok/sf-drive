"""The table of those who ride: a line as in looks.py, with the bicycle (number in the bicycles' contacts.json), their size and how they sit. Adults only, nobody real, no real company."""
from looks import ASH, BROWN, CHESTNUT, DARK, INK, LIGHT, OLIVE, ROSY, SABLE, SILVER, anyone, as_, flesh, like, mouth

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
    like("r04", "w02", wear=[("w14", 0, dict(look=dict(worn=.35)), dict(knee=.012, calf=.008, ankle=.006, long=1.06, hem=.062)), ("w11", 1), ("m05", 2, dict(look=dict(step=9., rough=.58)), dict(hem=.83, long=1.05))], body="woman_slim", age=26, **as_(.1, .85, .05), mood="calm", face=anyone(104), hair=("low", dict(seed=104)), shoes=("runner", {}),
         things=(dict(what="hard", model="town", colour=(.10, .30, .28), rim=(.02, .02, .022)), dict(what="straps"), dict(what="crate", colour=(.045, .26, .24), text="NOODLE\nNORTH", ink=(.88, .84, .70))), ride=dict(bike=8, size=1.68),
         tint=dict(skin=(LIGHT, OLIVE), hair=(INK, SABLE), top=((.42, .41, .39), (.12, .13, .14)), jacket=((.36, .060, .035), (.045, .050, .060), (.30, .24, .06)), legs=((.022, .023, .026), (.050, .065, .10)))),
    like("r05", "w08", wear=[("w08", 0, {}, JEANS), ("w08", 1), ("w08", 2, {}, dict(hem=.93, bend=2.2e-4))], body="woman_heavy", age=52, **as_(.7, .1, .2), mood="smile", face=anyone(105), hair=("bob", dict(seed=105)), shoes=("sneaker", {}),
         things=(dict(what="hard", model="town", colour=(.42, .06, .045), rim=(.03, .03, .03)), dict(what="straps")), ride=dict(bike=2, size=1.66),
         tint=dict(skin=(DARK, BROWN), hair=(INK, SABLE), top=((.55, .54, .51), (.10, .20, .30)), jacket=((.055, .075, .055), (.030, .040, .075), (.20, .055, .08)), legs=((.030, .038, .065), (.024, .025, .028)))),
    like("r06", "m02", wear=[("m02", 0, {}, dict(knee=.009, calf=.005, ankle=.001, hem=.078)), ("m02", 1), ("m02", 2)], body="man", age=46, **as_(.05, .15, .8), mood="calm", face=anyone(106), hair=("short", dict(seed=106)), shoes=("dress", {}), glasses=dict(colour=(.03, .022, .018)),
         things=(dict(what="hard", model="town", colour=(.028, .030, .034), rim=(.12, .07, .04)), dict(what="straps"), dict(what="ankle", colour=(.60, .30, .03))), ride=dict(bike=5, size=1.80),
         tint=dict(skin=(ROSY, LIGHT), hair=(ASH, SILVER, SABLE), top=((.66, .67, .68), (.42, .52, .64)), jacket=((.030, .036, .055), (.10, .095, .085), (.060, .065, .070)), legs=((.16, .135, .10), (.060, .062, .068), (.030, .036, .055)))),
    like("r07", "w04", wear=[("w01", 0, dict(look=dict(worn=.4)), JEANS), ("w04", 1, {}, dict(hem=.87))], body="woman", age=37, **as_(.1, .1, .8), mood="calm", face=anyone(107), hair=("mid", dict(seed=107)), shoes=("boot", {}),
         things=(dict(what="hard", model="town", colour=(.16, .20, .13), rim=(.03, .03, .03)), dict(what="straps")), ride=dict(bike=4, size=1.70),
         tint=dict(skin=(LIGHT, ROSY), hair=(CHESTNUT, ASH), top=((.30, .30, .31),), jacket=((.30, .19, .045), (.045, .060, .095), (.16, .15, .13)), legs=((.035, .045, .070), (.020, .021, .024)))),
    like("r08", "m07", wear=[("m07", 0, dict(look=dict(worn=.7)), dict(knee=.015, calf=.012, ankle=.008)), ("m07", 1)], body="man_slim", age=22, **as_(.45, .1, .45), mood="calm", face=anyone(108), hair=("curly", dict(seed=108, cut=-.06)), shoes=("canvas", {}), things=(), ride=dict(bike=3, size=1.78),
         tint=dict(skin=(BROWN, OLIVE), hair=(INK, SABLE), top=((.10, .17, .13), (.30, .29, .27), (.16, .055, .055)), legs=((.060, .085, .135), (.024, .025, .028)))),
    like("r09", "w07", wear=[("w07", 0, {}, dict(kind="tights", hem=.165, waist=.985)), ("w07", 1, dict(look=dict(print_=dict(kind="bar", colour=(.05, .05, .055), y=-.04, size=.16))), dict(kind="jersey", hem=.875, waist=.011, hip=.011, sleeve=1.96))], body="woman", age=33, **as_(.1, .6, .3), mood="stern", face=anyone(109), hair=("low", dict(seed=109)), shoes=("runner", {}), glasses=dict(dark=True, colour=(.40, .40, .39)),
         things=(dict(what="hard", model="road", colour=(.36, .05, .11), second=(.02, .02, .022)), dict(what="straps")), ride=dict(bike=7, size=1.69),
         tint=dict(skin=(LIGHT, OLIVE), hair=(INK, SABLE), top=((.46, .13, .19), (.52, .50, .20), (.10, .24, .30)), legs=((.016, .016, .018),))),
    like("r10", "m12", wear=[("m12", 0, {}, dict(knee=.013, calf=.011, ankle=.008, hem=.062)), ("m12", 1), ("m08", 2, {}, dict(hem=.84))], body="man_old", age=66, **as_(.1, .1, .8), mood="calm", face=anyone(110), hair=("swept", dict(seed=110)), beard=dict(long=.010, seed=110), shoes=("sneaker", {}),
         things=(dict(what="hard", model="town", colour=(.56, .55, .52), rim=(.09, .055, .03)), dict(what="straps")), ride=dict(bike=9, size=1.77),
         tint=dict(skin=(ROSY, LIGHT), hair=(SILVER,), top=((.07, .085, .10), (.28, .20, .10)), jacket=((.17, .10, .045), (.055, .075, .055), (.10, .13, .18)), legs=((.10, .085, .065), (.040, .045, .055)))),
]
for L_ in RIDERS: L_["face"] = mouth(L_); L_["tint"] = dict(L_["tint"], skin=[flesh(t) for t in L_["tint"]["skin"]])

