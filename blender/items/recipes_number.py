"""Single figures for the numbers of houses, ten of each make. pipeline/items_numbers.py puts the city's real numbers together from them."""
from itemkit import Mat, kind
from itemparts import screw
from recipes_wall import BLACK, BRASS, raised, slab

BR = lambda: Mat("steel", BRASS, .3, wear=.5, dirt=.35)  # noqa: E731
STYLES = [  # metres from figure to figure; items_numbers.py has the same list
    .074, .075, .080, .098, .066, .084, .080, .080, .070, .084, .108, .056, .080, .072]


@kind("digit", 10 * len(STYLES), {}, "house number", mount=(1.5, 1.8), budget=700, coarse=60)
def digit(k):
    """look = 10 x make + figure; the makes: 0 brass, 1 black iron on pins, 2 painted tiles, 3 steel on pins, 4 stickers in gold on black, 5 white wood, 6 bronze, 7 red wood, 8 enamel, 9 brass of 1925,
    10 large and plain, 11 white stickers, 12 green, 13 grey typewriter"""
    st, c = k.n // 10, str(k.n % 10)

    def pins(m, x, z, y=.012, r=.002):
        for s in (-1, 1):
            k.tube([(x * s, 0, z * s), (x * s, -y, z * s)], r, m, 5, detail=True)
    if st == 0:
        raised(k, c, "DMSerifDisplay", .10, .007, BR(), 0, 0, -.0015)
    elif st == 1:
        m = Mat("paint", BLACK, .45, wear=.4, dirt=.4)
        raised(k, c, "Oswald", .12, .008, m, 0, 0, -.012), pins(m, .010, .03)
    elif st == 2:
        t, b, f = Mat("ceramic", "#e9e2cf", .12, wear=.2, dirt=.3), Mat("ceramic", "#1f3f86", .15, wear=0, dirt=.1), Mat("paint", "#26241f", .5, wear=.6, dirt=.4)
        slab(k, .078, .108, .009, t, 0, 0, 0, .002), raised(k, c, "PlayfairDisplay", .066, .0006, b, 0, 0, -.009)
        for z in (-.046, .046):
            slab(k, .078, .004, .0005, b, 0, z, -.009, 0)
        for z in (-.06, .06):
            slab(k, .0805, .012, .014, f, 0, z, 0, .001)
    elif st == 3:
        m = Mat("steel", "#c0c2c2", .32, wear=.1, dirt=.25)
        raised(k, c, "Anton", .15, .004, m, 0, 0, -.016), pins(m, .012, .04, .017, .003)
    elif st == 4:
        slab(k, .06, .092, .0016, Mat("plastic", "#161618", .4, wear=.4, dirt=.4), bev=.0004), raised(k, c, "ArchivoBlack", .064, .0008, Mat("steel", "#c9a24a", .35, wear=.3), 0, 0, -.0016)
    elif st == 5:
        raised(k, c, "AbrilFatface", .11, .010, Mat("wood_paint", "#e6e2d6", .6, wear=.5, dirt=.35), 0, 0, -.001)
    elif st == 6:
        raised(k, c, "BebasNeue", .13, .009, Mat("steel", "#6a5238", .45, wear=.4, dirt=.5), 0, 0, -.002)
    elif st == 7:
        raised(k, c, "AlfaSlabOne", .09, .012, Mat("wood_paint", "#8a3226", .6, wear=.6, dirt=.4), 0, 0, -.001)
    elif st == 8:
        slab(k, .0695, .10, .004, Mat("ceramic", "#1b3f7d", .12, wear=.4, dirt=.3), bev=.0015), raised(k, c, "Poppins-SemiBold", .062, .0008, Mat("ceramic", "#ece8dc", .15, wear=.2, dirt=.2), 0, 0, -.004)
        for z in (-.043, .043):
            screw(k, (0, -.004, z), (0, -1, 0), .003)
    elif st == 9:
        raised(k, c, "Limelight", .115, .008, BR(), 0, 0, -.0015)
    elif st == 10:
        m = Mat("paint", "#1b1c1e", .4, wear=.15, dirt=.3)
        raised(k, c, "Poppins-SemiBold", .15, .006, m, 0, 0, -.018), pins(m, .018, .04, .019, .003)
    elif st == 11:
        raised(k, c, "BarlowCondensed-Bold", .085, .0008, Mat("plastic", "#e9e7e0", .4, wear=.3, dirt=.3), 0, 0, -.0006)
    elif st == 12:
        raised(k, c, "Righteous", .11, .008, Mat("paint", "#2c5a52", .45, wear=.4, dirt=.35), 0, 0, -.002)
    else:
        raised(k, c, "CourierPrime-Bold", .115, .006, Mat("paint", "#5b5e60", .4, .2, wear=.2, dirt=.3), 0, 0, -.002)
