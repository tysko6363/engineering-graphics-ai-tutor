"""Single-row radial ball bearings, ГОСТ 8338-75, light (2) and medium (3) narrow series, bores 10–150 mm.

d, D, B of every row agree between two texts: ГОСТ 8338-75 with change 1 (dnaop.com, reissue 1984), tables 5 and 6,
and ГОСТ Р 52598-2006 (ISO 15), dimension series 02 and 03 (meganorm.ru). The chamfer r is not taken: 8338 prints
a nominal r on only some rows of the copy, 52598 gives r_s min, and the nominal for the other rows would be an
inference. The bearing is its envelope — the ring of d, D, B — with no rings, balls or chamfers modelled; on an
assembly drawing it is a standard item, not cut and not hatched.
"""

# designation: d, D, B
BEARINGS = {
    200: (10, 30, 9), 201: (12, 32, 10), 202: (15, 35, 11), 203: (17, 40, 12), 204: (20, 47, 14), 205: (25, 52, 15),
    206: (30, 62, 16), 207: (35, 72, 17), 208: (40, 80, 18), 209: (45, 85, 19), 210: (50, 90, 20),
    211: (55, 100, 21), 212: (60, 110, 22), 213: (65, 120, 23), 214: (70, 125, 24), 215: (75, 130, 25),
    216: (80, 140, 26), 217: (85, 150, 28), 218: (90, 160, 30), 219: (95, 170, 32), 220: (100, 180, 34),
    221: (105, 190, 36), 222: (110, 200, 38), 224: (120, 215, 40), 226: (130, 230, 40), 228: (140, 250, 42),
    230: (150, 270, 45),
    300: (10, 35, 11), 301: (12, 37, 12), 302: (15, 42, 13), 303: (17, 47, 14), 304: (20, 52, 15), 305: (25, 62, 17),
    306: (30, 72, 19), 307: (35, 80, 21), 308: (40, 90, 23), 309: (45, 100, 25), 310: (50, 110, 27),
    311: (55, 120, 29), 312: (60, 130, 31), 313: (65, 140, 33), 314: (70, 150, 35), 315: (75, 160, 37),
    316: (80, 170, 39), 317: (85, 180, 41), 318: (90, 190, 43), 319: (95, 200, 45), 320: (100, 215, 47),
    321: (105, 225, 49), 322: (110, 240, 50), 324: (120, 260, 55), 326: (130, 280, 58), 328: (140, 300, 62),
    330: (150, 320, 65)}
# Marked in ГОСТ 8338-75 «изготовлять по согласованию с потребителем».
BY_AGREEMENT = {219, 221, 319, 321}
STANDARD = "ГОСТ 8338-75"


def dimensions(number: int):
    if number not in BEARINGS:
        light = ", ".join(str(n) for n in BEARINGS if n < 300)
        medium = ", ".join(str(n) for n in BEARINGS if n >= 300)
        raise ValueError(f"Підшипника {number} у таблицях {STANDARD} у рушії немає. Легка серія: {light}; "
                         f"середня: {medium}. Інші серії й типи — ні.")
    return BEARINGS[number]


def designation(number: int) -> str:
    return f"Підшипник {number} {STANDARD}"


def solid(cq, number: int, base, up: bool):
    """The envelope of the bearing, one face centred on `base`, extending along +z (up) or −z."""
    d, outer, width = dimensions(number)
    x, y, z = base
    start = z if up else z - width
    return cq.Workplane("XY", origin=(x, y, start)).circle(outer / 2).circle(d / 2).extrude(width).val()
