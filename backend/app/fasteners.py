"""Standard fasteners by their ГОСТ tables, coarse thread: hexagon bolts M6–M48 (ГОСТ 7798-70), socket head cap
screws M3–M36 (ГОСТ 11738-84), studs with a screwed end of one diameter M3–M48 (ГОСТ 22032-76), hexagon nuts and
plain washers M3–M48 (ГОСТ 5915-70, ГОСТ 11371-78); spring washers of all four types (ГОСТ 6402-70), slotted nuts
(ГОСТ 5918-73), low slotted and castle nuts (ГОСТ 5919-73). Pins and cotter pins are in pins.py.

Only the dimensions a drawing needs are tabulated, from the texts of the standards with their changes (Стандартинформ
2006–2010 on meganorm.ru): sizes from the main tables, lengths and threaded lengths from the tables of lengths. Sizes
in brackets (M14, M18, M22, M27, M33) are the standards' second choice and are accepted. M10, M12, M14 and M22 have
the across-flats 17, 19, 22 and 32 of appendix 2 of ГОСТ 7798 and table 3 of ГОСТ 5915: the variant written without
«(S…)» in the designation. The thread is drawn by convention (ГОСТ 2.311), not modelled: the shank is the nominal
diameter, the thin line of the minor diameter runs over the threaded length and a solid line closes it; a nut's bore
is the minor diameter with a ¾ arc of the major one.
"""
from math import cos, radians, sin, tan

from .tolerances import COARSE

# size: across flats S, bolt head height k (None: no bolt of that size), nut height m (ГОСТ 7798-70, ГОСТ 5915-70)
HEX = {3: (5.5, None, 2.4), 4: (7, None, 3.2), 5: (8, None, 4.7), 6: (10, 4.0, 5.2), 8: (13, 5.3, 6.8),
       10: (17, 6.4, 8.4), 12: (19, 7.5, 10.8), 14: (22, 8.8, 12.8), 16: (24, 10.0, 14.8), 18: (27, 12.0, 16.4),
       20: (30, 12.5, 18.0), 22: (32, 14.0, 19.8), 24: (36, 15.0, 21.5), 27: (41, 17.0, 23.6), 30: (46, 18.7, 25.6),
       36: (55, 22.5, 31.0), 42: (65, 26.0, 34.0), 48: (75, 30.0, 38.0)}
# size: bore d1 (accuracy class A), outer d2, thickness (ГОСТ 11371-78, version 1)
WASHER = {3: (3.2, 7.0, 0.5), 4: (4.3, 9.0, 0.8), 5: (5.3, 10.0, 1.0), 6: (6.4, 12.0, 1.6), 8: (8.4, 16.0, 1.6),
          10: (10.5, 20.0, 2.0), 12: (13.0, 24.0, 2.5), 14: (15.0, 28.0, 2.5), 16: (17.0, 30.0, 3.0),
          18: (19.0, 34.0, 3.0), 20: (21.0, 37.0, 3.0), 22: (23.0, 39.0, 3.0), 24: (25.0, 44.0, 4.0),
          27: (28.0, 50.0, 4.0), 30: (31.0, 56.0, 4.0), 36: (37.0, 66.0, 5.0), 42: (43.0, 78.0, 7.0),
          48: (50.0, 92.0, 8.0)}
# size: bore d, section s = b of the normal (Н) spring washer, ГОСТ 6402-70 with changes 2, 3 (Стандартинформ
# 2006, meganorm.ru, two copies of table 1 agree in this column). The table gives no outer diameter: for the square
# section it is d + 2b. Types Л, Т, ОТ are not taken: in the copies their cells cannot be told apart reliably.
SPRING = {2: (2.1, 0.5), 2.5: (2.6, 0.6), 3: (3.1, 0.8), 3.5: (3.6, 1.0), 4: (4.1, 1.0), 5: (5.1, 1.2),
          6: (6.1, 1.4), 7: (7.2, 2.0), 8: (8.2, 2.0), 10: (10.2, 2.5), 12: (12.2, 3.0), 14: (14.2, 3.2),
          16: (16.3, 3.5), 18: (18.3, 4.0), 20: (20.5, 4.5), 22: (22.5, 5.0), 24: (24.5, 5.5), 27: (27.5, 6.0),
          30: (30.5, 6.5), 33: (33.5, 7.0), 36: (36.5, 8.0), 39: (39.5, 8.5), 42: (42.5, 9.0), 45: (45.5, 9.5),
          48: (48.5, 10.0)}
# Slotted hexagon nut, ГОСТ 5918-73 version 1, with changes 1–5 (meganorm.ru, two copies agree in these columns):
# size: across flats S, height h, height of the slot bottom f, slot width n; fine pitch. Its S follows ISO 4032
# (16, 18, 21, 34 for M10, M12, M14, M22 — not the 17, 19, 22, 32 of the plain nut above). Six slots, one on each
# face: three cuts through the axis. The crowned version 2 is not taken: the copies do not tell which sizes have 6
# crown slots and which 8; nor the cotter pin of each size, whose row lost its blanks.
SLOTTED = {4: (7, 5.0, 3.2, 1.2, None), 5: (8, 6.7, 4.7, 1.4, None), 6: (10, 7.7, 5.2, 2.0, None),
           8: (13, 9.8, 6.8, 2.5, 1), 10: (16, 12.4, 8.4, 2.8, 1.25), 12: (18, 15.8, 10.8, 3.5, 1.25),
           14: (21, 17.8, 12.8, 3.5, 1.5), 16: (24, 20.8, 14.8, 4.5, 1.5), 18: (27, 22.4, 16.4, 4.5, 1.5),
           20: (30, 24.0, 18.0, 4.5, 1.5), 22: (34, 27.8, 19.8, 5.5, 1.5), 24: (36, 29.5, 21.5, 5.5, 2),
           27: (41, 31.6, 23.6, 5.5, 2), 30: (46, 34.6, 25.6, 7.0, 2), 33: (50, 37.7, 28.7, 7.0, 2),
           36: (55, 40.0, 31.0, 7.0, 3), 39: (60, 42.4, 33.4, 7.0, 3), 42: (65, 46.0, 34.0, 9.0, 3),
           48: (75, 50.0, 38.0, 9.0, 3)}
# Spring washer types other than Н, from the scan of the official edition (ГОСТ 6402-70 with changes 2, 3, docs/
# standards/gost-6402-70.pdf): read from the page image and matched cell by cell with its text layer. Л: size → (b, s), a
# rectangular section b radially, s thick; Т and ОТ: square b = s. A dash in the table is a size the type lacks.
# Bracketed values (allowed until 1985, letter «у») are not taken.
SPRING_LIGHT = {2: (0.8, 0.5), 2.5: (0.8, 0.6), 3: (1.0, 0.8), 3.5: (1.0, 0.8), 4: (1.2, 0.8), 5: (1.2, 1.0),
                6: (1.6, 1.2), 7: (2.0, 1.6), 8: (2.0, 1.6), 10: (2.5, 2.0), 12: (3.5, 2.5), 14: (4.0, 3.0),
                16: (4.5, 3.2), 18: (5.0, 3.5), 20: (5.5, 4.0), 22: (6.0, 4.5), 24: (6.5, 4.8), 27: (7.0, 5.5),
                30: (8.0, 6.0), 33: (10.0, 6.0), 36: (10.0, 6.0), 39: (10.0, 6.0), 42: (12.0, 7.0), 45: (12.0, 7.0),
                48: (12.0, 7.0)}
SPRING_HEAVY = {2: 0.6, 2.5: 0.8, 3: 1.0, 4: 1.4, 5: 1.6, 6: 2.0, 8: 2.5, 10: 3.0, 12: 3.5, 14: 4.0, 16: 4.5,
                18: 5.0, 20: 5.5, 22: 6.0, 24: 7.0, 27: 8.0, 30: 9.0, 36: 10.0, 42: 12.0}
SPRING_EXTRA = {10: 3.5, 12: 4.0, 14: 4.5, 16: 5.0, 18: 5.5, 20: 6.0, 22: 7.0, 24: 8.0, 27: 9.0, 30: 10.0, 36: 12.0}
SPRING_SERIES = {"normal": ("", "нормальна (Н)"), "light": ("Л", "легка (Л)"), "heavy": ("Т", "важка (Т)"),
                 "extra_heavy": ("ОТ", "особливо важка (ОТ)")}


def spring(size, series: str = "normal"):
    """(bore d, radial width b, thickness s) of a spring washer, or None where the type has no such size."""
    table = {"normal": {k: (v, v) for k, (_, v) in SPRING.items()}, "light": SPRING_LIGHT,
             "heavy": {k: (v, v) for k, v in SPRING_HEAVY.items()},
             "extra_heavy": {k: (v, v) for k, v in SPRING_EXTRA.items()}}[series]
    if size not in table:
        return None
    return (SPRING[size][0], *table[size])


# Low slotted and castle hexagon nuts, ГОСТ 5919-73 with changes 1–5 (scan of the official edition, docs/standards/
# gost-5919-73.pdf, table 1): size → across flats S, height h, height of the slot bottom and of the crown base (f = m),
# slot width n, crown diameter D (version 2 only, from M12), number of slots, fine pitch. The table gives 6 slots
# up to M39 and 8 for M42, M48 (both versions); where 8 slots sit against the faces it does not say.
LOW = {6: (10, 6, 3.5, 2.0, None, 6, None), 8: (13, 7, 4.0, 2.5, None, 6, 1), 10: (16, 8, 5.0, 2.8, None, 6, 1.25),
       12: (18, 10, 6.0, 3.5, 16, 6, 1.25), 14: (21, 11, 7.0, 3.5, 19, 6, 1.5), 16: (24, 12, 7.0, 4.5, 22, 6, 1.5),
       18: (27, 13, 8.0, 4.5, 25, 6, 1.5), 20: (30, 13, 8.0, 4.5, 28, 6, 1.5), 22: (34, 15, 9.0, 5.5, 32, 6, 1.5),
       24: (36, 15, 9.0, 5.5, 34, 6, 2), 27: (41, 17, 11.0, 5.5, 38, 6, 2), 30: (46, 18, 11.0, 7.0, 42, 6, 2),
       33: (50, 20, 13.0, 7.0, 46, 6, 2), 36: (55, 20, 13.0, 7.0, 50, 6, 3), 39: (60, 22, 13.0, 7.0, 55, 6, 3),
       42: (65, 23, 14.0, 9.0, 58, 8, 3), 48: (75, 25, 16.0, 9.0, 65, 8, 3)}
# The cotter pin ГОСТ 397-79 the same table recommends for each size, (d0, l) for version 1 and version 2.
LOW_COTTER = {6: ((1.6, 16), None), 8: ((2, 20), None), 10: ((2.5, 25), None), 12: ((3.2, 32), (3.2, 25)),
              14: ((3.2, 32), (3.2, 25)), 16: ((4, 36), (4, 32)), 18: ((4, 40), (4, 36)), 20: ((4, 40), (4, 36)),
              22: ((5, 45), (5, 40)), 24: ((5, 45), (5, 40)), 27: ((5, 50), (5, 45)), 30: ((6.3, 63), (6.3, 50)),
              33: ((6.3, 63), (6.3, 50)), 36: ((6.3, 71), (6.3, 63)), 39: ((6.3, 71), (6.3, 63)),
              42: ((8, 80), (8, 71)), 48: ((8, 90), (8, 80))}
NUTS = ("nut", "slotted_nut", "low_slotted_nut", "castle_nut")


# The coursework sheet «Різьбові з'єднання» (КНГГ03.01, methodical guide of Л. П. І., 1990) gives its own tables for
# М16–М24, transcribed from the user's photo of the sample sheet: head height H, nut height Hг (the older edition of
# ГОСТ 5915: 13, not 14,8 for М16), thread length l0, radius r under the head and chamfer c; S and the washers
# equal the current tables. Its simplified joints use relations of d: head 0,7d, nut 0,8d, washer 0,15d thick and
# 2,2d wide, the hexagon's circumscribed circle 2d. Which basis a drawing takes is the user's choice (`proportions`).
COURSE = {16: (10, 13, 36, 1.2, 2.0), 18: (12, 15, 42, 1.6, 2.5), 20: (13, 16, 46, 2.2, 2.5), 22: (14, 18, 50, 2.2, 2.5),
          24: (15, 19, 54, 2.2, 3.0)}
PROPORTIONS = ("gost", "course", "relative")


def _course(size: int):
    if size not in COURSE:
        raise ValueError(f"Таблиці методички дають розміри лише для М16–М24, не для М{size}.")
    return COURSE[size]


def hex_dims(size: int, proportions: str = "gost"):
    """(S, head height k, nut height m) of a hexagon bolt and nut."""
    s, k, m = HEX[size]
    if proportions == "course":
        head, nut, *_ = _course(size)
        return s, head, nut
    if proportions == "relative":
        return round(2 * size * cos(radians(30)), 6), 0.7 * size, 0.8 * size
    return s, k, m


def washer_dims(size: int, proportions: str = "gost"):
    """(bore d1, outer d2, thickness) of a plain washer."""
    if proportions == "relative":
        return WASHER[size][0], 2.2 * size, 0.15 * size
    return WASHER[size]


def nut_height(kind: str, size: int, proportions: str = "gost") -> float:
    if kind == "nut":
        return hex_dims(size, proportions)[2]
    return {"nut": lambda: HEX[size][2], "slotted_nut": lambda: SLOTTED[size][1],
            "low_slotted_nut": lambda: LOW[size][1], "castle_nut": lambda: LOW[size][1]}[kind]()


def fine_pitch(kind: str, size: int):
    if kind == "slotted_nut":
        return SLOTTED.get(size, (None,) * 5)[4]
    if kind in ("low_slotted_nut", "castle_nut"):
        return LOW.get(size, (None,) * 7)[6]
    return FINE.get(size)


def recommended_cotter(kind: str, size: int):
    """(d0, l) of the cotter pin ГОСТ 5919-73 recommends for a low slotted (version 1) or castle (2) nut."""
    return LOW_COTTER[size][0 if kind == "low_slotted_nut" else 1]


# Slotted screws, scans of the official editions in docs/standards. ГОСТ 1491-80 (cheese head, with changes 1, 2):
# size → head diameter D, head height k; ГОСТ 17475-80 (countersunk 90°, with changes 1, 2): D, k max. Thread length
# b (the same row in both): size → (extended, normal). For both the table of lengths was read twice — the steps
# of table 2 and the rows of the table of masses (appendix 1) — and the two agree for every size.
CHEESE = {2: (3.8, 1.3), 3: (5.5, 2.0), 4: (7.0, 2.6), 5: (8.5, 3.3), 6: (10.0, 3.9), 8: (13.0, 5.0), 10: (16.0, 6.0),
          12: (18.0, 7.0), 14: (21.0, 8.0), 16: (24.0, 9.0), 18: (27.0, 10.0), 20: (30.0, 11.0)}
COUNTERSUNK = {2: (3.8, 1.2), 3: (5.6, 1.65), 4: (7.4, 2.2), 5: (9.2, 2.5), 6: (11.0, 3.0), 8: (14.5, 4.0),
               10: (18.0, 5.0), 12: (21.5, 6.0), 14: (25.0, 7.0), 16: (28.5, 8.0), 18: (32.5, 9.0), 20: (36.0, 10.0)}
SLOTTED_B = {2: (16, 10), 3: (19, 12), 4: (22, 14), 5: (25, 16), 6: (28, 18), 8: (34, 22), 10: (40, 26), 12: (46, 30),
             14: (52, 34), 16: (58, 38), 18: (64, 42), 20: (70, 46)}
SCREW_SERIES = (2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45,
                48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 110, 120)
CHEESE_RANGE = {2: (2.5, 20), 3: (3, 30), 4: (4, 40), 5: (6, 50), 6: (7, 60), 8: (12, 80), 10: (18, 100), 12: (18, 100),
                14: (25, 100), 16: (30, 100), 18: (35, 110), 20: (40, 120)}
# ГОСТ 17475 measures l over the head too, and its series has no 2,5.
COUNTERSUNK_RANGE = {2: (3, 20), 3: (3.5, 30), 4: (5, 40), 5: (6, 50), 6: (8, 60), 8: (10, 80), 10: (12, 100),
                     12: (16, 100), 14: (25, 100), 16: (30, 100), 18: (35, 110), 20: (40, 120)}
# Straight slots, ГОСТ 24669-81 (Стандартинформ 2006, docs/standards/gost-24669-81.pdf): size → width b (nominal),
# depth h (min, max) in a cheese head and in a countersunk head. The slot is cut to the middle of h; the nominal
# widths match their limits (min = nominal + 0,06…0,07) in every column.
SLOT = {2: (0.50, (0.60, 0.85), (0.40, 0.60)), 3: (0.80, (0.90, 1.30), (0.60, 0.85)),
        4: (1.00, (1.20, 1.60), (0.80, 1.10)), 5: (1.20, (1.50, 2.00), (1.00, 1.35)),
        6: (1.60, (1.80, 2.30), (1.20, 1.60)), 8: (2.00, (2.30, 2.80), (1.60, 2.10)),
        10: (2.50, (2.70, 3.20), (2.00, 2.60)), 12: (3.00, (3.20, 3.80), (2.40, 3.00)),
        14: (3.00, (3.60, 4.20), (2.80, 3.50)), 16: (4.00, (4.00, 4.60), (3.20, 4.00)),
        18: (4.00, (4.50, 5.10), (3.60, 4.50)), 20: (5.00, (5.00, 5.60), (4.00, 5.00))}
RODS = ("bolt", "screw", "stud", "cheese_screw", "countersunk_screw")
SLOTTED_SCREWS = ("cheese_screw", "countersunk_screw")


def slot(kind: str, size: int):
    """(width, depth) of the straight slot: the depth is the middle of the standard's limits."""
    width, cheese, countersunk = SLOT[size]
    low, high = cheese if kind == "cheese_screw" else countersunk
    return width, (low + high) / 2


# ГОСТ 10549-80 (docs/standards), table 1, chamfer z of an external metric thread «for all other cases», by the
# pitch, and table 2, the undercut a (normal; reduced where the normal column is blank) of a blind internal thread.
# The text layer of the scan is garbled here; the cells were read from the page image, merged cells by their rules.
CHAMFER_Z = ((0.3, 0.2), (0.45, 0.3), (0.7, 0.5), (1.0, 1.0), (1.75, 1.6), (2.0, 2.0), (3.0, 2.5), (4.5, 3.0),
             (6.0, 4.0))
UNDERCUT_A = {0.6: 3.5, 0.7: 3.5, 0.75: 4.0, 0.8: 4.0, 1: 5.0, 1.25: 5.0, 1.5: 6.0, 1.75: 7.0, 2: 8.0, 2.5: 10.0,
              3: 9.0, 3.5: 10.5, 4: 12.5, 4.5: 14.0, 5: 16.0}
# ГОСТ 24670-81: R min under the head of bolts and screws (not countersunk ones), by d.
HEAD_RADIUS = ((3.5, 0.1), (5, 0.2), (7, 0.25), (10, 0.4), (18, 0.6), (22, 0.8), (39, 1.0), (42, 1.2), (48, 1.6))
# ГОСТ 11284-75: through holes for fasteners, rows 1–3 (H12, H13, H14); the text layer agrees with the image.
CLEARANCE = {2: (2.2, 2.4, 2.6), 2.5: (2.7, 2.9, 3.1), 3: (3.2, 3.4, 3.6), 3.5: (3.7, 3.9, 4.2), 4: (4.3, 4.5, 4.8),
             5: (5.3, 5.5, 5.8), 6: (6.4, 6.6, 7.0), 7: (7.4, 7.6, 8.0), 8: (8.4, 9.0, 10.0), 10: (10.5, 11.0, 12.0),
             12: (13.0, 14.0, 15.0), 14: (15.0, 16.0, 17.0), 16: (17.0, 18.0, 19.0), 18: (19.0, 20.0, 21.0),
             20: (21.0, 22.0, 24.0), 22: (23.0, 24.0, 26.0), 24: (25.0, 26.0, 28.0), 27: (28.0, 30.0, 32.0),
             30: (31.0, 33.0, 35.0), 33: (34.0, 36.0, 38.0), 36: (37.0, 39.0, 42.0), 39: (40.0, 42.0, 45.0),
             42: (43.0, 45.0, 48.0), 45: (46.0, 48.0, 52.0), 48: (50.0, 52.0, 56.0)}


def chamfer_size(size: int, pitch: float | None = None, proportions: str = "gost") -> float:
    """z of the 45° chamfer at a threaded rod's end, ГОСТ 10549-80 by the pitch (c of the guide on request)."""
    if proportions == "course":
        return _course(size)[4]
    p = pitch or COARSE[size]
    return next(z for limit, z in CHAMFER_Z if p <= limit + 1e-9)


def head_radius(size: int) -> float:
    return next(r for limit, r in HEAD_RADIUS if size <= limit + 1e-9)


def clearance(size: int, row: int = 2) -> float:
    if size not in CLEARANCE:
        raise ValueError(f"Отвору під М{size} у ГОСТ 11284-75 у рушії немає.")
    return CLEARANCE[size][row - 1]


def undercut(size: int, pitch: float | None = None) -> float:
    return UNDERCUT_A[pitch or COARSE[size]]


# size: head diameter D, head height k, socket across flats S, socket depth t (ГОСТ 11738-84)
SCREW = {3: (5.5, 3, 2.5, 1.3), 4: (7, 4, 3, 2), 5: (8.5, 5, 4, 2.5), 6: (10, 6, 5, 3), 8: (13, 8, 6, 4),
         10: (16, 10, 8, 5), 12: (18, 12, 10, 6), 14: (21, 14, 12, 7), 16: (24, 16, 14, 8), 18: (27, 18, 14, 9),
         20: (30, 20, 17, 10), 22: (33, 22, 17, 11), 24: (36, 24, 19, 12), 27: (40, 27, 19, 13.5),
         30: (45, 30, 22, 15.5), 33: (50, 33, 24, 17.5), 36: (54, 36, 27, 19)}
STUD = (3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 27, 30, 36, 42, 48)
# The screwed end b1 by the material it goes into: ГОСТ 22032 (1d, steel), 22036 (1,6d), 22038 (2d), 22040 (2,5d,
# light alloys), 22034 (1,25d, cast iron). All five share one table of lengths l and nut-end threads b.
STUD_STANDARD = {1: "ГОСТ 22032-76", 1.25: "ГОСТ 22034-76", 1.6: "ГОСТ 22036-76", 2: "ГОСТ 22038-76",
                 2.5: "ГОСТ 22040-76"}
SCREWED = {
    # ГОСТ 22034-76 (reissue 1983, docs/standards): read from the page image and matched with its text layer; its
    # table 2 of lengths and nut-end threads is the one the other stud standards share.
    1.25: {3: 4, 4: 5, 5: 6.5, 6: 7.5, 8: 10, 10: 12, 12: 15, 14: 18, 16: 20, 18: 22, 20: 25, 22: 28, 24: 30, 27: 35,
           30: 38, 36: 45, 42: 52, 48: 60},
    1.6: {3: 5, 4: 6.5, 5: 8, 6: 10, 8: 14, 10: 16, 12: 20, 14: 22, 16: 25, 18: 28, 20: 32, 22: 35, 24: 38, 27: 42,
          30: 48, 36: 56, 42: 68, 48: 76},
    2: {3: 6, 4: 8, 5: 10, 6: 12, 8: 16, 10: 20, 12: 24, 14: 28, 16: 32, 18: 36, 20: 40, 22: 44, 24: 48, 27: 54,
        30: 60, 36: 72, 42: 84, 48: 95},
    2.5: {3: 7.5, 4: 10, 5: 12, 6: 16, 8: 20, 10: 25, 12: 30, 14: 35, 16: 40, 18: 45, 20: 50, 22: 55, 24: 60,
          27: 68, 30: 75, 36: 88, 42: 105, 48: 120},
}


def screwed_end(size: int, screwed: float = 1) -> float:
    """b1: the length of a stud's end screwed into the part."""
    return size if screwed == 1 else SCREWED[screwed][size]
# Lengths l each standard lists for each size.
LENGTHS = {
    "bolt": {
             6: (8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90),
             8: (8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100),
             10: (10, 12, 14, 16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200),
             12: (14, 16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260),
             14: (16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             16: (18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             18: (20, 22, 25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             20: (25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             22: (28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             24: (32, 35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             27: (35, 38, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             30: (40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             36: (50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             42: (55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             48: (70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300)},
    "stud": {
             3: (10, 12, 14, 16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160),
             4: (14, 16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160),
             5: (16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160),
             6: (16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160),
             8: (16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200),
             10: (16, 18, 20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200),
             12: (25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220),
             14: (25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220),
             16: (35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220),
             18: (35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220),
             20: (40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240),
             22: (45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240),
             24: (45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240),
             27: (55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260),
             30: (60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260),
             36: (70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             42: (80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300),
             48: (80, 85, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300)},
    "screw": {3: (5, 6, 8, 10, 12, 14, 16, 20, 25, 30), 4: (6, 8, 10, 12, 14, 16, 20, 25, 30, 35, 40),
              5: (8, 10, 12, 14, 16, 20, 25, 30, 35, 40, 45, 50),
              6: (10, 12, 14, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60),
              8: (12, 14, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80),
              10: (14, 16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100),
              12: (20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130),
              14: (25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140),
              16: (25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160),
              18: (30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160),
              20: (30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200),
              22: (35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200),
              24: (35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200),
              27: (40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200),
              30: (45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200),
              33: (50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200),
              36: (55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200)},
}
# The longest bolt or stud threaded over its whole shank (marked × in the tables of lengths).
FULL = {
    "bolt": {6: 20, 8: 25, 10: 30, 12: 32, 14: 38, 16: 40, 18: 45, 20: 50, 22: 55, 24: 60, 27: 65, 30: 70, 36: 85, 42: 100, 48: 110},
    "stud": {3: 14, 4: 16, 5: 18, 6: 22, 8: 25, 10: 32, 12: 35, 14: 42, 16: 45, 18: 50, 20: 55, 22: 60, 24: 65, 27: 70, 30: 80, 36: 90, 42: 105, 48: 120},
}
# Fine pitch of bolts, studs and nuts (ГОСТ 7798-70, ГОСТ 22032-76, ГОСТ 5915-70 — the same row in all three);
# ГОСТ 11738-84 lists screws with the coarse pitch only.
FINE = {8: 1, 10: 1.25, 12: 1.25, 14: 1.5, 16: 1.5, 18: 1.5, 20: 1.5, 22: 1.5, 24: 2, 27: 2, 30: 2, 36: 3, 42: 3,
        48: 3}
LENGTHS["cheese_screw"] = {d: tuple(l for l in SCREW_SERIES if lo <= l <= hi) for d, (lo, hi) in CHEESE_RANGE.items()}
LENGTHS["countersunk_screw"] = {d: tuple(l for l in SCREW_SERIES if lo <= l <= hi and l != 2.5)
                                for d, (lo, hi) in COUNTERSUNK_RANGE.items()}
STANDARD = {"bolt": "ГОСТ 7798-70", "screw": "ГОСТ 11738-84", "stud": "ГОСТ 22032-76",
            "nut": "ГОСТ 5915-70", "washer": "ГОСТ 11371-78", "spring_washer": "ГОСТ 6402-70", "slotted_nut": "ГОСТ 5918-73",
            "low_slotted_nut": "ГОСТ 5919-73", "castle_nut": "ГОСТ 5919-73", "cheese_screw": "ГОСТ 1491-80",
            "countersunk_screw": "ГОСТ 17475-80"}
# ГОСТ 5918 M42 and M48 are left out: its copies do not give their number of slots, and ГОСТ 5919 has 8 there, not
# the six one per face the model cuts.
SIZES = {"bolt": tuple(k for k, (_, head, _) in HEX.items() if head is not None), "nut": tuple(HEX),
         "washer": tuple(WASHER), "screw": tuple(SCREW), "stud": STUD,
         "spring_washer": tuple(d for d in SPRING if d == int(d)), "slotted_nut": tuple(d for d in SLOTTED if d < 42),
         "low_slotted_nut": tuple(LOW), "castle_nut": tuple(d for d, row in LOW.items() if row[4] is not None),
         "cheese_screw": tuple(CHEESE), "countersunk_screw": tuple(COUNTERSUNK)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(kind: str, size: int, length: float | None, pitch: float | None = None, series: str = "normal"):
    if pitch is not None:
        require(kind not in ("washer", "spring_washer"), "Шайба не має різьби: крок для неї не задають.")
        require(kind != "screw", "ГОСТ 11738-84 дає гвинти лише з великим кроком.")
        fine = fine_pitch(kind, size)
        require(pitch == COARSE.get(size) or pitch == fine,
                (f"Кроку {pitch:g} для М{size} у {STANDARD[kind]} немає: великий {COARSE.get(size, '—')}"
                 + (f", дрібний {fine:g}" if fine else "")).replace(".", ",") + " мм.")
    require(series == "normal" or kind == "spring_washer", "Тип series задають лише для пружинної шайби.")
    sizes = SIZES[kind]
    require(size in sizes, f"Розміру М{size} у {STANDARD[kind]} у рушії немає; є: "
            + ", ".join(f"М{d}" for d in sizes) + ".")
    if kind == "spring_washer":
        has = [d for d in sizes if spring(d, series) is not None]
        require(spring(size, series) is not None, f"Пружинної шайби {size} типу {SPRING_SERIES[series][1]} у ГОСТ "
                f"6402-70 немає; цей тип має: " + ", ".join(map(str, has)) + ".")
    if kind in RODS:
        require(length is not None, "Для болта, гвинта чи шпильки задайте довжину length, мм.")
        series = LENGTHS[kind][size]
        require(any(abs(length - value) < 1e-9 for value in series),
                f"Довжини {length:g} мм для М{size} у {STANDARD[kind]} немає: "
                + ", ".join(f"{v:g}" for v in series).replace(".", ",") + " мм.")
    else:
        require(length is None, "Довжину задають лише для болта, гвинта чи шпильки.")


def designation(kind: str, size: int, length: float | None, pitch: float | None = None, screwed: float = 1,
                series: str = "normal", extended: bool = False) -> str:
    """The simplified designation of coursework: the fine pitch is written after the diameter, the coarse one is
    not (М12×1,25×60). A slotted screw with the extended thread names its b after the length, as ГОСТ 1491 and
    17475 do (Гвинт М8×50-34 …)."""
    names = {"bolt": "Болт", "screw": "Гвинт", "stud": "Шпилька", "nut": "Гайка", "washer": "Шайба",
             "cheese_screw": "Гвинт", "countersunk_screw": "Гвинт"}
    if kind in SLOTTED_SCREWS:
        thread = f"М{size}" + (f"×{pitch:g}".replace(".", ",") if pitch is not None and pitch != COARSE[size] else "")
        return (f"Гвинт {thread}×{length:g}".replace(".", ",") + (f"-{SLOTTED_B[size][0]}" if extended else "")
                + f" {STANDARD[kind]}")
    thread = f"М{size}" + (f"×{pitch:g}".replace(".", ",") if pitch is not None and pitch != COARSE[size] else "")
    if kind == "washer":
        return f"Шайба {size} {STANDARD[kind]}"
    if kind == "spring_washer":
        # The type's letter after the size (none for Н); steel 65Г, the material of the standard's first choice.
        return f"Шайба {size}{SPRING_SERIES[series][0]} 65Г {STANDARD[kind]}"
    if kind == "castle_nut":
        # Version 2 of ГОСТ 5919: its number before the thread (Гайка 2М12×1,25 …).
        return f"Гайка 2{thread} {STANDARD[kind]}"
    if kind in NUTS:
        return f"Гайка {thread} {STANDARD[kind]}"
    standard = STUD_STANDARD[screwed] if kind == "stud" else STANDARD[kind]
    return f"{names[kind]} {thread}×{length:g} {standard}"


def head_depth(kind: str, size: int) -> float:
    """The part of a countersunk screw's length l that is head: the 90° cone from D down to d. k of ГОСТ 17475 is a
    maximum and is not reached by D and the angle alone, so the head is drawn without a cylindrical band."""
    return (COUNTERSUNK[size][0] - size) / 2 if kind == "countersunk_screw" else 0.0


def thread_length(kind: str, size: int, length: float, extended: bool = False, proportions: str = "gost") -> float:
    if proportions == "course" and kind == "bolt":
        return min(_course(size)[2], length)
    if proportions == "course" and kind == "stud":
        return length - 0.5 * size  # the guide's l0 = L − 0,5d at the nut end
    if kind in SLOTTED_SCREWS:
        # ГОСТ 1491, 17475: a shank shorter than b (with the run-out) is threaded all along.
        return min(SLOTTED_B[size][0 if extended else 1], length - head_depth(kind, size))
    return _thread_length(kind, size, length)


def _thread_length(kind: str, size: int, length: float) -> float:
    """Threaded length b of the tables of lengths: 2d + 6 up to 125 mm, 2d + 12 up to 200, 2d + 25 beyond (bolts
    and the nut end of studs), 2d + 12 for screws; the whole shank where the table marks it ×.

    Two cells of the copies contradict this rule and are taken by it: a bolt M14 over 200 mm (57, not 53) and a
    stud M36×150 (81, not 84); every other cell of both tables follows it. For screws the table gives no limit of
    full thread, so b is cut to the length only when the screw is shorter than b."""
    if kind == "screw":
        return min(2 * size + 12, length)
    if length <= FULL[kind][size]:
        return length
    return 2 * size + (6 if length <= 125 else 12 if length <= 200 else 25)


def minor(size: int, pitch: float | None = None) -> float:
    return size - 1.0825 * (pitch or COARSE[size])


def hexagon(across_flats: float):
    """Corners of a regular hexagon with the given width across flats, a flat facing ±y."""
    corner = across_flats / 2 / cos(radians(30))
    return [(corner * cos(radians(60 * i)), corner * sin(radians(60 * i))) for i in range(6)]


def _slots(cq, body, x, y, level, depth, across, width, count):
    """Cut `count` slots of `width` from `level` up through `depth`: six run across the faces (hexagon() has a flat
    facing ±y, so its faces face 30° + 60°k), eight every 45° from the x axis."""
    angles = (30, 90, 150) if count == 6 else (0, 45, 90, 135)
    for angle in angles:
        cut = (cq.Workplane("XY", origin=(x, y, level)).transformed(rotate=(0, 0, angle))
               .rect(across * 2, width).extrude(depth))
        body = body.cut(cut)
    return body


HEX_CHAMFER = 0.95  # the chamfer circle of a hexagon, × S: coursework relation, the standards give only d_w min


def _fillet_under_head(cq, body, x, y, z, size, proportions="gost"):
    """ГОСТ 24670-81: the radius R (min) where the shank meets the head's bearing face at `z`."""
    # The edge is the circle ⌀d on the bearing face (a selector by nearest centre would pick a hexagon side).
    edges = [e for e in body.Edges() if e.geomType() == "CIRCLE" and abs(e.radius() - size / 2) < 1e-6
             and abs(e.Center().z - z) < 1e-6 and abs(e.Center().x - x) < 1e-6 and abs(e.Center().y - y) < 1e-6]
    if len(edges) != 1:
        raise ValueError(f"М{size}: не знайдено ребра між стрижнем і головкою для радіуса ГОСТ 24670.")
    return body.fillet(_course(size)[3] if proportions == "course" else head_radius(size), edges)


def _rod_chamfer(cq, body, x, y, end, outward, size, pitch=None, proportions="gost"):
    """The 45° chamfer z (ГОСТ 10549, or c of the guide) at a rod's end face `end`, `outward` leaving the rod."""
    c, r = chamfer_size(size, pitch, proportions), size / 2
    start = cq.Vector(x, y, end - outward * c)
    direction = cq.Vector(0, 0, outward)
    ring = cq.Solid.makeCylinder(size, c + 1, start, direction).cut(cq.Solid.makeCone(r, r - c, c, start, direction))
    return body.cut(ring)


def _hex_chamfer(cq, body, x, y, face, outward, across):
    """The 30° chamfer of a hexagon's face: the cone from the circle ⌀0,95S on the face, cutting the corners
    (on the views its traces are the arcs of ГОСТ 7798 and 5915)."""
    corner = across / 2 / cos(radians(30))
    radius = HEX_CHAMFER * across / 2
    depth = (corner - radius) * tan(radians(30)) + 0.5
    start = cq.Vector(x, y, face - outward * depth)
    direction = cq.Vector(0, 0, outward)
    keep = cq.Solid.makeCone(radius + depth / tan(radians(30)), radius, depth, start, direction)
    ring = cq.Solid.makeCylinder(across, depth + 1, start, direction).cut(keep)
    return body.cut(ring)


def solid(cq, kind: str, size: int, length: float | None, base, up: bool, pitch: float | None = None, screwed: float = 1,
          series: str = "normal", chamfered: bool = False, slot_cut: bool = True, proportions: str = "gost"):
    """The fastener as a solid, its bearing face on `base`, extending along +z (up) or −z. `chamfered` draws the
    constructive form: the chamfer z × 45° of ГОСТ 10549 at the rods' ends, the radius under the head of ГОСТ 24670,
    and 30° on the hexagons from ⌀0,95S (bolt head away from the shank, both faces of a nut) — that last one a
    relation of coursework drawings. Without `slot_cut` a slotted head is left whole: on an assembly ГОСТ 2.315
    draws its slot as one line (see slot_marks). `proportions` takes the hexagons, washers, thread length, chamfer
    and radius from the current tables (gost), the guide's tables (course) or its relations of d (relative)."""
    body = _body(cq, kind, size, length, base, up, pitch, screwed, series, slot_cut, proportions)
    if not chamfered:
        return body
    x, y, z = base
    sign = 1 if up else -1
    if kind in RODS:
        body = _rod_chamfer(cq, body, x, y, z + sign * length, sign, size, pitch, proportions)
        if kind == "stud":
            body = _rod_chamfer(cq, body, x, y, z - sign * screwed_end(size, screwed), -sign, size, pitch, proportions)
    if kind in ("bolt", "screw", "cheese_screw"):
        body = _fillet_under_head(cq, body, x, y, z, size, proportions)
    if kind == "bolt":
        s, k, _ = hex_dims(size, proportions)
        body = _hex_chamfer(cq, body, x, y, z - sign * k, -sign, s)
    if kind == "nut":
        s, _, m = hex_dims(size, proportions)
        for face, outward in ((z, -sign), (z + sign * m, sign)):
            body = _hex_chamfer(cq, body, x, y, face, outward, s)
    return body


def slot_marks(kind: str, size: int, base, up: bool):
    """ГОСТ 2.315-68 п. 7: a slot drawn as one solid line — along the axis on a view across it, at 45° to the frame
    on the view along it. Returns (line on the side view, line on the end view) in the item's own frame (axis z),
    and the direction the head faces."""
    x, y, z = base
    sign = 1 if up else -1
    width, depth = slot(kind, size)
    if kind == "cheese_screw":
        diameter, height = CHEESE[size]
        top = z - sign * height
    else:
        diameter, _ = COUNTERSUNK[size]
        top = z
    reach = diameter / 2 * cos(radians(45))
    return (((x, y, top), (x, y, top + sign * depth)),
            ((x - reach, y - reach, top), (x + reach, y + reach, top)), -sign)


def _body(cq, kind, size, length, base, up, pitch, screwed, series, slot_cut=True, proportions="gost"):
    x, y, z = base
    sign = 1 if up else -1
    if kind == "cheese_screw":
        diameter, height = CHEESE[size]
        width, depth = slot(kind, size)
        head_start = z - height if up else z
        head = cq.Workplane("XY", origin=(x, y, head_start)).circle(diameter / 2).extrude(height)
        top = head_start if up else head_start + height  # the face away from the shank
        # Cut, the slot runs along y: the front view shows its true width (a drawing of the screw alone).
        if slot_cut:
            head = head.cut(cq.Workplane("XY", origin=(x, y, top if up else top - depth))
                            .rect(width, diameter * 2).extrude(depth))
        shank = cq.Workplane("XY", origin=(x, y, z if up else z - length)).circle(size / 2).extrude(length)
        return head.union(shank).val()
    if kind == "countersunk_screw":
        # `base` is the head's flat top, flush with the part; the 90° cone narrows from D to d along +z (up).
        diameter, _ = COUNTERSUNK[size]
        width, depth = slot(kind, size)
        cone_height = head_depth(kind, size)
        head = cq.Solid.makeCone(diameter / 2, size / 2, cone_height, cq.Vector(x, y, z), cq.Vector(0, 0, sign))
        shank = cq.Solid.makeCylinder(size / 2, length - cone_height, cq.Vector(x, y, z + sign * cone_height),
                                      cq.Vector(0, 0, sign))
        body = head.fuse(shank)
        if slot_cut:
            body = body.cut(cq.Workplane("XY", origin=(x, y, z if up else z - depth))
                            .rect(width, diameter * 2).extrude(depth).val())
        return body.clean()
    if kind == "spring_washer":
        # Drawn pressed flat under the nut, as on an assembly drawing; the split and the free height (≥ 1,65 s)
        # are not modelled.
        bore, width, section = spring(size, series)
        ring = cq.Workplane("XY", origin=(x, y, z if up else z - section)).circle(bore / 2 + width).circle(bore / 2)
        return ring.extrude(section).val()
    if kind in ("low_slotted_nut", "castle_nut"):
        across, height, bottom, width, crown, count, _ = LOW[size]
        start = z if up else z - height
        if kind == "castle_nut":
            # Version 2: the hexagon up to m, the round crown ⌀D above it, slotted down to its base.
            prism = cq.Workplane("XY", origin=(x, y, z if up else z - bottom)).polyline(hexagon(across)).close()
            ring = cq.Workplane("XY", origin=(x, y, z + bottom if up else z - height)).circle(crown / 2)
            body = prism.extrude(bottom).union(ring.extrude(height - bottom))
        else:
            body = cq.Workplane("XY", origin=(x, y, start)).polyline(hexagon(across)).close().extrude(height)
        body = body.cut(cq.Workplane("XY", origin=(x, y, start - 1)).circle(minor(size, pitch) / 2).extrude(height + 2))
        level = z + bottom if up else z - height - 1
        return _slots(cq, body, x, y, level, height - bottom + 1, across, width, count).val()
    if kind == "washer":
        d1, d2, thickness = washer_dims(size, proportions)
        ring = cq.Workplane("XY", origin=(x, y, z if up else z - thickness)).circle(d2 / 2).circle(d1 / 2).extrude(thickness)
        return ring.val()
    if kind == "slotted_nut":
        across, height, bottom, width, _ = SLOTTED[size]
        start = z if up else z - height
        body = cq.Workplane("XY", origin=(x, y, start)).polyline(hexagon(across)).close().extrude(height)
        hole = cq.Workplane("XY", origin=(x, y, start - 1)).circle(minor(size, pitch) / 2).extrude(height + 2)
        body = body.cut(hole)
        # The slots open at the face away from the bearing face, down to f above it.
        level = z + bottom if up else z - height - 1
        return _slots(cq, body, x, y, level, height - bottom + 1, across, width, 6).val()
    if kind == "nut":
        s, _, m = hex_dims(size, proportions)
        start = z if up else z - m
        body = cq.Workplane("XY", origin=(x, y, start)).polyline(hexagon(s)).close().extrude(m)
        # The bore is the minor diameter: the thread is drawn on it by convention.
        hole = cq.Workplane("XY", origin=(x, y, start - 1)).circle(minor(size, pitch) / 2).extrude(m + 2)
        return body.cut(hole).val()
    shank_start = z if up else z - length
    if kind == "stud":
        # The screwed end b1 goes into the part below `base`; the rest stands above.
        start = z - screwed_end(size, screwed) if up else z - length
        return cq.Workplane("XY", origin=(x, y, start)).circle(size / 2).extrude(length + screwed_end(size, screwed)).val()
    if kind == "screw":
        dk, kk, socket, depth = SCREW[size]
        head_start = z - kk if up else z
        head = cq.Workplane("XY", origin=(x, y, head_start)).circle(dk / 2).extrude(kk)
        face = head_start if up else head_start + kk - depth
        recess = cq.Workplane("XY", origin=(x, y, face)).polyline(hexagon(socket)).close().extrude(depth)
        shank = cq.Workplane("XY", origin=(x, y, shank_start)).circle(size / 2).extrude(length)
        return head.cut(recess).union(shank).val()
    s, k, _ = hex_dims(size, proportions)
    head_start = z - k if up else z
    head = cq.Workplane("XY", origin=(x, y, head_start)).polyline(hexagon(s)).close().extrude(k)
    shank = cq.Workplane("XY", origin=(x, y, shank_start)).circle(size / 2).extrude(length)
    return head.union(shank).val()


def core(cq, kind: str, size: int, length: float, base, up: bool, pitch: float | None = None, screwed: float = 1):
    """The fastener with its threaded shank at the minor diameter: what may not overlap other parts."""
    x, y, z = base
    inner = minor(size, pitch) / 2
    if kind == "stud":
        start = z - screwed_end(size, screwed) if up else z - length
        return cq.Workplane("XY", origin=(x, y, start)).circle(inner).extrude(length + screwed_end(size, screwed)).val()
    full = solid(cq, kind, size, length, base, up, pitch, screwed)
    shank_start = z if up else z - length
    shank = cq.Workplane("XY", origin=(x, y, shank_start)).circle(size / 2).extrude(length).val()
    thin = cq.Workplane("XY", origin=(x, y, shank_start)).circle(inner).extrude(length).val()
    return full.cut(shank).fuse(thin)


def thread_marks(kind: str, size: int, length: float | None, base, up: bool, pitch: float | None = None, screwed: float = 1,
                 simplified: bool = False, extended: bool = False, proportions: str = "gost"):
    """The conventional thread (ГОСТ 2.311) on a side view: thin minor-diameter lines over each threaded
    length and a solid end line across the major diameter. 3D segments, axis along z.

    Simplified (ГОСТ 2.315-68, assembly drawings): the thread runs over the whole shank, so there is no end line —
    a stud's two threads and its plain middle become one span."""
    x, y, z = base
    sign = 1.0 if up else -1.0
    half, inner = size / 2, minor(size, pitch) / 2
    if kind in (*NUTS, "washer", "spring_washer"):
        return [], []
    tip = z + sign * length
    if simplified:
        bottom = (z - sign * screwed_end(size, screwed) if kind == "stud" else z + sign * head_depth(kind, size))
        return [((x + side * inner, y, tip), (x + side * inner, y, bottom)) for side in (-1, 1)], []
    spans = [(tip, tip - sign * thread_length(kind, size, length, extended, proportions))]
    if kind == "stud":
        spans = [(tip, tip - sign * thread_length(kind, size, length, proportions=proportions)),
                 (z - sign * screwed_end(size, screwed), z)]
    thin, ends = [], []
    for start, stop in spans:
        for side in (-1, 1):
            thin.append(((x + side * inner, y, start), (x + side * inner, y, stop)))
        ends.append(((x - half, y, stop), (x + half, y, stop)))
    return thin, ends
