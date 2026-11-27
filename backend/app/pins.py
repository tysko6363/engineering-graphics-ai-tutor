"""Cotter pins (ГОСТ 397-79) and unhardened cylindrical pins (ГОСТ 3128-70) from the scans of the official
editions in docs/standards (gost-397-79.pdf, gost-3128-70.pdf), read from the page images.

ГОСТ 397 has no text layer; its table 1 matches ISO 1234 cell for cell where the two overlap, and every cotter pin
that ГОСТ 5919-73 recommends for its nuts lies in the table of lengths. The lengths of each size are the rows of
table 2 (masses) that have a value for it; they run without gaps.

ГОСТ 3128: the lengths are the rows of the table of masses, and each column's masses were checked against
ρπd²l/4, which fixes the rows. Sizes 1,5 (1,6) and 30 (32) share a column whose masses are those of 1,6 and 32
with starred cells «only for 1,6 and 32», so which lengths the unbracketed sizes have cannot be told: both are
left out. The end chamfers c ≈ and a ≈ (and R ≈ d of version 1) are approximate in the standard and not modelled.
"""
from .fasteners import require

COTTER_STANDARD = "ГОСТ 397-79"
PIN_STANDARD = "ГОСТ 3128-70"
# d0 (the hole) → d max (both legs pressed), eye length l1 ≈, eye width D max
COTTER = {0.6: (0.5, 2.0, 1.0), 0.8: (0.7, 2.4, 1.4), 1.0: (0.9, 3.0, 1.8), 1.2: (1.0, 3.0, 2.0), 1.6: (1.4, 3.2, 2.8),
          2.0: (1.8, 4.0, 3.6), 2.5: (2.3, 5.0, 4.6), 3.2: (2.9, 6.4, 5.8), 4.0: (3.7, 8.0, 7.4), 5.0: (4.6, 10.0, 9.2),
          6.3: (5.9, 12.6, 11.8), 8.0: (7.5, 16.0, 15.0), 10.0: (9.5, 20.0, 19.0), 13.0: (12.4, 26.0, 24.8),
          16.0: (15.4, 32.0, 30.8), 20.0: (19.3, 40.0, 38.6)}
COTTER_SERIES = (4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 100, 112, 125,
                 140, 160, 180, 200, 224, 250, 280)
COTTER_RANGE = {0.6: (4, 12), 0.8: (5, 16), 1.0: (6, 20), 1.2: (8, 25), 1.6: (8, 32), 2.0: (10, 40), 2.5: (12, 50),
                3.2: (14, 63), 4.0: (16, 80), 5.0: (20, 100), 6.3: (20, 125), 8.0: (40, 160), 10.0: (45, 200),
                13.0: (71, 250), 16.0: (112, 280), 20.0: (160, 280)}
PIN_SERIES = (2, 2.5, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25, 26, 28, 30, 32, 35, 36, 40, 45, 50, 55, 60, 65,
              70, 75, 80, 85, 90, 95, 100, 110, 120, 140, 160, 180, 200, 220, 250, 280)
PIN_RANGE = {0.6: (2, 8), 0.8: (2, 14), 1.0: (2.5, 16), 1.2: (2.5, 25), 2.0: (4, 40), 2.5: (5, 50), 3.0: (6, 60),
             4.0: (8, 80), 5.0: (10, 100), 6.0: (12, 120), 8.0: (16, 160), 10.0: (18, 160), 12.0: (22, 160),
             16.0: (26, 280), 20.0: (35, 280), 25.0: (50, 280), 40.0: (80, 280), 50.0: (100, 280)}


def _number(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def lengths(kind: str, size: float):
    series, (low, high) = (COTTER_SERIES, COTTER_RANGE[size]) if kind == "cotter" else (PIN_SERIES, PIN_RANGE[size])
    return tuple(l for l in series if low <= l <= high)


def check(kind: str, size: float, length: float, execution: int = 1):
    table, standard, what = ((COTTER, COTTER_STANDARD, "умовного діаметра шплінта d0") if kind == "cotter"
                             else (PIN_RANGE, PIN_STANDARD, "діаметра штифта d"))
    require(size in table, f"{what.capitalize()} {_number(size)} у {standard} у рушії немає; є: "
            + ", ".join(map(_number, table)) + " мм." + ("" if kind == "cotter" else
            " 1,5 (1,6) і 30 (32) не взято: їхня колонка мас у стандарті суперечлива."))
    series = lengths(kind, size)
    require(any(abs(length - l) < 1e-9 for l in series), f"Довжини {_number(length)} мм для {_number(size)} у "
            f"{standard} немає: " + ", ".join(map(_number, series)) + " мм.")
    require(kind == "pin" or execution == 1, "Виконання задають лише для штифта ГОСТ 3128-70 (1, 2, 3).")


def designation(kind: str, size: float, length: float, execution: int = 1) -> str:
    """Шплінт 5×28 ГОСТ 397-79; Штифт 10×60 ГОСТ 3128-70, version 2 or 3 numbered in front (Штифт 2.10×60)."""
    if kind == "cotter":
        return f"Шплінт {_number(size)}×{_number(length)} {COTTER_STANDARD}"
    prefix = "" if execution == 1 else f"{execution}."
    return f"Штифт {prefix}{_number(size)}×{_number(length)} {PIN_STANDARD}"


def solid(cq, kind: str, size: float, length: float, base, up: bool):
    """Built along z from `base`. A pin is the cylinder d × l from its end face on `base`. A cotter pin's legs,
    pressed together, are the cylinder ⌀d (d max) over l from the face its eye bears on (`base`); the eye on the
    other side is an envelope — a flat round-ended plate D × l1, d thick, lying in the xz plane of its own frame.
    The eye's wire loop, the longer leg's overhang l2 and the bent legs are not modelled."""
    x, y, z = base
    sign = 1 if up else -1
    if kind == "pin":
        return cq.Workplane("XY", origin=(x, y, z if up else z - length)).circle(size / 2).extrude(length).val()
    d, eye_length, width = COTTER[size]
    legs = cq.Workplane("XY", origin=(x, y, z if up else z - length)).circle(d / 2).extrude(length)
    straight = eye_length - width / 2
    plate = (cq.Workplane("XY").box(width, d, straight, centered=(True, True, False))
             .translate((x, y, z - straight if up else z)))
    end = cq.Workplane("XZ", origin=(x, y + d / 2, z - sign * straight)).circle(width / 2).extrude(d)
    return legs.union(plate).union(end).val()
