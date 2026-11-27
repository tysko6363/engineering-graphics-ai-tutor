"""Limits and fits (ISO 286-1 / ГОСТ 25346), metric threads (ГОСТ 24705) and roughness (ГОСТ 2789).

Only what is tabulated here is answered. Standard tolerance grades IT1–IT18 for sizes up to 3150 mm
come from the standard's table, not from the formula, because the table values are rounded by the
standard itself. Fundamental deviations of shafts a–zc, j, js come from ГОСТ 25346-2013 tables 4–5 (a–c, cd,
ef, fg, j and v–zc only where the standard defines them); holes are derived by the standard's rules (EI = −es;
ES = −ei, plus Δ for K, M, N up to IT8 and P–ZC up to IT7; no Δ over 500 mm), J from its own table. A blank cell
of the standard is refused; explicit deviations given by the user are always accepted.

Звірено: основні відхилення валів — з таблицею RoyMech (усі 25 діапазонів, 13 літер); граничні
відхилення полів — з витягом JIS B 0401 (Miki Pulley). t–zc, j/J, cd/ef/fg і розміри до 3150 мм — розбір
HTML ГОСТ 25346-2013 (meganorm.ru) проти всіх 5394 граничних відхилень ГОСТ 25347-2013 там само: 5305
збігаються, кожна з 89 розбіжностей — помилка копії 25347, бо її власні es − ei ≠ IT або знак втрачено. Дві
клітинки копії 25346 виправлено за 25347 (x 355–400, j7 180–250), див. коментарі біля таблиць.
"""
import re
from math import ceil, floor
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction

# Upper bounds of the nominal size ranges, mm (the lower bound of each range is exclusive).
RANGES = (3, 6, 10, 18, 30, 50, 80, 120, 180, 250, 315, 400, 500)
# Standard tolerances, micrometres, per grade and range (ISO 286-1, table 1).
IT = {
    5: (4, 5, 6, 8, 9, 11, 13, 15, 18, 20, 23, 25, 27),
    6: (6, 8, 9, 11, 13, 16, 19, 22, 25, 29, 32, 36, 40),
    7: (10, 12, 15, 18, 21, 25, 30, 35, 40, 46, 52, 57, 63),
    8: (14, 18, 22, 27, 33, 39, 46, 54, 63, 72, 81, 89, 97),
    9: (25, 30, 36, 43, 52, 62, 74, 87, 100, 115, 130, 140, 155),
    10: (40, 48, 58, 70, 84, 100, 120, 140, 160, 185, 210, 230, 250),
    11: (60, 75, 90, 110, 130, 160, 190, 220, 250, 290, 320, 360, 400),
}
IT.update({
    12: (100, 120, 150, 180, 210, 250, 300, 350, 400, 460, 520, 570, 630),
    13: (140, 180, 220, 270, 330, 390, 460, 540, 630, 720, 810, 890, 970),
    14: (250, 300, 360, 430, 520, 620, 740, 870, 1000, 1150, 1300, 1400, 1550),
})
GRADES = range(1, 19)
# Fundamental deviations of shafts, micrometres (ISO 286-1 table 2), over the subdivided ranges below.
STEPS = (3, 6, 10, 14, 18, 24, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180, 200, 225, 250, 280, 315, 355,
         400, 450, 500)
SHAFT_UPPER = {  # es
    "a": (-270, -270, -280, -290, -290, -300, -300, -310, -320, -340, -360, -380, -410, -460, -520, -580, -660,
          -740, -820, -920, -1050, -1200, -1350, -1500, -1650),
    "b": (-140, -140, -150, -150, -150, -160, -160, -170, -180, -190, -200, -220, -240, -260, -280, -310, -340,
          -380, -420, -480, -540, -600, -680, -760, -840),
    "c": (-60, -70, -80, -95, -95, -110, -110, -120, -130, -140, -150, -170, -180, -200, -210, -230, -240, -260,
          -280, -300, -330, -360, -400, -440, -480),
    "d": (-20, -30, -40, -50, -50, -65, -65, -80, -80, -100, -100, -120, -120, -145, -145, -145, -170, -170,
          -170, -190, -190, -210, -210, -230, -230),
    "e": (-14, -20, -25, -32, -32, -40, -40, -50, -50, -60, -60, -72, -72, -85, -85, -85, -100, -100, -100,
          -110, -110, -125, -125, -135, -135),
    "f": (-6, -10, -13, -16, -16, -20, -20, -25, -25, -30, -30, -36, -36, -43, -43, -43, -50, -50, -50, -56,
          -56, -62, -62, -68, -68),
    "g": (-2, -4, -5, -6, -6, -7, -7, -9, -9, -10, -10, -12, -12, -14, -14, -14, -15, -15, -15, -17, -17, -18,
          -18, -20, -20),
}
SHAFT_LOWER = {  # ei; k for IT4–IT7 (0 otherwise)
    "k": (0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 5, 5),
    "m": (2, 4, 6, 7, 7, 8, 8, 9, 9, 11, 11, 13, 13, 15, 15, 15, 17, 17, 17, 20, 20, 21, 21, 23, 23),
    "n": (4, 8, 10, 12, 12, 15, 15, 17, 17, 20, 20, 23, 23, 27, 27, 27, 31, 31, 31, 34, 34, 37, 37, 40, 40),
    "p": (6, 12, 15, 18, 18, 22, 22, 26, 26, 32, 32, 37, 37, 43, 43, 43, 50, 50, 50, 56, 56, 62, 62, 68, 68),
    "r": (10, 15, 19, 23, 23, 28, 28, 34, 34, 41, 43, 51, 54, 63, 65, 68, 77, 80, 84, 94, 98, 108, 114, 126,
          132),
    "s": (14, 19, 23, 28, 28, 35, 35, 43, 43, 53, 59, 71, 79, 92, 100, 108, 122, 130, 140, 158, 170, 190, 208,
          232, 252),
}
# Over 500 up to 3150 mm (ГОСТ 25346-2013, табл. 1, 4, 5). Above 500 the standard defines only d–u and D–U;
# the subdivided steps double each IT range.
RANGES += (630, 800, 1000, 1250, 1600, 2000, 2500, 3150)
for _grade, _more in {
    5: (32, 36, 40, 47, 55, 65, 78, 96),
    6: (44, 50, 56, 66, 78, 92, 110, 135),
    7: (70, 80, 90, 105, 125, 150, 175, 210),
    8: (110, 125, 140, 165, 195, 230, 280, 330),
    9: (175, 200, 230, 260, 310, 370, 440, 540),
    10: (280, 320, 360, 420, 500, 600, 700, 860),
    11: (440, 500, 560, 660, 780, 920, 1100, 1350),
    12: (700, 800, 900, 1050, 1250, 1500, 1750, 2100),
    13: (1100, 1250, 1400, 1650, 1950, 2300, 2800, 3300),
    14: (1750, 2000, 2300, 2600, 3100, 3700, 4400, 5400),
}.items():
    IT[_grade] += _more
# IT1–IT4 and IT15–IT18 over the whole range, µm (ГОСТ 25346-2013 табл. 1), the same as ±IT/2 of JS1–JS18 in
# ГОСТ 25347. IT17 and IT18 are not defined up to 3 mm.
IT.update({
    1: (0.8, 1, 1, 1.2, 1.5, 1.5, 2, 2.5, 3.5, 4.5, 6, 7, 8, 9, 10, 11, 13, 15, 18, 22, 26),
    2: (1.2, 1.5, 1.5, 2, 2.5, 2.5, 3, 4, 5, 7, 8, 9, 10, 11, 13, 15, 18, 21, 25, 30, 36),
    3: (2, 2.5, 2.5, 3, 4, 4, 5, 6, 8, 10, 12, 13, 15, 16, 18, 21, 24, 29, 35, 41, 50),
    4: (3, 4, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 33, 39, 46, 55, 68),
    15: (400, 480, 580, 700, 840, 1000, 1200, 1400, 1600, 1850, 2100, 2300, 2500, 2800, 3200, 3600, 4200, 5000, 6000, 7000, 8600),
    16: (600, 750, 900, 1100, 1300, 1600, 1900, 2200, 2500, 2900, 3200, 3600, 4000, 4400, 5000, 5600, 6600, 7800, 9200, 11000, 13500),
    17: (None, 1200, 1500, 1800, 2100, 2500, 3000, 3500, 4000, 4600, 5200, 5700, 6300, 7000, 8000, 9000, 10500, 12500, 15000, 17500, 21000),
    18: (None, 1800, 2200, 2700, 3300, 3900, 4600, 5400, 6300, 7200, 8100, 8900, 9700, 11000, 12500, 14000, 16500, 19500, 23000, 28000, 33000),
})
STEPS += (560, 630, 710, 800, 900, 1000, 1120, 1250, 1400, 1600, 1800, 2000, 2240, 2500, 2800, 3150)
_NONE = (None,) * 16
for _letter in ("a", "b", "c"):
    SHAFT_UPPER[_letter] += _NONE
for _letter, _more in {
    "d": (-260, -260, -290, -290, -320, -320, -350, -350, -390, -390, -430, -430, -480, -480, -520, -520),
    "e": (-145, -145, -160, -160, -170, -170, -195, -195, -220, -220, -240, -240, -260, -260, -290, -290),
    "f": (-76, -76, -80, -80, -86, -86, -98, -98, -110, -110, -120, -120, -130, -130, -145, -145),
    "g": (-22, -22, -24, -24, -26, -26, -28, -28, -30, -30, -32, -32, -34, -34, -38, -38),
}.items():
    SHAFT_UPPER[_letter] += _more
# cd, ef, fg: the standard tabulates them up to 50 mm only.
SHAFT_UPPER.update({
    "cd": (-34, -46, -56, -70, -70, -85, -85, -100, -100, None, None, None, None, None, None, None, None,
           None, None, None, None, None, None, None, None),
    "ef": (-10, -14, -18, -23, -23, -28, -28, -35, -35, None, None, None, None, None, None, None, None, None,
           None, None, None, None, None, None, None),
    "fg": (-4, -6, -8, -10, -10, -12, -12, -15, -15, None, None, None, None, None, None, None, None, None,
           None, None, None, None, None, None, None),
})
for _letter in SHAFT_UPPER:
    if len(SHAFT_UPPER[_letter]) == 25:
        SHAFT_UPPER[_letter] += _NONE
for _letter, _more in {
    "k": (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    "m": (26, 26, 30, 30, 34, 34, 40, 40, 48, 48, 58, 58, 68, 68, 76, 76),
    "n": (44, 44, 50, 50, 56, 56, 66, 66, 78, 78, 92, 92, 110, 110, 135, 135),
    "p": (78, 78, 88, 88, 100, 100, 120, 120, 140, 140, 170, 170, 195, 195, 240, 240),
    "r": (150, 155, 175, 185, 210, 220, 250, 260, 300, 330, 370, 400, 440, 460, 550, 580),
    "s": (280, 310, 340, 380, 430, 470, 520, 580, 640, 720, 820, 920, 1000, 1100, 1250, 1400),
}.items():
    SHAFT_LOWER[_letter] += _more
# t–zc (ГОСТ 25346-2013 табл. 5). A blank cell — t up to 24, v up to 14, y up to 18 mm — is a field the standard
# does not define. x over 355 up to 400 is +660 as ГОСТ 25347-2013 lists it in all six of its fields and IT7 + 1,6D
# gives; the copy of ГОСТ 25346 on meganorm.ru prints +650.
SHAFT_LOWER.update({
    "t": (None, None, None, None, None, None, 41, 48, 54, 66, 75, 91, 104, 122, 134, 146, 166, 180, 196,
           218, 240, 268, 294, 330, 360, 400, 450, 500, 560, 620, 680, 780, 840, 960, 1050, 1200, 1350, 1500,
           1650, 1900, 2100),
    "u": (18, 23, 28, 33, 33, 41, 48, 60, 70, 87, 102, 124, 144, 170, 190, 210, 236, 258, 284, 315, 350,
           390, 435, 490, 540, 600, 660, 740, 840, 940, 1050, 1150, 1300, 1450, 1600, 1850, 2000, 2300, 2500,
           2900, 3200),
    "v": (None, None, None, None, 39, 47, 55, 68, 81, 102, 120, 146, 172, 202, 228, 252, 284, 310, 340, 385,
           425, 475, 530, 595, 660),
    "x": (20, 28, 34, 40, 45, 54, 64, 80, 97, 122, 146, 178, 210, 248, 280, 310, 350, 385, 425, 475, 525,
           590, 660, 740, 820),
    "y": (None, None, None, None, None, 63, 75, 94, 114, 144, 174, 214, 254, 300, 340, 380, 425, 470, 520,
           580, 650, 730, 820, 920, 1000),
    "z": (26, 35, 42, 50, 60, 73, 88, 112, 136, 172, 210, 258, 310, 365, 415, 465, 520, 575, 640, 710, 790,
           900, 1000, 1100, 1250),
    "za": (32, 42, 52, 64, 77, 98, 118, 148, 180, 226, 274, 335, 400, 470, 535, 600, 670, 740, 820, 920,
           1000, 1150, 1300, 1450, 1600),
    "zb": (40, 50, 67, 90, 108, 136, 160, 200, 242, 300, 360, 445, 525, 620, 700, 780, 880, 960, 1050, 1200,
           1300, 1500, 1650, 1850, 2100),
    "zc": (60, 80, 97, 130, 150, 188, 218, 274, 325, 405, 480, 585, 690, 800, 900, 1000, 1150, 1250, 1350,
           1550, 1700, 1900, 2100, 2400, 2600),
})
for _letter in SHAFT_LOWER:
    SHAFT_LOWER[_letter] += (None,) * (len(STEPS) - len(SHAFT_LOWER[_letter]))
# j (ГОСТ 25346-2013 табл. 4): ei for j5 and j6 (one column), j7, and j8 up to 3 mm only. Where the standard prints
# a j field as ±x (j6 over 250, j7 over 250 up to 315), ei + IT gives the same ±x. j7 over 180 up to 250 is −21 as
# in ГОСТ 25347 (+25/−21, IT7 = 46); the meganorm copy of ГОСТ 25346 prints −20, which IT7 contradicts.
SHAFT_J = {
    5: (-2, -2, -2, -3, -3, -4, -4, -5, -5, -7, -7, -9, -9, -11, -11, -11, -13, -13, -13, -16, -16, -18, -18,
        -20, -20),
    7: (-4, -4, -5, -6, -6, -8, -8, -10, -10, -12, -12, -15, -15, -18, -18, -18, -21, -21, -21, -26, -26,
        -28, -28, -32, -32),
    8: (-6, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None, None),
}
SHAFT_J[6] = SHAFT_J[5]
# J holes: ES for J6, J7, J8 (ГОСТ 25346-2013 табл. 2), the same in ГОСТ 25347.
HOLE_J = {
    6: (2, 5, 5, 6, 6, 8, 8, 10, 10, 13, 13, 16, 16, 18, 18, 18, 22, 22, 22, 25, 25, 29, 29, 33, 33),
    7: (4, 6, 8, 10, 10, 12, 12, 14, 14, 18, 18, 22, 22, 26, 26, 26, 30, 30, 30, 36, 36, 39, 39, 43, 43),
    8: (6, 10, 12, 15, 15, 20, 20, 24, 24, 28, 28, 34, 34, 41, 41, 41, 47, 47, 47, 55, 55, 60, 60, 66, 66),
}
for _table in (SHAFT_J, HOLE_J):
    for _grade in _table:
        _table[_grade] += (None,) * (len(STEPS) - len(_table[_grade]))
SHAFTS = {"h", "js", "j", *SHAFT_UPPER, *SHAFT_LOWER}
HOLES = {letter.upper() for letter in SHAFTS}
FIELD = re.compile(r"^(?P<letter>[A-Za-z]{1,2})(?P<grade>\d{1,2})$")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def standard_tolerance(size: float, grade: int):
    """IT value in micrometres (a Fraction where the standard gives tenths)."""
    require(0 < size <= RANGES[-1], f"Таблиця допусків охоплює розміри до {RANGES[-1]} мм; {size:g} мм поза нею.")
    require(grade in IT, f"Квалітет IT{grade} поза таблицею: рушій знає IT1–IT18.")
    require(not (14 <= grade <= 16 and size <= 1), f"Квалітет IT{grade} для розмірів до 1 мм не застосовується "
                                                   "(ГОСТ 25346).")
    value = IT[grade][bisect_left(RANGES, size)]
    require(value is not None, f"Квалітет IT{grade} для розмірів до 3 мм ГОСТ 25346 не визначає.")
    return value if isinstance(value, int) else Fraction(str(value))


@dataclass(frozen=True)
class Limits:
    field: str            # e.g. "H7", or "" for explicit deviations
    upper: Fraction       # mm
    lower: Fraction       # mm

    def places(self) -> int:
        """ГОСТ 2.307 п. 3.6: both deviations to the last significant digit, the shorter padded with zeros."""
        def digits(value):
            text = f"{float(abs(value)):g}"
            return len(text.split(".")[1]) if "." in text else 0
        return max(digits(self.upper), digits(self.lower))

    def stacked(self) -> dict | None:
        """Deviations for two-storey writing (ГОСТ 2.307): upper above lower in a smaller font, a zero one
        omitted. None when symmetric: ±0,1 is written on one line in the size's own font."""
        def signed(value):
            sign = "+" if value > 0 else "−"
            return sign + f"{float(abs(value)):.{self.places()}f}".replace(".", ",")
        if self.upper == -self.lower and self.upper != 0:
            return None
        return {"field": self.field, "upper": signed(self.upper) if self.upper != 0 else None,
                "lower": signed(self.lower) if self.lower != 0 else None}

    def text(self) -> str:
        """Deviations as written next to a size on a drawing: (+0,021), ±0,01, (+0,1/−0,2)."""
        def signed(value):
            if value == 0:
                return "0"
            sign = "+" if value > 0 else "−"
            return sign + f"{float(abs(value)):.{self.places()}f}".replace(".", ",")
        if self.upper == -self.lower and self.upper != 0:
            body = "±" + f"{float(self.upper):g}".replace(".", ",")
        elif self.lower == 0:
            body = f"({signed(self.upper)})"
        elif self.upper == 0:
            body = f"({signed(self.lower)})"
        else:
            body = f"({signed(self.upper)}/{signed(self.lower)})"
        return self.field + body


def limits(size: float, field: str | None = None, upper: float | None = None,
           lower: float | None = None) -> Limits:
    """Limits of a size from a tolerance field (H7, h6, js9…) or from explicit deviations in mm."""
    if field is None:
        require(upper is not None and lower is not None, "Задайте поле допуску (наприклад H7) або обидва "
                                                        "граничні відхилення upper і lower у міліметрах.")
        up, low = Fraction(str(upper)), Fraction(str(lower))
        require(up > low, "Верхнє відхилення має бути більшим за нижнє.")
        require(size + float(low) > 0, "Найменший граничний розмір має бути додатним.")
        return Limits("", up, low)
    require(upper is None and lower is None, "Задайте або поле допуску, або відхилення числами — не обидва.")
    match = FIELD.match(field.strip())
    require(match is not None, f"Поле допуску «{field}» не розпізнано: очікується літера й квалітет, як H7.")
    letter, grade = match["letter"], int(match["grade"])
    require(letter in SHAFTS or letter in HOLES,
            f"Основного відхилення «{letter}» немає в таблиці рушія. Відомі вали "
            + ", ".join(sorted(SHAFTS)) + " і отвори " + ", ".join(sorted(HOLES))
            + "; інше задайте числами upper і lower.")
    require(grade in GRADES, f"Квалітет IT{grade} поза таблицею: рушій знає IT1–IT18.")
    es, ei = deviations(size, letter, grade)
    return Limits(field, Fraction(es, 1000), Fraction(ei, 1000))


def deviations(size: float, letter: str, grade: int) -> tuple:
    """(upper, lower) deviation in micrometres of a tolerance field. The fundamental deviation comes from the
    shaft table; the other one is it ± IT."""
    tolerance = standard_tolerance(size, grade)
    step = bisect_left(STEPS, size)
    require(not (letter.lower() in ("a", "b") and size <= 1),
            f"Основне відхилення «{letter}» для розмірів до 1 мм не застосовується (ISO 286-1).")

    def tabulated(table, key):
        value = table[key][step]
        require(value is not None, f"Основного відхилення «{letter}» для розміру {size:g} мм ГОСТ 25346 не "
                                   "визначає; задайте відхилення числами upper і lower.")
        return value

    if letter == "h":
        return 0, -tolerance
    if letter == "H":
        return tolerance, 0
    if letter.lower() == "js":
        return Fraction(tolerance, 2), -Fraction(tolerance, 2)
    if letter in ("j", "J"):
        table = SHAFT_J if letter == "j" else HOLE_J
        require(grade in table, f"Поле {letter}{grade} ГОСТ 25346 не визначає: є {letter}"
                + ", ".join(map(str, sorted(table))) + "; ближче за змістом — js.")
        if letter == "j":
            ei = tabulated(table, grade)
            return ei + tolerance, ei
        es = tabulated(table, grade)
        return es, es - tolerance
    if letter in SHAFT_UPPER:
        es = tabulated(SHAFT_UPPER, letter)
        return es, es - tolerance
    if letter in SHAFT_LOWER:
        ei = tabulated(SHAFT_LOWER, letter) if letter != "k" or 4 <= grade <= 7 else 0
        return ei + tolerance, ei
    shaft = letter.lower()
    if shaft in SHAFT_UPPER:
        # A–G mirror the shafts: EI = −es.
        ei = -tabulated(SHAFT_UPPER, shaft)
        return ei + tolerance, ei
    # K–ZC: ES = −ei, raised by Δ = ITn − IT(n−1) for K, M, N up to IT8 and P–ZC up to IT7; Δ is 0 up to 3 mm
    # and over 500 mm, where the standard gives K, M, N as −ei for every grade it tabulates.
    base = tabulated(SHAFT_LOWER, shaft)
    if size > 500:
        return (0 if shaft == "k" else -base), (0 if shaft == "k" else -base) - tolerance
    needs_delta = size > 3 and (grade <= 8 if shaft in ("k", "m", "n") else grade <= 7)
    # The standard tabulates Δ for IT3–IT8 only.
    require(not needs_delta or grade >= 3, f"Поправку Δ для поля {letter}{grade} ГОСТ 25346 не визначає (лише "
                                           "IT3–IT8); задайте відхилення числами.")
    delta = tolerance - standard_tolerance(size, grade - 1) if needs_delta else 0
    if shaft in ("k", "m", "n"):
        if grade <= 8:
            upper = -base + delta
            # The standard's own exception: M6 over 250 up to 315 mm is −9, not −11.
            if shaft == "m" and grade == 6 and 250 < size <= 315:
                upper = -9
        else:
            upper = {"k": 0, "m": -base, "n": 0 if size > 3 else -base}[shaft]
    else:
        upper = -base + (delta if grade <= 7 else 0)
    return upper, upper - tolerance


def fit(size: float, hole: str, shaft: str) -> dict:
    """A fit such as H7/h6: both fields, and the clearance or interference they give."""
    a, b = limits(size, hole), limits(size, shaft)
    largest, smallest = a.upper - b.lower, a.lower - b.upper
    kind = ("із зазором" if smallest >= 0 else "з натягом" if largest <= 0 else "перехідна")
    return {"hole": a, "shaft": b, "max_clearance_mm": float(largest), "min_clearance_mm": float(smallest),
            "kind": kind, "text": f"{hole}/{shaft}"}


# --- Metric threads, ГОСТ 24705 / ISO 261 ---------------------------------------------------------
COARSE = {1: .25, 1.2: .25, 1.6: .35, 2: .4, 2.5: .45, 3: .5, 4: .7, 5: .8, 6: 1, 8: 1.25, 10: 1.5,
          12: 1.75, 14: 2, 16: 2, 18: 2.5, 20: 2.5, 22: 2.5, 24: 3, 27: 3, 30: 3.5, 33: 3.5, 36: 4,
          39: 4, 42: 4.5, 45: 4.5, 48: 5}


@dataclass(frozen=True)
class Thread:
    nominal: float
    pitch: float
    coarse: bool
    left: bool

    @property
    def minor(self) -> float:
        """d₁ = d − 1,0825·P (ГОСТ 24705)."""
        return self.nominal - 1.0825 * self.pitch

    def designation(self) -> str:
        text = f"M{self.nominal:g}" + ("" if self.coarse else f"×{self.pitch:g}")
        return (text + "LH" if self.left else text).replace(".", ",")


def thread(nominal: float, pitch: float | None = None, left: bool = False) -> Thread:
    key = next((d for d in COARSE if abs(d - nominal) < 1e-9), None)
    require(key is not None, f"Номінальний діаметр M{nominal:g} не з першого ряду ГОСТ 24705 (M1–M48).")
    coarse = COARSE[key]
    if pitch is None or abs(pitch - coarse) < 1e-9:
        return Thread(key, coarse, True, left)
    require(0 < pitch < coarse, f"Дрібний крок для M{key:g} має бути меншим за великий крок {coarse:g} мм.")
    return Thread(key, pitch, False, left)


# --- Roughness, ГОСТ 2789 ---------------------------------------------------------------------------
RA_SERIES = (0.012, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.3, 12.5, 25, 50, 100)


def roughness_text(ra: float) -> str:
    require(any(abs(ra - value) < 1e-9 for value in RA_SERIES),
            "Ra береться з переважного ряду ГОСТ 2789: " + ", ".join(f"{v:g}" for v in RA_SERIES) + " мкм.")
    return "Ra " + f"{ra:g}".replace(".", ",")


# --- Parallel keys, ГОСТ 23360-78 -------------------------------------------------------------------------
# Shaft diameter over → up to (inclusive): key b × h, shaft keyway depth t1, hub keyway depth t2.
KEYS = ((10, 12, 4, 4, 2.5, 1.8), (12, 17, 5, 5, 3.0, 2.3), (17, 22, 6, 6, 3.5, 2.8), (22, 30, 8, 7, 4.0, 3.3),
        (30, 38, 10, 8, 5.0, 3.3), (38, 44, 12, 8, 5.0, 3.3), (44, 50, 14, 9, 5.5, 3.8), (50, 58, 16, 10, 6.0, 4.3),
        (58, 65, 18, 11, 7.0, 4.4), (65, 75, 20, 12, 7.5, 4.9))


def key_for(diameter: float):
    """(b, h, t1, t2) of the parallel key for a shaft diameter."""
    for low, high, b, h, t1, t2 in KEYS:
        if low < diameter <= high:
            return b, h, t1, t2
    raise ValueError(f"Вал ⌀{diameter:g} поза таблицею ГОСТ 23360-78 у рушії (понад 10 до 75 мм).")


# --- Straight-sided splines, ГОСТ 1139-80 -------------------------------------------------------------------
# z × d × D → b, by series (tables 1–3). Звірено з двома копіями тексту стандарту (meganorm, скан dnaop);
# поля допусків (табл. 4–6) не звірено: поле в позначенні перевіряється лише як поле ISO 286.
SPLINE_SERIES = {
    "легка": ((6, 23, 26, 6), (6, 26, 30, 6), (6, 28, 32, 7), (8, 32, 36, 6), (8, 36, 40, 7), (8, 42, 46, 8),
              (8, 46, 50, 9), (8, 52, 58, 10), (8, 56, 62, 10), (8, 62, 68, 12), (10, 72, 78, 12), (10, 82, 88, 12),
              (10, 92, 98, 14), (10, 102, 108, 16), (10, 112, 120, 18)),
    "середня": ((6, 11, 14, 3), (6, 13, 16, 3.5), (6, 16, 20, 4), (6, 18, 22, 5), (6, 21, 25, 5), (6, 23, 28, 6),
                (6, 26, 32, 6), (6, 28, 34, 7), (8, 32, 38, 6), (8, 36, 42, 7), (8, 42, 48, 8), (8, 46, 54, 9),
                (8, 52, 60, 10), (8, 56, 65, 10), (8, 62, 72, 12), (10, 72, 82, 12), (10, 82, 92, 12),
                (10, 92, 102, 14), (10, 102, 112, 16), (10, 112, 125, 18)),
    "важка": ((10, 16, 20, 2.5), (10, 18, 23, 3), (10, 21, 26, 3), (10, 23, 29, 4), (10, 26, 32, 4), (10, 28, 35, 4),
              (10, 32, 40, 5), (10, 36, 45, 5), (10, 42, 52, 6), (10, 46, 56, 7), (16, 52, 60, 5), (16, 56, 65, 5),
              (16, 62, 72, 6), (16, 72, 82, 7), (20, 82, 92, 6), (20, 92, 102, 7), (20, 102, 115, 8),
              (20, 112, 125, 9)),
}


def spline_for(teeth: int, inner: float, outer: float):
    """(b, series) of the straight-sided spline z × d × D."""
    for series, rows in SPLINE_SERIES.items():
        for z, d, big, b in rows:
            if z == teeth and abs(d - inner) < 1e-9 and abs(big - outer) < 1e-9:
                return b, series
    near = sorted((row for rows in SPLINE_SERIES.values() for row in rows),
                  key=lambda row: (abs(row[2] - outer), abs(row[1] - inner)))[:3]
    raise ValueError(f"Шліцьового з'єднання {teeth}×{inner:g}×{outer:g} у ГОСТ 1139-80 немає; найближчі: "
                     + ", ".join(f"{z}×{d:g}×{big:g} (b = {b:g})".replace(".", ",") for z, d, big, b in near) + ".")


def spline_designation(centering: str, teeth: int, inner: float, outer: float, width: float,
                       fields: dict | None = None) -> str:
    """ГОСТ 1139 п. 2.7: d−8×36f7×40a11×7f9, the field written straight after each size."""
    f = fields or {}
    return (f"{centering}−{teeth}×{inner:g}{f.get('d', '')}×{outer:g}{f.get('D', '')}×{width:g}{f.get('b', '')}"
            .replace(".", ","))


# --- Involute splines, ГОСТ 6033-80 -------------------------------------------------------------------------
# Profile angle 30°, D 4…500 mm, z 6…82. The relations are the standard's formulas; z for each D × m is table 2
# of the scan of the official edition (docs/standards/gost-6033-80.pdf, with changes 1, 2), read from the page images:
# 223 cells agree with the text layer of the per-module tables 3, 5 … 31 (where d = mz confirms each row) and
# none disagrees; every cell gives a shift −0,41 ≤ x ≤ 0,88, so a misread digit would stand out. The table does
# hold |x| > 0,5 (50 × 0,8 has z = 60, x = 0,7): no rule on x replaces it. Shaft fields of the flanks (9g, 7h…)
# are checked by form only.
INVOLUTE_MODULES = (0.5, 0.6, 0.8, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10)
# D → (index of the first module in INVOLUTE_MODULES, z for it and the next ones; None where the table is blank)
_N = None
_INVOLUTE_ROWS = {
    4: (0, [6]), 5: (0, [8]), 6: (0, [10, 8, 6]), 7: (0, [12, 10, 7]), 8: (0, [14, 12, 8, 6]), 9: (0, [16, 13, 10, 7]),
    10: (0, [18, 15, 11, 8, 6]), 12: (0, [22, 18, 13, 10, 8, 6]), 14: (0, [26, 22, 16, 12, 10, 8]),
    15: (0, [28, 23, 17, 13, 10, 8, 6]), 16: (0, [30, 25, 18, 14, 11, 9, 6]), 17: (0, [32, 27, 20, 15, 12, 10, 7]),
    18: (0, [34, 28, 21, 16, 13, 10, 7]), 20: (0, [38, 32, 23, 18, 14, 12, 8, 6]),
    22: (0, [42, 35, 26, 20, 16, 13, 9, 7, 6]), 25: (0, [48, 40, 30, 24, 18, 15, 11, 8, 7]),
    28: (0, [54, 45, 34, 26, 21, 17, 12, 10, 8]), 30: (1, [48, 36, 28, 22, 18, 13, 10, 8]),
    32: (1, [52, 38, 30, 24, 20, 14, 11, 9, _N, 6]), 35: (1, [57, 42, 34, 26, 22, 16, 12, 10, _N, 7]),
    38: (1, [62, 46, 36, 29, 24, 18, 14, 11, _N, 8]), 40: (1, [64, 48, 38, 30, 25, 18, 14, 12, _N, 8, 6]),
    42: (1, [68, 51, 40, 32, 26, 20, 15, 12, _N, 9, 7]), 45: (1, [74, 55, 44, 34, 28, 21, 16, 13, 12, 10, 7]),
    48: (1, [78, 58, 46, 37, 30, 22, 18, 14, 12, 10, 8, 6]), 50: (2, [60, 48, 38, 32, 24, 18, 15, 12, 11, 8, 7]),
    52: (2, [64, 50, 40, 33, 24, 19, 16, 12, 11, 9, 7]), 55: (2, [66, 54, 42, 35, 26, 20, 17, 14, 12, 9, 8]),
    58: (2, [70, 56, 45, 37, 28, 22, 18, 14, 13, 10, 8]), 60: (2, [74, 58, 46, 38, 28, 22, 18, 16, 13, 10, 8]),
    62: (4, [48, 40, 30, 23, 19, 16, 14, 11, 9]), 65: (4, [50, 42, 31, 24, 20, 18, 15, 11, 9]),
    68: (4, [53, 44, 32, 26, 21, 18, 15, 12, 10]), 70: (4, [54, 45, 34, 26, 22, 18, 16, 12, 10, 7]),
    72: (4, [56, 46, 34, 27, 22, 20, 16, 13, 10]), 75: (4, [58, 48, 36, 28, 24, 20, 17, 13, 11, 8]),
    78: (4, [60, 50, 38, 30, 24, 21, 18, 14, 11]), 80: (4, [62, 52, 38, 30, 25, 22, 18, 14, 12, 8, 6]),
    82: (5, [53, 40, 31, 26, 22, 19, 15, 12]), 85: (5, [55, 41, 32, 27, 24, 20, 15, 13, 9, 7]),
    88: (5, [57, 42, 34, 28, 24, 20, 16, 13]), 90: (5, [58, 44, 34, 28, 24, 21, 16, 13, 10, 7]),
    92: (5, [60, 44, 35, 29, 25, 22, 17, 14]), 95: (5, [62, 46, 36, 30, 26, 22, 18, 14, 10, 8]),
    98: (5, [64, 48, 38, 31, 26, 23, 18, 15]), 100: (5, [64, 48, 38, 32, 28, 24, 18, 15, 11, 8]),
    105: (5, [68, 51, 40, 34, 29, 25, 20, 16, 12, 9]), 110: (5, [72, 54, 42, 35, 30, 26, 20, 17, 12, 9]),
    120: (6, [58, 46, 38, 34, 28, 22, 18, 13, 10]), 130: (6, [64, 50, 42, 36, 31, 24, 20, 15, 11]),
    140: (6, [68, 54, 45, 38, 34, 26, 22, 16, 12]), 150: (6, [74, 58, 48, 42, 36, 28, 24, 17, 13]),
    160: (8, [52, 44, 38, 30, 25, 18, 14]), 170: (8, [55, 48, 41, 32, 27, 20, 15]),
    180: (8, [58, 50, 44, 34, 28, 21, 16]), 190: (8, [62, _N, 46, 36, 30, 22, 17]),
    200: (8, [65, _N, 48, 38, 32, 24, 18]), 210: (8, [69, _N, 51, 40, 34, 25, 20]),
    220: (11, [42, 35, 26, 20]), 240: (11, [46, 38, 28, 22]), 250: (11, [48, 40, 30, 24]),
    260: (11, [50, 42, 31, 24]), 280: (11, [54, 45, 34, 26]), 300: (11, [58, 48, 36, 28]),
    320: (11, [62, 52, 38, 30]), 340: (12, [55, 41, 32]), 360: (12, [58, 44, 34]), 380: (12, [62, 46, 36]),
    400: (12, [65, 48, 38]), 420: (12, [68, 51, 40]), 440: (12, [72, 54, 42]), 450: (13, [55, 44]),
    460: (12, [75, 56, 44]), 480: (12, [78, 58, 46]), 500: (12, [82, 61, 48])}
INVOLUTE_TEETH = {(INVOLUTE_MODULES[first + k], outer): z for outer, (first, row) in _INVOLUTE_ROWS.items()
                  for k, z in enumerate(row) if z is not None}


def involute_spline(outer: float, module: float, teeth: int) -> dict:
    """Pitch d = mz, shift xm = 0,5(D − m(z + 1,1)) and the flat root of the shaft D − 2,2m; D × m × z must be a
    cell of table 2 of ГОСТ 6033-80."""
    if not any(abs(module - m) < 1e-9 for m in INVOLUTE_MODULES):
        raise ValueError((f"Модуля m = {module:g} у ГОСТ 6033-80 немає; ряд: "
                          + "; ".join(f"{m:g}" for m in INVOLUTE_MODULES)).replace(".", ",") + ".")
    module = next(m for m in INVOLUTE_MODULES if abs(module - m) < 1e-9)
    nominal = next((d for d in _INVOLUTE_ROWS if abs(outer - d) < 1e-9), None)
    if nominal is None:
        raise ValueError(f"Номінального діаметра D = {outer:g} у табл. 2 ГОСТ 6033-80 немає; ряд: "
                         + ", ".join(map(str, _INVOLUTE_ROWS)) + " мм.")
    wanted = INVOLUTE_TEETH.get((module, nominal))
    if wanted is None:
        have = [m for m in INVOLUTE_MODULES if (m, nominal) in INVOLUTE_TEETH]
        raise ValueError((f"Для D = {nominal} модуля m = {module:g} у табл. 2 ГОСТ 6033-80 немає; для цього D є: "
                          + "; ".join(f"{m:g}" for m in have)).replace(".", ",") + ".")
    if teeth != wanted:
        raise ValueError(f"За табл. 2 ГОСТ 6033-80 для {nominal}×{module:g}".replace(".", ",")
                         + f" число зубців z = {wanted}, а не {teeth}.")
    shift = 0.5 * (outer - module * (teeth + 1.1))
    return {"pitch": module * teeth, "shift": shift, "x": shift / module, "root": outer - 2.2 * module}


def involute_designation(outer: float, module: float, centering: str, field: str | None = None) -> str:
    """ГОСТ 6033-80: shaft 50×2×9g by the flanks, 50×g6×2 by the outer diameter."""
    if centering == "D":
        if field is None:
            raise ValueError("Центрування за зовнішнім діаметром позначається полем допуску D: задайте field (g6).")
        text = f"{outer:g}×{field}×{module:g}"
    else:
        text = f"{outer:g}×{module:g}" + (f"×{field}" if field else "")
    return text.replace(".", ",") + " ГОСТ 6033-80"
