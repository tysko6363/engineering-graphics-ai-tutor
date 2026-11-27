"""Original numerical exercises with independently derived reference results."""
from fastapi import APIRouter

router = APIRouter(prefix="/api/benchmarks")


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


ORTHOGRAPHY = {
    "name": "McGill University · Projections and Views",
    "url": "https://www.mcgill.ca/engineeringdesign/step-step-design-process/basics-graphics-communication/projections-and-views",
}
CONICS = {
    "name": "OpenStax · Calculus Volume 2, 7.5 Conic Sections",
    "url": "https://openstax.org/books/calculus-volume-2/pages/7-5-conic-sections",
}

BENCHMARKS = [
    {
        "id": "signed-point",
        "title": "Три вигляди точки з від’ємною абсцисою",
        "statement": "Побудуйте три проєкції A(−4, −3, 5) мм методом третього кута.",
        "task": {"kind": "point", "a": xyz(-4, -3, 5), "scheme": "third-angle"},
        "expected": {
            "kind": "point",
            "text": "Π₂ (4; −5), Π₁ (4; −3), Π₃ (3; −5) мм у координатах креслення.",
            "marks": {"front": [4, -5], "top": [4, -3], "right": [3, -5]},
        },
        "method": ["Відкласти x та z на фронтальному вигляді.",
                   "Перенести x вертикально, висоту горизонтально, а глибину через діагональ 45°."],
        "source": ORTHOGRAPHY,
        "reference_drawing": None,
    },
    {
        "id": "finite-cone",
        "title": "Гіперболічний зріз скінченного конуса",
        "statement": "Конус має радіус основи 5 і висоту 10 мм. Побудуйте зріз площиною x=2 мм.",
        "task": {"kind": "round-section", "solid": "cone", "origin": xyz(0, 0, 0),
                 "radius": 5, "height": 10, "plane": {"origin": xyz(2, 0, 0), "normal": xyz(1, 0, 0)}},
        "expected": {"kind": "hyperbola", "text": "Висота вершини дуги 6 мм. Кінці хорди основи y=±√21 мм.",
                     "max_z": 6, "base_y_squared": 21, "section_x": 2},
        "method": ["Розмітити горизонтальні рівні від основи до вершини дуги.",
                   "Перетнути коло кожного рівня прямою x=2, перенести точки й обвести дугу та хорду."],
        "source": CONICS,
        "reference_drawing": None,
    },
    {
        "id": "split-prism",
        "title": "Два контури перерізу увігнутої призми",
        "statement": "Побудуйте переріз призми заввишки 2 мм із U-подібною основою площиною y=3 мм.",
        "task": {"kind": "poly-section", "height": 2,
                 "vertices": [xyz(x, y, 0) for x, y in [(0, 0), (5, 0), (5, 5), (4, 5), (4, 1), (1, 1), (1, 5), (0, 5)]],
                 "plane": {"origin": xyz(0, 3, 0), "normal": xyz(0, 1, 0)}},
        "expected": {"kind": "multiple", "text": "Два прямокутники 1×2 мм у площині y=3.",
                     "components": 2, "ranges_x": [[0, 1], [4, 5]], "section_y": 3},
        "method": ["Перетнути основу прямою y=3. Вона дає два окремі відрізки.",
                   "Перенести кінці на верхню грань і з’єднати кожну пару в окремий прямокутник."],
        "source": None,
        "reference_drawing": None,
    },
]


@router.get("")
def benchmarks():
    return BENCHMARKS
