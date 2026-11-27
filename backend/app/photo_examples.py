"""Static lesson inputs used by photo mode without an API key."""
from fastapi import APIRouter, HTTPException

from .photo import Analysis, ExtractedInputs, Recognition, prepare_analysis

router = APIRouter(prefix="/api/photo")


def example(kind, statement, dimensions, labels, requested, **inputs):
    return Recognition(
        language="uk", transcription=statement, summary_uk=statement, kind=kind,
        known_dimensions=dimensions, objects_and_labels=labels, requested=[requested],
        questions=[], inputs=ExtractedInputs.model_validate(
            {field: inputs.get(field) for field in ExtractedInputs.model_fields}),
    )


A = {"x": 10, "y": 10, "z": 10}
B = {"x": 70, "y": 50, "z": 70}
CUT = {"plane_origin": {"x": 0, "y": 0, "z": 40}, "plane_normal": {"x": 0, "y": 0, "z": 1}}
EXAMPLES = {
    "a": example("segment", "Побудуйте дві проєкції відрізка AB.",
                 ["A=(10, 10, 10) мм", "B=(70, 50, 70) мм"], ["Відрізок AB"],
                 "Фронтальна та горизонтальна проєкції", a=A, b=B),
    "b": example("line-plane", "Знайдіть перетин прямої AB з площиною z=40 мм.",
                 ["A=(10, 10, 10) мм", "B=(70, 50, 70) мм", "Висота площини 40 мм"],
                 ["Пряма AB", "Площина z=40"], "Точка перетину", a=A, b=B, **CUT),
    "c": example("section", "Побудуйте переріз прямокутної піраміди площиною z=40 мм.",
                 ["Початок основи (10, 10, 0) мм", "Розміри 60 × 40 × 80 мм", "Площина на висоті 40 мм"],
                 ["Прямокутна піраміда", "Площина z=40"], "Вершини та контур перерізу",
                 solid="pyramid", base={"x": 10, "y": 10, "z": 0},
                 width=60, depth=40, height=80, **CUT),
}


@router.get("/demo/{group}")
def demo(group: str) -> Analysis:
    if group not in EXAMPLES:
        raise HTTPException(404, "Демонстраційний приклад не знайдено.")
    return prepare_analysis(EXAMPLES[group], "demo")
