from fastapi import FastAPI
from pydantic import BaseModel, Field
from .benchmarks import router as benchmarks_router
from .construction_chat import router as construction_router
from .coverage import router as coverage_router
from .drawing_sheet_api import router as drawing_sheet_router

from .geometry_tasks import router as geometry_router

from .photo import api_key, router as photo_router
from .photo_examples import router as photo_examples_router

app = FastAPI(title="Engineering Graphics AI Tutor", version="0.1.0")
app.include_router(geometry_router)
app.include_router(photo_router)
app.include_router(photo_examples_router)
app.include_router(benchmarks_router)
app.include_router(construction_router)
app.include_router(coverage_router)
app.include_router(drawing_sheet_router)


class PointProblem(BaseModel):
    x: float = Field(default=40, ge=0, le=100, allow_inf_nan=False)
    y: float = Field(default=30, ge=0, le=100, allow_inf_nan=False)
    z: float = Field(default=50, ge=0, le=100, allow_inf_nan=False)


@app.get("/api/health")
async def health():
    return {"status": "ok", "solver": "deterministic", "ai_connected": bool(api_key())}


@app.post("/api/solve/point")
async def solve_point(problem: PointProblem):
    """First-angle Monge epure: front above x-axis, horizontal below it."""
    x, y, z = problem.x, problem.y, problem.z
    return {
        "title": "Комплексне креслення точки A",
        "mode": "deterministic",
        "convention": "Епюр Монжа, перший октант; Π₁ розгорнута вниз.",
        "point": problem.model_dump(),
        "steps": [
            {"title": "Проведіть вісь x₁₂", "explanation": "Це лінія перетину горизонтальної Π₁ та фронтальної Π₂ площин проєкцій."},
            {"title": "Відкладіть абсцису", "explanation": f"Від початку O відкладіть x = {x:g} мм ліворуч. Проведіть перпендикулярну лінію зв’язку."},
            {"title": "Побудуйте фронтальну проєкцію A₂", "explanation": f"На лінії зв’язку відкладіть z = {z:g} мм угору від осі x₁₂."},
            {"title": "Побудуйте горизонтальну проєкцію A₁", "explanation": f"Відкладіть y = {y:g} мм униз від осі x₁₂. A₁ та A₂ лежать на одній лінії зв’язку."},
        ],
    }
