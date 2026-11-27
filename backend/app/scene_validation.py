"""Independent residual checks for the scene actually delivered to the renderer."""
from math import acos, degrees, hypot

import numpy as np


def panel(frames, view):
    """The named view of the finished drawing, or a refusal naming what is missing."""
    drawing = next((item for item in frames[-1]["views"] if item["id"] == view), None)
    if drawing is None:
        raise ValueError(f"У кресленні немає вигляду {view}, на якому мала бути натуральна величина.")
    return drawing


def verify_figure_scene(frames, view, area, sides):
    """Measure the drawn contour on `view`: a true size has to be true on the paper too."""
    drawing = panel(frames, view)
    ring = next((stroke for stroke in drawing["strokes"]
                 if stroke["closed"] and stroke["role"] == "result"), None)
    if ring is None:
        raise ValueError("На вигляді натуральної величини немає замкненого контуру фігури.")
    corners = [(point.x, point.y) for point in ring["points"]]
    loop = corners + corners[:1]
    drawn = abs(sum(x * second - first * y for (x, y), (first, second) in zip(loop, loop[1:]))) / 2
    lengths = [hypot(second - first, fourth - third)
               for (first, third), (second, fourth) in zip(loop, loop[1:])]
    tolerance = 1e-6 * max(1.0, area)
    worst = max(abs(drawn - area), *(abs(a - b) for a, b in zip(lengths, sides)))
    if worst > tolerance:
        raise ValueError("Накреслена фігура не збігається з обчисленою натуральною величиною.")
    return [{"kind": "true_size_figure", "view": view, "passed": True, "vertices": len(corners),
             "expected_area_mm2": area, "measured_area_mm2": drawn, "residual": worst}]


def verify_angle_scene(frames, view, value):
    """Measure the drawn linear angle on `view`, where the edge must project as a single point."""
    drawing = panel(frames, view)
    marks = {mark["label"]: mark["at"] for mark in drawing["marks"]}
    missing = [label for label in ("A", "B", "O", "M", "N") if label not in marks]
    if missing:
        raise ValueError("На вигляді кута немає позначень " + ", ".join(missing) + ".")
    first, second = ((marks[label].x - marks["O"].x, marks[label].y - marks["O"].y)
                     for label in ("M", "N"))
    lengths = hypot(*first) * hypot(*second)
    if not lengths or hypot(marks["A"].x - marks["B"].x, marks["A"].y - marks["B"].y) > 1e-6:
        raise ValueError("На цьому вигляді спільне ребро не вироджується в точку, тому кут "
                         "не має натуральної величини.")
    cosine = (first[0] * second[0] + first[1] * second[1]) / lengths
    drawn = degrees(acos(max(-1.0, min(1.0, cosine))))
    if abs(drawn - value) > 1e-6:
        raise ValueError("Накреслений кут не збігається з обчисленим двогранним кутом.")
    return [{"kind": "true_size_angle", "view": view, "passed": True,
             "expected_degrees": value, "measured_degrees": drawn, "residual": abs(drawn - value)}]


def verify_sphere_scene(sphere, cylinder, curves, frames, include_caps):
    tolerance=2e-6
    max_sphere=max_cylinder=0.
    count=0

    def check(point):
        nonlocal max_sphere,max_cylinder,count
        point=np.asarray(point,dtype=float)
        if point.shape!=(3,) or not np.isfinite(point).all():
            raise ValueError("Креслення містить некоректну точку.")
        sphere_error=abs(float(np.linalg.norm(point-sphere.center))-sphere.radius)
        delta=point-cylinder.base
        distance=float(delta@cylinder.axis)
        radial=float(np.linalg.norm(delta-distance*cylinder.axis))
        side_error=abs(radial-cylinder.radius)
        cap_error=min(abs(distance),abs(distance-cylinder.height)) if include_caps and radial<=cylinder.radius+tolerance else float("inf")
        cylinder_error=min(side_error,cap_error)
        if sphere_error>tolerance or cylinder_error>tolerance or not -tolerance<=distance<=cylinder.height+tolerance:
            raise ValueError("Точка креслення не належить обом заданим поверхням.")
        count+=1
        max_sphere=max(max_sphere,sphere_error)
        max_cylinder=max(max_cylinder,cylinder_error)

    for curve in curves:
        for point in curve.points:
            check(point)
    for frame in frames:
        views={v["id"]:{m["label"]:m for m in v["marks"]} for v in frame["views"]}
        for label,mark in views["front"].items():
            if mark["role"]!="result":
                continue
            front=mark["at"]
            top=views["top"][label]["at"]
            right=views["right"][label]["at"]
            if abs(front.x-top.x)>tolerance or abs(front.y-right.y)>tolerance or abs(top.y+right.x)>tolerance:
                raise ValueError("Проєкції точки не узгоджені між собою.")
            check((-front.x,top.y,-front.y))
    return [{"kind":"surface_membership","samples":count,"passed":True,
             "max_sphere_residual_mm":max_sphere,"max_cylinder_residual_mm":max_cylinder},
            {"kind":"projection_consistency","passed":True,"frames":len(frames)}]
