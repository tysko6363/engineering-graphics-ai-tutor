from base64 import b64decode
from math import sqrt

import numpy as np
import pytest

from app.drawing_sheet import SheetOptions
from app.drawing_sheet_api import export_sheet
from app.sphere_cylinder import Sphere, SphereCylinderIntersection
from app.surface_intersection import Cylinder
from app.surface_tasks import solve_surface, sphere_control


def intersection(center, radius, start, end, cylinder_radius, caps=True):
    return SphereCylinderIntersection(Sphere(np.array(center,dtype=float),radius),
                                      Cylinder.between(start,end,cylinder_radius),caps)


def assert_membership(problem, curves):
    c=problem.cylinder
    for curve in curves:
        points=np.array(curve.points)
        offsets=points-c.base
        s=offsets@c.axis
        r=np.linalg.norm(offsets-s[:,None]*c.axis,axis=1)
        assert np.allclose(np.linalg.norm(points-problem.sphere.center,axis=1),problem.sphere.radius,atol=1e-8)
        assert np.all((s>=-1e-8)&(s<=c.height+1e-8))
        rim=np.isclose(r,c.radius,atol=1e-8)
        disk=(np.isclose(s,0,atol=1e-8)|np.isclose(s,c.height,atol=1e-8))&(r<=c.radius+1e-8)
        assert np.all(rim|(disk if problem.include_caps else False))
        assert curve.closed == (len(points)>1 and np.allclose(points[0],points[-1],atol=1e-8))


def test_two_circles_and_horizontal_lesson_and_print():
    problem=intersection((0,0,0),45,(-50,0,0),(50,0,0),30)
    curves=problem.curves()
    assert len(curves)==2 and all(c.closed for c in curves)
    assert sorted(c.points[0][0] for c in curves)==pytest.approx([-sqrt(1125),sqrt(1125)])
    for c in curves:
        assert np.allclose(np.array(c.points)[:,0],c.points[0][0])
    assert_membership(problem,curves)
    assert len(problem.level_side_points(15))==4
    assert {round(float(abs(p[1])),6) for p in problem.level_side_points(15)}=={round(sqrt(675),6)}
    point=np.array([sqrt(1125),30.,0.])
    assert not problem.sphere.occludes(point,np.array([0.,1.,0.]))
    assert not problem.cylinder.occludes(point,np.array([0.,1.,0.]))
    assert problem.sphere.occludes(point,np.array([0.,-1.,0.]))
    assert problem.cylinder.occludes(point,np.array([0.,-1.,0.]))
    scene=solve_surface(sphere_control())["scene"]
    assert scene["result"]["levels_mm"]==[-30,-15,0,15,30]
    step=scene["steps"][4]
    assert "25.9808 мм" in step["explanation"]
    assert step["guides"] and step["guide_labels"]
    for view in step["views"]:
        assert any(s["role"]=="construction" for s in view["strokes"])
    final=scene["steps"][-1]["views"]
    assert all(any(s["role"]=="construction" for s in v["strokes"]) for v in final)
    assert scene["preferred_views"] == ["front", "top"]
    assert all(m["label"] == "O" or m["label"].isdigit() for v in final for m in v["marks"])
    result=[s for v in final for s in v["strokes"] if s["role"]=="result"]
    assert {s["hidden"] for s in result}=={True,False}
    sheet=export_sheet(scene,SheetOptions(format="A3",scale="1:1"))
    assert sheet["width"]==420 and sheet["height"]==297
    assert 'data-kind="hidden"' in sheet["svg"]
    assert b64decode(sheet["pdf"]).startswith(b"%PDF")


def test_left_aligned_two_view_construction():
    from app.surface_tasks import SphereCylinderTask
    from app.geometry import FRONT, TOP
    from app.surface_intersection import point3
    task = SphereCylinderTask.model_validate({
        "kind":"sphere-cylinder", "sphere_center":{"x":0,"y":0,"z":0}, "sphere_radius":45,
        "cylinder":{"start":{"x":15,"y":-50,"z":0},
                    "end":{"x":15,"y":50,"z":0},"radius":30}})
    # Positive model x lies to the LEFT on both sheets; the offset is R-r.
    for view in (FRONT, TOP):
        assert view.project(point3((15,0,0))).x == -15
        assert view.project(point3((45,0,0))).x == -45
    problem=intersection((0,0,0),45,(15,-50,0),(15,50,0),30)
    assert_membership(problem, problem.curves())
    scene=solve_surface(task)["scene"]
    assert scene["preferred_views"] == ["front","top"]
    for frame in scene["steps"]:
        names=[m["label"] for m in frame["views"][0]["marks"]]
        assert len(names)==len(set(names))
    operations=[f for f in scene["steps"] if f.get("stage",{}).get("operation") in
                ("plane","sphere_section","cylinder_section","intersect","transfer")]
    assert len(operations)==25
    for i in range(0,len(operations),5):
        plane,circle,generators,intersect,transfer=operations[i:i+5]
        labels=set(plane["stage"]["point_labels"])
        for frame in (plane,circle,generators):
            assert not any(m["label"] in labels for v in frame["views"] for m in v["marks"])
        top=next(v for v in intersect["views"] if v["id"]=="top")
        assert labels <= {m["label"] for m in top["marks"]}
        assert not labels.intersection(m["label"] for v in intersect["views"] if v["id"]=="front" for m in v["marks"])
        assert transfer["guides"] and set(transfer["guide_labels"])==labels
        z=plane["stage"]["plane_z"]
        assert plane["stage"]["circle_radius"]**2+z**2==pytest.approx(45**2)
        for m in top["marks"]:
            if m["label"] in labels:
                x,y=-m["at"].x,m["at"].y
                assert x*x+y*y+z*z==pytest.approx(45**2)
                assert (x-15)**2+z*z==pytest.approx(30**2)
        assert generators["projectors"]
        assert circle["stage"]["depends_on"]==[plane["stage"]["id"]]
    final=scene["steps"][-1]
    assert final["guides"]
    for view in final["views"]:
        assert len([s for s in view["strokes"] if s["role"]=="construction"]) >= 10
    sheet=export_sheet(scene, SheetOptions(format="A3",scale="1:1"))
    assert "Профільна" not in sheet["svg"]
    assert "Фронтальна" in sheet["svg"] and "Горизонтальна" in sheet["svg"]
    assert "H1." not in sheet["svg"]
    assert "μ" in sheet["svg"] and ">l<" in sheet["svg"]


def test_offset_tangency_and_empty():
    def at(y):
        return intersection((0,y,0),5,(-10,0,0),(10,0,0),3)
    assert not at(9).curves()
    tangent=at(8).curves()
    assert len(tangent)==1 and len(tangent[0].points)==1
    assert tangent[0].points[0]==pytest.approx((0,3,0))
    assert_membership(at(7),at(7).curves())
    circle=intersection((0,0,0),3,(-10,0,0),(10,0,0),3).curves()
    assert len(circle)==1 and circle[0].closed


def test_finite_end_disks_and_lateral_only():
    values=((0,0,0),45,(-50,0,0),(-40,0,0),30)
    assert not intersection(*values,caps=False).curves()
    p=intersection(*values)
    curves=p.curves()
    assert len(curves)==1 and curves[0].closed
    assert np.allclose(np.array(curves[0].points)[:,0],-40)
    assert np.allclose(np.linalg.norm(np.array(curves[0].points)[:,1:],axis=1),sqrt(425))
    assert_membership(p,curves)


def test_cap_arcs_join_lateral_arcs_and_tilted_level_membership():
    p=intersection((3,4,1),18,(-9,0,-8),(7,4,9),11)
    curves=p.curves()
    assert curves and all(c.closed for c in curves)
    assert_membership(p,curves)
    lateral=intersection((3,4,1),18,(-9,0,-8),(7,4,9),11,caps=False)
    assert any(not c.closed for c in lateral.curves())
    all_points=[]
    for z in (-8,0,9):
        points=p.level_side_points(z)+p.level_cap_points(z)
        all_points.extend(points)
        assert all(abs(q[2]-z)<2e-6 and p.sphere.contains(q) and p.contains_cylinder(q) for q in points)
        for path in p.level_cylinder(z):
            assert all(abs(q[2]-z)<1e-8 and p.contains_cylinder(q) for q in path)
    assert all_points
