from base64 import b64decode
from importlib.util import find_spec
from math import pi
from unittest import SkipTest

import pytest

from app.cad_engine import CadSpec, build, demo, solve_cad
from app.drawing_sheet import SheetOptions
from app.drawing_sheet_api import export_sheet

# SkipTest is honoured by both pytest and unittest discover; importorskip is not,
# and CI installs backend[dev] without the optional CAD extra.
if find_spec("cadquery") is None:
    raise SkipTest("CadQuery is the optional backend[cad] extra.")


def test_flange_brep_views_section_and_exports():
    result=solve_cad(demo())
    assert result["checks"]==[{"valid_brep":True,"solid_count":1}]
    m=result["outputs"]["cad"]["exact"]
    assert m["bounds_mm"]==pytest.approx([-30,-20,0,30,20,26])
    assert m["volume_mm3"]==pytest.approx(60*40*8+pi*(13**2*18-5**2*26))
    assert m["section_area_mm2"]==pytest.approx((60-10)*8+(26-10)*18)
    views={v["id"]:v for v in result["scene"]["steps"][-1]["views"]}
    assert set(views)=={"front","top","right","section"}
    def extents(view):
        points=[p for s in views[view]["strokes"] for p in s["points"]]
        return tuple(max(p[key] for p in points)-min(p[key] for p in points) for key in ("x","y"))
    assert extents("front")==pytest.approx((60,26))
    assert extents("right")==pytest.approx((40,26))
    assert any(s["hidden"] for s in views["front"]["strokes"])
    hatch=[s for s in views["section"]["strokes"] if s["role"]=="hatch"]
    assert hatch and all(min(p["x"] for p in s["points"])>=5-1e-6 or
                         max(p["x"] for p in s["points"])<=-5+1e-6 for s in hatch)
    assert all((abs(p["x"])<=30+1e-6 and -8-1e-6<=p["y"]<=1e-6) or
               (abs(p["x"])<=13+1e-6 and -26-1e-6<=p["y"]<=-8+1e-6)
               for s in hatch for p in s["points"])
    assert b64decode(result["cad_step"]).startswith(b"ISO-10303-21;")
    sheet=export_sheet(result["scene"],SheetOptions(format="A3",views=list(views)))
    assert 'data-kind="hatch"' in sheet["svg"] and b64decode(sheet["pdf"]).startswith(b"%PDF")
    assert any(op["circle"] and op["circle"][2]==pytest.approx(5) and op["tool"]=="Циркуль"
               for step in sheet["steps"] for op in step["lines"])
    top_dimensions=[op["length"] for step in sheet["steps"] for op in step["lines"]
                    if op["kind"]=="dimension" and op["view"]=="Горизонтальна проєкція"]
    assert max(top_dimensions)==pytest.approx(60)
    assert any(line["kind"]=="hatch" and line["length"]>0 and line["instruction"]
               for step in sheet["steps"] for line in step["lines"])


def test_revolve_and_intersection_and_edge_finishes():
    revolution={"id":"turned","op":"revolve","center":[0,0],
                "profile":{"kind":"polygon","vertices":[[2,0],[6,0],[6,8],[2,8]]}}
    solid,_=build(CadSpec(features=[revolution],output="turned"))
    assert solid.Volume()==pytest.approx(pi*(6**2-2**2)*8)
    profile={"kind":"polygon","vertices":[[-5,-5],[5,-5],[5,5],[-5,5]]}
    base={"id":"a","op":"extrude","z":0,"height":10,"profile":profile}
    half={**base,"id":"b","z":5}
    solid,_=build(CadSpec(features=[base,half,{"id":"result","op":"intersection","left":"a","right":"b"}],output="result"))
    assert solid.Volume()==pytest.approx(500)
    for op in ("fillet","chamfer"):
        solid,_=build(CadSpec(features=[base,{"id":"result","op":op,"source":"a",
                     "edge_near":{"x":5,"y":0,"z":10},"size":1}],output="result"))
        assert 950<solid.Volume()<1000


def test_invalid_and_incomplete_geometry():
    spec=demo().model_dump()
    spec["features"][2]["right"]="missing"
    with pytest.raises(ValueError,match="missing"):
        build(CadSpec.model_validate(spec))
    spec=demo().model_copy(update={"section_y":60})
    with pytest.raises(ValueError,match="A–A"):
        solve_cad(spec)
