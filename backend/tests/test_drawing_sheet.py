from base64 import b64encode
from io import BytesIO
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from xml.etree import ElementTree

from fastapi.testclient import TestClient
from pypdf import PdfReader
import pytest

from app.drawing_sheet import MM, SheetOptions, build_sheet, intersects, pdf, place_label, svg
from app.drawing_sheet_api import Requirements, profile_options
from app import drawing_sheet_api
from app.main import app
from app.surface_tasks import control_task, solve_surface
from app.geometry_tasks import RoundSectionTask, solve_geometry
from app.drawing_sheet import manual


def sample(scheme="first-angle"):
    front = [(10, 0), (30, -8)]
    top = [(10, 0), (30, 12 if scheme == "first-angle" else -12)]
    right = [(0, 0), (12, -8)]
    def coords(p):
        return dict(zip(("x", "y"), p))
    return {"scheme": scheme, "steps": [{"views": [
        {"id": name, "strokes": [{"points": list(map(coords, points)), "role": "given", "closed": False}],
         "marks": [{"at": coords(p), "label": label, "role": "given"} for label,p in zip("AB",points)]}
        for name,points in (("front",front),("top",top),("right",right))]}]}


@pytest.mark.parametrize("size,orientation,scale,physical", [
    ("A3","landscape","1:1",(420,297)), ("A3","portrait","2:1",(297,420)),
    ("A4","landscape","1:2",(297,210)), ("A4","portrait","1:5",(210,297)),
])
def test_vector_physical_size(size, orientation, scale, physical):
    options = SheetOptions(format=size, orientation=orientation, scale=scale)
    sheet = build_sheet(sample(), options)
    root = ElementTree.fromstring(svg(sheet))
    assert (root.get("width"),root.get("height")) == tuple(f"{n}mm" for n in physical)
    front = root.find('.//{*}polyline[@data-kind="given"]').get("points")
    a,b = [tuple(map(float,p.split(","))) for p in front.split()]
    assert b[0]-a[0] == pytest.approx(20*options.factor(), abs=1e-6)
    assert b[1]-a[1] == pytest.approx(-8*options.factor(), abs=1e-6)
    reader = PdfReader(BytesIO(pdf(sheet)))
    page = reader.pages[0]
    assert [float(page.mediabox.width),float(page.mediabox.height)] == pytest.approx([n*MM for n in physical])
    assert reader.trailer["/Root"]["/ViewerPreferences"]["/PrintScaling"] == "/None"
    assert not page.images
    segments = list(zip(page.get_contents().operations,page.get_contents().operations[1:]))
    assert any(m == b"m" and l == b"l" and float(start[1]) == float(end[1])
               and float(end[0])-float(start[0]) == pytest.approx(50*MM,abs=.001)
               for (start,m),(end,l) in segments)


@pytest.mark.parametrize("scheme", ["first-angle","third-angle"])
def test_projection_alignment(scheme):
    sheet = build_sheet(sample(scheme),SheetOptions(helpers=True))
    a,b,c = [line.points for line in sheet.lines if line.kind == "given"]
    assert [p[0] for p in a] == [p[0] for p in b]
    assert [p[1] for p in a] == [p[1] for p in c]
    assert (a[0][1] < b[0][1]) == (scheme == "first-angle")
    assert (c[0][0] < a[0][0]) == (scheme == "first-angle")
    assert any(line.kind == "guide" for line in sheet.lines)


def test_cylinder_layout_and_collisions():
    scene = solve_surface(control_task())["scene"]
    options = SheetOptions(format="A3")
    sheet = build_sheet(scene, options)
    assert not sheet.omitted
    assert any(line.kind == "hidden" and line.dash for line in sheet.lines)
    assert any(line.kind == "center" and len(line.dash) == 4 for line in sheet.lines)
    assert all(options.left <= x <= sheet.width-options.right and options.top <= y <= sheet.height-options.bottom
               for line in sheet.lines for x,y in line.points)
    occupied = []
    for i in range(20):
        place_label(f"P{i}", (20,20), (0,0,40,40), occupied, [((0,20),(40,20))])
    assert len(occupied) > 1 and not any(intersects(a,b) for a,b in combinations(occupied,2))
    with pytest.raises(ValueError,match="не вміщується"):
        build_sheet(scene, SheetOptions(format="A4",scale="2:1"))


def test_guide_questions_and_confirm_before_analysis():
    fields = dict.fromkeys(Requirements.model_fields)
    fields.update(format="A3",scale="3:1",views=["front"],evidence=["Формат А3"],questions=[])
    result = profile_options(Requirements.model_validate(fields))
    assert result["options"] == {"format":"A3","views":["front"]}
    assert any("масштаб" in q for q in result["questions"])
    response = TestClient(app).post("/api/drawing-sheet/method",json={"file":{"mime":"application/pdf","base64":"x"}})
    assert response.status_code == 428


def test_http_reuses_projection_scene():
    response = TestClient(app).post("/api/drawing-sheet",json={"scene":sample(),"options":{"format":"A3"}})
    assert response.status_code == 200
    result = response.json()
    assert result["pdf"].startswith("JVBER")
    assert result["width"] == 420 and result["steps"][0]["lines"][0]["start"] == [20,5]


def test_method_pdf_passes_verified_attachment_to_mock(monkeypatch):
    fields = dict.fromkeys(Requirements.model_fields)
    fields.update(format="A3", helpers=True, evidence=["Зберегти допоміжні побудови"], questions=[])
    client = MagicMock()
    client.responses.parse = AsyncMock(return_value=SimpleNamespace(
        status="completed", output_parsed=Requirements.model_validate(fields)))
    factory = MagicMock()
    factory.return_value.__aenter__.return_value = client
    monkeypatch.setattr(drawing_sheet_api, "AsyncOpenAI", factory)
    monkeypatch.setattr(drawing_sheet_api, "api_key", lambda: "mock")
    monkeypatch.setattr(drawing_sheet_api, "vision_model", lambda: "gpt-4.1-mini")
    data = b64encode(pdf(build_sheet(sample(),SheetOptions()))).decode()
    response = TestClient(app).post("/api/drawing-sheet/method", json={
        "confirm": True, "file": {"mime":"application/pdf","base64":data}})
    assert response.status_code == 200
    assert response.json()["options"] == {"format":"A3","helpers":True}
    client.responses.parse.assert_awaited_once()
    payload = client.responses.parse.await_args.kwargs
    assert payload["store"] is False
    assert payload["input"][0]["content"][0]["type"] == "input_file"
    assert factory.call_args.kwargs["max_retries"] == 0


def test_reference_sources_separated_and_confirmed(monkeypatch):
    facts = dict.fromkeys(drawing_sheet_api.DocumentFacts.model_fields)
    task = {**facts,"code":"ГР 02.02","variant":"1","diameter":90,"evidence":["Умова: Ø90"]}
    reference = {**facts,"code":"ГР 02.02","variant":"2","evidence":[]}
    read = AsyncMock(return_value=drawing_sheet_api.ReferenceFacts(task=task,reference=reference,notes=[]))
    monkeypatch.setattr(drawing_sheet_api,"read_document_facts",read)
    document = {"mime":"application/pdf","base64":b64encode(pdf(build_sheet(sample(),SheetOptions()))).decode()}
    client=TestClient(app)
    payload={"task":document,"reference":document}
    assert client.post("/api/drawing-sheet/reference",json=payload).status_code == 428
    read.assert_not_awaited()
    result=client.post("/api/drawing-sheet/reference",json={**payload,"confirm":True}).json()
    assert result["task"]["diameter"] == 90 and result["reference"]["diameter"] is None
    assert result["reference"]["variant"] != result["task"]["variant"]
    assert [part["type"] for part in read.await_args.args[0]] == ["input_text","input_file","input_text","input_file"]


@pytest.mark.parametrize("section", [False,True])
def test_gr0202_cone_physical_construction(section):
    origin = dict(x=0,y=0,z=0)
    task = RoundSectionTask(kind="round-section",solid="cone",origin=origin,height=120,radius=45,
        operation="section" if section else "projection",
        plane={"origin":{**origin,"z":60},"normal":{**origin,"z":1}} if section else None)
    scene = solve_geometry(task)
    sheet = build_sheet(scene,SheetOptions(format="A3",orientation="portrait",helpers=True))
    assert (sheet.width,sheet.height,sheet.scale) == (297,420,1)
    front,side = [line.points for line in sheet.lines if line.kind=="given" and line.view in ("front","right")]
    for triangle in (front,side):
        a,b,apex,*_ = triangle
        assert b[0]-a[0] == pytest.approx(90)
        assert a[1]-apex[1] == pytest.approx(120)
        assert (a[0]+b[0])/2 == pytest.approx(apex[0])
    assert front[2][1] == side[2][1]
    circles = [line.circle for line in sheet.lines if line.circle]
    assert circles[0][0] == pytest.approx(front[2][0])
    assert circles[0][2] == 45
    if section:
        assert circles[1] == pytest.approx((*circles[0][:2],22.5))
        for line in sheet.lines:
            if line.kind=="result" and line.view in ("front","right"):
                a,b = line.points
                assert b[0]-a[0] == pytest.approx(45)
                assert a[1] == b[1] == pytest.approx(front[0][1]-60)
    else:
        assert len(scene["steps"]) == 4
    ops = [op for step in manual(sheet) for op in step["lines"]]
    assert [op["after"] for op in ops] == [None]+[op["id"] for op in ops[:-1]]
    assert all(op["instruction"] and op["tool"] and op["width"]>0 for op in ops)
    assert any(op["tool"]=="Циркуль" and op["circle"][2]==45 for op in ops)
    assert any(op["kind"]=="given" and op["length"]==90 and op["angle"]==0 for op in ops)
    root = ElementTree.fromstring(svg(sheet))
    assert [float(node.get("r")) for node in root.findall(".//{*}circle")] == ([45,22.5] if section else [45])
    page = PdfReader(BytesIO(pdf(sheet))).pages[0]
    assert float(page.mediabox.height) == pytest.approx(420*MM)
    assert any(operator==b"c" for _,operator in page.get_contents().operations)
