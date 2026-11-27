import unittest

from pydantic import TypeAdapter

from app.geometry_tasks import GeometryTask, geometry_result

GEOMETRY = TypeAdapter(GeometryTask)
PROFILE = [[0, 0], [20, 0], [10, 30], [25, 60], [0, 60]]


def xyz(x, y, z):
    return {"x": x, "y": y, "z": z}


def solve(**task):
    return geometry_result(GEOMETRY.validate_python({"kind": "revolution-section", "profile": PROFILE, **task}))


def result_points(out, view):
    views = {v["id"]: v for v in out["scene"]["steps"][-1]["views"]}
    return views[view], [s for s in views[view]["strokes"] if s["role"] == "result"]


class RevolutionAxisTest(unittest.TestCase):
    def test_axis_along_x_is_the_vertical_case_turned(self):
        # Local x, y, z of axis x are world y, z, x: the vertical task (5, 0, 0)/(1, 0, 0.6) becomes this one.
        upright = solve(plane={"origin": xyz(5, 0, 0), "normal": xyz(1, 0, 0.6)})
        lying = solve(direction="x", plane={"origin": xyz(0, 5, 0), "normal": xyz(0.6, 1, 0)})
        self.assertTrue(all(c["passed"] for c in lying["checks"]))
        # The front view of the upright body shows (x, z); the lying body shows the same curve on the plan (y, x)
        # — the view across its axis facing world z, its local y.
        hidden = {c["name"]: c for c in upright["checks"]}["section_visibility"]["hidden_length_mm"]
        turned = {c["name"]: c for c in lying["checks"]}["section_visibility"]["hidden_length_mm"]
        self.assertAlmostEqual(hidden["front"], turned["top"], places=6)
        # The other two views look at the turned body from the opposite side of a plane not symmetric in x,
        # so their hidden lengths need not agree; the outline test covers them.

    def test_outline_turns_with_the_axis(self):
        lying = solve(direction="x", plane={"origin": xyz(0, 5, 0), "normal": xyz(0.6, 1, 0)})
        views = {v["id"]: v for v in lying["scene"]["steps"][-1]["views"]}
        # Along the axis (the profile view) the outline is the parallels; across it the meridian 60 mm long.
        side = [s for s in views["right"]["strokes"] if s["role"] == "given"]
        self.assertTrue(side and all(s["closed"] for s in side))
        front = [p for s in views["front"]["strokes"] if s["role"] == "given" for p in s["points"]]
        self.assertAlmostEqual(max(p.x for p in front) - min(p.x for p in front), 60, places=9)
        self.assertAlmostEqual(max(p.y for p in front) - min(p.y for p in front), 50, places=9)

    def test_axis_through_a_given_point(self):
        out = solve(direction="y", axis=(10, 20), plane={"origin": xyz(10, 30, 20), "normal": xyz(0, 1, 0)})
        # A level plane y = 30 cuts the parallel at z = 30 of the meridian: radius 10 about (10, ·, 20).
        _, strokes = result_points(out, "front")
        self.assertTrue(all(c["passed"] for c in out["checks"]))
        self.assertTrue(strokes)


if __name__ == "__main__":
    unittest.main()
