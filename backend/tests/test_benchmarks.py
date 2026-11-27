import unittest

import httpx

from app.main import app


class BenchmarksTests(unittest.IsolatedAsyncioTestCase):
    async def test_reference_invariants_and_construction_order(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            cases = (await client.get("/api/benchmarks")).json()
            self.assertGreaterEqual(len(cases), 3)
            for case in cases:
                with self.subTest(case=case["id"]):
                    response = await client.post("/api/geometry/solve", json=case["task"])
                    self.assertEqual(response.status_code, 200)
                    solution = response.json()
                    expected = case["expected"]
                    self.assertEqual(solution["result"]["kind"], expected["kind"])
                    frames = solution["steps"]
                    self.assertTrue(all(frame["paper"]["instructions"] and frame["paper"]["tools"] for frame in frames))
                    final = {view["id"]: view for view in frames[-1]["views"]}
                    if case["id"] == "signed-point":
                        for view, position in expected["marks"].items():
                            at = final[view]["marks"][0]["at"]
                            self.assertEqual([at["x"], at["y"]], position)
                        self.assertFalse(frames[0]["guides"])
                        self.assertTrue(frames[-1]["guides"])
                    elif case["id"] == "finite-cone":
                        front = next(stroke for stroke in final["front"]["strokes"] if stroke["role"] == "result")
                        self.assertAlmostEqual(-min(p["y"] for p in front["points"]), expected["max_z"])
                        self.assertTrue(all(p["x"] == -expected["section_x"] for p in front["points"]))
                        right = next(stroke for stroke in final["right"]["strokes"] if stroke["role"] == "result")
                        for p in right["points"]:
                            self.assertAlmostEqual(p["x"] ** 2 + expected["section_x"] ** 2, (5 + p["y"] / 2) ** 2)
                        self.assertAlmostEqual(max(p["x"] ** 2 for p in right["points"] if p["y"] == 0),
                                               expected["base_y_squared"])
                        self.assertTrue(any(s["role"] == "construction" and s["closed"]
                                            for s in frames[1]["views"][1]["strokes"]))
                    elif case["id"] == "split-prism":
                        outlines = [stroke for stroke in final["top"]["strokes"] if stroke["role"] == "result"]
                        self.assertEqual(len(outlines), expected["components"])
                        self.assertTrue(all(p["y"] == expected["section_y"] for s in outlines for p in s["points"]))
                        self.assertEqual(sorted([min(-p["x"] for p in s["points"]),
                                                 max(-p["x"] for p in s["points"])] for s in outlines),
                                         expected["ranges_x"])
