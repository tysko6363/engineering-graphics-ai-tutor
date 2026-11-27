import unittest
from importlib.util import find_spec

from app.cad_engine import CadSpec, solve_cad


def hub(top: float, hub_flag: bool = True):
    return CadSpec.model_validate({"features": [
        {"id": "body", "op": "extrude", "z": 0, "height": 30, "profile": {"kind": "circle", "center": [0, 0], "radius": 35}},
        {"id": "bore", "op": "extrude", "z": -1, "height": 32, "profile": {"kind": "circle", "center": [0, 0], "radius": 20}},
        {"id": "ring", "op": "cut", "left": "body", "right": "bore"},
        {"id": "slot", "op": "extrude", "z": -1, "height": 32,
         "profile": {"kind": "polygon", "vertices": [[-6, 15], [6, 15], [6, top], [-6, top]]}},
        {"id": "part", "op": "cut", "left": "ring", "right": "slot"}], "output": "part",
        "annotations": [{"kind": "keyway", "shaft": "bore", "slot": "slot", "hub": hub_flag}]})


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery is optional")
class HubKeywayTest(unittest.TestCase):
    def test_hub_keyway_of_bore_40_takes_t2_and_dimension_d_plus_t2(self):
        out = solve_cad(hub(23.3))
        check = next(c for c in out["checks"] if c.get("name") == "keyway_gost_23360")
        self.assertEqual((check["b_mm"], check["t2_mm"], check["hub"]), (12, 3.3, True))
        values = sorted(n["value"] for n in out["scene"]["annotations"] if n["kind"] == "linear")
        self.assertIn(12, values)
        self.assertAlmostEqual(max(values), 43.3)

    def test_wrong_depth_is_refused_with_the_table_value(self):
        with self.assertRaisesRegex(ValueError, "t2 = 3,3|t2 = 3.3"):
            solve_cad(hub(25))

    def test_hub_slot_read_as_shaft_slot_is_refused(self):
        with self.assertRaises(ValueError):
            solve_cad(hub(23.3, hub_flag=False))


if __name__ == "__main__":
    unittest.main()
