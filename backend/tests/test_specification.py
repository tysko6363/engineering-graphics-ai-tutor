"""The specification of an assembly as its own document: ГОСТ 2.106 form 1, title block ГОСТ 2.104 form 2."""
import unittest
from importlib.util import find_spec

from app.drawing_sheet import SPEC_COLUMNS, SheetOptions, specification_sheet

ROWS = [{"position": 1, "designation": "ІГ.02.001", "name": "Плита", "quantity": 1, "material": "Сталь 3",
         "standard": False},
        {"position": 2, "designation": "", "name": "Болт М8×48 ГОСТ 7798-70", "quantity": 2, "material": "",
         "standard": True}]


class SpecificationSheetTests(unittest.TestCase):
    def sheet(self, rows=ROWS, **options):
        return specification_sheet({"specification": rows},
                                   SheetOptions(title="Вузол", specification="separate", **options))

    def test_form_one_columns_and_form_two_block(self):
        self.assertEqual([w for w, _ in SPEC_COLUMNS], [6, 6, 8, 70, 63, 10, 22])
        sheet = self.sheet(designation="ІГ.01.00.000")
        self.assertEqual((sheet.width, sheet.height), (210, 297))
        texts = [label.text for label in sheet.labels]
        # Sections in the order of ГОСТ 2.106: documentation, details, standard items.
        order = [texts.index(t) for t in ("Документація", "Деталі", "Стандартні вироби")]
        self.assertEqual(order, sorted(order))
        self.assertIn("ІГ.01.00.000 СК", texts)
        self.assertIn("Специфікація", texts)
        # A standard item has no designation column of its own; its ГОСТ name stands in the name column.
        self.assertIn("Болт М8×48 ГОСТ 7798-70", texts)
        # The material belongs on the detail drawing, not in the specification; formats are not invented.
        self.assertNotIn("Сталь 3", texts)
        self.assertNotIn("A3", texts)
        # The title block spans the 185 mm right of the 20 mm binding margin, 40 mm tall.
        xs = [x for line in sheet.lines if line.kind == "title" for x, _ in line.points]
        self.assertAlmostEqual(min(xs), 205 - 185)

    def test_without_designation_there_is_no_documentation_section(self):
        texts = [label.text for label in self.sheet().labels]
        self.assertNotIn("Документація", texts)

    def test_too_many_rows_are_refused_not_squeezed(self):
        rows = [{**ROWS[0], "position": k, "designation": f"ІГ.02.{k:03}"} for k in range(1, 40)]
        with self.assertRaisesRegex(ValueError, "форма 2а"):
            self.sheet(rows)

    def test_a_scene_without_parts_has_no_specification(self):
        with self.assertRaisesRegex(ValueError, "складального"):
            self.sheet([])


@unittest.skipIf(find_spec("cadquery") is None, "CadQuery є необов'язковим extra backend[cad].")
class SeparateExportTests(unittest.TestCase):
    def test_export_returns_both_documents_and_drops_the_table_from_the_drawing(self):
        from app.cad_engine import solve_cad, standard_demo
        from app.drawing_sheet_api import export_sheet
        scene = solve_cad(standard_demo())["scene"]
        options = dict(format="A3", orientation="landscape", scale="1:1", views=["front", "top"],
                       designation="ІГ.01.00.000")
        together = export_sheet(scene, SheetOptions(**options))
        apart = export_sheet(scene, SheetOptions(**options, specification="separate"))
        self.assertNotIn("specification", together)
        self.assertTrue(apart["specification"]["pdf"].startswith("JVBER"))
        self.assertIn("Найменування", together["svg"])
        self.assertNotIn("Найменування", apart["svg"])
        self.assertIn("Найменування", apart["specification"]["svg"])


if __name__ == "__main__":
    unittest.main()
