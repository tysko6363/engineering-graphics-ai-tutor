"""The threaded-joints sheet through MCP: the template's own sheet defaults reach a bare tutor_final_sheet, so the
sheet can be asked for in the chat when a card cannot call tools («IPC not available»)."""
import importlib.util
import unittest

from test_mcp_tutor import with_session


@unittest.skipUnless(importlib.util.find_spec("cadquery"), "CadQuery є необов'язковим extra backend[cad].")
class JointsSheetMCPTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, name, **args):
        response = await self.session.call_tool(name, args)
        self.assertFalse(response.isError, response.content)
        return response

    @with_session
    async def test_bare_final_sheet_takes_the_templates_format_and_stamp(self):
        template = {"kind": "threaded-joints", "size": 20, "plate": 16, "screwed": 2, "proportions": "course",
                    "items": False, "guide": False, "conventional": False}
        built = await self.call("tutor_build_cad", spec={"template": template})
        task = built.structuredContent["task_id"]
        sheet = await self.call("tutor_final_sheet", task_id=task)
        options = sheet.meta["sheet_options"]
        self.assertEqual((options["format"], options["views"], options["title_block"], options["specification"]),
                         ("A3", ["section"], "form1", "separate"))
        self.assertIn("Розріз A–A", sheet.meta["sheet"]["svg"])
        # A choice of the user still wins over the template's default.
        wider = await self.call("tutor_final_sheet", task_id=task, options={"format": "A2", "scale": "1:1",
                                                                            "views": ["section"]})
        self.assertEqual(wider.meta["sheet_options"]["format"], "A2")
        self.assertEqual(wider.meta["sheet_options"]["title_block"], "form1")
        # The lesson: a step per group of parts, each on the section alone — not the whole sheet's front and plan.
        scene = (await self.call("tutor_result", task_id=task, include_scene=True)).structuredContent["scene"]
        self.assertEqual([s["title"] for s in scene["steps"]],
                         ["Деталі з'єднань", "Болтове з'єднання — спрощено", "Шпилькове з'єднання — конструктивно",
                          "Гвинтове з'єднання"])
        self.assertTrue(all([v["id"] for v in s["views"]] == ["section"] for s in scene["steps"]))
        self.assertIn("М20×", scene["steps"][2]["explanation"])
        # When a card cannot download, the chat saves the sheet to a file.
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"TUTOR_SAVE_DIR": folder}):
            saved = (await self.call("tutor_save_sheet", task_id=task,
                                     options={"designation": "КНГГ03.01-03/../x", "format": "A3", "scale": "1:1",
                                              "views": ["section"]})).structuredContent["saved"]
            pdf = Path(saved["pdf"])
            self.assertEqual(pdf.parent, Path(folder))  # the name cannot leave the folder
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
            self.assertTrue(Path(saved["svg"]).read_text(encoding="utf-8").startswith("<svg"))

    async def test_the_card_offers_large_formats(self):
        from pathlib import Path
        widget = (Path(__file__).parents[1] / "app" / "mcp_widget.html").read_text(encoding="utf-8")
        self.assertIn("<option>A1</option>", widget)
        self.assertIn("841", widget)
        self.assertIn("Сформуй аркуш", widget)


if __name__ == "__main__":
    unittest.main()
