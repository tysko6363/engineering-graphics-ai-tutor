"""The plugin package must stay installable and consistent with the engine it drives."""
import json
import re
import unittest
from pathlib import Path
from typing import get_args

from app.corrections import AssertRelation, AssertValue, SetField, SetNode

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "plugins" / "engineering-graphics-tutor"
FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
KINDS = {get_args(model.model_fields["kind"].annotation)[0]
         for model in (SetNode, SetField, AssertValue, AssertRelation)}


def frontmatter(path):
    match = FRONTMATTER.match(path.read_text(encoding="utf-8"))
    if match is None:
        raise AssertionError(f"{path} has no YAML frontmatter")
    fields = {}
    for line in match.group(1).splitlines():
        if line and not line.startswith(" "):
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    return fields


class PluginPackageTests(unittest.TestCase):
    def test_manifest_declares_an_installable_plugin(self):
        manifest = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], PLUGIN.name)
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")
        self.assertGreater(len(manifest["description"]), 40)
        self.assertIn("name", manifest["author"])

    def test_marketplace_entry_points_at_the_plugin_directory(self):
        market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
        (entry,) = [p for p in market["plugins"] if p["name"] == PLUGIN.name]
        self.assertEqual((ROOT / entry["source"]).resolve(), PLUGIN)
        self.assertIn("name", market["owner"])

    def test_the_stdio_server_resolves_to_this_backend(self):
        servers = json.loads((PLUGIN / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
        (config,) = servers.values()
        self.assertIn("--stdio", config["args"])
        self.assertEqual(config["args"][:2], ["-m", "app.mcp_tutor"])
        path = config["env"]["PYTHONPATH"].replace("${CLAUDE_PLUGIN_ROOT}", str(PLUGIN))
        self.assertTrue((Path(path) / "app" / "mcp_tutor.py").resolve().is_file())
        # The interpreter must be the project environment: a bare "python" on PATH is not
        # guaranteed to be 3.11+ or to carry the backend dependencies.
        command = Path(config["command"].replace("${CLAUDE_PLUGIN_ROOT}", str(PLUGIN)))
        self.assertIn(command.name.lower(), {"python", "python.exe", "python3"})
        self.assertEqual(command.resolve().parents[1], (ROOT / ".venv").resolve())

    def test_every_skill_and_command_is_discoverable(self):
        skills = sorted(path.parent.name for path in PLUGIN.glob("skills/*/SKILL.md"))
        self.assertEqual(skills, ["correction-review", "engineering-problem", "verified-drawing"])
        for path in PLUGIN.glob("skills/*/SKILL.md"):
            with self.subTest(skill=path.parent.name):
                fields = frontmatter(path)
                self.assertEqual(fields["name"], path.parent.name)
                self.assertGreater(len(fields["description"]), 40)
        commands = sorted(path.stem for path in PLUGIN.glob("commands/*.md"))
        self.assertEqual(commands, ["eg-correct", "eg-solve"])
        for path in PLUGIN.glob("commands/*.md"):
            with self.subTest(command=path.stem):
                self.assertGreater(len(frontmatter(path)["description"]), 20)

    def test_the_correction_contract_is_documented_for_the_agent(self):
        skill = (PLUGIN / "skills" / "correction-review" / "SKILL.md").read_text(encoding="utf-8")
        self.assertEqual({kind for kind in KINDS if kind in skill}, KINDS)
        for status in ("applied", "confirmed", "refuted", "clarify", "unsupported"):
            self.assertIn(status, skill)
        self.assertIn("tutor_apply_correction", skill)
        routing = (PLUGIN / "skills" / "engineering-problem" / "SKILL.md").read_text(encoding="utf-8")
        for mode in ("goals", "plan", "geometry", "surface", "cad", "clarify", "unsupported"):
            self.assertIn(mode, routing)


if __name__ == "__main__":
    unittest.main()
