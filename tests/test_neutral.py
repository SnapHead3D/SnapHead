"""Source-only packaging and argument checks, no portrait or runtime needed."""

from pathlib import Path
import hashlib, json, sys, unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import jobs, protocol


class StaticHead(unittest.TestCase):
    def test_manifest(self):
        items = json.loads((ROOT / "installer/application.json").read_text())
        for name, h in items.items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), h)
        self.assertIn("engine/core/wholehead/repair.py", items)
        self.assertIn("engine/core/wholehead/rest.py", items)
        self.assertEqual({p for p in items if p.startswith("skills/")}, {"skills/snaphead/SKILL.md"})

    def test_arguments(self):
        for settings in [
            dict(brow_prior=0.7),
            dict(keep_eyes="true"),
            dict(smile_fade=-1),
        ]:
            with self.assertRaisesRegex(ValueError, "texture options"):
                jobs.create("unread", **settings)
        self.assertIn("brow_prior", protocol.TOOLS["build"][2])

    def test_sources(self):
        rows = json.loads((ROOT / "installer/sources.json").read_text())
        for row in rows:
            if row["kind"] != "release":
                self.assertTrue(row["url"].startswith("https://"))
            self.assertRegex(row["sha256"], "^[0-9a-f]{64}$")
        self.assertEqual(sum("resources/visibility/" in row["key"] for row in rows), 3)

    def test_tool_dispatch(self):
        names = {entry["name"] for entry in protocol.descriptions()}
        self.assertEqual(names, {"snaphead_" + key for key in protocol.TOOLS})
        self.assertEqual(len(names), 9)
        result = protocol.call("snaphead_capabilities", {})
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"]["version"], jobs.VERSION)
        self.assertTrue(protocol.call("other_capabilities", {})["isError"])
        self.assertTrue(protocol.call("snaphead_build", {})["isError"])

    def test_input_types(self):
        from unittest.mock import patch, MagicMock
        import types
        from tempfile import TemporaryDirectory

        class Accepted(Exception):
            pass

        image = MagicMock()
        src = image.open.return_value.__enter__.return_value
        src.width, src.height = 200, 300
        src.verify.side_effect = Accepted
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"PIL": types.SimpleNamespace(Image=image)}):
            path = Path(folder) / "portrait.jpg"
            path.write_bytes(b"photo")
            for fmt in ("MPO", "JPEG", "WEBP", "PNG"):
                src.format = fmt
                with self.assertRaises(Accepted):
                    jobs.create(path)
            src.format = "TIFF"
            with self.assertRaises(ValueError):
                jobs.create(path)
            src.format = "MPO"
            src.width = src.height = 10000
            with self.assertRaises(ValueError):
                jobs.create(path)
