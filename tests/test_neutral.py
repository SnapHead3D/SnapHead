"""Source-only packaging and argument checks, no portrait or runtime needed."""

from pathlib import Path
import hashlib, json, shutil, sys, unittest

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
        for name in ("ears", "eyes", "light", "skull"):
            self.assertIn(f"engine/core/wholehead/{name}.py", items)
        self.assertIn("lower", jobs.VIEWS)
        self.assertEqual(jobs.preview(Path("v001"), "lower"), Path("v001/preview/lower.jpg"))
        self.assertIn("0.4.0", jobs.COMPATIBLE)
        self.assertIn("notices/HUTUBS.md", items)
        files = {name for a in json.loads((ROOT / "installer/sources.json").read_bytes())
                 for name in a.get("files", {})}
        self.assertIn("engine/resources/skull/modes.npz", files)
        self.assertIn("engine/core/wholehead/tone.py", items)
        self.assertIn("engine/core/wholehead/lower.py", items)
        for name in ("solve", "shape", "place", "paint", "agent"):
            self.assertIn(f"engine/core/multiview/{name}.py", items)
        for name in ("fields", "shape", "camera", "picture", "agent"):
            self.assertIn(f"engine/core/sliders/{name}.py", items)
        self.assertIn("engine/resources/sliders.json", items)
        self.assertEqual(len(json.loads((ROOT / "engine/resources/lower/average.json").read_text())["values"]), 11248)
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

    def test_sliders(self):
        most = jobs.ranges()
        self.assertEqual(len(jobs.sliders()), 31)
        self.assertEqual(most["head-width-left"], most["head-width"])
        self.assertNotIn("head-depth-left", most)
        self.assertEqual(most["jaw-width-left"], most["jaw-width"])
        self.assertNotIn("chin-length-left", most)
        for name, row in jobs.sliders().items():
            self.assertLess(0, row["just_visible"], name)
            self.assertLess(row["just_visible"], row["clearly_visible"], name)
            self.assertLessEqual(row["clearly_visible"], row["range"][1], name)
            for guide in ("GUIDE.md", "GUIDE.zh-CN.md"):
                lines = (ROOT / guide).read_text(encoding="utf-8").splitlines()
                line = next(x for x in lines if x.startswith(f"| `{name}`"))
                self.assertIn(f"| ±{row['range'][1]} | {row['clearly_visible']} |", line)
                self.assertEqual("*" in line, "one_side" in row, name)
        shown = protocol.TOOLS["edit"][2]["sliders"]["properties"]
        self.assertEqual({k: v["maximum"] for k, v in shown.items()}, most)

    def test_edits(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        def plan(rev, final=True):
            return jobs.load(rev / "plan.json")

        with TemporaryDirectory() as folder, patch.object(jobs, "STORE", Path(folder).resolve() / "store"):
            photo = Path(folder) / "0.jpg"
            photo.write_bytes(b"photo")
            with patch.object(jobs, "readable", Path), patch.object(jobs, "resume", lambda p, v, wait: jobs.STORE / p / v):
                key = jobs.create(photo).parent.name
                parent=jobs.STORE / key / "v001"
                (parent/"groom").mkdir()
                jobs.write(parent/"groom/receipt.json", {"groups":{"brow.left":{"count":55}}})
                with patch.object(jobs, "verify", plan):
                    rev = jobs.edit(key, "v001", {"jaw-width": -8}, ["cheekbone-width"])
                    self.assertEqual(rev.name, "v002")
                    self.assertEqual(jobs.stages(rev), ["head", "skin", "groom", "preview"])
                    for bad in [{"brow.left":{"density":1.36}}, {"brow.left":{"tone":True}}, {"lash.left":{"length":1}}]:
                        with self.assertRaises(ValueError):
                            jobs.edit(key,"v001",groom=bad)
                    next_rev=jobs.edit(key,"v001",groom={"brow.left":{"density":.6}})
                    self.assertEqual(plan(next_rev)["groom"]["brow.left"]["density"],.6)
                    self.assertEqual(plan(parent)["groom"],{})
                    self.assertEqual(plan(rev)["parent"], "v001")
                    for wrong in ({}, {"chin": "full"}, {"jaw-width": 13}, {"jaw-width": True}, {"jaw-width": float("nan")}, {"jaw": 1}):
                        with self.assertRaises(ValueError):
                            jobs.edit(key, "v001", wrong)
                    for keep in (["jaw"], ["jaw-width"], "jaw"):
                        with self.assertRaises(ValueError):
                            jobs.edit(key, "v001", {"jaw-width": -8}, keep)

    def test_several_photos(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        with TemporaryDirectory() as folder, patch.object(jobs, "STORE", Path(folder).resolve() / "store"):
            photos = []
            for i in range(jobs.MOST_PHOTOS + 1):
                photos.append(Path(folder) / f"{i}.jpg")
                photos[-1].write_bytes(b"photo %d" % i)
            with patch.object(jobs, "readable", Path), patch.object(jobs, "resume", lambda p, v, wait: jobs.STORE / p / v):
                rev = jobs.create(photos[0], more_photos=[str(p) for p in photos[1:3]])
                self.assertEqual((rev.parent / "input-3").read_bytes(), b"photo 2")
                self.assertEqual(jobs.stages(rev)[:4], ["crop", "vector", "views", "head"])
                # An edit made with 0.3.0 or earlier repeats all steps except those that prepare the photos.
                shutil.copytree(rev, rev.parent / "v002")
                self.assertEqual(jobs.stages(rev.parent / "v002")[:2], ["vector", "head"])
                jobs.verify(rev, final=False)
                (rev.parent / "input-2").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Photo 2 has changed"):
                    jobs.verify(rev, final=False)
                self.assertNotIn("views", jobs.stages(jobs.create(photos[0])))
                with self.assertRaisesRegex(ValueError, "twice"):
                    jobs.create(photos[0], more_photos=[photos[0]])
                for wrong in (photos[1:], "one.jpg", [1]):
                    with self.assertRaisesRegex(ValueError, "up to 5 photos"):
                        jobs.create(photos[0], more_photos=wrong)
        result = protocol.call("snaphead_build", dict(photo="/a.jpg", more_photos=["b.jpg"]))
        self.assertTrue(result["isError"])
        self.assertIn("absolute", json.dumps(result))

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

    def test_export_formats(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        prop = protocol.TOOLS["export"][2]["format"]
        self.assertEqual(prop["enum"], list(jobs.FORMATS))
        with TemporaryDirectory() as folder, patch.object(jobs, "STORE", Path(folder).resolve() / "store"):
            rev = jobs.STORE / ("h-" + "0" * 16) / "v001"
            (rev / "skin").mkdir(parents=True)
            jobs.write(rev/"plan.json", {"version":"0.5.0"})
            (rev / "skin/skin.glb").write_bytes(b"model")
            jobs.write(rev.parent / "project.json", dict(selected="v001"))
            out = Path(folder) / "head.fbx"

            def make(command, **_):
                folder, stem, kind = command[-3:]
                (Path(folder) / f"{stem}.{kind}").write_bytes(b"mesh")
                (Path(folder) / f"{stem}_base.png").write_bytes(b"image")
                return jobs.subprocess.CompletedProcess(command, 0, '{"quads": 1}\n', "")

            move = Path.replace

            def same_folder(src, dst):
                # Landlock before Linux 5.19 refuses every move between folders.
                self.assertEqual(src.parent, Path(dst).parent)
                return move(src, dst)

            export = lambda **k: jobs.export(rev.parent.name, **k)
            with patch.object(jobs, "verify"), patch.object(jobs.subprocess, "run", make), patch.object(Path, "replace", same_folder):
                self.assertEqual(export()["format"], "glb")
                result = export(output=str(out))
                self.assertEqual(result["format"], "fbx")
                self.assertEqual({Path(f).name for f in result["files"]}, {"head.fbx", "head_base.png"})
                self.assertEqual(result["mesh"], {"quads": 1})
                # Another format of the same head reuses its maps, other files are never replaced.
                self.assertEqual(export(output=str(out.with_suffix(".obj")))["format"], "obj")
                (Path(folder) / "face_base.png").write_bytes(b"unrelated")
                with self.assertRaisesRegex(ValueError, "face_base.png"):
                    export(output=str(Path(folder) / "face.fbx"))
                self.assertFalse((Path(folder) / "face.fbx").exists())
                self.assertEqual((Path(folder) / "face_base.png").read_bytes(), b"unrelated")
                for options, message in [
                    (dict(output=str(out)), "already exists"),
                    (dict(output=str(out.with_suffix(".stl"))), "Choose an output format"),
                    (dict(output=str(out.with_suffix(".obj")), format="usdz"), "Expected .usdz"),
                    (dict(output=str(jobs.STORE / "head.obj")), "outside the project store"),
                ]:
                    with self.assertRaisesRegex(ValueError, message):
                        export(**options)
                # The default location belongs to the project, so repeated exports replace it.
                self.assertEqual(export(format="obj"), export(format="obj"))

    def test_upgrade_moves_skill_links(self):
        import os
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import setup_local as setup

        with TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            old, new = base / "opt/0.1.0", base / "opt/0.2.0"
            for release in (old, new):
                (release / "skills/snaphead").mkdir(parents=True)
                (release / "snaphead").touch()
            env = dict(HOME=str(base), CLAUDE_CONFIG_DIR=str(base / ".claude"))
            claude = base / ".claude/skills/snaphead"
            shared = base / ".agents/skills/snaphead"
            with patch.object(setup, "doctor"), patch.dict(os.environ, env):
                with patch.object(setup, "ROOT", old):
                    setup.install(["claude"])
                with patch.object(setup, "ROOT", new), patch.dict(os.environ, SNAPHEAD_SWITCH_FROM=str(old)):
                    setup.install([])
            self.assertEqual(claude.resolve(), new / "skills/snaphead")
            self.assertEqual((base / ".local/bin/snaphead").resolve(), new / "snaphead")
            self.assertFalse(shared.exists())

    def test_deepseek_harness(self):
        import os
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import setup_local as setup

        self.assertEqual(setup.paths(["dsh"]), setup.paths(["codex"]))
        with TemporaryDirectory() as folder:
            env = dict(HOME=str(Path(folder) / "it's me"))
            with patch.dict(os.environ, env):
                os.environ.pop("DSH_HOME", None)
                result = setup.connect("dsh")
                self.assertEqual(result["file"], env["HOME"] + "/.dsh/profiles/web/cordis.patch.yml")
                os.environ["DSH_HOME"] = folder
                self.assertTrue(setup.connect("dsh")["file"].startswith(folder + "/profiles/"))
                with patch.object(setup, "ROOT", Path(env["HOME"])):
                    self.assertIn("it''s me/snaphead', args: [mcp]", setup.connect("dsh")["entry"])

    def test_status_without_write_access(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        with TemporaryDirectory() as folder:
            rev = Path(folder)
            self.assertFalse(jobs.working(rev))
            self.assertFalse((rev / ".lock").exists())
            with jobs.acquire(rev):
                self.assertTrue(jobs.working(rev))
            opened = Path.open
            with patch.object(Path, "open", lambda p, mode="r", *a, **k: self.assertEqual(mode, "rb") or opened(p, mode, *a, **k)):
                self.assertFalse(jobs.working(rev))

    def test_compatible_projects(self):
        self.assertLess({"0.1.0", "0.2.0", "0.2.1", "0.2.2", "0.3.0"}, set(jobs.COMPATIBLE))
        self.assertIn(jobs.VERSION, jobs.COMPATIBLE)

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
