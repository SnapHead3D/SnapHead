"""Offline tests for a source checkout. No downloads or account access."""

import hashlib, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "installer"))
from fetch import fetch, digest
from assemble import path_under
from install import HOSTS, SHARED, safe_version, github_slug


class InstallTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.payload = b"an immutable file"
        self.spec = dict(
            sha256=hashlib.sha256(self.payload).hexdigest(),
            key="example",
            bytes=len(self.payload),
            url="https://example.org/model",
        )
        self.path = self.root / self.spec["sha256"]

    def test_offline_and_cache(self):
        with patch("fetch.subprocess.run", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                fetch(self.spec, self.root, True)
            self.path.write_bytes(self.payload)
            self.assertEqual(fetch(self.spec, self.root, True), self.path)
            self.path.write_bytes(b"x" * len(self.payload))
            with self.assertRaises(ValueError):
                fetch(self.spec, self.root, True)

    def test_resume(self):
        part = self.path.with_suffix(".part")
        part.write_bytes(self.payload[:3])

        def download(args):
            self.assertIn("-C", args)
            with part.open("ab") as f:
                f.write(self.payload[3:])
            return type("Response", (), dict(returncode=0))

        with patch("fetch.subprocess.run", side_effect=download):
            self.assertEqual(fetch(self.spec, self.root, False), self.path)
            self.assertEqual(self.path.read_bytes(), self.payload)
            self.assertFalse(part.exists())

    def test_reject_bad_release(self):
        source = self.root / "model"
        source.write_bytes(b"x" * len(self.payload))
        with self.assertRaises(ValueError):
            fetch(self.spec, self.root, True, source)
        self.assertFalse(self.path.exists())

    def test_hosts_known_to_earlier_releases(self):
        self.assertLessEqual({SHARED.get(k, k) for k in HOSTS}, {"codex", "opencode", "claude"})

    def test_path_validation(self):
        for k in ["../file", "/invalid/entry", "folder/../../outside"]:
            with self.assertRaises(ValueError):
                path_under(self.root, k)
            with self.assertRaises(ValueError):
                safe_version(k)
            self.assertIsNone(github_slug(k))

    def test_application(self):
        for key, value in json.loads(
            (ROOT / "installer/application.json").read_bytes()
        ).items():
            self.assertEqual(digest(path_under(ROOT, key)), value, key)

    def test_lock(self):
        entries = json.loads((ROOT / "installer/sources.json").read_bytes())
        for row in entries:
            self.assertRegex(row["sha256"], "^[0-9a-f]{64}$")
            self.assertGreater(row["bytes"], 0)
            if row["kind"] == "release":
                self.assertLess(row["bytes"], 2**31)
                self.assertIn("files", row)
            else:
                self.assertTrue(row["url"].startswith("https://"))
        self.assertEqual(len(entries), len({x["sha256"] for x in entries}))


if __name__ == "__main__":
    unittest.main()
