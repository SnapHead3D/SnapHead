"""Validation for facial hair requests. No runtime, network or photo needed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import jobs
import protocol


class RegionalTests(unittest.TestCase):
    def test_existing_projects(self):
        self.assertIn("0.6.0", jobs.COMPATIBLE)
        self.assertNotIn("99.0.0", jobs.COMPATIBLE)

    def test_schema(self):
        schema = next(
            x for x in protocol.descriptions() if x["name"] == "snaphead_edit"
        )["inputSchema"]["properties"]
        self.assertEqual(schema["guides"], jobs.guide_schema())
        self.assertEqual(set(schema["regions"]["properties"]), set(jobs.REGIONS))
        self.assertIn("0.5.1", jobs.COMPATIBLE)

    def test_separate_patch(self):
        patch = {"soul": {"mm": 7, "width": 18, "count": 320}}
        jobs.validate_guides(patch, {"lip": {"coverage": 0.5}})
        with self.assertRaises(ValueError):
            jobs.validate_guides(patch, {"chin": {"mm": 12}})

    def test_invalid_guides(self):
        for guide in [
            {"soul": {"mm": 7, "width": 18, "count": 0.5}},
            {"lift": True},
            {"sweep": float("nan")},
            {"breadth": 8},
            {"bridge": 3.5},
            {"pigment": [10, 20, 30]},
            {"preserve_arc": True},
            {"radius": {"soul": 0}},
            {"radius": {"jaw": float("inf")}},
            {"unknown": 1},
        ]:
            with self.subTest(guide=guide), self.assertRaises(ValueError):
                jobs.validate_guides(guide, {})
        with self.assertRaises(ValueError):
            jobs.validate_guides({"sweep": 16}, {"lip": {"coverage": 0}})

    def test_tips(self):
        jobs.validate_guides(
            {"sweep": 14, "lift": 8, "preserve_arc": True, "pigment": [132, 65, 25]},
            {"lip": {"coverage": 0.7}},
        )

    def test_conflicts_before_project_lookup(self):
        for settings in [
            dict(regions={"lip": {"coverage": 0, "mm": 6}}),
            dict(
                regions={"chin": {"coverage": 0.5}}, groom={"beard.gap": {"tone": 1.1}}
            ),
            dict(regions={"neck": {"coverage": 1.01}}),
            dict(regions={"cheek": {"mm": False}}),
        ]:
            with (
                self.subTest(settings=settings),
                self.assertRaisesRegex(ValueError, "empty zone|region target|Invalid"),
            ):
                jobs.edit("unused", "v001", **settings)
