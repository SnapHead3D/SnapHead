"""SnapHead generates a realistic, editable 3D head from a single photo."""

import sys
import os
import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs as j
import setup_local as setup


def run():
    if len(sys.argv) == 5 and sys.argv[1] == "_worker":
        j.worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        return
    p = argparse.ArgumentParser(description=__doc__, prog="snaphead")
    p.add_argument("--version", action="version", version=j.VERSION)
    cmd = p.add_subparsers(dest="action", required=True)
    cmd.add_parser("doctor", help="Check installed runtime").add_argument("--full", action="store_true")
    for k in ["install", "uninstall"]:
        q = cmd.add_parser(
            k,
            help=(
                "Create CLI and optional Skill links"
                if k == "install"
                else "Remove CLI and requested Skill links, keeping projects"
            ),
        )
        for host in setup.HOSTS:
            q.add_argument("--" + host, action="store_true")
    cmd.add_parser("connect", help="Print optional host MCP registration command").add_argument(
        "host", choices=setup.HOSTS
    )
    cmd.add_parser("mcp", help="Start local stdio MCP")
    cmd.add_parser("capabilities", help="List sliders, preview views and file formats")
    q = cmd.add_parser(
        "build", help="Create a head from one portrait, or from several photos of the same person"
    )
    q.add_argument("--beard", choices=j.STYLES, default="auto")
    q.add_argument("photo", help="Path to a near-frontal portrait as JPEG, PNG, WebP or MPO")
    q.add_argument(
        "more_photos",
        nargs="*",
        metavar="more",
        help=f"Up to {j.MOST_PHOTOS - 1} more photos of the same person, such as both sides",
    )
    q.add_argument(
        "--brow-prior",
        type=float,
        default=0.34,
        help="Estimated brow strength under complete occlusion (0 to 0.65)",
    )
    q.add_argument(
        "--smile-fade",
        type=float,
        default=1.0,
        help="Extra smile shadow correction (0 to 1)",
    )
    q.add_argument("--keep-eyes", action="store_true", help="Preserve the initial eye texture")
    q.add_argument(
        "--box",
        type=int,
        nargs=4,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Face rectangle in upright image pixels",
    )
    q.add_argument(
        "--wait", action="store_true", help="Wait for the result and print model and review paths"
    )
    for k in [
        "status",
        "inspect",
        "history",
        "edit",
        "select",
        "resume",
        "export",
        "check",
    ]:
        q = cmd.add_parser(
            k,
            help={
                "status": "Show progress and output paths",
                "inspect": "Verify a version and list its preview images",
                "history": "List versions and the current selection",
                "edit": "Adjust head shape or facial hair in a new version",
                "select": "Switch the selected version",
                "resume": "Continue an interrupted job",
                "export": "Export the selected or specified version as GLB, OBJ, FBX or USDZ",
                "check": "Verify project files and show the model checksum",
            }[k],
        )
        q.add_argument("project")
        if k not in ["history", "edit"]:
            q.add_argument("--version", required=k == "select")
        if k == "edit":
            q.add_argument(
                "--guides", metavar="JSON", help="Replace beard guide settings. Use {} to clear them."
            )
            q.add_argument(
                "--region",
                action="append",
                default=[],
                metavar="ZONE.FIELD=VALUE",
                help="Absolute lip/chin/cheek/neck coverage or median length in mm. Set coverage=0 to clear.",
            )
            q.add_argument(
                "--groom",
                action="append",
                default=[],
                metavar="GROUP.CONTROL=VALUE",
                help="Absolute fiber setting, e.g. brow.left.density=0.8. Repeat to combine.",
            )
            q.add_argument("--expected", help="Expected parent GLB SHA-256")
            q.add_argument("--parent", required=True, help="Version to start from. The first is v001")
            q.add_argument(
                "--set",
                dest="changes",
                action="append",
                default=[],
                metavar="SLIDER=MM",
                help="For example jaw-width=-8. Added to what the parent has. Repeat for more sliders. See snaphead capabilities",
            )
            q.add_argument(
                "--keep",
                action="append",
                default=[],
                metavar="SLIDER",
                help="Hold a neighboring part in place, for example cheekbone-width. Repeat for more parts",
            )
        if k == "select":
            q.add_argument("--expected", required=True)
        if k in ["edit", "resume"]:
            q.add_argument(
                "--wait", action="store_true", help="Wait for the result and print model and review paths"
            )
        if k == "export":
            q.add_argument(
                "--format",
                choices=j.FORMATS,
                help="Defaults to the --out extension, or glb. The other formats keep quads.",
            )
            q.add_argument("--out", help="New file path outside the project folder")
    a = p.parse_args()
    k = a.action
    if k == "mcp":
        import protocol

        return protocol.serve()
    if k == "capabilities":
        import protocol

        return protocol.capabilities()
    if k == "doctor":
        return setup.doctor(a.full)
    if k == "connect":
        return setup.connect(a.host)
    if k in ["install", "uninstall"]:
        return setup.install([h for h in setup.HOSTS if getattr(a, h)], k == "uninstall")
    if k == "build":
        return j.create(
            a.photo, a.box, a.wait, a.brow_prior, a.smile_fade, a.keep_eyes, a.more_photos, a.beard
        )
    if k == "edit":
        items = {}
        for change in a.changes:
            name, _, mm = change.partition("=")
            j.require(name not in items, "Repeated slider " + name)
            try:
                items[name] = float(mm)
            except ValueError:
                j.require(False, f"Expected {name}=MILLIMETERS, for example jaw-width=-8")
        groom = {}
        for item in a.groom:
            lhs, sep, raw = item.partition("=")
            group, dot, key = lhs.rpartition(".")
            j.require(
                sep and dot and group and key and key not in groom.get(group, {}),
                "Expected distinct group.control=value",
            )
            groom.setdefault(group, {})[key] = float(raw)
        regions = {}
        for item in a.region:
            lhs, sep, raw = item.partition("=")
            zone, dot, key = lhs.partition(".")
            j.require(
                sep and dot and key not in regions.get(zone, {}), "Expected distinct region.field=value"
            )
            regions.setdefault(zone, {})[key] = float(raw)
        guides = None
        if a.guides is not None:

            def distinct(pairs):
                j.require(len(dict(pairs)) == len(pairs), "Duplicate guide key")
                return dict(pairs)

            guides = json.loads(a.guides, object_pairs_hook=distinct)
            j.require(isinstance(guides, dict), "Expected guide object")
        return j.edit(a.project, a.parent, items, a.keep, a.wait, groom, a.expected, regions, guides)
    if k == "resume":
        return j.resume(a.project, a.version, a.wait)
    if k == "history":
        return j.history(a.project)
    if k == "select":
        return j.select(a.project, a.version, a.expected)
    if k == "export":
        return j.export(a.project, a.version, a.out, a.format)
    if k == "check":
        r = j.inspect(a.project, a.version)
        return dict(project=a.project, version=r["version"], verified=True, sha256=r["sha256"])
    return getattr(j, k)(a.project, a.version)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        result = run()
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            if isinstance(result, dict) and result.get("state") == "failed":
                sys.exit(1)
    except Exception as e:
        print(
            json.dumps(dict(error=str(e), kind=type(e).__name__), ensure_ascii=False),
            file=sys.stderr,
        )
        sys.exit(2)
