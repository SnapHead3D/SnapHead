"""MCP stdio. No listener, shell commands, arbitrary file reads or image uploads."""

import sys
import json
from pathlib import Path
import jobs as j


def capabilities():
    return dict(
        version=j.VERSION,
        engine="local CPU",
        network="none",
        output="static ICT Light head",
        formats=j.FORMATS,
        sliders=j.sliders(),
        guides=j.guide_schema(),
        regional=dict(
            zones=j.REGIONS,
            ranges=j.TARGETS,
            units="coverage is a fraction of 3 mm root cells. mm is median arc length. Explicit coverage regenerates that zone. Zero clears it. In edited versions active includes styling and group overrides. Cells use the original bind.",
        ),
        facial_hair=dict(
            styles=j.STYLES,
            ranges=j.PARAMS,
            groups="Use inspect for fitted groups",
            units="Absolute multipliers except angle in degrees, warmth in log RGB and beard-only curl and flare in mm",
        ),
        slider_unit="Millimeters, added to the parent version. A width counts both sides together. With -left or -right only that side of the person moves, by the full amount. Changes under 0.25 mm are not reported.",
        views=j.VIEWS,
        photos=j.MOST_PHOTOS,
        scope="One near-frontal portrait, optionally with more photos of the same person. Static head with facial strands. No scalp hairstyle or accessories.",
        review="Open compare, close and lower to judge a head against the photo and its parent. Hidden surfaces are estimates.",
    )


ID = {"type": "string", "pattern": "^h-[a-f0-9]{16}$"}
VER = {"type": "string", "pattern": "^v[0-9]{3,6}$"}
base = {"project_id": ID, "version": VER}
TOOLS = {
    "capabilities": (
        capabilities,
        "List every slider with its effect, range and visible steps in millimeters, plus scope and file formats.",
        {},
        [],
    ),
    "build": (
        j.create,
        "Start a private local head project from one absolute image path. Returns immediately. Optional box after EXIF correction, L T R B.",
        {
            "photo": {
                "type": "string",
                "description": "Absolute local path on the host running SnapHead. Near-frontal.",
            },
            "more_photos": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": j.MOST_PHOTOS - 1,
                "description": "Absolute paths to more photos of the same person, such as both sides. Optional.",
            },
            "beard": {"type": "string", "enum": list(j.STYLES)},
            "brow_prior": {
                "type": "number",
                "minimum": 0,
                "maximum": 0.65,
                "description": "Estimated brow strength when both are hidden, 0 disables.",
            },
            "smile_fade": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": "Additional smile shadow reduction.",
            },
            "keep_eyes": {
                "type": "boolean",
                "description": "Keep original eye textures.",
            },
            "box": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
            },
        },
        ["photo"],
    ),
    "status": (
        j.status,
        "Query progress or error and paths. Defaults to latest version.",
        base,
        ["project_id"],
    ),
    "history": (
        j.history,
        "List revisions with parents and current selection.",
        {"project_id": ID},
        ["project_id"],
    ),
    "inspect": (
        j.inspect,
        "Check integrity and return local preview paths, geometric checks and warnings. No image bytes.",
        base,
        ["project_id"],
    ),
    "edit": (
        j.edit,
        "Edit head sliders or facial hair groups, or both, in a new version. The selected version stays selected.",
        dict(
            project_id=ID,
            parent=VER,
            guides=j.guide_schema(),
            regions={
                "type": "object",
                "minProperties": 1,
                "additionalProperties": False,
                "properties": {
                    z: {
                        "type": "object",
                        "minProperties": 1,
                        "additionalProperties": False,
                        "properties": {
                            k: {"type": "number", "minimum": a, "maximum": b}
                            for k, (a, b) in j.TARGETS.items()
                        },
                    }
                    for z in j.REGIONS
                },
            },
            groom={
                "type": "object",
                "minProperties": 1,
                "additionalProperties": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": False,
                    "properties": {
                        k: {"type": "number", "minimum": lo, "maximum": hi}
                        for k, (lo, hi) in j.PARAMS.items()
                    },
                },
                "description": "Absolute values by group, e.g. brow.left with density 0.8. See inspect.",
            },
            expected={"type": "string", "description": "Expected SHA-256 of parent GLB"},
            sliders={
                "type": "object",
                "minProperties": 1,
                "properties": {
                    k: {"type": "number", "minimum": -x, "maximum": x} for k, x in j.ranges().items()
                },
                "additionalProperties": False,
                "description": "Millimeters to add to the parent version, for example jaw-width -8. See capabilities.",
            },
            keep={
                "type": "array",
                "items": {"type": "string", "enum": list(j.ranges())},
                "description": "Neighboring parts to hold in place. Optional.",
            },
        ),
        ["project_id", "parent"],
    ),
    "select": (
        j.select,
        "Select or roll back to a verified version. expected must match the current selected version.",
        dict(**base, expected=VER),
        ["project_id", "version", "expected"],
    ),
    "resume": (
        j.resume,
        "Resume an interrupted or failed job from its last verified stage.",
        base,
        ["project_id"],
    ),
    "export": (
        j.export,
        "Export a checked static head to the project exports folder. Defaults to the selected version as GLB, which holds triangles. OBJ, FBX and USDZ keep quads.",
        dict(**base, format={"type": "string", "enum": list(j.FORMATS)}),
        ["project_id"],
    ),
}


def descriptions():
    return [
        dict(
            name="snaphead_" + k,
            description=desc,
            inputSchema=dict(
                type="object",
                properties=props,
                required=req,
                additionalProperties=False,
            ),
        )
        for k, (_, desc, props, req) in TOOLS.items()
    ]


def call(name, args):
    try:
        j.require(name.startswith("snaphead_") and name.removeprefix("snaphead_") in TOOLS, "Unknown tool")
        fn, _, props, req = TOOLS[name.removeprefix("snaphead_")]
        j.require(
            isinstance(args, dict) and set(req) <= args.keys() <= props.keys(),
            "Check arguments",
        )
        for k, v in args.items():
            if props[k]["type"] == "string":
                j.require(isinstance(v, str) and v, "Expected string for " + k)
        if "photo" in args:
            j.require(Path(args["photo"]).is_absolute(), "Use absolute local photo path")
            more = args.get("more_photos", [])
            j.require(
                isinstance(more, list) and all(isinstance(x, str) and Path(x).is_absolute() for x in more),
                "Use absolute local photo paths",
            )
        value = fn(**args)
        if isinstance(value, list):
            value = {"items": value}
        return dict(
            content=[dict(type="text", text=json.dumps(value, ensure_ascii=False))],
            structuredContent=value,
            isError=False,
        )
    except Exception as e:
        return dict(content=[dict(type="text", text=str(e))], isError=True)


def serve():
    versions = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
    for line in sys.stdin.buffer:
        req = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
                raise ValueError
            if "id" not in req:
                continue
            method = req["method"]
            params = req.get("params", {})
            res = dict(jsonrpc="2.0", id=req["id"])
            if method == "initialize":
                client = params.get("protocolVersion")
                res["result"] = dict(
                    protocolVersion=client if client in versions else versions[-1],
                    capabilities={"tools": {"listChanged": False}},
                    serverInfo=dict(name="snaphead", version=j.VERSION),
                )
            elif method == "tools/list":
                res["result"] = {"tools": descriptions()}
            elif method == "tools/call":
                res["result"] = call(params["name"], params.get("arguments", {}))
            elif method == "ping":
                res["result"] = {}
            else:
                res["error"] = dict(code=-32601, message="Method not found")
        except Exception:
            res = dict(
                jsonrpc="2.0",
                id=req.get("id") if isinstance(req, dict) else None,
                error=dict(code=-32700 if req is None else -32600, message="Invalid request"),
            )
        print(json.dumps(res, ensure_ascii=False, allow_nan=False), flush=True)
