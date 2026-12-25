"""Make a new version of a finished head with sliders. Textures and mesh layout stay those of the parent."""

import json
import shutil
import struct
import igl
import numpy as np
from core.dermis.export import readglb, tangents
from core.dermis.synthesis import load
from core.wholehead import show
from core.wholehead.agent import CLOSE
from headio.common import check, sha
from .shape import adjust

MAPS = ("base", "normal", "roughness", "occlusion")


def head(first, parent, out, sliders, keep):
    """The new shape, with the same files as the head stage of the first version."""
    v, f, g, tc = load(parent / "head")
    new, report = adjust(load(first / "head")[0], v, f, g, sliders, keep)
    out.mkdir()
    with np.load(parent / "head/form.npz") as form:
        np.savez_compressed(out / "form.npz", **{**form, "v": new, "new": new})
    for name in ("uv16.png", "detail.json", "photos.json"):
        if (parent / "head" / name).is_file():
            shutil.copyfile(parent / "head" / name, out / name)
    (out / "sliders.json").write_text(json.dumps(report, indent=2))
    for key, view in CLOSE.items():
        show.draw_view(new, f, tc, None, *view).save(out / f"whole-{key}.png")


def surfaces(doc, views, f, g):
    """For each mesh of the file, its attributes and the head vertex behind every one of its own."""
    for i, mesh in enumerate(doc["meshes"]):
        part = mesh["primitives"][0]
        at = {k: doc["accessors"][j] for k, j in part["attributes"].items()}
        index = np.frombuffer(views[doc["accessors"][part["indices"]]["bufferView"]], "<u4").reshape(-1, 3)
        source = np.full(at["POSITION"]["count"], -1)
        source[index] = f[g == i] if i < 5 else f[g >= 5]
        yield i, part, at, source


def positions(v, source):
    return (v[source] * 0.001).astype("<f4")


def skin(parent, rev):
    """The model file of the parent with the new surface."""
    out = rev / "skin"
    out.mkdir()
    for name in MAPS:
        if (parent / "skin" / (name + ".png")).is_file():
            shutil.copyfile(parent / "skin" / (name + ".png"), out / (name + ".png"))
    old, f, g, _ = load(parent / "head")
    new = load(rev / "head")[0]
    doc, views = readglb(parent / "skin/skin.glb")
    normals = igl.per_vertex_normals(new, f[g < 2])
    moved = np.zeros(len(new), bool)
    moved[np.unique(f[(old != new).any(1)[f].any(1)])] = True
    for i, part, at, source in surfaces(doc, views, f, g):
        view = at["POSITION"]["bufferView"]
        check(views[view] == positions(old, source).tobytes(), "The model file does not match its version")
        p = positions(new, source)
        views[view] = p.tobytes()
        at["POSITION"].update(min=p.min(0).tolist(), max=p.max(0).tolist())
        if i < 2:
            view = at["NORMAL"]["bufferView"]
            was = np.frombuffer(views[view], "<f4").reshape(-1, 3)
            n = normals[source]
            n = -n if np.median((n * was).sum(1)) < 0 else n
            views[view] = np.where(moved[source][:, None], n, was).astype("<f4").tobytes()
        if "TANGENT" in at:
            views[at["TANGENT"]["bufferView"]] = tangents(doc, views, part).tobytes()
    blob = bytearray()
    for view, data in zip(doc["bufferViews"], views, strict=True):
        view.update(byteOffset=len(blob), byteLength=len(data))
        blob += data + bytes(-len(data) % 4)
    doc["buffers"][0]["byteLength"] = len(blob)
    text = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    (out / "skin.glb").write_bytes(
        struct.pack("<4sIIII", b"glTF", 2, len(text) + len(blob) + 28, len(text), 0x4E4F534A)
        + text
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )
    verify(rev)
    (out / "receipt.json").write_text(json.dumps(dict(model=dict(export=sha(out / "skin.glb")))))


def verify(rev):
    """Read the file back: it holds the shape of this version and its textures."""
    v, f, g, _ = load(rev / "head")
    doc, views = readglb(rev / "skin/skin.glb")
    for _, _, at, source in surfaces(doc, views, f, g):
        check((source >= 0).all(), "Unused vertices")
        check(views[at["POSITION"]["bufferView"]] == positions(v, source).tobytes(), "Wrong surface")
        for key in at.keys() & {"NORMAL", "TANGENT"}:
            check(np.isfinite(np.frombuffer(views[at[key]["bufferView"]], "<f4")).all(), "Invalid " + key.lower())
    for texture, name in zip(doc["textures"], MAPS):
        image = views[doc["images"][texture["source"]]["bufferView"]]
        check(image == (rev / "skin" / (name + ".png")).read_bytes(), "Wrong texture " + name)
