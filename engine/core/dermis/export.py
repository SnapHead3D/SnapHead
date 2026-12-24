import json
import struct
import numpy as np
from .synthesis import unit
from headio.common import sha


def readglb(path):
    buf = path.read_bytes()
    (magic, version, length, size, typ) = struct.unpack_from("<4sIIII", buf)
    assert (magic, version, length, typ) == (b"glTF", 2, len(buf), 1313821514)
    d = json.loads(buf[20 : 20 + size])
    data = buf[size + 28 :]
    assert struct.unpack_from("<I4s", buf, 20 + size) == (len(data), b"BIN\x00")

    def get(v):
        offset = v.get("byteOffset", 0)
        return data[offset : offset + v["byteLength"]]

    return (d, [get(view) for view in d["bufferViews"]])


def tangents(doc, views, prim):
    def arr(i):
        a = doc["accessors"][i]
        return np.frombuffer(
            views[a["bufferView"]], {5126: "<f4", 5125: "<u4"}[a["componentType"]]
        )

    f = arr(prim["indices"]).reshape(-1, 3)
    (x, n, uv) = [
        arr(prim["attributes"][k]).reshape(-1, w).astype(float)
        for (k, w) in [("POSITION", 3), ("NORMAL", 3), ("TEXCOORD_0", 2)]
    ]
    (p, q, r) = x[f].transpose(1, 0, 2)
    (a, b, c) = uv[f].transpose(1, 0, 2)
    (e1, e2) = (q - p, r - p)
    (u, v) = (b - a, c - a)
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    T = unit(e1 * v[:, 1:] - e2 * u[:, 1:]) * np.sign(det[:, None])
    B = unit(e2 * u[:, :1] - e1 * v[:, :1]) * np.sign(det[:, None])
    ts = np.zeros_like(n)
    bs = np.zeros_like(n)
    for j in range(3):
        i = f[:, j]
        v1 = unit(x[f[:, (j + 1) % 3]] - x[i])
        v2 = unit(x[f[:, (j + 2) % 3]] - x[i])
        angle = np.arccos(np.clip((v1 * v2).sum(1), -1, 1))[:, None]
        np.add.at(ts, i, T * angle)
        np.add.at(bs, i, B * angle)
    ts = unit(ts - (ts * n).sum(1)[:, None] * n)
    assert np.allclose(np.linalg.norm(ts, axis=1), 1)
    hand = np.where((np.cross(n, ts) * bs).sum(1) < 0, -1.0, 1.0)
    return np.column_stack([ts, hand]).astype("<f4")


def export(src, dest):
    (doc, views) = readglb(src / "whole.glb")
    assert len(doc["images"]) == 1 and doc["images"][0]["bufferView"] == 0
    assert views[0] == (src / "newAtlas.png").read_bytes()
    views[0] = (dest / "base.png").read_bytes()
    doc["images"][0]["name"] = "BaseColor"
    for name in ["normal", "roughness", "occlusion"]:
        doc["textures"].append(dict(sampler=0, source=len(doc["images"])))
        doc["images"].append(
            dict(name=name, mimeType="image/png", bufferView=len(views))
        )
        views.append((dest / (name + ".png")).read_bytes())
        doc["bufferViews"].append(dict(buffer=0))
    for mat in doc["materials"]:
        if mat["name"] in ["Skin", "Scalp"]:
            mat["normalTexture"] = dict(index=1)
            mat["occlusionTexture"] = dict(index=3)
            mat["pbrMetallicRoughness"].update(
                roughnessFactor=1,
                metallicFactor=0,
                metallicRoughnessTexture=dict(index=2),
            )
    for mesh in doc["meshes"]:
        if mesh["name"] not in ["Skin", "Scalp"]:
            continue
        prim = mesh["primitives"][0]
        frame = tangents(doc, views, prim)
        prim["attributes"]["TANGENT"] = len(doc["accessors"])
        doc["accessors"].append(
            dict(
                bufferView=len(views), componentType=5126, count=len(frame), type="VEC4"
            )
        )
        doc["bufferViews"].append(dict(buffer=0, target=34962))
        views.append(frame.tobytes())
    blob = bytearray()
    for view, b in zip(doc["bufferViews"], views, strict=True):
        view.update(byteOffset=len(blob), byteLength=len(b))
        blob.extend(b)
        blob.extend(b"\x00" * (-len(blob) % 4))
    doc["buffers"][0]["byteLength"] = len(blob)
    j = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    j += b" " * (-len(j) % 4)
    path = dest / "skin.glb"
    path.write_bytes(
        struct.pack("<4sIIII", b"glTF", 2, len(j) + len(blob) + 28, len(j), 1313821514)
        + j
        + struct.pack("<I4s", len(blob), b"BIN\x00")
        + blob
    )
    return verify(src, dest)


def verify(src, dest):
    (a, old) = readglb(src / "whole.glb")
    (b, new) = readglb(dest / "skin.glb")
    assert old[1:] == new[1 : len(old)]
    assert b["accessors"][: len(a["accessors"])] == a["accessors"]
    for mesh in b["meshes"]:
        if mesh["name"] not in ["Skin", "Scalp"]:
            continue
        prim = mesh["primitives"][0]
        frame = prim["attributes"].pop("TANGENT")
        assert (
            new[b["accessors"][frame]["bufferView"]] == tangents(b, new, prim).tobytes()
        )
    for key in ["nodes", "scenes", "meshes", "samplers"]:
        assert a[key] == b[key]
    for i, key in enumerate(["base", "normal", "roughness", "occlusion"]):
        assert (
            new[b["images"][b["textures"][i]["source"]]["bufferView"]]
            == (dest / (key + ".png")).read_bytes()
        )
    for m0, m in zip(a["materials"], b["materials"], strict=True):
        if m["name"] in ("Skin", "Scalp"):
            assert m["normalTexture"]["index"] == 1
            assert m["occlusionTexture"]["index"] == 3
            assert m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] == 2
        else:
            assert m0 == m
    return dict(
        parent=sha(src / "whole.glb"),
        export=sha(dest / "skin.glb"),
        unchanged_views=len(old) - 1,
    )
