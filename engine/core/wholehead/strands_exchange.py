"""Read the facial strand meshes from the revision's delivered groom GLB."""
import json
import struct
import numpy as np

NAMES = {"Eyebrow left", "Eyebrow right", "Eyelashes left", "Eyelashes right", "Beard"}


def read(path):
    if not path.is_file():
        return []
    data = path.read_bytes()
    if data[:4] != b"glTF" or struct.unpack_from("<I", data, 4)[0] != 2:
        raise ValueError("Invalid groom GLB")
    size, kind = struct.unpack_from("<II", data, 12)
    j = json.loads(data[20:20 + size])
    start = 20 + size
    length, kind = struct.unpack_from("<II", data, start)
    if kind != 0x004E4942:
        raise ValueError("Groom GLB has no binary buffer")
    binary = data[start + 8:start + 8 + length]

    def array(index):
        a = j["accessors"][index]
        if "sparse" in a:
            raise ValueError("Sparse groom accessors are unsupported")
        view = j["bufferViews"][a["bufferView"]]
        if view.get("buffer", 0) != 0:
            raise ValueError("External groom buffer is unsupported")
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride", width * dtype.itemsize)
        out = np.ndarray((a["count"], width), dtype, binary, offset, (stride, dtype.itemsize)).copy()
        if a.get("normalized") and dtype.kind == "u":
            out = out.astype(float) / np.iinfo(dtype).max
        return out

    result = []
    for node in j.get("nodes", []):
        if "mesh" not in node:
            continue
        mesh = j["meshes"][node["mesh"]]
        name = mesh.get("name", node.get("name", ""))
        if name not in NAMES:
            continue
        # The delivered groom uses world-space coordinates. Reject transformed inputs
        # rather than silently moving fibers relative to the head.
        if any(k in node for k in ("matrix", "translation", "rotation", "scale")):
            raise ValueError("Transformed facial strand nodes are unsupported")
        for i, p in enumerate(mesh["primitives"]):
            if p.get("mode", 4) != 4:
                raise ValueError("Facial strands must be triangle meshes")
            a = p["attributes"]
            v, n, c = (array(a[k]) for k in ("POSITION", "NORMAL", "COLOR_0"))
            f = array(p["indices"]).reshape(-1, 3).astype(int)
            if not f.size:
                continue
            if n.shape != v.shape or len(c) != len(v):
                raise ValueError("Invalid facial strand attributes")
            if not all(np.isfinite(x).all() for x in (v, n, c)) or f.min() < 0 or f.max() >= len(v):
                raise ValueError("Invalid facial strand geometry")
            result.append(dict(name=name if len(mesh["primitives"]) == 1 else f"{name} {i}",
                               v=v.astype(float), n=n.astype(float), c=c[:, :3].astype(float), f=f))
    return result


def srgb(colors):
    return np.clip(np.where(colors <= 0.0031308, colors * 12.92,
                            1.055 * np.maximum(colors, 0) ** (1 / 2.4) - 0.055), 0, 1)
