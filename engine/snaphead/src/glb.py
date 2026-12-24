import json
import struct
import numpy as np

from pathlib import Path

VERSION = (Path(__file__).resolve().parents[3] / "VERSION").read_text().strip()
from head import normals


def linear(a):
    x = np.asarray(a, float) / 255.0
    return np.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


class Scene:
    def __init__(self):
        self.j = {
            "asset": {
                "version": "2.0",
                "generator": "SnapHead " + VERSION,
                "copyright": "ICT FaceKit Light, USC Institute for Creative Technologies. See ICT-LICENSE.",
            },
            "scene": 0,
            "scenes": [{"nodes": []}],
            "nodes": [],
            "meshes": [],
            "buffers": [],
            "bufferViews": [],
            "accessors": [],
            "materials": [],
            "textures": [],
            "images": [],
            "samplers": [{"wrapS": 33071, "wrapT": 33071}],
        }
        self.data = bytearray()

    def add(self, key, value):
        l = self.j[key]
        l.append(value)
        return len(l) - 1

    def view(self, b, target=None):
        self.data.extend(b"\x00" * (-len(self.data) % 4))
        v = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(b)}
        if target:
            v["target"] = target
        self.data.extend(b)
        return self.add("bufferViews", v)

    def accessor(self, a, typ="VEC3", bounds=False, indices=False):
        arr = np.ascontiguousarray(a, "<u4" if indices else "<f4")
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite glTF buffer")
        info = dict(
            bufferView=self.view(arr.tobytes(), 34963 if indices else 34962),
            componentType=5125 if indices else 5126,
            count=len(arr),
            type=typ,
        )
        if bounds:
            info.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
        return self.add("accessors", info)

    def texture(self, path):
        i = self.add(
            "images",
            dict(
                bufferView=self.view(path.read_bytes()),
                mimeType="image/png",
                name=path.stem,
            ),
        )
        return self.add("textures", dict(source=i, sampler=0))

    def part(
        self,
        name,
        v,
        f,
        tint=(255, 255, 255),
        tex=None,
        uv=None,
        colors=None,
        posed=None,
        N=None,
        N2=None,
        visible=True,
        rough=0.88,
    ):
        n = normals(v, f) if N is None else N
        weak = np.linalg.norm(n, axis=1) < 0.9
        n[weak] = [0, 1, 0]
        attr = dict(
            POSITION=self.accessor(v * 0.001, bounds=True), NORMAL=self.accessor(n)
        )
        if uv is not None:
            attr["TEXCOORD_0"] = self.accessor(uv * [1, -1] + [0, 1], "VEC2")
        if colors is not None:
            attr["COLOR_0"] = self.accessor(linear(colors))
        pbr = dict(
            roughnessFactor=rough,
            metallicFactor=0,
            baseColorFactor=linear(tint).tolist() + [1.0],
        )
        if tex is not None:
            pbr["baseColorTexture"] = dict(index=tex)
        mat = self.add(
            "materials", dict(name=name, pbrMetallicRoughness=pbr, doubleSided=True)
        )
        primitive = dict(
            attributes=attr,
            indices=self.accessor(f.reshape(-1), "SCALAR", indices=True),
            material=mat,
        )
        mesh = dict(name=name, primitives=[primitive])
        if posed is not None:
            n2 = normals(posed, f) if N2 is None else N2
            n2[np.linalg.norm(n2, axis=1) < 0.9] = [0, 1, 0]
            primitive["targets"] = [
                dict(
                    POSITION=self.accessor((posed - v) * 0.001, bounds=True),
                    NORMAL=self.accessor(n2 - n),
                )
            ]
            mesh.update(weights=[1.0], extras=dict(targetNames=["Reference"]))
        if visible:
            ix = self.add("nodes", dict(name=name, mesh=self.add("meshes", mesh)))
            self.j["scenes"][0]["nodes"].append(ix)

    def save(self, path):
        self.data.extend(b"\x00" * (-len(self.data) % 4))
        self.j["buffers"] = [dict(byteLength=len(self.data))]
        meta = json.dumps(self.j, separators=(",", ":")).encode()
        meta += b" " * (-len(meta) % 4)
        with path.open("wb") as h:
            h.write(
                struct.pack(
                    "<4sIIII",
                    b"glTF",
                    2,
                    28 + len(meta) + len(self.data),
                    len(meta),
                    1313821514,
                )
            )
            h.write(meta)
            h.write(struct.pack("<II", len(self.data), 5130562))
            h.write(self.data)
