import json
import struct
import numpy as np
from PIL import Image
import cv2
from .atlas import head, sha
from core.skin.material import lab
from .rest import contact_test


def inspect(k, *, folder=None, inputs=None):
    assert folder is not None
    (old, src, name, _, _) = inputs
    d = np.load(folder / "form.npz")
    (v, f, g, new) = [d[key] for key in ["v", "f", "g", "new"]]
    assert np.array_equal(v[: len(old)], old)
    assert np.array_equal(new[14062:24591], old[14062:24591])
    path = folder / "whole.glb"
    buf = path.read_bytes()
    (magic, version, length, count, typ) = struct.unpack_from("<4sIIII", buf)
    assert (magic, version, length, typ) == (b"glTF", 2, len(buf), 1313821514)
    doc = json.loads(buf[20 : 20 + count])

    def view(i):
        data = doc["bufferViews"][i]
        a = data.get("byteOffset", 0) + 28 + count
        return buf[a : a + data["byteLength"]]

    def arr(i):
        ac = doc["accessors"][i]
        return np.frombuffer(
            view(ac["bufferView"]), {5125: "<u4", 5126: "<f4"}[ac["componentType"]]
        )

    assert (
        len(doc["images"]) == 1
        and view(doc["images"][0]["bufferView"])
        == (folder / "newAtlas.png").read_bytes()
    )
    corner = (
        np.array(Image.open(folder / "uv16.png"))
        .reshape(-1, 3)[: f.size * 2, :2]
        .astype(int)
    )
    uv = (corner[0::2] * 256 + corner[1::2]).reshape(-1, 3, 2) / 65535
    assert len(uv) == len(f) and np.isfinite(new).all()
    for i, label in enumerate(["Skin", "Scalp", "Socket", "Gums", "Teeth", "Eyes"]):
        mesh = doc["meshes"][i]
        assert mesh["name"] == label
        m = mesh["primitives"][0]
        idx = arr(m["indices"]).reshape(-1, 3)
        x = arr(m["attributes"]["POSITION"]).reshape(-1, 3)[idx]
        tc = arr(m["attributes"]["TEXCOORD_0"]).reshape(-1, 2)[idx]
        sel = g == i if i < 5 else g >= 5
        assert np.array_equal(x, (new[f[sel]] * 0.001).astype("f"))
        assert np.max(np.abs(tc - uv[sel])) < 1e-06
        assert (
            doc["materials"][m["material"]]["pbrMetallicRoughness"]["baseColorTexture"][
                "index"
            ]
            == 0
        )
    inter = np.intersect1d(f[g == 0], f[g == 1])
    assert len(inter) > 200

    def coords(i):
        p = np.zeros((len(v), 2))
        p[f[g == i]] = uv[g == i]
        return p[inter]

    tex = np.asarray(Image.open(folder / "newAtlas.png"))

    def samples(x):
        pix = (x * tex.shape[1::-1] - 0.5).astype("f")
        return lab(cv2.remap(tex, pix[:, None, :], None, cv2.INTER_LINEAR)[:, 0])

    gap = np.linalg.norm(samples(coords(0)) - samples(coords(1)), axis=1)

    hits, _, _ = contact_test(f, g, new)
    assert not hits(new)
    assert d["expression"].shape == (53,) and not d["expression"].any()
    return dict(
        parent=sha(src / (name + ".glb")),
        whole=sha(path),
        form=sha(folder / "form.npz"),
        vertices=len(new),
        faces=len(f),
        chart_join=len(inter),
        chart_deltaE=[float(j) for j in np.percentile(gap, [50, 95, 100])],
        static_neutral=True,
        external_contacts=0,
    )
