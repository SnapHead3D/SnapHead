import sys
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "snaphead/src"))
import head
import look
import draw
from glb import Scene


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def camera(v, d):
    x = v[head.model().L]
    y = d["p"][head.I, :2]
    s = np.linalg.norm(y[36] - y[45]) / np.linalg.norm(x[36] - x[45])

    def unpack(q):
        return np.vstack(
            [
                q[3] * Rotation.from_rotvec(q[:3]).as_matrix().T * [1, -1, 1],
                [q[4], q[5], 0],
            ]
        )

    def cost(q):
        return (head.project(x, unpack(q))[:, :2] - y).ravel()

    t = np.mean(y - s * x[:, :2] * [1, -1], axis=0)
    fit = least_squares(cost, [0, 0, 0, s, *t], loss="soft_l1", f_scale=3 * s)
    return unpack(fit.x)


def surround(base, skin):
    m = head.model()
    v = base.copy()
    diff = skin - base[:9409]
    v[:9409] = skin
    (dist, index) = cKDTree(base[:9409]).query(base[9409:14062], k=8)
    w = 1 / (0.05 + dist**2)
    v[9409:14062] += ((w / w.sum(1, keepdims=True))[:, :, None] * diff[index]).sum(
        1
    ) * np.exp(-((dist[:, 0, None] / 32) ** 2))
    for lo, hi, j, k in [
        (14062, 21451, 48, 68),
        (21451, 23021, 42, 48),
        (23021, 24591, 36, 42),
    ]:
        v[lo:hi] += diff[m.L[j:k]].mean(0)
    assert np.array_equal(v[:9409], skin)
    return v


def scene(v, d, mat, path):
    m = head.model()
    n = head.normals(v, m.T[m.visible])
    (uv, ft) = look.mapping()
    eye_uv = look.eye_uv(d)
    sc = Scene()
    palette = np.zeros_like(v)
    for name, lo, hi, col in [
        ("Skin", 0, 9230, [255] * 3),
        ("Scalp", 9230, 11144, mat["skin"]),
        ("Socket", 11144, 14034, [63, 26, 25]),
        ("Gums", 14034, 17006, [151, 70, 67]),
        ("Teeth", 17006, 21496, [223, 202, 187]),
        ("Eyes", 21496, 24692, [255] * 3),
    ]:
        mask = (m.owner >= lo) & (m.owner < hi)
        f = m.T[mask]
        tex = coords = None
        if name == "Skin":
            (keys, inv) = np.unique(
                np.c_[f.ravel(), ft[mask].ravel()], axis=0, return_inverse=True
            )
            ids = keys[:, 0]
            coords = uv[keys[:, 1]]
            img = mat["clean"]
            tex = sc.texture(path.parent / "skin.png")
        else:
            (ids, inv) = np.unique(f.ravel(), return_inverse=True)
            if name == "Eyes":
                coords = eye_uv[ids]
                img = look.iris()
                tex = sc.texture(path.parent / "iris.png")
        if tex is not None:
            palette[ids] = draw.remap(img, draw.uvpix(coords, len(img))[:, None, :])[
                :, 0
            ]
        else:
            palette[ids[ids >= 9409]] = col
        sc.part(name, v[ids], inv.reshape(-1, 3), col, tex, coords, N=n[ids])
    sc.save(path)
    return palette.astype("uint8")
