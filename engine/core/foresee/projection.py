import cv2
import numpy as np
from functools import lru_cache
from core.transfer.bridge import core, align, surface, bary, weights, zones, template
from .source import check, sha, out

SFACE = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"


@lru_cache(None)
def recognizer():
    p = out / "external/sface.onnx"
    check(sha(p) == SFACE, "SFace weight mismatch")
    return cv2.FaceRecognizerSF.create(str(p), "")


@lru_cache(None)
def correspondence():
    (X, F) = template()[:2]
    (G, gf, _, _, _, idx) = core()
    mean = align(G, X)
    (tri, w) = weights()[3:5]
    registered = (mean[tri] * w[:, :, None]).sum(1)
    (d, j, q) = surface(registered, F, mean[idx])
    ids = F[j]
    z = zones(mean[idx])[:, 1:]
    mask = (
        (np.arange(len(idx)) < 663)
        & (d < 4)
        & (z.sum(1) > 0.06)
        & np.isin(idx, np.unique(gf))
    )
    return (ids, bary(q, registered[ids]), z * mask[:, None])


def project(v, cam):
    (R, t, f, c) = cam
    xyz = v @ R.T + t
    return xyz[..., :2] / np.maximum(xyz[..., 2:], 1) * f + c


def affine(p):
    x = np.array([p[36:42].mean(0), p[42:48].mean(0), p[30], p[48], p[54]])
    t = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ]
    )
    a = x - x.mean(0)
    (u, s, v) = np.linalg.svd(a.T @ (t - t.mean(0)))
    A = u @ v * s.sum() / (a * a).sum()
    return np.vstack([A, t.mean(0) - x.mean(0) @ A]).T


def embed(bgr):
    imgs = [bgr, cv2.flip(bgr, 1)]
    x = np.stack([recognizer().feature(im).ravel().copy() for im in imgs]).astype(float)
    return x / np.maximum(1e-09, np.linalg.norm(x, axis=1, keepdims=True))
