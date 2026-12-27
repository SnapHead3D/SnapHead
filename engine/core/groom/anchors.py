"""Map a fiber to a persistent triangle + barycentric coordinates on the actual head.
The acquisition mesh and its original UV atlas must not be re-indexed between edits.
"""
import numpy as np
from scipy.spatial import cKDTree

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)

def frame(tri):
    (a, b, c) = np.moveaxis(tri, 1, 0)
    u = unit(b - a)
    n = unit(np.cross(b - a, c - a))
    if np.any(np.linalg.norm(n, axis=1) < 0.99):
        raise ValueError('degenerate attachment triangle')
    return np.stack([u, np.cross(n, u), n], 1)

def move(x, no, faces, weight, v0, v1):
    """Rigid local frame per root, no change to width or strand length."""
    (src, dst) = (v0[faces], v1[faces])
    rot = frame(src).transpose(0, 2, 1) @ frame(dst)
    center = lambda t: (t * weight[:, :, None]).sum(1)[:, None]
    return ((x - center(src)) @ rot + center(dst), no @ rot)

class Skin:

    def __init__(self, v, f, g, tc):
        self.v = v
        self.faces = f[g == 0]
        self.tri = v[self.faces]
        self.tex = tc[g == 0] * [2560, 1824] - 0.5
        self.tree = cKDTree(self.tri.mean(1))

    def attach(self, x):
        (_, ix) = self.tree.query(x, k=16)
        (a, b, c) = np.moveaxis(self.tri[ix], 2, 0)
        dot = lambda a, b: (a * b).sum(-1)
        (u, v, q) = (b - a, c - a, x[:, None] - a)
        n = np.cross(u, v)
        det = dot(n, n)
        wb = dot(np.cross(q, v), n) / np.maximum(det, 1e-14)
        wc = dot(np.cross(u, q), n) / np.maximum(det, 1e-14)
        w = np.stack([1 - wb - wc, wb, wc], -1)
        score = lambda w: dot(q - w[:, :, 1:2] * u - w[:, :, 2:3] * v, q - w[:, :, 1:2] * u - w[:, :, 2:3] * v)
        dist = np.where(w.min(-1) >= 0, score(w), np.inf)
        for (j, (e, f)) in enumerate([(a, b), (b, c), (c, a)]):
            s = np.clip(dot(x[:, None] - e, f - e) / np.maximum(dot(f - e, f - e), 1e-10), 0, 1)
            h = np.zeros_like(w)
            h[:, :, j] = 1 - s
            h[:, :, (j + 1) % 3] = s
            d = score(h)
            w = np.where((d < dist)[:, :, None], h, w)
            dist = np.minimum(d, dist)
        dist[det < 1e-12] = np.inf
        k = (np.arange(len(x)), dist.argmin(1))
        ids = ix[k]
        weights = w[k]
        uv = (self.tex[ids] * weights[:, :, None]).sum(1)
        return (self.faces[ids], weights, uv, np.sqrt(dist[k]))
