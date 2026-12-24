from functools import lru_cache
import numpy as np
from core.constrained.bounds import Query
from .basis import chart, structure


@lru_cache(None)
def region():
    s = structure()
    (X, F) = chart()[:2]
    mask = s["allowed"].copy()
    (x, y, z) = X.T
    mask |= (abs(x) < 58) & (y > -44) & (y < 71) & (z > 53)
    tri = F[mask[F].any(1)]
    edges = np.unique(
        np.sort(np.r_[tri[:, :2], tri[:, 1:], tri[:, ::2]], axis=1), axis=0
    )
    return (tri, edges, Query(X, F, mask))


def norm(z):
    return np.linalg.norm(z, axis=-1)


def area(v):
    x = v - v.mean(1, keepdims=True)
    return norm(np.cross(x, np.roll(x, 1, axis=1)).sum(1)) * 0.5


def size(v, e):
    return norm(v[e[:, 0]] - v[e[:, 1]])


def raw(v):
    s = structure()
    (f, e, _) = region()
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    r = v[s["rims"]]
    return (
        n,
        norm(n),
        size(v, e),
        area(r),
        norm(r[:, :12] - r[:, 12:]),
        size(v, s["wall"]),
    )


def drift(a, b):
    (n, u, e, ar, width, h) = a
    (m, v, f, br, bw, t) = b
    return dict(
        area=float(np.min(v / u)),
        cos=float(np.min((m * n).sum(1) / (v * u))),
        strain=float(np.max(abs(f / e - 1))),
        opening=float(np.max(abs(br / ar - 1))),
        diameter=float(np.max(abs(bw / width - 1))),
        wall=float(np.min(t / h)),
        min_wall_mm=float(t.min()),
    )


def safe(r):
    return (
        r["area"] > 0.66
        and r["cos"] > 0.94
        and (r["strain"] < 0.235)
        and (r["opening"] < 0.085)
        and (r["diameter"] < 0.15)
        and (r["wall"] > 0.74)
    )
