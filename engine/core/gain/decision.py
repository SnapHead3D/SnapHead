from functools import lru_cache
import numpy as np
from .field import atlas, skin
from core.constrained.bounds import Query
from core.noserig.guard import drift, raw, safe


@lru_cache(None)
def collisions():
    (X, F) = atlas()[:2]
    return Query(X, F, np.ones(len(X), dtype=bool))


def lip_mask():
    X = atlas()[0]
    (x, y, z) = X.T
    dist = np.sqrt(
        np.maximum(abs(x) - 24, 0) ** 2
        + np.maximum(abs(y + 34) - 5, 0) ** 2
        + np.maximum(92 - z, 0) ** 2
    )
    a = np.clip(dist / 19, 0.0, 1.0)
    return (a * a * (3 - 2 * a))[:, None]


def transported(source, delta):
    from scipy.sparse import csr_matrix
    from scipy.ndimage import gaussian_filter

    a = lip_mask()
    p = (source - source.min(0)) / 4.0 + 1
    m = p.max(0).astype(int) + 3
    i = p.astype(int)
    corners = np.array(np.unravel_index(np.arange(8), (2, 2, 2))).T
    col = np.ravel_multi_index((i[:, None] + corners).transpose(2, 0, 1), m)
    weights = np.prod(1 - abs(p[:, None] - i[:, None] - corners), axis=2)
    G = csr_matrix(
        (weights.ravel(), (np.arange(len(p)).repeat(8), col.ravel())),
        shape=(len(p), np.prod(m)),
    )
    grid = (G.T @ np.c_[delta, np.ones(len(delta))]).reshape(*m, 4)
    transfer = G @ gaussian_filter(grid, (0.8, 0.8, 0.8, 0)).reshape(-1, 4)
    u = transfer[:, :3] / transfer[:, 3:]
    return a * u + (1 - a) * u[a[:, 0] == 0].mean(0)


def certify(z, g):
    F = atlas()[1]
    source = skin(z)
    Q = collisions()
    pre = Q(source)
    ref = raw(source)

    def vector(x):
        (a, b, c) = x[F].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    base = vector(source)
    direct = skin(z, g) - source
    smoothed = transported(source, direct)
    for scale, mode in [(1.0, "direct")] + [
        (a, "transport") for a in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)
    ]:
        v = source + scale * (direct if mode == "direct" else smoothed)
        r = drift(ref, raw(v))
        u = vector(v)
        r["folds"] = int(np.sum((u * base).sum(1) <= 0))
        r["area_ratio"] = float(
            np.min(np.linalg.norm(u, axis=1) / np.linalg.norm(base, axis=1).clip(1e-10))
        )
        if safe(r) and r["folds"] == 0 and (r["area_ratio"] > 0.5):
            if all((not Q(source + t * (v - source)) - pre for t in (1.0, 0.5))):
                return (v, dict(scale=scale, mode=mode, existing=len(pre), new=0, **r))
    raise ValueError("Invalid input mesh")
