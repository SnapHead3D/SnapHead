from functools import lru_cache
import numpy as np
from core.transfer.bridge import align, core
from core.gtlab.protocol import chart
from core.personal.validation import check

indices = dict(
    ict=[4857, 4864, 5322, 978],
    gmr=[12296, 8110, 1982, 12321],
)


@lru_cache(None)
def template(key):
    (X, F) = chart()[:2]
    if key == "ict":
        return (X, F)
    return (align(core()[0], X), core()[1])


@lru_cache(None)
def layout(key):
    (v, f) = template(key)
    n = len(v)
    (x, y, z) = v.T
    outside = (
        ((np.abs(x) > 29) | (y > 52) | (y < -29))
        & (np.abs(x) < 56)
        & (z > 65)
        & (y > -62)
        & (y < 72)
    )
    stable = np.intersect1d(np.unique(f), np.where(outside)[0])
    check(len(stable) > 100, "insufficient stable face")
    W = np.zeros((4, n))
    for i, j in enumerate(indices[key]):
        members = np.unique(f[(f == j).any(1)])
        w = np.exp(-0.5 * np.sum((v[members] - v[j]) ** 2, 1) / 1.75**2)
        W[i, members] = w / w.sum()
    return (stable, W)
