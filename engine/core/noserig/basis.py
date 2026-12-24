from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from core.nasal.anchors import chart, layout
from core.transfer.bridge import model
from core.personal.validation import check

RIM = np.array(
    [
        4578,
        4797,
        4807,
        5011,
        4974,
        4576,
        4621,
        4932,
        4619,
        4601,
        4915,
        4604,
        4603,
        4951,
        4988,
        4614,
        4613,
        4615,
        4616,
        4617,
        4618,
        4625,
        4760,
        4787,
    ]
)


@lru_cache(None)
def structure():
    (X, F, N, *_) = chart()
    (x, y, z) = X.T
    E = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, ::2]], axis=1), axis=0)
    (q, mirror) = cKDTree(X).query(X * [-1.0, 1.0, 1.0])
    check(q[RIM].max() < 1e-05, "asymmetric rims")
    rings = np.array([RIM, mirror[RIM]])
    inner = []
    for j, r in enumerate(rings):
        check(
            all((np.any(np.all(np.isin(E, p), 1)) for p in zip(r, np.roll(r, 1)))),
            "broken rim loop",
        )
        edge = E[~np.isin(E, r).any(1)]
        adj = sparse.csr_matrix((np.ones(len(edge)), edge.T), shape=(len(X),) * 2)
        (_, cc) = connected_components(adj, directed=False)
        ids = np.where(cc == cc[[4818, 5282][j]])[0]
        check(len(ids) == 241, "different nasal passage topology")
        inner.append(ids)
    inner = np.stack(inner)
    check(len(set(inner[0]) & set(inner[1])) == 0, "merged passage")
    inside = np.isin(np.arange(len(X)), inner)
    m = model()
    objects = m.T[
        (m.owner >= 9230) & (m.owner < 11144) | np.isin(m.tag, [1, 2, 3, 4])
    ].ravel()
    eye = np.minimum(*[np.linalg.norm(X - [s * 31, 34, 80], axis=1) for s in [-1, 1]])
    lock = np.unique(
        np.r_[m.L[36:], objects[objects < len(X)], F[(eye[F] < 23).any(1)].ravel()]
    )
    allowed = (abs(x) < 33) & (y > -22) & (y < 63) & (z > 65)
    allowed[lock] = False
    allowed &= cKDTree(X[lock]).query(X)[0] > 2.6
    check(allowed[np.r_[inner.ravel(), rings.ravel()]].all(), "unexpected anatomy")
    check(np.max(q[allowed]) < 0.05, "template not symmetric")
    W = layout("ict")[1]
    midW = np.exp(-0.5 * np.sum((X - [0, 21.5, 119]) ** 2, 1) / 2.8**2)
    midW[inside] = 0
    W = np.vstack([W, midW / midW.sum()])
    check(W[:, ~allowed].max() < 1e-08, "handle outside nose")
    pairs = []
    for side, r in enumerate(rings):
        d = np.linalg.norm(X[E[:, 1]] - X[E[:, 0]], axis=1)
        D = dijkstra(
            sparse.csr_matrix((d, E.T), shape=(len(X),) * 2),
            directed=False,
            indices=r,
            min_only=True,
        )
        ids = inner[side]
        outer = np.flatnonzero(
            allowed
            & ~inside
            & (D > 3)
            & (D < 15)
            & (x * (2 * side - 1) > 10.0)
            & (z > 105)
        )
        candidates = ids[(D[ids] > 2) & (abs(x[ids]) > 8)]
        for vertex in outer:
            v = X[vertex] - X[candidates]
            dist = np.linalg.norm(v, axis=1)
            good = (
                (v @ N[vertex] > 0.35 * dist)
                & ((v * N[candidates]).sum(1) < -0.35 * dist)
                & (N[candidates] @ N[vertex] < -0.2)
                & (dist < 8)
            )
            if good.any():
                pairs.append(
                    [vertex, candidates[np.argmin(np.where(good, dist, np.inf))]]
                )
    return dict(
        rims=rings,
        inner=inner,
        inside=inside,
        E=E,
        allowed=allowed,
        mirror=mirror,
        anchor=W,
        wall=np.array(pairs, int),
    )
