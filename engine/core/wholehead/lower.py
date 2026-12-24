"""Jaw edge, underside and neck. The face fit only follows the middle of the face, so heavy and slim people end up
with the same average neck. The image network's own full-head prediction does carry this. Only its departure from
the average prediction is used, so an average person keeps the current head."""
import json
from functools import lru_cache
import igl
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from core.transfer import bridge
from core.constrained.bounds import Query
from core.optics.orbit import ramp
from headio.common import ROOT
from head import model

LIMIT = 16.0  # mm
QUIET = 1.5  # Differences below this are not trusted.
SKIN = 11248  # Outer skin comes first in the vertex order. Vertices from 9409 on are the back of the head and neck.


@lru_cache(None)
def region():
    m = model()
    (X, F) = (m.V[:SKIN], m.skin)
    (x, y, z) = (abs(X[:, 0]), X[:, 1], X[:, 2])
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(SKIN, SKIN)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    P = (sparse.diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A).tocsr()
    side = ramp((x - 34) / 14) * ramp((-4 - y) / 16)
    below = ramp((-58 - y - 0.35 * np.maximum(0, 26 - x)) / 16)
    front = 1 - ramp((26 - x) / 10) * ramp((y + 80) / 8) * ramp((z - 58) / 10)
    behind = ramp((-12 - y) / 34) * ramp((10 - z) / 20)
    # The bust ends in an open edge, which stays in place.
    (edge, count) = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    rim = np.unique(edge[count == 1])
    rim = rim[y[rim] < -110]
    open_edge = ramp((cKDTree(X[rim]).query(X)[0] - 6) / 34)
    mask = np.maximum(np.maximum(side * ramp((z + 10) / 20), below) * front, behind) * open_edge
    for _ in range(6):
        mask = (mask + P @ mask) / 2
    # Ears follow the skin around them instead of being measured.
    ear = (x > 64) & (y > -28) & (y < 46) & (z > -34) & (z < 34)
    share = 1 - 0.25 * ramp((-84 - y) / 24)
    average = np.array(json.loads((ROOT / "resources/lower/average.json").read_text())["values"]) / 1000
    L = sparse.eye(SKIN) - P
    return X, F, mask * share, ear, P, (L.T @ L).tocsc(), average


def similarity(a, b):
    (ca, cb) = (a.mean(0), b.mean(0))
    (U, S, Vt) = np.linalg.svd((b - cb).T @ (a - ca))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / ((a - ca) ** 2).sum()
    return s, R, cb - s * R @ ca


def nearest(p, v, f):
    return igl.point_mesh_squared_distance(
        np.ascontiguousarray(p, float), np.ascontiguousarray(v, float), np.ascontiguousarray(f, np.int64)
    )


def settle(v, donor, f, turns=30):
    """Bring the donor onto the eyes, nose, brow and cheekbones of the head."""
    X = region()[0]
    (x, y, z) = (abs(X[:, 0]), X[:, 1], X[:, 2])
    src = v[(z > 45) & (y > -8) & (y < 62) & (x < 60)]
    for _ in range(turns):
        (d, _, p) = nearest(src, donor, f)
        k = d < np.quantile(d, 0.85)
        (s, R, t) = similarity(p[k], src[k])
        donor = s * donor @ R.T + t
    return donor


def smooth_normals(v):
    (_, F, _, _, P, _, _) = region()
    (a, b, c) = v[F].transpose(1, 0, 2)
    q = np.cross(b - a, c - a)
    n = np.stack([np.bincount(F.ravel(), np.repeat(q[:, j], 3), minlength=len(v)) for j in range(3)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    for _ in range(10):
        n = (n + P @ n) / 2
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)


def gap(rest, code):
    """Signed distance from the resting head to the network's full head along the head's own normals, with its confidence."""
    f = bridge.core()[1]
    donor = settle(rest, bridge.align(bridge.neutral(code), region()[0]), f)
    n = smooth_normals(rest)
    (d2, i, c) = nearest(rest, donor, f)
    (a, b, e) = donor[f[i]].transpose(1, 0, 2)
    m = np.cross(b - a, e - a)
    m /= np.linalg.norm(m, axis=1, keepdims=True).clip(1e-9)
    along = ((c - rest) * n).sum(1)
    ok = ((m * n).sum(1) > 0.5) & (abs(along) > 0.6 * np.sqrt(d2)) & (d2 < 1600)
    return along, ok.astype(float), n


def field(rest, code):
    """Displacement of the resting outer skin, in mm."""
    (_, _, mask, ear, P, LL, average) = region()
    (along, ok, n) = gap(rest, code)
    trust = ok * ~ear + 1e-4
    level = splu((sparse.diags(trust) + 30 * LL).tocsc()).solve(trust * along) - average
    level = np.sign(level) * (np.sqrt(level**2 + QUIET**2) - QUIET)
    d = (LIMIT * np.tanh(level / LIMIT) * mask)[:, None] * n
    trust = ~ear + 1e-4
    d = splu((sparse.diags(trust) + 60 * LL).tocsc()).solve(trust[:, None] * d)
    # A fuller throat squeezes the hollow under the jaw. Even out the surface where it moved a lot.
    moved = rest + d
    even = splu((sparse.eye(SKIN) + 45 * LL).tocsc()).solve(moved)
    much = ramp((np.linalg.norm(d, axis=1) - 2) / 5) * ramp(mask / 0.6) * ~ear
    for _ in range(4):
        much = (much + P @ much) / 2
    return d + much[:, None] * (even - moved)


def apply(auto, code, rest):
    """Returns the move for the outer skin, measured on the automatic head so that it never works against a regional edit."""
    return guard(rest, field(auto, code))


def guard(rest, d, rounds=0):
    """Step back if the move would fold the skin of the head it is added to, or make surfaces cross.

    With rounds, the move is first evened out around such places, so that they travel with the skin next to them.
    """
    (F, P) = (region()[1], region()[4])

    def areas(v):
        (a, b, c) = v[F].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    Q = Query(rest, F, np.ones(len(rest), dtype=bool))
    (before, base) = (Q(rest), areas(rest))

    def test(v):
        new = areas(v)
        ratio = np.linalg.norm(new, axis=1) / np.linalg.norm(base, axis=1).clip(1e-9)
        bad = ((new * base).sum(1) <= 0) | (ratio <= 0.25)
        crossed = Q(v) - before
        if rounds and crossed:
            bad[np.unique(np.array(list(crossed)))] = True
        return ratio, bad, crossed

    evened = 0
    for evened in range(rounds):
        (_, bad, _) = test(rest + d)
        if not bad.any():
            break
        near = np.zeros(len(rest))
        near[np.unique(F[bad])] = 1
        even = d
        for _ in range(4 + 3 * evened):
            near = np.maximum(near, P @ near)
            even = P @ even
        for _ in range(4):
            near = (near + P @ near) / 2
        d = d + near[:, None] * (even - d)
    for amount in (1.0, 0.75, 0.5, 0.25, 0.0):
        (ratio, bad, crossed) = test(rest + amount * d)
        if not bad.any() and not crossed:
            break
    note = dict(amount=amount, largest_mm=float(np.linalg.norm(amount * d, axis=1).max()), smallest_area=float(ratio.min()))
    return amount * d, dict(note, evened=evened) if rounds else note
