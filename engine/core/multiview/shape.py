"""Bring the resting head onto the shape that agrees with all photos.

Lips, eyelids, ears and everything that cannot be seen from outside keep their own form and follow the skin around them.
"""
from functools import lru_cache
import igl
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from core.optics.orbit import ramp
from core.wholehead import ears, lower, skull, tone

LIMIT = 16.0  # mm
SCALE = 4.0  # mm. Finer detail of the full-head model is not evidence from the photos.
WIDE = 3.0  # Times the scale on the jaw, the neck and the side of the skull, which hair often covers.
PART = 0.7  # One photo: share of the predicted change of the jaw. All of it overshoots for some people.
HIDDEN = 0.4  # Share of the surroundings that a point sees. Nostrils and the inside of the lips see less.


TEETH = (14062, 21451)
EYES = ((21451, 23021), (23021, 24591))


@lru_cache(None)
def masks():
    X, F, below, ear, P, _, _ = lower.region()
    x, y, z = X.T

    def oval(cx, cy, w, h):
        return ramp((1 - ((x - cx) / w) ** 2 - ((y - cy) / h) ** 2) * 2.5)

    lips = oval(0, -35, 31, 17) * (z > 70)
    lids = [oval(side * 31, 34, 21, 14) * (z > 45) for side in (1, -1)]
    area = np.maximum(ramp((z + 34) / 74) * ramp((122 - y) / 70), below)
    # The bust below the neck is not part of the person's likeness.
    area = area * ramp((y + 182) / 60)
    for _ in range(12):
        area = (area + P @ area) / 2
    inside = tone.occlusion(X, F) < HIDDEN
    free = (1 - np.maximum(lips, np.maximum(*lids))) * ~inside
    septum = oval(0, 1, 7, 14) * (z > 88) * inside
    for _ in range(3):
        septum = (septum + P @ septum) / 2
    return area, free, ear, lips, lids, septum


@lru_cache(None)
def bending():
    """Bending energy of a field on the template skin, and the area of each vertex. Independent of the mesh layout."""
    X, F, below, _, P, _, _ = lower.region()
    F = F.astype(np.int64)
    # Jaw, neck and the side of the skull bend over a wider distance than the face.
    _, y, z = X.T
    side = ramp((78 - z) / 44) * ramp((y - 8) / 30)
    wide = 1 + (WIDE - 1) * np.maximum(ramp(below / 0.3), side)
    for _ in range(6):
        wide = (wide + P @ wide) / 2
    L = igl.cotmatrix(X, F)
    M = igl.massmatrix(X, F, igl.MASSMATRIX_TYPE_BARYCENTRIC)
    area = M.diagonal().clip(1e-6)
    return (L.T @ sparse.diags(wide**4 / area) @ L).tocsc(), area


def smooth(values, trust, scale):
    """The smoothest field close to the values where they are trusted. Features below the scale in mm do not pass."""
    energy, area = bending()
    w = area * trust
    solver = splu((sparse.diags(w) + scale**4 * energy).tocsc())
    return solver.solve(w * values if values.ndim == 1 else w[:, None] * values)


def step(rest, identity, scale):
    area, free, ear, _, _, _ = masks()
    along, ok, n = lower.gap(rest, identity)
    level = smooth(along, ok * free * ~ear * (area > 0.02) + 1e-4, scale)
    return smooth((LIMIT * np.tanh(level / LIMIT) * area)[:, None] * n, free * ~ear + 1e-4, scale)


def rigid(a, b, w):
    """Rotation and translation from a to b with weights."""
    w = w / w.sum()
    ca, cb = w @ a, w @ b
    U, _, Vt = np.linalg.svd(((b - cb) * w[:, None]).T @ (a - ca))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, cb - R @ ca


def field(cage, identity, scale=SCALE):
    """Displacement in mm for the resting outer skin, followed by the inner parts of the head.

    The second pass follows the turned normals. The lips move as one piece with the teeth, and the lids with their eye.
    """
    rest = cage[: lower.SKIN]
    d = step(rest, identity, scale)
    d += step(rest + d, identity, scale)
    size = np.linalg.norm(d, axis=1, keepdims=True).clip(1e-6)
    d *= LIMIT * np.tanh(size / LIMIT) / size
    # Jaw and neck: a fuller throat squeezes the hollow under the jaw. Even out the surface where it moved a lot.
    _, _, below, ear, P, _, _ = lower.region()
    much = ramp((np.linalg.norm(d, axis=1) - 2) / 5) * ramp(below / 0.4) * ~ear
    for _ in range(4):
        much = (much + P @ much) / 2
    even = smooth(rest + d, np.ones(len(d)), 0.7 * scale)
    d += much[:, None] * (even - rest - d)
    _, _, _, lips, lids, septum = masks()
    # Both walls of the septum move together, so a narrower nose does not push them through each other.
    d += septum[:, None] * (septum @ d / septum.sum() - d)
    inner = np.zeros((len(cage) - lower.SKIN, 3))
    w = lips * (1 - lips)
    R, t = rigid(rest, rest + d, w)
    d += lips[:, None] * (rest @ R.T + t - rest - d)
    part = slice(*TEETH)
    inner[TEETH[0] - lower.SKIN : TEETH[1] - lower.SKIN] = cage[part] @ R.T + t - cage[part]
    for m in lids:
        w = m * (1 - m)
        shift = w @ d / w.sum()
        d += m[:, None] * (shift - d)
        side = np.sign(m @ rest[:, 0])
        for low, high in EYES:
            if np.sign(cage[low:high, 0].mean()) == side:
                inner[low - lower.SKIN : high - lower.SKIN] = shift
    # Sockets and the lining of the mouth follow the closest skin.
    low, high = lower.SKIN, TEETH[0]
    dist, index = cKDTree(rest).query(cage[low:high], k=8)
    w = 1 / (0.05 + dist**2)
    near = ((w / w.sum(1, keepdims=True))[:, :, None] * d[index]).sum(1)
    inner[: high - low] = near * np.exp(-((dist[:, :1] / 32) ** 2))
    return np.vstack([d, inner])


@lru_cache(None)
def jaw():
    """Edge and underside of the jaw and the nape. One photo tells little about the throat, so it stays."""
    X, _, below, ear, P, _, _ = lower.region()
    x, y, z = abs(X[:, 0]), X[:, 1], X[:, 2]
    edge = ramp((-44 - y) / 16) * ramp((x + (-58 - y) - 14) / 14)
    area = np.maximum(edge, below > 0.5) * ~ear * (z <= 88)
    area = area * np.where(z > -30, ramp((y + 112) / 16), 1.0)
    for _ in range(10):
        area = (area + P @ area) / 2
    return PART * area


def single(auto, code, still, identity):
    """One photo: the same full-head identity decides only the lower head, which the face fit does not follow."""
    base = lower.field(auto[: lower.SKIN], code)
    cage = auto.copy()
    cage[: lower.SKIN] += base
    more = field(cage, identity)[: lower.SKIN] * jaw()[:, None]
    more += (1 - jaw() * masks()[0])[:, None] * skull.predicted(cage[: lower.SKIN], identity, smooth)
    more = skull.settle(cage[: lower.SKIN], more, smooth)
    more = ears.moved(cage[: lower.SKIN], ears.fits(cage[: lower.SKIN], identity), smooth, more)
    return lower.guard(still[: lower.SKIN], base + more, rounds=10)


def apply(auto, code, still, identity):
    """The move for the whole cage, measured on the automatic head and checked on the head that it is added to."""
    move = np.zeros_like(auto)
    move[: lower.SKIN] = lower.field(auto[: lower.SKIN], code)
    more = field(auto + move, identity)
    now = (auto + move)[: lower.SKIN]
    more[: lower.SKIN] += (1 - masks()[0][:, None]) * skull.predicted(now, identity, smooth)
    more[: lower.SKIN] = skull.settle(now, more[: lower.SKIN], smooth)
    more[: lower.SKIN] = ears.moved(now, ears.fits(now, identity), smooth, more[: lower.SKIN])
    move += more
    skin, note = lower.guard(still[: lower.SKIN], move[: lower.SKIN], rounds=10)
    return np.vstack([skin, note["amount"] * move[lower.SKIN :]]), note
