"""Ears. The face fit gives everybody the same pair. The full-head prediction knows how large they are, how far
they stand out and how far back they sit, so each ear is moved, turned and scaled as one piece."""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from core.optics.orbit import ramp
from core.transfer import bridge
from . import lower

LIMIT = 16.0  # mm
REACH, BEND = 46.0, 4.0  # mm of skin around the ear that take up the move, and how gradually it starts.
WIDE = 3.5  # mm. The prediction puts ears this much too far out, both in photos and next to scans.


def root(y):
    """Distance from the middle of the template beyond which an ear stands out from the side of the head."""
    return np.interp(y, [-28, -15, -5, 5, 15, 25], [69, 73, 76, 76, 77.5, 80])


@lru_cache(None)
def shell():
    """Per side: vertices of the ear, and those too far away to follow it."""
    X, _, _, ear, _, _, _ = lower.region()
    beside = root(X[:, 1])
    out = []
    for side in (1, -1):
        part = ear & (X[:, 0] * side > beside) & (X[:, 1] < 39)
        near = cKDTree(X[part]).query(X)[0]
        # The cheek keeps its shape, so the skin in front of the ear gives way over a shorter distance.
        reach = REACH - 14 * ramp((X[:, 2] - 8) / 20)
        out.append((np.flatnonzero(part), (near >= reach) | (X[:, 0] * side < 0)))
    return out


@lru_cache(None)
def share(smooth):
    """How much each vertex goes along with either ear: all of it on the ear, then less and less without a fold."""
    out = []
    for part, far in shell():
        on = np.zeros(len(far))
        on[part] = 1
        out.append(smooth(on, ((on > 0) | far) + 1e-5, BEND).clip(0, 1))
    return out


@lru_cache(None)
def tie():
    """Place of each ear vertex on the average full head."""
    X = lower.region()[0]
    f = bridge.core()[1].astype(np.int64)
    donor = lower.settle(X, bridge.align(bridge.neutral(np.zeros(253)), X), f)
    n = lower.smooth_normals(X)
    out = []
    for part, _ in shell():
        p, m = X[part], n[part]
        for turn in range(60):
            d, i, c = lower.nearest(p, donor, f)
            a, b, e = donor[f[i]].transpose(1, 0, 2)
            k = np.cross(b - a, e - a)
            k /= np.linalg.norm(k, axis=1, keepdims=True).clip(1e-9)
            ok = (k * m).sum(1) > 0.3
            ok &= d < np.quantile(d[ok], 0.9)
            s, R, t = lower.similarity(p[ok], c[ok])
            p, m = s * p @ R.T + t, m @ R.T
        _, i, c = lower.nearest(p, donor, f)
        out.append((f[i], bridge.bary(c, donor[f[i]]), float(np.sqrt(np.median(d)))))
    return out


def fits(rest, identity):
    """Scale, turn and shift per side that bring the ears of the head onto those of the prediction."""
    f = bridge.core()[1].astype(np.int64)
    donor = lower.settle(rest, bridge.align(bridge.neutral(identity), lower.region()[0]), f)
    out = []
    for (part, _), (tri, w, _), side in zip(shell(), tie(), (1, -1)):
        goal = (donor[tri] * w[:, :, None]).sum(1) - [side * WIDE, 0, 0]
        s, R, _ = lower.similarity(rest[part], goal)
        s = float(np.clip(s, 0.88, 1.2))
        c = rest[part].mean(0)
        shift = goal.mean(0) - c
        shift *= min(1, LIMIT / np.linalg.norm(shift).clip(1e-6))
        out.append((s, R, c + shift - s * R @ c))
    return out


def moved(rest, fit, smooth, more=None):
    """The move of all skin with the ears at their place. more: the move of the head without them."""
    more = np.zeros_like(rest) if more is None else more
    d = more.copy()
    for w, (s, R, t) in zip(share(smooth), fit):
        d += w[:, None] * (s * rest @ R.T + t - rest - more)
    return d
