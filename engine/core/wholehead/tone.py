"""Skin tone away from the photographed face: ears, side of the head, jaw line and neck."""

import cv2
import numpy as np
from core.relight.field import ramp
from .ears import root
from .eyes import lab, rgb

# Typical difference from the cheek in CIE Lab, before the ambient shading that the bake adds.
PRIOR = dict(
    ear=(-4.0, 3.5, 1.0),
    side=(0.0, -1.6, -1.2),
    temple=(0.0, -2.2, -2.0),
    crown=(0.0, -1.4, -1.0),
    jaw=(0.0, -0.4, 0.8),
    neck=(-6.0, -0.8, 0.4),
)
LIMIT = dict(
    ear=((-10, 5), (0, 9), (-4, 6)),
    neck=((-12, 2), (-4, 3), (-4, 6)),
)


def measure(image, p, safe, lids=()):
    """Read ear and neck tones from the photo where both parsers agree. Never touches geometry.

    Also report how much of each eye both parsers can see, for the landmark outlines in lids.
    """
    from .visibility import ROOT, sensor

    if not (ROOT / "resources/visibility").exists():
        return {}, [1.0] * len(lids)
    from .parts import labels

    size = 800
    # The parsers expect an upright face, so the crop follows the line of the eyes.
    dx, dy = p[263, :2] - p[33, :2]
    roll = float(np.degrees(np.arctan2(dy, dx)))
    a = np.radians(roll)
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    xy = p[:468, :2] @ turn.T
    low, high = xy.min(0), xy.max(0)
    center = ((low + high) / 2 + [0, 0.12 * (high - low)[1]]) @ turn
    width = float((high - low).max() * 1.9)
    M = cv2.getRotationMatrix2D(tuple(map(float, center)), roll, size / width)
    M[:, 2] += size / 2 - center
    crop = cv2.warpAffine(image, M, (size, size))
    valid = cv2.warpAffine(sensor(image).astype("u1"), M, (size, size), flags=cv2.INTER_NEAREST) > 0
    face = cv2.warpAffine(safe.astype("u1"), M, (size, size), flags=cv2.INTER_NEAREST) > 0
    seg = [labels(crop, name) for name in ("r18", "b0")]
    colours = lab(crop).reshape(size, size, 3)
    shown = []
    for ring in lids:
        area = np.zeros((size, size), "u1")
        cv2.fillPoly(area, [np.rint(p[ring, :2] @ M[:, :2].T + M[:, 2]).astype("i4")], 1)
        shown.append(min(float(np.isin(s, (4, 5))[area > 0].mean()) if area.any() else 0.0 for s in seg))
    if face.sum() < 2000:
        return {}, shown
    skin = np.median(colours[face], axis=0)
    out = {}
    for name, codes in dict(ear=(7, 8), neck=(14,)).items():
        m = np.logical_and.reduce([np.isin(s, codes) for s in seg]) & valid & ~face
        m = cv2.erode(m.astype("u1"), np.ones((7, 7), "u1")) > 0
        c = colours[m]
        if len(c) < 500:
            continue
        a, b = np.quantile(c[:, 0], [0.35, 0.9])
        c = c[(c[:, 0] >= a) & (c[:, 0] <= b)]
        delta = np.median(c, axis=0) - skin
        # A collar, a beard or hair inside the region moves the hue far away from skin.
        if np.linalg.norm(delta[1:]) > 16 or delta[0] < -32:
            continue
        out[name] = [float(np.clip(d, *r)) for d, r in zip(delta, LIMIT[name])]
    return out, shown


def regions(t):
    """Soft masks in template coordinates, so they follow the anatomy and not the head size."""
    x, y, z = np.abs(t[..., 0]), t[..., 1], t[..., 2]
    # The scalp above and behind an ear keeps the tone of the scalp.
    ear = (
        ramp((x - root(y) + 2) / 4)
        * ramp((z + 21) / 6)
        * ramp((17 - z) / 6)
        * ramp((y + 23) / 7)
        * ramp((40 - y) / 6)
    )
    rest = 1 - ear
    lateral = ramp((x - 46) / 16) * ramp((86 - z) / 22)
    side = lateral * ramp((y + 40) / 22) * ramp((44 - y) / 20) * rest
    temple = lateral * ramp((y - 24) / 20) * ramp((74 - y) / 20) * rest
    crown = np.maximum(ramp((y - 74) / 30), ramp((-22 - z) / 30) * ramp((y + 40) / 40))
    neck = ramp((-y - 70 - 0.16 * z.clip(0)) / 24) * ramp((66 - z) / 26)
    jaw = lateral * ramp((-24 - y) / 18) * (1 - neck)
    return dict(ear=ear, side=side, temple=temple, crown=crown * rest, jaw=jaw, neck=neck)


def gain(t, anchor, seen):
    """Multiplicative color change per texel, relative to the cheek color."""
    base = lab(anchor)[0]
    delta = np.zeros(t.shape[:-1] + (3,), "f")
    used = {}
    for name, w in regions(t).items():
        value = np.array(PRIOR[name], "f")
        if name in seen:
            value = value + 0.75 * (np.array(seen[name], "f") - value)
        used[name] = value.round(2).tolist()
        delta += w[..., None] * value
    # Dark skin has less room below it. Keep the same contrast, not the same step.
    delta[..., 0] *= np.clip(base[0] / 62, 0.45, 1.0)
    delta[..., 1:] *= np.clip(np.hypot(*base[1:]) / 24, 0.4, 1.0)
    out = rgb((base + delta).reshape(-1, 3)).reshape(delta.shape)
    return out / np.maximum(rgb(base)[0], 1.0), used


def strength(anchor):
    """Synthetic mottling follows skin brightness. A fixed step looks like blotches on dark skin."""
    return float(np.clip(np.mean(anchor) / 175, 0.32, 1.0))


def occlusion(v, f, steps=72, size=460):
    """Ambient visibility per vertex, from orthographic depth maps over the whole sphere."""
    from .atlas import draw, head

    n = head.normals(v, f)
    mid = (v.max(0) + v.min(0)) / 2
    scale = 0.94 * size / np.linalg.norm(np.ptp(v, axis=0))
    total, seen = np.zeros(len(v)), np.zeros(len(v))
    for i in range(steps):
        a = i * 2.39996323
        h = 1 - (2 * i + 1) / steps
        s = np.sqrt(1 - h * h)
        d = np.array([np.cos(a) * s, h, np.sin(a) * s])
        u = np.cross(d, [0.0, 1.0, 0.0] if abs(h) < 0.95 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        R = np.stack([u, np.cross(u, d), d], 1)
        facing = n @ d
        w = facing.clip(0)
        # Lift the test point off the surface so that a flat patch never hides itself.
        p = (v - mid) @ R * [scale, scale, 1] + [size / 2, size / 2, 0]
        q = (v + 1.2 * n - mid) @ R * [scale, scale, 1] + [size / 2, size / 2, 0]
        _, z = draw.raster(p, f, (size, size), both=True)
        col, row = np.rint(q[:, :2]).astype(int).clip(0, size - 1).T
        front = z[row, col]
        # Sky light from above counts more than bounce from below.
        w = w * (0.72 + 0.28 * h)
        total += w
        seen += w * (q[:, 2] > front - 1.0)
    return (seen / np.maximum(total, 1e-6)).clip(0, 1)
