"""Take the light of the photo off the skin. The shape of the head is known, so the light can be solved from it."""

import cv2
import numpy as np
from core.relight.field import ramp

SMALL = 320
# Shares that are taken away. Without any light in it, a face looks flat and less like the person.
LIGHT, EASE, SHINE = 0.5, 0.5, 0.6
LIFT = 0.72  # Quantile of the lost brightness that the whole face gets back.
GREYER = 0.06  # Log of red over green by which short stubble is greyer than skin.
REDDER = 0.05  # The same the other way: shadows in folds are redder than skin, hair is not.
SIDE = 0.8  # Broad differences between the left and the right side.
GREY = np.array([0.2126, 0.7152, 0.0722], "f")


def linear(c):
    c = np.asarray(c, "f") / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def coded(c):
    c = np.clip(c, 0, 1)
    return 255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def basis(n):
    x, y, z = np.moveaxis(n, -1, 0)
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], -1)


def small(a):
    return cv2.resize(a.astype("f"), (SMALL, SMALL), interpolation=cv2.INTER_AREA)


def spread(a, w, r):
    """Weighted blur that never mixes in texels without weight."""
    num = cv2.GaussianBlur((a * w[..., None]).astype("f"), (0, 0), r).reshape(a.shape)
    den = cv2.GaussianBlur(w.astype("f"), (0, 0), r)
    return num / np.maximum(den, 1e-5)[..., None], den


def shrink(a, w):
    m = small(w)
    return np.stack([small(a[..., i] * w) for i in range(a.shape[-1])], -1) / np.maximum(m, 1e-4)[..., None], m


def solve(value, n, w):
    """Log brightness and log color against a smooth light. Beard, shine and cast shadows are outliers."""
    B = basis(n)
    fit = np.zeros((9, 3))
    fit[0] = np.average(value, axis=0, weights=w)
    # Second order terms can imitate the color of cheeks, so they and the color of the light are held back.
    for c in range(3):
        ridge = (np.r_[0, np.full(3, 0.004), np.full(5, 0.03)] if c == 0 else np.r_[0, np.full(3, 0.05), np.full(5, 0.6)]) * w.sum()
        for _ in range(25):
            r = value[:, c] - B @ fit[:, c]
            s = max(1.48 * np.median(np.abs(r)), 0.02)
            # Dark outliers (beard, brows, cast shadow) count less than bright ones.
            u = w / (1 + (r / (np.where(r < 0, 1.2, 1.8) * s)) ** 2)
            fit[:, c] = np.linalg.solve(B.T @ (B * u[:, None]) + np.diag(ridge), B.T @ (u * value[:, c]))
    return fit


def split(a):
    """Linear color to log brightness, red over green and blue over green."""
    b = np.log(np.maximum(a, 0.003))
    return np.stack([np.log(np.maximum(a @ GREY, 0.003)), b[..., 0] - b[..., 1], b[..., 2] - b[..., 1]], -1)


def join(s):
    g = np.exp(s[..., 0]) / (GREY[0] * np.exp(s[..., 1]) + GREY[1] + GREY[2] * np.exp(s[..., 2]))
    return np.stack([g * np.exp(s[..., 1]), g, g * np.exp(s[..., 2])], -1)


def shine(a, base, w):
    """White light mirrored by the skin: what has to go before the rest has the color of the skin."""
    if not np.isfinite(base).all() or base @ GREY < 1e-5 or not np.any(w > .4):
        return np.zeros_like(w)
    k = base / (base @ GREY)
    # a = D k + S, solved from the three channels together.
    kk, k1 = k @ k, k.sum()
    # Achromatic pixels cannot separate the white specular term from diffuse reflectance.
    if 3 * kk - k1 * k1 < 1e-5:
        return np.zeros_like(w)
    ak, a1 = a @ k, a.sum(-1)
    S = (kk * a1 - k1 * ak) / (3 * kk - k1 * k1)
    usual = np.median(S[w > 0.4])
    S = np.maximum(S - max(usual, 0), 0)
    # Lighter or greyer skin is not shine: it also has to be brighter than its surroundings.
    y = a @ GREY
    mid = max(1e-5, float(np.median(y[w > 0.4])))
    return S * ramp((y / mid - 0.85) / 0.5)


def sides(flat, w, keep):
    """Skin has about the same tone left and right. A broad difference between the sides is light from the side."""
    level, seen = spread(flat, w, 5.0)
    wide, around = spread(flat, w, 14.0)
    level += (1 - ramp((seen - 0.05) / 0.25))[..., None] * (wide - level)
    # Both sides have to be seen.
    known = ramp((np.minimum(around, around[:, ::-1]) - 0.05) / 0.2)
    half = (level - level[:, ::-1]) / 2 * known[..., None]
    half, _ = spread(half, np.ones_like(w), 3.0)
    # The side in the light is closer to the truth than the one in the shadow.
    lean = 0.5 * np.abs(half[..., :1])
    share = np.array([SIDE, 0.6 * SIDE, 0.6 * SIDE], "f")
    return share * np.concatenate([half[..., :1] - lean, half[..., 1:]], -1).clip(-1.2, 1.2)


def even(sample, weight, keep, normal, xyz):
    """sample: photo in texture space, weight: skin seen by the photo, keep: brows, eyes, nose and mouth,
    normal: in the camera frame, xyz: template coordinates.

    Returns the evenly lit skin, the base color, small fields for the rest of the head and a report.
    """
    full = np.maximum(linear(sample), 5e-4)
    skin = weight * (1 - keep).clip(0, 1)
    p, w = shrink(xyz, np.ones_like(weight))
    x, y = p[..., 0], p[..., 1]
    n, _ = shrink(normal, np.ones_like(weight))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    a, w = shrink(full, skin)
    pick = w > 0.35
    upper = pick & (y > -12)
    if upper.sum() < 800:
        raise ValueError("Not enough visible skin to establish a base colour")
    # Color of the skin where it neither shines nor sits in the dark.
    grey = a @ GREY
    bright = np.log(np.maximum(grey, 0.003))
    low, high = np.quantile(grey[upper], [0.2, 0.6])
    plain = upper & (grey >= low) & (grey <= high)
    tint = np.median(a[plain] / grey[plain][:, None], axis=0) / 2 + np.median(a[upper] / grey[upper][:, None], axis=0) / 2
    gloss = shine(a, tint, np.where(upper, w, 0)) * (w > 0.02)
    gloss, _ = spread(gloss[..., None], w, 1.0)
    up = cv2.resize(gloss[..., 0], sample.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    # Shine stands out more on dark skin, where it is as bright as on any other.
    strength = SHINE + 0.3 * ramp((0.26 - np.median(grey[upper])) / 0.16)
    S = (strength * up * (1 - 0.6 * keep))[..., None]
    # Take the brightness of the shine away and return to the color of the skin, never beyond it.
    y0 = np.maximum(full @ GREY, 1e-4)[..., None]
    part = (S / np.maximum(y0, cv2.GaussianBlur(y0.astype("f"), (0, 0), 6)[..., None])).clip(0, 0.6)
    pull = (1.7 * part).clip(0, 0.9)
    mixed = full / y0 * (1 - pull) + tint * pull
    full = (1 - part) * y0 * mixed / (mixed @ GREY)[..., None]
    a, w = shrink(full, skin)
    s, flat = split(full), split(a)
    trust = w * np.where(y < -8, 0.45, 1.0)
    fit = solve(flat[pick], n[pick], trust[pick])
    shade = basis(n) @ fit
    move = shade - np.median(shade[upper], axis=0)
    move[..., 0] = np.clip(move[..., 0], -1.1, 0.7)
    move[..., 1:] = np.clip(move[..., 1:], -0.25, 0.25)
    move *= LIGHT
    flat = flat - move
    aside = sides(flat, w, keep)
    flat = flat - aside
    base = np.array([np.median(flat[..., i][upper]) for i in range(3)])
    # What the smooth light cannot explain: facial hair stays, the rest of shine and cast shadows is eased.
    rough = np.abs(s[..., 0] - cv2.GaussianBlur(s[..., 0].astype("f"), (0, 0), 3))
    rough, _ = shrink(rough[..., None], skin)
    rough, _ = spread(rough, w, 4)
    # The hairs of a brow would otherwise lighten the skin around it.
    hairs = ramp((-(flat - base)[..., 0] - 0.35) / 0.3) * ramp((y - 18) / 8) * ramp((68 - y) / 8)
    rest, seen = spread(flat - base, w * (1 - hairs), 3.0)
    seen = ramp((seen - 0.02) / 0.1)
    calm = max(np.median(rough[..., 0][upper]), 1e-3)
    zone = whiskers(p)
    dark = ramp((-rest[..., 0] - 0.10) / 0.30)
    # Hair is rough and greyer than skin. A shadow is smooth and redder. A beard also grows on both sides.
    hair = np.maximum(ramp((rough[..., 0] / calm - 1.15) / 0.7), ramp((-rest[..., 1] - 0.05) / 0.25))
    # Short stubble hardly darkens the skin but takes the red out of it.
    stubble = ramp((-rest[..., 1] - GREYER) / 0.12) * ramp((0.03 - rest[..., 0]) / 0.08)
    # Dark and redder than the skin is the shadow of a fold, unless it is full of hairs.
    fold = ramp((rest[..., 1] - REDDER) / 0.10) * (1 - ramp((rough[..., 0] / calm - 2.2) / 0.8))
    fold = np.maximum(fold, ramp((rest[..., 1] - 0.10) / 0.12))
    # Discount blue spill from a lamp or screen when it differs from the other skin samples.
    blue = ramp((base + rest)[..., 2] / 0.1) * ramp((rest[..., 2] - 0.2) / 0.15) * seen
    blue = cv2.GaussianBlur(cv2.dilate(blue.astype("f"), np.ones((11, 11), "u1")), (0, 0), 2)
    beard = (zone * np.maximum(dark * hair, stubble) * (1 - fold) * (1 - blue) * seen).astype("f")
    # Where the photo hides the other side, the nearest skin that it shows there has to do.
    other, there = spread(beard[..., None], w, 6)
    far, _ = spread(beard[..., None], w, 18)
    other += (1 - ramp((there - 0.05) / 0.1))[..., None] * (far - other)
    beard = np.minimum(beard, 0.15 + 1.6 * other[:, ::-1, 0])
    beard = cv2.GaussianBlur(beard.astype("f"), (0, 0), 2.5)
    fix = np.zeros_like(rest)
    forehead = ramp((y - 52) / 14)
    down = (0.72 + 0.16 * forehead) * (1 - beard)
    fix[..., 0] = rest[..., 0] * np.where(rest[..., 0] > 0, 0.7 + 0.18 * forehead, down) * seen
    # The forehead has no shape of its own to lose, and hair throws shadows on it. Its shine is part of the look.
    fix[..., 0] *= EASE + (1 - EASE) * forehead * (rest[..., 0] < 0)
    fix[..., 1:] = rest[..., 1:] * ((0.45 + 0.35 * forehead) * (1 - beard) * seen)[..., None]
    # Stubble is greyer than skin and never green. The darker the beard, the greyer it may be.
    green = np.maximum(-rest[..., 1] - 0.07 - 0.45 * np.maximum(-rest[..., 0], 0), 0) * seen
    fix[..., 1] = np.where(green > 0, np.minimum(fix[..., 1], -0.85 * green), fix[..., 1])
    # Colored light, paint or cloth: far from any color this skin has elsewhere.
    odd = np.maximum(ramp((np.abs(rest[..., 2]) - 0.32) / 0.25), ramp((np.abs(rest[..., 1]) - 0.38) / 0.25)) * seen * (1 - beard)
    odd = np.maximum(odd, blue)
    odd = cv2.GaussianBlur(cv2.dilate(odd.astype("f"), np.ones((7, 7), "u1")), (0, 0), 2)
    # Without its lights the skin comes out darker than it looks in the photo. Give part of that back.
    lift = float(np.clip(np.quantile((bright - (flat - fix)[..., 0])[upper], LIFT), 0, 0.18))
    fix[..., 0] -= lift * (1 - beard)
    base[0] += lift
    rest[..., 0] -= lift
    size = sample.shape[1::-1]
    free = (1 - ramp(keep * 1.4))[..., None]
    total = (1 - 0.45 * keep)[..., None] * cv2.resize(move.astype("f"), size, interpolation=cv2.INTER_CUBIC)
    total += cv2.resize(aside.astype("f"), size, interpolation=cv2.INTER_CUBIC) + free * cv2.resize(fix.astype("f"), size, interpolation=cv2.INTER_CUBIC)
    result = coded(join(s - total))
    good = w * (1 - beard) * (1 - odd)
    tone, _ = spread(rest - fix, good, 3.0)
    near = beard * w
    hue = np.average((flat - base).reshape(-1, 3), axis=0, weights=near.ravel()) if near.sum() > 60 else np.zeros(3)
    report = dict(light=fit.round(4).tolist(), lift=round(lift, 3), beard=float(near.sum() / w.sum()), hue=hue.round(3).tolist(), shine=float((S[..., 0] * skin).sum() / skin.sum()))
    fields = dict(tone=coded(join(base + tone)) - coded(join(base[None])), beard=beard, hue=coded(join((base + hue)[None]))[0], weight=w * (1 - odd), odd=cv2.resize(odd, size))
    return result, coded(join(base[None]))[0].astype("f"), fields, report


def whiskers(t):
    """Where a beard can grow, in template coordinates: below a line from the sideburn to the corner of the nose."""
    x, y, z = np.abs(t[..., 0]), t[..., 1], t[..., 2]
    top = np.interp(x, [0, 14, 24, 40, 60, 70], [-7, -8, -14, -17, 4, 16])
    return ramp((top - y) / 9) * ramp((y + 0.42 * z.clip(0) + 118) / 22) * ramp((z - 6) / 14)
