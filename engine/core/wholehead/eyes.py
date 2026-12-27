"""Eye color from the photo, and the static shading of the eyeball under each person's own lids."""

import cv2
import numpy as np
from core.relight.field import ramp
from .atlas import draw, head

TILE = 512
SPAN = 31.0
# Eyeball vertex ranges, image landmarks and atlas columns. The first entry is the person's left eye.
EYES = (
    dict(start=21451, end=23021, center=473, ring=(474, 475, 476, 477), sign=1, left=16),
    dict(start=23021, end=24591, center=468, ring=(469, 470, 471, 472), sign=-1, left=1968),
)
LIDS = {
    473: [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
    468: [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
}
IRIS = (75.0, 48.0, 34.0)
WHITE = (196.0, 180.0, 170.0)


def lab(rgb):
    x = np.asarray(rgb, "f").reshape(-1, 1, 3) / 255
    return cv2.cvtColor(x, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def rgb(value):
    x = np.asarray(value, "f").reshape(-1, 1, 3)
    return cv2.cvtColor(x, cv2.COLOR_LAB2RGB).reshape(-1, 3).clip(0, 1) * 255


def sample(image, p, shown=(1.0, 1.0)):
    """Iris and sclera colors. Highlights, the pupil, lashes and the lid shadow are left out.

    An eye that the parsers cannot see, behind dark glasses or a hat, gives no color.
    """
    iris, white, radius = [], [], []
    yy, xx = np.indices(image.shape[:2])
    for eye, visible in zip(EYES, shown):
        if visible < 0.35:
            continue
        c = p[eye["center"], :2]
        r = float(np.linalg.norm(p[list(eye["ring"]), :2] - c, axis=1).mean())
        if not np.isfinite(r) or r < 2.5:
            continue
        mask = np.zeros(image.shape[:2], "u1")
        cv2.fillPoly(mask, [np.rint(p[LIDS[eye["center"]], :2]).astype("i4")], 1)
        depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        dx, dy = xx - c[0], yy - c[1]
        rr = np.hypot(dx, dy) / r
        # The lower half is clear of the upper lashes and of most highlights.
        ring = (rr > 0.48) & (rr < 0.90) & (depth > 0.12 * r)
        low = ring & (dy > 0.05 * r)
        ring = low if low.sum() >= 12 else ring & (dy > -0.35 * r)
        side = (rr > 1.18) & (rr < 2.1) & (depth > 0.22 * r) & (dy > -0.45 * r)
        radius.append(r)
        # The eye that is seen better counts for more.
        if ring.sum() >= 12:
            # In a dark iris the brighter half is what the cornea mirrors.
            level = np.median(lab(image[ring])[:, 0])
            iris.append((visible**3, middle(image[ring], 0.10, 0.50 + 0.25 * float(ramp((level - 16) / 12)))))
        if side.sum() >= 12:
            white.append((visible**3, middle(image[side], 0.45, 0.92)))
    report = dict(radius=[round(x, 1) for x in radius], shown=[round(float(x), 2) for x in shown])
    out = dict(iris=np.array(IRIS), white=np.array(WHITE))
    shift = np.zeros(2, "f")
    if white:
        c = lab(blend(white))[0]
        clean = np.array([np.clip(c[0] * 1.10, 60, 82), np.clip(c[1], 0, 7), np.clip(c[2], 1, 11)])
        # The light that is taken out of the sclera also lies on the iris.
        shift = 0.35 * (clean[1:] - c[1:]).clip(-10, 10)
        out["white"] = rgb(clean)[0]
    if iris:
        c = lab(blend(iris))[0]
        c[0] = np.clip(c[0], 9, 56)
        # A strong color of its own needs no correction, a gray or green one changes its name with it.
        c[1:] = c[1:] * 1.1 + shift * ramp((26 - np.hypot(*c[1:])) / 12)
        # A dark iris mostly mirrors the room. Lean its hue toward brown, sooner where it mirrors the sky.
        dark = ramp(((32 if c[2] < 0 else 24) - c[0]) / 8)
        c[1:] += (np.maximum(c[1:], [4.0, 5.5]) - c[1:]) * 0.8 * dark
        out["iris"] = rgb(c)[0]
    report.update(
        iris=np.rint(out["iris"]).astype(int).tolist(),
        white=np.rint(out["white"]).astype(int).tolist(),
        measured=[bool(iris), bool(white)],
    )
    return out, report


def middle(x, low, high):
    """Median of the pixels between two brightness quantiles."""
    x = x.astype("f")
    y = x @ np.array([0.299, 0.587, 0.114], "f")
    a, b = np.quantile(y, [low, high])
    return np.median(x[(y >= a) & (y <= b)], axis=0)


def blend(parts):
    """Weighted mean of (weight, color) pairs."""
    w = np.array([x for x, _ in parts], "f")
    return (w[:, None] * np.array([c for _, c in parts], "f")).sum(0) / w.sum()


def openings(v, f, g, pitch=TILE / SPAN):
    """Visible eye openings from the front: a mask in tile pixels and the skin points on its rim."""
    out = []
    for eye in EYES:
        ball = v[eye["start"] : eye["end"]]
        apex = ball[ball[:, 2].argmax(), :2]
        pix = (v - [apex[0], apex[1], 0]) * [pitch, -pitch, 1] + [TILE / 2 - 0.5, TILE / 2 - 0.5, 0]
        near = (np.abs(v[f].mean(1)[:, :2] - apex) < 40).all(1) & (v[f][:, :, 2].max(1) > 40)
        kind = np.isin(np.arange(len(v)), np.arange(eye["start"], eye["end"])).astype("f")
        q, z = draw.raster(pix, f[near], (TILE, TILE), np.c_[v, kind].astype("f"), both=False)
        hole = ((z > -1e5) & (q[..., 3] > 0.5)).astype("u1")
        count, label, stat, _ = cv2.connectedComponentsWithStats(hole, connectivity=4)
        if count < 2:
            raise ValueError("Eye opening not found")
        hole = (label == 1 + stat[1:, cv2.CC_STAT_AREA].argmax()).astype("u1")
        rim = (cv2.dilate(hole, np.ones((5, 5), "u1")) > 0) & (hole == 0) & (z > -1e5) & (q[..., 3] < 0.01)
        cols = np.flatnonzero(hole.any(0))
        if len(cols) < 40 or rim.sum() < 80:
            raise ValueError("Eye opening not found")
        out.append(dict(mask=hole, rim=q[rim][:, :3], apex=apex))
    return out


def veins(n, sign, rng):
    """A few faint vessels that enter from both corners."""
    out = np.zeros((n, n), "f")
    for side in (-1, 1):
        for _ in range(9):
            x, y = side * rng.uniform(12.5, 14.5), rng.uniform(-3.5, 3.5)
            angle = (np.pi if side > 0 else 0) + rng.normal(0, 0.35)
            path = [(x, y)]
            for _ in range(rng.integers(8, 20)):
                angle += rng.normal(0, 0.28)
                x, y = x + 0.42 * np.cos(angle), y + 0.42 * np.sin(angle)
                path.append((x, y))
            p = (np.array(path) * [1, -1] / SPAN + 0.5) * n
            layer = np.zeros((n, n), "u1")
            cv2.polylines(layer, [np.rint(p * 16).astype("i4")], False, 255, 1, cv2.LINE_AA, 4)
            out = np.maximum(out, layer / 255 * rng.uniform(0.35, 1.0))
    return cv2.GaussianBlur(out, (0, 0), 0.9)


def rest_height(top, bottom, size):
    """Relaxed forward gaze: the lower lid meets the iris and the upper lid covers its top."""
    spare = 2 * size - (top - bottom)
    under = float(np.clip(0.2 * spare, 0.0, 0.5)) if spare > 0 else spare / 2
    return float(np.clip(bottom - under + size, -1.9, 1.2))


def paint(mask, colour, sign, size=5.75, seed=851):
    """Eyeball texture for one eye, in the frontal plane of the eyeball."""
    n = TILE
    unit = n / SPAN
    row, col = np.indices((n, n)).astype("f")
    x, y = (col + 0.5) / unit - SPAN / 2, SPAN / 2 - (row + 0.5) / unit
    inside = mask.any(0)
    top = np.where(inside, mask.argmax(0), 0).astype("f")
    bottom = np.where(inside, n - mask[::-1].argmax(0), 0).astype("f")
    cols = np.flatnonzero(inside)
    top = np.interp(np.arange(n), cols, cv2.GaussianBlur(top[cols][None], (0, 0), 4)[0])
    bottom = np.interp(np.arange(n), cols, cv2.GaussianBlur(bottom[cols][None], (0, 0), 4)[0])
    above, below = (row - top) / unit, (bottom - row) / unit
    mid = np.s_[n // 2 - 24 : n // 2 + 24]
    lift = rest_height(SPAN / 2 - top[mid].mean() / unit, SPAN / 2 - bottom[mid].mean() / unit, size)
    y0 = y - lift
    r, theta = np.hypot(x, y0), np.arctan2(y0, x)
    rng = np.random.default_rng(seed)

    def rays(count):
        t = np.linspace(-np.pi, np.pi, count, endpoint=False)
        return np.interp(theta + 0.02 * np.sin(5 * r), t, rng.normal(size=count), period=2 * np.pi)

    pupil = 2.2
    q = r / size
    fibre = 0.55 * rays(150) + 0.45 * rays(260) + 0.35 * rays(48)
    value = 1.0 + 0.055 * fibre + 0.06 * np.exp(-(((q - 0.55) / 0.2) ** 2))
    value *= 1 - 0.5 * ramp((q - 0.70) / 0.30)
    # The cornea focuses light on the side away from the lamp.
    value *= 1 + 0.24 * ramp((-y0 / size + 0.2) / 1.0) - 0.22 * ramp((y0 / size + 0.2) / 0.9)
    iris = colour["iris"] * value[..., None].clip(0.15, 1.7)
    dark = np.minimum(colour["iris"] * 0.3, [13.0, 10.0, 11.0])
    iris += (dark - iris) * ramp((pupil + 0.4 - r) / 0.8)[..., None]
    speck = cv2.GaussianBlur(rng.normal(size=(n, n)).astype("f"), (0, 0), 9)
    white = colour["white"] * (1 + 0.35 * speck[..., None] * [0.3, 1.0, 0.9])
    corner = ramp((np.abs(x) - 5.5) / 8.0)
    white = white * (1 - corner[..., None] * [0.13, 0.27, 0.28])
    white *= 1 - veins(n, sign, rng)[..., None] * [0.06, 0.30, 0.27]
    out = iris + (white - iris) * ramp((r - size + 0.65) / 1.15)[..., None]
    # Caruncle at the nasal corner.
    edge = cols[0] if sign > 0 else cols[-1]
    nasal = [(edge + 0.5) / unit - SPAN / 2, SPAN / 2 - (top[edge] + bottom[edge]) / 2 / unit]
    c = ramp((2.7 - np.hypot(x - nasal[0], (y - nasal[1]) * 0.9)) / 2.2)
    flesh = colour["white"] * [0.80, 0.50, 0.47]
    out += (flesh - out) * 0.8 * c[..., None]
    for gx, gy, w, h, power in [(-1.55, 1.75, 0.60, 0.72, 0.80), (1.9, -1.7, 0.42, 0.42, 0.10)]:
        s = np.exp(-((((x - gx) / w) ** 2 + ((y0 - gy) / h) ** 2) ** 1.6)) * power
        s *= ramp((above - 0.35) / 0.8)
        out += ([244.0, 245.0, 246.0] - out) * s[..., None]
    # Contact shadow of the lids and lashes. The export is a static head, so the lids do not move.
    up = above.clip(0)
    shade = 1 - 0.62 * np.exp(-((up / 0.95) ** 1.4)) - 0.27 * np.exp(-((up / 3.6) ** 2))
    shade *= 1 - 0.30 * np.exp(-below.clip(0) / 0.6)
    ends = np.minimum(col - cols[0], cols[-1] - col) / unit
    shade *= 1 - 0.30 * np.exp(-((ends.clip(0) / 2.2) ** 2))
    shade = np.where((above < 0) | (below < 0) | (ends < 0), 0.12, shade)
    out = out * shade[..., None] ** np.array([0.92, 1.0, 1.02])
    return out.clip(0, 255).astype("u1")


def tiles(canvas, v, f, g, colour):
    """Paint both eyeballs into the atlas and return the visible openings for the skin pass."""
    size = canvas.shape[1] // 2
    views = openings(v, f, g)
    for eye, view in zip(EYES, views):
        x = eye["left"]
        canvas[size + 16 : size + 16 + TILE, x : x + TILE] = paint(view["mask"], colour, eye["sign"])
    return views


def lash_line(texture, xyz, inside, views):
    """Darken the visible lid margins where the lashes root. Upper lid stronger than lower."""
    from scipy.spatial import cKDTree

    out = texture.astype("f")
    near = inside & (xyz[..., 2] > 60) & (xyz[..., 1] > 15) & (xyz[..., 1] < 60)
    where = np.flatnonzero(near)
    pts = xyz.reshape(-1, 3)[where]
    weight = np.zeros(len(where), "f")
    for view in views:
        rim = view["rim"]
        a, b = rim[rim[:, 0].argmin()], rim[rim[:, 0].argmax()]
        span = (rim[:, 0] - a[0]) / (b[0] - a[0])
        up = rim[:, 1] >= a[1] + span * (b[1] - a[1])
        ends = ramp(np.minimum(span, 1 - span) / 0.16)
        for flag, width, power in [(True, 1.2, 0.92), (False, 0.55, 0.36)]:
            d, i = cKDTree(rim[up == flag]).query(pts, distance_upper_bound=4.0)
            ok = np.isfinite(d)
            w = np.zeros(len(pts), "f")
            # Uneven upper edge, as lash roots are.
            wide = width * (1 + 0.22 * flag * np.sin(pts[ok, 0] * 5.1 + 1.7 * np.sin(pts[ok, 0] * 2.3)))
            w[ok] = power * np.exp(-((d[ok] / wide) ** 2)) * (0.45 + 0.55 * ends[up == flag][i[ok]])
            weight = np.maximum(weight, w)
    flat = out.reshape(-1, 3)
    dark = np.minimum(flat[where] * 0.28, [40.0, 29.0, 25.0])
    flat[where] += (dark - flat[where]) * weight[:, None]
    return np.rint(out).clip(0, 255).astype("u1")


def closing(p, v, cam, blend):
    """How far the photo shows the lids below the neutral head's opening, in blink units.

    Both openings are measured in the photo view, so head turn cancels. Lids are lowered only
    on clear evidence. A turned head, a downward gaze, a squint or a smile keeps the neutral opening.
    """
    a, b = p[head.I][:, :2], head.project(v[head.model().L], cam)[:, :2]
    turn = float(abs(cam[2, 0]) / head.scale(cam))

    def size(q, k):
        gap = np.linalg.norm(q[k + 1] - q[k + 5]) + np.linalg.norm(q[k + 2] - q[k + 4])
        return np.array([gap / 2, np.linalg.norm(q[k] - q[k + 3])])

    seen, model = (np.array([size(q, k) for k in (42, 36)]) for q in (a, b))
    ratio = float(seen[:, 0].sum() / model[:, 0].sum())
    down = max(blend.get("eyeLookDownLeft", 0), blend.get("eyeLookDownRight", 0))
    shut = max(blend.get("eyeBlinkLeft", 0), blend.get("eyeBlinkRight", 0))
    skew = float(abs(np.log(seen[0, 0] * model[1, 0] / (seen[1, 0] * model[0, 0]))))
    smile = max(blend.get("mouthSmileLeft", 0), blend.get("mouthSmileRight", 0))
    clear = turn < 0.6 and down < 0.45 and shut < 0.45 and smile < 0.4 and skew < 0.3
    amount = float((0.97 - max(ratio, 0.72)) * 1.25) if clear and ratio < 0.9 else 0.0
    return amount, dict(ratio=round(ratio, 3), turn=round(turn, 2), clear=clear, blink=round(amount, 3))


def ratio(p):
    """Lid opening over eye width, from the landmark detector in three dimensions."""
    i = head.I
    q = p[i]

    def one(k):
        a = np.linalg.norm(q[k + 1] - q[k + 5]) + np.linalg.norm(q[k + 2] - q[k + 4])
        return a / 2 / np.linalg.norm(q[k] - q[k + 3])

    return np.array([one(42), one(36)])
