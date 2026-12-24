"""Skin colour from every photo for the parts that the main photo does not show well.

The head already has an even skin tone there. The photos add marks, pores, stubble and a part of the hue. Their broad
light and shadow stay out, so the result keeps one light and shows no edge where a photo ends.
"""
import cv2
import numpy as np
from core.gnm_compare.inputs import sha
from core.wholehead import tone, visibility
from core.wholehead.atlas import N, chart, draw, head
from core.wholehead.lower import SKIN
from core.wholehead.parts import labels
from core.relight.field import ramp
from . import place

BARE = (1, 7, 8, 10, 14)  # Skin, ears, nose and neck in the parsers' label set.
WORN = (6, 9, 15)  # Glasses, earrings and necklaces.
HAIR = 17
LUMA = np.array([0.299, 0.587, 0.114], "f")
CAGE = 24591


def parse(image, points):
    """Bare skin and hair by votes of both parsers on both mirror images, on a crop around the head."""
    size = 800
    low, high = points.min(0), points.max(0)
    s = size / (max(high - low) * 1.25)
    M = np.c_[np.eye(2) * s, size / 2 - s * (low + high) / 2]
    crop = cv2.warpAffine(image, M, (size, size))
    skin, worn, hair = np.zeros((3, size, size), "u1")
    for name in ("r18", "b0"):
        for flip in (1, -1):
            seg = labels(crop[:, ::flip].copy(), name)[:, ::flip]
            skin += np.isin(seg, BARE)
            worn |= np.isin(seg, WORN).astype("u1")
            hair += seg == HAIR
    skin = (skin >= 3) & (cv2.dilate(worn, np.ones((9, 9), "u1")) == 0)

    def back(m):
        flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        return cv2.warpAffine(m.astype("u1"), M, image.shape[1::-1], flags=flags) > 0

    # The parsers take a hand on the face for facial skin.
    return back(skin) & ~visibility.hands(image, points, sha)[0], back(hair >= 2)


def strands(image, skin, hair, scale):
    """Loose hairs over the skin: long, thin, dark lines close to the hair. Pores and moles are short."""
    r = max(1, int(round(1.1 * scale)))
    lum = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    hat = cv2.morphologyEx(lum, cv2.MORPH_BLACKHAT, kernel)
    usual = np.median(hat[skin]) if skin.any() else 0
    line = ((hat > np.maximum(np.maximum(6, 0.08 * lum), 3.5 * usual)) & skin).astype("u1")
    near = cv2.dilate(hair.astype("u1"), np.ones((2 * int(14 * scale) + 1,) * 2, "u1")) > 0
    count, group, stats, _ = cv2.connectedComponentsWithStats(line, connectivity=8)
    span = np.hypot(stats[:, 2], stats[:, 3])
    keep = (span > 4 * scale) & (stats[:, 4] < 2.6 * r * span)
    touching = np.zeros(count, bool)
    touching[np.unique(group[near & (line > 0)])] = True
    keep &= touching
    keep[0] = False
    return cv2.dilate(keep[group].astype("u1"), np.ones((3, 3), "u1")) > 0


def blur(image, weight, radius):
    """Weighted blur with the radius in texels. Wide ones run on a small copy."""
    n = N if radius < 12 else N // 4
    a, w = image * weight[..., None], weight
    if n != N:
        a, w = [cv2.resize(t, (n, n), interpolation=cv2.INTER_AREA) for t in (a, w)]
    a, w = [cv2.GaussianBlur(t, (0, 0), radius * n / N) for t in (a, w)]
    a = a / np.maximum(w, 1e-3)[..., None]
    if n != N:
        a, w = [cv2.resize(t, (N, N)) for t in (a, w)]
    return a, w


def inward(mask, scale):
    """Distance from the edge of a mask in mm. The border of the photo counts as an edge."""
    padded = np.pad(mask.astype("u1"), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].astype("f") / scale


def sample(image, view, tie, identity, v):
    """For both skin charts: photo colour, how well the photo shows each texel, and where its detail is clean."""
    faces = head.model().skin
    p, q = place.into(tie, view, identity)
    n = head.normals(q, faces)
    facing = -(n * q).sum(1) / np.linalg.norm(q, axis=1)
    scale = view.focal / np.median(p[:, 2]) / 1000  # pixels per mm
    screen = np.c_[p[:, :2], -1000 * p[:, 2]]
    skin, hair = parse(image, view.points)
    clean = (skin & ~strands(image, skin, hair, scale)).astype("f")
    a = image.astype("f")
    r = max(1.6, 1.2 * scale)
    fill = cv2.GaussianBlur(a * clean[..., None], (0, 0), r)
    fill /= np.maximum(cv2.GaussianBlur(clean, (0, 0), r), 1e-3)[..., None]
    soft = cv2.GaussianBlur(clean, (0, 0), 0.7)[..., None]
    a = a * soft + fill * (1 - soft)
    if scale > 5:
        a = cv2.GaussianBlur(a, (0, 0), 0.18 * scale)
    inside_skin, off_hair = inward(skin, scale), inward(~hair, scale)
    _, depth = draw.raster(screen, faces, image.shape[:2])
    extra = np.zeros((CAGE, 7))
    extra[:SKIN] = np.c_[screen, facing, head.model().V[:SKIN]]
    result = []
    for tile in range(2):
        s, inside = chart(tile, v, extra)
        xy, z, turned = s[:, :, 3:5].astype("f"), s[:, :, 5], s[:, :, 6]
        seen = inside & (z > draw.remap(depth, xy, cv2.INTER_NEAREST) - 2.5)
        w = seen * ramp((draw.remap(inside_skin, xy) - 1.2) / 5) * ramp((turned - 0.22) / 0.4)
        edge = cv2.distanceTransform((w > 0).astype("u1"), cv2.DIST_L2, 5)
        w = (w * ramp((edge - 1) / 40)).astype("f")
        fine = (ramp((draw.remap(off_hair, xy) - 2) / 7) * seen).astype("f")
        result.append((draw.remap(a, xy), w, s[:, :, 7:10], fine))
    return result, scale


def quiet(t):
    """Ears and the skin in front of them. Small shifts show there, so their folds come from the shape alone."""
    x, y, z = np.abs(t[..., 0]), t[..., 1], t[..., 2]
    front = ramp((x - 56) / 8) * ramp((z + 26) / 6) * ramp((44 - z) / 14) * ramp((y + 32) / 8) * ramp((56 - y) / 10)
    return np.maximum(tone.regions(t)["ear"], front)


def layer(color, weight, current, t, fine, brightness):
    """The photo's marks and a part of its hue on the tone that the head already has."""
    calm = quiet(t)
    low, support = blur(color, weight, 60)
    mid, _ = blur(color, weight, 9)
    base, _ = blur(current, np.ones(weight.shape, "f"), 60)
    # The same contrast on dark and light skin, not the same step.
    s = float(np.clip(brightness / 170, 0.4, 1))
    offset = (mid - base) * ramp(support / 0.2)[..., None]
    light = (offset @ LUMA)[..., None]
    hue = np.clip(offset - light, -9 * s, 9 * s)
    broad = 0.22 * np.clip(light, -26 * s, 12 * s)
    folds = np.clip((mid - low) @ LUMA, -30 * s, 30 * s) * 0.18
    detail = np.clip(color - mid, -60 * s, 16 * s) * (fine * (1 - 0.85 * calm))[..., None]
    kept = (current - base) * (1 - ramp(weight / 0.8))[..., None]
    return base + kept + 0.7 * hue + broad + folds[..., None] + detail


def apply(atlas, support, images, views, tie, identity, v):
    """Returns the finished atlas, its support map and a note for each photo. The main photo comes first."""
    atlas, support = atlas.copy(), support.copy()
    current = [atlas[:N, i * N : (i + 1) * N].astype("f") for i in range(2)]
    known = [support[:, i * N : (i + 1) * N].astype("f") / 255 for i in range(2)]
    trusted = known[0] > 0.75
    brightness = float(np.median(current[0][trusted])) if trusted.any() else 140.0
    layers, notes = [], []
    for image, view in zip(images, views):
        tiles, scale = sample(image, view, tie, identity, v)
        color, w, t, _ = tiles[0]
        # Match exposure and white balance on the cheeks that the main photo shows as well.
        shared = (w > 0.5) & trusted & (t[:, :, 1] > -60)
        gain = np.ones(3, "f")
        if shared.sum() > 500:
            lum = color.mean(-1)
            low, high = np.percentile(lum[shared], [15, 90])
            shared &= (lum > low) & (lum < high)
            gain = (np.median(current[0][shared], 0) / np.median(color[shared], 0).clip(1)).clip(0.4, 2.5).astype("f")
        layers.append(
            [(layer(c * gain, w, current[i], t, fine, brightness), w) for i, (c, w, t, fine) in enumerate(tiles)]
        )
        notes.append(dict(pixels_per_mm=round(float(scale), 2), gain=gain.round(3).tolist(), shared=int(shared.sum())))
    for i in range(2):
        w = np.stack([one[i][1] for one in layers])
        share = w**3 / np.maximum((w**3).sum(0), 1e-6)
        mixed = sum(one[i][0] * k[..., None] for one, k in zip(layers, share))
        use = w.max(0) * (1 - ramp((known[i] - 0.1) / 0.7))
        out = current[i] + (mixed - current[i]) * use[..., None]
        area = np.s_[:N, i * N : (i + 1) * N]
        atlas[area] = np.rint(out).clip(0, 255).astype("u1")
        support[area] = np.rint(255 * np.maximum(known[i], 0.95 * use)).astype("u1")
        for note, k in zip(notes, share):
            note["texels"] = note.get("texels", 0) + int(((k * use) > 0.5).sum())
    return atlas, support, notes
