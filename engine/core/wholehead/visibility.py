"""Source and surface confidence for single-image skin. No pose or vertex updates."""

from pathlib import Path

import cv2
import numpy as np

from core.relight.field import ramp

ROOT = Path(__file__).resolve().parents[2]
HAND = ROOT / "resources/visibility/hand_landmarker.task"
HAND_SHA = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def sensor(rgb):
    """Exclude only constant padding connected to the frame. Retain dark interior skin."""
    mask = np.zeros(rgb.shape[:2], "u1")
    for padded in (rgb.max(2) <= 4, rgb.min(2) >= 251):
        for axis in [0, 1]:
            strip = padded.mean(axis) >= 0.998
            border = (
                np.logical_and.accumulate(strip)
                | np.logical_and.accumulate(strip[::-1])[::-1]
            )
            if axis:
                mask[border, :] = 1
            else:
                mask[:, border] = 1
    return ~mask.astype(bool)


def face_parts(rgb, p):
    """Use both local parsers on a face-relative crop. A missing optional runtime is recorded."""
    if not (ROOT / "resources/visibility").exists():
        return np.ones(rgb.shape[:2], bool), np.zeros(rgb.shape[:2], bool), {}, None, None
    from .parts import labels, hashes

    size = 800
    xy = p[:, :2]
    center = (xy.max(0) + xy.min(0)) / 2
    width = np.ptp(xy, axis=0).max() * 1.56
    if not np.isfinite(width) or width < 32:
        raise ValueError("Insufficient face extent")
    M = cv2.getRotationMatrix2D(tuple(center), 0.0, size / width)
    M[:, 2] += size / 2 - center
    crop = cv2.warpAffine(rgb, M, (size, size))
    votes = np.zeros((size, size), np.uint8)
    lips = np.zeros_like(votes)
    skin = np.zeros_like(votes)
    open_mouth = np.zeros_like(votes)
    for parser in ("r18", "b0"):
        for sign in (1, -1):
            seg = labels(crop[:, ::sign].copy(), parser)[:, ::sign]
            lips += np.isin(seg, [12, 13])
            skin += seg == 1
            open_mouth += seg == 11
            votes += np.isin(seg, [1, 2, 3, 4, 5, 10, 11, 12, 13])
    mask = cv2.warpAffine(
        (votes >= 3).astype("u1"),
        M,
        rgb.shape[1::-1],
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
    lip = cv2.warpAffine(
        (lips >= 3).astype("u1"),
        M,
        rgb.shape[1::-1],
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
    bare, teeth = [
        cv2.warpAffine((x >= 3).astype("u1"), M, rgb.shape[1::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        for x in (skin, open_mouth)
    ]
    return mask.astype(bool), lip.astype(bool), hashes, bare, teeth


def hands(rgb, p, sha):
    """Conservative hulls. A hand can be classified as facial skin by both parsers."""
    result = np.zeros(rgb.shape[:2], np.uint8)
    if not HAND.is_file():
        return result.astype(bool), None
    if sha(HAND) != HAND_SHA:
        raise ValueError("Hand detector digest mismatch")
    import mediapipe as mp
    from mediapipe.tasks.python import vision as vs

    opts = vs.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND)),
        num_hands=3,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.35,
    )
    with vs.HandLandmarker.create_from_options(opts) as reader:
        found = reader.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        )
    for hand in found.hand_landmarks:
        pts = np.array([(v.x * rgb.shape[1], v.y * rgb.shape[0]) for v in hand])
        cv2.fillConvexPoly(result, cv2.convexHull(np.rint(pts).astype("i")), 1)
    if result.any():
        margin = int(np.ceil(np.ptp(p[:, :2], axis=0).max() * 0.068))
        result = cv2.dilate(
            result, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1,) * 2)
        )
    return result.astype(bool), len(found.hand_landmarks)


def source(rgb, d, head, look):
    xy = d["p"]
    frame = sensor(rgb)
    face, lips, models, bare, teeth = face_parts(rgb, xy)
    hand, n = hands(rgb, xy, head.sha)
    oval = np.zeros(rgb.shape[:2], "u1")
    cv2.fillPoly(oval, [np.int32(xy[head.OVAL, :2])], 1)
    ok = oval.astype(bool) & (d["hair"] <= 0.3)

    def count(mask):
        return int((ok & mask).sum())

    stats = dict(
        available=int(ok.sum()),
        padding=count(~frame),
        hand=count(hand),
        outside_face=count(~face & frame & ~hand),
        hands=n,
        hand_model=HAND_SHA if n is not None else None,
        parsers=models,
        fallback=not bool(models) or n is None,
    )
    # The contour landmarks can lie behind the near lip and nose in profile.
    # Re-admit only pixels on which the semantic parsers agree.
    if models and abs(d["cam"][2, 0] / head.scale(d["cam"])) > 0.70:
        hull = np.zeros_like(oval)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.int32(xy[:468, :2])), 1)
        extra = (hull > 0) & ~ok & (d["hair"] <= 0.3) & frame & face & ~hand
        stats["profile_recovered"] = int(extra.sum())
        ok |= extra
    if models:
        # The landmarks end below the hairline and inside the jaw. Skin that touches the oval belongs to the face too.
        wide = cv2.dilate(oval, np.ones((3, 3), "u1"), iterations=max(1, int(0.12 * np.ptp(xy[:468, 1])))) > 0
        more = (bare & wide & frame & ~hand & (d["hair"] <= 0.12)) | ok
        _, part = cv2.connectedComponents(more.astype("u1"))
        ok = part == np.bincount(part[ok & (part > 0)]).argmax()
        face = face | bare
    ok &= frame & face & ~hand
    s = head.scale(d["cam"])
    distance = cv2.distanceTransform(np.pad(ok.astype("u1"), 1), cv2.DIST_L2, 5)[
        1:-1, 1:-1
    ]
    safe = distance > max(1.5, 1.1 * s)
    if np.count_nonzero(safe) < 64:
        raise ValueError("Not enough visible facial skin")
    # Block before inpainting so even adjacent hole interpolation cannot use invalid samples.
    clean = rgb.copy()
    clean[~safe] = np.median(rgb[safe], axis=0)
    color, _, _, _, _, holes = look.masks(clean, d, {}, None)
    stats["usable"] = int(safe.sum())
    vermilion = np.zeros_like(oval)
    cv2.fillPoly(vermilion, [np.int32(xy[head.I[48:60], :2])], 1)
    inside = (vermilion > 0) & safe & lips & (holes == 0)
    if inside.sum() >= max(24, s * s * 20):
        stats["lip_tone"] = np.median(rgb[inside], axis=0).tolist()
        # Teeth that show past the inner edge of the landmarks must not be painted on the lips.
        teeth = cv2.dilate(teeth.astype("u1"), np.ones((3, 3), "u1"), iterations=max(1, round(0.4 * s))) * (holes == 0)
        soft = cv2.GaussianBlur(teeth.astype("f"), (0, 0), max(0.6, 0.35 * s))[..., None]
        color = (color + soft * (stats["lip_tone"] - color.astype("f"))).round().astype(color.dtype)
    return color, safe, distance, holes, stats


def project(rgb, d, head, look, draw, n):
    color, safe, dist, holes, stats = source(rgb, d, head, look)
    cam = d["cam"]
    v = d["v"]
    P = head.project(v, cam)
    s = head.scale(cam)
    m = head.model()
    facing = (head.normals(v, m.skin) @ cam[:3, 2]) / s
    q, inside = look.skin_uv(n, np.c_[P, facing, m.V[: len(P)]])
    _, depth = draw.raster(P, m.skin, rgb.shape[:2])
    visible = inside & (
        q[:, :, 2] > draw.remap(depth, q, cv2.INTER_NEAREST) - max(1.2 * s, 2)
    )
    # Texture-space alignment only. Unprojected vertices and exported UVs stay fixed.
    x, y, z = q[:, :, 4:].transpose(2, 0, 1)
    yaw = cam[2, 0] / s
    sample_xy = q[:, :, :2].copy()
    if abs(yaw) > 0.67:
        moved = d["p"][head.I, :2] - P[m.L, :2]
        for indices, cx, cy, rx, ry in [
            (np.arange(48, 68), 0, -34, 37, 20),
            (np.arange(36, 42), -31, 34, 22, 16),
            (np.arange(42, 48), 31, 34, 22, 16),
        ]:
            shift = np.median(moved[indices], axis=0)
            bound = min(1, 5 * s / max(1.0e-5, np.linalg.norm(shift)))
            alpha = ramp((1 - ((x - cx) / rx) ** 2 - ((y - cy) / ry) ** 2) * 2) * ramp(
                (abs(yaw) - 0.67) / 0.1
            )
            sample_xy += alpha[:, :, None] * shift * bound
    valid = (draw.remap(safe.astype("f"), sample_xy) > 0.9999) & visible
    confidence = (
        valid
        * ramp((draw.remap(dist, sample_xy) - max(2.0, 1.25 * s)) / (s * 6))
        * ramp((q[:, :, 3] - 0.13) / 0.39)
    )
    # Depth break lines and the far side of the nose are not colour edges.
    edge = cv2.distanceTransform((confidence > 0).astype("u1"), cv2.DIST_L2, 5)
    confidence *= ramp((edge - 2) / 17)
    # Foreshortened eye/mouth patches can pick up a second projection of the near feature.
    far = (
        ramp((abs(yaw) - 0.45) / 0.26)
        * ramp((np.sign(yaw) * x - 5) / 16)
        * ramp((z - 47) / 30)
    )
    confidence *= 1 - far
    sample = draw.remap(color, sample_xy)
    mask = np.zeros_like(visible, np.uint8)
    mask[inside] = 60
    mask[confidence > 0.5] = 255
    mask[(confidence > 0.5) & (draw.remap(holes, sample_xy) > 0)] = 120
    stats.update(observed=int((confidence > 0.5).sum()), projected=int(visible.sum()))
    return sample, mask, confidence, safe, stats


def detail(color, confidence):
    """Normalized convolution keeps excluded black and foreground texels out of high frequencies."""
    w = confidence[:, :, None].astype("f")
    a = color.astype("f")
    mean = cv2.GaussianBlur(a * w, (0, 0), 5) / np.maximum(
        cv2.GaussianBlur(w[:, :, 0], (0, 0), 5)[:, :, None], 1.0e-6
    )
    return (a - mean) * (w > 0)


def filtered(color, weight, radius):
    """Never mix missing pixels into the other side through the blur."""
    w = weight.astype("f")
    a = cv2.GaussianBlur(color.astype("f") * w[:, :, None], (0, 0), radius)
    total = cv2.GaussianBlur(w, (0, 0), radius)
    return a / np.maximum(1.0e-6, total[:, :, None]), total


def symmetric(corrected, confidence, inside, feature, mid, x, y, z, anchor, holes):
    """Reflect only trusted evidence in the paired ICT facial UV chart.

    Mid frequencies can describe missing lid, nose or lip colour. Outside those
    areas, borrow only a broad skin tone with bounded contrast. No detail pass,
    iris, teeth, lighting, scalp or geometry is copied from the other side.
    """
    feature = feature * mid
    donor = confidence * inside * ~holes
    color = corrected.astype("f")
    small, w = filtered(color, donor, 2.4)
    # A clipped low-resolution field cannot transfer high-contrast marks intact.
    sl = slice(None, None, -1)
    skin = donor * (1 - feature)
    shape = (320, 320)
    low_w = cv2.resize(skin, shape, interpolation=cv2.INTER_AREA).astype("f")
    low = cv2.resize(
        (color - anchor).clip(-25, 25) * skin[:, :, None],
        shape,
        interpolation=cv2.INTER_AREA,
    )
    broad = cv2.GaussianBlur(low, (0, 0), 6)
    low_w = cv2.GaussianBlur(low_w, (0, 0), 6)
    tone = anchor + cv2.resize(
        broad / np.maximum(low_w[:, :, None], 0.05), color.shape[1::-1]
    )
    face = (
        ramp((z - 48) / 35)
        * ramp((y + 76) / 26)
        * ramp((86 - y) / 20)
        * ramp((72 - abs(x)) / 18)
    )
    need = (1 - confidence) * inside
    direct = need * feature * donor[:, sl] * ramp((w[:, sl] - 0.18) / 0.55)
    support = cv2.resize(low_w, color.shape[1::-1])
    soft = (
        0.58
        * need
        * (1 - feature)
        * face
        * donor[:, sl]
        * ramp((support[:, sl] - 0.15) / 0.6)
    )
    # Cap transferred contrast to reduce baked shadow and specular artifacts.
    contrast = (small - tone).clip(-82, 56)
    return direct, (tone + contrast)[:, sl], soft, tone[:, sl]


def lip_fill(head, look, draw, stats, confidence, borrowed):
    """Restrict fallback colour to the outer lip loop of the current ICT UV."""
    strength = np.zeros_like(confidence)
    if "lip_tone" not in stats:
        return strength
    m = head.model()
    uv, ft = look.mapping()
    ids = np.zeros(len(uv), int)
    ids[ft] = m.T
    boundary = np.array([uv[ids == i][0] for i in m.L[48:60]])
    cv2.fillPoly(
        strength, [np.rint(draw.uvpix(boundary, len(confidence))).astype("i")], 1.0
    )
    a = cv2.GaussianBlur(strength, (0, 0), 5)
    return a * ramp((0.95 - confidence - borrowed) / 0.85)
