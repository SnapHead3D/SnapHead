"""Find an intact face before trying smaller windows. Preserve EXIF-corrected coordinates."""

import json
import numpy as np
from PIL import Image, ImageOps
from headio import common as c
from core.surfacecode.program import need

root = c.ROOT
import mediapipe as mp
from mediapipe.tasks.python import vision as vs

AMBIGUOUS = "Multiple faces. Use --box LEFT TOP RIGHT BOTTOM to select one."


def detect(detector, patch, offset, margin):
    found = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(patch))
    )
    need(len(found.face_landmarks) <= 1, AMBIGUOUS)
    if not found.face_landmarks:
        return []
    p = np.array([[v.x, v.y] for v in found.face_landmarks[0]])
    if (
        not p.size
        or not np.isfinite(p).all()
        or np.any(p < margin)
        or np.any(p > 1 - margin)
    ):
        return []
    x, y, w, h = offset
    p = p * [w, h] + [x, y]
    a, b = p.min(0), p.max(0)
    span = float(max(b - a))
    return [[*((a + b) / 2), span]] if span > 0 else []


def background_patch(im, row):
    """Require agreement from two independent parsers before dismissing a small outlier."""
    from core.wholehead.parts import labels

    x, y, span = row
    half = int(0.8 * span)
    bounds = (int(x) - half, int(y) - half, int(x) + half, int(y) + half)
    if half < 1 or bounds[0] < 0 or bounds[1] < 0 or bounds[2] > im.width or bounds[3] > im.height:
        return False
    patch = np.asarray(im.crop(bounds).resize((384, 384)).convert("RGB"))
    for name in ("r18", "b0"):
        center = labels(patch, name)[96:288, 96:288]
        if np.mean(center == 0) < 0.97 or np.isin(center, [4, 5, 10, 11, 12, 13]).any():
            return False
    return True


def resolve(im, full, rows):
    """Never discard a second face seen in the full image or in multiple windows."""
    if not full or len(rows) < 4:
        return rows
    anchor = np.asarray(full[0])
    dist = np.linalg.norm(np.asarray(rows)[:, :2] - anchor[:2], axis=1)
    far = np.flatnonzero(dist >= 0.35 * anchor[2])
    if len(far) != 1:
        return rows
    idx = int(far[0])
    row = rows[idx]
    rest = rows[:idx] + rows[idx + 1:]
    if row[2] >= 0.25 * anchor[2] or any(abs(v[2] / anchor[2] - 1) > 0.2 for v in rest):
        return rows
    if not background_patch(im, row):
        return rows
    return rest


def locate(detector, im):
    w, h = im.size
    full = detect(detector, im, (0, 0, w, h), 0.0)
    # A small face may be one of several. Search other windows before selecting it.
    if full and full[0][-1] >= min(w, h) * 0.5 and max(w, h) <= 1.8 * min(w, h):
        return full, "full"
    rows = list(full)
    for f in [1.0, 0.76, 0.47, 0.30]:
        side = int(min(w, h) * f)
        if f == 1.0 and w == h:
            continue

        def starts(n):
            if f == 1.0:
                return [(n - side) // 2]
            return np.linspace(
                0, n - side, min(9, 1 + int(np.ceil((n - side) / (0.55 * side))))
            ).astype(int)

        for y in starts(h):
            for x in starts(w):
                patch = im.crop((x, y, x + side, y + side)).resize(
                    (448, 448), Image.Resampling.LANCZOS
                )
                rows.extend(detect(detector, patch, (int(x), int(y), side, side), 0.01))
    need(bool(rows), "No complete face detected. Try a clearer portrait or use --box.")
    kept = resolve(im, full, rows)
    method = "windows" if not full else "full+windows"
    if len(kept) != len(rows):
        method += "+background-filter"
    rows = kept
    x, y, span = np.median(rows, 0)
    need(
        max(np.linalg.norm(np.array(rows)[:, :2] - [x, y], axis=1)) < 0.35 * span,
        AMBIGUOUS,
    )
    return rows, method


def crop(photo, folder, bounds=None):
    with Image.open(photo) as src:
        # A camera JPEG can carry additional preview frames in an MPO container.
        if src.format == "MPO":
            src.seek(0)
        im = ImageOps.exif_transpose(src).convert("RGB")
    w, h = im.size
    need(min(w, h) >= 96, "Use an image at least 96 pixels wide and tall.")
    if bounds is not None:
        need(
            isinstance(bounds, (tuple, list))
            and len(bounds) == 4
            and all(type(i) is int for i in bounds),
            "Use four integers for --box.",
        )
        x, y, u, v = bounds
        need(
            0 <= x < u <= w and 0 <= y < v <= h and min(u - x, v - y) >= 96,
            "Keep the box within the image and at least 96 pixels wide and tall.",
        )
        return save(photo, folder, im, bounds, [], "manual")
    base = mp.tasks.BaseOptions(
        model_asset_path=str(root / "snaphead/assets/face_landmarker.task")
    )
    with vs.FaceLandmarker.create_from_options(
        vs.FaceLandmarkerOptions(base_options=base, num_faces=4)
    ) as detector:
        rows, method = locate(detector, im)
    x, y, span = np.median(rows, 0)
    bounds = [
        int(t)
        for t in (
            max(0, x - 0.88 * span),
            max(0, y - 1.01 * span),
            min(w, x + 0.88 * span),
            min(h, y + 0.81 * span),
        )
    ]
    need(
        min(bounds[2] - bounds[0], bounds[3] - bounds[1]) >= 96,
        "Face too small. Choose a closer portrait.",
    )
    return save(photo, folder, im, bounds, rows, method)


def save(photo, folder, im, bounds, rows, method):
    folder.mkdir(parents=True)
    dest = folder / "source.png"
    im.crop(bounds).save(dest)
    (folder / "box.json").write_text(
        json.dumps(
            dict(
                photo=c.sha(photo),
                crop=c.sha(dest),
                box=bounds,
                observations=rows,
                mode="automatic" if rows else "specified",
                method=method,
            ),
            indent=1,
        )
    )
    return dest
