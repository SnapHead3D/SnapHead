"""Find an intact face before trying smaller windows. Preserve EXIF-corrected coordinates."""

import json
import numpy as np
from PIL import Image, ImageOps
from headio import common as c
from core.surfacecode.program import need

root = c.ROOT
import mediapipe as mp
from mediapipe.tasks.python import vision as vs

AMBIGUOUS = (
    "The photo shows more than one person of similar size. "
    "Use --box LEFT TOP RIGHT BOTTOM to select one."
)
NO_FACE = "No complete face detected. Try a clearer portrait or use --box."
# A second face counts from this fraction of the main face size.
RIVAL = 0.35


def detect(detector, patch, offset, margin):
    found = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(patch))
    )
    x, y, w, h = offset
    rows = []
    for face in found.face_landmarks:
        p = np.array([[v.x, v.y] for v in face])
        if (
            not p.size
            or not np.isfinite(p).all()
            or np.any(p < margin)
            or np.any(p > 1 - margin)
        ):
            continue
        p = p * [w, h] + [x, y]
        a, b = p.min(0), p.max(0)
        span = float(max(b - a))
        if span > 0:
            rows.append([*((a + b) / 2), span])
    return rows


def quarter_turns(detector, im, bounds):
    """Counterclockwise quarter turns that bring a sideways face upright. Small tilts stay."""
    found = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(im.crop(bounds)))
    )
    if not found.face_landmarks:
        return 0
    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    face = max(found.face_landmarks, key=lambda f: np.ptp([v.y for v in f]) + np.ptp([v.x for v in f]))
    a, b = [np.array([face[i].x * w, face[i].y * h]) for i in (33, 263)]
    roll = np.degrees(np.arctan2(*(b - a)[::-1]))
    return int(np.floor((roll + 45) / 90)) % 4 if abs(roll) > 50 else 0


def reads_upright(patch):
    """How many of the two face parsers see the eyes above the mouth."""
    from core.wholehead.parts import labels

    a = np.asarray(patch.resize((384, 384)).convert("RGB"))
    votes = 0
    for name in ("r18", "b0"):
        found = labels(a, name)
        eyes, mouth = [np.argwhere(np.isin(found, k)) for k in ([4, 5], [11, 12, 13])]
        if len(eyes) >= 20 and len(mouth) >= 80:
            down, across = mouth.mean(0) - eyes.mean(0)
            votes += bool(down > abs(across))
        elif len(mouth) >= 80:
            frame = np.argwhere(found == 6)
            nose = np.argwhere(found == 10)
            if len(frame) >= 350 and len(nose) >= 140:
                origin = frame.mean(0)
                down, across = mouth.mean(0) - origin
                dy = nose[:, 0].mean() - origin[0]
                votes += bool(down > max(abs(across), 45.) and 0 < dy < down)
    return votes


def groups(rows):
    """Collect repeated detections of the same face, largest detection first."""
    out = []
    for row in sorted(rows, key=lambda r: -r[2]):
        for g in out:
            x, y, span = np.median(g, 0)
            if np.hypot(row[0] - x, row[1] - y) < 0.35 * span:
                g.append(row)
                break
        else:
            out.append([row])
    return out


def window(im, row):
    x, y, span = row
    half = max(8, int(0.8 * span))
    box = (int(x) - half, int(y) - half, int(x) + half, int(y) + half)
    return np.asarray(im.crop(box).resize((384, 384)).convert("RGB"))


def is_object(im, row, skin=0.08):
    """Camera lenses and other round things can pass for a face. They show almost no skin."""
    from core.wholehead.parts import labels

    face = [1, 2, 3, 4, 5, 6, 10, 11, 12, 13]
    return bool(np.isin(labels(window(im, row), "r18")[96:288, 96:288], face).mean() < skin)


def is_person(im, row):
    """Both parsers must see no facial features before a detection is dismissed."""
    from core.wholehead.parts import labels

    if is_object(im, row):
        return False
    patch = window(im, row)
    for name in ("r18", "b0"):
        center = labels(patch, name)[64:320, 64:320]
        if np.isin(center, [4, 5]).sum() >= 40 and np.isin(center, [10, 11, 12, 13]).sum() >= 150:
            return True
    return False


def resolve(im, rows):
    """Keep the main face. Stop when another person of similar size is present."""
    found = groups(rows)
    repeated = [g for g in found if len(g) > 1] or found
    repeated = sorted(repeated, key=lambda g: -np.median(g, 0)[2])
    main = repeated[0]
    if len(found) > 1:
        main = next((g for g in repeated if not is_object(im, np.median(g, 0))), main)
    x, y, span = np.median(main, 0)
    others = []
    for g in found:
        if g is main:
            continue
        row = np.median(g, 0)
        others.append([float(v) for v in row])
        # A window that cuts the main face can report a smaller face inside it.
        if np.hypot(row[0] - x, row[1] - y) < 0.55 * span or row[2] < RIVAL * span:
            continue
        need(not is_person(im, row), AMBIGUOUS)
    return main, others


def locate(detector, im):
    w, h = im.size
    full = detect(detector, im, (0, 0, w, h), 0.0)
    # A small face may be one of several. Search other windows before selecting it.
    if len(full) == 1 and full[0][-1] >= min(w, h) * 0.5 and max(w, h) <= 1.8 * min(w, h):
        return full, "full", []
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
    need(bool(rows), NO_FACE)
    kept, others = resolve(im, rows)
    return kept, "full+windows" if full else "windows", others


def around(rows, im):
    x, y, span = np.median(rows, 0)
    return [
        int(t)
        for t in (
            max(0, x - 0.88 * span),
            max(0, y - 1.01 * span),
            min(im.width, x + 0.88 * span),
            min(im.height, y + 0.81 * span),
        )
    ]


def note(folder, turns):
    """Record that the box refers to the photo after quarter turns counterclockwise."""
    path = folder / "box.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), turned=90 * turns), indent=1))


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
    base = mp.tasks.BaseOptions(
        model_asset_path=str(root / "snaphead/assets/face_landmarker.task")
    )
    with vs.FaceLandmarker.create_from_options(
        vs.FaceLandmarkerOptions(base_options=base, num_faces=4)
    ) as detector:
        if bounds is not None:
            patch = im.crop(bounds)
            turns = quarter_turns(detector, im, bounds)
            if turns or not reads_upright(patch):
                votes = {n: reads_upright(patch.rotate(90 * n, expand=True)) for n in dict.fromkeys((turns, 2, 1, 3))}
                best = max(votes, key=votes.get)
                turns = best if votes[best] else turns
            return save(photo, folder, im, bounds, [], "manual", turns=turns)

        def attempt(n):
            view = im.rotate(90 * n, expand=True) if n else im
            found = locate(detector, view)
            area = around(found[0], view)
            return view, *found, area, quarter_turns(detector, view, area)

        turns, lying = 0, 0
        try:
            best = attempt(0)
            lying = best[-1]
        except ValueError as error:
            if str(error) != NO_FACE:
                raise
            best, refusal = None, error
        initial_votes = 0 if best is None or lying else reads_upright(im.crop(best[4]))
        if initial_votes < 2:
            # The detector can fit an upright face to a turned photo, or miss it. Follow the direction that the
            # parsers read as upright, and leave the photo alone when they read none.
            most = initial_votes
            for n in dict.fromkeys((lying, 2, 1, 3)):
                if not n:
                    continue
                try:
                    view = attempt(n)
                except ValueError:
                    continue
                votes = 0 if view[-1] else reads_upright(view[0].crop(view[4]))
                if votes and is_object(view[0], np.median(view[1], 0)):
                    votes = 0
                if votes > most or (n == lying and not most):
                    best, turns, most = view, n, votes
                if most == 2:
                    break
        if best is None:
            raise refusal
        im, rows, method, others, bounds, _ = best
        # Nothing but an object was found, in any direction.
        need(reads_upright(im.crop(bounds)) or not is_object(im, np.median(rows, 0), 0.25), NO_FACE)
    need(
        min(bounds[2] - bounds[0], bounds[3] - bounds[1]) >= 96,
        "Face too small. Choose a closer portrait.",
    )
    dest = save(photo, folder, im, bounds, rows, method, others)
    if turns:
        note(folder, turns)
    return dest


def save(photo, folder, im, bounds, rows, method, others=(), turns=0):
    folder.mkdir(parents=True)
    dest = folder / "source.png"
    patch = im.crop(bounds)
    (patch.rotate(90 * turns, expand=True) if turns else patch).save(dest)
    (folder / "box.json").write_text(
        json.dumps(
            dict(
                photo=c.sha(photo),
                crop=c.sha(dest),
                box=bounds,
                observations=rows,
                mode="automatic" if rows else "specified",
                method=method,
                ignored=list(others),
                **(dict(turned=90 * turns) if turns else {}),
            ),
            indent=1,
        )
    )
    return dest
