"""Three pictures for judging a head against the photo: compare.jpg shows the whole head, close.jpg the eyes, nose and
mouth, lower.jpg the lower face, the ears and both sides."""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from core.wholehead import lower, show
from core.wholehead.atlas import head
from .camera import Photo

OLD, NEW, INK = (60, 255, 90), (255, 60, 230), (255, 225, 90)
SIDES = {0: "front", -45: "right half", 45: "left half", -90: "right side", 90: "left side"}


def say(im, y, text, color=INK, x=24):
    font = ImageFont.load_default(20)
    ImageDraw.Draw(im).text((x, y), text, fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def beside(images):
    images = [np.asarray(im) for im in images]
    out = np.full((max(im.shape[0] for im in images), sum(im.shape[1] for im in images), 3), 30, "u1")
    x = 0
    for im in images:
        out[: im.shape[0], x : x + im.shape[1]] = im
        x += im.shape[1]
    return out


def stack(rows):
    wide = max(r.shape[1] for r in rows)
    return Image.fromarray(np.vstack([np.pad(r, ((0, 0), (0, wide - r.shape[1]), (0, 0)), constant_values=30) for r in rows]))


def traced(photo, heads, features=False):
    """The photo with the outline of each head on top."""
    out = photo.image.copy()
    for v, color in heads:
        out[cv2.dilate(photo.outline(v, features).astype("u1"), np.ones((2, 2), "u1")) > 0] = color
    return out


def grid(im, step):
    """Thin lines every 5 mm. step: pixels per 5 mm. Every picture of the same part has them in the same place."""
    a = np.asarray(im).astype("f")
    for i in range(1, int(max(a.shape[:2]) / step) + 1):
        k, w = int(i * step), 0.34 if i % 2 == 0 else 0.15
        if k < a.shape[0]:
            a[k] += w * (np.array(INK) - a[k])
        if k < a.shape[1]:
            a[:, k] += w * (np.array(INK) - a[:, k])
    return Image.fromarray(a.astype("u1"))


def tiles(panels, title, box, unit, columns, wide=1960, most=520):
    """The same part of several pictures next to each other. box: left, top, right, bottom. unit: pixels per mm."""
    k = min(wide // columns / (box[2] - box[0]), most / (box[3] - box[1]))
    size = [int((box[i + 2] - box[i]) * k) for i in (0, 1)]
    cut = []
    for name, image, lines in panels:
        im = Image.fromarray(image).crop(tuple(map(int, box))).resize(size, Image.LANCZOS)
        cut.append(say(grid(im, 5 * unit * k) if lines else im, 8, name if cut else f"{name}, {title}", x=8))
    return [beside(cut[i : i + columns]) for i in range(0, len(cut), columns)]


def ruled(im, photo):
    H, W = photo.size
    d = ImageDraw.Draw(im)
    u = 10 * photo.unit
    for i in range(1, int(H / u)):
        d.line([0, i * u, 9 + 9 * (i % 5 == 0), i * u], fill=INK, width=2)
    for i in range(1, int(W / u)):
        d.line([i * u, H - 1, i * u, H - 10 - 9 * (i % 5 == 0)], fill=INK, width=2)
    return say(im, H - 48, "ticks: 10 mm")


def compare(first, where, heads, tc, tex, folder):
    """heads: {version name: vertices}, the parent first. One head alone is shown against the photo only."""
    names, shapes = list(heads), list(heads.values())
    tex = show.lit(tex)
    colors = [OLD, NEW][: len(shapes)]
    # Up to the top of the skull, and of the hair as far as the photo goes.
    photo = Photo(first, 820, where, above=46)
    f = photo.f
    # The expression that the head wears in these views is a rough one. It must not show teeth in a closed mouth.
    worn = photo.shown()

    def dressed(p, v, image=tex):
        return np.asarray(show.shade(p.screen(v), p.normals(v), f[worn], tc[worn], image, p.size))

    def clay(v, name, yaw, size, span=268, image=None):
        depth = 48 if abs(yaw) == 90 else 22
        im = show.draw_view(v, f, tc, image, yaw, size=size, span=span, center=(0, 14, depth))
        return say(im, 8, f"{name} {SIDES[yaw]}", x=8)

    lines = ruled(Image.fromarray(traced(photo, zip(shapes, colors))), photo)
    for i, (name, color) in enumerate(zip(names, colors)):
        say(lines, 8 + 24 * i, f"outline of {name}", color)
    H, W = photo.size
    top = beside(
        [
            lines,
            say(Image.fromarray(photo.image), 8, "photo"),
            say(Image.fromarray(dressed(photo, shapes[-1])), 8, f"{names[-1]} with the expression of the photo, lips and lids roughly"),
        ]
    )
    # Turned photos hide one side and most widths, so the front comes with and without its texture.
    w = 3 * W // 4
    front = [clay(v, n, 0, (int(1.02 * w), w), image=image) for image in (tex, None) for n, v in heads.items()]
    turned = [clay(v, n, yaw, (int(0.8 * w), w)) for yaw in (-45, 45) for n, v in heads.items()]
    rows = [front, turned] if len(heads) > 1 else [front + turned]
    im = stack([top, *map(beside, rows)])
    im.thumbnail((2000, 2000), Image.LANCZOS)
    im.save(folder / "compare.jpg", quality=93)

    photo = Photo(first, 2200, where)
    q = photo.screen(shapes[-1])[:9409]
    x, y, z = head.model().V[:9409].T
    panels = [("photo", photo.image, True), ("outlines", traced(photo, zip(shapes, colors), True), False)]
    panels += [(n, dressed(photo, v), True) for n, v in heads.items()]
    if len(heads) == 1:
        panels.append((names[0] + " without texture", dressed(photo, shapes[0], None), True))

    every = np.stack([photo.screen(v)[:9409, :2] for v in shapes])

    def part(title, mask, columns, more=(), most=520):
        lo = np.maximum(every[:, mask].min((0, 1)) - 14, 0)
        hi = np.minimum(every[:, mask].max((0, 1)) + 14, photo.size[::-1])
        return tiles([*panels, *more], title, [*lo, *hi], photo.unit, columns, most=most)

    bare = [(names[-1] + " without texture", dressed(photo, shapes[-1], None), True)] if len(heads) > 1 else []

    a = abs(x)
    stack(
        [
            *part("eyes. Strong lines 10 mm, faint lines 5 mm", (a < 50) & (y > 19) & (y < 62) & (z > 55), 2),
            *part("nose and mouth", (a < 31) & (y > -50) & (y < 22) & (z > 70), 4 + len(bare), bare),
        ]
    ).save(folder / "close.jpg", quality=92)

    rows = part("lower face", (a < 68) & (y > -98) & (y < -16) & (z > 12), 2, most=680)
    ears = np.zeros(9409, bool)
    ears[:] = lower.region()[3][:9409]
    seen, found = photo.ears(), []
    for name, side in (("right", -1), ("left", 1)):
        ear = ears & (x * side > 0)
        lo, hi = [k.astype(int) for k in (every[:, ear].min((0, 1)).clip(0), every[:, ear].max((0, 1)).clip(0))]
        found.append((int(seen[lo[1] : hi[1], lo[0] : hi[0]].sum()), name, ear))
    shown = [k for k in sorted(found, key=lambda k: -k[0]) if k[0] > 120 * photo.unit**2]
    if shown:
        rows.append(beside([part(f"{name} ear", ear, len(shown) * len(panels), most=560)[0] for _, name, ear in shown]))
    sides = [(v, n, yaw) for yaw in (-90, 90) for n, v in heads.items()]
    rows.append(beside([clay(*view, (470, 1960 // len(sides))) for view in sides]))
    stack(rows).save(folder / "lower.jpg", quality=92)
