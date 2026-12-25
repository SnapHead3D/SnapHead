"""Two pictures for judging an edit: compare.jpg shows the whole head, close.jpg the features, the lower face and both sides."""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from core.wholehead import show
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


def traced(photo, heads):
    """The photo with the outline of each head on top."""
    out = photo.image.copy()
    for v, color in heads:
        out[cv2.dilate(photo.outline(v).astype("u1"), np.ones((2, 2), "u1")) > 0] = color
    return out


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
    colors = [OLD, NEW][: len(shapes)]
    photo = Photo(first, 900, where)
    f = photo.f

    def dressed(p, v):
        return np.asarray(show.shade(p.screen(v), p.normals(v), f, tc, tex, p.size))

    def clay(v, name, yaw, size, span=215, image=None):
        depth = 48 if abs(yaw) == 90 else 22
        im = show.draw_view(v, f, tc, image, yaw, size=size, span=span, center=(0, -8, depth))
        return say(im, 8, f"{name} {SIDES[yaw]}", x=8)

    lines = ruled(Image.fromarray(traced(photo, zip(shapes, colors))), photo)
    for i, (name, color) in enumerate(zip(names, colors)):
        say(lines, 8 + 24 * i, f"outline of {name}", color)
    H, W = photo.size
    top = beside(
        [
            lines,
            say(Image.fromarray(photo.image), 8, "photo"),
            say(Image.fromarray(dressed(photo, shapes[-1])), 8, f"{names[-1]} placed on the photo, eyes and mouth approximate"),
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

    photo = Photo(first, 1700, where)
    q = photo.screen(shapes[-1])[:9409]
    x, y, z = head.model().V[:9409].T
    x = abs(x)
    panels = [photo.image, traced(photo, zip(shapes, colors)), *[dressed(photo, v) for v in shapes]]
    rows = []
    for title, part in (
        ("eyes, nose and mouth", (x < 48) & (y > -48) & (y < 60) & (z > 55)),
        ("lower face", (x < 66) & (y > -98) & (y < -14) & (z > 20)),
    ):
        lo = np.maximum(q[part, :2].min(0) - 12, 0).astype(int)
        hi = np.minimum(q[part, :2].max(0) + 12, photo.size[::-1]).astype(int)
        cut = [Image.fromarray(p[lo[1] : hi[1], lo[0] : hi[0]].copy()) for p in panels]
        h = int(1960 / sum(c.width / c.height for c in cut))
        cut = [c.resize((int(c.width * h / c.height), h), Image.LANCZOS) for c in cut]
        rows.append(beside([say(c, 8, t, x=8) for c, t in zip(cut, ["photo, " + title, "outlines", *names])]))
    sides = [(v, n, yaw) for yaw in (-90, 90) for n, v in heads.items()]
    rows.append(beside([clay(*view, (470, 1960 // len(sides))) for view in sides]))
    stack(rows).save(folder / "close.jpg", quality=92)
