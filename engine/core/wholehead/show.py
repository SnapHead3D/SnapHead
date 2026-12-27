from .atlas import head, look, draw, N
from glb import Scene
import sys
import numpy as np
from PIL import Image


INSIDE = [[63, 26, 25], [151, 70, 67], [223, 202, 187]]  # Colors of the socket, the gums and the teeth.


def lit(texture, share=1.0):
    """Teeth and gums in full light, or in the shade behind closed lips."""
    out = texture.copy()
    for i, color in enumerate(INSIDE[1:], 1):
        out[N:, 600 + 300 * i : 900 + 300 * i] = np.rint(np.multiply(color, share))
    return out


def atlas_for(folder, src, f, g, uv, eyes):
    canvas = np.zeros((N + 544, 2 * N, 3), dtype="uint8")
    canvas[N + 16 : N + 528, 16:528] = look.iris()
    tone = np.load(src / "original.npz")["color"][10300]
    for i, col in enumerate([*INSIDE, tone]):
        canvas[N:, 600 + 300 * i : 900 + 300 * i] = col
    coords = np.zeros((len(g), 3, 2))
    for i in [0, 1]:
        sel = g[: len(uv)] == i
        coords[: len(uv)][sel] = draw.uvpix(uv[sel] - [i, 0], N) + [N * i, 0]
    for i in [2, 3, 4]:
        coords[g == i] = [750 + 300 * (i - 2), N + 240]
    iris = g >= 5
    coords[iris] = draw.uvpix(eyes[f[iris]], 512) + [16, N + 16]
    wh = np.array(canvas.shape[1::-1])
    tex = (coords + 0.5) / wh
    coded = np.rint(tex * 65535).astype("uint16")
    lookup = np.zeros(((coded.size + 1023) // 1024, 1024, 3), "uint8")
    raw = lookup.reshape(-1, 3)[: coded.size]
    c = coded.reshape(-1, 2)
    raw[0::2, :2] = c >> 8
    raw[1::2, :2] = c & 255
    assert np.array_equal(raw[0::2, :2].astype("u2") * 256 + raw[1::2, :2], c)

    def save(tag, img):
        Image.fromarray(img).save(folder / (tag + ".png"))

    save("uv16", lookup)
    canvas[:N, :N] = np.asarray(Image.open(src / "skin.png"))
    canvas[:N, N:] = tone
    save("oldAtlas", canvas)
    canvas[:N] = np.asarray(Image.open(folder / "skin.png"))
    save("newAtlas", canvas)
    return tex


def draw_view(
    v, f, tc, img, yaw=0, span=283, center=(0, 18, 22), size=(764, 714), pitch=0
):
    (P, R) = look.posed(v, yaw, size, span, center)
    if pitch:
        r = np.radians(pitch)
        A = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        R = R @ A
        P = (v - center) @ R * [1, -1, 1] * size[0] / span + [
            size[1] / 2,
            size[0] / 2,
            0,
        ]
    return shade(P, head.normals(v, f) @ R, f, tc, img, size)


def shade(P, nn, f, tc, img, size):
    """Draw projected vertices P with their normals nn in the frame of the viewer."""
    z = P[f].reshape(-1, 3)
    attrs = np.c_[nn[f].reshape(-1, 3), tc.reshape(-1, 2)]
    (data, dep) = draw.raster(z, np.arange(len(z)).reshape(-1, 3), size, attrs)
    n = head.norm(data[:, :, :3])
    L = (
        0.24
        + 0.69 * look.unit(n @ head.norm(np.array([-0.53, 0.64, 0.85])))
        + 0.16 * look.unit(n @ head.norm(np.array([0.66, 0.05, 0.5])))
    )
    if img is None:
        col = L[:, :, None] * [222.0, 218.0, 210.0]
    else:
        col = draw.remap(img, data[:, :, 3:5] * img.shape[1::-1] - 0.5) * (
            0.51 + 0.49 * L[:, :, None]
        )
    col[dep < -900000.0] = [30, 35, 43]
    return Image.fromarray(look.byte(col))


def export(folder, v, f, tc, g):
    s = Scene()
    n = head.normals(v, f)
    tex = s.texture(folder / "newAtlas.png")
    for i, name in enumerate(["Skin", "Scalp", "Socket", "Gums", "Teeth", "Eyes"]):
        sel = g >= 5 if i == 5 else g == i
        pairs = np.column_stack(
            [f[sel].ravel(), np.rint(tc[sel].reshape(-1, 2) * 65535).astype(int)]
        )
        (keys, inv) = np.unique(pairs, axis=0, return_inverse=True)
        ids = keys[:, 0]
        s.part(
            name,
            v[ids],
            inv.reshape(-1, 3),
            tex=tex,
            uv=keys[:, 1:] / 65535 * [1, -1] + [0, 1],
            N=n[ids],
            rough=0.16 if name == "Eyes" else 0.88,
        )
    s.save(folder / "whole.glb")
