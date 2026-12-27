import hashlib
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from core.wholehead.atlas import draw, head, ramp
from PIL import Image
from pathlib import Path
from core.wholehead import tone
from .junction import match

SIZE = 1280
PITCH = 6
SHADE = 0.7


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-08)


def load(src):
    mesh = np.load(src / "form.npz")
    f = mesh["f"]
    a = (
        np.asarray(Image.open(src / "uv16.png"))
        .reshape(-1, 3)[: f.size * 2, :2]
        .astype("f")
    )
    uv = ((a[::2] * 256 + a[1::2]) / 65535).reshape(-1, 3, 2)
    return (mesh["new"], f, mesh["g"], uv)


def donors(v, f, g, uv, original, weight):
    take = g == 0
    p = v[f[take]].reshape(-1, 3) * [PITCH, -PITCH, 1] + [480, 570, 0]
    tex = uv[take].reshape(-1, 2) * original.shape[1::-1] - 0.5
    (field, dep) = draw.raster(p, np.arange(len(p)).reshape(-1, 3), (1080, 960), tex)
    rgb = draw.remap(original, field).astype("f")
    support = draw.remap(weight, field)
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype="f")
    candidates = []
    for y in [1, 7, 13, 61, 67]:
        for x in [-44, -38, -32, 32, 38, 44] if y < 20 else [-21, -12, 0, 12, 21]:
            (i, j) = (480 + x * PITCH, 570 - y * PITCH)
            roi = np.s_[j - 36 : j + 36, i - 36 : i + 36]
            patch_lum = lum[roi]
            if np.min(dep[roi]) < 55 or np.mean(support[roi]) < 108:
                continue
            (p10, p90) = np.percentile(patch_lum, [10, 90])
            mean = np.median(patch_lum)
            if p10 < mean * 0.54 or p90 > 246:
                continue
            resid = rgb[roi] - cv2.GaussianBlur(rgb[roi], (0, 0), 7)
            diff = resid.mean(-1)
            contrast = np.percentile(abs(diff), 75)
            score = (p90 - p10) / (mean + 1) + 0.1 * (1 - np.mean(support[roi]) / 255)
            candidates.append((score, x, y, contrast, resid))
    if not candidates:
        # Preserve the observed atlas and synthesize only neutral fine grain.
        rng = np.random.default_rng(503)
        grain = rng.normal(0, .32, (8,60,60,1)).astype("f")
        return np.repeat(grain,3,axis=-1), dict(patches=[], contrast=0., amplitude=3.65,
                                               fallback="neutral grain, no visible donor")
    # Prefer even patches. Creases and stubble would repeat all over the scalp.
    keep = sorted(candidates)[:8]
    median = float(np.median([r[3] for r in keep]))
    tex = []
    for score, x, y, contrast, sample in keep:
        c = max(1, contrast)
        centered = sample[6:-6, 6:-6]
        centered -= centered.mean((0, 1))
        tex.append(np.clip(centered / c, -1.5, 1.7))
    return (
        tex,
        dict(
            patches=[[x, y] for (_, x, y, _, _) in keep],
            contrast=median,
            amplitude=float(np.clip(1.28 * median + 1.2, 3.65, 10.4)),
        ),
    )


def synth(samples, rng):
    step = 30
    n = step * 36
    img = np.zeros((n, n, 3), "f")
    w = np.zeros((n, n), "f")
    t = np.sin(np.pi * (np.arange(60) + 0.5) / 60) ** 2
    window = np.outer(t, t).astype("f")
    for j in range(0, n, step):
        for i in range(0, n, step):
            patch = samples[rng.integers(len(samples))]
            patch = np.rot90(patch, rng.integers(4))
            if rng.uniform() < 0.5:
                patch = patch[:, ::-1]
            index = np.ix_((j + np.arange(60)) % n, (i + np.arange(60)) % n)
            img[index] += patch * window[..., None]
            w[index] += window * window
    img /= np.sqrt(w[..., None])
    return img


def standardized(x):
    return (x - x.mean()) / max(x.std(), 1e-06)


def tile(samples, stats, seed):
    rng = np.random.default_rng(seed)
    rgb = synth(samples, rng)
    n = len(rgb)

    def blur(a, s):
        b = int(4 * s) + 2
        return cv2.GaussianBlur(
            cv2.copyMakeBorder(a, b, b, b, b, cv2.BORDER_WRAP), (0, 0), s
        )[b:-b, b:-b]

    def cloud(s):
        return standardized(blur(rng.standard_normal((n, n), dtype="f"), s))

    def dots(count, sigma):
        impulses = np.zeros((n, n), "f")
        (j, i) = rng.integers(n, size=(2, count))
        impulses[j, i] = rng.uniform(0.35, 1.0, count)
        return blur(impulses, sigma) * (2 * np.pi * sigma * sigma)

    pores = dots(50500, 0.82) + 0.72 * dots(11000, 1.47)
    pores = np.clip(pores, 0, 1.28)
    rim = blur(pores, 1.12) - blur(pores, 2.8)
    fine = cloud(0.64)
    clump = cloud(7.5)
    relief = -pores + 0.8 * rim + 0.055 * fine + 0.058 * cloud(1.65)
    a = np.ones((n, n), "u1")
    a[tuple(rng.integers(0, n, size=(2, 12400)))] = 0
    (_, labels) = cv2.distanceTransformWithLabels(
        a, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    seam = np.maximum(
        labels != np.roll(labels, 1, axis=0), labels != np.roll(labels, 1, axis=1)
    )
    relief -= 0.077 * standardized(blur(seam.astype("f"), 0.72))
    (dx, dy) = [
        cv2.Sobel(relief, cv2.CV_32F, i, 1 - i, ksize=3, scale=0.125) for i in [1, 0]
    ]
    lum = standardized(rgb.mean(2))
    chroma = rgb - rgb.mean(2, keepdims=True)
    melanin = cloud(14) * 1.45 + cloud(4.2) * 1.1
    flush = cloud(19) * 0.7 + cloud(6) * 0.5
    amp = stats["amplitude"]
    local = np.clip(1 + 0.13 * clump, 0.65, 1.4)
    pigment = (
        0.72 * amp * lum
        + (0.65 + 0.07 * amp) * fine
        - (10 + 0.93 * amp) * (pores - pores.mean())
        + 5.2 * rim
    )
    rare = dots(1250, 1.8)
    pigment += np.clip(rare.mean() - rare, -1, 1) * 21
    pigment = np.clip(pigment * local, -39, 29)
    tone = pigment[..., None] * np.array([0.83, 1, 1.02], "f") + np.clip(
        chroma * 1.8, -3.5, 3.5
    )
    tone += melanin[..., None] * np.array([0.73, 1.0, 1.07], "f") + flush[
        ..., None
    ] * np.array([0.9, -0.44, -0.44], "f")
    grad = np.dstack([dx, dy]) * (0.54 + 0.026 * amp) * local[..., None]
    rough = 0.11 * pores + 0.012 * clump + 0.016 * fine
    return (tone, grad, rough)


def world_field(xyz, n, patterns):
    (col, grad, rough) = patterns
    weights = unit(n**4)
    tone = np.zeros_like(xyz)
    slopes = np.zeros_like(xyz)
    gloss = np.zeros_like(xyz[..., 0])
    for axis in range(3):
        (i, j) = ((axis + 1) % 3, (axis + 2) % 3)
        (c, s) = (np.cos(0.61 * axis), np.sin(0.61 * axis))
        u = xyz[..., i] * c + xyz[..., j] * s
        w = xyz[..., j] * c - xyz[..., i] * s
        coords = np.stack([u * PITCH + 217 * axis, w * PITCH + 317 * axis], -1).astype(
            "f"
        )

        def sample(t):
            return cv2.remap(
                t, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
            )

        weight = weights[..., axis]
        tone += weight[..., None] * sample(col)
        g = sample(grad) * weight[..., None]
        slopes[..., i] += g[..., 0] * c - g[..., 1] * s
        slopes[..., j] += g[..., 0] * s + g[..., 1] * c
        gloss += weight * sample(rough)
    return (tone, slopes, gloss)


def raster(v, f, g, uv, tile, n, light):
    idx = g == tile
    face = f[idx]
    (a, b, c) = v[face].transpose(1, 0, 2)
    st = uv[idx] * [2 * SIZE, 1824] - [tile * SIZE, 0]
    (one, two, three) = st.transpose(1, 0, 2)
    du = two - one
    dv = three - one
    tangent = (b - a) * dv[:, 1:2] - (c - a) * du[:, 1:2]
    cross = (c - a) * du[:, :1] - (b - a) * dv[:, :1]
    sign = np.sign(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0])[:, None]
    attrs = np.column_stack(
        [
            v[face.ravel()],
            head.normals(v, f)[face.ravel()],
            np.repeat(unit(tangent) * sign, 3, axis=0),
            np.repeat(unit(cross) * sign, 3, axis=0),
            light[face.ravel()],
        ]
    )
    p = np.column_stack([st.reshape(-1, 2) * (n / SIZE) - 0.5, np.zeros(face.size)])
    (field, z) = draw.raster(
        p, np.arange(len(p)).reshape(-1, 3), (n, n), attrs, both=True
    )
    return (field, z > -1)


def fine_level(photo, support, extra, xyz):
    """Scale the synthetic skin so its fine contrast follows the person's own cheeks."""
    x, y, z = np.abs(xyz[..., 0]), xyz[..., 1], xyz[..., 2]
    luma = np.array([0.299, 0.587, 0.114], "f")

    def fine(img, area):
        lum = img.astype("f") @ luma
        band = (lum - cv2.GaussianBlur(lum, (0, 0), 4))[area]
        low, high = np.percentile(band, [16, 84])
        return (high - low) / 2

    cheek = (support >= 200) & (z > 60) & (x > 22) & (x < 48) & (y > -14) & (y < 16)
    side = (support < 40) & (z > 16) & (z < 55) & (x > 55) & (np.abs(y) < 40)
    if cheek.sum() < 1500 or side.sum() < 1500:
        return 0.7
    return float(np.clip(0.8 * fine(photo, cheek) / max(fine(extra, side), 1e-3), 0.3, 1.5))


def bake(src, dest):
    (src, dest) = (Path(src), Path(dest))
    dest.mkdir(parents=True, exist_ok=True)
    (v, f, g, uv) = load(src)
    original = np.array(Image.open(src / "newAtlas.png"))
    support = np.asarray(Image.open(src / "support.png"))
    # Only the main photo keeps its own shading. Skin from further photos comes without light and shadow.
    lit = src / "support-main.png"
    lit = np.asarray(Image.open(lit)) if lit.is_file() else support
    (samples, stats) = donors(v, f, g, uv, original, support)
    seed = int.from_bytes(
        hashlib.sha256(original[:SIZE].tobytes()).digest()[:4], "little"
    )
    stats["seed"] = seed
    patterns = tile(samples, stats, seed)
    level = None
    light = tone.occlusion(v, f)
    light = (light / np.percentile(light[f[g < 2]], 70)).clip(0, 1)
    cavity = np.full((1824, SIZE * 2), 255, "u1")
    response = 0.405 + 0.405 * float(ramp(np.float32((stats["contrast"] - 0.2) / 5.2)))
    stats["response"] = response
    n = 1920
    base = original.copy()
    normal = np.empty((int(n * 1824 / SIZE), 2 * n, 3), "u1")
    normal[:] = [128, 128, 255]
    roughness = np.full((1824, SIZE * 2), 224, "u1")
    for part in range(2):
        (field, inside) = raster(v, f, g, uv, part, n, light)
        uv_slice = np.s_[:SIZE, part * SIZE : (part + 1) * SIZE]
        strength = cv2.resize(support[uv_slice].astype("f") / 255, (n, n))
        shift = np.zeros((n, n, 3), "f")
        rough = np.zeros((n, n), "f")
        encoded = np.zeros((n, n, 3), "u1")
        for y0 in range(0, n, 192):
            block = np.s_[y0 : y0 + 192]
            vals = field[block]
            xyz = vals[:, :, :3]
            (x, y, z) = xyz.transpose(2, 0, 1)
            norm = unit(vals[:, :, 3:6])
            tangent = vals[:, :, 6:9]
            tangent = unit(tangent - (tangent * norm).sum(-1, keepdims=True) * norm)
            bitangent = np.cross(norm, tangent)
            bitangent *= np.sign((bitangent * vals[:, :, 9:12]).sum(-1, keepdims=True))
            (color, slope, r) = world_field(xyz, norm, patterns)
            region = (
                ramp((np.abs(x) - 62) / 17) * ramp((y + 48) / 17) * ramp((54 - y) / 17)
            )
            neck = ramp((-y - 58) / 70)
            crown = ramp((y - 62) / 50)
            influence = 1 - ramp((strength[block] - 0.03) / 0.93)
            gain = 1 - 0.26 * region - 0.25 * neck - 0.09 * crown
            shift[block] = color * (influence * gain * response)[..., None]
            facial = ramp((z - 58) / 31)
            lip = ramp((1 - ((y + 31) / 16) ** 2 - (x / 39) ** 2) * 3.5)
            lid = ramp((1 - ((y - 34) / 14) ** 2 - ((abs(x) - 31) / 21) ** 2) * 3.0)
            amount = (
                gain
                * (0.68 - 0.26 * strength[block])
                * (1 - 0.84 * np.maximum(lip, lid) * facial)
            )
            ts = np.stack(
                [
                    -(slope * tangent).sum(2) * amount,
                    -(slope * bitangent).sum(2) * amount,
                    np.ones_like(x),
                ],
                2,
            )
            encoded[block] = np.rint((unit(ts) + 1) * 127.5).astype("u1")
            rough[block] = np.clip(
                0.68 + r + 0.037 * neck - 0.04 * crown + 0.02 * region - 0.077 * facial,
                0.45,
                0.88,
            )
        (i, j) = distance_transform_edt(
            ~inside, return_distances=False, return_indices=True
        )
        normal[:n, part * n : (part + 1) * n] = encoded[i, j]
        roughness[uv_slice] = np.rint(
            255 * cv2.resize(rough[i, j], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        ).astype("u1")
        extra = cv2.resize(shift[i, j], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if level is None:
            xyz = cv2.resize(field[..., :3], (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
            level = fine_level(original[uv_slice], support[uv_slice], extra, xyz)
            stats["level"] = level
        extra *= level
        ao = cv2.resize(field[..., 12][i, j], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        cavity[uv_slice] = np.rint(255 * ao.clip(0, 1)).astype("u1")
        old = original[uv_slice].astype("f")
        old_fine = old - cv2.GaussianBlur(old, (0, 0), 1.35)
        replace = 1 - ramp(support[uv_slice].astype("f") / 205)
        extra -= old_fine * (replace * (0.85 - 0.3 * response))[:, :, None]
        extra[support[uv_slice] >= 245] = 0
        # The photo already carries its own shading. Add a part of it only where the skin is inferred.
        dark = SHADE * (1 - ao.clip(0, 1)) * (1 - ramp(lit[uv_slice].astype("f") / 205))
        old *= 1 - dark[:, :, None] * np.array([0.86, 1.0, 1.04], "f")
        base[uv_slice] = np.rint(np.clip(old + extra, 0, 255)).astype("u1")
        del field, i, j, inside, encoded, rough, shift
    stats["seam"] = match(base, f, g, uv, support)
    assert np.array_equal(original[:SIZE][support >= 245], base[:SIZE][support >= 245])
    for name, img in [
        ("base", base),
        ("normal", normal),
        ("roughness", roughness),
        ("occlusion", cavity),
    ]:
        path = dest / (name + ".png")
        Image.fromarray(img).save(path, compress_level=4)
        print(name, path.stat().st_size, flush=True)
        assert path.stat().st_size < 16 * 1024**2
    return stats
