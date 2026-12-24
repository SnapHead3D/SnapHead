from functools import lru_cache
import cv2
import numpy as np
from draw import raster, remap, uvpix
from head import AS, OVAL, model, normals, project, scale


def unit(v):
    return np.clip(v, 0.0, 1.0)


def byte(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def blend(a, b, t):
    return a * (1 - t[..., None]) + b * t[..., None]


@lru_cache(None)
def mapping():
    model()
    u = np.load(AS / "uv.npz")
    q = u["ft"]
    ft = np.vstack([q[:, :3], q[q[:, 3] >= 0][:, [0, 2, 3]]])
    return (u["uv"], ft)


def skin_uv(size, features):
    m = model()
    (uv, ft) = mapping()
    pick = m.owner < 9230
    tri = m.T[pick]
    uvtri = ft[pick]
    ids = np.zeros(len(uv), int)
    ids[uvtri] = tri
    pts = np.c_[uvpix(uv, size), np.zeros(len(uv))]
    (a, dep) = raster(pts, uvtri, (size, size), features[ids], both=True)
    return (a, dep > -1)


def masks(rgb, d, spec, gl):
    p = d["p"]
    s = scale(d["cam"])
    hw = rgb.shape[:2]
    skin = np.zeros(hw, np.uint8)
    cv2.fillPoly(skin, [np.int32(p[OVAL, :2])], 1)
    skin[d["hair"] > 0.3] = 0
    known = cv2.distanceTransform(skin, cv2.DIST_L2, 3) / s
    if gl is not None:
        e = p[263, :2] - p[33, :2]
        (x, y) = np.meshgrid(np.arange(hw[1]), np.arange(hw[0]))
        across = (e[0] * (y - p[33, 1]) - e[1] * (x - p[33, 0])) / np.linalg.norm(e) / s
        known = np.minimum(known, unit((across + 38.0) / 9.0) * 8.0)
    eyeholes = np.zeros_like(skin)
    for loop in [
        [33, 160, 158, 133, 153, 144],
        [362, 385, 387, 263, 373, 380],
        [78, 81, 13, 311, 308, 402, 14, 178],
    ]:
        cv2.fillPoly(eyeholes, [np.int32(p[loop, :2])], 255)
    eyeholes = cv2.erode(eyeholes, np.ones((max(1, int(s * 0.9)),) * 2, np.uint8))
    occlusion = np.zeros_like(skin) if gl is None else gl["mask"]
    spot = np.zeros_like(skin)
    for part in spec.get("spots", []):
        cv2.ellipse(spot, tuple(part["pixel"]), tuple(part["rxy"]), 0, 0, 360, 255, -1)
    if "brows" in d:
        brow = d["brows"]["mask"]
        rgb = cv2.inpaint(rgb, brow, max(3, 2.1 * s), cv2.INPAINT_NS)
        blur = cv2.GaussianBlur(rgb, (0, 0), s * 1.6)
        rgb = byte(blend(rgb, blur, cv2.GaussianBlur(brow / 255.0, (0, 0), s * 1.2)))
    x = cv2.inpaint(
        rgb, np.maximum(occlusion, eyeholes), max(2, s * 1.7), cv2.INPAINT_TELEA
    )
    clean = (
        cv2.inpaint(x, spot, max(3, s * 2.0), cv2.INPAINT_TELEA) if spot.any() else x
    )
    return (x, clean, known, spot, occlusion, eyeholes)


def material(rgb, d, spec, gl, N=1536):
    m = model()
    v = d["v"]
    cam = d["cam"]
    P = project(v, cam)
    s = scale(cam)
    (h, w) = rgb.shape[:2]
    p = d["p"]
    (x, clean, known, spot, occ, holes) = masks(rgb, d, spec, gl)
    normals_z = normals(v, m.skin) @ cam[:3, 2] / s
    (_, z) = raster(P, m.skin, (h, w))
    (q, inside) = skin_uv(N, np.c_[P, normals_z, v])
    direct = inside & (q[:, :, 2] > remap(z, q, cv2.INTER_NEAREST) - max(1.2 * s, 2.0))
    face = (
        direct * unit((remap(known, q) - 0.7) / 5.0) * unit((q[:, :, 3] - 0.14) / 0.35)
    )
    face *= unit(np.minimum(q[:, :, 0], w - 1 - q[:, :, 0]) / (s * 3))
    face *= unit(np.minimum(q[:, :, 1], h - 1 - q[:, :, 1]) / (s * 3))
    swatches = []
    for j in [50, 280, 101, 330, 9]:
        (i, k) = p[j, :2].astype(int)
        r = int(s * 3)
        if i > r and k > r:
            swatches.append(
                np.median(
                    clean[k - r : k + r + 1, i - r : i + r + 1].reshape(-1, 3), axis=0
                )
            )
    if not swatches:
        raise ValueError("skin_not_visible")
    skin = np.median(swatches, axis=0)
    C = remap(clean, q)
    observed = remap(x, q)
    small = (N // 6, N // 6)

    def down(a):
        return cv2.resize(a, small, interpolation=cv2.INTER_AREA).astype("f")

    def broad(a):
        y = cv2.GaussianBlur(down(a), (0, 0), N / 110)
        return cv2.resize(y, (N, N), interpolation=cv2.INTER_LINEAR)

    smooth = (broad(C * face[:, :, None]) + 0.05 * skin) / (
        broad(face)[:, :, None] + 0.05
    )
    weight = (
        unit((q[:, :, 6] - 47.0) / 40.0)
        * unit((q[:, :, 5] + 110.0) / 42.0)
        * unit((118.0 - q[:, :, 5]) / 31.0)
    )
    if gl is not None:
        weight *= unit((80.0 - q[:, :, 5]) / 16.0)
    smooth = blend(np.zeros((1, 1, 3)) + skin, smooth, weight)
    tex = byte(blend(smooth, C, face))
    marked = byte(blend(smooth, observed, face))
    delta = marked.astype(np.int16) - tex
    lab = np.zeros((N, N), np.uint8)
    lab[inside] = 60
    lab[face > 0.5] = 255
    lab[(face > 0) & (remap(np.maximum(occ, holes), q) > 0)] = 120
    lab[abs(delta).max(-1) > 0] = 185
    return dict(
        skin=skin,
        clean=tex,
        marks=delta,
        mask=lab,
        source_clean=x,
        occlusion=occ,
        spot_pixels=int(np.count_nonzero(np.any(delta, 2))),
    )


def eye_uv(d):
    m = model()
    uv = np.zeros((len(m.V), 2))
    P = project(d["v"], d["cam"])
    s = scale(d["cam"])
    for start, end, index in [(21451, 23021, 473), (23021, 24591, 468)]:
        q = m.V[start:end]
        v = d["v"][start:end]
        mid = np.array([(q[:, 0].max() + q[:, 0].min()) * 0.5, 36.1])
        j = v[:, 2].argmax()
        off = (d["p"][index, :2] - P[j + start, :2]) / [s, -s]
        off = np.clip(off, -3, 3)
        xy = (q[:, :2] - (mid + off)) / 31 + 0.5
        uv[start:end] = np.clip(xy, 0, 1)
    return uv


def iris(n=512):
    t = np.linspace(-1, 1, n)
    (a, b) = np.meshgrid(t, t)
    r = np.hypot(a, b)
    theta = np.arctan2(b, a)
    rng = np.random.default_rng(851)
    fibers = (
        np.sin(113 * theta + 4 * r)
        + np.cos(53 * theta - 9 * r)
        + rng.normal(0, 0.55, r.shape)
    )
    sclera = np.clip(1.0 - 0.38 * r, 0, 1)[:, :, None] * [240, 223, 209]
    ir = (0.75 + fibers * 0.085 + 0.22 * np.sin(r * 28))[:, :, None] * [75, 48, 34]
    ir = blend(ir, np.array([25.0, 18.0, 19.0]), unit((r - 0.305) / 0.05))
    ir = blend(ir, np.array([14.0, 12.0, 16.0]), unit((0.165 - r) / 0.02))
    x = blend(ir, sclera, unit((r - 0.355) / 0.035))
    glint = np.exp(-((a + 0.12) ** 2 + (b + 0.135) ** 2) / 0.00115)
    return byte(blend(x, np.array([255.0, 253.0, 247.0]), glint * 0.88))


def posed(v, angle, size, span, center):
    a = np.radians(angle)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    (h, w) = size
    return ((v - center) @ R * [1, -1, 1] * h / span + [w / 2, h / 2, 0], R)
