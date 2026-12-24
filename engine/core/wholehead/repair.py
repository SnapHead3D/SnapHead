"""Static material only. Work in the canonical ICT facial chart and keep head UVs fixed."""

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from .atlas import N, head, look, ramp

LOOPS = (
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
)


def blur(x, r):
    return cv2.GaussianBlur(x.astype("f"), (0, 0), r)


def mix(a, b, w):
    return a + (b - a) * w[..., None]


def remap(a, xy):
    return cv2.remap(
        a, xy.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )


def face_grid(d):
    p = head.project(d["v"], d["cam"])
    return look.skin_uv(N, np.c_[d["mesh"][:24591], p[:, :2]])


def brow_prior(a, X, Y, side, amount):
    # A sparse controllable hair field, only for regions with no photographed brow.
    rng = np.random.default_rng(941 + side)
    A = np.zeros(X.shape, "f")
    for _ in range(425):
        t = rng.beta(1.25, 1.35)
        r = rng.normal(0, 0.38)

        def point(x):
            width = 21 * (1 - x**2) + 6
            return (
                int(round(568 - 229 * x)),
                int(round(282 - 12 * np.sin(np.pi * x) - 3 * x + r * width)),
            )

        x, y = point(t)
        dx = rng.uniform(11, 35)
        dy = (
            dx * (0.37 * np.cos(np.pi * t) - 0.035)
            + rng.uniform(-4, 5)
            + 9 * max(0, 1 - t * 6)
        )
        arc = np.array(
            [
                [x - 260, y - 170],
                [x - 260 - dx * 0.45, y - 170 - dy * 0.65 - 1.2],
                [x - 260 - dx, y - 170 - dy],
            ],
            "i",
        )
        cv2.polylines(A, [arc], False, float(rng.uniform(0.35, 1)), 1, cv2.LINE_AA)
    density = blur(A, 1) * 0.7 + blur(A, 5) * 1.1 + blur(A, 10) * 0.6
    return a * (1 - 0.76 * amount * density.clip(0, 1.2)[..., None])


def eye_warp(d, side, xyz):
    """Register the inner and outer corners and the two lid arcs in the tangent plane."""
    m = head.model()
    v = d["mesh"]
    L = m.L[36 + 6 * side : 42 + 6 * side]
    src = d["p"][LOOPS[side]]
    s = head.scale(d["cam"])
    center = v[L, :2].mean(0)
    # Fit only the residual of the calibrated projection. Pin outside the eyelid.
    ref = head.project(v, d["cam"])
    P = v[L, :2] - center
    dst = src[[0, 3, 5, 8, 11, 13]]
    ctrl = np.array(
        [
            [-28, -15],
            [28, -15],
            [-28, 14],
            [28, 14],
            [0, -16],
            [0, 15],
            [-26, 0],
            [26, 0],
        ]
    )
    off = dst - ref[L, :2]
    fun = RBFInterpolator(
        np.vstack([P, ctrl]), np.vstack([off, np.zeros_like(ctrl)]), smoothing=2
    )
    take = xyz[:, :, :2] - center
    coarse = fun(take[::3, ::3].reshape(-1, 2)).reshape(*take[::3, ::3].shape[:2], 2)
    shift = remap(coarse, np.indices(take.shape[:2])[::-1].transpose(1, 2, 0) / 3)
    pt = xyz @ d["cam"][:3, :2] + d["cam"][3, :2] + shift
    # Keep all samples on the skin side. Clamp to the observed lid arc in the local eye frame.
    t = src[8] - src[0]
    width = np.linalg.norm(t)
    t = t / max(width, 0.1)
    basis = np.array([t, [-t[1], t[0]]])
    local = (pt - src[0]) @ basis.T
    arc = (src - src[0]) @ basis.T
    u, h = local.transpose(2, 0, 1)

    def edge(indices):
        e = arc[indices]
        return np.interp(u, *e[np.argsort(e[:, 0])].T)

    top = edge(np.arange(9))
    bot = edge([0, 15, 14, 13, 12, 11, 10, 9, 8])
    above = np.indices(u.shape)[0] + 170 < 362
    h2 = np.where(above, np.minimum(h, top - 0.43 * s), np.maximum(h, bot + 0.52 * s))
    local[:, :, 1] += ramp((np.minimum(u, width - u) + 2.0 * s) / (2.0 * s)) * (h2 - h)
    moved = local @ basis + src[0]
    return moved, float(width / s), float(np.linalg.norm(off, axis=-1).max() / s)


def repair_eyes(d, result, grid, inside, prior):
    # Identical layout per side, outer corner on the left of each local tile.
    Y, X = np.mgrid[170:462, 260:630]
    yaw = float(d["cam"][2, 0] / head.scale(d["cam"]))
    rows = []
    supports = []
    for side, step in enumerate([1, -1]):
        view = grid[:, ::step][170:462, 260:630]
        xyz, proj = view[:, :, :3], view[:, :, 3:]
        valid = inside[:, ::step][170:462, 260:630]
        safe = remap(d["safe"].astype("f"), proj) * valid
        supports.append(safe)
        a = result[:, ::step][170:462, 260:630]
        brow = (X > 338) & (X < 567) & (Y > 221) & (Y < 298)
        lid = (X > 399) & (X < 515) & (Y > 325) & (Y < 398)
        bs, ls = float(safe[brow].mean()), float(safe[lid].mean())
        far = abs(yaw) > 0.57 and step * yaw < 0
        hidden = bs < 0.12
        w = ramp((1 - ((X - 457) / 124) ** 2 - ((Y - 361) / 64) ** 2) * 2.4)
        eye, span, move = eye_warp(d, side, xyz)
        trusted = not far and ls > 0.66 and 13 < span < 39 and move < 11
        mode = "keep"
        if trusted:
            clean = d["rgb"]
            skin = d["safe"].copy().astype("u1")
            cv2.fillPoly(
                skin, [np.rint(d["p"][LOOPS[side]] * 16).astype("i")], 0, shift=4
            )
            # Guard against a glint or eye white outside the detected opening.
            pts = d["p"][LOOPS[side]]
            hull = np.zeros_like(skin)
            cv2.fillPoly(hull, [np.rint(pts * 16).astype("i")], 1, shift=4)
            extent = max(2, round(head.scale(d["cam"]) * 2.0))
            near = cv2.dilate(hull, np.ones((2 * extent + 1,) * 2, "u1")) > 0
            yy, xx = np.nonzero(near)
            c = clean[yy, xx].astype("f")
            glint = (c[:, 0] - c[:, 2] < 13) & (c[:, 1] > 68)
            skin[yy[glint], xx[glint]] = 0
            weights = remap(skin.astype("f"), eye)
            sample = remap(clean.astype("f") * skin[..., None], eye) / np.maximum(
                weights[..., None], 0.01
            )
            common = valid & (weights > 0.98) & (w > 0.1) & (w < 0.7)
            if common.sum() > 128:
                shift = np.median(a[common] - sample[common], axis=0).clip(-19, 19)
                new = sample + shift
                # Fill subpixel misses from immediately adjacent valid lid samples.
                num = blur(new * weights[..., None], 3)
                ws = blur(weights, 3)
                new = mix(
                    num / np.maximum(ws[..., None], 0.01),
                    new,
                    ramp((weights - 0.25) / 0.65),
                )
                # Fill old inpaint islands, never copy the photo eye interior.
                support = blur(weights, 9)
                extended = (
                    blur(sample * weights[..., None], 9)
                    / np.maximum(support[..., None], 0.01)
                    + shift
                )
                sample_weight = ramp(ws / 0.33)
                new = mix(extended, new, sample_weight)
                rimweight = w * np.maximum(sample_weight, ramp(support / 0.36)) * valid
                # Keep lateral age lines outside the fitting interval.
                rimweight *= ramp((X - 354) / 43)
                # Do not bake a second patch of sclera or catchlight below the lower lid.
                delta = new - a
                jump = delta.mean(-1)
                cool = ramp((34 - (new[:, :, 0] - new[:, :, 2])) / 16)
                lower = ramp((Y - 362) / 7) * ramp((415 - Y) / 15)
                damp = lower * cool * ramp((jump - 6) / 18)
                a[:] = mix(a, new, rimweight * (1 - damp))
                mode = "registered"
        rows.append(
            dict(
                side=side,
                brow=bs,
                lid=ls,
                span=span,
                offset=move,
                mode=mode,
                far=far,
                hidden=hidden,
            )
        )
    # A reflected patch never becomes evidence for a second transfer.
    snapshot = result.copy()
    for i, step in enumerate([1, -1]):
        row = rows[i]
        donor = rows[1 - i]
        a = result[:, ::step][170:462, 260:630]
        other = snapshot[:, ::-step][170:462, 260:630]
        brow = ramp((1 - ((X - 448) / 166) ** 2 - ((Y - 264) / 68) ** 2) * 2.7)
        lid = ramp((1 - ((X - 458) / 143) ** 2 - ((Y - 362) / 84) ** 2) * 2.45)
        row["tail"] = False
        if row["far"] and donor["mode"] == "registered" and donor["brow"] > 0.82:
            color = np.median(
                (a - other)[(Y > 183) & (Y < 220) & (X > 355) & (X < 538)], axis=0
            ).clip(-18, 18)
            # Limit the transfer to the unsupported side of the brow and the aperture.
            take = blur(other, 1.35) + color
            a[:] = mix(
                a,
                take,
                np.maximum(brow * ramp((602 - X) / 46), lid * ramp((X - 336) / 48)),
            )
            row["mode"] = "opposite"
        elif row["hidden"] and donor["hidden"]:
            a[:] = brow_prior(a, X, Y, i, prior)
            # Mask cut-off shadow strips below an occluding fringe. Do not brighten a visible lid.
            if prior and row["mode"] != "registered":
                delta = blur(a, 2) - blur(a, 23)
                soft = (
                    ramp((Y - 360) / 36)
                    * ramp((461 - Y) / 33)
                    * ramp((130 - abs(X - 453)) / 46)
                )
                a[:] -= soft[..., None] * np.clip(delta, -32, 22) * 0.78

            h = 356 + 3 * ((X - 452) / 65) ** 2
            w = np.exp(-(((Y - h + 4) / 8) ** 2)) * ramp((69 - abs(X - 453)) / 22)
            bed = np.exp(-(((Y - 352) / 39) ** 2) - ((X - 453) / 88) ** 2)
            if row["mode"] != "registered":
                a[:] *= (1 - prior * (w * 1.55 + bed * 0.52))[..., None]
            row["mode"] = "estimated" if prior else "hidden"
        elif row["brow"] < 0.86 and donor["brow"] > 0.92 and not donor["far"]:
            # Reconstruct only the missing tail, retaining the photographed inner brow.
            w = ramp((1 - ((X - 382) / 100) ** 2 - ((Y - 267) / 58) ** 2) * 2.6) * ramp(
                (463 - X) / 43
            )
            w *= ramp((1.0 - blur(supports[i], 18)) * 2.8) * ramp(
                blur(supports[1 - i], 9) / 0.86
            )
            if w.max() > 0.4:
                region = (Y < 223) & (Y > 190) & (X > 354) & (X < 498)
                bias = np.median((a - other)[region], axis=0).clip(-20, 20)
                a[:] = mix(a, blur(other, 1.5) + bias, w)
                row["tail"] = True
    return rows


def creases(d, result, strength):
    m = head.model()
    amp = dict(zip(m.names, d["c"]))
    smiles = [float(amp["mouthSmile_R"]), float(amp["mouthSmile_L"])]
    rows = []
    for i, step in enumerate([1, -1]):
        roi = result[:, ::step][482:858, 282:612]
        y, x = np.mgrid[482:858, 282:612]
        smile = smiles[i]
        gate = float(ramp(np.array((smile - 0.22) / 0.48))) * strength
        # The arc bends outwards towards the corner. Keep the mouth, nose and chin off limits.
        line = 517 - 0.53 * (y - 540) + 0.00091 * (y - 540) ** 2
        envelope = (
            ramp((y - 520) / 60)
            * ramp((798 - y) / 71)
            * ramp((x - 315) / 60)
            * ramp((np.minimum(533, 516 - 0.19 * (y - 575)) - x) / 26)
        )
        field = envelope * np.exp(-(((x - line) / 68) ** 2))
        lum = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        small = blur(lum, 2)
        broad = blur(lum, 28)

        # A vertical coherent trough is stronger evidence than a spot or isolated fine line.
        valley = cv2.GaussianBlur((broad - small).clip(0, 55), (0, 0), 4, sigmaY=12)
        w = gate * field
        contrast = ramp((valley - 1) / 6)
        w = w * (0.46 + 0.54 * contrast)
        mid = blur(roi, 1.45)
        target = blur(roi, 28)
        diff = target - mid
        delta = w[..., None] * diff.clip(-17, 56) * 0.94
        # Keep compact marks and stubble. Only narrow, elongated dark channels get a fine-scale lift.
        grad = cv2.Sobel(small, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(small, cv2.CV_32F, 0, 1)
        xx, xy, yy = [blur(t, 5) for t in (grad**2, grad * gy, gy**2)]
        coherent = np.sqrt((xx - yy) ** 2 + 4 * xy**2) / (xx + yy + 1)
        ridge = w * contrast * ramp((coherent - 0.22) / 0.48)
        delta += ridge[..., None] * (mid - roi).clip(-8, 24) * 0.78
        roi += delta
        rows.append(dict(smile=smile, gate=gate, peak=float(abs(delta).max())))
    return rows


def mouth(d, result, strength):
    # A photographed white tooth sometimes survives in the lower lip texture.
    # Restrict to a bright low-chroma fleck with distinctly redder skin below.
    y, x = np.mgrid[664:830, 492:788]
    roi = result[664:830, 492:788]
    smile = max(v for n, v in zip(head.model().names, d["c"]) if "mouthSmile" in n)
    if smile < 0.48:
        return 0
    center = 640
    y0 = 789 - 0.0018 * (x - center) ** 2
    use = (abs(y - y0) < 19) & (roi[:, :, 1] > 81) & (abs(x - center) < 127)
    # Use the adjacent lip colour above and below the white edge. The aperture
    # itself is never a colour donor.
    donor = remap(roi, np.stack((x - 492, y - 664 + 16), axis=-1))
    sat = roi[:, :, 0] - roi[:, :, 1]
    paler = donor[:, :, 0] - donor[:, :, 1] - sat
    bright = ((sat < 45) & (paler > 20)) | ((roi[:, :, 1] > 156) & (paler > 14))
    mask = (use & bright).astype("u1")
    if mask.sum() < 14:
        return 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 11), "u1"))
    w = blur(cv2.dilate(mask, np.ones((7, 7), "u1")), 1.6)
    fixed = remap(roi, np.stack((x - 492, np.maximum(y0 + 18, y + 10) - 664), axis=-1))
    donor = 0.55 * fixed + 0.45 * blur(fixed, 4)
    roi[:] = mix(roi, donor, w * strength)
    return int(mask.sum())


def process(d, prior=0.34, strength=1, align=True):
    tex = d["tex"].copy()
    result = tex[:N, :N].astype("f")
    grid, ok = face_grid(d)
    if not 0 <= prior <= 0.65 or not 0 <= strength <= 1:
        raise ValueError("Invalid brow or smile control")
    eyes = repair_eyes(d, result, grid, ok, prior) if align else []
    cheeks = creases(d, result, strength)
    spots = mouth(d, result, strength) if strength > 0 else 0
    tex[:N, :N] = np.rint(result).clip(0, 255).astype("u1")
    return tex, dict(eyes=eyes, cheeks=cheeks, oral=spots)
