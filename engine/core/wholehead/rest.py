"""Generate an independent static rest surface from a bound photo-state ICT cage."""

import numpy as np
import cv2
from scipy import sparse
from PIL import Image
from headio.common import check
from .atlas import head, draw, look, N, ramp
from .sculpt import refine

from core.mesh.render import surround
from .lip import basis, web, rounded
from .lip import propose, assert_locked
from .lip import counts
from .eyes import EYES, lash_line, tiles
from core.constrained.bounds import Query


def expression(c):
    m = head.model()
    check(c.shape == (153,) and np.isfinite(c).all(), "Invalid ICT coefficients")
    rest = m.decode(np.r_[c[:100], np.zeros(53)])
    return rest, m.decode(c) - rest


def neutral(cage, coeff, blink=0.0, lower=None):
    check(
        cage.shape == (24591, 3) and np.isfinite(cage).all(),
        "Expected an ICT Light cage",
    )
    rest, offset = expression(coeff)
    face = cage[:9409] - offset[:9409]
    check(
        np.allclose(
            surround(rest + offset, cage[:9409])[:24591], cage, rtol=0, atol=1e-5
        ),
        "Cage is not the photo-state input",
    )
    base = surround(rest, face)[:24591]
    if blink:
        # Resting lid height. The eyeballs, teeth and gums keep their place.
        m = head.model()
        lids = np.zeros(153)
        lids[[m.names.tolist().index(k) for k in ("eyeBlink_L", "eyeBlink_R")]] = blink
        base[:14062] += (m.decode(lids) - m.decode(np.zeros(153)))[:14062]
    if lower is not None:
        base[: len(lower)] += lower
    raw, f, g, _, pn = refine(base)
    return raw + pn, f, g, refine(rest[:24591])


def contact_test(f, g, v):
    # Undeformed oral and ocular internals overlap by construction. Test the outer skin separately.
    sf = g <= 1
    count = int(sf.sum())
    target = np.vstack([f[sf], f[g == 4]])
    q = Query(v, target, np.isin(np.arange(len(v)), f[sf]))

    def pairs(u):
        return q(web(u)) | q(rounded(u))

    return pairs, target, count


def neighbors(f, g):
    """Average over the adjacent vertices of the outer skin."""
    a, b, c = f[g <= 1].T
    i, j = np.r_[a, b, b, c, c, a], np.r_[b, a, c, b, a, c]
    m = sparse.coo_matrix((np.ones(len(i)), (i, j)), (f.max() + 1,) * 2).tocsr()
    m.data[:] = 1
    return sparse.diags(1 / np.asarray(m.sum(1)).ravel().clip(1)) @ m


def untangle(v, t, n, hits, average, wanted=None, steps=12):
    """Smooth the skin right around crossing triangles, a little at a time, until none cross."""
    x = v.copy()
    for _ in range(steps):
        crossing = [p for p in hits(x) if max(p) < n and (wanted is None or wanted[p[0]])]
        if not crossing:
            return x
        w = np.zeros(len(v))
        w[np.unique(t[np.ravel(crossing)])] = 1
        for _ in range(2):
            w = np.maximum(w, 0.7 * ((average @ w) > 0) * (1.4 * (average @ w)).clip(0, 1))
        w[14062:24591] = 0
        x += 0.5 * w[:, None] * (average @ x - x)


def parting(s, f, g, center):
    """How far the lips part per vertex, less in the middle."""
    a, y, z = abs(s[:, 0]), s[:, 1], s[:, 2]
    local = (
        (basis("jawOpen")[:, 1] + 15.2).clip(-11, 11)
        * (center + (1 - center) * ramp((a - 10) / 8))
        * ramp((32 - a) / 8)
        * ramp((18 - abs(y + 35)) / 11)
        * ramp((z - 89) / 12)
    )
    local[np.unique(f[g != 0])] = 0
    return local


def _solve(v, f, g, rest, center, tidy=False):
    hits, t, n = contact_test(f, g, v)
    s = refine(head.model().V[:24591])[0]
    a, y, z = abs(s[:, 0]), s[:, 1], s[:, 2]
    start = v
    if tidy:
        # A deep upper lid crease can touch itself, far from the lips.
        average = neighbors(f, g)
        v = untangle(v, t, n, hits, average, s[t].mean(1)[:, 1] > 15)
        if v is None:
            raise UnresolvedContact("Unresolved eyelid crease")
        tidied = float(abs(v - start).max())
    # Revert only the additional local correction if the neutral nose intersects itself.
    mask = ramp((35 - a) / 14) * ramp((33 - abs(y)) / 18) * ramp((z - 70) / 10)
    mask[14062:24591] = 0
    initial = hits(v)
    for shrink in [0, 0.25, 0.5, 0.75, 1.0]:
        u = v + shrink * mask[:, None] * (rest - v)
        p = hits(u)
        if not any(s[t[i], 1].mean() > -17 for i, j in p if j < n):
            break
    # Preserve each arch as a rigid body and keep both arches in the same frame.
    for retreat in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        w = u.copy()
        w[14062:21451, 2] -= retreat
        if not any(j >= n for i, j in hits(w)):
            break
    # Separate overlapping corners locally before the constrained inner-rim fit.
    local = parting(s, f, g, center)

    def normals(q):
        i, j, k = q[f[g <= 1]].swapaxes(0, 1)
        return head.norm(np.cross(j - i, k - i))

    # An intersecting corner has no reliable starting normal. Compare to the
    # template in the same separated configuration, then lock that frame.
    for amount in [
        0,
        0.01,
        0.015,
        0.02,
        0.025,
        0.03,
        0.035,
        0.04,
        0.045,
        0.05,
        0.055,
        0.06,
        0.065,
        0.07,
        0.075,
        0.08,
        0.085,
        0.09,
    ]:
        x = w.copy()
        x[:, 1] += amount * local
        opened = x
        left = hits(x)
        if tidy and 0 < len(left) <= 40:
            x = untangle(x, t, n, hits, average)
            left = x is None
        if left:
            continue
        ref = s.copy()
        ref[:, 1] += amount * local
        n0 = normals(v)
        if amount:
            patch = (local[f[g <= 1]] != 0).any(1)
            n0[patch] = normals(ref)[patch]
        if x is not opened:
            # The crossing corner faced nowhere in particular. Follow the skin around it.
            skin = f[g <= 1]
            patch = (x != opened).any(1)[skin].any(1)
            around = np.zeros_like(v)
            for i in range(3):
                np.add.at(around, skin[:, i], normals(x))
            n0[patch] = head.norm((average @ around)[skin[patch]].mean(1))
        nw, ng = normals(web(x)), normals(rounded(x))
        if not all(
            np.min((a * b).sum(1)) > limit
            for a, b, limit in [(nw, n0, 0), (ng, n0, 0), (nw, ng, 0.5)]
        ):
            continue
        final, report = propose(x, f, g, {"state": "close"})
        if report["status"] not in ("candidate", "no_teeth") or hits(final):
            continue
        assert_locked(x, final, f, g)
        if all(
            np.all((normals(quant(x)) * normals(quant(final))).sum(1) > 0)
            and np.all((n0 * normals(quant(final))).sum(1) > 0)
            for quant in (web, rounded)
        ):
            break
    else:
        raise UnresolvedContact(
            "Unable to produce a safe neutral head. Try a relaxed front view."
        )
    return final, dict(
        central_support=center,
        prior_contacts=len(initial),
        final_contacts=0,
        nose_backoff=shrink,
        arch_retreat=retreat,
        corner_relief=amount,
        lip=report["status"],
        **(dict(tidied=max(tidied, float(abs(x - opened).max()))) if tidy else {}),
        inner_peak=report.get("max_mm", 0),
        visible={k: counts(s) for k, s in report["after"].items()},
    )


def centered(v, f, g, tc):
    t = tc.copy()
    for eye in EYES:
        start = eye["start"]
        hit = (g >= 5) & (f.min(1) >= start) & (f.max(1) < start + 1570)
        x = v[start : start + 1570]
        a = x[x[:, 2].argmax(), :2]
        plane = np.clip((v[f[hit], :2] - a) / 31 + 0.5, 0, 1)
        t[hit] = (draw.uvpix(plane, 512) + [eye["left"], N + 16] + 0.5) / [2 * N, N + 544]
    return np.rint(t * 65535).astype("u2")


def texture(parent, dest, v, f, g, coeff):
    data = np.asarray(Image.open(parent / "uv16.png"))
    raw = data.reshape(-1, 3)[: f.size * 2, :2].astype("u2")
    tc = (raw[::2] * 256 + raw[1::2]).reshape(-1, 3, 2) / 65535.0
    coded = centered(v, f, g, tc)
    np.testing.assert_array_equal(coded[g < 5], np.rint(tc[g < 5] * 65535))
    pixels = data.copy()
    buf = pixels.reshape(-1, 3)[: f.size * 2, :2]
    buf[0::2] = coded.reshape(-1, 2) >> 8
    buf[1::2] = coded.reshape(-1, 2) & 255
    Image.fromarray(pixels).save(dest / "uv16.png")
    tex = np.asarray(Image.open(parent / "newAtlas.png")).copy()
    # Dampen broad crease shading only where high smile coefficients provide evidence.
    m = head.model()
    amp = dict(zip(m.names, coeff))
    smile = max(amp["mouthSmile_L"], amp["mouthSmile_R"])
    strength = float(np.clip((smile - 0.18) / 0.46, 0, 1))
    if strength > 0:
        q, inside = look.skin_uv(N, m.V)
        a, y, z = abs(q[:, :, 0]), q[:, :, 1], q[:, :, 2]
        cheek = (
            np.exp(-(((a - (18 - 0.38 * y)) / 8) ** 2) - ((y + 17) / 19) ** 2)
            * ramp((a - 19) / 9)
            * ramp((y + 37) / 10)
        )
        eye = np.exp(-(((a - 33) / 18) ** 2) - ((y - 23) / 6) ** 2) * ramp((30 - y) / 7)
        # A wide smile folds the cheek a second time, beside the corner of the mouth.
        fold = np.exp(-(((a - 42 - 0.12 * (y + 24)) / 9) ** 2)) * ramp((y + 58) / 12) * ramp((2 - y) / 12)
        w = strength * np.maximum(np.maximum(cheek, fold), eye) * inside * ramp((z - 44) / 25)
        region = tex[:N, :N].astype("f")
        low = cv2.GaussianBlur(region, (0, 0), 3)
        broad = cv2.resize(
            cv2.GaussianBlur(cv2.resize(low, (320, 320)), (0, 0), 9), (N, N)
        )
        tex[:N, :N] = (
            np.rint(region + w[:, :, None] * 0.72 * (broad - low).clip(-27, 27))
            .clip(0, 255)
            .astype("u1")
        )
    evidence = np.load(dest / "evidence.npz")
    views = tiles(tex, v, f, g, dict(iris=evidence["iris"], white=evidence["white"]))
    Image.fromarray(tex).save(dest / "newAtlas.png")
    return coded / 65535.0, tex, strength, views


class UnresolvedContact(ValueError):
    pass


def relax(v, f, g, rest):
    """Preserve the original solution when possible, including both precision checks."""
    # Increase central separation before forcing short corner edges farther apart.
    for central in (0.0, 0.33, 0.55):
        try:
            return _solve(v, f, g, rest, central)
        except UnresolvedContact:
            pass
    # Very short inner corner edges can rotate on rounding. Restore a fraction
    # of the local shape in a translated frame without changing the arch or jaw.
    s = refine(head.model().V[:24591])[0]
    a, y, z = abs(s[:, 0]), s[:, 1], s[:, 2]
    mask = ramp((3.0 - np.sqrt((a - 22) ** 2 + (y + 34.7) ** 2 + (z - 101) ** 2)) / 2.4)
    mask[14062:24591] = 0
    x = v.copy()
    for side in (-1, 1):
        w = (s[:, 0] * side > 0) * mask
        delta = s - v
        offset = np.average(delta, axis=0, weights=w**3)
        x += 0.6 * w[:, None] * (delta - offset).clip(-0.6, 0.6)
    check(np.max(abs(x - v)) <= 0.360001, "Excessive corner adjustment")
    try:
        final, report = _solve(x, f, g, rest, 0.33)
        report["inner_corner_peak"] = float(np.linalg.norm(x - v, axis=1).max())
        return final, report
    except UnresolvedContact:
        pass
    try:
        return _solve(v, f, g, rest, 0.33, tidy=True)
    except UnresolvedContact:
        return borrowed(v, f, g)


def borrowed(v, f, g):
    """Last resort for lips that stay knotted at the corners: the closed lips of the template in the place, size
    and proportions of this mouth. An affine map keeps surfaces apart that do not touch."""
    hits, t, n = contact_test(f, g, v)
    s = refine(head.model().V[:24591])[0]
    a, y, z = abs(s[:, 0]), s[:, 1], s[:, 2]
    closed, _ = _solve(s.copy(), f, g, s, 0.0)
    average = neighbors(f, g)
    x = untangle(v, t, n, hits, average, s[t].mean(1)[:, 1] > 15)
    if x is None:
        raise UnresolvedContact("Unresolved eyelid crease")
    w = ramp((1 - (a / 33) ** 2 - ((y + 35) / 14) ** 2) * 2.2) * ramp((z - 78) / 10)
    w[14062:24591] = 0
    k = w > 0
    own = np.c_[closed, np.ones(len(s))]
    corner = np.zeros_like(own)
    corner[:, 1] = parting(s, f, g, 0.33)
    fit = np.linalg.lstsq(own[k] * w[k, None], v[k] * w[k, None], rcond=None)[0]
    carried = x
    skin = f[g <= 1]

    def faces(q):
        i, j, k = q[skin].swapaxes(0, 1)
        return head.norm(np.cross(j - i, k - i))

    # The corners of a small mouth can still touch by a hair. Part them a little more until they do not.
    for part in (0, 0.02, 0.04, 0.07, 0.1):
        x = carried.copy()
        x += w[:, None] * ((own + part * corner) @ fit - x)
        # Smoothing can leave slivers in the lid crease that turn when a file rounds them.
        for _ in range(6):
            turned = (faces(web(x)) * faces(rounded(x))).sum(1) < 0.6
            if not turned.any():
                break
            near = np.zeros(len(x))
            near[np.unique(skin[turned])] = 1
            near = np.maximum(near, 0.7 * (average @ near > 0))
            near[14062:24591] = 0
            x += 0.5 * near[:, None] * (average @ x - x)
        for retreat in (0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            final = x.copy()
            final[14062:21451, 2] -= retreat
            left = hits(final)
            if not any(max(p) >= n for p in left):
                break
        if not left and not turned.any():
            break
    else:
        raise UnresolvedContact("Unable to produce a safe neutral head. Try a relaxed front view.")
    return final, dict(
        lip="borrowed",
        parted=part,
        prior_contacts=len(hits(v)),
        final_contacts=0,
        arch_retreat=retreat,
        moved=float(np.linalg.norm(final - v, axis=1)[:11248].max()),
    )
