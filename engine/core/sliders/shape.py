"""Apply sliders to a finished head, with the checks that keep the skin smooth and closed."""

import igl
import numpy as np
from functools import lru_cache
from scipy.spatial import cKDTree
from core.optics.orbit import ramp
from core.wholehead import lower
from core.wholehead.eyes import EYES
from core.wholehead.lip import Guard, edges, triangle_checks
from head import model
from .fields import SKIN, SLIDERS, SURFACE, amounts, eye_weight, eyeballs, plain, readings, table, template

STEPS = (1, 0.85, 0.7, 0.55, 0.4, 0.25)
SHARP = 3.5  # Degrees per mm. Beyond this a bend in otherwise smooth skin starts to show.


@lru_cache(None)
def lining():
    """The inside of the mouth and the sockets follows the nearest skin and comes to rest 14 mm inside."""
    V = model().V
    d, near = cKDTree(V[:SKIN]).query(V[SKIN:SURFACE], k=6)
    w = 1 / (d + 0.05) ** 2
    return near, w / w.sum(1, keepdims=True) * ramp(1 - d[:, :1] / 14)


def follow(d):
    """Displacement of all vertices from that of the outer skin."""
    near, share = lining()
    full = np.zeros((24591, 3))
    full[:SKIN] = d
    full[SKIN:SURFACE] = np.einsum("ik,ikc->ic", share, d[near])
    return full


def halves(cage):
    return np.vstack((cage, cage[edges()].mean(1)))


def move(first, old, a):
    """The head with slider amounts a, on top of an old version."""
    names, D, _, _ = table(first)
    a = dict(zip(names, a))
    cage = old[:24591]
    special = ("eye-size", "eye-height", "eye-distance", "eye-open")
    d = follow(D @ np.array([0 if k in special else a[k] for k in names]))
    new = cage + d
    side = np.where(cage[:, 0] > 0, 1, -1)
    if any(a[k] for k in special[:3]):
        # Lids, socket and eyeball move together, so the lids keep their contact.
        c = np.array(eyeballs(cage))[(side < 0).astype(int)]
        shift = a["eye-size"] / 26.5 * (cage - c)
        shift[:, 1] += a["eye-height"]
        shift[:, 0] += a["eye-distance"] / 2 * side
        new = new + eye_weight() * shift
    if a["eye-open"]:
        # Lids slide around the eyeball.
        w = follow(np.repeat(D[:, 1:2, names.index("eye-open")], 3, 1))[:, 0]
        for c, e in zip(eyeballs(new), EYES):
            r = np.ptp(new[e["start"] : e["start"] + 1570, 0]) / 2
            k = (w != 0) & (side == e["sign"])
            t = -w[k] * a["eye-open"] / r
            x, y, z = (new[k] - c).T
            new[k] = c + np.c_[x, y * np.cos(t) - z * np.sin(t), y * np.sin(t) + z * np.cos(t)]
    return old + halves(new - cage)


def crossings(guard, v, g):
    """New crossings that can be seen. The closed mouth hides its lining, the gums and the backs of the teeth."""

    def seen(i, j):
        return g[i] < 2 or g[j] < 2

    def lid(i, j):
        return g[i] >= 5 or g[j] >= 5

    now = guard.Q(v)
    # Lids always rest slightly inside the eyeball. Which faces touch changes when they slide, so only the total counts.
    before, after = [sum(seen(*q) and lid(*q) for q in t) for t in (guard.pre, now)]
    skin = sum(seen(*q) and not lid(*q) for q in now - guard.pre)
    return skin + max(0, after - int(1.25 * before) - 20)


def hinges(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    t = np.tile(np.arange(len(F)), 3)
    o = np.lexsort(e.T)
    e, t = e[o], t[o]
    k = np.flatnonzero((e[1:] == e[:-1]).all(1))
    return e[k], t[k], t[k + 1]


def angles(v, F, e, s, t):
    n = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    d = v[e[:, 1]] - v[e[:, 0]]
    d /= np.linalg.norm(d, axis=1, keepdims=True).clip(1e-12)
    return np.degrees(np.arctan2((np.cross(n[s], n[t]) * d).sum(1), (n[s] * n[t]).sum(1)))


def bends(first, new):
    """The sharpest bend that smooth skin gained since the first version, for each part, in degrees per mm."""
    X, F, _, _ = template()
    e, s, t = hinges(F)
    first, new = first[:SKIN], new[:SKIN]
    c = first[F].mean(1)
    k = abs((angles(new, F, e, s, t) - angles(first, F, e, s, t) + 180) % 360 - 180)
    k /= np.linalg.norm(c[s] - c[t], axis=1).clip(0.5)
    x, y, z = X[e].mean(1).T
    x = abs(x)
    ear = cKDTree(X[lower.region()[3]]).query(X)[0] < 1
    fold = (x < 52) & (y > 18) & (y < 46) & (z > 55)
    fold |= (x < 24) & (y > -20) & (y < 18) & (z > 84)
    fold |= (x < 34) & (y > -50) & (y < -20) & (z > 78)
    keep = ~fold & ~ear[e].any(1) & (y > -130)
    parts = {
        "temple": (y > 30) & (x > 45),
        "cheekbone": (x > 40) & (y <= 30) & (y > -8),
        "cheek": (y <= -8) & (y > -46) & (x > 24),
        "jaw": (y <= -46) & (x > 24),
        "chin": (x <= 24) & (y < -50),
        "bridge of the nose": (x < 24) & (y >= 18) & (y < 46),
        "skin between eye and brow": (y >= 46) & (y < 57) & (x > 9) & (x <= 45),
        "forehead": (y >= 46) & (x <= 45) & ((y >= 57) | (x <= 9)),
    }
    return {part: float(np.sort(k[m & keep])[-12:].mean()) for part, m in parts.items()}


def notable(d):
    """Changes worth telling. Where left and right differ, they replace the slider for both."""

    def uneven(k):
        return abs(d.get(plain(k) + "-left", 0) - d.get(plain(k) + "-right", 0)) > 0.5

    return {k: round(x, 2) for k, x in d.items() if abs(x) >= 0.25 and (k != plain(k)) == uneven(k)}


def adjust(first, old, f, g, sliders, keep=()):
    """New vertices and a report in millimeters. first is the version made from the photo, old the parent."""
    start, before = readings(first, first), readings(first, old)
    for k, x in sliders.items():
        most, was = SLIDERS[plain(k)]["most"], before[k] - start[k]
        if abs(was + x) > most + 0.3 and abs(was + x) > abs(was):
            raise ValueError(f"{k} would be {was + x:+.1f} mm away from the first version. Up to {most} mm is supported")
    want = dict(sliders)
    a = amounts(first, want, keep)
    guard = Guard(old, f, (move(first, old, a) != old).any(1))

    def wrong(new):
        q = triangle_checks(old, new, f[g < 2])
        if crossings(guard, new, g):
            return "surfaces would cross"
        return None if q["minCos"] > 0.5 and q["minArea"] > 0.2 else "the skin would fold"

    new, limits = move(first, old, a), {}
    why = wrong(new)
    if why and len(want) > 1:
        # Lower only the sliders that go too far on their own.
        for k, x in sliders.items():
            for scale in STEPS:
                reason = wrong(move(first, old, amounts(first, {k: scale * x}, keep)))
                if not reason:
                    break
                limits[k] = reason
            else:
                scale = 0
            want[k] = scale * x
        a = amounts(first, want, keep)
    for scale in STEPS:
        new = move(first, old, scale * a)
        now = wrong(new)
        if not now:
            break
        why = why or now
    else:
        raise ValueError(f"Even a quarter of this change is too much, because {why}. Try fewer sliders or smaller values")
    after = readings(first, new)
    moved = {k: after[k] - before[k] for k in after}
    told = {*sliders, *keep, *map(plain, sliders)}
    report = dict(
        moved_mm={k: round(moved[k], 2) for k in sliders},
        kept=list(keep),
        also_moved_mm={k: x for k, x in notable(moved).items() if k not in told},
        since_first_mm=notable({k: after[k] - start[k] for k in after}),
    )
    if limits:
        report["reduced"] = "; ".join(f"{k} stops at {want[k]:+.1f} mm because {r} beyond that" for k, r in limits.items())
    if scale < 1:
        every = f"every slider was lowered to {scale:.0%} because {why} beyond that"
        report["reduced"] = "; ".join(x for x in (report.get("reduced"), every) if x)
    was, now = bends(first, old), bends(first, new)
    sharp = [part for part in now if now[part] > max(SHARP, was[part] + 0.3)]
    if sharp:
        share = min((SHARP - was[part]) / (now[part] - was[part]) for part in sharp)
        report["check_skin"] = f"Sharp bend at the {', '.join(sharp)}. If it shows, " + (
            f"about {share:.0%} of this change stays smooth" if share > 0.2 else "use a smaller value"
        )
    return new, report
