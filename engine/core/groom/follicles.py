"""A frozen pool for each component. Edit absolute multipliers against the same
personalized acquisition. IDs, ranks, and color/geometry variation never depend
on which other regions are visible or on the order of the commands.
"""

from hashlib import sha256
import numpy as np
from .guides import rotate

GROUPS = [
    "brow.right",
    "brow.left",
    "beard.lip",
    "beard.corner",
    "beard.soul",
    "beard.gap",
    "beard.chin",
    "beard.jaw",
    "beard.cheek",
    "beard.side",
    "beard.neck",
    "lash.left",
    "lash.right",
]
RANGES = {
    "density": (0.0, 1.35, 1.0),
    "length": (0.5, 1.45, 1.0),
    "diameter": (0.55, 1.6, 1.0),
    "tone": (0.45, 1.8, 1.0),
    "angle": (-22.0, 22.0, 0.0),
    "warmth": (-0.35, 0.35, 0.0),
}

RANGES.update(curl=(-2.0, 2.0, 0.0), flare=(-6.0, 6.0, 0.0))


def specs():
    return {
        g: {
            k: dict(min=v[0], max=v[1], default=v[2])
            for (k, v) in RANGES.items()
            if g.startswith("beard.") or k not in ("curl", "flare")
        }
        for g in GROUPS
    }


def validate(edits):
    if not isinstance(edits, dict):
        raise ValueError("expected a map of groups")
    for g, e in edits.items():
        if g not in GROUPS or not isinstance(e, dict):
            raise ValueError("unknown group: " + str(g))
        for k, v in e.items():
            if k not in RANGES or (k in ("curl", "flare") and not g.startswith("beard.")):
                raise ValueError("unknown parameter: " + str(k))
            (lo, hi, _) = RANGES[k]
            if type(v) not in (float, int) or not lo <= v <= hi:
                raise ValueError(f"{g}.{k} outside [{lo}, {hi}]")


def rng(name):
    return np.random.default_rng(int(sha256(name.encode()).hexdigest()[:16], 16))


def rank(x, seed):
    """Stratify by local tiles; prefixes are nested even for small patches."""
    from .sow import morton

    m = morton(x)
    pos = np.empty(len(m))
    r = rng(seed)
    for i in range(0, len(m), 12):
        a = m[i : i + 12]
        pos[r.permutation(a)] = (np.arange(len(a)) + r.random(len(a))) / len(a)
    return np.argsort(pos)


def reserve(h, v, group):
    m = len(h["x"])
    r = rng(group + ".reserve")
    take = rank(h["uv"], group + ".spread")[: int(np.ceil(m * 0.35))]
    w = h["w"][take]
    t = v[h["face"][take]]
    s = r.dirichlet([1.2] * 3, len(w))
    q = 0.7 * w + 0.3 * s
    delta = ((q - w)[:, :, None] * t).sum(1)
    rot = r.normal(0, 0.1, len(q))
    clone = {k: a[take].copy() for (k, a) in h.items()}
    clone["x"] = (rotate(clone["x"], clone["no"][:, 0], rot) + delta[:, None]).astype("f")
    clone["w"] = q
    clone["c"] = (clone["c"] * r.uniform(0.92, 1.08, (len(w), 1, 1))).clip(0, 1).astype("f")
    z = {k: np.concatenate([h[k], clone[k]]) for k in h}
    z["id"] = np.uint32(GROUPS.index(group) + 1) * np.uint32(1000000) + np.arange(
        len(z["x"]), dtype=np.uint32
    )
    z["rank"] = np.r_[np.argsort(rank(h["uv"], group + ".keep")), np.arange(len(w)) + m]
    z["base"] = np.array([m], np.int32)
    return z


def part(z, e):
    m = round(int(z["base"][0]) * e.get("density", 1))
    if m < 0 or m > len(z["rank"]):
        raise ValueError("insufficient reserve")
    keep = z["rank"] < m
    a = {k: v[keep] for (k, v) in z.items() if k not in ("base", "rank")}
    if not m:
        return a
    x = a["x"]
    if e.get("curl") or e.get("flare"):
        from .density import wave

        x = wave(x.copy(), e.get("curl", 0), e.get("flare", 0))
    if e.get("length", 1) != 1:
        x = x[:, :1] + (x - x[:, :1]) * e["length"]
    if e.get("angle", 0):
        x = rotate(x, a["no"][:, 0], np.full(m, np.deg2rad(e["angle"])))
    a["x"] = x.astype("f")
    a["r"] = (a["r"] * e.get("diameter", 1)).astype("f")
    if e.get("tone", 1) != 1 or e.get("warmth", 0):
        tint = np.exp(np.array([0.78, 0, -1]) * e.get("warmth", 0))
        a["c"] = (a["c"] * tint * e.get("tone", 1)).clip(0, 1).astype("f")
    return a


def compose(bank, edits):
    validate(edits)
    if set(edits) - bank.keys():
        raise ValueError("zone has no acquired roots")
    return {k: part(z, edits.get(k, {})) for (k, z) in bank.items()}


def hairs(active):
    result = []
    for group in ("brow.right", "brow.left", "beard", "lash.left", "lash.right"):
        arr = [a for (k, a) in sorted(active.items()) if k.startswith(group) and len(a["id"])]
        if arr:
            name = (
                "Beard"
                if group == "beard"
                else ("Eyelashes " if group.startswith("lash.") else "Eyebrow ") + group.split(".")[1]
            )
            result.append(
                {
                    "name": name,
                    **{k: np.concatenate([a[k] for a in arr]) for k in ("x", "r", "no", "c", "id")},
                }
            )
    return result
