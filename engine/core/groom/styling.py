"""Absolute, local, deterministic controls on a frozen set of anchored fibers."""

import numpy as np
from . import follicles
from core.groom.grow import ramp, unit, at
from core.groom.regions import ZONES
from core.wholehead import light
from scipy.spatial import cKDTree


def roots(F, key, count, weight, length, width):
    rng = follicles.rng("local." + key)
    v, u = np.where(weight > 0.003)
    if len(u) < 0.6 * count:
        raise ValueError("too little safe area for " + key)
    j = np.argsort(-np.log(rng.uniform(1e-7, 1, len(u))) / weight[v, u])[:count]
    xyz = F.S["xyz"][v[j], u[j]]
    face, w, uv, err = F.chart.attach(xyz)
    if err.max() > 0.01:
        raise ValueError("binding mismatch")
    normal = unit(at(F.S["normal"], uv))
    start = (F.mesh[0][face] * w[..., None]).sum(1) - 0.10 * normal
    n = len(j)
    s = np.linspace(0, 1, F.stations)[None, :, None]
    lean = rng.normal(0, 0.18, n)
    if key == "soul":
        lean -= 0.32 * np.tanh(start[:, 0] / 5.0)
    d = np.stack([lean, -np.ones(n), np.full(n, 0.06)], 1)
    d = unit(d - normal * (d * normal).sum(1, keepdims=True) + normal * rng.uniform(0.4, 0.83, (n, 1)))
    curve = unit(np.cross(d, normal))
    varied = length * rng.uniform(0.67, 1.19, (n, 1, 1))
    phase = rng.uniform(0, 6.28, (n, 1, 1))
    pos = (
        start[:, None]
        + s * d[:, None] * varied
        + 0.22 * curve[:, None] * (np.sin(phase + 6 * s) - np.sin(phase))
    )
    h = dict(
        face=face,
        w=w.astype("f"),
        uv=uv.astype("f"),
        x=pos.astype("f"),
        no=np.repeat(normal[:, None], F.stations, 1).astype("f"),
        c=np.ones_like(pos, dtype="f") * 0.3,
        r=rng.uniform(0.69 * width, 1.2 * width, n).astype("f"),
    )
    return follicles.reserve(h, F.mesh[0], "beard." + key)


def append(bank, name, fresh):
    if name not in bank:
        bank[name] = fresh
        return
    a = bank[name]
    m = int(a["base"][0])
    n = int(fresh["base"][0])
    old = len(a["id"])
    # Keep existing active and reserve IDs. The new active prefix follows the old active prefix in rank space.
    out = {k: np.concatenate([v, fresh[k]]) for k, v in a.items() if k not in ("base", "rank", "id")}
    out["id"] = np.concatenate(
        [a["id"], np.arange(len(fresh["id"]), dtype="u4") + a["id"].max() + np.uint32(1)]
    )
    out["base"] = np.array([m + n], "i4")
    out["rank"] = np.r_[
        np.where(a["rank"] < m, a["rank"], a["rank"] + n),
        np.where(fresh["rank"] < n, fresh["rank"] + m, fresh["rank"] + old),
    ]
    if not np.array_equal(np.sort(out["rank"]), np.arange(len(out["id"]))):
        raise ValueError("inconsistent root ordering")
    bank[name] = out


def color(h, rgb, seed):
    rng = follicles.rng("pigment." + seed)
    t = np.linspace(0, 1, h["x"].shape[1])[None, :, None]
    p = h["x"][:, 0]
    shade = rng.normal(1, 0.185, len(p)) + 0.095 * np.cos(0.62 * p[:, 0] + 0.8 * p[:, 1])
    shade *= np.where(rng.random(len(p)) < 0.12, 0.62, 1.0)
    c = np.array(rgb) * shade[:, None, None] * (0.82 + 0.32 * t)
    h["c"] = light.linear(c.clip(4, 254)).astype("f")


def bend(h, sweep, lift, fixed=False):
    if not sweep and not lift:
        return
    rng = follicles.rng("tips")
    x = h["x"].astype(float)
    o = x[:, 0]
    a = abs(o[:, 0])
    side = np.sign(o[:, 0])
    n = len(x)
    k = x.shape[1]
    t = np.linspace(0, 1, k)[None, :]
    guides = rng.choice(n, max(n // 17, 1), replace=False)
    near = cKDTree(o[guides]).query(o)[1]
    phase = rng.uniform(0, 6.28, len(guides))[near, None]
    w = ramp((a - 2) / 19)
    # Vary the fraction entering the long tufts. The centre retains the observed downward growth.
    q = w * (0.22 + 0.78 * ramp((rng.random(n) + 0.28 + 0.14 * np.sin(phase[:, 0])) / 0.96))
    noise = rng.normal(0, 0.125, n) + 0.12 * np.sin(phase[:, 0])
    f = t**1.22
    span = (sweep * (1 + noise))[:, None] * f
    ymid = np.median(o[:, 1])
    dy = (ymid - o[:, 1])[:, None] * 0.60 * f - (4.4 + 2 * np.sin(phase)) * t + lift * t**2.7
    aim = np.stack([side[:, None] * span, dy, (4.3 + np.cos(phase)) * t - 0.145 * span * t], axis=2)
    delta = x - o[:, None]
    # Smoothly steer the ends, keeping their natural height variation.
    wt = q[:, None, None]
    shift = delta * (1 - wt * 0.9) + wt * aim
    if fixed:
        length = lambda v: np.linalg.norm(np.diff(v, axis=1), axis=2).sum(1)
        shift *= (length(x) / np.maximum(length(shift), 1e-8))[:, None, None]
    h["x"] = (o[:, None] + shift).astype("f")


def sculpt(F, b, req, z):
    if "soul" in req and "chin" in req:
        raise ValueError("conflicting chin and soul controls")
    F.stations = next((a["x"].shape[1] for k, a in b.items() if k.startswith("beard.")), 9)
    x, y, depth = np.moveaxis(F.o["T"], -1, 0)
    a = abs(x)
    modified = set()

    def add(name, n, m, length, radius):
        if not n:
            return
        k = "beard." + name
        fresh = roots(F, name, n, m, length, radius)
        if len(fresh["id"]) < n or fresh["base"][0] != n:
            raise ValueError("insufficient root domain")
        if name == "soul":
            t = np.linspace(0, 1, F.stations)[None, :, None]
            o = fresh["x"][:, :1]
            # Taper at corners. Shorter outer strands soften the silhouette while preserving the blank chin below.
            spread = ramp((abs(o[:, :, 0]) - 1) / max(1, req["soul"]["width"] * 0.49))[:, :, None]
            fresh["x"][:] = o + (fresh["x"] - o) * (1 - 0.49 * spread)
            fresh["r"] *= 1 - 0.50 * spread[:, 0, 0]
        if "pigment" in req:
            color(fresh, req["pigment"], k)
        append(b, k, fresh)
        z[(m > 0.08) & (z == 255)] = follicles.GROUPS.index(k)
        modified.add(name)

    if "soul" in req:
        spec = req["soul"]
        half = spec["width"] / 2
        core = np.maximum(1 - ((y + 48.7) / 7.8) ** 2 - (a / half) ** 2, 0)
        w = F.masks["chin"] * core * ramp((depth - 85) / 13)
        add("soul", spec["count"], w, spec["mm"], 0.052)
    if req.get("bridge", 0):
        safe = F.S["ok"] & ~F.o["lip"] & (depth > 65)
        width = req.get("breadth", 8.0)
        w = (
            safe
            * ramp((a - 16) / 8)
            * ramp((26 + width - a) / width)
            * ramp((y + 69) / 16)
            * ramp((-y - 30) / 12)
        )
        add("corner", req["bridge"], w, 8.0, 0.051)
    if req.get("sweep") or req.get("lift"):
        if "beard.lip" not in b:
            raise ValueError("No moustache roots. Set lip.coverage first.")
        bend(b["beard.lip"], req.get("sweep", 0.0), req.get("lift", 0.0), req.get("preserve_arc", False))
        modified.add("lip")
    for zone in [v for k, ls in ZONES.items() if k in req for v in ls]:
        k = "beard." + zone
        if k not in b:
            continue
        if "pigment" in req:
            color(b[k], req["pigment"], k)
            modified.add(zone)
    for group, v in req.get("radius", {}).items():
        k = "beard." + group
        if k not in b:
            raise ValueError("radius target missing")
        b[k]["r"] = (b[k]["r"] * v).clip(0.006, 0.105).astype("f")
        modified.add(group)
    total = sum(len(h["x"]) for h in b.values())
    if total > 32000:
        raise ValueError("fiber budget")
    return dict(groups=sorted(modified), slots=total)
