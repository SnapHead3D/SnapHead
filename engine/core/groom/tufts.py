"""Compare local changes on the submitted image. Templates are in mm."""

import numpy as np
from scipy.spatial import cKDTree
from core.groom import follicles
from core.groom.grow import blur, at, unit, ramp
from . import regions


def pixels(view, x):
    return view.project(x, view.w)[..., :2]


def bundle(g, k):
    """Correlated bends, re-integrated at the original segment lengths."""
    x = g["x"]
    p = x[:, 0].copy()
    rng = follicles.rng("waves." + k)
    l = regions.length(g)
    d = np.linalg.norm(np.diff(x, axis=1), axis=-1, keepdims=True)
    t = np.linspace(0.0, 1.0, x.shape[1], dtype="f")[None, :]
    seed = (p @ [0.29, -0.27, 0.32]) + 0.95 * np.sin(p @ [0.28, 0.18, -0.51]) + rng.normal(0, 0.56, len(x))
    a = (np.minimum(l * 0.174, 5.6) * ramp((l - 3) / 6.0))[:, None]
    phase = (
        seed[:, None] + (6.0 + 2.7 * np.sin(seed[:, None] * 0.46) + rng.normal(0, 0.9, (len(p), 1))) * t
    )
    y = x.copy()
    y[:, :, 0] += a * t * (np.sin(phase) + 0.53 * np.cos(seed[:, None]))
    y[:, :, 1] += a * t * 0.49 * np.cos(phase)
    y[:, :, 2] += a * t * (0.63 * np.cos(phase) + 0.54)
    x[:, 1:] = p[:, None] + np.cumsum(unit(np.diff(y, axis=1)) * d, axis=1)


def new_roots(field, view, goal, base, k, mm, count, bank):
    # Sample a single continuous band that crosses the old corner/gap split.
    o = field.o
    x, y, z = o["T"].transpose(2, 0, 1)
    a = abs(x)
    area = field.masks[k]
    if k == "cheek":
        area = area | (
            (a > 19) & (a < 33) & (z > 74) & (y < -33) & (y > -56) & (o["lip"] == 0) & field.S["ok"]
        )
    v, u = np.where(area & (o["w"] > 0.31))
    if not len(v) or count < 15:
        return {}
    T = o["T"][v, u]
    a = abs(T[:, 0])
    y = T[:, 1]
    q = pixels(view, field.S["xyz"][v, u])
    value = at(blur(goal, 5.0), q)
    deficit = value - at(blur(base, 5.0), q)
    rng = follicles.rng("interpolate." + k)
    conf = o["conf"][v, u]
    mass = ramp((value - 0.12) / 0.41) * ramp((deficit - 0.04) / 0.43) * ramp((conf - 0.10) / 0.43)
    # Estimate the path between two measured areas instead of assuming a vertical band.
    if k == "cheek":
        shape = np.zeros_like(a)
        for sign in (-1, 1):
            side = T[:, 0] * sign > 0
            gy = np.arange(-70, -30, 5)
            gx = np.arange(21, 36, 1.0)
            weight = np.zeros((len(gy), len(gx)))
            for i, h in enumerate(gy):
                sel = side & (abs(y - h) < 4) & (a > 20) & (a < 36)
                if not np.any(sel):
                    continue
                kernel = np.exp(-0.5 * ((a[sel, None] - gx) / 2.8) ** 2)
                weight[i] = np.sum(kernel * (value[sel] + 0.22 * conf[sel])[:, None], 0) / np.maximum(
                    kernel.sum(0), 20
                )
            endpoints = np.max(weight, 1)
            if min(endpoints[0:3].mean(), endpoints[-2:].mean()) < 0.22 or np.median(endpoints) < 0.26:
                continue
            path = np.argmax(weight - 0.009 * abs(gx[None] - 28), 1)
            center = np.interp(
                y, gy, np.convolve(np.pad(gx[path], 1, mode="edge"), [0.27, 0.46, 0.27], "valid")
            )
            path_weight = np.exp(-0.5 * ((a - center) / 3.15) ** 2)
            shape += side * path_weight * ramp((-y - 28) / 8) * ramp((y + 71) / 10)
        mass = (
            shape
            * (0.26 + 0.48 * ramp((value - 0.04) / 0.3))
            * ramp((0.6 - at(blur(base, 6.0), q)) / 0.43)
        )
    keep = rng.random(len(v)) < mass * dict(chin=0.033, lip=0.058, cheek=0.14, neck=0.018)[k]
    pick = rng.permutation(np.flatnonzero(keep))[:count]
    if len(pick) < 15:
        return {}
    q = np.stack([u[pick], v[pick]], 1)
    T = T[pick]
    face, w, uv, dist = field.chart.attach(at(field.S["xyz"], q))
    assert dist.max() < 0.011
    normal = unit(at(field.S["normal"], q))
    root = (field.mesh[0][face] * w[..., None]).sum(1) - normal * 0.09
    n = len(root)
    t = np.linspace(0, 1, field.stations, dtype="f")[None, :]
    u = unit(at(field.S["du"], q))
    v = unit(at(field.S["dv"], q))
    f = at(o["flow"], q)[:, None]
    axis = np.cos(f) * u + np.sin(f) * v
    dx = np.tanh(T[:, 0] / 9) * (0.67 if k == "lip" else -0.31)
    desired = np.stack([dx, -np.ones(n), np.ones(n) * 0.22], 1)
    guide = unit(desired - normal * (desired * normal).sum(1, keepdims=True))
    axis *= np.sign((axis * guide).sum(1, keepdims=True))
    guide = unit(guide + axis * at(o["conf"], q)[:, None] + rng.normal(0, 0.23, (n, 3)))
    guide = unit(guide - normal * (guide * normal).sum(1, keepdims=True))
    span = rng.uniform(0.59, 1.34, (n, 1)) * np.clip(mm, 1.2, 14.0)
    x = root[:, None] + (span * t)[..., None] * (
        guide[:, None] + normal[:, None] * (0.32 - 0.18 * t)[..., None]
    )
    # Match individual guides to nearby anchors. Preserve grey/dark mixture.
    existing = follicles.compose(bank, {})
    donors = [
        g
        for key, g in existing.items()
        if key.startswith("beard.") and len(g["x"]) and key != "beard.neck"
    ]
    if not donors:
        return {}
    point = np.concatenate([g["x"][:, 0] for g in donors])
    _, near = cKDTree(point).query(root, k=min(len(point), 64))
    near = near.reshape(n, -1)
    pick = near[np.arange(n), rng.integers(0, near.shape[1], n)]
    c = np.concatenate([g["c"] for g in donors])[pick]
    radius = np.concatenate([g["r"] for g in donors])[pick]
    c = np.clip(c * rng.uniform(0.87, 1.25, (n, 1, 1)), 0, 1).astype("f")
    if k == "cheek":
        span = rng.uniform(0.68, 1.30, (n, 1)) * np.clip(mm * 1.29, 4.3, 10.0)
        x = root[:, None] + (span * t)[..., None] * (
            guide[:, None] + normal[:, None] * (0.4 - 0.18 * t)[..., None]
        )
    h = dict(
        x=x.astype("f"),
        no=np.repeat(normal[:, None], field.stations, 1),
        face=face,
        w=w.astype("f"),
        uv=uv.astype("f"),
        r=np.clip(radius * rng.uniform(0.68, 1.07, n), 0.018, 0.063).astype("f"),
        c=c,
    )
    name = np.full(n, k, dtype="U8")
    if k == "cheek":
        name[abs(T[:, 0]) < 36] = "corner"
        name[T[:, 1] < -55] = "jaw"
    if k == "chin":
        name[T[:, 1] > -55] = "gap"
    return {"beard." + key: {a: b[name == key] for a, b in h.items()} for key in np.unique(name)}
