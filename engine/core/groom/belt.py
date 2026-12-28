"""Overlap the footprints of adjacent zones on the template, then bind to personal skin."""

import numpy as np
from core.groom import follicles, guides
from core.groom.grow import unit, ramp, at
from core.wholehead import light
from . import tufts as local


def add(field, bank, base, kind, obs):
    o = field.o
    T = o["T"]
    x, y, z = T.transpose(2, 0, 1)
    a = abs(x)
    safe = (guides.safe_area(T, field.S["ok"]) > 0.65) & (z > 27) & ~o["lip"]
    rng = follicles.rng("overlap")
    if kind == "edge":
        y0 = -70.0 + 0.016 * np.minimum(a, 36) ** 2
        band = np.exp(-0.5 * ((y - y0) / 4.6) ** 2) * ramp((32 - a) / 7) * ramp((z - 69) / 13)
        density = band * (0.45 + 0.55 * ramp((o["conf"] - 0.12) / 0.4))
    else:
        line = -64.0 + 0.012 * np.minimum(a, 48) ** 2
        band = ramp((line + 13 - y) / 11) * ramp((y + 86) / 15) * ramp((z - 37) / 27)
        union = band * ramp((a - 7) / 11) * ramp((51 - a) / 11)
        union += (
            ramp((a - 18) / 9)
            * ramp((43 - a) / 11)
            * ramp((-y - 22) / 18)
            * ramp((y + 69) / 16)
            * ramp((z - 53) / 21)
        )
        density = union.clip(0, 1) * (0.68 + 0.32 * ramp((o["a"] - 0.15) / 0.48))
    v, u = np.where(safe & (rng.random(y.shape) < density * 0.23))
    nmax = min(
        1650 if kind == "edge" else 3200, int((31960 - sum(len(h["id"]) for h in bank.values())) / 1.35)
    )
    if nmax < 75 or len(u) < 75:
        return {}
    pick = rng.permutation(len(u))[:nmax]
    q = np.stack([u[pick], v[pick]], 1)
    tpl = T[v[pick], u[pick]]
    x, y, z = tpl.T
    a = abs(x)
    face, w, uv, dist = field.chart.attach(at(field.S["xyz"], q))
    assert float(dist.max()) < 0.011
    normal = unit(at(field.S["normal"], q))
    root = (field.mesh[0][face] * w[..., None]).sum(1) - normal * 0.085
    n = len(q)
    t = np.linspace(0, 1, field.stations)[None]
    heavy = kind != "edge"
    length = rng.uniform(0.68, 1.34, n) * (4.8 if not heavy else 7.5 + 7 * ramp((-y - 39) / 30))
    sign = np.tanh(x / 10)
    path = np.stack([-sign * (0.07 + 0.23 * ramp((a - 24) / 12)), -np.ones(n), 0.28 * np.ones(n)], 1)
    path = unit(
        path - normal * (path * normal).sum(1, keepdims=True) + normal * rng.uniform(0.23, 0.59, (n, 1))
    )
    path = unit(path + rng.normal(0, 0.14, path.shape))
    curves = root[:, None] + path[:, None] * (length[:, None] * t)[..., None]
    if heavy:
        curves[:, :, 1] -= ramp((-y - 38) / 30)[:, None] * t**1.5 * 5.0
    if heavy:
        colors = rng.uniform(0.04, 0.12, n)
    else:
        grey = ramp((field.obs["chin"]["white"] - 0.18) / 0.48)
        colors = np.where(
            rng.random(n) < grey * 0.88, rng.uniform(0.54, 0.79, n), rng.uniform(0.08, 0.21, n)
        )
    c = light.linear(
        255
        * colors[:, None, None]
        * [1.06, 1.0, 0.91]
        * np.linspace(0.88, 1.05, field.stations)[None, :, None]
    )
    rad = rng.uniform(0.026, 0.055, n) * (0.86 if not heavy else 1.04)
    h = dict(
        x=curves.astype("f"),
        no=np.repeat(normal[:, None], field.stations, 1).astype("f"),
        c=c,
        face=face,
        w=w.astype("f"),
        r=rad.astype("f"),
        uv=uv.astype("f"),
    )
    if heavy:
        local.bundle(h, "blend")
    group = np.where(a < 25, "chin", np.where(y > -55, "corner", "jaw"))
    return {"beard." + j: {k: g[group == j] for k, g in h.items()} for j in np.unique(group)}
