"""Transfer pigment by region and limit lateral gaps."""

import numpy as np
from core.groom import grow, follicles
from core.groom.grow import at, ramp, blur
from core.wholehead import light
from . import controls, regions, tufts as local


def pigment(bank, field, obs, full):
    # Bright individual whiskers are not established by bright skin.
    o = field.o
    ref = field.obs
    old = light.coded(o["S"]) / 255

    def normalize(c):
        return c / np.maximum(0.03, c @ light.GREY)[..., None]

    for key, h in bank.items():
        if not key.startswith("beard."):
            continue
        m = len(h["x"])
        n = h["x"].shape[1]
        rng = follicles.rng("patina." + key)
        q = h["uv"]
        p = h["x"][:, 0]
        wave = 0.5 + 0.5 * np.sin(p @ [0.37, 0.18, -0.29] + np.sin(p @ [0.2, -0.22, 0.14]))
        station = np.linspace(0.91, 1.06, n)[None, :, None]
        s = at(blur(o["white"] * o["w"], 6), q) / np.maximum(at(field.seen, q), 0.05)
        prob = np.clip(0.47 * s + 0.29 * full + 0.22 * wave - 0.14, 0, 0.85)
        if key == "beard.lip":
            prob *= 0.63
        pale = rng.random(m) < prob
        c = np.where(pale, rng.uniform(0.5, 0.80, m), rng.uniform(0.09, 0.22, m) + 0.13 * full)
        tone = c[:, None, None] * station * np.array([1.0, 0.97, 0.92])
        h["c"][:] = light.linear(255 * np.clip(tone, 0, 1))


def lengthen(bank, k, rate, spread):
    if k not in bank:
        return
    h = bank[k]
    x = h["x"]
    p = x[:, 0].copy()
    m = len(x)
    rng = follicles.rng("hanging." + k)
    fac = ramp((-p[:, 1] - 41) / 27)
    lift = np.clip(1.0 + fac * rate, 0.85, 2.75)
    t = np.linspace(0, 1, x.shape[1])[None]
    x[:] = p[:, None] + (x - p[:, None]) * lift[:, None, None]
    x[:, :, 0] += t**1.35 * (spread * fac * np.tanh(p[:, 0] / 15))[:, None]
    x[:, :, 1] -= t**1.55 * (rate * fac * rng.uniform(4.5, 11.8, m))[:, None]
    local.bundle(h, k)


def choose(mesh, cam, o, bank, plate, clean, zones, sem, force=None):
    field = regions.Field(o, grow.surface(*mesh), mesh)
    b = {k: field.measure(bank, k) for k in regions.ZONES}
    v, goal, cover, obs = controls.observe.signals(mesh, cam, o, bank, plate, clean, sem)
    action, why = controls.decide(obs, b, field.obs)
    lang = obs["language"]
    s = field.obs
    trace = dict(parent=action)
    sides = list(obs["sides"].values())
    contrast = lang["short"] - lang["stubble"]
    gray = max(s["chin"]["white"], s["cheek"]["white"])
    tip = b["chin"]["mm"] or 0
    wait = False
    if action == "join":
        if contrast < 0.45 or lang["ring"] < lang["stubble"] + 0.45:
            wait = True
        if gray > 0.55 and tip > 3 and min(a["tip"]["coverage"] for a in sides) > 0.035:
            wait = True
        if max(a["tip"]["coverage"] for a in sides) > 0.23:
            wait = True
    if wait:
        action = "keep"
    if (
        not wait
        and action in ("keep", "join")
        and min(obs["full"]) > -0.18
        and tip > 0
        and tip < 8
        and s["chin"]["a"] > 0.6
    ):
        action = "extend"
    if (
        gray > 0.6
        and min(a["tip"]["white"] for a in sides) > 0.48
        and lang["long"] - lang["stubble"] > 0.86
        and tip > 4
        and action in ("keep", "join")
    ):
        action = "silver"
    # No lateral closure if the only strong measurement is on one side.
    if (
        action in ("extend", "reseed")
        and gray < 0.2
        and s["chin"]["a"] > 0.72
        and tip < 3
        and np.mean(obs["full"]) < 0.4
    ):
        action = "extend"
    if force:
        action = force
    if action == "silver":
        rep = controls.choose(mesh, cam, o, bank, plate, clean, zones, sem, "keep")
        for k in ["chin", "jaw", "cheek", "neck"]:
            lengthen(bank, "beard." + k, 0.72 if k == "chin" else 0.34, 2.4)
    else:
        rep = controls.choose(mesh, cam, o, bank, plate, clean, zones, sem, action)
    if action == "reseed":
        if gray > 0.3 or lang["pale"] > lang["dark"] - 0.55:
            pigment(bank, field, obs, max(0.5, gray))
            for k in ["chin", "jaw", "cheek", "neck", "corner"]:
                lengthen(bank, "beard." + k, 0.52 if k == "chin" else 0.35, 3.0)
        # Preserve cheek support where the unseen side cannot inherit the skin appearance.
        if min(a["face"]["visible"] for a in sides) < 0.18:
            field.stations = next(g["x"].shape[1] for name, g in bank.items() if name.startswith("beard."))
            fresh, _ = field.generate("cheek", dict(mm=9.0, coverage=0.98, strength=1.0, white=0.02))
            cap = max(0, int((31965 - sum(len(h["id"]) for h in bank.values())) / 1.35))
            extra = {}
            for name, g in fresh.items():
                m = int(g["base"][0])
                q = g["uv"][:m]
                x, y, z = at(o["T"], q).T
                keep = np.flatnonzero((at(o["w"], q) < 0.23) & (z > 29) & (y < -35) & (abs(x) < 55))[:cap]
                if not len(keep):
                    continue
                cap -= len(keep)
                z0 = {a: g[a][keep] for a in ("x", "no", "r", "c", "face", "w", "uv")}
                z0["c"][:] = light.linear(255 * np.clip(light.coded(z0["c"]) / 255 * 0.47, 0.065, 0.24))
                z0["r"][:] *= 0.81
                extra[name] = z0
            controls.splice(bank, extra, mesh, zones)
            trace["side_count"] = sum(len(g["r"]) for g in extra.values())
    rep["after"] = {k: field.measure(bank, k) for k in regions.ZONES}
    rep["coverage_check"] = {
        k: v0["geometry"] for k, v0 in v.report(v.visibility(bank)).items() if "geometry" in v0
    }
    rep.update(post=trace, method=action)
    return rep
