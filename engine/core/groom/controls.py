"""Operate on a copy of the default strand bank. Skin, gaze and lighting are fixed."""

import numpy as np
from core.groom import grow, follicles, delivery
from core.groom.grow import ramp, blur
from core.wholehead import light
from . import belt, observe, regions, tufts as local, optics


def splice(bank, add, mesh, zones):
    for key, h in add.items():
        if not len(h["r"]):
            continue
        u, v = np.rint(h["uv"]).astype("i").T
        zones[v, u] = follicles.GROUPS.index(key)
        if key in bank:
            m = int(bank[key]["base"][0])
            h = {a: np.concatenate([bank[key][a][:m], val]) for a, val in h.items()}
        bank[key] = follicles.reserve(h, mesh[0], key)


def side_cost(mesh, extra, s):
    # Measure the additional silhouette in a separate oblique view. Ignore roots hidden by skin.
    if not extra:
        return 0.0
    rot = np.array([[0.57, 0, -0.82 * s], [0.0, -1.0, 0.0], [0.82 * s, 0, 0.57]])
    mid = np.array([s * 26.0, -50.0, 85.0])
    project = lambda x: (x - mid) @ rot * 5 + [175.0, 175.0, 0.0]
    _, skin = optics.draw.raster(project(mesh[0]), mesh[1][mesh[2] == 0], (350, 350), both=True)
    hair = follicles.hairs(follicles.compose(extra, {}))
    if not hair:
        return 0.0
    v, f, _, _ = delivery.mesh(hair[0])
    _, depth = optics.draw.raster(project(v), f, (350, 350), both=True)
    # Peak fraction of newly obscured skin in a 5 mm window.
    return float(blur((depth > skin).astype("f"), 7.0).max())


def corners(field, view, goal, cover, bank, zones, obs):
    mesh = field.mesh
    free = max(0, int((31980 - sum(len(g["id"]) for g in bank.values())) / 1.35))
    m = field.measure(bank, "cheek")["mm"] or 4.5
    raw = local.new_roots(field, view, goal, cover, "cheek", m, free, bank)
    info = {}
    out = {}
    for s in (-1, 1):
        key = str(s)
        a = obs["sides"][key]
        t, b = a["top"], a["bottom"]
        support = 0.45 * t["target"] + 0.55 * b["target"]
        gap = 0.34 * (t["target"] - t["coverage"]) + 0.66 * (b["target"] - b["coverage"])
        lightness = (t["tone"] + b["tone"]) * 0.5
        other = obs["sides"][str(-s)]
        opposite = 0.45 * other["top"]["target"] + 0.55 * other["bottom"]["target"]
        core = min(t["visible"], b["visible"])
        record = info[key] = dict(signal=support, gap=gap, observed=core, action="keep")
        if min(support, opposite) < 0.119 and max(support, opposite) > 0.215:
            record["reason"] = "inconsistent endpoints"
            continue
        if core < 0.15 or support < 0.162 or gap < 0.018:
            record["reason"] = "weak evidence or filled"
            continue
        added = {}
        for g, h in raw.items():
            ix = h["x"][:, 0, 0] * s > 0
            if not np.any(ix):
                continue
            v = {a: b[ix].copy() for a, b in h.items()}
            x = v["x"]
            base = x[:, :1].copy()
            gain = np.clip(0.86 + 0.94 * gap, 0.84, 1.18)
            x[:] = base + gain * (x - base)
            col = light.coded(v["c"]) / 255
            shade = np.mean(col @ light.GREY)
            lift = np.clip(lightness * 0.60 - shade, -0.06, 0.24)
            v["c"][:] = light.linear(255 * (col + lift).clip(0.02, 1.0))
            v["r"] *= np.clip(0.59 + 1.59 * gap, 0.64, 1.03)
            added[g] = v
        if not added:
            record["reason"] = "no continuous path"
            continue
        extra = {g: follicles.reserve(h, mesh[0], g) for g, h in added.items()}
        cost = side_cost(mesh, extra, s)
        dark = 1.0 - float(
            np.mean([np.mean(light.coded(g["c"]) @ light.GREY / 255) for g in added.values()])
        )
        record.update(peak=cost, dark=dark, gain=float(gain), lift=float(lift))
        if cost * dark > 0.36 and gap < 0.28:
            record["reason"] = "dark oblique patch"
            continue
        if cost * dark > 0.24:
            for h in added.values():
                h["r"] *= 0.24 / (cost * dark)
        record.update(action="extend", count=sum(len(h["r"]) for h in added.values()))
        for g, h in added.items():
            out[g] = {k: np.concatenate([out[g][k], a]) for k, a in h.items()} if g in out else h
    splice(bank, out, mesh, zones)
    return info


def decide(obs, before, sig):
    full = float(np.mean(obs["full"]))
    support = min(sig[k]["a"] for k in ("chin", "cheek"))
    tip = before["chin"]["mm"] or 0.0
    if not sum(b["roots"] for b in before.values()):
        return "keep", "no reliable isolated hair"
    if np.mean(obs["clean"]) > -0.22:
        return "keep", "bare or stubble"
    if full > 0.25 and min(obs["full"]) > -0.65 and sig["chin"]["a"] > 0.55 and tip < 12:
        if tip < 3.1 or sig["cheek"]["visible"] < 0.55:
            return "reseed", "dense beard with missing coverage"
        return "extend", "attached short beard with high density"
    if min(before[k]["roots"] for k in ("lip", "chin")) and sig["lip"]["conf"] > 0.23:
        return "join", "test the two corners separately"
    return "keep", "uncertain"


def volume(field, bank, p, c, z, action, report):
    sig = field.obs
    amount = float(np.clip(np.mean(report["full"]), 0.2, 1.2))
    if action == "reseed":
        req = {
            k: dict(mm=length, coverage=cov, strength=g, white=0.012)
            for k, length, cov, g in [
                ("lip", 6.6, 0.75, 0.73),
                ("chin", 10.0 + amount * 7, 0.91, 1.05),
                ("cheek", 8.0 + amount * 5, 0.91, 1.0),
                ("neck", 6.0, 0.48, 0.55),
            ]
        }
        field.apply(bank, p, c, z, req)
    for k, h in bank.items():
        if not k.startswith("beard."):
            continue
        x = h["x"]
        base = x[:, 0].copy()
        n = k[6:]
        drop = ramp((-base[:, 1] - 33.0) / 34.0)
        zfront = ramp((base[:, 2] - 38) / 44.0)
        t = np.linspace(0, 1, x.shape[1])[None]
        rng = follicles.rng("release." + k)
        if action == "extend":
            rate = 1.0 + (0.72 + amount * 0.27) * drop
            if n == "lip":
                rate[:] = 1.11
            x[:] = base[:, None] + (x - base[:, None]) * rate[:, None, None]
        if n in ("jaw", "cheek", "chin", "side", "neck"):
            power = (0.75 + 0.25 * zfront) * drop * rng.uniform(0.75, 1.25, len(x))
            side = ramp((abs(base[:, 0]) - 18) / 20)
            x[:, :, 1] -= t**1.31 * (power * (6.0 + amount * 4.0))[:, None]
            x[:, :, 0] += t**1.35 * (np.sign(base[:, 0]) * power * (2.1 - 6.0 * side))[:, None]
            x[:, :, 2] += t**1.28 * (power * 1.4)[:, None]
            local.bundle(h, k)
        if action == "reseed":
            h["c"] *= 0.56
            amp = np.ones(len(x))
            if n == "lip":
                amp *= 0.62 + 0.26 * amount
            if n in ("side", "cheek", "jaw", "corner"):
                amp *= 0.52 + 0.49 * drop
            if n == "chin":
                x[:, :, 0] += t**1.3 * (3.7 * np.tanh(base[:, 0] / 14))[:, None]
                x[:, :, 1] += t**1.4 * (rng.normal(0, 1.35, len(x)) + 2.2)[:, None]
            h["r"][:] = np.minimum(h["r"] * amp, 0.107)


def choose(mesh, cam, o, bank, plate, clean, zones, sem, force=None):
    field = regions.Field(o, grow.surface(*mesh), mesh)
    field.stations = next((g["x"].shape[1] for k, g in bank.items() if k.startswith("beard.")), 6)
    initial = {k: field.measure(bank, k) for k in regions.ZONES}
    view, goal, cover, obs = observe.signals(mesh, cam, o, bank, plate, clean, sem)
    action, why = decide(obs, initial, field.obs)
    report = dict(
        before=initial,
        method=force or action,
        automatic=action,
        reason=why,
        observed=obs,
        signals=field.obs,
        request={},
    )
    op = force or action
    if op == "join":
        report["sides"] = corners(field, view, goal, cover, bank, zones, obs)
        if all(g["action"] == "keep" for g in report["sides"].values()):
            report["method"] = "keep"
    elif op in ("extend", "reseed"):
        volume(field, bank, plate, clean, zones, op, obs)
    tip = obs["sides"]
    empty = all(g["tip"]["coverage"] < 0.06 and g["tip"]["target"] > 0.16 for g in tip.values())
    if op == "reseed" or (op == "join" and empty and initial["chin"]["roots"] > 0):
        added = belt.add(field, bank, cover, "edge" if op == "join" else "belt", obs)
        report["band"] = {k: len(g["r"]) for k, g in added.items()}
        splice(bank, added, mesh, zones)
        if added and report["method"] == "keep":
            report["method"] = "edge"
    report["after"] = {k: field.measure(bank, k) for k in regions.ZONES}
    report["coverage_check"] = {
        k: v["geometry"] for k, v in view.report(view.visibility(bank)).items() if "geometry" in v
    }
    return report
