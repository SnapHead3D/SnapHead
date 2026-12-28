"""Choose a support field before changing its guides. The root bank is the editable state."""

import numpy as np
from core.groom import grow, follicles
from core.groom.grow import ramp
from core.wholehead import light
from . import controls, refine, regions


def wave(x, radius, flare):
    # Six render stations. Neighbouring roots share a phase, pitch and a centreline.
    b = x[:, 0].copy()
    u, v, w = b.T
    t = np.linspace(0, 1, x.shape[1])[None, :]
    arc = np.linalg.norm(np.diff(x, axis=1), axis=-1).sum(1)
    phase = (
        np.sin(b @ [0.35, 0.31, -0.21]) * 2.8
        + np.sin(b @ [0.16, -0.22, 0.33])
        + 0.36 * np.sin(b @ [7.6, -3.0, 4.0])
    )[:, None]
    theta = phase + t * (5.8 + 1.6 * np.sin(phase))
    amp = (radius * np.minimum(arc / 16.0, 1.25))[:, None] * t**0.86
    out = np.tanh(u / 14.0) * flare * ramp((abs(u) - 12.0) / 28.0) * ramp((-v - 13.0) / 30.0)
    x[:, :, 0] += amp * np.cos(theta) + out[:, None] * t**1.45
    x[:, :, 2] += amp * np.sin(theta) * 0.87 + 0.22 * abs(out[:, None]) * t**1.4
    x[:, :, 1] += 0.34 * amp * np.sin(theta + 0.5)
    return x


def guide(bank, dense, bright):
    for k, h in bank.items():
        if not k.startswith("beard."):
            continue
        x = h["x"]
        p = x[:, 0].copy()
        u, v, w = p.T
        t = np.linspace(0, 1, x.shape[1])[None]
        lip = k == "beard.lip"
        bridge = k in ("beard.gap", "beard.corner", "beard.soul")
        side = k in ("beard.side", "beard.cheek", "beard.jaw")
        # Increase bulk below the corners, retain a shorter transition at the upper lip.
        scale = 0.22 if lip else 0.44 if bridge else 1.0
        wave(x, scale * (1.25 + 1.70 * dense), scale * (5.0 + 7.0 * dense))
        extra = ramp((-v - 24) / 33.0) * (0.55 + 0.45 * ramp((w - 20) / 36))
        if not (lip or bridge):
            x[:, :, 1] -= (extra * (3.0 + 6 * dense + 1.7 * np.sin(p @ [0.27, 0.24, -0.16])))[
                :, None
            ] * t**1.37
            x[:, :, 2] += (extra * (1.0 + dense))[:, None] * t**1.45
        elif lip:
            x[:, :, 1] -= (dense * (0.35 + 2.5 * ramp((abs(u) - 11) / 11.0)))[:, None] * t**1.32
        amp = (0.95 + 0.28 * dense) * (
            1.0 + (0.26 if side else 0.0) + (0.35 * dense if lip or bridge else 0.0)
        )
        h["r"][:] = np.minimum(0.107, amp * h["r"])
        if bright:
            col = light.coded(h["c"]) / 255
            h["c"][:] = light.linear(
                255 * (col * 1.06 + 0.08 + 0.06 * ramp((abs(u) - 27) / 23.0)[:, None, None]).clip(0, 1)
            )
        elif not lip:
            # Occasional lighter tips, spatially correlated variation rather than uniform black.
            col = light.coded(h["c"]) / 255
            sun = ramp((np.sin(p @ [0.47, -0.22, 0.34]) - 0.56) / 0.43)
            mask = follicles.rng(k + ".glints").random(len(p)) < 0.085 * sun
            h["c"][:] = light.linear(
                255 * (col + 0.025 + 0.16 * mask[:, None, None] * t[:, :, None]).clip(0, 1)
            )


def stubble(bank):
    for k, h in bank.items():
        if not k.startswith("beard."):
            continue
        x = h["x"]
        p = x[:, 0].copy()
        if k == "beard.lip":
            continue
        # Retain independently acquired grey hairs. Taper the lower edge and sideburns.
        q = abs(p[:, 0])
        spread = follicles.rng(k + ".fade").uniform(0.78, 1.24, len(x))
        rate = (0.73 - 0.21 * ramp((q - 15) / 24.0) - 0.13 * ramp((-p[:, 1] - 69) / 14.0)) * spread
        x[:] = p[:, None] + rate[:, None, None] * (x - p[:, None])
        h["r"] *= 0.87 - 0.16 * ramp((q - 21.0) / 30.0)


def choose(mesh, cam, o, bank, plate, clean, zones, sem):
    count = lambda k: int(bank.get("beard." + k, {}).get("base", [0])[0])
    ratio = count("chin") / max(count("jaw"), 1)
    score = lambda k: float(np.mean(sem[k]))
    margin = max(score("full"), score("long")) - max(score("stubble"), score("clean"))
    sig = regions.observe(o)
    crowded = ratio > 2.2 and margin > 1.45 and sig["chin"]["a"] > 0.72 and score("full") > score("short")
    if crowded:
        r = controls.choose(mesh, cam, o, bank, plate, clean, zones, sem, "reseed")
        r["decision"] = dict(
            reason="concentrated chin roots in a full beard", preliminary_action=r["automatic"]
        )
    else:
        r = refine.choose(mesh, cam, o, bank, plate, clean, zones, sem)
    action = r["method"]
    reason = r["decision"]["reason"]
    bright = sig["chin"]["white"] > 0.56 and sig["cheek"]["white"] > 0.37
    mode = "preserve"
    if action == "reseed":
        amount = float(np.clip((margin - 1.4) / 2.0, 0.18, 1.0))
        guide(bank, amount * 0.4 if crowded else amount, bright)
        mode = "wave"
    elif (
        action == "keep"
        and margin < 0
        and (score("full") - score("short") < -0.28 or score("full") < score("stubble"))
        and score("long") < score("stubble")
        and count("chin")
        and sig["chin"]["a"] > 0.45
    ):
        stubble(bank)
        mode = "fade"
    if mode != "preserve":
        field = regions.Field(o, grow.surface(*mesh), mesh)
        r["after"] = {k: field.measure(bank, k) for k in regions.ZONES}
        view = controls.optics.Camera(mesh, cam, o, plate, clean, scale=6)
        r["coverage_check"] = {
            k: v["geometry"] for k, v in view.report(view.visibility(bank)).items() if "geometry" in v
        }
        r["method"] = action + "+" + mode
    r["decision"].update(
        source="root distribution and guide field",
        reason=reason,
        ratio=ratio,
        margin=margin,
        concentrated=crowded,
        guide=mode,
        bright=bright,
    )
    return r
