"""Complete the clean skin plate for areas missed during initial acquisition.
Only explicit regional edits use this pass.
"""

import numpy as np
import cv2
from core.groom import follicles, split
from . import regions
from core.groom.grow import ramp, blur


def finish(field, bank, personal, clean, zones, targets, prior, before):
    # No cleanup for empty source zones, added coverage or length-only edits.
    targets = {
        k: v
        for k, v in targets.items()
        if "coverage" in v
        and before[k]["roots"] > 0
        and (v["coverage"] == 0 or v["coverage"] < before[k]["coverage"])
    }
    if not targets:
        return {}
    report = {}
    # Use one source for all zones to keep simultaneous edits order independent.
    original = personal[:1280, :1280].astype("f").copy()
    x, y, z = np.moveaxis(field.o["T"], -1, 0)
    a = np.abs(x)
    quiet = (
        (z > 40) & (a > 28) & (a < 61) & (y > -22) & (y < 22) & (field.o["rough"] < 2.5) & field.S["ok"]
    )
    if quiet.sum() < 100:
        return {"hold": "no clean upper cheek"}
    source = blur(original, 3)
    center = np.median(source[quiet], 0)
    noise = np.clip(original - blur(original, 2), -3.0, 3.0)
    unseen = (y < -14) & (y > -117) & (a < 70) & (z > 15) & field.S["ok"]
    anchors = quiet | ((y < -105) & (z > 18) & (a < 43) & field.S["ok"])
    color = split.fill(source, anchors.astype("f"))
    color = np.clip(color, 0.8 * center, 1.13 * center)
    # Reuse local low frequencies but reject the contrast caused by the beard.
    # Keep actual skin grain from the upper cheek at this atlas resolution.
    hp = original - blur(original, 4.0)
    grain = hp[450:530, 800:900]
    grain = np.tile(grain, (17, 13, 1))[:1280, :1280].clip(-7.0, 7.0)
    merged = (0.90 * color + 0.10 * blur(original, 18) + 0.40 * noise + 0.85 * grain).clip(0, 255)
    for k, req in targets.items():
        if "coverage" not in req:
            continue
        keys = [follicles.GROUPS.index("beard." + i) for i in regions.ZONES[k]]
        old = np.isin(zones, keys) & unseen
        if req["coverage"] == 0 and not old.any():
            continue
        mask = old & ~field.o["lip"]
        if k == "chin" and prior == "none" and req["coverage"] == 0:
            # A projected mustache or beard can spill into unassigned skin.
            # Never repaint another explicitly assigned zone or the lips.
            feather = (a < 48) & (y < -34.0) & (y > -101.0) & (z > 59.0)
            mouth = cv2.erode(field.o["lip"].astype("u1"), np.ones((17, 17), "u1")) > 0
            mask |= feather & ~mouth & ((zones == 255) | old) & unseen
        missing = np.max(abs(clean.astype("f") - original), 2) < 3
        # A previously absent beard can have the identity texture in both
        # layers. Avoid using that as the clean target again.
        if prior == "none":
            clean[mask] = np.rint(merged[mask]).astype("u1")
        elif missing.any() and req["coverage"] == 0:
            restore = mask & missing & (field.strength > 0.45)
            clean[restore] = np.rint(merged[restore]).astype("u1")
        dist = cv2.distanceTransform(mask.astype("u1"), cv2.DIST_L2, 5)
        if prior == "none" and k == "chin":
            width = 5.0 + 29 * ramp((a - 24.0) / 17.0)
            weight = ramp(dist / width) * ramp((48.0 - a) / 14.0) * ramp((y + 103.0) / 14.0)
        else:
            weight = ramp(dist / 19.0)
        if req["coverage"] > 0:
            # Erase only outside the new root field. Never erase between
            # shafts just because their tips lean away from a cell.
            coverage = np.zeros(x.shape, "f")
            for key in regions.ZONES[k]:
                h = bank.get("beard." + key)
                if h is None:
                    continue
                uv = np.rint(h["uv"][: int(h["base"][0])]).astype(int).clip(0, 1279)
                coverage[uv[:, 1], uv[:, 0]] = 1.0
            weight *= ramp(
                (cv2.distanceTransform((coverage == 0).astype("u1"), cv2.DIST_L2, 5) - 7) / 20.0
            )
        weight *= 0.98
        weight[~mask] = 0
        plate = personal[:1280, :1280]
        plate[mask] = np.rint(
            plate[mask] + weight[mask, None] * (clean[mask].astype("f") - plate[mask])
        ).astype("u1")
        report[k] = int((weight > 0.1).sum())
    return report
