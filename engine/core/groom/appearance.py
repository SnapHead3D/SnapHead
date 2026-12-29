"""Retouch only the skin chart of a static, near-frontal ICT head.
All fallbacks use the same subject. No reference identity or comparison set is used.
"""

import numpy as np
import cv2
from PIL import Image
import json


def fade(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def blur(im, sigma):
    if sigma <= 6:
        return cv2.GaussianBlur(im, (0, 0), sigma)
    h, w = im.shape[:2]
    q = int(sigma / 3)
    small = cv2.resize(im, (w // q, h // q), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / q), (w, h), interpolation=cv2.INTER_LINEAR)


def mix(a, b, w):
    a += (b - a) * w[..., None]


def luma(a):
    return a @ np.array([0.299, 0.587, 0.114], "f")


def direction(photo, weight):
    # Symmetric, well-supported cheek windows avoid the nose, mouth and sideburns.
    y, x = slice(423, 564), slice(360, 506)
    paired = (weight[y, x] > 0.7) & (weight[y, ::-1][:, x] > 0.7)
    if paired.sum() < 2400:
        return 0.0
    diff = luma(photo[y, x] - photo[y, ::-1][:, x])[paired]
    sign = np.sign(np.median(diff))
    return float(sign * np.maximum(0, np.percentile(sign * diff, 30)))


def equalize(out, photo, weight, ao, v, u, a, beard):
    # Only correct low frequencies that agree with the direction of the light
    # in the source AND survive in the diffuse texture. Never mirror details.
    side = direction(photo, weight)
    strength = fade((abs(side) - 6) / 25)
    if not strength:
        return
    observed = blur(luma(photo), 19)
    confidence = blur(weight, 16)
    support = fade((np.minimum(confidence, confidence[:, ::-1]) - 0.31) / 0.46)
    coarse = blur(out, 15)
    diff = coarse[:, ::-1] - coarse
    delta = luma(diff)
    light = observed[:, ::-1] - observed
    sign = np.sign(side) * np.sign(u - 639.5)
    agree = fade((light * sign - 6) / 27) * fade((delta * sign - 3) / 11)
    region = fade((v - 127) / 112) * fade((915 - v) / 108) * fade((366 - a) / 102)
    region *= 1 - fade((v - 585) / 27) * fade((850 - v) / 40) * fade((198 - a) / 59)
    if beard:
        region *= fade((587 - v) / 117)
    # Reduce rather than amplify a broad cast shadow. Limit chroma changes.
    g = delta.clip(-17, 45)
    chroma = (diff - delta[..., None]).clip(-8, 8)
    correction = g[..., None] + 0.54 * chroma
    gain = np.where(sign > 0, 0.72, 0.19).astype("f")
    alpha = blur(support * region * agree * gain, 9) * strength
    mix(out, out + correction, alpha * fade((ao - 0.43) / 0.33) * fade((luma(out) - 24) / 50))


def balance(p, img, clean, ev, bank, beard, camera):
    """Correct both editable bind textures once, before any strand rendering."""
    if abs(camera[2, 0]) > 0.40 * np.linalg.norm(camera[0]):
        return
    from core.wholehead.light import coded

    raw = img[:1280, :1280]
    sup = np.asarray(Image.open(p / "head/support.png"))[:1280, :1280].astype("f") / 255
    ao = np.asarray(Image.open(p / "skin/occlusion.png"))[:1280, :1280].astype("f") / 255
    photo = coded(ev["photo"])
    x, y, z = ev["T"].transpose(2, 0, 1)
    v, u = np.indices(x.shape, dtype="f")
    a = abs(u - 639.5)
    out = raw.astype("f")
    initial = out.copy()
    if beard:
        roots = np.zeros_like(a)
        for k, item in bank.items():
            if k.startswith("beard."):
                ij = np.rint(item["uv"]).astype(int).clip(0, 1279)
                roots[ij[:, 1], ij[:, 0]] = 1
        skin = np.asarray(Image.open(p / "skin/base.png"))[:1280, :1280].astype("f")
        off = fade((cv2.distanceTransform((roots == 0).astype("u1"), cv2.DIST_L2, 5) - 5) / 46)
        far = fade((-y - 70) / 34) + fade((57 - z) / 29) * fade((31 - y) / 16)
        mix(out, skin, off * far.clip(0, 1) * fade((v - 394) / 66))
    # Restrict contrast when texture is magnified on the lateral cheeks.
    # Use the person's own unprojected dermal grain, without copying broad colour.
    lateral = fade((a - 173) / 116) * fade((514 - a) / 79) * fade((v - 350) / 104) * fade((861 - v) / 144)
    band = out - blur(out, 3.5)
    rms = blur(luma(band) ** 2, 11) ** 0.5
    donor = img[:1280, 1280:].astype("f")
    grain = donor - blur(donor, 3)
    grain = grain[np.int32(180 + v * 0.42), np.int32(387 + u * 0.39)].clip(-9, 9)
    # Amplitude threshold from lateral forehead and inner cheeks.
    good = (a > 125) & (a < 227) & (v > 428) & (v < 544) & (sup > 0.86)
    ref = np.clip(np.median(rms[good]), 1.8, 4.2) if good.sum() > 800 else 3.0
    hot = lateral * fade((rms / ref - 1.10) / 0.82)
    mix(out, out - band + grain, 0.86 * hot)
    if beard:
        # A thin section of photographed beard can remain outside the cleaned root field.
        side = lateral * fade((v - 450) / 110) * fade((a - 150) / 60)
        patch = blur(out, 31)
        mix(out, patch + grain, side * 0.57)
    # Keep brow shafts and eyelid margins. Reconcile broad, unmatched pigment at temples.
    shade = blur(out, 6)
    diff = luma(shade - shade[:, ::-1])
    gate = fade((a - 175) / 61) * fade((394 - a) / 56) * fade((v - 160) / 45) * fade((447 - v) / 58)
    gate *= np.maximum(fade((302 - v) / 39), fade((a - 232) / 40))
    # Both intact and unsupported sides can have some support, penalize the weaker side.
    trust = blur(sup, 24)
    weak = fade((trust[:, ::-1] - trust + 0.08) / 0.55)
    weight = gate * fade((abs(diff) - 5) / 17) * (0.43 + 0.45 * weak)
    mix(out, out + shade[:, ::-1] - shade, weight)
    soft = blur(out, 18)
    brow = fade((a - 152) / 43) * fade((357 - a) / 56) * fade((v - 138) / 58) * fade((330 - v) / 37)
    mix(out, out + (soft[:, ::-1] - soft).clip(-32, 32), brow * 0.54 * weak)
    # Bound the projection of dark makeup and the forehead across the outer canthus.
    wing = fade((a - 232) / 51) * fade((351 - a) / 52) * fade((v - 245) / 52) * fade((423 - v) / 42)
    smooth = blur(out, 6)
    local = blur(out, 37)
    mix(out, out + (local - smooth).clip(-34, 41), wing * 0.70)
    temporal = fade((a - 172) / 35) * fade((382 - a) / 52) * fade((v - 270) / 40) * fade((486 - v) / 40)
    fine = initial - blur(initial, 4)
    mix(out, out + fine - (out - blur(out, 4)), temporal * 0.90)
    # Suppress external copies of dark nostrils. AO defines the *real* cavities.
    # Restrict cleanup to the strip under the nose, protect the lips and the undercoat.
    mask = fade((v - 543) / 25) * fade((618 - v) / 21) * fade((114 - a) / 23) * fade((ao - 0.51) / 0.27)
    skirt = fade((a - 42) / 26)
    low = blur(out, 2)
    target = blur(out, 21)
    closer = cv2.morphologyEx(
        low[487:651, 490:790], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 29))
    )
    floor = target.copy()
    floor[487:651, 490:790] = closer * 0.87 + target[487:651, 490:790] * 0.13
    delta = (floor - out).clip(0, 85)
    mix(out, out + delta + grain * 0.42, mask * (0.50 + 0.50 * skirt) * fade((luma(delta) - 2) / 11))
    # Attenuate one-sided hard lighting on the philtrum. Preserve the lip line.
    if not beard:
        top = 621 + 0.0023 * a * a
        zone = fade((v - 569) / 18) * fade((top - v) / 9) * fade((169 - a) / 32)
        small = blur(out, 1.65)
        other = small[:, ::-1]
        level = luma(small - other)
        bright = zone * fade((level - 6) / 14)
        mix(out, out + (other - small).clip(-45, 20), 0.96 * bright)
        field = blur(out, 13)
        mix(out, out + (field - blur(out, 1.7)).clip(-24, 24), 0.64 * zone)
    equalize(out, photo, ev["w"], ao, v, u, a, beard)
    plate = out
    support = sup
    # Detect a second, disconnected dark print above the cavity, on the edge of lost support.
    nose = plate[435:600, 514:766]
    soft = blur(nose, 1.1)
    fill = cv2.morphologyEx(soft, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 27)))
    rise = luma(fill - soft)
    gate = fade((v - 480) / 23) * fade((557 - v) / 18) * fade((93 - a) / 25) * fade((ao - 0.64) / 0.21)
    bord = blur(1 - support, 10)
    zone = (gate * fade(bord / 0.26))[435:600, 514:766]
    local = blur(fade((rise - 11) / 17) * zone, 1.15)
    mix(nose, np.maximum(nose, fill), local * 0.97)
    # A bright lower-lip gloss does not move with the lamp if baked into base color.
    # Measure the highlights against the same horizontal band of the vermilion.
    lip = plate[742:832, 494:786]
    x = a[742:832, 494:786]
    q = v[742:832, 494:786] - (791 - 0.0016 * x * x)
    zone = fade((q + 19) / 7) * fade((32 - q) / 13) * fade((131 - x) / 35)
    mid = blur(lip, 1.7)
    L = luma(mid)
    r, g, b = mid.transpose(2, 0, 1)
    ref = (abs(q) < 13) & (x < 115)
    grey = np.median(L[ref])
    sat = np.median((r - g)[ref])
    # Faint lip texture must remain. Require both excess brightness and loss of red.
    score = fade((L - grey - 14) / 36) * fade((sat - (r - g) + 1) / 21) * zone
    with_band = cv2.dilate(score, np.ones((6, 7), "u1"))
    m = blur(with_band, 2.2) * zone
    if (m > 0.32).sum() >= 95 and np.percentile(L[ref], 98) > max(150, grey + 22):
        base = np.percentile(lip[ref], 39, axis=0).astype("f")
        target = base + np.array([14, 20, 20], "f") + (lip - mid).clip(-9, 9) * 0.65
        excess = fade((lip[:, :, 1] - grey - 20) / 32) * fade((sat - lip[:, :, 0] + lip[:, :, 1] + 4) / 19)
        m = np.maximum(m, excess * zone)
        mix(lip, np.minimum(lip, target), m * 0.90)
    # A relaxed expression can inherit a second smile trough alongside the mouth.
    # Suppress asymmetric broad shadows while retaining microtexture on both cheeks.
    meta = json.loads((p / "head/eyes.json").read_text())["blend"]
    smile = max(meta.get("mouthSmileLeft", 0), meta.get("mouthSmileRight", 0))
    if not beard and smile > 0.58:
        side = fade((a - 152) / 35) * fade((359 - a) / 40) * fade((v - 463) / 92) * fade((946 - v) / 89)
        side *= fade((z - 48) / 22)
        field = blur(plate, 32)
        low = blur(plate, 2)
        peer = blur(plate[:, ::-1], 10)
        d = luma(peer - low)
        diff = (0.55 * field + 0.45 * peer - low).clip(-38, 64)
        w = side * blur(fade((abs(d) - 10) / 27), 11) * fade((smile - 0.58) / 0.27)
        mix(plate, plate + diff, 0.88 * w)
        # Strong, long unilateral residuals in the lateral smile fold.
        # Attenuate paired bright/dark edges together to avoid a white ridge.
        roi = initial[567:899, 280:465] - initial[567:899, 815:1000][:, ::-1]
        spread = float(np.percentile(abs(blur(luma(roi), 9)), 85))
        if spread > 20:
            delta = luma(initial - initial[:, ::-1])
            sideface = (
                fade((a - 149) / 40) * fade((369 - a) / 51) * fade((v - 495) / 93) * fade((932 - v) / 92)
            )
            confidence = fade((spread - 20) / 9) * fade((-blur(delta, 40) - 4) / 11)
            soft = blur(plate, 2)
            patch = blur(soft[:, ::-1], 9)
            alpha = confidence * sideface
            mix(plate, plate + (patch - soft).clip(-48, 52), 0.87 * alpha)
    # Keep a soft rim around the real alae. Do not erase an entire nostril edge.
    rim = fade((v - 532) / 30) * fade((612 - v) / 13) * fade((a - 31) / 28) * fade((122 - a) / 26)
    mix(plate, initial, 0.27 * rim)
    # Transfer only the correction to the shaved layer, protecting areas with
    # different undercoat pigmentation. Other atlas tiles remain byte-identical.
    change = plate - initial
    transfer = fade((48 - np.max(abs(initial - clean), 2)) / 32)
    clean[:] = np.rint((clean + change * transfer[..., None]).clip(0, 255)).astype("u1")
    raw[:] = np.rint(plate.clip(0, 255)).astype("u1")
