"""Rebuild a conservative shaving plate only for an explicit zero lip edit."""

import numpy as np
from core.groom import beard, follicles
from core.groom.grow import ramp, blur


def restore(o, base, clean, zones):
    plate = base[:1280, :1280]
    raw = plate.copy()
    x, y, z = np.moveaxis(o["T"], -1, 0)
    a = abs(x)
    lip = beard.lips(o["T"])
    ok = (z > 73) & (a < 38) & (y < -9) & (y > -41)
    old = zones == follicles.GROUPS.index("beard.lip")
    # Constrain the skin edit to the oral band, including the upper vermilion.
    allow = ok
    # Matched cheek patches on either side. Use the low frequency face tone and
    # transfer real fine skin detail from the same side, never the original print.
    r, c = np.indices(x.shape)
    ref = np.where(c < 640, c - 245, c + 245).clip(0, 1279)
    rr = (r - 121).clip(0, 1279)
    source = raw.astype("f")
    smooth = blur(source, 7)
    local = blur(source, 28)
    donor = source[rr, ref]
    grain = (donor - smooth[rr, ref]).clip(-9.0, 9.0)
    low = local[rr, ref]
    target = np.clip(local, 0.85 * low, 1.10 * low)
    philtrum = (1.0 - 0.045 * np.exp(-((a / 2.8) ** 2)) + 0.016 * np.exp(-(((a - 4) / 2.3) ** 2)))[
        ..., None
    ]
    skin = (0.74 * low + 0.26 * target) * philtrum + 0.8 * grain
    # The upper vermilion can itself be textured with grey or yellow hair.
    # Carry a muted version of the exposed lower lip across the seam of the mouth.
    # Estimate the skin and lip bands in this fixed ICT atlas, retaining the oral aperture.
    dist = abs(c - 639.5)
    edge = np.interp(dist, [0, 25, 64, 98, 126, 143, 170], [629, 625, 632, 651, 678, 702, 719])
    oral = np.interp(dist, [0, 34, 75, 98, 120, 133, 145], [665, 670, 675, 688, 711, 722, 727])
    lower = np.interp(dist, [0, 45, 80, 117, 148], [800, 797, 790, 772, 749])
    u = np.clip((r - edge) / (oral - edge), 0, 1)
    v = np.rint(lower + (0.48 - u) * 22).astype(int)
    pad = np.rint(640 + 0.71 * (c - 640)).astype(int)
    verm = (0.82 * smooth[v, pad] + 0.18 * low) * [0.93, 0.85, 0.85] + grain * 0.46
    # Match donor illumination to adjacent skin. Soften the corners and the fade to the source.
    skin = 0.60 * skin + 0.40 * np.clip(blur(source, 16), 0.80 * low, 1.11 * low)
    shade = ramp((r - edge + 8) / 18) * ramp((151 - dist) / 34)
    target = skin + (verm - skin) * shade[..., None]
    strength = ramp((r - 574.0) / 20) * ramp((221 - dist) / 59)
    density = ramp((oral + 7 - r) / 12) * ramp((166 - dist) / 26)
    # Around mouth corners reach beyond the sparse assignment atlas without a hard cutoff.
    gate = np.maximum(density, ramp((dist - 126) / 31) * ramp((757 - r) / 37))
    w = strength * gate * ramp((38.0 - a) / 5) * ok
    high = np.mean(abs(source - smooth), 2)
    rough = float(np.mean(high[lip & (r < 664)]))
    if rough < 2.2:
        w *= 0.72
    # Recover skin grain at two scales. Suppress broad highlights and seams in the donor.
    hi = source - blur(source, 1.45)
    micro = hi[rr, ref].clip(-8.0, 8.0)
    mid = (blur(source, 1.5) - blur(source, 5.5))[rr, ref].clip(-6.0, 6.0)
    tone = target + 1.65 * micro + 0.95 * mid
    # A second, uncorrelated donor avoids repeating a cheek feature at the boundary.
    grain2 = hi[(rr - 44).clip(0, 1279), (ref - 36).clip(0, 1279)].clip(-6.0, 6.0)
    tone += grain2 * 0.73
    # Keep the philtrum low-frequency relief without copying dark shafts.
    center = -0.078 * np.exp(-((a / 2.45) ** 2)) + 0.027 * np.exp(-(((a - 4.8) / 1.95) ** 2))
    skin = tone * (1.0 + (center * ramp((edge - r + 12) / 16))[:, :, None])
    ix = w > 0
    plate[ix] = np.rint((raw[ix] + w[ix, None] * (skin[ix] - source[ix])).clip(0, 255)).astype("u1")
    clean[old] = plate[old]
    assert np.array_equal(plate[~allow], raw[~allow])
    return dict(
        mask=int(ix.sum()),
        changed=int(np.any(plate != raw, axis=2).sum()),
        roughness=rough,
        vermilion=int(np.any(plate[lip] != raw[lip], axis=1).sum()),
    )
