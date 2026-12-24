import cv2
import numpy as np
from headio.common import check


def lab(rgb):
    return cv2.cvtColor(
        np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255, cv2.COLOR_RGB2LAB
    ).reshape(-1, 3)


def median(x):
    return np.median(x, axis=0)


def bands(texture, mask):
    blur = cv2.resize(texture, (256, 256), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(blur, (11, 11), 2.5)
    cov = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
    for name, rgb, m, cols in [
        ("left", blur, cov, range(93, 151)),
        ("right", blur[:, ::-1], cov[:, ::-1], range(93, 151)),
        ("forehead", blur.transpose(1, 0, 2), cov.T, range(105, 151)),
        ("jaw", blur[::-1].transpose(1, 0, 2), cov[::-1].T, range(105, 151)),
    ]:
        rows = np.array(list(cols))
        x = np.argmax(m[rows, :121] == 255, axis=1)
        keep = (x > 24) & (x < 108) & (m[rows, x + 8] == 255) & (m[rows, x - 22] == 60)
        (r, x) = (rows[keep], x[keep])
        if len(r) < 16:
            continue
        yield (name, rgb[r, x + 8], rgb[r, x - 22])


def detail(texture, mask):
    grey = cv2.cvtColor(texture, cv2.COLOR_RGB2GRAY).astype("f")
    energy = np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 1.8))
    n = len(mask)
    (y, x) = np.ogrid[:n, :n]
    region = (
        (abs(x / n - 0.5) > 0.135)
        & (abs(x / n - 0.5) < 0.355)
        & (y / n > 0.36)
        & (y / n < 0.56)
    )
    levels = []
    for code in (255, 60):
        supported = cv2.erode(
            (mask == code).astype("uint8"), np.ones((15, 15), "uint8")
        )
        values = energy[region & (supported != 0)]
        levels.append(round(float(np.mean(values)), 3) if values.size > 500 else None)
    (sampled, fill) = levels
    return dict(
        sampled=sampled,
        fill=fill,
        weak=sampled is not None
        and fill is not None
        and (sampled >= 0.75)
        and (fill < 0.25 * sampled),
    )


def measure(texture, mask, neck):
    regions = {}
    for region, inner, outer in bands(texture, mask):
        (a, b) = (lab(inner), lab(outer))
        regions[region] = dict(
            pairs=len(inner),
            delta=round(float(np.median(np.linalg.norm(a - b, axis=1))), 2),
            lighter=round(float(np.median(b[:, 0] - a[:, 0])), 2),
            sampled=np.rint(median(inner)).astype(int).tolist(),
            fill=np.rint(median(outer)).astype(int).tolist(),
        )
    valid = len(regions) >= 3 and bool(set(regions) & {"left", "right"})
    score = (
        round(float(np.median([v["delta"] for v in regions.values()])), 2)
        if valid
        else None
    )
    cheek = [v["sampled"] for (k, v) in regions.items() if k in ("left", "right")]
    neck_gap = (
        round(float(np.linalg.norm(lab(median(cheek)) - lab(neck))), 2)
        if len(cheek) == 2
        else None
    )
    worst = max((v["delta"] for v in regions.values()), default=0)
    return dict(
        regions=regions,
        median_delta=score,
        neck=neck.tolist(),
        cheek_neck_delta=neck_gap,
        detail=detail(texture, mask),
        flag="unknown"
        if not valid
        else "high"
        if score >= 12 or worst >= 18 or (neck_gap or 0) >= 15
        else "inspect"
        if score >= 6 or worst >= 10 or (neck_gap or 0) >= 10
        else "low",
    )
