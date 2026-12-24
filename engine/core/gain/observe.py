import numpy as np
from PIL import Image
from core.viewpose.core import donor, template, pose_set, view, matrix
from core.noserig.common import sha, check


def observe(img, job):
    (raw, t, r) = donor(img, job)
    rms = float(np.sqrt(np.mean(raw["identity"] ** 2)))
    ratio = min(1.0, 1.5 / max(rms, 1e-08))
    check(abs(ratio - r["ratio"]) < 1e-06, "unexpected upstream cap")
    z = template(raw, t)
    skin = z["skin"]
    direct = job / "direct.npz"
    check(sha(direct) == r["direct"], "direct")
    if ratio < 1:
        with np.load(direct) as data:
            np.testing.assert_allclose(
                raw["identity"] * ratio, data["identity"], atol=2e-06
            )
            official = template(dict(data), t)["rest"]
    else:
        official = z["rest"]
    with Image.open(img) as f:
        size = f.size[::-1]
    (poses, meta, _, mask) = pose_set(skin, raw, t, z["donor"], size)
    xyz = z["rest"] - z["base"]
    expr = skin - z["rest"]
    cams = ["adaptive", "confidence", "raw"]
    data = dict(
        identity=xyz,
        expression=expr,
        official=official - z["base"],
        gmr=raw["identity"],
        coeff=z["coeff"],
        rms=np.array(rms),
        ratio=np.array(ratio),
        glr=t["points"],
        weights=t["weights"] * mask,
        visible=np.array([view(skin, poses[n], size)[0] for n in cams]),
        P=np.stack([matrix(poses[n]) for n in cams]),
        rawexpr=raw["expression"],
        angles=np.array(
            [np.degrees(np.arcsin(poses[n][0][0, 2].clip(-1, 1))) for n in cams]
        ),
        box=t["box"],
        focal=np.array(meta["factor"]),
    )
    check(all((np.isfinite(v).all() for v in data.values())), "nonfinite sensor")
    return (
        data,
        dict(photo=r["input"], raw=r["raw"], glr=r["tensors"], direct=r["direct"]),
    )
