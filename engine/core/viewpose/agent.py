from pathlib import Path
import os
import sys
import subprocess
import numpy as np
from PIL import Image, ImageOps
from contextlib import redirect_stdout
from . import core, run
from .core import check, read, sha, chart
from core.noserig.common import write, sign, unbox

scope = "Static head without hair or accessories."


def agreement(z):
    votes = np.stack([z["mask_" + q] for q in ["adaptive", "raw", "confidence"]])
    return (votes.all(0), votes.any(0) & ~votes.all(0))


def report(r, z):
    (_, _, _, c, reg, _, face) = chart()
    (stable, mixed) = agreement(z)
    w = z["area"]

    def section(m):
        def ratio(b):
            return round(float(w[m & b].sum() / w[m].sum()), 5)

        return dict(
            seen=ratio(z["mask_adaptive"]),
            agreement=ratio(stable),
            uncertain=ratio(mixed),
        )

    x = c[:, 0]
    zones = {
        k: section(m & face)
        for (k, m) in {
            **reg,
            "nose_negative_x": reg["nose"] & (x < 0),
            "nose_positive_x": reg["nose"] & (x >= 0),
        }.items()
    }
    cams = r["cameras"]
    return dict(
        image=r["rgb"],
        scope=scope,
        method="ICT Light / GMR + GLR",
        yaw_deg=cams["adaptive"]["yaw"],
        range_deg=[
            min((a["yaw"] for a in cams.values())),
            max((a["yaw"] for a in cams.values())),
        ],
        zones=zones,
        camera=cams["adaptive"]["projection"],
        focal_scale=r["info"]["factor"],
    )


def prepare(photo, dest):
    check(photo.is_file(), "missing photo")
    dest.mkdir(parents=True, exist_ok=False)
    with Image.open(photo) as f:
        im = ImageOps.exif_transpose(f).convert("RGB")
        im.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        im.save(dest / "source.png")
    folder = Path("resources/gnm").resolve()
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        LD_LIBRARY_PATH=str(Path("predict/lib").resolve())
        if sys.platform == "linux"
        else "",
    )
    (dest / "photos/photo").mkdir(parents=True)
    (dest / "donors").mkdir()
    src = dest / "source.png"
    write(dest / "photos/photo/input.json", dict(path=str(src), sha=sha(src)))
    with (dest / "infer.log").open("w") as log:
        subprocess.run(
            [
                str(Path("predict/bin/python3.12").resolve()),
                "-X",
                "utf8",
                "-IB",
                "predict.py",
                str(dest),
            ],
            env=env,
            stdout=log,
            stderr=log,
            check=True,
            timeout=600,
        )
    donor = dest / "donors/photo"
    check(
        (donor / "raw.json").is_file(),
        "GMR/GLR failed, see infer.log or donors/photo/error.json",
    )
    with redirect_stdout(sys.stderr):
        (r, z) = run.build(src, donor)
    (stable, mixed) = agreement(z)
    mesh = dest / "surface.npz"
    np.savez_compressed(
        mesh,
        **z,
        faces=chart()[1],
        stable=stable,
        ambiguous=mixed,
    )
    info = report(r, z)
    write(
        dest / "review.json",
        sign(
            dict(
                source=sha(photo),
                array=sha(mesh),
                binding=r,
                advice=info,
                agent=sha(Path(__file__)),
            )
        ),
    )
    return info


def verify(dest):
    h = unbox(read(dest / "review.json"))
    r = h["binding"]
    check(
        h["agent"] == sha(Path(__file__))
        and sha(dest / "surface.npz") == h["array"]
        and (sha(dest / "source.png") == r["rgb"])
        and (sha(Path(core.__file__)) == r["method"])
        and (sha(Path(run.__file__)) == r["adapter"]),
        "artifact changed",
    )
    core.donor(dest / "source.png", dest / "donors/photo")
    check(
        sha(dest / "donors/photo/raw.npz") == r["donor"]
        and sha(dest / "donors/photo/tensors.npz") == r["glr"],
        "parent changed",
    )
    z = dict(np.load(dest / "surface.npz"))
    np.testing.assert_array_equal(z["faces"], chart()[1])
    check(report(r, z) == h["advice"], "report changed")
    return h["advice"]
