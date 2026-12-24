from pathlib import Path
import subprocess
import numpy as np
from core.viewpose import agent as parent
from core.noserig.common import read, write, sign, unbox, sha, check
from . import decision
from .decision import certify
from .field import atlas, skin
from .observe import observe
from .policy import sense, load_model, regional_strength


def save(job, z, model_id, g, active, guard, proof):
    (X, F) = atlas()[:2]
    np.savez_compressed(
        job / "edit.npz",
        base=X,
        faces=F,
        original=skin(z),
        requested=skin(z, g),
        applied=active,
        identity=z["identity"],
        expression=z["expression"],
        region_weights=atlas()[5],
        gains=g,
        visible=z["visible"],
    )
    row = sign(
        dict(
            source=proof,
            model=model_id,
            program=sha(Path(__file__)),
            operator=sha(Path(decision.__file__)),
            sha=sha(job / "edit.npz"),
            guard=guard,
        )
    )
    write(job / "decision.json", row)
    return row["id"]


def build(src, job):
    parent.prepare(src, job)
    with (job / "bfm.log").open("w") as log:
        subprocess.run(
            [
                str(Path("cpu/bin/python3.10").resolve()),
                "-X",
                "utf8",
                "-IB",
                "mobile.py",
                str(job),
            ],
            check=True,
            stdout=log,
            stderr=log,
            timeout=300,
        )
    parent.verify(job)
    (z, b) = observe(job / "source.png", job / "donors/photo")
    a = read(job / "bfm/photo.json")
    check(a["image"] == b["photo"] and a["crop"] == b["glr"], "crossed feature")
    model, meta = load_model()
    g = regional_strength(sense(z, a["bfm"]), model)
    active, guard = certify(z, g)
    return save(
        job,
        z,
        meta["id"],
        g,
        active,
        guard,
        dict(
            rgb=b["photo"],
            pose=sha(job / "review.json"),
            aux=sha(job / "bfm/photo.json"),
        ),
    )


def verify(job):
    row = unbox(read(job / "decision.json"))
    check(
        row["program"] == sha(Path(__file__))
        and row["operator"] == sha(Path(decision.__file__))
        and (row["model"] == load_model()[1]["id"])
        and (sha(job / "edit.npz") == row["sha"]),
        "edited asset or model changed",
    )
    proof = row["source"]
    if "pose" in proof:
        parent.verify(job)
        check(
            proof["rgb"] == sha(job / "source.png")
            and proof["pose"] == sha(job / "review.json")
            and (proof["aux"] == sha(job / "bfm/photo.json")),
            "parent mismatch",
        )
    with np.load(job / "edit.npz") as x:
        z = dict(x)
    np.testing.assert_array_equal(z["faces"], atlas()[1])
    np.testing.assert_allclose(z["region_weights"], atlas()[5], atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(z["original"], skin(z), atol=1e-08)
    np.testing.assert_allclose(z["requested"], skin(z, z["gains"]), atol=1e-08)
    (v, guard) = certify(z, z["gains"])
    np.testing.assert_allclose(z["applied"], v, atol=1e-07)
    check(guard == row["guard"] and guard["new"] == 0, "contact")
    return (row, z)
