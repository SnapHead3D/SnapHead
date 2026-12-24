from pathlib import Path
import numpy as np
from core.gain import agent as prior
from core.gain.field import atlas, skin, names, cn
from core.noserig.common import read, write, check, sha, unbox, sign
from . import vector, propose, stable
from .photos import feature, observe
from .geometry import geometry, protect, metrics
from .extra import out

scope = "Static head without hair or accessories."


def version():
    return dict(
        parts=propose.versions(),
        tool=sha(Path(__file__)),
        primary=sha(out / "choice.json"),
        stable=sha(stable.root / "choice.json"),
        stable_model=sha(stable.root / "consistent.json"),
        weights=sha(out / "learn/seal.json"),
    )


def options(z):
    (methods, y, a, b, c) = vector.candidates(z, propose.config())
    (v, g, d) = stable.trial(z, stable.all_fields(z), stable.choice())
    choice = {
        k: geometry(z, methods[k])
        for k in ["prior", "positive", "signed", "direction", "turn"]
    }
    choice["stable"] = geometry(z, d)
    choice["full"] = skin(z)
    choice["zero"] = skin(z, 0.0)
    return (choice, vector.axis(z, y), a, b, c)


def proposal(z, values=None):
    z = dict(z)
    (choice, axes, a, b, c) = options(z)
    fields = values or ["direction"] * 8
    check(
        len(fields) == 8 and all((x in choice for x in fields)), "invalid region choice"
    )
    requested = (
        choice[fields[0]]
        if len(set(fields)) == 1
        else np.einsum("vi,ivc->vc", atlas()[5], np.stack([choice[n] for n in fields]))
    )
    (applied, guard) = protect(z, requested)
    result = metrics(z, applied)
    (_, F, C, n, area, W, group, tr, te, face) = atlas()
    zones = []
    for i, key in enumerate(names):
        mask = face & (group == i)
        seen = float(np.average(z["visible"].all(0)[mask], weights=area[mask]))
        reason = []
        if seen < 0.5:
            reason.append("Less than half of this region is visible.")
        zones.append(
            dict(
                region=key,
                label=cn[i],
                visible=seen,
                selected=fields[i],
                prior_gain=float(a[i]),
                signed_gain=float(c[i]),
                estimated_projection=axes[i]["factor"],
                actual_projection=float(result[i, 0]),
                off_axis_mm=float(result[i, 1]),
                review=reason,
            )
        )
    return (
        dict(
            scope=scope,
            decision="preview",
            automatic_reverse=False,
            checks=guard,
            regions=zones,
            warning="Check lip contact and partially hidden areas in the preview.",
        ),
        dict(
            applied=applied,
            requested=requested,
            original=skin(z),
            faces=F,
        ),
    )


def issue(folder, z, source, fields=None):
    (report, geo) = proposal(z, fields)
    f = folder / "geometry.npz"
    np.savez_compressed(f, **geo)
    rec = sign(
        dict(
            source=source,
            program=version(),
            input=sha(folder / "signals.npz"),
            sha=sha(f),
            advice=report,
        )
    )
    write(folder / "decision.json", rec)
    return dict(id=rec["id"], **report)


def build(photo, path):
    path.mkdir(parents=True, exist_ok=False)
    parent = path / "gain"
    prior.build(photo, parent)
    prior.verify(parent)
    img = parent / "source.png"
    (z, h) = observe.observe(img, parent / "donors/photo")
    b = read(parent / "bfm/photo.json")
    check(b["image"] == h["photo"] and b["crop"] == h["glr"], "wrong sensor")
    f = feature(z, img, b["bfm"])
    z = dict(
        **f, identity=z["identity"], expression=z["expression"], visible=z["visible"]
    )
    np.savez_compressed(path / "signals.npz", **z)
    return issue(path, z, dict(rgb=sha(img), parent=sha(parent / "decision.json")))


def verify(path):
    rec = unbox(read(path / "decision.json"))
    check(
        rec["program"] == version()
        and rec["input"] == sha(path / "signals.npz")
        and (rec["sha"] == sha(path / "geometry.npz")),
        "changed model, signals or geometry",
    )
    if "parent" in rec["source"]:
        parent = path / "gain"
        prior.verify(parent)
        check(
            rec["source"]["parent"] == sha(parent / "decision.json")
            and rec["source"]["rgb"] == sha(parent / "source.png"),
            "parent",
        )
    with np.load(path / "signals.npz") as f:
        z = dict(f)
    fields = [r["selected"] for r in rec["advice"]["regions"]]
    (advice, geo) = proposal(dict(z), fields)
    with np.load(path / "geometry.npz") as final:
        for k, v in geo.items():
            if k == "faces":
                np.testing.assert_array_equal(v, final[k])
            else:
                np.testing.assert_allclose(v, final[k], atol=1e-06, rtol=1e-08)
    check(not advice["checks"]["new"], "new contact")
    return (rec, z, fields)


def change(src, dst, edits):
    (rec, z, fields) = verify(src)
    for value in edits:
        (region, mode) = value.split("=", 1)
        check(
            region in names
            and mode
            in [
                "prior",
                "positive",
                "signed",
                "direction",
                "turn",
                "stable",
                "full",
                "zero",
            ],
            "unsupported setting",
        )
        fields[names.index(region)] = mode
    dst.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(dst / "signals.npz", **z)
    return issue(dst, z, dict(rgb=rec["source"]["rgb"], previous=rec["id"]), fields)
