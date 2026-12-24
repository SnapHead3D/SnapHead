from pathlib import Path
from functools import lru_cache
import numpy as np
from core.noserig.common import sha, unbox, read, check
from .extra import out
from .geometry import geometry, scaled, protect, decode
from .vector import state, weights
from .fit import standard, design

root = out / "stable"


@lru_cache(None)
def fitted():
    p = root / "consistent.npz"
    s = unbox(read(p.with_suffix(".json")))
    check(s["sha"] == sha(p) and s["method"] == sha(Path(__file__)), "model")
    with np.load(p) as a:
        return dict(a)


def all_fields(z):
    a = fitted()
    u = standard(design(z)[None], a["mu"], a["std"], "raw", 0.25)[0]
    (raw, base, _, s) = state(z)
    paired = u @ a["B"] + a["center"] + 0.45 * z["J"].sum(1)
    return (
        dict(paired=paired, raw=raw),
        dict(base=base, signed=s, low=np.full(8, 0.42), mid=np.full(8, 0.65)),
    )


def trial(z, inputs, tag):
    (y, g) = inputs
    (net, source, alpha) = tag.split("_")
    d = scaled(z, g[source])
    correction = decode(y[net] - z["J"] @ g[source], weights("geo0"))
    delta = d + float(alpha) * correction
    (v, guard) = protect(z, geometry(z, delta))
    return (v, guard, delta)


@lru_cache(None)
def choice():
    meta = unbox(read(root / "choice.json"))
    check(
        meta["method"] == sha(Path(__file__))
        and meta["weights"] == sha(root / "consistent.json"),
        "selection",
    )
    return meta["selected"]
