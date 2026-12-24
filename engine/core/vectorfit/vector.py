from functools import lru_cache
import numpy as np
from core.gain import policy as P
from core.gain.field import atlas
from core.noserig.common import sha, check, read, unbox
from .extra import out
from .geometry import decode, scaled, orientation, quotient
from .fit import predict


@lru_cache(None)
def weights(tag):
    h = unbox(read(out / "learn/seal.json"))
    p = out / f"learn/{tag}.npz"
    check(sha(p) == h["files"][p.name], "weight mismatch")
    with np.load(p) as v:
        return dict(v)


@lru_cache(None)
def strength_model():
    return P.load_model()[0]


def state(z):
    y = predict(z, weights("primary"))
    a = P.regional_strength(z, strength_model())
    (b, c) = orientation(z, y)
    return (y, a, b, c)


def shift(z, y, g, kernel):
    start = scaled(z, g)
    return (start, decode(y - z["J"] @ g, weights(f"geo{kernel}")))


def axis(z, y):
    group = atlas()[6][atlas()[7]]
    d = z["J"].sum(1)
    return [describe(d[group == i], y[group == i]) for i in range(8)]


def describe(d, y):
    dd = d @ d
    yy = y @ y
    dot = d @ y
    a = dot / max(dd, 1e-12)
    return dict(
        factor=float(a),
        cosine=float(dot / np.sqrt(max(dd * yy, 1e-16))),
        unexplained=float(
            np.sqrt(max(0.0, yy - dot * dot / max(dd, 1e-12)) / max(yy, 1e-12))
        ),
    )


def candidates(z, cfg):
    y, a, b, c = state(z)
    check(cfg["anchor"] == "signed", "Unknown model configuration")
    start, delta = shift(z, y, c, cfg["kernel"])
    v = start + cfg["amount"] * delta
    prior = scaled(z, a)
    extra, _ = quotient(z, v - prior)
    methods = dict(prior=prior, direction=v, positive=scaled(z, b),
                   signed=scaled(z, c), turn=prior + extra)
    return methods, y, a, b, c
