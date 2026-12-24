from pathlib import Path
from functools import lru_cache
import numpy as np
from core.noserig.common import read, sha, check, unbox
from .field import atlas, design, describe, K, solve
from . import field, observe
from .cohort import out


def versions():
    return {
        p.stem: sha(p)
        for p in [Path(__file__), Path(field.__file__), Path(observe.__file__)]
    }


@lru_cache(None)
def projector():
    (X, F, C, n, area, w, g, tr, te, face) = atlas()
    p = C[tr]
    p = p - p.mean(0)
    s = np.sqrt(area[tr] / area[tr].sum())
    T = np.c_[np.cross(p, n[tr]), n[tr], (p * n[tr]).sum(1)] * s[:, None]
    J = np.linalg.inv(T.T @ T + np.diag([1e-05] * 6 + [280.0]))

    def project(y):
        b = (s * y.T).T
        return b - T @ (J @ (T.T @ b))

    return project


def sense(z, bfm):
    f = describe(z, bfm)
    (X, F, C, n, area, w, g, tr, te, face) = atlas()
    D = design(z)[F[tr]].mean(1)
    E = z["expression"][F[tr]].mean(1)
    A = np.einsum("vci,vc->vi", D, n[tr])
    e = np.einsum("vc,vc->v", E, n[tr])
    f.update(J=projector()(A), E=projector()(e))
    return f


def array(d):
    return np.r_[
        d["global_"], d["regional"].ravel(), d["id"], d["bfm"], d["ict"], d["exp"]
    ]


dims = [9, K * 12, 253, 40, 100, 53]
mix = dict(
    raw=[0.04, 0.1, 0.7, 0, 0.16, 0],
    dense=[0.08, 0.33, 0.18, 0.12, 0.23, 0.06],
    cross=[0.04, 0.1, 0.18, 0.58, 0.08, 0.02],
    local=[0.1, 0.55, 0, 0, 0.31, 0.04],
    bfm=[0.05, 0.12, 0, 0.8, 0, 0.03],
    gnm=[0, 0, 1, 0, 0, 0],
)


def features(f, mu, sig, kind):
    w = np.repeat(np.sqrt(np.array(mix[kind]) / dims), dims)
    return np.clip((f - mu) / sig, -3, 3) * w


def target(d, model):
    x = features(array(d), model["mu"], model["sig"], str(model["kind"]))
    return (
        model["center"]
        + x @ model["coef"]
        + float(model["anchor"]) * (0.65 * d["J"].sum(1) + d["E"])
    )


def get_gain(d, y, ridge, prior=0.65):
    j = d["J"]
    a = j.T @ j
    b = j.T @ (y - d["E"])
    g = float(np.clip((b.sum() + 0.05 * prior) / (a.sum() + 0.05), 0, 1))
    q = solve(a + np.eye(K) * ridge, b + g * ridge)
    return q


def regional_strength(d, model):
    return get_gain(d, target(d, model), float(model["reg"]))


def load_model():
    meta = unbox(read(out / "weights.json"))
    f = out / "weights.npz"
    check(meta["policy"] == versions() and meta["sha"] == sha(f), "weights mismatch")
    with np.load(f) as h:
        return (dict(h), meta)
