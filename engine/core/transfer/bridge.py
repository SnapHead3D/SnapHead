from functools import lru_cache
import numpy as np
import igl
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from core.reference.register import similarity, apply
from core.morphology.field import template, model
from core.optics.orbit import ramp
from .capture import gnm, anchors, metadata, read, out, sha


def zones(xyz):
    (x, y, z) = xyz.T
    x = np.abs(x)

    def oval(a, b, w, h):
        return np.exp(-0.5 * (((x - a) / w) ** 2 + ((y - b) / h) ** 2))

    scores = np.array(
        [
            oval(32, 36, 16, 13),
            oval(0, 5, 13, 19),
            oval(0, -35, 21, 13),
            oval(44, -4, 17, 21),
        ]
    ).T
    mask = (
        ramp((z - 49) / 28)
        * ramp((y + 72) / 20)
        * ramp((77 - y) / 19)
        * ramp((75 - x) / 21)
    )
    return mask[:, None] * scores / np.maximum(0.43, scores.sum(1, keepdims=True))


def surface(v, f, x):
    return igl.point_mesh_squared_distance(
        np.ascontiguousarray(x, float),
        np.ascontiguousarray(v, float),
        np.ascontiguousarray(f, np.int64),
    )


def bary(p, tri):
    (a, b, c) = tri.transpose(1, 0, 2)
    A = np.stack([b - a, c - a], 2)
    uv = np.linalg.pinv(A) @ (p - a)[:, :, None]
    uv = uv[:, :, 0]
    w = np.c_[1 - uv.sum(1), uv].clip(0, 1)
    return w / w.sum(1)[:, None]


@lru_cache(None)
def core():
    z = np.load(gnm)
    marks68 = np.loadtxt(anchors)
    ids = marks68[:, ::2].astype(int)
    w = marks68[:, 1::2]
    w /= w.sum(1)[:, None]
    skin = z["vertex_groups"][list(z["vertex_group_names"]).index("skin_exterior")] > 0
    f = z["triangles"]
    f = f[skin[f].all(1)]
    mean = z["template_vertex_positions"].astype(float) * 1000
    B = z["vertex_identity_basis"].reshape(253, -1)
    indices = read(metadata)["signatures"][0]["tasks"][0]["landmarks"][
        "landmark_indices"
    ]
    return (mean, f, ids, w, B, np.array(indices))


def marks(v):
    (_, _, ids, w, _, _) = core()
    return (v[ids] * w[:, :, None]).sum(1)


KEY = np.r_[8, 27, 28, 29, 30, 31, 33, 35, 36, 39, 42, 45, 48, 54, 51, 57]


def align(v, rest):
    return apply(v, similarity(marks(v)[KEY], rest[model().L[KEY]]))


@lru_cache(None)
def weights():
    (X, F, N, _, P, mirror, _) = template()
    m = model()
    edge = np.unique(m.T[(m.owner >= 9230) & (m.owner < 14034)])
    fixed = np.unique(np.r_[edge, m.L[36:]])
    dist = cKDTree(m.V[fixed]).query(X)[0]
    eye = cKDTree(X[m.L[36:48]]).query(X)[0]
    lip = cKDTree(X[m.L[48:]]).query(X)[0]
    mask = ramp((dist - 2) / 9) * ramp((eye - 4) / 8) * ramp((lip - 3) / 8)
    Z = zones(X)
    L = sparse.eye(len(X)) - P
    solver = splu((sparse.eye(len(X)) + 5 * (L.T @ L) + 0.7 * L).tocsc())
    data = np.load(out / "map.npz")
    assert sha(out / "map.npz") == read(out / "map.json")["map"]
    return (Z, mask, solver, data["tri"], data["w"], data["dist"])


def neutral(code):
    (G, _, _, _, B, _) = core()
    return G + (code.astype("f") @ B).reshape(-1, 3).astype(float) * 1000


def channels(rest, code, glr):
    (X, F, N, _, P, mirror, _) = template()
    (Z, mask, solver, tri, w, dist) = weights()
    (G, gf, _, _, _, idx) = core()
    donor = align(neutral(code), rest)
    baseline = align(G, rest)
    ref = apply(X, similarity(X[model().L[KEY]], rest[model().L[KEY]]))

    def sampled(v):
        return (v[tri] * w[:, :, None]).sum(1)

    delta = sampled(donor - baseline)
    (_, _, q) = surface(donor, gf, rest)
    axes = dict(
        personal=delta,
        replace=delta - (rest - ref),
        project=q - rest,
        matched=sampled(donor) - rest,
    )
    basis = zones(align(G, X)[idx])
    a = np.clip(glr / np.maximum(1e-12, np.quantile(glr, 0.75)), 0, 1)
    evidence = basis.T @ a / np.maximum(1e-09, basis.sum(0))
    values = {}
    for method, field in axes.items():
        signed = (field * N).sum(1)
        limited = 4.5 * np.tanh(signed / 4.5)
        limited = (limited + limited[mirror]) * 0.5
        values[method] = solver.solve(limited)
    info = dict(coverage=evidence.tolist(), rms=float(np.sqrt(np.mean(code**2))))
    return (values, info)


def displacements(signals, choice, levels):
    (X, F, N, _, P, *_) = template()
    (Z, mask, solver, tri, w, dist) = weights()
    values = np.stack([signals[key] for key in choice], 1)
    a = values * Z * np.array(levels)[None, :]
    smooth = solver.solve(a)
    response = mask[:, None] * smooth
    response[Z.sum(1) == 0] = 0
    return response.T[:, :, None] * N[None, :, :]
