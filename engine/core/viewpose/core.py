from functools import lru_cache
import numpy as np
from scipy.optimize import lsq_linear, least_squares
import cv2
from core.noserig.common import sha, check, read
from core.reference.register import apply, similarity, normals
from draw import raster
from core.transfer import bridge
from core.gtlab.protocol import chart
from core.foresee.projection import correspondence, project
from core.gnm_compare.geometry import weights


def donor(path, job):
    r = read(job / "raw.json")
    check(
        sha(path) == r["input"]
        and sha(job / "raw.npz") == r["raw"]
        and (sha(job / "tensors.npz") == r["tensors"]),
        "photo or GMR/GLR mismatch",
    )
    raw = dict(np.load(job / "raw.npz"))
    t = dict(np.load(job / "tensors.npz"))
    return (raw, t, r)


@lru_cache(None)
def common():
    (X, F, N, C, reg, blocks, face) = chart()
    m = bridge.model()
    (G, gf, _, _, _, idx) = bridge.core()
    (zones, guard, solver, tri, w, dist) = bridge.weights()

    def sample(v):
        return (v[tri] * w[:, :, None]).sum(1)

    B = m.B[:, : len(X)].astype(float)
    base = bridge.align(G, X)
    area = np.bincount(
        F[face].ravel(), np.repeat(weights(X, F)[face] / 3, 3), minlength=len(X)
    )
    good = (area > 0) & (dist < 3.5) & (np.abs(X[:, 0]) < 62)
    good &= (X[:, 1] > -75) & (X[:, 1] < 79)
    return (X, B, sample, base, area, good)


def template(raw, t):
    (X, B, sample, base, area, good) = common()
    neu = bridge.align(bridge.neutral(raw["identity"]), X)
    G = raw["canonical"].astype(float) * 1000
    stable = np.unique(bridge.core()[1])
    (x, y, z) = base[stable].T
    keep = stable[(abs(x) < 60) & (y > 15) & (y < 80) & (z > 65)]
    T = similarity(G[keep], neu[keep])
    posed = apply(G, T)
    target = sample(neu - base)
    expression = sample(posed - neu)

    def solve(y, b, lam, lo, hi):
        n = len(b)
        W = np.sqrt(area[good] / area[good].sum())[:, None]
        A = (b[:, good] * W).reshape(n, -1).T
        H = A.T @ A + np.eye(n) * lam**2
        R = np.linalg.cholesky(H).T
        rhs = np.linalg.solve(R.T, A.T @ (y[good] * W).ravel())
        return lsq_linear(R, rhs, bounds=(lo, hi), method="bvls").x

    identity = solve(target, B[:100], 0.14, -3.25, 3.25)
    expr = solve(expression, B[100:], 0.28, 0.0, 1.0)
    rest = X + (identity @ B[:100].reshape(100, -1)).reshape(-1, 3)
    actor = rest + (expr @ B[100:].reshape(53, -1)).reshape(-1, 3)
    (sig, _) = bridge.channels(X, raw["identity"], t["weights"] * t["valid"])
    legacy = X + bridge.displacements(sig, ["personal"] * 4, [1.0] * 4).sum(0)
    (signed, _) = bridge.channels(rest, raw["identity"], t["weights"] * t["valid"])
    extra = bridge.displacements(signed, ["replace"] * 4, [0.42, 0.65, 0.4, 0.48]).sum(
        0
    )
    return dict(
        base=X,
        legacy=legacy,
        neutral=rest,
        actor=actor,
        skin=actor + extra,
        rest=rest + extra,
        coeff=np.r_[identity, expr],
        donor=posed,
    )


def matrix(cam):
    (R, t, f, c) = cam
    return np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]]) @ np.c_[R, t]


def view(v, cam, pix):
    F = chart()[1]
    (R, t, f, c) = cam
    xyz = v @ R.T + t
    xy = project(v, cam)
    (h, w) = pix
    z = raster(np.c_[xy, 1000000.0 / xyz[:, 2]], F, (h, w), both=True)[1]
    tri = xyz[F]
    n = normals(tri)
    mid = tri.mean(1)
    cos = -np.sum(mid * n, axis=1) / np.linalg.norm(mid, axis=1)

    def gaps(y, x):
        px = y.round().astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        depth = 1000000.0 / z[px[:, 1].clip(0, h - 1), px[:, 0].clip(0, w - 1)].clip(
            1e-08
        )
        return np.where(ok & (depth < 100000.0), x[:, 2] - depth, 100000.0)

    delta = gaps(project(v[F].mean(1), cam), mid)
    return ((cos > 0.06) & (abs(delta) < 2.0), cos, z)


@lru_cache(None)
def topology():
    (ids, h, zones) = correspondence()
    mask = zones.sum(1) > 0
    (_, _, _, _, _, idx) = bridge.core()
    F = chart()[1]
    from scipy.spatial import cKDTree

    tri = cKDTree(chart()[0][F].mean(1)).query(
        (chart()[0][ids] * h[:, :, None]).sum(1)
    )[1]
    C = chart()[0][F[tri]].mean(1)
    (x, y, z) = C.T
    test = (np.floor(x / 13) * 3 + np.floor(y / 12)) % 5 == 2
    nose = (abs(x) < 22) & (y > -13) & (y < 46)
    return (ids, h, mask, idx, tri, test, nose)


def pose_set(v, raw, t, g, pix):
    (ids, h, mask, idx, tri, test, nose) = topology()
    X = (v[ids] * h[:, :, None]).sum(1)
    A = similarity(g[idx[mask]], raw["world"][idx[mask]].astype(float) * 1000)
    scale = np.cbrt(np.linalg.det(A[:3, :3]))
    K = raw["K"].astype(float)
    direct = (A[:3, :3] / scale, A[:3, 3] / scale, K[0, 0], K[:2, 2])
    pts = t["points"].astype(float)
    weight = t["weights"].astype(float) * t["valid"]
    good = mask & (weight > 0) & np.isfinite(pts).all(1)
    train = good & ~test
    check(train.sum() > 45, "insufficient GLR points")
    w = (weight / np.quantile(weight[train], 0.75)).clip(0.04, 2) ** 2

    def refine(cam, active, ww, factor=1.0):
        match = np.flatnonzero(active)
        check(len(match) > 20, "too few visible points")
        (R, t0, f, c) = cam
        xyz = X[match]
        p = np.r_[
            cv2.Rodrigues(R)[0].ravel(),
            t0 + np.array([0.0, 0.0, (factor - 1.0) * (R @ xyz.mean(0) + t0)[2]]),
        ]

        def pose(a):
            return (cv2.Rodrigues(a[:3])[0], a[3:], f * factor, c)

        def loss(a):
            return (
                (project(xyz, pose(a)) - pts[match]) * np.sqrt(ww[match, None])
            ).ravel()

        fit = least_squares(loss, p, loss="soft_l1", f_scale=3.0, max_nfev=40)
        return pose(fit.x)

    def vis(cam):
        (active, cos, _) = view(v, cam, pix)
        return (active[tri], np.clip(cos[tri], 0.1, 1.0))

    initial = refine(direct, train, np.ones(len(X)))
    confidence = refine(direct, train, w)

    def solve(active, ratio):
        cam = refine(direct, active, w, ratio)
        for _ in range(2):
            (visible, angle) = vis(cam)
            cam = refine(cam, active & visible, w * np.sqrt(angle))
        return cam

    visible = solve(train, 1.0)
    nonose = solve(train & ~nose, 1.0)
    cand = []
    inner = train & ~nose
    calib = inner & ((np.floor(X[:, 1] / 8) + np.floor(X[:, 0] / 11)) % 4 == 0)
    fit = inner & ~calib
    for factor in (1.0, 1.7, 2.8, 4.6):
        try:
            cam = solve(fit, factor)
        except ValueError as exc:
            if str(exc) != "too few visible points":
                raise
            print("Insufficient support for focal proposal", factor, flush=True)
            continue
        errors = np.linalg.norm(project(X, cam) - pts, axis=1)
        score = np.average(
            np.minimum(30, errors[calib]), weights=w[calib]
        ) + 0.16 * abs(np.log(factor))
        cand.append((float(score), factor))
    check(bool(cand), "no supported focal proposal")
    factor = min(cand)[1]
    trial = solve(inner, factor)
    poses = dict(
        raw=direct,
        uniform=initial,
        confidence=confidence,
        visible=visible,
        nonose=nonose,
        adaptive=trial,
    )
    return (
        poses,
        dict(
            focal_votes=cand,
            factor=factor,
            hold=int((good & test).sum()),
            train=int(train.sum()),
        ),
        X,
        good,
    )
