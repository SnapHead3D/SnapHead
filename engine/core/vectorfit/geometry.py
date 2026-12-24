import numpy as np
from scipy.optimize import lsq_linear
from core.gain.field import atlas, skin
from core.gain.policy import projector
from core.gain.decision import transported, collisions
from core.noserig.guard import raw, safe, drift


def encode(d):
    (_, F, _, n, _, _, _, tr, _, _) = atlas()
    a = d[F[tr]].mean(1)
    return projector()(np.einsum("ij,ij->i", a, n[tr]))


def decode(residual, t):
    return t["B"] @ (t["L"] @ residual).reshape(-1, 3)


def scaled(z, g):
    return (atlas()[5] @ np.asarray(g))[:, None] * z["identity"]


def orientation(d, goal):
    J = d["J"]
    H = J.T @ J
    b = J.T @ goal
    reg = 0.012
    R = np.linalg.cholesky(H + reg * np.eye(8)).T
    rhs = np.linalg.solve(R.T, b + reg * 0.6)

    def bound(lo, hi):
        return lsq_linear(R, rhs, bounds=(lo, hi), method="bvls").x.clip(lo, hi)

    return (bound(0, 1.65), bound(-1.0, 1.65))


def quotient(z, delta):
    J = z["J"]
    x = np.linalg.lstsq(J, encode(delta), rcond=1e-06)[0]
    return (delta - scaled(z, x), x)


def geometry(z, offset):
    return skin(z, 0) + offset


def protect(z, proposal):
    (base, ref, Q, pre, an) = baseline(z)
    F = atlas()[1]
    delta = proposal - base
    smooth = None
    for alpha, mode in [(1.0, "direct")] + [
        (r, "transport") for r in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)
    ]:
        if mode == "transport" and smooth is None:
            smooth = transported(base, delta)
        change = alpha * (delta if mode == "direct" else smooth)
        v = base + change
        q = drift(ref, raw(v))
        if not safe(q):
            continue
        (a, b, c) = v[F].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        q["folds"] = int(np.sum((n * an).sum(1) <= 0))
        q["area_ratio"] = float(
            np.min(np.linalg.norm(n, axis=1) / np.linalg.norm(an, axis=1).clip(1e-10))
        )
        if q["folds"] or q["area_ratio"] <= 0.5:
            continue
        if all((not Q(base + t * change) - pre for t in (1.0, 0.5))):
            return (v, dict(scale=alpha, mode=mode, existing=len(pre), new=0, **q))
    raise ValueError("unsafe parent")


def baseline(z):
    if "_base" not in z:
        F = atlas()[1]
        v = skin(z)
        q = collisions()
        (a, b, c) = v[F].transpose(1, 0, 2)
        z["_base"] = (v, raw(v), q, q(v), np.cross(b - a, c - a))
    return z["_base"]


def metrics(z, v):
    (X, F, C, n, area, W, g, tr, te, m) = atlas()
    u = z["identity"][F].mean(1)
    d = (v - skin(z, 0))[F].mean(1)
    items = []
    for j in range(8):
        use = m & (g == j)
        w = area[use]
        w = w / w.sum()

        def dot(a, b):
            return float(np.sum((a[use] * b[use]).sum(1) * w))

        old = dot(u, u)
        new = dot(d, d)
        cross = dot(u, d)
        items.append(
            [
                cross / max(old, 1e-09),
                np.sqrt(max(0.0, new - cross * cross / max(old, 1e-09))),
                np.sqrt(new),
            ]
        )
    return np.array(items)
