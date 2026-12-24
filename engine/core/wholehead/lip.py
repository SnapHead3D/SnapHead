from functools import lru_cache
import numpy as np
from scipy import sparse as sp
import clarabel
from headio.common import check
from core.constrained.bounds import Query
from .atlas import head, look, draw


def unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def triangle_checks(a, b, f):
    def measure(p):
        (x, y, z) = p[f].transpose(1, 0, 2)
        return (
            np.cross(y - x, z - x),
            np.linalg.norm(np.stack([y - x, z - y, x - z]), axis=2),
        )

    (n, e) = measure(a)
    (m, h) = measure(b)
    return dict(
        minArea=float(
            (np.linalg.norm(m, axis=1) / np.linalg.norm(n, axis=1).clip(1e-12)).min()
        ),
        minCos=float((unit(n) * unit(m)).sum(1).min()),
        strain=float(abs(h / e.clip(1e-10) - 1).max()),
    )


def passes(q):
    return (
        q["minArea"] > 0.66
        and q["minCos"] > 0.94
        and (q["strain"] < 0.235)
        and (not q["added"])
    )


class Guard:
    def __init__(self, v, f, active):
        (self.v, self.f) = (v, f)
        self.Q = Query(v, f, active)
        if self.Q.func is None:
            raise ValueError("Need triangle collision module")
        self.pre = self.Q(v)

    def check(self, v):
        q = triangle_checks(self.v, v, self.f)
        hits = self.Q(v)
        q.update(existing=len(self.pre), added=len(hits - self.pre))
        return q


@lru_cache(None)
def edges():
    f = head.model().skin
    return np.unique(
        np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=2).reshape(-1, 2), 1), axis=0
    )


def tests(base, goal, f):
    scores = {}
    for k, transform in [
        ("glb", lambda v: (v * 0.001).astype("f").astype(float) * 1000),
        ("rounded", lambda v: np.rint(v * 100) / 100),
    ]:
        (a, b) = map(transform, (base, goal))
        moved = (a != b).any(1)
        if not moved.any():
            continue
        guard = Guard(a, f, moved)
        q = triangle_checks(a, b, f[moved[f].any(1)])
        q.update(
            existing=len(guard.pre),
            added=[
                len(guard.Q(a + (b - a) * t) - guard.pre)
                for t in [0.25, 0.5, 0.75, 1.0]
            ],
        )
        scores[k] = q
    return scores


def safe(scores):
    return all((passes({**q, "added": sum(q["added"])}) for q in scores.values()))


VIEWS = {
    "front": (0, 0, 0),
    "left": (-30, 0, 0),
    "right": (30, 0, 0),
    "up": (0, 12, 0),
    "down": (0, -12, 0),
    "shift": (0, 0, 0.5),
}


def render(v, f, g, center, yaw=0, pitch=0, offset=0):
    shape = (440, 760)
    p, R = look.posed(v, yaw, shape, 44, center)
    if pitch:
        t = np.deg2rad(pitch)
        R = R @ np.array(
            [[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]
        )
        p = (v - center) @ R * [10, -10, 10] + [380, 220, 0]
    p[:, :2] += offset
    _, teeth = draw.raster(p, f[g == 4], shape)
    _, other = draw.raster(p, f[g != 4], shape)
    mask = (teeth > other) & (teeth > -9.0e5)
    columns = mask.sum(0)
    return dict(
        px=int(mask.sum()),
        zones=[int(a.sum()) for a in np.split(columns, [250, 510])],
        max_column=int(columns.max()),
    )


def measure(v, f, g, center, full=True):
    m = v[head.model().L]
    return dict(
        views={
            name: render(v, f, g, center, *view)
            for name, view in list(VIEWS.items())[: 6 if full else 3]
        },
        gap=(m[[61, 62, 63], 1] - m[[67, 66, 65], 1]).tolist(),
    )


def counts(stats):
    return [stats["views"][k]["px"] for k in ("front", "left", "right")]


def rounded(v):
    return (v * 0.001).astype("<f4").astype(float) * 1000


@lru_cache(None)
def basis(name):
    m = head.model()
    b = m.B[list(m.names).index(name), :24591]
    return np.vstack([b, b[edges()].mean(1)])


def web(x):
    return np.rint(x * 100) / 100


def row(ids, coeff, n):
    return sp.csr_matrix(
        (coeff.ravel(), (np.arange(len(ids)).repeat(ids.shape[1]), ids.ravel())),
        shape=(len(ids), n),
    )


def rim(v, skin, center, extent):
    # Sample the actual silhouette along X, retaining barycentric addresses on the two rims.
    x, y, z = v.T
    d = basis("jawOpen")[:, 1]
    xs = np.arange(center[0] - extent, center[0] + extent, 0.23)
    e = np.unique(
        np.sort(np.vstack([skin[:, [0, 1]], skin[:, [1, 2]], skin[:, [2, 0]]]), 1),
        axis=0,
    )
    e = e[(z[e].min(1) > center[2] - 22) & (abs(y[e] - center[1]).max(1) < 6)]
    i, j = e.T
    out = []
    for side in [-1, 1]:
        k, edge = np.where((xs[:, None] >= x[e].min(1)) & (xs[:, None] < x[e].max(1)))
        a, b = i[edge], j[edge]
        t = (xs[k] - x[a]) / (x[b] - x[a])
        jaw = d[a] * (1 - t) + d[b] * t
        val = y[a] * (1 - t) + y[b] * t
        valid = (jaw + 15.2) * side < -0.45
        rank = np.lexsort((-side * val[valid], k[valid]))
        unique, idx = np.unique(k[valid][rank], return_index=True)
        r = np.where(valid)[0][rank[idx]]
        out.append((unique, row(np.c_[a[r], b[r]], np.c_[1 - t[r], t[r]], len(v))))
    _, a, b = np.intersect1d(out[0][0], out[1][0], return_indices=True)
    return out[0][1][a] - out[1][1][b]


def build(v, f, g):
    L = head.model().L
    center = v[L[[62, 66]]].mean(0)
    x, y, z = (v - center).T
    w = (v[L[64], 0] - v[L[60], 0]) * 0.5
    near = (abs(x) < w + 3) & (abs(y) < 9) & (z > -22)
    near[np.unique(f[g != 0])] = False
    near[L[48:60]] = False
    q = Query(v, f, near)
    fixed = set()
    for a in (rounded(v), web(v)):
        hits = q(a)
        if hits:
            fixed.update(f[np.array(list(hits)).ravel()].ravel().tolist())
    near[list(fixed)] = False
    t = f[(g == 0) & near[f].any(1)]
    r = rim(v, t, center, w * 0.99)
    gap = r @ v[:, 1]
    r = r[(gap > 0.012) & (gap < 3.2)]
    gap = r @ v[:, 1]
    check(len(gap) > 0, "no visible rim")
    # Linear in-plane gradients of an edit in the vertical coordinate alone.
    a, b, c = v[t].transpose(1, 0, 2)
    e, h = b - a, c - a
    u = e / np.linalg.norm(e, axis=1)[:, None]
    off = (h * u).sum(1)
    alt = np.linalg.norm(h - u * off[:, None], axis=1)
    near[np.unique(t[alt < 0.044])] = False
    live = np.flatnonzero(near)
    inv = 1 / np.linalg.norm(e, axis=1).clip(1e-6)
    gu = row(t, np.c_[-inv, inv, np.zeros_like(inv)], len(v))[:, live]
    gv = row(
        t,
        np.c_[off * inv - 1, -off * inv, np.ones_like(inv)] / alt.clip(1.0e-6)[:, None],
        len(v),
    )[:, live]
    wgt = alt / inv
    G = gu.T @ sp.diags(wgt) @ gu + gv.T @ sp.diags(wgt) @ gv
    eye = sp.eye(len(live), format="csr")
    weight = 1 / (1 + np.asarray(G.diagonal()))
    reg = G + 0.15 * G.T @ sp.diags(weight) @ G + eye * 0.015
    A = r[:, live]
    return near, live, reg, A, gap, gu, gv, eye


def optimize(H, b, M, rhs, trace):
    opts = clarabel.DefaultSettings()
    opts.max_threads = 1
    opts.verbose = False
    opts.max_iter = 80
    active = np.zeros(len(rhs), dtype=bool)
    for _ in range(25):
        w = M[active].tocsc()
        sol = clarabel.DefaultSolver(
            sp.triu(H, format="csc"),
            b,
            w,
            rhs[active],
            [clarabel.NonnegativeConeT(w.shape[0])],
            opts,
        ).solve()
        check(
            str(sol.status) in ("Solved", "AlmostSolved"), f"contact fit {sol.status}"
        )
        x = np.array(sol.x)
        new = (M @ x - rhs > 1e-6) & ~active
        if not new.any():
            trace.append(int(active.sum()))
            return x
        active |= new
    raise ValueError("active set did not converge")


def cuts(v, f, pairs, n):
    # Vertex-face and edge-edge intersections of two triangle projections onto XZ.
    # Vertical-only edits leave those barycentric weights fixed throughout interpolation.
    ids = f[np.array(sorted(pairs))].reshape(-1, 6)
    xz = v[:, [0, 2]]
    rows = []
    for swap in [0, 1]:
        p = np.roll(ids, swap * 3, axis=1)
        for i in range(3):
            a, b, c = p[:, 3:].T
            j = p[:, i]
            A = np.stack([xz[b] - xz[a], xz[c] - xz[a]], 2)
            ok = abs(np.linalg.det(A)) > 1e-10
            u, w = np.linalg.solve(A[ok], (xz[j] - xz[a])[ok, :, None])[..., 0].T
            z = np.c_[1 - u - w, u, w]
            valid = z.min(1) >= -1e-7
            rows.append(
                row(np.c_[j, a, b, c][ok][valid], np.c_[np.ones(len(u)), -z][valid], n)
            )
    for i in range(3):
        a, b = ids[:, i], ids[:, (i + 1) % 3]
        for j in range(3):
            c, d = ids[:, 3 + j], ids[:, 3 + (j + 1) % 3]
            A = np.stack([xz[b] - xz[a], xz[c] - xz[d]], 2)
            ok = abs(np.linalg.det(A)) > 1e-10
            u, w = np.linalg.solve(A[ok], (xz[c] - xz[a])[ok, :, None])[..., 0].T
            z = np.c_[1 - u, u, -1 + w, -w]
            valid = np.minimum.reduce([u, w, 1 - u, 1 - w]) >= -1e-7
            rows.append(row(np.c_[a, b, c, d][ok][valid], z[valid], n))
    a = sp.vstack(rows)
    gap = a @ v[:, 1]
    return sp.diags(-np.sign(gap)) @ a, np.maximum(abs(gap) - 0.014, 0)


def fit(v, f, g, target=0.004, slope=0.191, weight=25.0, pin=()):
    near, live, reg, A, gap, gu, gv, eye = build(v, f, g)
    # Preserve the parent ordering where the landmark pair has a positive projected gap.
    L = head.model().L
    D = row(L[[[61, 67], [62, 66], [63, 65]]], np.tile([1.0, -1.0], (3, 1)), len(v))
    base = D @ v[:, 1]
    H = reg + weight * A.T @ A
    b = weight * A.T @ (gap - target)
    G = sp.vstack(
        [np.cos(t) * gu + np.sin(t) * gv for t in np.arange(4) * np.pi / 4]
        + [eye * (slope / 1.5)]
    )
    M = sp.vstack([G, -G, -D[:, live]], format="csr")
    rhs = np.r_[np.full(2 * G.shape[0], slope), np.maximum(0, base - 0.016)]
    q = Query(v, f, near)
    pres = [q(t(v)) for t in [rounded, web]]
    trace = dict(active=[], contacts=[], pins=[])
    pinned = set(pin)
    seen = set()
    for step in range(12):
        if pinned:
            ids = np.flatnonzero(np.isin(live, list(pinned)))
            M = sp.vstack([M, eye[ids], -eye[ids]], format="csr")
            rhs = np.r_[rhs, np.zeros(2 * len(ids))]
            trace["pins"].append(len(ids))
            pinned.clear()
        d = optimize(H, b, M, rhs, trace["active"])
        child = v.copy()
        child[live, 1] += np.where(abs(d) > 1.0e-7, d, 0)
        bad = set()
        for t, pre in zip((rounded, web), pres):
            bad |= q(t(child)) - pre
        trace["contacts"].append(len(bad))
        if not bad:
            return child, trace
        if bad & seen:
            pinned.update(f[np.array(sorted(bad & seen)).ravel()].ravel().tolist())
        if bad - seen:
            mat, limits = cuts(v, f, bad - seen, len(v))
            M = sp.vstack([M, mat[:, live]], format="csr")
            rhs = np.r_[rhs, limits]
        seen |= bad
    raise ValueError("residual collisions")


ENCODINGS = {"glb": rounded, "rounded": web}


def assert_locked(v, u, f, g):
    check(np.array_equal(v[:, [0, 2]], u[:, [0, 2]]), "transverse change")
    keep = np.unique(np.r_[f[g != 0].ravel(), head.model().L[48:60]])
    check(np.array_equal(v[keep], u[keep]), "outer lip or internal part moved")
    check(np.isfinite(u).all() and np.max(abs(u - v)) <= 1.501, "unsafe range")


def audit(v, u, f, g):
    assert_locked(v, u, f, g)
    guards = tests(v, u, f)
    if not safe(guards) or len(guards) != 2:
        return False, guards
    for name, quantize in ENCODINGS.items():
        a, b = quantize(v), quantize(u)
        q = Query(a, f, np.any(a != b, 1))
        pre = q(a)
        extra = [len(q(a + (b - a) * t) - pre) for t in np.arange(1, 17) / 16]
        guards[name]["extra16"] = extra
        if pre or any(extra):
            return False, guards
    return True, guards


def no_harm(before, after):
    a, b = np.array(counts(before)), np.array(counts(after))
    return bool((b <= a).all() and b.sum() < a.sum())


def propose(v, f, g, ev):
    center = v[head.model().L[[62, 66]]].mean(0)
    base = {n: measure(t(v), f, g, center) for n, t in ENCODINGS.items()}
    info = dict(before=base, attempts=[], selected="parent", after=base)
    if ev["state"] != "close":
        return v, dict(info, status=ev["state"])
    if not any(counts(base["glb"])):
        return v, dict(info, status="no_teeth")
    for slope in [0.21, 0.17]:
        try:
            goal, log = fit(v, f, g, target=-0.05, slope=slope)
        except ValueError as exc:
            info["attempts"].append(dict(slope=slope, reason=str(exc)))
            continue
        for alpha in [1.0, 0.9, 0.75, 0.5]:
            u = v + (goal - v) * alpha
            ok, guards = audit(v, u, f, g)
            attempt = dict(slope=slope, alpha=alpha, trace=log, guards=guards)
            info["attempts"].append(attempt)
            if not ok:
                attempt["reason"] = "geometry"
                continue
            views = {n: measure(t(u), f, g, center) for n, t in ENCODINGS.items()}
            if not all(no_harm(base[n], views[n]) for n in ENCODINGS):
                attempt["reason"] = "no robust improvement"
                continue
            return u, dict(
                info,
                after=views,
                status="candidate",
                max_mm=float(abs(u - v).max()),
                moved=int((u != v).any(1).sum()),
            )
    return v, dict(info, status="rejected")
