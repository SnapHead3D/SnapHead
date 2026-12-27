import numpy as np, cv2, scipy.sparse as sp
from .grow import march, at, unit, blur, ramp, N

def morton(p):
    q = ((p - p.min(0)) / np.maximum(np.ptp(p, axis=0).max(), 1e-06) * 1023).astype(np.uint32)
    r = np.zeros(len(p), np.uint64)
    for b in range(10):
        r |= (q[:, 0] >> b & 1).astype(np.uint64) << np.uint64(2 * b) | (q[:, 1] >> b & 1).astype(np.uint64) << np.uint64(2 * b + 1)
    return np.argsort(r)

def gather(p, S, D, rng, clump, lock):
    from scipy.spatial import cKDTree
    (n, k, _) = p.shape
    mm = np.stack([at(np.linalg.norm(S['du'], axis=-1), p), at(np.linalg.norm(S['dv'], axis=-1), p)], -1)
    q = p * mm
    mid = q[:, k // 2]
    d = unit(q[:, -1] - q[:, 0])
    f = mid.copy()
    g = rng.permutation(n)[:max(n // lock, 1)]
    c = cKDTree(mid[g]).query(mid, k=min(4, len(g)))[1].reshape(n, -1)
    e = mid[:, None] - mid[g][c]
    along = (e * d[:, None]).sum(-1)
    across = np.linalg.norm(e - along[..., None] * d[:, None], axis=-1)
    j = g[c[np.arange(n), (across ** 2 + 0.12 * along ** 2).argmin(1)]]
    t = ramp(np.linspace(0, 1, k))[None] * clump * rng.uniform(0.45, 1.1, (n, 1))
    G = q[j]
    w = ((q[:, :, None] - G[:, None]) ** 2).sum(-1)
    i = w.argmin(-1)
    near = G[np.arange(n)[:, None], i]
    v = near - q
    dd = unit(np.gradient(q, axis=1))
    v = v - (v * dd).sum(-1, keepdims=True) * dd
    m = np.linalg.norm(v, axis=-1, keepdims=True)
    v = v * np.minimum(1, 1.2 / np.maximum(m, 1e-06))
    return ((q + v * t[..., None]) / mm).astype('f')

def sow(S, D, target, length, width, rng, most=4000, pool=4.0, steps=6, bend=0.25, mess=0.14, vary=0.18, cell=2, rounds=30, keep=None, floor=0.02, taper=(1, 0.35), clump=0.0, lock=7, cast=1.85):
    i = np.argwhere(target > floor)
    if len(i) < 20:
        return None
    pad = 45
    a = np.maximum(i.min(0) - pad, 0)
    b = np.minimum(i.max(0) + pad, N)
    c = np.s_[a[0]:b[0], a[1]:b[1]]
    o = a[::-1].astype('f')
    S = {k: S[k][c] for k in ('du', 'dv', 'xyz', 'normal')}
    (D, T, L) = (D[c], target[c].astype('f'), length[c].astype('f'))
    K = None if keep is None else keep[c]
    width = width * cast
    size = np.maximum(np.linalg.norm(S['du'], axis=-1) * np.linalg.norm(S['dv'], axis=-1), 0.004)
    tau = -np.log(1 - np.clip(T, 0, 0.975))
    mean = np.interp(np.linspace(0, 1, 24), [0, 1], taper).mean()
    need = (tau * size).sum() / (width * mean * max(float((L * tau * size).sum() / max((tau * size).sum(), 1e-06)), 0.3))
    n = int(min(need, most))
    scale = min(1, most / max(need, 1))
    tau = tau * scale
    m = int(max(n * pool, 1500))
    w = (tau * size).ravel()
    w = w / w.sum() * 0.9 + (T.ravel() > floor) / max((T > floor).sum(), 1) * 0.1
    w /= w.sum()
    g = (np.arange(m) + rng.random(m)) / m
    order = np.arange(len(w))
    k = np.searchsorted(np.cumsum(w), g * 0.999999)
    mid = np.c_[k % T.shape[1], k // T.shape[1]] + rng.uniform(-0.5, 0.5, (m, 2))
    l = at(L, mid) * np.exp(rng.normal(0, vary, m)).clip(0.55, 1.5)
    f = rng.uniform(0.25, 0.75, m)
    root = march(S, -D, mid, l * f, np.zeros(m), 5)[:, -1]
    path = march(S, D, root, l, rng.normal(0, bend, m), steps, rng.normal(0, mess, m))
    q = 24
    s = np.linspace(0, steps - 1, q)
    j = np.minimum(s.astype(int), steps - 2)
    t = (s - j)[None, :, None]
    dense = path[:, j] * (1 - t) + path[:, j + 1] * t
    (h, wd) = [int(np.ceil(x / cell)) for x in T.shape]
    p = (dense / cell - 0.5 * (cell - 1) / cell).reshape(-1, 2)
    p0 = np.floor(p).astype(int)
    fr = p - p0
    thick = np.repeat((width * np.interp(np.linspace(0, 1, q), [0, 1], taper))[None], m, 0) * (l / q)[:, None]
    (R, Cc, Vv) = ([], [], [])
    for (dx, dy) in ((0, 0), (1, 0), (0, 1), (1, 1)):
        (x, y) = ((p0[:, 0] + dx).clip(0, wd - 1), (p0[:, 1] + dy).clip(0, h - 1))
        R.append(y * wd + x)
        Cc.append(np.repeat(np.arange(m), q))
        Vv.append(thick.ravel() * np.abs(1 - dx - fr[:, 0]) * np.abs(1 - dy - fr[:, 1]))
    A = sp.csr_matrix((np.concatenate(Vv).astype('f'), (np.concatenate(R), np.concatenate(Cc))), shape=(h * wd, m))
    area = cv2.resize(size.astype('f'), (wd, h), interpolation=cv2.INTER_AREA) * cell * cell
    want = (cv2.resize(tau.astype('f'), (wd, h), interpolation=cv2.INTER_AREA) * area).ravel()
    free = None if K is None else (cv2.resize(K.astype('f'), (wd, h), interpolation=cv2.INTER_AREA) > 0.3).ravel()
    z = np.full(m, n / m)
    At = A.T.tocsr()
    norm = np.asarray(At.sum(1)).ravel() + 1e-09
    eps = 0.02 * np.median(want[want > 0]) + 1e-09
    for _ in range(rounds):
        have = A @ z
        r = (want + eps) / (have + eps)
        if free is not None:
            r = np.where(free, np.clip(r, 0.9, 1.02), r)
        z = z * (At @ np.clip(r, 0.05, 6)) / norm
    z = np.minimum(z, 1.0)
    o_ = morton(mid)
    cum = np.cumsum(z[o_])
    pick = o_[np.floor(cum + rng.random()).astype(int) > np.floor(np.r_[0, cum[:-1]] + 0 * cum + rng.random() * 0).astype(int)] if False else o_[np.diff(np.floor(np.r_[0, cum] + rng.random())) > 0]
    if clump > 0 and len(pick) > lock * 4:
        path[pick] = safe_gather(path[pick], S, D, rng, clump, lock)
    got = 1 - np.exp(-A[:, pick].sum(1).A1.reshape(h, wd) / area)
    full = np.zeros((N, N), 'f')
    full[c] = cv2.resize(got.astype('f'), (T.shape[1], T.shape[0]), interpolation=cv2.INTER_LINEAR)
    return dict(path=(path[pick] + o).astype('f'), length=l[pick], have=full, want=target, scale=scale)

def safe_gather(p, S, D, rng, clump, lock):
    with np.errstate(invalid='ignore', divide='ignore'):
        q = gather(p, S, D, rng, clump, lock)
    return np.where(np.isfinite(q).all((1, 2))[:, None, None], q, p)
