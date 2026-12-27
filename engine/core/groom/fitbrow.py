import numpy as np, cv2
from scipy.optimize import least_squares
from .model import *
from .grow import blur
BOX = (230, 150, 1050, 440)

def observe(name):
    from . import brow
    (r, C, Z) = name
    a = np.nan_to_num(brow.clear(Z))
    V = C['votes'].astype('f') / 255
    from core.wholehead import light
    lum = blur(Z['image'] @ light.GREY, 1.5)
    y = C['place'][..., 1]
    near = C['visible'] & (V[..., 2] > 0.8) & (y > 62) & (y < 85) & (np.abs(C['place'][..., 0]) < 45)
    ref = float(np.median(lum[near])) if near.sum() > 200 else float(np.median(lum[C['visible']]))
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 21))
    s_ = blur(a, 1.2)
    shut = cv2.erode(cv2.dilate(s_, K), K)
    a = np.maximum(a, shut * ramp((1 - lum / ref - 0.35) / 0.25) * (V[..., 0] > 0.4)).astype('f')
    hair = blur(cv2.dilate(V[..., 1], np.ones((9, 9), 'u1')), 2)
    w = ramp((C['facing'].astype('f') - 0.15) / 0.25) * (1 - ramp((hair - 0.12) / 0.35)) * C['visible']
    w = blur(cv2.erode(w, np.ones((7, 7), 'u1')), 2.5)
    sharp = brow.sharpness(Z, a)
    f = Z['flow'].astype('f')
    th = np.arctan2(f[..., 1], f[..., 0]) / 2
    th = np.arctan2(-np.sin(th) * MV, np.cos(th) * MU)
    E = Z['energy'].astype('f')
    m = a > 0.2
    conf = Z['coherence'].astype('f') * ramp(E / max(float(np.quantile(E[m], 0.6)) if m.sum() > 50 else 1, 1e-06)) * ramp(a * 5) * w
    return dict(a=a, w=w.astype('f'), angle=th, conf=conf, sharp=sharp, Z=Z, C=C)

def templates():
    return {'default': default()}

def direction(p, o, side):
    (X, Y) = grid(BOX, 2, side)
    c = np.s_[BOX[1]:BOX[3]:2, BOX[0]:BOX[2]:2]
    th = o['angle'][c]
    th = th if side > 0 else np.pi - th
    w = (blur(o['conf'], 1)[c] * (density(p, X, Y)[0] > 0.08)).astype(float)
    k = ['a0', 'a1', 'a2', 'a3', 'a4', 'lean']
    x0 = np.array([p[q] for q in k])
    n = max(w.sum(), 1e-06)
    strength = min(n / 250, 1) * (0.25 + 0.75 * o['sharp'])
    (lo, hi) = np.array([BROW[q][1:3] for q in k]).T

    def res(x):
        d = angle({**p, **dict(zip(k, x))}, X, Y) - th
        return np.r_[(np.sqrt(w / n) * np.sin(d)).ravel() * 2.2 * strength, (x - x0) / np.array([40, 30, 25, 25, 30, 25]) * 0.35]
    r = least_squares(res, x0, bounds=(lo, hi), diff_step=0.01, max_nfev=25)
    q = {**p, **dict(zip(k, map(float, r.x)))}
    d = angle(q, X, Y) - th
    e = float(np.degrees(np.arcsin(np.sqrt((w * np.sin(d) ** 2).sum() / n))))
    return (q, e)

def fit(name, verbose=False):
    o = observe(name)
    T = templates()
    out = {}
    step = 3
    c = np.s_[BOX[1]:BOX[3]:step, BOX[0]:BOX[2]:step]
    sig = 1.6
    (A, W) = (blur(o['a'], sig), o['w'])
    near = {}
    for (side, key) in ((-1, 'right'), (1, 'left')):
        (X, Y) = grid(BOX, step, side)
        half = (X > 1).astype(float)
        (a, w) = (A[c] * half, (0.02 + 0.98 * W[c]) * half)
        near[key] = (X, Y, a, w, float((a * W[c]).sum() * step ** 2 * MU * MV))

    def cost(q, k):
        (X, Y, a, w, _) = near[k]
        return (np.sqrt(w) * (density(q, X, Y)[0] - a)).ravel()
    rank = []
    for (n, p) in T.items():
        tot = 0
        ini = {}
        for k in near:
            (X, Y, a, w, area) = near[k]
            if area < 8:
                ini[k] = None
                continue
            aw = a * w
            (x0, x1) = [np.interp(q, np.cumsum(aw.sum(0)[np.argsort(X[0])]) / max(aw.sum(), 1e-06), np.sort(X[0])) for q in (0.02, 0.98)]
            my = (aw * Y).sum() / max(aw.sum(), 1e-06)
            q = dict(p)
            r = (x1 - x0 + 4) / (p['outer'] - p['inner'])
            (q['inner'], q['outer']) = (float(np.clip(x0 - 2, 4, 26)), float(np.clip(x1 + 2, 40, 74)))
            (d, _, _) = density(q, X, Y)
            q0 = (d * Y).sum() / max(d.sum(), 1e-06)
            for i in range(5):
                q[f'y{i}'] += my - q0
            for g in (-2, 0, 2):
                z = {**q, **{f'y{i}': q[f'y{i}'] + g for i in range(5)}}
                e = float((cost(z, k) ** 2).sum() / max((w * a * a).sum(), 0.001))
                if ini.get(k) is None or e < ini[k][0]:
                    ini[k] = (e, z)
            tot += ini[k][0]
        rank.append((tot, n, ini))
    rank.sort(key=lambda r: r[0])
    note = dict(template=rank[0][1], rank=[(n, round(e, 3)) for (e, n, _) in rank[:3]], sharp=round(o['sharp'], 2), side={})
    base = T[rank[0][1]]
    S0 = HI - LO
    for k in near:
        (X, Y, a, w, area) = near[k]
        z = rank[0][2].get(k)
        if z is None:
            continue
        full = (w * a * a).sum()
        g = np.sqrt(1 / max(full, 0.001))
        p = z[1]
        x0 = vec(p)
        free = 0.1 * S0
        i = [SHAPE.index(f'y{j}') for j in range(5)]
        j = [SHAPE.index(f'w{q}') for q in range(5)]
        d = [SHAPE.index(f'd{q}') for q in range(5)]

        def res(x):
            return np.r_[cost(put(p, x), k) * g, (x - x0) / free * 0.03, np.diff(x[i], 2) / 8 * 0.05, np.diff(x[d], 2) * 0.06, np.minimum(x[j], 0)]
        r = least_squares(res, x0.clip(LO + 1e-06, HI - 1e-06), bounds=(LO, HI), x_scale=S0 * 0.1, diff_step=0.004, max_nfev=40)
        q = put(p, r.x)
        out[k] = (q, float((cost(q, k) ** 2).sum() / max(full, 0.001)), area)
    if not out:
        return (None, dict(note, missing=True), o)
    for k in ('right', 'left'):
        other = 'left' if k == 'right' else 'right'
        if k not in out:
            out[k] = (dict(out[other][0]), None, 0)
        elif other in out and out[other][2] > 0 and (out[k][2] > 0):
            seen = lambda s: float((near[s][3] * (density(out[s][0], *near[s][:2])[0] > 0.1)).sum() / max((density(out[s][0], *near[s][:2])[0] > 0.1).sum(), 1))
            (a_, b_) = (seen(k), seen(other))
            m = ramp((0.75 - a_) / 0.4) * ramp((b_ - a_) / 0.3)
            if m > 0.02:
                out[k] = ({q: (1 - m) * out[k][0][q] + m * out[other][0][q] for q in out[k][0]}, out[k][1], out[k][2])
                note['side'][k] = dict(borrowed=round(float(m), 2))
    P = {}
    for (side, k) in ((-1, 'right'), (1, 'left')):
        (P[k], e) = direction(out[k][0], o, side)
        note['side'].setdefault(k, {}).update(residual=None if out[k][1] is None else round(out[k][1], 3), angle_error=round(e, 1))
    return (P, note, o)
