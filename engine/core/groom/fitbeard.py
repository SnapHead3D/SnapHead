import numpy as np, cv2
from .modelb import *
from .grow import blur, N
from core.wholehead import light
from scipy.optimize import lsq_linear
G = light.GREY

def observe(name):
    from . import beard
    from .split import flow
    (r, C, Z) = name
    R = beard.read(C, Z)
    T = C['place']
    (x, y, z) = np.moveaxis(T, -1, 0)
    a_ = np.abs(x)
    V = C['votes'].astype('f') / 255
    I = R['photo']
    lum = I @ G
    lip = R['lip']
    vis = C['visible'] & (C['facing'] > 0.16) & (V[..., 2] + V[..., 1] > 0.5) & ~cv2.dilate(lip.astype('u1'), np.ones((5, 5), 'u1')).astype(bool)
    w = blur(cv2.erode(vis.astype('f'), np.ones((7, 7), 'u1')), 2) * ramp((C['facing'] - 0.16) / 0.25)
    S = R['skin']
    zone = (y < 18) & (y > -105) & (z > 5)
    rough = R['rough']
    core = blur(np.where(vis, lum, 0), 2) / np.maximum(blur(vis, 2), 0.05)
    nn = normals(name)
    calm = vis & ((y > -8) & (y < 30) & (a_ > 22) & (a_ < 62) | (y > -30) & (y < -8) & (a_ > 40) & (a_ < 58)) & (rough < 2.2) & (V[..., 1] < 0.1)
    calm |= vis & (y > 60) & (y < 92) & (rough < 2.0) & (V[..., 1] < 0.05) & (cv2.dilate(V[..., 0], np.ones((15, 15), 'u1')) < 0.05)
    K = np.full(lum.shape, float(S @ G), 'f')
    if calm.sum() > 500:
        A = np.stack([np.ones_like(x), nn[..., 0], nn[..., 1], nn[..., 2], nn[..., 0] ** 2 - nn[..., 2] ** 2, nn[..., 0] * nn[..., 1], nn[..., 1] * nn[..., 2]], -1)
        w_ = np.where(y > 50, 0.5, 1.0)[calm][:, None]
        M = A[calm] * w_
        b = core[calm] * w_[:, 0]
        reg = np.diag([0, 0.02, 0.02, 0.02, 0.08, 0.15, 0.15]) * len(M)
        c = np.linalg.solve(M.T @ M + reg, M.T @ b + reg @ np.zeros(7))
        K = np.clip((A * c).sum(-1), 0.38 * (S @ G), 1.5 * (S @ G)).astype('f')
    d = 1 - lum / K
    m = vis & (y < -12) & (y > -85) & (z > 50)
    H = S * 0.12
    dark = m & (d > 0.5) & (R['pale'] < 0.2)
    if dark.sum() > 150:
        q = lum[dark]
        H = np.median(I[dark & (lum <= np.quantile(q, 0.2))], 0)
    a = ((d - 0.06) / np.maximum(0.94 - H @ G / K, 0.3)).clip(0, 1)
    a *= np.maximum(ramp((blur(rough, 6) - 1.15) / 0.9), ramp((C['facing'] - 0.62) / 0.2) * 0.8 + 0.2 * 0)
    hair = ramp((blur(rough, 5) - 1.5) / 2.2)
    white = (R['white'] * hair).astype('f')
    a = np.maximum(a, (0.3 + 0.45 * (R['pale'] > 0.3)) * white * ramp((rough - 1.8) / 2))
    a = np.where(vis, a, 0).astype('f')
    pale = vis & (R['pale'] > 0.45) & (blur(rough, 4) > 2.2)
    W0 = np.median(I[pale & (lum >= np.quantile(lum[pale], 0.8))], 0) if pale.sum() > 200 else np.minimum(S * 1.15, 0.62 * np.ones(3))
    fl = R['flow']
    co = R['coherence'] * ramp((rough - 1.5) / 3) * vis
    th = np.arctan2(fl[..., 1], fl[..., 0]) / 2
    return dict(stat=R['stat'], a=a, w=w.astype('f'), white=white, rough=rough, H=H.astype('f'), W0=np.asarray(W0, 'f'), S=S, lip=lip, T=T, flow=th.astype('f'), conf=co.astype('f'), C=C, Z=Z, K=K, vis=vis, photo=I)
LINKS = (('chin', 'jaw'), ('jaw', 'cheek'), ('jaw', 'side'), ('lip', 'corner'), ('chin', 'neck'), ('jaw', 'neck'), ('soul', 'chin'), ('lip', 'chin'))

def normals(name):
    from core.wholehead.atlas import look, head
    r = name[0]
    cam = np.load(r / 'head/evidence.npz')['cam']
    v = np.load(r / 'head/reference/original.npz')['v']
    (q, _) = look.skin_uv(N, head.normals(v, head.model().skin) @ (cam[:3, :3] / head.scale(cam)))
    return q[..., :3].astype('f')

def solve(o, base, detail=True):
    T = o['T']
    (x, y, z) = np.moveaxis(T, -1, 0)
    cut = np.s_[330:1240:4, 100:1180:4]
    w = (o['w'] * (z > 8) * (y < 24) * ~o['lip'] * (1 - 0.8 * o['white']))[cut]
    a = blur(o['a'], 4)[cut]
    S = T[cut]
    best = None
    has = np.array([base[f'd_{k}'] > 0.02 for k in ZONES])
    face = any((base[f'd_{k}'] > 0.02 for k in ('jaw', 'cheek', 'side')))
    for cl in (-14, -9, -4, 0, 4, 9, 14) if face else (0,):
        p = dict(base, cheek_line=float(np.clip(base['cheek_line'] + cl, -22, 22)))
        W = weights(S, p)
        s = share(W)
        B = np.stack([s[k] for k in ZONES], -1)
        q = np.sqrt(w)
        n = max(float((w * a * a).sum()), 0.001)
        d0 = np.array([base[f'd_{k}'] for k in ZONES])
        up = np.where(has, 0.97, 0.001)
        lam = 0.045 + 0.3 * (1 - np.minimum((B * w[..., None]).sum((0, 1)) / np.maximum(B.sum((0, 1)), 0.001) / 0.45, 1))
        E_ = np.zeros((len(LINKS), len(ZONES)))
        [E_.__setitem__((i, ZONES.index(u_)), 0.13) or E_.__setitem__((i, ZONES.index(v_)), -0.13) for (i, (u_, v_)) in enumerate(LINKS)]
        E_ *= (has[[ZONES.index(u_) for (u_, _) in LINKS]] & has[[ZONES.index(v_) for (_, v_) in LINKS]])[:, None]
        r = lsq_linear(np.r_[(B * q[..., None]).reshape(-1, len(ZONES)) / np.sqrt(n), np.diag(lam), E_], np.r_[(a * q).ravel() / np.sqrt(n), d0 * lam, E_ @ d0], bounds=(np.zeros(len(ZONES)), up))
        cost = float(2 * r.cost) + 0.0025 * (cl / 5) ** 2
        if best is None or cost < best[0]:
            best = (cost, p, r.x)
    (cost, p, d) = best
    p = dict(p, **{f'd_{k}': float(v) for (k, v) in zip(ZONES, d)})
    W = weights(T, p)
    for (k, zs) in dict(lip=('lip', 'corner'), soul=('soul',), chin=('chin', 'gap'), jaw=('jaw', 'cheek'), side=('side',)).items():
        m = sum((W[q] for q in zs)) * o['w'] * ramp(o['a'] * 4) * ~o['lip']
        t = float((o['white'] * m).sum() / max(m.sum(), 0.001))
        seen = min(m.sum() / 800, 1)
        p[f'g_{k}'] = float(np.clip(seen * t * 1.15 + (1 - seen) * base[f'g_{k}'], 0, 0.95)) if t > 0.06 else 0.0
    if (o['w'] * W['side']).sum() < 300:
        p['g_side'] = p['g_jaw']
    p['g_side'] = max(p['g_side'], 0.85 * p['g_jaw'])
    return (cost, p)

def templates():
    return TEMPLATES

def fit(name, style=None, o=None):
    o = o or observe(name)
    T = templates()
    R = []
    for (n, b) in T.items():
        if style and n != style:
            continue
        (c, p) = solve(o, b)
        far = sum(((p[f'd_{k}'] - b[f'd_{k}']) ** 2 for k in ZONES))
        R.append((c + 0.12 * far, n, p))
    R.sort(key=lambda r: r[0])
    return (R[0][2], dict(template=R[0][1], rank=[(n, round(c, 3)) for (c, n, _) in R[:4]]), o)
