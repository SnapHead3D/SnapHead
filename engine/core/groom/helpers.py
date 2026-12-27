import numpy as np, cv2
from . import pbeard, modelb

def follow(p, o, base, said):
    w = modelb.weights(o['T'], p)['side']
    seen = float((o['w'] * w).sum() / max(w.sum(), 1))
    if p['d_jaw'] < 0.05 and p['l_chin'] > 6 and (p['d_chin'] > 0.3):
        p['d_neck'] = float(max(p['d_neck'], 0.85 * p['d_chin']))
        p['l_neck'] = float(max(p['l_neck'], 0.7 * p['l_chin']))
    if base['d_jaw'] < 0.05 or seen > 0.45:
        return
    for (q, top) in (('d', 0.97), ('l', 40)):
        if f'{q}_side' not in said:
            p[f'{q}_side'] = float(min(p[f'{q}_jaw'] * base[f'{q}_side'] / base[f'{q}_jaw'], top))

def lips(L, o, p):
    from .grow import blur, ramp
    from core.wholehead import light
    G = light.GREY
    lip = o['lip']
    l = L @ G
    if p['l_lip'] < 3 or p['d_lip'] < 0.2 or lip.sum() < 2000:
        return L
    g = lambda c: (c[..., 0] - c[..., 2]) / np.maximum(c @ G, 0.001)
    q = g(blur(L, 1.5))
    lit = lip & (l > np.quantile(l[lip], 0.35))
    r = float(np.quantile(q[lit], 0.6))
    red = lit & (q > 0.8 * r)
    c = np.median(L[red], 0)
    k = float(c @ G)
    if red.sum() < 500 or r < 0.2:
        return L
    m = blur(lip * ramp((0.75 * r - q) / (0.3 * r)) * ramp((0.85 * k - blur(l, 1.5)) / (0.25 * k)), 3)
    m = (ramp(m * 1.5) * blur(lip, 1.0) * lip)[..., None]
    up = c / k * (np.clip(blur(l, 5), 0.7 * k, k) * np.clip(l / np.maximum(blur(l, 5), 0.0001), 0.6, 1.5) ** 0.5)[..., None]
    return L * (1 - m) + up * m

def match(raw, new, t, full, o):
    from core.wholehead import light
    from .grow import blur, ramp
    from .split import fill
    E = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    hair = cv2.dilate((blur(t, 2) > 0.05).astype('u1'), E(23))
    m = ramp(blur(cv2.dilate(hair, E(41)).astype('f'), 16) * 1.25 - 0.12)
    if full:
        return new.copy()
    (I, K) = [light.linear(x.astype('f')) for x in (raw, new)]
    g = lambda x: np.log(np.maximum(blur(x, 6), 0.001))
    far = (hair == 0) & ~cv2.dilate(o['lip'].astype('u1'), E(25)).astype(bool)
    d = g(I) - g(K)
    near = far & (cv2.dilate(hair, E(121)) > 0)
    c = np.median(d[near], 0)
    d = np.clip(d, c - 0.7, c + 0.5)
    D = blur(fill(np.where(near[..., None], d - c, 0), near.astype('f')), 14) + c
    K = K * np.exp(D)
    m = m * (1 - blur((cv2.dilate(o['lip'].astype('u1'), E(17)) > 0) & (o['T'][..., 1] < -34), 4))
    m = m[..., None]
    return np.rint(light.coded(I * (1 - m) + K * m).clip(0, 255)).astype('u1')

def zone_map(T, p):
    w = modelb.weights(T, p)
    keys = list(w)
    a = np.stack([w[k] for k in keys], -1)
    zone = np.asarray([GROUPS.index('beard.' + k) for k in keys], np.uint8)[a.argmax(2)]
    zone[a.max(2) < 0.001] = GROUPS.index('beard.neck')
    return zone
from .follicles import GROUPS
