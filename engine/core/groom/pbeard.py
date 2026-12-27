import numpy as np, cv2
from .grow import *
from .modelb import *
from .sow import sow
from .pbrow import base_tone
from core.wholehead import light
G = light.GREY

def ragged(T, p):
    r = np.random.default_rng(11)
    f = lambda s: (lambda a: a / a.std())(blur(r.normal(size=(N, N)).astype('f'), s))
    k = 0.55 + 0.1 * min(p['l_chin'], 14)
    T = T.copy()
    k = k * (1 - 0.65 * ramp((T[..., 1] + 44) / 6) * ramp((44 - np.abs(T[..., 0])) / 6))
    T[..., 1] += k * (f(9) * 0.9 + f(3.5) * 0.5)
    T[..., 0] += k * 0.5 * f(9)
    return T

def target(o, p):
    (d, L, g, W) = fields(ragged(o['T'], p), p, None)
    L0 = L
    d = blur(d, 8) * ~o['lip']
    L = blur(L, 8)
    g = blur(g, 12)
    t = brief(calm(L0, W))
    near = ramp((blur(cv2.dilate((d > 0.06).astype('u1'), np.ones((9, 9), 'u1')), 3) - 0.15) / 0.5)
    fold = blur(W['corner'], 6)
    fine = np.clip(blur(even(o, o['a'], t), 2.2), d - 0.42 - 0.9 * t, d + 0.14 + 0.2 * t * (1 - fold) - 0.1 * fold) * near
    k = (min(p['detail'] * 1.45, 1) * (1 - t) + 0.92 * t) * o['w']
    T = (d * (1 - k) + fine * k).clip(0, 0.97)
    T = 1 - (1 - T) ** 1.15
    any_ = max((p[f'g_{q}'] for q in ('lip', 'soul', 'chin', 'jaw', 'side'))) > 0.03
    there = blur(o['a'], 5)
    wl = blur(o['white'] * o['a'], 5) / np.maximum(there, 0.04)
    sure = ramp(there / 0.2)
    wl = wl * sure + np.minimum(g, 1) * (1 - sure)
    gm = g * (1 - 0.75 * o['w']) + np.clip(wl * 1.1, g * (0.35 + 0.5 * ramp((g - 0.6) / 0.3)) - 0.1, g * 1.8 + 0.2).clip(0, 1) * 0.75 * o['w'] if any_ else 0 * g
    return (T.astype('f'), L, gm.astype('f'), d, t.astype('f'))

def even(o, a, t):
    b = blur(a, 4)
    other = b[:, ::-1] + 0.1
    ok = ramp((o['w'][:, ::-1] - 0.4) / 0.4) * t
    return a - ok * np.clip(b - other, 0, a)

def calm(L, W):
    s = sum(W.values())
    m = (s > 0.05).astype('f')
    far = float((L * m).sum() / max(m.sum(), 1))
    b = blur(m, 10)
    return (blur(L * m, 10) + 0.02 * far) / (b + 0.02)

def brief(L):
    return ramp((3.4 - L) / 1.2)

def budget(S, goal, L, p, most):
    size = np.linalg.norm(S['du'], axis=-1) * np.linalg.norm(S['dv'], axis=-1)
    tau = -np.log(1 - np.clip(goal, 0, 0.975))
    need = (tau * size).sum() / (p['width'] * CAST * 0.675 * max(float((L * tau * size).sum() / max((tau * size).sum(), 1e-06)), 0.3))
    return min(1.0, most / max(need, 1))

def printed(o, p, T, L, t):
    (I, K) = (o['raw'], o['clean'])
    low = float(o['H'] @ G) * 0.6
    k = np.maximum(K @ G, 0.001)
    f = 1 - np.minimum(low / k, 0.5)
    seen = lambda I: np.where(o['lip'], 0, ((1 - I @ G / k) / f).clip(0, 1))
    a = blur(seen(I), 7)
    (x, y) = (np.abs(o['T'][..., 0]), o['T'][..., 1])
    most = blur(T, 12) + 0.22 - 0.18 * ramp((y + 25) / 6) * ramp((14 - x) / 4)
    most = np.where(o['w'][:, ::-1] > 0.5, np.minimum(most, a[:, ::-1] + 0.1), most).clip(0.02)
    gain = ((1 - np.minimum(a, most) * f) / (1 - a * f)).clip(1, 2.2)
    I = I * blur(np.where(o['lip'], 1, gain), 4)[..., None]
    a = seen(I)
    mean = float((L * T).sum() / max(T.sum(), 1))
    wide = 1.0 if mean < 2.9 else ramp(blur((T > 0.05).astype('f'), 6) * 1.6)
    keep = blur(t * wide, 9) * ramp((24 - o['T'][..., 1]) / 12)
    m = (o['w'] > 0.6) & (a > 0.3) & (a < 0.9) & (T > 0.2) & ~o['lip']
    tint = o['H'] / (o['H'] @ G)
    if m.sum() > 1500:
        q = np.median((I[m] - K[m] * (1 - a[m][:, None])) / a[m][:, None], 0).clip(0.0001)
        tint = 0.5 * q / (q @ G) + 0.5 * tint
        tint = tint / (tint @ G)
    return (keep.astype('f'), I.astype('f'), (a * keep).astype('f'), tint.astype('f'))

def level(o, p, raw, T, t, W):
    (x, y, z) = np.moveaxis(o['T'], -1, 0)
    x = np.abs(x)
    cheek = (x > 24) & (x < 48) & (y > -14) & (y < 12) & (z > 58) & (o['w'] > 0.6)
    m = (W['jaw'] + W['chin'] + W['cheek']) * o['w'] * (T > 0.06) * ~o['lip']
    if cheek.sum() < 500 or m.sum() < 3000 or t.max() < 0.2:
        return T
    K = float(np.median((raw @ G)[cheek]))
    dark = (1 - blur(raw @ G, 5) / K).clip(0, 0.8)
    f = 1 - min(float(o['H'] @ G) * 0.6 / K, 0.5)
    s = float((dark * m).sum() / max((T * f * m).sum(), 0.001))
    s = 0.65 * float(np.clip(s, 0.4, 1.15))
    far = blur(1 - o['w'], 10) * t
    r = np.random.default_rng(23).normal(size=(N, N))
    r = blur(r, 13)
    r = r / r.std()
    soft = blur(T, 22) * 0.6 + T * 0.4
    return (T * (1 - far) + soft * s * np.exp(0.07 * r) * far).clip(0, 0.97).astype('f')

def local(o, T, H):
    I = blur(o['photo'], 0.7)
    l = I @ G
    m = blur(l, 3.5)
    k = o['w'] * (T > 0.12) * (1 - ramp(o['white'] / 0.5)) * ramp((m - l) / np.maximum(m, 0.001) / 0.12) * ~o['lip']
    W = blur(k, 11)
    C = blur(I * k[..., None], 11) / np.maximum(W, 0.0001)[..., None]
    L = C @ G
    ok = (W > 0.05) & (T > 0.12)
    if ok.sum() < 3000:
        return (np.ones((N, N, 3), 'f'), np.ones((N, N), 'f'))
    t = ramp(W / 0.14)
    sk = o['S'] / (o['S'] @ G)
    a = blur(o['a'], 5)
    part = (0.35 * (1 - a))[..., None]
    c = np.maximum(C / np.maximum(L, 0.0001)[..., None] - part * sk, 0.05) / (1 - part)
    c = c / (c @ G)[..., None]
    h = H / (H @ G)
    q = np.median(L[ok])
    gain = np.clip(L / q, 0.45, 2.2)
    return ((c / h * t[..., None] + (1 - t[..., None])).clip(0.4, 2.5).astype('f'), np.exp(np.log(np.maximum(gain, 0.1)) * t).astype('f'))
AREAS = dict(lip=('lip',), chin=('chin', 'gap', 'soul', 'neck'), jaw=('jaw', 'cheek', 'corner', 'side'))

def offset(T, p):
    W = weights(T, p)
    s = [sum((W[z] for z in zs)) for zs in AREAS.values()]
    n = sum(s) + 0.001
    out = sum(((a / n)[..., None] * np.float32(p.get('add_' + k, (0, 0, 0))) for (k, a) in zip(AREAS, s)))
    return blur(out, 8)

def hue(o):
    I = blur(o['photo'], 1.0)
    l = I @ G
    H = o['H']
    m = (o['w'] > 0.6) & (blur(o['a'], 3) > 0.55) & (o['white'] < 0.2)
    if m.sum() < 3000:
        return H
    q = np.quantile(l[m], [0.2, 0.55])
    c = np.median(I[m & (l > q[0]) & (l < q[1])], 0)
    c = 0.5 * c / (c @ G) + 0.5 * H / (H @ G)
    return (c / (c @ G) * (H @ G)).astype('f')

def streaks(S, D, L, rng):
    m_ = [np.maximum(np.linalg.norm(S[k], axis=-1), 0.05) for k in ('du', 'dv')]
    (v, u) = np.mgrid[:N, :N].astype('f')
    look = lambda x, m: cv2.remap(x, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    h = (np.clip(L, 0.8, 7) * 0.45 / 8)[..., None].astype('f')
    total = 0
    for turn in (-0.24, 0.24):
        (c, s) = (np.cos(turn), np.sin(turn))
        q = np.stack([(D[..., 0] * c - D[..., 1] * s) / m_[0], (D[..., 0] * s + D[..., 1] * c) / m_[1]], -1).astype('f')
        z = blur(rng.normal(size=(N, N)), 0.42)
        a = z.copy()
        for g in (1, -1):
            m = np.stack([u, v], -1)
            for _ in range(8):
                m = m + g * h * look(q, m)
                a += look(z, m)
        a = a - blur(a, 3)
        total = total + a / np.sqrt(blur(a * a, 14) + 1e-09)
    return total / 2 ** 0.5

def make(S, o, p, rng, most=16800):
    (T, L, gm, d, fuzz) = target(o, p)
    if p.get('white',1)>1.2:
        # White fibers must cover the cheek, even where pigment contrast is low.
        T=np.maximum(T,.88*d*(1-o['lip'])).clip(0,.94).astype('f')
    lip = o['lip']
    (x, y, z) = np.moveaxis(o['T'], -1, 0)
    if (T > 0.05).sum() < 200:
        return ([], dict(hairs=0), None)
    from . import beard
    (prior, _) = beard.usual(S, o['T'])
    (su, sv) = [np.linalg.norm(S[k], axis=-1) for k in ('du', 'dv')]
    th = np.arctan2(np.sin(o['flow']) * sv, np.cos(o['flow']) * su)
    D = steer(np.stack([np.cos(2 * th), np.sin(2 * th)], -1).astype('f'), o['conf'] * o['w'] * ramp(L / 4), prior, 0.35, 3.0)
    n0 = S['normal']
    T = level(o, p, o['raw'], T, fuzz, fields(o['T'], p)[3])
    (keep, raw, have, tint) = printed(o, p, T, L, fuzz)
    full = T
    e = 1 - (1 - blur(T, 3)) / (1 - blur(have, 3)).clip(0.05)
    T = (T * (1 - keep) + np.maximum(e, 0.12 * T) * keep).clip(0, 0.97)
    u = (p['shade'] * blur(T, 3).clip(0, 1) ** 1.1).astype('f')
    u = np.where(lip, u * 0.3, u)
    goal = (1 - (1 - T) / (1 - u)).clip(0, 0.97).astype('f')
    edge = 0.55 + 0.45 * ramp(blur(d, 5) / 0.5)
    L = L * edge
    over = (lip & (blur(T, 9) > 0.1) & (y > -36)).astype('f') if p['l_lip'] > 4 else None
    foot = np.cos(np.radians(p['rise']) * 0.6)
    assert np.isfinite(goal).all() and np.isfinite(u).all()
    b = budget(S, goal, np.minimum(L, 8 + 0.25 * (L - 8)) * foot, p, most)
    left = 1 - (1 - goal) ** (1 - b)
    left = np.where(lip, left * 0.3, left) * (1 - 0.55 * gm)
    u = 1 - (1 - u) * (1 - blur(left, 2.5))
    u = np.minimum(u, 0.66 + 0.24 * ramp((L - 2) / 3.0)).clip(0, 0.9)
    u = (1 - (1 - u) ** np.exp(0.5 * streaks(S, D, L, np.random.default_rng(5)) - 0.125)).clip(0, 0.96).astype('f')
    near = np.minimum(L, 8 + 0.25 * (L - 8)).astype('f')
    h = sow(S, D, goal, (near * foot).astype('f'), p['width'], rng, most=most, pool=3.0, steps=5, bend=0.15, mess=np.radians(p['mess']), vary=0.22, cell=3, keep=over, floor=0.05 - 0.035 * float(fuzz[full > 0.05].mean()), clump=p['clump'], cast=CAST * (1 - 0.4 * float((gm * goal).sum() / max(goal.sum(), 0.001))))
    if h is None:
        return ([], dict(hairs=0), None)
    q = h['path']
    n = len(q)
    root = at(S['xyz'], q[:, 0])
    N0 = unit(at(cv2.GaussianBlur(n0, (0, 0), 2), q[:, 0]))
    t0 = at(S['xyz'], q[:, 2]) - root
    t0 = unit(t0 - (t0 * N0).sum(-1, keepdims=True) * N0)
    l = h['length'] / foot * at(L / near, q[:, 0])
    k = 9 if p['curl'] > 0.25 or l.mean() > 9 else 6
    s = np.linspace(0, 1, k)
    isle = at(ramp((-10 - y) / 3) * ramp((y + 40) / 4) * ramp((36 - np.abs(x)) / 6) * (z > 60), q[:, 0])
    flat = ramp((-N0[:, 1] - 0.05) / 0.5)
    steep = np.radians((p['rise'] - 10 * isle + p['rise'] * flat * (0.75 * ramp((l - 3) / 4) - 0.35)) * rng.uniform(0.6, 1.3, n))
    X = [root - N0 * 0.15]
    hang = flat * ramp((l - 4) / 5)
    steep = steep * (1 + 0.25 * hang) * (1 - 0.55 * at(fuzz, q[:, 0]))
    turn = rng.normal(0, 0.1 + 0.006 * p['mess'], (n, 3))
    for i in range(1, k):
        a = (steep * (np.interp(s[i], [0, 0.35, 1], [1, 0.66, 0.28]) * (1 - hang) + np.interp(s[i], [0, 0.35, 1], [1, 1, 0.9]) * hang))[:, None]
        g = np.array([0, -1, 0.12]) * (p['droop'] * s[i] * np.clip(l / 10, 0, 1.3))[:, None] * (1 - 0.5 * isle[:, None]) * (1 - 0.7 * flat * (1 - hang))[:, None]
        X.append(X[-1] + unit(t0 * np.cos(a) + N0 * np.sin(a) + g + turn * s[i]) * (l / (k - 1))[:, None])
    X = np.stack(X, 1)
    no = np.repeat(N0[:, None], k, 1)
    if p['curl'] > 0.05:
        from scipy.spatial import cKDTree
        t = unit(np.gradient(X, axis=1))
        b1 = unit(np.cross(t, no + 0.001))
        b2 = np.cross(b1, t)
        c = rng.permutation(n)[:max(n // 9, 1)]
        grp = cKDTree(root[c]).query(root)[1]
        ph = rng.uniform(0, 2 * np.pi, len(c))[grp] + rng.normal(0, 0.9, n)
        wave = p['wave'] * rng.uniform(0.75, 1.3, n)
        amp = np.minimum(p['curl'] * rng.uniform(0.5, 1.35, n) * np.clip(l / p['wave'], 0.15, 1.2), 0.95 * wave / (2 * np.pi))
        w = 2 * np.pi * s[None] * (l / wave)[:, None] + ph[:, None]
        e = amp[:, None] * np.minimum(s * 1.8, 1)[None]
        o1 = np.cos(w) - np.cos(ph)[:, None]
        o2 = np.sin(w) - np.sin(ph)[:, None]
        X = X + b1 * (e * o1)[..., None] + b2 * (e * o2 * 0.7)[..., None]
        low = ((X - root[:, None]) * no).sum(-1)
        X = X + no * np.maximum(0.15 - low, 0)[..., None] * (s > 0)[None, :, None]
    (H, W0) = (hue(o), o['W0'])
    share = at(gm, q[:, 0])
    if p.get('white',1)>1.2:
        share=np.maximum(share,.78)
    pick = rng.random(n) < share
    I = o['photo']
    lum = at(blur(I, 3), q[:, 1]) @ G
    seen = at(o['w'] * (o['a'] > 0.3), q[:, 1])
    v = np.clip(lum / max(float(np.median(lum[seen > 0.5])) if (seen > 0.5).sum() > 50 else 1, 0.001), 0.5, 2.0) ** (0.45 * seen)
    (tone_, gain) = local(o, full, H)
    c = H[None] * at(tone_, q[:, 1]) * at(gain, q[:, 1])[:, None] ** 0.8 * np.sqrt(v)[:, None]
    add = offset(o['T'], p)
    base = base_tone(c) + at(add, q[:, 1])
    c = np.where(pick[:, None], W0[None] * 1.05 * p['white'] * np.exp(rng.normal(0, 0.2, (n, 1))), np.maximum(base, 0.25 * base_tone(c)) * np.exp(rng.normal(0, p['contrast'], (n, 1)))) * p['tone']
    c = c[:, None] * np.interp(s, [0, 0.5, 1], [0.85, 1, 1.12])[None, :, None]
    r = p['width'] * .455 * rng.uniform(0.75, 1.2, n) * np.where(pick, 0.85, 1.0)
    t = float(fuzz[full > 0.05].mean())
    H = ((0.7 * H + 0.3 * (H @ G)) * (1 - t) + tint * (H @ G) * t) * 0.6
    tone_ = 1 + (tone_ - 1) * (1 - t)
    H = H * tone_ * (1 + (gain ** 0.8 - 1) * (1 - t))[..., None]
    shade = H * (1 - gm[..., None] * 0.6) + o['S'] @ G * 0.38 * gm[..., None] * 0.6
    # Neutral grey fibers should not cast a dark pigment into the clean layer.
    shade = shade*(1-gm[...,None]*.87)+W0[None,None]*gm[...,None]*.92
    return ([dict(name='Beard' if max(p['d_jaw'], p['d_cheek'], p['d_chin']) > 0.05 else 'Moustache', x=X.astype('f'), no=no.astype('f'), r=r.astype('f'), c=c.clip(0, 1).astype('f'))], dict(hairs=n, grey=round(float(pick.mean()), 2), share=round(b, 2)), dict(a=full, u=u, H=shade, keep=keep, raw=raw, full=max(p['d_jaw'], p['d_cheek']) > 0.05, lip=lip))
CAST = 1.6
