import numpy as np, cv2
from .grow import *
from .model import *
from .sow import sow
from core.wholehead import light
G = light.GREY

def fields(P, o, detail=1.0):
    out = {}
    for (side, k) in ((-1, 'right'), (1, 'left')):
        p = P[k]
        (X, Y) = grid((0, 0, N, N), 1, side)
        near = (X > 0) & (Y > -22) & (Y < 34)
        base = np.where(near, density(p, X, Y)[0], 0).astype('f')
        a = o['a'] * near
        w = o['w']
        g = detail * w * (0.55 + 0.35 * o['sharp'])
        zone = ramp((blur(cv2.dilate((base > 0.06).astype('u1'), np.ones((7, 9), 'u1')), 3) - 0.2) / 0.5)
        fine = blur(a, 1.8) * zone
        solid = ramp((blur(fine, 9) - 0.45) / 0.25) * ramp((base - 0.35) / 0.3)
        fine = np.maximum(fine, solid * np.minimum(base, blur(fine, 6) * 1.05) * 0.95)
        T = base * (1 - g) + fine * g
        T = 1 - (1 - T.clip(0, 0.97)) ** p.get('amount', 1.0)
        ang = angle(p, X, Y)
        f = o['angle'] if side > 0 else np.pi - o['angle']
        d = np.angle(np.exp(2j * (f - ang))) / 2
        c = o['conf'] * near
        sd = 2.8
        W = blur(c, sd)
        dev = np.angle(blur(np.cos(2 * d) * c, sd) + 1j * blur(np.sin(2 * d) * c, sd)) / 2
        r = np.hypot(blur(np.cos(2 * d) * c, sd), blur(np.sin(2 * d) * c, sd)) / np.maximum(W, 0.0001)
        ang = ang + dev * detail * ramp(W / 0.08) * ramp((r - 0.12) / 0.3) * (0.5 + 0.5 * o['sharp'])
        out[k] = dict(T=T.clip(0, 0.97), angle=ang, L=length(p, X).astype('f'), side=side, base=base)
    return out

def make(S, P, o, rng, detail=1.0, most=2150):
    F = fields(P, o, detail)
    Z = o['Z']
    I = Z['image']
    H = o.get('color', Z['brow_color'])
    hair = []
    note = {}
    shade = np.zeros((N, N), 'f')
    (su, sv) = [np.linalg.norm(S[k], axis=-1) for k in ('du', 'dv')]
    for (k, f) in F.items():
        p = P[k]
        side = f['side']
        T = f['T']
        u = (p['powder'] * blur(T, 1.8) ** 1.2).clip(0, 0.9)
        goal = (1 - (1 - T) / (1 - u)).clip(0, 0.97).astype('f')
        shade = np.maximum(shade, u)
        x = np.cos(f['angle']) * side / MU * su
        y = -np.sin(f['angle']) / MV * sv
        D = unit(np.stack([x, y], -1)).astype('f')
        h = sow(S, D, goal, f['L'], p['width'], rng, most=most, bend=p['bend'], mess=np.radians(p['mess']), clump=p['clump'], floor=0.07)
        if h is None:
            continue
        (x, no) = raise_(S, h, p['lift'], rng)
        q = h['path'][:, 1:5]
        w = at(o['a'] * (o['w'] > 0.5), q)[..., None] + 0.001
        c = (at(I, q) * w).sum(1) / w.sum(1)
        sure = ramp(w.mean((1, 2)) / 0.5)[:, None]
        tone = c / np.maximum(c @ G, 0.001)[:, None] * (H @ G)
        c = H * (1 - 0.5 * sure) + tone * 0.5 * sure
        c = (0.46*base_tone(c) + 0.54*c) * p['tone'] * np.exp(rng.normal(0, p['contrast'], (len(c), 1)))
        n = x.shape[1]
        c = c[:, None] * np.interp(np.linspace(0, 1, n), [0, 0.3, 1], [0.8, 1, 1.2])[None, :, None]
        e = rng.random(len(x)) < p.get('stray', 0)
        x = np.where(e[:, None, None], x[:, :1] + (x - x[:, :1]) * rng.uniform(1.25, 1.8, (len(x), 1, 1)) + unit(rng.normal(size=(len(x), 1, 3))) * np.linspace(0, 1, n)[None, :, None] ** 1.5 * 1.6, x).astype('f')
        e = rng.random(len(x)) < p.get('grey', 0)
        c = np.where(e[:, None, None], np.median((I @ G)[o['w'] > 0.5]) * 1.05 * np.exp(rng.normal(0, 0.15, (len(x), 1, 1))), c)
        hair.append(dict(name='Eyebrow ' + k, x=x, no=no, r=np.full(len(x), p['width'] / 2) * rng.uniform(0.75, 1.2, len(x)), c=c.clip(0, 1)))
        m = T > 0.05
        note[k] = dict(hairs=len(x), error=round(float(np.abs(blur(1 - (1 - h['have']) * (1 - u), 2) - blur(T, 2))[m].mean()), 3))
    return (hair, note, shade)

def base_tone(c):
    g = (c @ G)[:, None]
    one = np.maximum((c - 0.018) / 0.75, 0.25 * c)
    return 0.45 * one + 0.55 * c * np.maximum((g - 0.018) / 0.75, 0.3 * g) / np.maximum(g, 1e-05)
