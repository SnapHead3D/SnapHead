"""Beard and moustache as single hairs. What the photo shows is measured, the sides and the underside of the jaw continue it."""
import numpy as np, cv2
from .grow import *
from .split import fill, flow
from core.wholehead import light
from core.wholehead.atlas import look
G = light.GREY
grey = lambda c: (c[..., 0] - c[..., 2]) / np.maximum(c @ G, 0.001)

def lips(T):
    """Texels of the lips"""
    m = head.model()
    p = []
    for i in np.asarray(m.L)[48:60]:
        d = np.linalg.norm(T - m.V[i], axis=-1)
        p.append(np.unravel_index(d.argmin(), d.shape)[::-1])
    z = np.zeros((N, N), 'u1')
    cv2.fillPoly(z, [np.int32(p)], 1)
    return z > 0

def zones(T, start=None):
    """Where hair can grow, 0 to 1. Moustache and beard: once for what the photo may show, once the usual outline for what it does not show."""
    (x, y, z) = (np.abs(T[..., 0]), T[..., 1], T[..., 2])
    top = np.interp(x, [0, 10, 17, 24, 34, 42], [-12.5, -13, -14.5, -19, -27, -34])
    front = ramp((z - 55) / 8)
    m = ramp((45 - x) / 5) * ramp((top + 1.5 - y) / 3) * ramp((y + np.interp(x, [24, 30], [36, 41])) / 4) * front
    mu = ramp((29 - x) / 5) * ramp((top - y) / 3) * ramp((y + 37) / 4) * front
    jaw = np.interp(z, [0, 20, 60, 100], [-22, -54, -73, -89])
    neck = ramp((y - jaw + 15) / 9) * ramp((z - 7) / 7)
    wide = np.maximum(light.whiskers(T), ramp((x - 52) / 8) * ramp((22 - y) / 16) * ramp((z - 8) / 8)) * neck
    line = np.interp(z, [8, 28, 42, 56, 72, 92, 110], [20, 12, -2, -18, -31, -40, -44])
    if start:
        h = start[0] + 5 - np.interp(start[1], [8, 28, 42, 56, 72, 92, 110], [20, 12, -2, -18, -31, -40, -44])
        line = line + np.clip(h, -6, 26) * np.interp(z, [10, max(start[1], 20), start[1] + 25, start[1] + 45], [0, 1, 1, 0])
    return (m, mu, wide, ramp((line - y) / 15) * neck)

def read(C, Z):
    """Per part of the face: is there hair, how rough and how dark is it"""
    T = C['place']
    V = C['votes'].astype('f') / 255
    P = light.linear(C['photo'].astype('f'))
    (x, y, z) = np.moveaxis(T, -1, 0)
    seen = C['visible'] & (C['facing'] > 0.3)
    lip = lips(T) | (cv2.dilate(((V[..., 3] > 0.3) & (y < -20)).astype('u1'), np.ones((5, 5), 'u1')) > 0)
    top = light.whiskers(T)
    L = np.log(np.maximum(P @ G, 0.002))
    (f, co, E) = flow(L, C['visible'])
    (f2, c2, E2) = flow(-L, C['visible'])
    cheek = seen & (top < 0.02) & (y < 14) & (y > -20) & (abs(x) > 24) & (abs(x) < 56) & (V[..., 2] > 0.9) & (z > 55)
    if not np.any(cheek):
        raise ValueError("No valid cheek colour observations")
    S = np.median(P[cheek], 0)
    if not np.isfinite(S).all() or S @ G < 1e-5:
        raise ValueError("No valid cheek colour observations")
    base = max(1e-5, float(np.median(E[cheek])))
    out = {}
    for (k, m) in dict(lip=(abs(x) < 27) & (y > -31) & (y < -14) & (z > 70), chin=(abs(x) < 24) & (y < -54) & (y > -80) & (z > 60), jaw=(abs(x) > 34) & (abs(x) < 58) & (y < -30) & (y > -62)).items():
        m = m & seen & ~lip & (V[..., 1] < 0.5)
        out[k] = (float(np.log(S @ G) - np.median(L[m])), float(np.median(E[m]) / base), float(Z['B'][m].mean())) if m.sum() > 300 else (0, 0, 0)
    full = lambda q, e: q[1] > e and (q[2] > 0.4 or q[0] > 0.9)
    g = E2 > E
    rough = np.maximum(E, E2) / base
    # No chroma evidence for light facial hair on monochrome input.
    achromatic = abs(float(grey(S))) < 1e-5
    pale = np.zeros_like(rough) if achromatic else (g * ramp((P @ G / (S @ G) - 0.35) / 0.35) * (1 - ramp((grey(P) / grey(S) - 0.4) / 0.45)) * ramp((rough - 2) / 2)).astype('f')
    near = blur(seen * g * (rough > 2.5) * 1.0, 7)
    white = ramp((blur(pale * seen, 7) / np.maximum(near, 0.03) - 0.05) / 0.4)
    return dict(stat=out, moustache=full(out['lip'], 3.2), beard=full(out['chin'], 4), stubble=max(out['chin'][2], out['lip'][2]) > 0.35, skin=S, rough=rough, pale=pale, white=white, flow=np.where(g[..., None], f2, f), coherence=np.where(g, c2, co), lip=lip, seen=seen, photo=P)

def usual(S, T):
    """The usual direction of beard hairs in space, laid on the skin; an angle in mm along the texels, and the vectors"""
    (x, y, z) = np.moveaxis(T, -1, 0)
    s = np.sign(x)
    a = np.abs(x)
    up = ramp((-9 - y) / 4) * ramp((y + 40) / 8) * ramp((36 - a) / 8)
    d = np.stack([s * 0.1, -np.ones_like(x), np.full_like(x, 0.22)], -1)
    d = d * (1 - up[..., None]) + np.stack([s * np.interp(a, [0, 3, 14, 26], [0.0, 0.5, 0.95, 0.7]), np.interp(a, [0, 14, 26], [-1, -0.75, -1]), np.zeros_like(x)], -1) * up[..., None]
    n = S['normal']
    low = ramp((-n[..., 1] - 0.55) / 0.3)[..., None]
    d = d * (1 - low) + np.array([0, -0.5, 0.85]) * low
    d = d - (d * n).sum(-1, keepdims=True) * n
    d = unit(d)
    (u, v) = (unit(S['du']), unit(S['dv']))
    return (np.arctan2((d * v).sum(-1), (d * u).sum(-1)), d)

def pores(patch):
    """Skin with the grain of the patch and no repeats: the patch scattered at random over the whole face"""
    k = patch - patch.mean((0, 1))
    w = np.hanning(len(k))[:, None] * np.hanning(k.shape[1])[None]
    z = np.zeros((N, N, 3), 'f')
    z[:k.shape[0], :k.shape[1]] = k * w[..., None]
    q = np.fft.rfft2(np.random.default_rng(3).normal(size=(N, N)).astype('f'))
    t = np.fft.irfft2(np.fft.rfft2(z, axes=(0, 1)) * q[..., None], (N, N), axes=(0, 1))
    return (t / t.std() * k.std()).astype('f')

def skin(base, C, Z, A):
    """Face without the printed beard. Color comes from the cheeks; a shade stays where hairs stand close."""
    I = light.linear(base)
    T = C['place']
    (m, mu, c, cu) = zones(T)
    lip = A['lip']
    (x, y, z) = np.moveaxis(T, -1, 0)
    near = ramp(blur((A['a'] > 0.03).astype('f'), 6) * 2)
    side = ramp((24 - y) / 14) * (1 - ramp(Z['sup'] * 1.3)) * ramp((y + 150) / 30) if A['full'] else 0 * y
    w = np.maximum(near, side) * (1 - blur(lip.astype('f'), 1.0))
    local = (blur(A['a'], 4) < 0.02) & (w < 0.05) & ~cv2.dilate(lip.astype('u1'), np.ones((9, 9), 'u1')).astype(bool) & (y < 16) & (Z['sup'] > 0.8) & ~((np.abs(x) < 20) & (y > -13))
    clear = (np.maximum(m, c) < 0.03) & (y > -6) & (y < 18) & (np.abs(x) > 14) & (z > 62) & (Z['sup'] > 0.6)
    far = (y > 26) & (z < 50) & (z > -20) | (y < -165)
    K = fill(I, (clear | far | local).astype('f'))
    g = np.log(np.maximum(I, 0.001))
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    t = pores(hp[430:530, 800:900])
    K = K * np.exp(0.8 * t.clip(-0.2, 0.2))
    J = I * (1 - w[..., None]) + K * w[..., None]
    e = lip & (blur(A['a'], 9) > 0.05) & (y > -34)
    lum = J @ G
    ref = lip & (y < -26)
    tone = np.median(lum[ref]) if ref.sum() else 1
    bad = blur(cv2.dilate((e & (lum < 0.62 * tone) & (y > -31)).astype('u1'), np.ones((5, 5), 'u1')).astype('f'), 1.2) * lip
    if bad.max() > 0.2:
        M = fill(J, (lip & (bad < 0.02) & (lum > 0.62 * tone)).astype('f'))
        J = J * (1 - bad[..., None]) + M * bad[..., None]
    u = A['u'][..., None]
    J = J * (1 - u) + A['H'] * u
    return np.rint(light.coded(J).clip(0, 255)).astype('u1')
