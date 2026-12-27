"""split.py NAME...   separate hair from skin in the texture of the face: opacity, color and direction of brows and beard, and the skin without them"""
import numpy as np, cv2
from PIL import Image
ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))

def blur(a, s):
    return cv2.GaussianBlur(a.astype('f'), (0, 0), s)

def fill(a, w):
    """a where w is 1, elsewhere smoothly continued from the nearest known texels (push and pull)"""
    if min(w.shape) <= 5:
        return np.broadcast_to((a * w[..., None]).sum((0, 1)) / max(w.sum(), 1e-06), a.shape).astype('f')
    (h, k) = w.shape
    size = ((k + 1) // 2, (h + 1) // 2)
    W = cv2.resize(blur(w, 1.0), size, interpolation=cv2.INTER_AREA)
    A = cv2.resize(blur(a * w[..., None], 1.0), size, interpolation=cv2.INTER_AREA) / np.maximum(W, 1e-05)[..., None]
    low = cv2.resize(fill(A, np.clip(W * 4, 0, 1)), (k, h), interpolation=cv2.INTER_CUBIC)
    return a * w[..., None] + low * (1 - w[..., None])

def flow(lum, seen, count=24):
    """Direction of thin dark lines, as a doubled angle with a strength. A bank of line filters: broad edges such as the outline of a brow do not count."""
    lum = np.where(seen, lum, 0)
    lum = lum - blur(lum, 3.0) / np.maximum(blur(seen, 3.0), 0.05)
    lum = np.where(cv2.erode(seen.astype('u1'), np.ones((9, 9), 'u1')) > 0, lum, 0)
    (v, u) = np.mgrid[-12:13, -12:13].astype('f')
    out = np.zeros((*lum.shape, 2), 'f')
    best = np.zeros_like(lum)
    mean = np.zeros_like(lum)
    for k in range(count):
        q = np.pi * k / count
        l = u * np.cos(q) + v * np.sin(q)
        c = -u * np.sin(q) + v * np.cos(q)
        K = (c * c / 0.9 ** 2 - 1) * np.exp(-c * c / (2 * 0.9 ** 2) - l * l / (2 * 3.6 ** 2))
        K -= K.mean()
        K /= np.abs(K).sum()
        r = np.maximum(cv2.filter2D(lum, cv2.CV_32F, K), 0)
        out += (r * r)[..., None] * np.array([np.cos(2 * q), np.sin(2 * q)], 'f')
        mean += r * r
    m = np.maximum(np.linalg.norm(out, axis=-1), 1e-09)
    return (out / m[..., None], m / np.maximum(mean, 1e-09), np.sqrt(mean / count))

def lights(r):
    """The beard that the engine finds at low resolution"""
    from core.wholehead import atlas, light, visibility
    from core.wholehead.atlas import look, draw, head, N
    rgb = np.asarray(Image.open(r / 'vector/gain/source.png').convert('RGB'))
    d = head.detect(rgb)
    e = np.load(r / 'head/evidence.npz')
    d.update(v=np.load(r / 'head/reference/original.npz')['v'], cam=e['cam'])
    m = head.model()
    cam = e['cam']
    ramp_ = atlas.ramp
    (sample, mask, confidence, safe, proof) = visibility.project(rgb, d, head, look, draw, N)
    (q, ok) = atlas.chart(0, d['v'], np.zeros((len(d['v']), 1)))
    (x, y, z) = q[:, :, :3].transpose(2, 0, 1)
    f = ramp_((1 - ((abs(x) - 31) / 26) ** 2 - ((y - 39) / 24) ** 2) * 3)
    f = np.maximum(f, ramp_((1 - (x / 39) ** 2 - ((y + 32) / 18) ** 2) * 3))
    f = np.maximum(f, ramp_((1 - (x / 19) ** 2 - ((y + 4) / 20) ** 2) * 3))
    (no, _) = look.skin_uv(N, head.normals(d['v'], m.skin) @ (cam[:3, :3] / head.scale(cam)))
    (pl, _) = look.skin_uv(N, m.V[:len(d['v'])])
    b = light.even(sample, confidence * (mask == 255), np.maximum(f, mask == 120), no[:, :, :3], pl[:, :, :3])[2]['beard']
    return cv2.resize(b, (N, N))

def split(r, c):
    from core.wholehead import light
    T = c['place']
    V = c['votes'].astype('f') / 255
    ph = c['photo'].astype('f')
    base = np.asarray(Image.open(r / 'skin/base.png'))[:1280, :1280].astype('f')
    sup = np.asarray(Image.open(r / 'head/support.png'))[:1280, :1280].astype('f') / 255
    B = lights(r)
    ok = c['ok']
    (x, y, z) = np.moveaxis(T, -1, 0)
    seen = c['visible'] & (c['facing'] > 0.12)
    lin = light.linear
    J = lin(base)
    P = lin(ph)
    w = (sup > 0.95) & seen & (B < 0.1) & (V[..., 0] < 0.05)
    gain = np.median(J[w] / np.maximum(P[w], 0.001), 0) if w.any() else np.ones(3)
    Q = P * gain
    calm = seen & (cv2.dilate(np.maximum(V[..., 0], V[..., 3]), np.ones((13, 13), 'u1')) < 0.05) & (cv2.dilate(V[..., 1], np.ones((9, 9), 'u1')) < 0.2) & (V[..., 2] > 0.7) & (y > 12) & (B < 0.05)
    cw = blur(calm, 16)
    even = blur(np.where(calm, np.log(np.maximum(J @ light.GREY, 0.001)) - np.log(np.maximum(Q @ light.GREY, 0.001)), 0), 16) / np.maximum(cw, 0.02)
    Q = Q * np.exp((even * ramp(cw / 0.1) * ramp((y - 14) / 8)).clip(-0.7, 0.9))[..., None]
    s = ramp((blur(sup, 3) - 0.5) / 0.4)[..., None]
    I = np.where(seen[..., None], J * s + Q * (1 - s), J)
    out = {}
    clean = I.copy()
    total = np.zeros(ok.shape, 'f')
    core = blur(V[..., 0], 1.5)
    E = lambda a, b: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a, b))
    area = ramp((blur(cv2.dilate(core, E(19, 19)), 3) - 0.15) / 0.7)
    skin0 = fill(I, (cv2.dilate(core, E(27, 25)) < 0.05).astype('f') * (seen | (sup > 0.3)) * (V[..., 3] < 0.05) * (V[..., 1] < 0.3))

    def matte(area, skin, strong):
        d = skin - I
        k = strong
        dark = d @ light.GREY
        lo = np.quantile(dark[k], 0.93) if k.sum() > 50 else 0
        pick = k & (dark >= lo * 0.92)
        H = np.median(I[pick], 0) if pick.sum() > 10 else np.array([0.02, 0.015, 0.012])
        u = skin - H
        a = ((d * u).sum(-1) / np.maximum((u * u).sum(-1), 1e-05)).clip(0, 1)
        return (a * area, H)
    (a1, H1) = matte(area, skin0, (core > 0.6) & (sup > 0.5) & seen)
    lum = np.where((core > 0.6) & (sup > 0.5) & seen, I @ light.GREY, np.nan)
    t = np.nanquantile(lum, 0.1) if np.isfinite(lum).any() else -1
    H1 = np.median(I[lum <= t], 0) if (lum <= t).any() else np.full(3, 0.033, dtype='f')
    d = skin0 - H1
    a1 = ((skin0 - I) * d).sum(-1) / np.maximum((d * d).sum(-1), 0.0001)
    a1 = ((a1 - 0.07) / 0.88).clip(0, 1) * area * np.maximum(ramp((core - 0.02) / 0.3), ramp((blur(a1.clip(0, 1), 2) - 0.1) / 0.15))
    (out['brow'], out['brow_color']) = (a1, H1)
    amount = float((B * (sup > 0.3)).sum() / max((light.whiskers(T) * (sup > 0.3)).sum(), 1))
    zone = light.whiskers(T)
    wide = np.maximum(zone, ramp((22 - y) / 8) * ramp((np.abs(x) - 52) / 8) * ramp((z - 2) / 12)) * (np.abs(V[..., 3]) < 0.35)
    free = (cv2.dilate(np.maximum(B, 0), np.ones((15, 15), 'u1')) < 0.06) & (V[..., 1] < 0.05) & (V[..., 2] > 0.8) & (V[..., 0] < 0.02) & seen
    skin1 = fill(I, free.astype('f'))
    dark = ramp(((skin1 - I) @ light.GREY / np.maximum(skin1 @ light.GREY, 0.001) - 0.12) / 0.3)
    seed = (B > 0.35) & (sup > 0.3)
    reach = ((np.maximum(blur(dark, 2.0), B) > 0.3) & (wide > 0.3) & seen).astype('u1')
    (_, lab) = cv2.connectedComponents(reach)
    ids = np.unique(lab[seed])
    region = np.isin(lab, ids[ids > 0])
    region = blur(cv2.dilate(region.astype('f'), np.ones((7, 7), 'u1')), 2.0) * wide * seen if amount > 0.03 else np.zeros(ok.shape, 'f')
    (a2, H2) = matte(np.maximum(region, 0), skin1, (region > 0.6) & (dark > 0.5))
    (out['beard'], out['beard_color']) = (a2, H2)
    out['amount'] = amount
    (f, co, e) = flow(np.log(np.maximum(I @ light.GREY, 0.004)), seen | (sup > 0.3))
    out.update(flow=f.astype('f2'), coherence=co.astype('f2'), energy=e.astype('f2'), image=I.astype('f4'), skin_brow=skin0.astype('f4'), skin_beard=skin1.astype('f4'), region=region.astype('f4'), seen=seen, sup=sup.astype('f4'), B=B.astype('f4'))
    return out
