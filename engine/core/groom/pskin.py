import numpy as np, cv2
from .grow import blur, ramp, N
from core.wholehead import light

def clean(base, a, zone):
    from .split import fill
    E = lambda w, h: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, h))
    I = light.linear(base.astype('f'))
    m = cv2.dilate(((blur(a, 1.2) > 0.05) | (zone > 0.04)).astype('u1'), E(19, 15))
    up = np.zeros((47, 21), 'u1')
    up[23:] = 1
    m = cv2.dilate(m, up)
    far = cv2.dilate(m, E(61, 45))
    L = np.log(np.maximum(I, 0.001))
    C = cv2.erode(cv2.dilate(L, E(9, 9)), E(9, 9))
    gap = blur((C - L).mean(-1), 1.0)
    rough = float(np.quantile(gap[60:170, 300:980], 0.9))
    thin = ramp((gap - max(0.1, 1.5 * rough)) / 0.12) * (far > 0)
    v = np.arange(N)[:, None]
    thin = thin * ramp((352 - v) / 10.0)
    J = np.exp(L * (1 - thin[..., None]) + C * thin[..., None])
    known = ((m == 0) & (far > 0)).astype('f')
    lum = J @ light.GREY
    ref = np.median(lum[(m == 0) & (far > 0) & (v < 300)])
    known *= ramp((lum / ref - 0.22) / 0.2)
    K = fill(np.where(known[..., None] > 0, J, 0), np.where(far > 0, known, 0))
    K = np.exp(blur(np.log(np.maximum(K, 0.001)), 5))
    hp = L - cv2.GaussianBlur(L, (0, 0), 9)
    has = m.any(0)
    t = np.where(has, m.argmax(0), 0).astype('f')
    u = np.arange(N)
    t = np.interp(u, u[has], t[has]) if has.any() else t
    t = cv2.GaussianBlur(t[None].astype('f'), (0, 0), 25)[0]
    row = np.abs(2 * t[None] - v - 1).astype('f')
    up = cv2.remap(hp, np.broadcast_to(u.astype('f'), row.shape).copy(), row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).clip(-0.45, 0.45)
    w = ramp(blur(m.astype('f'), 9) * 1.6 - 0.3)[..., None]
    return (J * (1 - w) + K * np.exp(up) * w, w[..., 0])
