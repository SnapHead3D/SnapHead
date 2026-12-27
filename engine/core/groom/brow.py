"""Brows as single hairs"""
import numpy as np, cv2
from .grow import *
from core.wholehead import light

def tidy(a):
    """One piece per side"""
    out = np.zeros_like(a)
    for c in (np.s_[:, :640], np.s_[:, 640:]):
        (n, l) = cv2.connectedComponents((blur(a[c], 2.0) > 0.05).astype('u1'))
        w = np.bincount(l.ravel(), a[c].ravel(), n)
        w[0] = 0
        out[c] = a[c] * (l == w.argmax()) if n > 1 else 0
    return out

def clear(Z):
    """The opacity without the shade of the temple: hair is made of fine lines, shade is smooth"""
    a = Z['brow'].astype('f')
    E = blur(Z['energy'].astype('f'), 4)
    m = a > 0.3
    return tidy(a * ramp((E / max(float(np.median(E[m])), 1e-06) - 0.35) / 0.35)) if m.sum() > 50 else a

def sharpness(Z, a):
    """1 where the photo shows single brow hairs, 0 where it shows only a smooth shade: soft photo, powder or finely groomed brow"""
    m = a > 0.4
    k = light.GREY
    return float(ramp((np.median(Z['energy'][m].astype('f')) / max(float(np.log(max((Z['skin_brow'][m] @ k).mean(), 0.001) / max(Z['brow_color'] @ k, 0.001))), 0.3) - 0.003) / 0.009)) if m.sum() > 50 else 0.0
