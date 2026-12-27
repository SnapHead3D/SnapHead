import numpy as np, json
from scipy.interpolate import PchipInterpolator
(MU, MV, V0) = (0.19, 0.27, 300.0)
ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
ST = np.array([0, 0.25, 0.5, 0.75, 1.0])
BROW = {'inner': (13, 4, 26, 'mm', '眉头离鼻梁中线的距离'), 'outer': (58, 40, 74, 'mm', '眉尾离鼻梁中线的距离'), **{f'y{i}': (d, -16, 26, 'mm', f'眉毛中线高度，{t}') for (i, (d, t)) in enumerate(zip((2, 6, 9, 9, 3), ('眉头', '1/4 处', '正中', '眉峰 3/4 处', '眉尾')))}, **{f'w{i}': (d, 1, 20, 'mm', f'粗细，{t}') for (i, (d, t)) in enumerate(zip((8, 9, 8.5, 6, 2.5), ('眉头', '1/4 处', '正中', '眉峰 3/4 处', '眉尾')))}, **{f'd{i}': (d, 0, 1, '0-1', f'浓淡，{t}') for (i, (d, t)) in enumerate(zip((0.45, 0.75, 0.8, 0.7, 0.5), ('眉头', '1/4 处', '正中', '眉峰 3/4 处', '眉尾')))}, 'soft_top': (0.5, 0.1, 1.4, '倍半宽', '上沿虚化'), 'soft_low': (0.45, 0.1, 1.4, '倍半宽', '下沿虚化'), 'fade_in': (6, 1, 18, 'mm', '眉头由淡到浓的距离'), 'fade_out': (7, 1, 18, 'mm', '眉尾由浓到淡的距离'), 'a0': (76, 10, 110, '度', '毛的走向，眉头，0 为顺着眉毛往外，90 为竖直向上'), 'a1': (42, -10, 90, '度', '走向，1/4 处'), 'a2': (24, -20, 70, '度', '走向，正中'), 'a3': (8, -40, 50, '度', '走向，3/4 处'), 'a4': (-4, -50, 40, '度', '走向，眉尾'), 'lean': (20, -10, 50, '度', '上沿往下、下沿往上收拢的角度'), 'len0': (6, 2, 12, 'mm', '毛长，眉头'), 'len1': (8, 2, 14, 'mm', '毛长，中段'), 'len2': (6, 2, 12, 'mm', '毛长，眉尾'), 'width': (0.07, 0.03, 0.13, 'mm', '毛的直径'), 'mess': (4, 0, 40, '度', '每根毛偏离走向的程度'), 'bend': (0.13, 0, 1.2, '弧度', '每根毛自身的弯曲'), 'clump': (0.4, 0, 1, '0-1', '相邻几根收成一缕的程度'), 'contrast': (0.32, 0, 0.9, '倍', '每根毛深浅的差别'), 'amount': (1.0, 0.25, 2.0, '倍', '整条眉毛的浓淡'), 'tone': (1.0, 0.3, 3, '倍', '毛色明暗'), 'grey': (0, 0, 1, '0-1', '白毛比例'), 'stray': (0.03, 0, 0.5, '0-1', '又长又乱的散毛比例'), 'lift': (0.7, 0.1, 2.5, 'mm', '毛离开皮肤的高度'), 'powder': (0.3, 0, 0.9, '0-1', '毛下皮肤的底色，画过眉或毛很密时调高')}
SHAPE = [k for k in BROW if k in ('inner', 'outer', 'soft_top', 'soft_low', 'fade_in', 'fade_out') or (k[0] in 'ywd' and k[1:].isdigit())]
STYLE = [k for k in BROW if k not in SHAPE]
(LO, HI) = [np.array([BROW[k][i] for k in SHAPE], float) for i in (1, 2)]

def default():
    return {k: float(v[0]) for (k, v) in BROW.items()}

def grid(box, step=1, side=1, N=1280):
    (u, v) = np.meshgrid(np.arange(box[0], box[2], step), np.arange(box[1], box[3], step))
    return ((u + 0.5 - N / 2) * MU * side, (V0 - v) * MV)

def axis(p, X):
    t = (X - p['inner']) / max(p['outer'] - p['inner'], 5)
    q = np.clip(t, -0.08, 1.08)
    f = lambda c: PchipInterpolator(ST, [p[c + str(i)] for i in range(5)], extrapolate=True)(q)
    return (t, q, f)

def density(p, X, Y):
    (t, q, f) = axis(p, X)
    (c, w, d) = (f('y'), np.maximum(f('w'), 0.6) / 2, np.clip(f('d'), 0, 1))
    s = (Y - c) / w
    e = np.where(s > 0, p['soft_top'], p['soft_low'])
    L = p['outer'] - p['inner']
    m = 1 - ramp((np.abs(s) - 1 + e / 2) / e)
    return (d * m * ramp(t * L / p['fade_in'] * 0.5 + 0.5) * ramp((1 - t) * L / p['fade_out'] * 0.5 + 0.5), t, s)

def angle(p, X, Y):
    (t, q, f) = axis(p, X)
    (c, w) = (f('y'), np.maximum(f('w'), 0.6) / 2)
    s = np.clip((Y - c) / w, -1.4, 1.4)
    h = 0.5
    slope = (axis(p, X + h)[2]('y') - axis(p, X - h)[2]('y')) / (2 * h)
    a = np.interp(t, [0, 0.14, 0.38, 0.7, 1], [p[f'a{i}'] for i in range(5)])
    k = np.interp(t, [0, 0.15, 0.4, 1], [0.25, 0.7, 1, 0.8])
    return np.radians(a - p['lean'] * s * k) + np.arctan(slope)

def length(p, X):
    t = (X - p['inner']) / max(p['outer'] - p['inner'], 5)
    return np.interp(t, [0, 0.12, 0.45, 0.75, 1], [p['len0'], 0.5 * (p['len0'] + p['len1']), p['len1'], p['len1'], p['len2']])

def vec(p):
    return np.array([p[k] for k in SHAPE], float)

def put(p, x):
    return {**p, **dict(zip(SHAPE, map(float, x)))}
