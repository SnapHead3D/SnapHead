import numpy as np
ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
ZONES = ('lip', 'corner', 'soul', 'gap', 'chin', 'jaw', 'cheek', 'side', 'neck')
CN = dict(lip='唇上', corner='嘴角两侧', soul='唇下正中', gap='唇下两侧', chin='下巴', jaw='下颌', cheek='脸颊边缘', side='鬓角', neck='颏下')
BEARD = {**{f'd_{z}': (0, 0, 1, '0-1', f'浓淡，{CN[z]}') for z in ZONES}, **{f'l_{z}': (4, 0.4, 40, 'mm', f'毛长，{CN[z]}') for z in ('lip', 'soul', 'chin', 'jaw', 'side', 'neck')}, **{f'g_{z}': (0, 0, 1, '0-1', f'白毛比例，{CN[z]}') for z in ('lip', 'soul', 'chin', 'jaw', 'side')}, 'cheek_line': (0, -22, 22, 'mm', '脸颊上边界，正为更高'), 'cheek_soft': (12, 2, 30, 'mm', '脸颊边界由浓到无的宽度'), 'neck_line': (0, -25, 20, 'mm', '颏下边界，正为更低'), 'lip_width': (30, 16, 40, 'mm', '唇上胡半宽'), 'lip_top': (0, -8, 6, 'mm', '唇上胡上边界，正为更贴近鼻子'), 'part': (0, 0, 6, 'mm', '人中处的空隙'), 'chin_width': (24, 10, 40, 'mm', '下巴胡半宽'), 'chin_top': (0, -16, 10, 'mm', '下巴胡的上沿，负为更低'), 'soul_width': (10, 3, 20, 'mm', '唇下胡半宽'), 'soul_low': (0, -6, 12, 'mm', '唇下胡的下沿，正为更短'), 'white': (1, 0.4, 2.2, '倍', '白毛的亮度'), 'curl': (0, 0, 3.5, 'mm', '卷曲幅度'), 'wave': (9, 3, 30, 'mm', '卷曲一圈的长度'), 'mess': (12, 0, 60, '度', '走向散乱'), 'rise': (38, 5, 85, '度', '毛根离开皮肤的角度'), 'droop': (0.5, 0, 2, '倍', '往下垂'), 'width': (0.115, 0.03, 0.16, 'mm', '毛的直径'), 'clump': (0.25, 0, 1, '0-1', '成缕'), 'contrast': (0.3, 0, 0.9, '倍', '每根毛深浅差别'), 'tone': (1, 0.3, 3, '倍', '毛色明暗'), 'shade': (0.35, 0, 0.9, '0-1', '毛下皮肤的青色底'), 'detail': (0.45, 0, 1, '0-1', '叠加多少照片里的疏密')}

def default():
    return {k: float(v[0]) for (k, v) in BEARD.items()}

def line(z, p):
    return np.interp(z, [2, 14, 28, 42, 56, 72, 92, 110], [26, 20, 12, -2, -18, -31, -40, -44]) + p['cheek_line'] * np.interp(z, [10, 28, 75, 95], [0, 1, 1, 0])

def jawline(z):
    return np.interp(z, [0, 20, 60, 100], [-22, -54, -73, -89])

def weights(T, p):
    (x, y, z) = np.moveaxis(T, -1, 0)
    a = np.abs(x)
    front = ramp((z - 52) / 10)
    top = np.interp(a, [0, 10, 17, 24, 34, 42], [-12.5, -13, -14.5, -19, -27, -34]) + p['lip_top']
    cl = line(z, p)
    jl = jawline(z)
    W = {}
    W['lip'] = ramp((p['lip_width'] + 4 - a) / 6) * ramp((top + 1.5 - y) / 3) * ramp((y + np.interp(a, [22, 30], [37, 42])) / 4) * front * ramp((a - p['part'] + 2) / 2 if p['part'] > 0.3 else 1 + 0 * a)
    W['corner'] = ramp((a - 19) / 5) * ramp((41 - a) / 7) * ramp((-33 - y) / 5) * ramp((y + 62) / 7) * front
    W['soul'] = ramp((p['soul_width'] + 2 - a) / 4) * ramp((-40 - y) / 3) * ramp((y + 58 - p.get('soul_low', 0)) / 5) * front
    W['gap'] = ramp((26 - a) / 5) * ramp((a - p['soul_width'] + 2) / 4) * ramp((-41 - y) / 3) * ramp((y + 60) / 6) * front
    low = ramp((jl + 3 - y) / 8)
    W['chin'] = ramp((p['chin_width'] + 7 - a) / 14) * ramp((-54 + p['chin_top'] - y) / 6) * (1 - low)
    face = ramp((cl - y) / p['cheek_soft']) * (1 - W['lip']) * ramp((a - 20) / 9)
    s = ramp((44 - z) / 12)
    edge = 1 - ramp((cl - y - 12) / 8)
    W['cheek'] = face * edge * (1 - s) * (1 - low)
    W['jaw'] = face * (1 - edge) * (1 - s) * (1 - low) * ramp((a - p['chin_width'] + 9) / 14)
    W['side'] = face * s * ramp((z - 6) / 6) * (1 - low)
    W['neck'] = low * ramp((p['chin_width'] + 3 + 60 * float(ramp(max(p['d_jaw'], p['d_side']) / 0.2)) - a) / 9) * ramp((y - (jl - 16 - p['neck_line'])) / 8) * ramp((z - 7) / 7)
    goat = 1 - float(ramp(max(p['d_jaw'], p['d_side']) / 0.2))
    W['neck'] = W['neck'] * (1 - goat * (1 - ramp((z - 47) / 11)))
    return W

def mix(W, p, pre, names, floor=0.001):
    same = dict(corner='lip', soul='chin', gap='chin', cheek='jaw')
    q = [p[f'{pre}_{k}'] if f'{pre}_{k}' in p else p[f"{pre}_{same.get(k, 'jaw' if k != 'neck' else 'chin')}"] for k in names]
    s = sum((W[k] for k in names))
    return (sum((W[k] * v for (k, v) in zip(names, q))) / np.maximum(s, floor), s)

def share(W):
    s = sum(W.values())
    e = ramp(s / 0.65) / np.maximum(s, 0.001)
    return {k: v * e for (k, v) in W.items()}

def fields(T, p, lip=None):
    W = weights(T, p)
    q = share(W)
    d = sum((q[k] * p[f'd_{k}'] for k in ZONES))
    (L, _) = mix(W, p, 'l', ZONES)
    (g, _) = mix(W, p, 'g', ZONES)
    if lip is not None:
        d = d * ~lip
    return (d.astype('f'), np.maximum(L, 0.4).astype('f'), g.astype('f'), W)

def T_(d, l, g=0, **k):
    p = default()
    z = dict(zip(ZONES, d)) if not isinstance(d, dict) else d
    for q in ZONES:
        p['d_' + q] = float(z.get(q, 0))
    for (q, v) in zip(('lip', 'chin', 'jaw', 'side', 'neck'), l):
        p['l_' + q] = float(v)
    for q in ('lip', 'chin', 'jaw', 'side'):
        p['g_' + q] = float(g if np.isscalar(g) else g[('lip', 'chin', 'jaw', 'side').index(q)])
    p['l_soul'] = min(p['l_lip'] * 1.1, p['l_chin'])
    p['g_soul'] = p['g_chin']
    p.update({a: float(b) for (a, b) in k.items()})
    return p
TEMPLATES = {'胡茬': T_((0.3, 0.22, 0.25, 0.12, 0.3, 0.28, 0.15, 0.25, 0.26), (1.0, 1.0, 1.0, 1.0, 0.9), mess=22, rise=34, curl=0, shade=0.75, width=0.1, clump=0, cheek_soft=16), '重胡茬': T_((0.5, 0.4, 0.42, 0.25, 0.52, 0.5, 0.28, 0.45, 0.48), (2.4, 2.4, 2.4, 2.2, 1.8), mess=20, rise=32, shade=0.6, width=0.105, clump=0.05, cheek_soft=14), '唇上胡': T_((0.85, 0.1, 0, 0, 0, 0, 0, 0, 0), (7, 3, 3, 3, 3), mess=10, rise=30, shade=0.35, cheek_soft=10), '短唇上胡': T_(dict(lip=0.55, corner=0.12, soul=0.25), (1.8, 1.5, 1.2, 1.2, 1.2), mess=16, rise=30, shade=0.6, width=0.1, clump=0, cheek_soft=10), '山羊胡': T_(dict(lip=0.15, soul=0.5, chin=0.8, gap=0.2, neck=0.35), (3, 10, 4, 3, 6), mess=12, chin_width=20, chin_top=-6), '环口胡': T_(dict(lip=0.8, corner=0.75, soul=0.6, gap=0.3, chin=0.8, neck=0.3), (6, 7, 4, 3, 4), mess=12, chin_width=22), '唇上胡加山羊胡': T_(dict(lip=0.65, soul=0.5, chin=0.75, gap=0.12, neck=0.35), (6, 9, 4, 3, 6), mess=12, chin_width=22, chin_top=-6), '短络腮': T_((0.75, 0.65, 0.65, 0.35, 0.75, 0.75, 0.45, 0.65, 0.66), (5, 5, 4.5, 3.5, 3), mess=16, rise=36, shade=0.45, cheek_soft=12), '中络腮': T_((0.85, 0.8, 0.75, 0.5, 0.9, 0.88, 0.55, 0.8, 0.78), (8, 10, 8.5, 6, 6), mess=16, rise=42, shade=0.4, curl=0.5, wave=12, cheek_soft=12), '长络腮': T_((0.85, 0.85, 0.8, 0.6, 0.92, 0.9, 0.55, 0.85, 0.82), (11, 22, 15, 10, 14), mess=18, rise=45, shade=0.4, curl=1.0, wave=15, droop=0.9, cheek_soft=13), '卷曲络腮': T_((0.8, 0.7, 0.7, 0.4, 0.88, 0.85, 0.55, 0.8, 0.78), (6, 12, 9, 6, 8), mess=30, rise=52, shade=0.4, curl=1.3, wave=6.5, cheek_soft=10), '蓬乱长须': T_((0.8, 0.7, 0.65, 0.5, 0.85, 0.85, 0.6, 0.85, 0.78), (12, 18, 17, 16, 12), mess=32, rise=55, shade=0.3, curl=1.7, wave=13, droop=0.7, cheek_soft=14)}
