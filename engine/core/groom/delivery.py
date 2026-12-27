import struct, json, io, numpy as np
from PIL import Image
from .grow import tubes
from .follicles import hairs, compose, GROUPS
from hashlib import sha256

def mesh(h):
    return tubes(h['x'], h['no'], h['r'], h['c'])

def glb(src, png, hair):
    """The finished head with a new base color and one more mesh per group of hairs. Positions in m like the head."""
    b = src.read_bytes()
    k = struct.unpack('<I', b[12:16])[0]
    J = json.loads(b[20:20 + k])
    D = b[28 + k:]
    views = [D[q.get('byteOffset', 0):q.get('byteOffset', 0) + q['byteLength']] for q in J['bufferViews']]
    m = J['materials'][J['meshes'][0]['primitives'][0]['material']]
    i = J['textures'][m['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
    assert J['images'][i]['mimeType'] == 'image/png'
    views[J['images'][i]['bufferView']] = png
    J['materials'].append(dict(name='Facial hair', doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1], metallicFactor=0, roughnessFactor=0.62)))
    mat = len(J['materials']) - 1

    def add(a, target, kind, ctype, **kw):
        J['bufferViews'].append(dict(buffer=0, byteLength=a.nbytes, target=target))
        views.append(a.tobytes())
        J['accessors'].append(dict(bufferView=len(views) - 1, componentType=ctype, count=len(a) if kind != 'SCALAR' else a.size, type=kind, **kw))
        return len(J['accessors']) - 1
    for h in hair:
        (V, F, M, c) = mesh(h)
        V = (V / 1000).astype('<f4')
        at = dict(POSITION=add(V, 34962, 'VEC3', 5126, min=V.min(0).tolist(), max=V.max(0).tolist()), NORMAL=add((M / np.linalg.norm(M, axis=1, keepdims=True)).astype('<f4'), 34962, 'VEC3', 5126), COLOR_0=add(np.c_[np.rint(c * 65535), np.full(len(c), 65535)].astype('<u2'), 34962, 'VEC4', 5123, normalized=True))
        J['meshes'].append(dict(name=h['name'], primitives=[dict(attributes=at, indices=add(F.astype('<u4').ravel(), 34963, 'SCALAR', 5125), material=mat)]))
        J['nodes'].append(dict(name=h['name'], mesh=len(J['meshes']) - 1))
        s = J['scenes'][J.get('scene', 0)]['nodes']
        (J['nodes'][s[0]]['children'] if len(s) == 1 and 'children' in J['nodes'][s[0]] else s).append(len(J['nodes']) - 1)
    off = 0
    body = []
    for (q, x) in zip(J['bufferViews'], views):
        x = x + b'\x00' * (-len(x) % 4)
        q['byteOffset'] = off
        q['byteLength'] = len(x) if q.get('target') else len(x) - 0
        off += len(x)
        body.append(x)
    J['buffers'] = [dict(byteLength=off)]
    j = json.dumps(J, ensure_ascii=False, separators=(',', ':')).encode()
    j += b' ' * (-len(j) % 4)
    return struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + off, len(j), 1313821514) + j + struct.pack('<II', off, 5130562) + b''.join(body)
LAMPS = np.array([[-3, 5, 4], [4, 1, 3], [1, 3, -4]], float)

def strands(hair, count, k=6, width=0.1):
    """The same hairs for the strand view of the Studio, one hair per guide"""
    from core.wholehead import light
    (P, C, L, T) = ([], [], [], [])
    for h in hair:
        s = np.linspace(0, h['x'].shape[1] - 1, k)
        i = np.minimum(s.astype(int), h['x'].shape[1] - 2)
        u = (s - i)[None, :, None]
        mix = lambda a: a[:, i] * (1 - u) + a[:, i + 1] * u
        (x, c, no) = (mix(h['x']), mix(h['c']), mix(h['no']))
        no = no / np.linalg.norm(no, axis=-1, keepdims=True)
        D = LAMPS / np.linalg.norm(LAMPS, axis=1, keepdims=True)
        lit = np.clip((no @ D.T + 0.25) / 0.75, 0.02, 1)
        sky = np.clip(0.62 + 0.38 * no[..., 1:2], 0.25, 1)
        P.append(x)
        C.append(light.coded(c))
        L.append(np.concatenate([sky, lit], -1))
        T.append(np.repeat(h['r'][:, None] * 2 / width, k, 1))
    (P, C, L, T) = map(np.concatenate, (P, C, L, T))
    n = len(P)
    assert n <= 32000 and np.abs(P).max() < 327, n
    q = lambda a, t: np.rint(a).astype(t).tobytes()
    data = struct.pack('<4sIIII8f', b'HBF5', n, k, 1, count, 0.0, 0.0, 0.0, width * 1.1, 1.3, 0.03, 0.3, 0.45) + q(P * 100, '<i2') + q(C.clip(0, 255), 'u1') + q(L.clip(0, 1) * 255, 'u1') + q(np.full((n, k), 128), 'u1') + q((T * 170).clip(0, 255), 'u1') + b'\xff' * count
    data += bytes(-len(data) % 3072)
    return Image.fromarray(np.frombuffer(data, 'u1').reshape(-1, 1024, 3))

def dig(data):
    return sha256(data).hexdigest()

def save_json(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n')

def state_digest(a):
    h = sha256()
    for k in ['id', 'x', 'no', 'r', 'c', 'face', 'w']:
        if k in a:
            h.update(a[k].tobytes())
    return h.hexdigest()

def bake_skin(raw, clean, zones, edit):
    final = raw.copy()
    area = final[:len(zones), :zones.shape[1]]
    for (k, e) in edit.items():
        ix = zones == GROUPS.index(k)
        opacity = min(1.0, e.get('density', 1))
        if opacity < 1.0:
            area[ix] = np.rint(area[ix] * opacity + clean[ix] * (1 - opacity)).astype('u1')
    return final

def check_glb(data, hair):
    if data[:4] != b'glTF' or len(data) != struct.unpack_from('<I', data, 8)[0]:
        raise ValueError('GLB header mismatch')
    length = struct.unpack_from('<I', data, 12)[0]
    j = json.loads(data[20:20 + length])

    def attr(m, k):
        ac = j['accessors'][m['attributes'][k]]
        view = j['bufferViews'][ac['bufferView']]
        return np.frombuffer(data, '<f4', ac['count'] * 3, 28 + length + view['byteOffset']).reshape(-1, 3)
    checks = {}
    if not hair:
        return checks
    for (node, h) in zip(j['meshes'][-len(hair):], hair, strict=True):
        if node['name'] != h['name']:
            raise ValueError('Mesh order')
        m = node['primitives'][0]
        v = attr(m, 'POSITION').reshape(*h['x'].shape[:2], 3, 3)
        err = np.abs(v.mean(2) * 1000 - h['x']).max()
        normals = attr(m, 'NORMAL')
        norm = np.linalg.norm(normals, axis=1)
        if not np.isfinite(err) or err > 0.00012 or (not np.allclose(norm, 1.0, atol=0.0001)):
            raise ValueError((node['name'], err, 'GLB geometry invalid'))
        checks[node['name']] = round(float(err), 7)
    return checks

def preview(hair, count, stations=9):
    total = sum((len(h['x']) for h in hair))
    if total > 32000:
        raise ValueError(f'{total} fibers exceed single-viewer limit')
    width = 0.24
    if any((float(h['r'].max()) > 0.179999 for h in hair)):
        raise ValueError('diameter too large for fixed preview encoding')
    img = strands(hair, count, stations, width=width)
    raw = img.tobytes()
    positions = np.frombuffer(raw, '<i2', total * stations * 3, 52).reshape(total, stations, 3)
    if not np.allclose(positions[:, 0] * 0.01, np.concatenate([h['x'][:, 0] for h in hair]), atol=0.0051):
        raise ValueError('Studio roots out of range')
    return img

def package(root, bank, base, clean, zones, edits, dst, save_preview=True):
    active = compose(bank, edits)
    hair = hairs(active)
    skin = bake_skin(base, clean, zones, edits)
    b = io.BytesIO()
    Image.fromarray(skin).save(b, 'PNG', compress_level=3)
    tex = b.getvalue()
    data = glb(root / 'skin/skin.glb', tex, hair)
    errors = check_glb(data, hair)
    attributes = {}
    for (g, a) in active.items():
        attributes[g] = dict(sha=state_digest(a), count=len(a['id']))
    receipt = dict(controls=edits, groups=attributes, glb_sha=dig(data), texture_sha=dig(tex), readback_mm=errors)
    if save_preview:
        with np.load(root / 'head/form.npz') as m:
            count = len(m['new'])
        slots = {}
        for (k, z) in bank.items():
            layer = {q: z[q].copy() for q in ('id', 'x', 'r', 'no', 'c')}
            layer['r'].fill(0)
            ix = np.searchsorted(layer['id'], active[k]['id'])
            for attr in ('x', 'r', 'no', 'c'):
                layer[attr][ix] = active[k][attr]
            slots[k] = layer
        img = preview(hairs(slots), count)
        img.save(dst / 'strands.png', compress_level=2)
        receipt['strands_sha'] = dig((dst / 'strands.png').read_bytes())
    (dst / 'face.glb').write_bytes(data)
    (dst / 'base.png').write_bytes(tex)
    return receipt
