import json
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.ndimage import distance_transform_edt
from core.mesh.render import head, look, draw, read, sha
from core.relight.field import grain, ramp
from core.skin.material import measure

from . import visibility

N = 1280


def chart(tile, v, extra):
    m = head.model()
    (uv, f) = look.mapping()
    keep = (m.owner >= 9230 * tile) & (m.owner < (11144 if tile else 9230))
    u = f[keep]
    ids = np.zeros(len(uv), int)
    ids[u] = m.T[keep]
    assert np.array_equal(ids[u], m.T[keep])
    p = np.c_[draw.uvpix(uv - [tile, 0], N), np.zeros(len(uv))]
    (q, z) = draw.raster(p, u, (N, N), np.c_[v, extra][ids], both=True)
    return (q, z > -1)


def pad(img, ok):
    (i, j) = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return img[i, j]


def smooth(v, observed, w, anchor):
    f = head.model().skin
    n = f.max() + 1
    e = np.unique(
        np.sort(np.vstack([f[:, [i, (i + 1) % 3]] for i in range(3)]), 1), axis=0
    )
    (a, b) = e.T
    wt = 1 / np.maximum(1, np.linalg.norm(v[a] - v[b], axis=1))
    M = coo_matrix((wt, (a, b)), (n, n)).tocsr()
    M = M + M.T
    w = w[:n, None]
    L = diags(M.sum(1).A1 * 5 + 0.018 + w[:, 0]) - M * 5
    result = spsolve(L, w * np.clip(observed[:n] - anchor, -38, 38))
    return np.pad(result, ((0, len(v) - n), (0, 0)))


def make(k, dest, inputs=None, *, replay=None):
    dest.mkdir(parents=True, exist_ok=True)
    from . import eyes, tone as regional

    v, src, name, path, recipe = inputs
    m = head.model()
    rgb = np.asarray(Image.open(path))
    d = head.detect(rgb)
    cam = np.asarray(recipe["cam"])
    d.update(v=np.load(src / "original.npz")["v"], cam=cam)
    # A texture replay is already bound to the full original by the verified
    # project manifest. Do not infer new landmark positions or iris UVs.
    if replay is not None:
        d["p"] = replay["p"]
        if not np.array_equal(cam, replay["cam"]):
            raise ValueError("camera binding differs")
    # Recompute historical coverage for comparison only.
    material = look.material(rgb, d, {}, None, N=N)
    original = np.asarray(Image.open(src / "skin.png"))
    if replay is None and not np.array_equal(original, material["clean"]):
        raise ValueError("source texture changed")
    sample, mask, confidence, safe, proof = visibility.project(
        rgb, d, head, look, draw, N
    )
    Image.fromarray(safe.astype("u1") * 255).save(dest / "source-valid.png")
    lids = [eyes.LIDS[eye["center"]] for eye in eyes.EYES]
    seen, shown = regional.measure(rgb, d["p"], safe, lids)
    colour, eye_report = eyes.sample(rgb, d["p"], shown)
    eye_report["blend"] = {
        k: round(float(x), 3) for k, x in d.get("blend", {}).items() if k.startswith(("eye", "mouthSmile"))
    }
    (dest / "eyes.json").write_text(json.dumps(eye_report))
    eye = look.eye_uv(d) if replay is None else replay["eyes"]
    np.savez_compressed(
        dest / "evidence.npz",
        eyes=eye[: len(v)],
        p=d["p"],
        cam=cam,
        iris=colour["iris"],
        white=colour["white"],
    )
    q, ok = chart(0, v, np.zeros((len(v), 1)))
    x, y, z = q[:, :, :3].transpose(2, 0, 1)
    trusted = (
        (mask == 255)
        & (z > 66)
        & (np.abs(x) < 56)
        & (
            ((np.abs(x) > 24) & (y > -4) & (y < 20))
            | ((np.abs(x) < 38) & (y > 57) & (y < 79))
        )
    )
    if trusted.sum() <= 500:
        raise ValueError("Not enough visible skin to establish a base colour")
    anchor = np.percentile(sample[trusted], 51, axis=0).astype("f")
    # Preserve protected features even where the eyelid or oral mask was inpainted.
    mid = (
        ramp((z - 52) / 32)
        * ramp((84 - y) / 24)
        * ramp((y + 79) / 27)
        * ramp((63 - abs(x)) / 18)
    )
    direct = (mask == 255) | (mask == 120)
    # Exterior support measured inside the photo footprint, excluding internal holes.
    padded = np.pad((~direct).astype("uint8"), 1, constant_values=1)
    cv2.floodFill(padded, None, (0, 0), 2)
    dist = cv2.distanceTransform((padded[1:-1, 1:-1] != 2).astype("u1"), cv2.DIST_L2, 5)
    w = ramp((dist - 4) / 145) * ramp((z - 36) / 34) * ramp((y + 90) / 25)
    feature = ramp((1 - ((abs(x) - 31) / 26) ** 2 - ((y - 39) / 24) ** 2) * 3)
    feature = np.maximum(feature, ramp((1 - (x / 39) ** 2 - ((y + 32) / 18) ** 2) * 3))
    feature = np.maximum(feature, ramp((1 - (x / 19) ** 2 - ((y + 4) / 20) ** 2) * 3))
    w = np.maximum(w, mid * feature) * ok * confidence
    # Robust low frequencies only. No geometric displacement uses these signals.
    valid = (mask == 255) & (z > 58) & (y > -55) & (feature < 0.12)
    weight = valid.astype("f") * ramp((sample.mean(-1) / anchor.mean() - 0.44) / 0.35)

    def blur(img):
        a = cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(a, (0, 0), 13), (N, N))

    low = (blur(weight[:, :, None] * sample) + 0.04 * anchor) / (
        blur(weight)[:, :, None] + 0.04
    )
    diff = np.clip(anchor - low, -45, 45)
    corrected = sample + diff * (0.67 - 0.23 * feature)[:, :, None]
    # Sample the smoothed observations once at the vertices for diffusion.
    uv, ft = look.mapping()
    sel = m.owner < 9230
    pix = draw.uvpix(uv[ft[sel].ravel()], N).round().astype(int)
    sidx = m.T[sel].ravel()
    obs = np.zeros_like(v)
    mass = np.zeros(len(v))
    i, j = pix.T
    obs[sidx] = anchor + 0.5 * (low[j, i] - anchor)
    mass[sidx] = weight[j, i] * w[j, i]
    field = smooth(v, obs, mass, anchor)
    # Fade the broader color before the fine frequencies. This preserves
    # photographed skin texture (and brows) across the long transition.
    fine_weight = np.maximum(
        w, ramp((dist - 3) / 44) * ramp((z - 42) / 33) * ramp((y + 90) / 22) * ok
    )
    fine_weight = np.maximum(w, fine_weight * confidence)
    detail = visibility.detail(sample, confidence)
    # Only fill unsupported feature areas from the corresponding side. Support stays zero.
    opposite, inferred, soft, tone = visibility.symmetric(
        corrected, confidence, ok, feature, mid, x, y, z, anchor, mask == 120
    )
    lip = visibility.lip_fill(head, look, draw, proof, confidence, opposite + soft)
    proof["missing_lip_texels"] = int((lip > 0.5).sum())
    proof["risk"] = (
        "review"
        if proof["fallback"]
        or proof["usable"] < 0.82 * proof["available"]
        or abs(cam[2, 0] / head.scale(cam)) > 0.55
        else "inspect"
    )
    proof["algorithm"] = {
        p: sha(Path(__file__).with_name(p)) for p in ("atlas.py", "visibility.py")
    }
    proof["tone_texels"] = int((soft > 0.10).sum())
    proof["symmetry_texels"] = int((opposite > 0.5).sum())
    Image.fromarray(look.byte((opposite + soft) * 255)).save(dest / "symmetry.png")
    Image.fromarray(look.byte(confidence * 255)).save(dest / "observed.png")
    tiles = []
    marks = []
    for tile in range(2):
        surf, inside = chart(tile, v, np.c_[field, m.V[: len(v)]])
        x, y, z = surf[:, :, :3].transpose(2, 0, 1)
        ratio, used = regional.gain(surf[:, :, 6:9], anchor, seen)
        noise = grain(surf[:, :, :3]) * 0.61 * regional.strength(anchor)
        prior = (anchor + surf[:, :, 3:6]) * ratio + noise
        proof["tone"] = dict(seen=seen, used=used)
        fac = np.zeros_like(w) if tile else w
        full = look.blend(prior, corrected, fac)
        if not tile:
            full += (fine_weight - w)[:, :, None] * (detail - noise)
            full += opposite[:, :, None] * (inferred - prior)
            full += soft[:, :, None] * (tone - prior + noise)
            if "lip_tone" in proof:
                full += lip[:, :, None] * (
                    np.asarray(proof["lip_tone"]) - prior + noise
                )
        col = look.byte(full)
        tiles.append(pad(col, inside))
        marks.append(
            look.byte((fac if tile else np.maximum(fac, 0.52 * fine_weight)) * 255)
        )
    new = np.concatenate(tiles, axis=1)
    for tag, im in [("skin", new), ("support", np.hstack(marks)), ("coverage", mask)]:
        Image.fromarray(im).save(dest / (tag + ".png"))
    stats = dict(
        anchor=anchor.tolist(),
        direct_texels=int((w > 0.95).sum()),
        prior_texels=int((w <= 0.05).sum()),
        source=proof,
        before=measure(
            original, material["mask"], material["skin"].round().astype("u1")
        ),
        after=measure(tiles[0], mask, anchor.round().astype("u1")),
    )
    return stats
