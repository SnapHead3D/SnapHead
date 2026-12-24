"""Prepare further photos of the same person and find the one head that agrees with all of them."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from core.gnm_compare.inputs import read, sha, write
from core.wholehead import show
from core.wholehead.lower import SKIN
from . import paint, place, shape, solve

MISMATCH = 0.005  # Landmark error as a share of the head size. Good sets stay below 0.002.
LOOSE = 0.003
FRONTAL = 15  # Degrees. Smaller differences do not matter for the choice of the main photo.
LOST = "No head found. Use a photo that shows the whole head."
STATE = ("expression", "rotations", "translation", "zoom")
CAGE = 24591
BACKGROUND = (30, 35, 43)
OTHER = "Does not fit together with the main photo. Use a sharp photo of the same person with a similar expression."
CHECK = "Fits less well than usual. Compare it with the head in photo_review."
FIRST = "Photo {} is more frontal. Put it first for a better face."


def predict(folder, name, photo):
    """Landmarks and full-head prediction for one photo. Side views go in whole, because face croppers fail on them."""
    (folder / "photos" / name).mkdir(parents=True)
    path = folder / "photos" / name / "source.png"
    with Image.open(photo) as f:
        if f.format == "MPO":
            f.seek(0)
        im = ImageOps.exif_transpose(f).convert("RGB")
    im.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    im.save(path)
    write(path.with_name("input.json"), dict(path=str(path), sha=sha(path)))
    libraries = str(Path("predict/lib").resolve()) if sys.platform == "linux" else ""
    with (folder / (name + ".log")).open("w") as log:
        done = subprocess.run(
            [str(Path("predict/bin/python3.12").resolve()), "-X", "utf8", "-IB", "predict.py", str(folder), name],
            env=dict(os.environ, JAX_PLATFORMS="cpu", LD_LIBRARY_PATH=libraries),
            stdout=log,
            stderr=log,
            timeout=900,
        )
    return done.returncode == 0 and (folder / "donors" / name / "raw.npz").is_file()


def build(photos, base, dest):
    """photos: further photos in the order given. base: the finished fit of the main photo."""
    dest = dest.resolve()
    (dest / "donors").mkdir(parents=True)
    names = [f"photo-{i}" for i in range(2, len(photos) + 2)]
    with ThreadPoolExecutor(2) as pool:
        found = list(pool.map(lambda job: predict(dest, *job), zip(names, photos)))
    main = solve.View(base / "gain/donors/photo")
    rows = [dict(photo=1, used=True)] + [
        dict(photo=i, used=ok, **({} if ok else dict(reason=LOST))) for i, ok in enumerate(found, 2)
    ]
    views = {n: solve.View(dest / "donors" / n) for n, ok in zip(names, found) if ok}
    while True:
        everyone = [main, *views.values()]
        identity, error = solve.solve(everyone)
        worst = int(np.argmax(error))
        if not views or max(error) < MISMATCH:
            break
        # Leave out the photo that fits worst and start again from the predictions.
        name = list(views)[max(worst - 1, 0)]
        rows[int(name.split("-")[1]) - 1].update(used=False, reason=OTHER)
        del views[name]
        main = solve.View(base / "gain/donors/photo")
        views = {n: solve.View(dest / "donors" / n) for n in views}
    states = {}
    used = []
    for name, view, e in zip(["photo-1", *views], everyone, error):
        row = rows[int(name.split("-")[1]) - 1]
        row.update(error=round(e, 5), turned=round(heading(view)), focal=round(float(np.exp(view.zoom)), 2))
        used.append(row)
        if e > LOOSE:
            row.update(hint=CHECK)
        for key, value in zip(STATE, view.state()):
            states[f"{name}/{key}"] = value
    best = min(used, key=lambda row: abs(row["turned"]))
    if abs(best["turned"]) + FRONTAL < abs(rows[0]["turned"]):
        rows[0].update(hint=FIRST.format(best["photo"]))
    np.savez_compressed(dest / "shared.npz", identity=identity, **states)
    write(dest / "photos.json", rows)
    return rows


def heading(view):
    """Degrees that the face is turned away from the camera, seen from above. Negative to the left of the image."""
    m = solve.model()
    head = solve.chain(m, view.rotations, m["joints"])[0][m["joint_names"].index("head")]
    ahead = view.extrinsics[:, :3] @ head @ np.array([0.0, 0.0, 1.0])
    return float(np.degrees(np.arctan2(ahead[0], -ahead[2])))


def load(folder, base):
    """The shared identity with every photo that supports it. None if only the main photo is left."""
    rows = read(folder / "photos.json")
    names = [f"photo-{row['photo']}" for row in rows if row["used"]]
    if len(names) < 2:
        return None
    data = np.load(folder / "shared.npz")
    views, images = [], []
    for name in names:
        first = name == "photo-1"
        view = solve.View(base / "gain/donors/photo" if first else folder / "donors" / name)
        e, r, t, zoom = [data[f"{name}/{key}"] for key in STATE]
        view.restore((e, r, t, float(zoom)))
        path = base / "gain/source.png" if first else folder / "photos" / name / "source.png"
        views.append(view)
        images.append(np.asarray(Image.open(path).convert("RGB")))
    return dict(identity=data["identity"], names=names, views=views, images=images, rows=rows)


def color(several, atlas, support, v):
    tie = place.bind(v[:SKIN], v[:SKIN], several["identity"])
    atlas, support, notes = paint.apply(
        atlas, support, several["images"], several["views"], tie, several["identity"], v[:CAGE]
    )
    rows = {f"photo-{row['photo']}": dict(row) for row in several["rows"]}
    for name, note in zip(several["names"], notes):
        rows[name].update(note)
    return atlas, support, list(rows.values())


def compare(several, v, f, tc, image, dest, height=764):
    """Each photo next to the finished head in the same pose and lens."""
    tie = place.bind(v, v[:SKIN], several["identity"])
    tiles = []
    for photo, view in zip(several["images"], several["views"]):
        p, q = place.into(tie, view, several["identity"])
        low, high = p[:SKIN, :2].min(0), p[:SKIN, :2].max(0)
        s = height / (high - low)[1] / 1.12
        width = int(round((high - low)[0] * s * 1.12))
        M = np.c_[np.eye(2) * s, np.array([width, height]) / 2 - s * (low + high) / 2]
        P = np.c_[p[:, :2] * s + M[:, 2], -1000 * p[:, 2]]
        normals = show.head.normals(q * [1, -1, -1], f)
        tiles.append(cv2.warpAffine(photo, M, (width, height), flags=cv2.INTER_AREA, borderValue=BACKGROUND))
        tiles.append(np.asarray(show.shade(P, normals, f, tc, image, (height, width))))
    Image.fromarray(np.hstack(tiles)).save(dest, quality=94)
