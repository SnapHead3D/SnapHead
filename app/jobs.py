"""Local, immutable revision inputs with resumable, isolated inference stages."""

import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = (
    (ROOT / "VERSION").read_text().strip()
    if (ROOT / "VERSION").is_file()
    else "unknown"
)
FORMATS = ("glb", "obj", "fbx", "usdz")
# Releases whose projects use the same engine and file layout.
COMPATIBLE = ("0.1.0", "0.2.0", "0.2.1", "0.2.2", "0.3.0", "0.4.0", "0.5.0", VERSION)
MOST_PHOTOS = 5
VIEWS = (
    "review",
    "compare",
    "close",
    "lower",
    "front",
    "turn",
    "profile",
    "back",
    "clay",
    "oblique",
    "eye",
    "mouth",
    "photos",
)
HOME = (
    Path(os.environ.get("SNAPHEAD_HOME", Path.home() / ".local/share/snaphead"))
    .expanduser()
    .resolve()
)
STORE = HOME / "projects"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda: f.read(1048576), b""):
            h.update(data)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, o):
    tmp = p.with_name("." + secrets.token_hex(10))
    tmp.write_text(
        json.dumps(o, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


def project(key):
    require(
        isinstance(key, str) and re.fullmatch(r"h-[0-9a-f]{16}", key),
        "Invalid project ID",
    )
    p = STORE / key
    require(p.is_dir() and not p.is_symlink(), "Project not found")
    return p


def revision(p, key):
    require(
        isinstance(key, str) and re.fullmatch("v[0-9]{3,6}", key), "Invalid revision"
    )
    path = p / key
    require(path.is_dir() and not path.is_symlink(), "Unknown revision")
    return path


def sliders():
    """Every slider by name, with its range in millimeters. Some also exist for one side of the person."""
    table = {}
    for name, row in load(ROOT / "engine/resources/sliders.json").items():
        share = 0.5 if row.get("sides") == "half" else 1
        table[name] = dict(
            does=row["does"],
            range=[-row["most"], row["most"]],
            just_visible=row["just_visible"],
            clearly_visible=row["clearly_visible"],
        )
        if "sides" in row:
            table[name]["one_side"] = dict(
                names=[name + "-left", name + "-right"],
                range=[-row["most"], row["most"]],
                just_visible=share * row["just_visible"],
                clearly_visible=share * row["clearly_visible"],
            )
    return table


def ranges():
    """Largest change of every slider name, sides included."""
    most = {}
    for name, row in sliders().items():
        for key in [name, *row.get("one_side", {}).get("names", [])]:
            most[key] = row["range"][1]
    return most


def acquire(folder, filename=".lock"):
    f = (folder / filename).open("a+b")
    f.seek(0)
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise ValueError("Busy, query status first") from None
    return f


def working(rev):
    """Whether a worker holds the revision. Needs read access only, so sandboxed agents can poll."""
    try:
        with (rev / ".lock").open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def tree(path):
    result = {}
    for f in sorted(path.rglob("*")):
        require(not f.is_symlink(), "Unexpected symlink")
        if f.is_file():
            result[str(f.relative_to(path))] = sha(f)
    require(result, "Missing stage " + path.name)
    return result


STYLES = ("auto", "none", "stubble", "heavy", "moustache", "goatee", "circle", "short", "full", "long", "curly")
PARAMS = {"density": (0., 1.35), "length": (.5, 1.45), "diameter": (.55, 1.6),
          "tone": (.45, 1.8), "angle": (-22., 22.), "warmth": (-.35, .35)}


def verify(rev, final=True):
    p = rev.parent
    state = load(rev / "status.json")
    require(state["plan"] == sha(rev / "plan.json"), "Changed plan")
    plan = load(rev / "plan.json")
    require(
        plan["version"] in COMPATIBLE and plan["photo"] == sha(p / "input"),
        "Wrong release or photo",
    )
    for i, digest in enumerate(plan.get("more_photos", []), 2):
        require(digest == sha(p / f"input-{i}"), f"Photo {i} has changed")
    if final:
        require(state["state"] == "ready", "Revision is not ready")
    for stage, files in state["completed"].items():
        require(
            stage in ("crop", "vector", "views", "head", "skin", "groom", "preview", "check"),
            "Unknown stage",
        )
        if stage != "check":
            require(tree(rev / stage) == files, stage + " has changed")
    if final:
        require(set(state["completed"]) == set(stages(rev)), "Incomplete output")
        require(
            sha(rev / "skin/skin.glb")
            == load(rev / "skin/receipt.json")["model"]["export"],
            "Wrong export",
        )
        if "groom" in state["completed"]:
            info = load(rev / "groom/receipt.json")
            require(info["glb_sha"] == sha(rev / "groom/face.glb")
                    and info["source"] == sha(rev / "skin/skin.glb")
                    and info["controls"] == plan["groom"], "Wrong facial hair or controls")
    return plan


def stages(rev):
    plan = load(rev / "plan.json")
    tail = (["groom"] if "groom" in plan else []) + ["preview"]
    if plan.get("sliders") or ("groom" in plan and plan.get("parent")):
        return ["head", "skin"] + tail
    # Later versions reuse the prepared photos of the first one.
    first = rev.name == "v001"
    several = first and plan.get("more_photos")
    return (
        (["crop"] if first else [])
        + ["vector"]
        + (["views"] if several else [])
        + ["head", "skin", "check"] + tail
    )


def preview(rev, view):
    require(view in VIEWS, "Invalid view")
    if view == "photos":
        return rev / "preview/photos.jpg"
    if view in ("clay", "oblique", "eye", "mouth"):
        return rev / "head" / ("whole-" + view + ".png")
    return rev / "preview" / (view + (".jpg" if view in ("review", "compare", "close", "lower") else ".png"))


def status(project_id, version=None):
    p = project(project_id)
    meta = load(p / "project.json")
    rev = revision(p, version or meta["latest"])
    s = load(rev / "status.json")
    label = s["state"]
    if label == "running":
        if not working(rev):
            s = load(rev / "status.json")
            label = "interrupted" if s["state"] == "running" else s["state"]
    plan = load(rev / "plan.json")
    result = dict(
        project=p.name,
        version=rev.name,
        state=label,
        selected=meta["selected"],
        latest=meta["latest"],
        parent=plan["parent"],
        stage=s["stage"],
        completed=list(s["completed"]),
        timing_s=s["seconds"],
        log=str(rev / "run.log"),
    )
    if s.get("error"):
        result["error"] = s["error"]
    if label == "ready":
        result.update(
            model=str(rev / "skin/skin.glb"),
            review=str(preview(rev, "review")),
            sha256=s["completed"]["skin"]["skin.glb"],
            visual_review="required",
        )
        if "groom" in s["completed"]:
            info = load(rev / "groom/receipt.json")
            result.update(model=str(rev / "groom/face.glb"),
                          sha256=s["completed"]["groom"]["face.glb"],
                          groom=dict(style=info["style"], automatic=info["automatic"],
                                     groups={k:v["count"] for k,v in info["groups"].items()},
                                     controls=info["controls"], brows=info["brows"],
                                     requested=info["requested"], evidence=info.get("reason"),
                                     observations=info.get("observations",{}),
                                     review=["brow symmetry"] if info["brows"].get("inferred") or
                                     any(s.get("symmetry_weight",0)>.5 or s.get("residual") is None
                                         for s in info["brows"].get("side",{}).values()) else []))
        for view in ("compare", "close", "lower"):
            if preview(rev, view).is_file():
                result[view] = str(preview(rev, view))
        if plan.get("sliders"):
            result["sliders"] = plan["sliders"]
            result.update(load(rev / "head/sliders.json"))
        photos = rev.parent / "v001/views/photos.json"
        if photos.is_file():
            keys = ("photo", "used", "reason", "hint")
            result["photos"] = [{k: row[k] for k in keys if k in row} for row in load(photos)]
            if preview(rev, "photos").is_file():
                result["photo_review"] = str(preview(rev, "photos"))
    return result


def inspect(project_id, version=None):
    if not version:
        version = load(project(project_id) / "project.json")["selected"]
    r = status(project_id, version)
    rev = revision(project(project_id), r["version"])
    verify(rev)
    made = rev if (rev / "vector").is_dir() else rev.parent / "v001"
    report = load(made / "vector/decision.json")["advice"]
    used = rev / "head/photos.json"
    if used.is_file():
        r["photos"] = load(used)
    return dict(
        **r,
        views={k: str(preview(rev, k)) for k in VIEWS if preview(rev, k).is_file()},
        scope=("Static head with separate eyebrows and eyelashes" +
               (", plus a beard." if r["groom"]["style"] != "none" else ".") +
               " No scalp hairstyle or accessories.") if "groom" in r else report["scope"],
        checks=report["checks"],
        neutral=load(rev / "head/detail.json"),
        warning=report["warning"] + (" Review the fitted facial hair in close, lower and turn." if "groom" in r else ""),
    )


def history(project_id):
    p = project(project_id)
    return [
        status(project_id, x.name)
        for x in sorted(p.glob("v[0-9]*"))
        if (x / "status.json").is_file()
    ]


def select(project_id, version, expected):
    p = project(project_id)
    with acquire(p):
        meta = load(p / "project.json")
        require(meta["selected"] == expected, "Selection changed, refresh history")
        verify(revision(p, version))
        meta["selected"] = version
        meta["history"].append([time.time(), version])
        write(p / "project.json", meta)
    return status(project_id, version)


def export(project_id, version=None, output=None, format=None):
    p = project(project_id)
    rev = revision(p, version or load(p / "project.json")["selected"])
    verify(rev)
    if format is None:
        format = Path(output).suffix[1:].lower() if output else "glb"
    require(format in FORMATS, "Choose an output format: " + ", ".join(FORMATS))
    dst = (
        Path(output).expanduser().absolute()
        if output
        else p / "exports" / (rev.name + "." + format)
    )
    require(dst.suffix.lower() == "." + format, f"Expected .{format} output")
    if output:
        require(
            not dst.resolve().is_relative_to(STORE),
            "Use an output outside the project store",
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    result = dict(file=str(dst), format=format, version=rev.name)
    if format == "glb":
        src = rev / ("groom/face.glb" if "groom" in load(rev / "plan.json") else "skin/skin.glb")
        if output or not dst.exists():
            with src.open("rb") as inp, dst.open("xb") as out:
                shutil.copyfileobj(inp, out)
        require(
            not dst.is_symlink() and sha(dst) == sha(src), "Export verification failed"
        )
    else:
        result.update(polygons(rev, dst, format, bool(output)))
    return dict(**result, sha256=sha(dst), bytes=dst.stat().st_size)


def polygons(rev, dst, format, exclusive):
    """Write a quad-dominant mesh and any companion files next to it."""
    # Material and scene files refer to their neighbors by name, so avoid spaces and symbols.
    stem = re.sub(r"[^\w.-]", "_", dst.stem)
    with tempfile.TemporaryDirectory(prefix=".snaphead-", dir=dst.parent) as folder:
        tmp = Path(folder)
        run = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-IB",
                str(ROOT / "app/steps.py"),
                "export",
                str(rev),
                str(tmp),
                stem,
                format,
            ],
            env=child_env(tmp),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        require(run.returncode == 0, "Export failed: " + run.stderr.strip()[-600:])
        main = tmp / f"{stem}.{format}"
        moves = {main: dst}
        moves.update({f: dst.parent / f.name for f in sorted(tmp.iterdir()) if f.is_file() and f != main})
        for src, target in moves.items():
            # OBJ and FBX exports of one head share the same maps. Anything else stays untouched.
            shared = src != main and target.is_file() and sha(target) == sha(src)
            require(
                not target.is_symlink()
                and (shared or not (exclusive and target.exists())),
                "File already exists: " + str(target),
            )
        for src, target in moves.items():
            # Agent sandboxes on older kernels refuse moves between folders. Copy, then rename in place.
            part = target.with_name(".snaphead-" + secrets.token_hex(8))
            try:
                shutil.copyfile(src, part)
                part.replace(target)
            finally:
                part.unlink(missing_ok=True)
    return dict(
        files=[str(f) for f in moves.values()], mesh=json.loads(run.stdout.splitlines()[-1])
    )


def initialize(rev, plan):
    rev.mkdir(mode=0o700)
    write(rev / "plan.json", plan)
    write(
        rev / "status.json",
        dict(
            plan=sha(rev / "plan.json"),
            completed={},
            seconds={},
            stage=None,
            state="pending",
        ),
    )


def readable(photo):
    from PIL import Image

    path = Path(photo).expanduser().resolve(strict=True)
    require(
        path.is_file() and 0 < path.stat().st_size <= 100 * 1024 * 1024,
        "Expected a local photo up to 100 MiB",
    )
    with Image.open(path) as im:
        require(
            im.format in ("JPEG", "MPO", "PNG", "WEBP") and im.width * im.height <= 65000000,
            "Use a JPEG, MPO, PNG or WebP up to 65 MP",
        )
        im.verify()
    return path


def create(
    photo,
    box=None,
    wait=False,
    brow_prior=0.34,
    smile_fade=1.0,
    keep_eyes=False,
    more_photos=(),
    beard="auto",
):
    require(beard in STYLES, "Unknown beard style")
    require(
        type(brow_prior) in (int, float)
        and 0 <= brow_prior <= 0.65
        and type(smile_fade) in (int, float)
        and 0 <= smile_fade <= 1
        and type(keep_eyes) is bool,
        "Invalid texture options",
    )
    material = dict(prior=brow_prior, strength=smile_fade, align=not keep_eyes)
    require(
        isinstance(more_photos, (list, tuple))
        and all(isinstance(x, (str, os.PathLike)) for x in more_photos)
        and len(more_photos) < MOST_PHOTOS,
        f"Use up to {MOST_PHOTOS} photos",
    )
    paths = [readable(x) for x in (photo, *more_photos)]
    digests = [sha(path) for path in paths]
    require(len(set(digests)) == len(digests), "The same photo was given twice")
    if box is not None:
        require(
            isinstance(box, list)
            and len(box) == 4
            and all(type(i) is int for i in box),
            "Invalid crop rectangle",
        )
    p = STORE / ("h-" + secrets.token_hex(8))
    p.mkdir(mode=0o700, parents=True)
    for i, path in enumerate(paths, 1):
        shutil.copyfile(path, p / ("input" if i == 1 else f"input-{i}"))
    rev = p / "v001"
    initialize(
        rev,
        dict(
            version=VERSION,
            parent=None,
            photo=digests[0],
            **(dict(more_photos=digests[1:]) if more_photos else {}),
            box=box,
            material=material, beard=beard, groom={},
        ),
    )
    write(p / "project.json", dict(selected=None, latest=rev.name, history=[]))
    return resume(p.name, rev.name, wait)


def edit(project_id, parent, sliders=None, keep=(), wait=False, groom=None, expected=None):
    """Move named parts by millimeters, starting from any finished version."""
    most = ranges()
    sliders = {} if sliders is None else sliders
    groom = {} if groom is None else groom
    require(isinstance(sliders, dict) and isinstance(groom,dict) and (sliders or groom),
            "Set at least one slider or hair control")
    require(sliders or not keep, "Keep needs a shape edit")
    require(isinstance(keep, (list, tuple)), "Expected a list of sliders to keep")
    for k in [*sliders, *keep]:
        require(k in most, f"Unknown slider {k}. List them with: snaphead capabilities")
    for k, x in sliders.items():
        require(
            type(x) in (int, float) and 0 < abs(x) <= most[k],
            f"{k} accepts millimeters from -{most[k]} to {most[k]}, except 0",
        )
    require(not set(sliders) & set(keep), "A slider cannot be both set and kept")
    p = project(project_id)
    with acquire(p):
        meta = load(p / "project.json")
        previous = revision(p, parent)
        plan = verify(previous)
        if expected is not None:
            require(expected == status(project_id, parent)["sha256"], "Parent digest changed")
        require(not groom or "groom" in plan, "Rebuild this older head from the photo to fit strands")
        if "groom" in plan:
            groups = load(previous / "groom/receipt.json")["groups"]
            for group, edits in groom.items():
                require(group in groups and isinstance(edits, dict) and edits,
                        f"No editable roots or settings for {group}. Check inspect.")
                for key, value in edits.items():
                    require(key in PARAMS, "Unknown fiber control " + key)
                    low, high = PARAMS[key]
                    require(type(value) in (float, int) and low <= value <= high,
                            f"{group}.{key} must be within {low} to {high}")
                plan["groom"].setdefault(group, {}).update(edits)
        # The first version of a project measures how far later ones have moved.
        verify(p / "v001")
        plan.update(version=VERSION, parent=parent, sliders=sliders, keep=list(keep))
        rev = p / f"v{int(meta['latest'][1:]) + 1:03d}"
        initialize(rev, plan)
        meta["latest"] = rev.name
        write(p / "project.json", meta)
    return resume(p.name, rev.name, wait)


def child_env(home):
    env = {k: os.environ[k] for k in ("TEMP", "TMP", "TMPDIR") if k in os.environ}
    env.update(
        PATH=os.defpath,
        LC_ALL="C.UTF-8",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        HOME=str(home),
        MPLCONFIGDIR=str(home / "cache"),
    )
    return env


def resume(project_id, version=None, wait=False):
    p = project(project_id)
    rev = revision(p, version or load(p / "project.json")["latest"])
    with acquire(rev) as lock:
        state = load(rev / "status.json")
        if state["state"] != "ready":
            verify(rev, False)
            state.update(state="running", error=None)
            write(rev / "status.json", state)
            with (rev / "run.log").open("ab") as log:
                worker = subprocess.Popen(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-IB",
                        str(ROOT / "app/main.py"),
                        "_worker",
                        p.name,
                        rev.name,
                        str(lock.fileno()),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    pass_fds=(lock.fileno(),),
                    start_new_session=True,
                )
            if wait:
                worker.wait()
    return status(p.name, rev.name)


def worker(project_id, version, fd):
    p = project(project_id)
    rev = revision(p, version)
    require(
        os.path.samestat(os.fstat(fd), (rev / ".lock").stat()), "Invalid worker lock"
    )
    os.set_inheritable(fd, False)
    return _compute(p, rev, version, fd)


def _compute(p, rev, version, fd):
    import traceback

    record = rev / "status.json"
    s = load(record)
    try:
        plan = verify(rev, False)
        if plan["parent"]:
            verify(p / "v001")
            verify(revision(p, plan["parent"]))
        env = child_env(rev)
        for stage in stages(rev):
            if stage in s["completed"]:
                continue
            s.update(stage=stage)
            write(record, s)
            start = time.monotonic()
            if (rev / stage).exists():
                (rev / stage).rename(
                    rev / (".partial-" + stage + "-" + secrets.token_hex(5))
                )
            print("START", stage, flush=True)
            reason = rev / ".error"
            reason.unlink(missing_ok=True)
            run = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-IB",
                    str(ROOT / "app/steps.py"),
                    stage,
                    str(rev),
                ],
                env=env,
                stdout=sys.stderr,
                pass_fds=(fd,),
            )
            if run.returncode:
                told = reason.read_text(encoding="utf-8") if reason.is_file() else ""
                raise RuntimeError(told or f"The {stage} step stopped with code {run.returncode}. See the log")
            s["completed"][stage] = {} if stage == "check" else tree(rev / stage)
            s["seconds"][stage] = round(time.monotonic() - start, 3)
            write(record, s)
        with acquire(p):
            meta = load(p / "project.json")
            if meta["selected"] is None:
                meta["selected"] = version
                meta["history"].append([time.time(), version])
                write(p / "project.json", meta)
        s.update(state="ready", stage="complete")
        write(record, s)
    except Exception as exc:
        traceback.print_exc()
        s.update(state="failed", error=str(exc)[-600:])
        write(record, s)
        raise
