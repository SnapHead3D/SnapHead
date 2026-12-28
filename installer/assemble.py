"""Assemble a private, relocatable installation without running package setup scripts."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from zipfile import ZipFile
from fetch import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def path_under(root, name):
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError("Invalid archive path")
    return root / p


def copy(stream, target, executable=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        shutil.copyfileobj(stream, f, 1024 * 1024)
    if executable:
        target.chmod(0o700)


def runtime(src, dest, python):
    with tarfile.open(src, "r:gz") as arc:
        for m in arc:
            if not m.isfile() or not m.name.startswith("python/"):
                continue
            k = m.name[7:]
            binary = k == "bin/" + python
            if not binary and not k.startswith(
                ("lib/" + python + "/", "lib/libpython", "LICENSE", "share/licenses/")
            ):
                continue
            if any(
                s in Path(k).parts
                for s in (
                    "__pycache__",
                    "idlelib",
                    "ensurepip",
                    "test",
                    "tests",
                    "turtledemo",
                    "tkinter",
                    "site-packages",
                )
            ) or k.endswith((".a", ".pyc")):
                continue
            with arc.extractfile(m) as f:
                copy(f, path_under(dest, k), binary)
    if not (dest / "bin" / python).is_file():
        raise ValueError("Incomplete interpreter")


def wheel(src, site):
    with ZipFile(src) as arc:
        for member in arc.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if name.endswith((".pyc", ".pth")) or ".data/data/" in name:
                continue
            if ".data/" in name:
                raise ValueError("Unsupported wheel layout")
            target = path_under(site, name)
            with arc.open(member) as data:
                if target.exists() and target.read_bytes() == data.read():
                    continue
                copy(data, target)


def pack(src, entry, dest):
    expected = dict(entry["files"])
    with tarfile.open(src, "r:gz") as arc:
        for m in arc:
            if not m.isfile() or m.name not in expected:
                raise ValueError("Unexpected package entry")
            p = path_under(dest, m.name)
            with arc.extractfile(m) as f:
                copy(f, p)
            if digest(p) != expected.pop(m.name):
                raise ValueError("Damaged package entry")
    if expected:
        raise ValueError("Missing package entries")


def gnm(src, root):
    allow = json.loads((HERE / "gnm-files.json").read_text())
    with ZipFile(src) as arc:
        base = arc.namelist()[0].split("/")[0] + "/"
        for name, sha in allow.items():
            p = path_under(root, name)
            with arc.open(base + name) as f:
                copy(f, p)
            if digest(p) != sha:
                raise ValueError("Unexpected Google source file")


def link_model(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise ValueError("Duplicate model")
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


def assemble(dest, cache, items, version):
    index = json.loads((HERE / "application.json").read_text())
    for name, sha in index.items():
        path = path_under(ROOT, name)
        if path.is_symlink() or digest(path) != sha:
            raise ValueError("Changed application file: " + name)
        with path.open("rb") as f:
            copy(f, path_under(dest, name), name == "snaphead")
    engine = dest / "engine"
    cpu = engine / "cpu"
    tools = dest / "conversion"
    sites = {
        "cpu": cpu / "lib/python3.10/site-packages",
        "predict": engine / "predict/lib/python3.12/site-packages",
        "build": tools,
    }
    for entry in items:
        src = cache / entry["sha256"]
        kind, k = entry["kind"], entry["key"]
        if kind == "python":
            runtime(src, engine / k, "python3.10" if k == "cpu" else "python3.12")
        elif kind.startswith("wheel-"):
            wheel(src, sites[kind[6:]])
        elif kind == "model":
            link_model(src, path_under(dest, k))
        elif kind == "google-src":
            gnm(src, engine / "resources/gnm/source")
        elif kind == "release":
            pack(src, entry, dest)
        elif kind not in ("convert", "conda"):
            raise ValueError(kind)
    subprocess.run(
        [cpu / "bin/python3.10", "-IB", HERE / "native.py", cache, tools, dest],
        check=True,
    )
    subprocess.run(
        [
            cpu / "bin/python3.10",
            "-IB",
            HERE / "convert.py",
            cache,
            tools,
            engine / "weights",
        ],
        check=True,
    )
    # Build the fixed appearance vocabulary locally. The text encoder is install-only.
    groom = engine / "core/groom"
    subprocess.run(
        [
            cpu / "bin/python3.10",
            "-IB",
            "-c",
            "import sys,runpy,pathlib; runpy.run_path(sys.argv[1])['encode'](pathlib.Path(sys.argv[2]))",
            groom / "semantics.py",
            tools,
        ],
        check=True,
    )
    (tools / "words.npy").rename(groom / "words.npy")
    shutil.rmtree(tools)
    inventory = {}
    for p in sorted(dest.rglob("*")):
        if p.is_symlink():
            raise ValueError("Invalid link")
        if p.is_file():
            inventory[p.relative_to(dest).as_posix()] = [p.stat().st_size, digest(p)]
    data = dict(
        version=version,
        platform="linux-x64",
        files=inventory,
        sources=digest(HERE / "sources.json"),
        application=digest(HERE / "application.json"),
    )
    (dest / "manifest.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")))
