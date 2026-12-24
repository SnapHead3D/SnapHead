"""User-only links or copies. No mutation of host settings or model credentials."""

import os
import platform
import shlex
import shutil
import subprocess
import sys
import secrets
from pathlib import Path
from jobs import ROOT, HOME, VERSION, require, sha, load, child_env

HOSTS = ("codex", "claude", "opencode", "dsh")
CLI = "snaphead"


def doctor(full=False):
    machine = platform.machine().lower()
    require(sys.platform == "linux" and machine == "x86_64", "Linux x86-64 required")
    system = "linux-x64"
    m = load(ROOT / "manifest.json")
    require(
        m.get("platform", system) == system and m["version"] == VERSION,
        "Wrong runtime platform or version",
    )
    files = m["files"]
    for k, (size, digest) in files.items():
        p = ROOT / k
        require(
            p.is_file()
            and not p.is_symlink()
            and p.stat().st_size == size
            and (not full or sha(p) == digest),
            "Missing or changed " + k,
        )
    engine = ROOT / "engine"
    env = child_env(HOME)
    for role, py, modules in [
        (
            "cpu",
            "3.10",
            "import numpy,scipy.sparse,cv2,igl,onnxruntime,mediapipe,clarabel",
        ),
        ("predict", "3.12", "import jax,ai_edge_litert.interpreter,scipy"),
    ]:
        if role == "predict":
            env["JAX_PLATFORMS"] = "cpu"
            if sys.platform == "linux":
                env["LD_LIBRARY_PATH"] = str(engine / "predict/lib")
        else:
            modules += "; import sys; sys.path[:0]=['.','snaphead/src']; import draw; draw.painter(); from core.constrained import bounds; assert bounds.load()"
        prog = engine / role / ("bin/python" + py)
        subprocess.run(
            [prog, "-X", "utf8", "-IB", "-c", modules],
            env=env,
            check=True,
            cwd=engine,
            stdout=sys.stderr,
        )
    return dict(
        version=VERSION,
        platform=system,
        machine=machine,
        runtime="CPU",
        bytes=sum(m[0] for m in files.values()),
        files=len(files),
        integrity="sha256" if full else "size",
        projects=str(HOME / "projects"),
    )


def paths(hosts):
    home = Path.home()
    links = {home / ".local/bin" / CLI: Path(CLI)}
    if {"codex", "opencode", "dsh"} & set(hosts):
        links[home / ".agents/skills/snaphead"] = Path("skills/snaphead")
    if "claude" in hosts:
        links[
            Path(os.environ.get("CLAUDE_CONFIG_DIR", home / ".claude"))
            / "skills/snaphead"
        ] = Path("skills/snaphead")
    return links


def owned(dst, rel, base):
    return dst.is_symlink() and dst.resolve() == base / rel


def discard(path):
    if not os.path.lexists(path):
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path)


def install(hosts, remove=False):
    links = paths(hosts)
    if not remove:
        doctor(True)
        # Agent sandboxes can only allow a folder that exists.
        (HOME / "projects").mkdir(mode=0o700, parents=True, exist_ok=True)
    previous = os.environ.get("SNAPHEAD_SWITCH_FROM")
    old = Path(previous).resolve() if previous and not remove else None
    if old:
        # The installer does not know about Skills added later with `snaphead install`.
        every = paths(HOSTS)
        links.update({dst: rel for dst, rel in every.items() if owned(dst, rel, old)})
    pending = []
    for dst, rel in links.items():
        if os.path.lexists(dst):
            if owned(dst, rel, ROOT):
                if remove:
                    pending.append((dst, rel))
                continue
            require(
                old and old.parent == ROOT.parent and owned(dst, rel, old),
                "Unrelated installation at " + str(dst),
            )
        elif remove:
            continue
        pending.append((dst, rel))
    staged = []
    done = []
    try:
        for dst, rel in pending:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(".snaphead-" + secrets.token_hex(8))
            staged.append(tmp)
            if not remove:
                tmp.symlink_to(ROOT / rel)
        for (dst, rel), tmp in zip(pending, staged):
            backup = None
            if os.path.lexists(dst):
                require(
                    owned(dst, rel, ROOT if remove else old or ROOT),
                    "Installation changed during activation",
                )
                backup = dst.with_name(".snaphead-old-" + secrets.token_hex(8))
                dst.rename(backup)
            done.append((dst, backup))
            if not remove:
                tmp.rename(dst)
    except Exception:
        for dst, backup in reversed(done):
            discard(dst)
            if backup:
                backup.rename(dst)
        raise
    finally:
        for p in staged:
            discard(p)
    for _, backup in done:
        if backup:
            discard(backup)
    return dict(
        action="unlink" if remove else "activate",
        changed=[str(p) for p, _ in done],
        preserved_projects=str(HOME / "projects"),
        command=str(ROOT / CLI),
        next="Restart the agent to refresh Skills." if hosts else None,
    )


def connect(host):
    installed = Path.home() / ".local/bin" / CLI
    target = installed if owned(installed, Path(CLI), ROOT) else ROOT / CLI
    config = {"command": str(target), "args": ["mcp"]}
    if host == "dsh":
        # DeepSeek Harness has no registration command, only a patch file for each profile.
        home = Path(os.environ.get("DSH_HOME") or Path.home() / ".dsh")
        quoted = "'" + str(target).replace("'", "''") + "'"
        return dict(
            host=host,
            file=str(home / "profiles/web/cordis.patch.yml"),
            entry="- insert: [{id: mcp-snaphead, name: '@deepseek-ai/dsh-mcp-client', "
            "config: {serverName: snaphead, transport: stdio, command: "
            + quoted
            + ", args: [mcp]}}]",
            config=config,
            info="Preview only. Add the entry to the file as a new line, replacing [] if the list is empty, then restart dsh.",
        )
    cmd = {
        "codex": ["codex", "mcp", "add", "snaphead"],
        "claude": [
            "claude",
            "mcp",
            "add",
            "--scope",
            "user",
            "--transport",
            "stdio",
            "snaphead",
        ],
        "opencode": ["opencode", "mcp", "add", "snaphead", "--global"],
    }[host]
    cmd += ["--", str(target), "mcp"]
    command = shlex.join(cmd)
    return dict(
        host=host,
        command=command,
        config=config,
        info="Preview only. Execute the command once to register local MCP.",
    )
