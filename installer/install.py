"""Install or reactivate a locally verified Linux release."""

import argparse, fcntl, json, os, platform, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from fetch import digest, populate
from assemble import assemble

VERSION = (ROOT / "VERSION").read_text().strip()
HOSTS = ("codex", "opencode", "dsh", "claude")
# Same Skill link as Codex. Recorded that way so a rollback to 0.2.0 or earlier still works.
SHARED = {"dsh": "codex"}


def safe_version(v):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-rc[0-9]+)?", v):
        raise ValueError("Invalid release version")
    return v


def github_slug(value):
    if not value:
        if not (ROOT / ".git").exists():
            return None
        try:
            value = subprocess.check_output(
                ["git", "config", "--local", "--get", "remote.origin.url"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
        value = re.sub(
            r"^(https://github\.com/|git@github\.com:|ssh://git@github\.com/)",
            "",
            value,
        ).removesuffix(".git")
    if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        return None
    return value


def activate(base, registry, current, hosts):
    version = safe_version(current["Version"])
    dest = base / version
    if dest.is_symlink() or digest(dest / "manifest.json") != current["Manifest"]:
        raise ValueError("Damaged installation inventory")
    meta = json.loads((dest / "manifest.json").read_text())
    if meta["version"] != version:
        raise ValueError("Unexpected installed version")
    for name in [
        "snaphead",
        "engine/cpu/bin/python3.10",
        "app/main.py",
        "app/jobs.py",
        "app/setup_local.py",
        "app/protocol.py",
    ]:
        p = dest / name
        if p.is_symlink() or digest(p) != meta["files"][name][1]:
            raise ValueError("Changed install entry: " + name)
    old = registry.get("Current") or {}
    chosen = set(current.get("Hosts") or []) | set(old.get("Hosts") or []) | set(hosts)
    if not chosen.issubset({"--" + k for k in HOSTS}):
        raise ValueError("Invalid host selection")
    current = {**current, "Hosts": sorted(chosen)}
    prev = old if old.get("Version") != version else registry.get("Previous")
    state = base / "active.json"
    fd, path = tempfile.mkstemp(dir=base)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(dict(Current=current, Previous=prev or {}), f)
        env = os.environ.copy()
        env.pop("SNAPHEAD_SWITCH_FROM", None)
        if old and old.get("Version") != version:
            env["SNAPHEAD_SWITCH_FROM"] = str(base / safe_version(old["Version"]))
        subprocess.run(
            [dest / "snaphead", "install", *current["Hosts"]], env=env, check=True
        )
        os.replace(path, state)
    finally:
        Path(path).unlink(missing_ok=True)
    print("SnapHead", version, "ready at", Path.home() / ".local/bin/snaphead")


def main():
    os.umask(0o077)
    safe_version(VERSION)
    parser = argparse.ArgumentParser(
        prog="./install.sh", description="Install SnapHead for Linux x86-64."
    )
    parser.add_argument("--root", help="Installation directory", type=Path, default=Path.home() / ".local/opt/snaphead")
    parser.add_argument(
        "--cache", type=Path, help="Private download cache for this installation"
    )
    parser.add_argument(
        "--assets",
        type=Path,
        default=ROOT / "assets",
        help="Local release assets directory",
    )
    parser.add_argument(
        "--repository", help="GitHub owner/repository hosting the pinned release files"
    )
    parser.add_argument("--offline", action="store_true", help="Only use local files")
    group = parser.add_mutually_exclusive_group()
    for flag in ("prefetch", "plan", "rollback"):
        group.add_argument("--" + flag, action="store_true", help={
            "prefetch": "Download and verify files for offline use",
            "plan": "Show installation paths and required files",
            "rollback": "Activate the previously installed version",
        }[flag])
    for host in HOSTS:
        parser.add_argument(
            "--" + host,
            action="store_true",
            help="Register the Skill for "
            + ("DeepSeek Harness" if host == "dsh" else host),
        )
    args = parser.parse_args()
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError("Linux x86-64 required")
    entries = json.loads((HERE / "sources.json").read_text())
    base = args.root.expanduser().resolve()
    cache = (args.cache or base / "cache").expanduser().resolve()
    hosts = ["--" + SHARED.get(k, k) for k in HOSTS if getattr(args, k)]
    slug = github_slug(args.repository) if not args.offline else None
    if slug:
        for item in entries:
            if item["kind"] == "release":
                item["url"] = (
                    f"https://github.com/{slug}/releases/download/v{VERSION}/"
                    + item["key"]
                )
    if args.plan:
        print(
            json.dumps(dict(version=VERSION, root=str(base), items=entries), indent=2)
        )
        return
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = base / "active.json"
        registry = json.loads(path.read_text()) if path.is_file() else {}
        if args.rollback:
            prev = registry.get("Previous") or {}
            if not prev.get("Version"):
                raise ValueError("No previous release available")
            return activate(base, registry, prev, hosts)
        dest = base / VERSION
        if not dest.exists() or args.prefetch:
            cache.mkdir(parents=True, exist_ok=True)
            if any(
                i["kind"] == "release"
                and not (args.assets / i["key"]).is_file()
                and not (cache / i["sha256"]).is_file()
                and "url" not in i
                for i in entries
            ):
                raise ValueError(
                    "Provide the matching release files with --assets, a populated cache, or --repository OWNER/REPO"
                )
            print(
                "SnapHead for noncommercial academic research. See THIRD_PARTY.md for model terms.",
                flush=True,
            )
            with (cache / ".download.lock").open("a") as download:
                fcntl.flock(download, fcntl.LOCK_EX)
                populate(entries, cache, args.offline, args.assets)
            if args.prefetch:
                print("Cache verified:", cache)
                return
            with tempfile.TemporaryDirectory(dir=base, prefix=".staging-") as tmp:
                stage = Path(tmp) / VERSION
                stage.mkdir()
                assemble(stage, cache, entries, VERSION)
                subprocess.run([stage / "snaphead", "doctor"], check=True)
                stage.rename(dest)
        if dest.is_symlink():
            raise ValueError("Unexpected installation link")
        meta = json.loads((dest / "manifest.json").read_text())
        if meta.get("sources") != digest(HERE / "sources.json") or meta.get(
            "application"
        ) != digest(HERE / "application.json"):
            raise ValueError(
                "A different build already uses this version. Preserve the installation before replacing it."
            )
        manifest = digest(dest / "manifest.json")
        old = registry.get("Current") or {}
        if old.get("Version") == VERSION and old["Manifest"] != manifest:
            raise ValueError("Installed manifest changed")
        activate(base, registry, dict(Version=VERSION, Manifest=manifest), hosts)


if __name__ == "__main__":
    try:
        main()
    except BlockingIOError:
        sys.exit("Another installation is in progress.")
    except (
        KeyError,
        ValueError,
        RuntimeError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        sys.exit("SnapHead installation failed: " + str(error))
