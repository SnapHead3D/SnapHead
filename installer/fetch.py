"""Fetch public files over HTTPS into a content-addressed per-user cache."""

import hashlib
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(2**20):
            h.update(block)
    return h.hexdigest()


def valid(p, entry):
    return (
        not p.is_symlink()
        and p.is_file()
        and p.stat().st_size == entry["bytes"]
        and digest(p) == entry["sha256"]
    )


def fetch(entry, cache, offline, local=None):
    key = entry["key"]
    path = cache / entry["sha256"]
    if valid(path, entry):
        print("Verified cache", key, flush=True)
        return path
    if path.exists() or path.is_symlink():
        raise ValueError(f"Invalid cached file {path}. Remove this file and retry.")
    part = path.with_suffix(".part")
    if part.is_symlink():
        raise ValueError("Invalid partial file")
    if local is not None and local.is_file():
        if not valid(local, entry):
            raise ValueError(f"Package integrity failure for {key}")
        shutil.copyfile(local, part)
    else:
        if offline:
            raise ValueError(f"Offline cache missing {key}")
        url = entry["url"]
        if urlparse(url).scheme != "https":
            raise ValueError(f"Expected HTTPS for {key}")
        print(
            "Fetching",
            key,
            entry["bytes"],
            "bytes from",
            urlparse(url).hostname,
            flush=True,
        )
        for attempt in range(2):
            resume = part.is_file() and 0 < part.stat().st_size < entry["bytes"]
            if not resume:
                part.unlink(missing_ok=True)
            cmd = [
                "curl",
                "-q",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "25",
                "--speed-limit",
                "512",
                "--speed-time",
                "120",
                "--max-filesize",
                str(entry["bytes"]),
                "-o",
                str(part),
            ]
            if resume:
                cmd.extend(["-C", "-"])
            rc = subprocess.run(cmd + [url]).returncode
            if rc == 0 and valid(part, entry):
                break
            if (
                resume
                and attempt == 0
                and (
                    rc in (0, 33, 36)
                    or (part.is_file() and part.stat().st_size >= entry["bytes"])
                )
            ):
                part.unlink(missing_ok=True)
                continue
            if rc:
                raise RuntimeError(
                    f"Download failed for {key}, retry the same install command"
                )
            break
    if not valid(part, entry):
        part.unlink(missing_ok=True)
        raise ValueError(f"Downloaded file failed integrity checks for {key}")
    os.replace(part, path)
    return path


def populate(entries, cache, offline, assets):
    cache.mkdir(parents=True, exist_ok=True)
    todo = {}
    for entry in entries:
        todo.setdefault(entry["sha256"], entry)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = [
            pool.submit(
                fetch,
                e,
                cache,
                offline,
                assets / e["key"] if e["kind"] == "release" else None,
            )
            for e in todo.values()
        ]
        errors = []
        for task in results:
            try:
                task.result()
            except Exception as err:
                errors.append(str(err))
        if errors:
            raise RuntimeError("\n".join(errors))
