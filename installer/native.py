"""Read the locked CPU libraries and their license files from conda-forge."""

import sys, json, tarfile
from zipfile import ZipFile
from pathlib import Path


def install(cache, tools, dest):
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(tools)]
    from assemble import path_under, copy
    from zstandard import ZstdDecompressor

    for entry in json.loads((here / "sources.json").read_text()):
        if entry["kind"] != "conda":
            continue
        expected = dict(entry["copy"])
        with ZipFile(cache / entry["sha256"]) as arc:
            for section in ("pkg", "info"):
                name = section + "-" + entry["key"].removesuffix(".conda") + ".tar.zst"
                with (
                    arc.open(name) as z,
                    ZstdDecompressor().stream_reader(z) as reader,
                    tarfile.open(fileobj=reader, mode="r|") as files,
                ):
                    for member in files:
                        if not member.isfile():
                            continue
                        if section == "pkg" and member.name in expected:
                            target = path_under(
                                dest / "engine/predict", expected.pop(member.name)
                            )
                        elif section == "info" and member.name.startswith(
                            "info/licenses/"
                        ):
                            target = path_under(
                                dest / "notices" / entry["key"], member.name
                            )
                        else:
                            continue
                        with files.extractfile(member) as source:
                            copy(source, target)
        if expected:
            raise ValueError("Missing CPU library files: " + str(list(expected)[:3]))


if __name__ == "__main__":
    install(*map(Path, sys.argv[1:]))
