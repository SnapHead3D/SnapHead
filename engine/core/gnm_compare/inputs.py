import json
import hashlib
from pathlib import Path
from PIL import Image, ImageOps

base = Path("resources")
root = base / "gnm"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
