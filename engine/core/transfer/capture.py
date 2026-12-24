from hashlib import sha256
import json
from core.gnm_compare.inputs import read, write, sha, root

gnm = root / "models/gnm-v4/v4_0/gnm_head.npz"
anchors = root / "source/gnm/shape/data/landmarks/head_sparse_68.txt"
metadata = root / "models/glr-v4/v4_0/tflite/glr_head_large/metadata.json"


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


out = root.parent / "transfer"
