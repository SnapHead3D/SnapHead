import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roi import parse_roi_box_from_bbox, crop_img


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


job = Path(sys.argv[1])
image = job / "source.png"
t = job / "donors/photo/tensors.npz"
m = json.loads((t.parent / "raw.json").read_text())
if sha(t) != m["tensors"] or sha(image) != m["input"]:
    raise ValueError("input mismatch")
weights = Path("weights/mobile.onnx")
stat = np.load(weights.with_name("stats.npz"))
box = np.load(t)["box"]
frame = np.asarray(Image.open(image).convert("RGB"))[:, :, ::-1].copy()
roi = crop_img(frame, parse_roi_box_from_bbox(box))
im = cv2.resize(roi, (120, 120)).transpose(2, 0, 1)[None].astype(np.float32)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1
s = ort.InferenceSession(str(weights), opts, providers=["CPUExecutionProvider"])
x = s.run(None, {"image": (im - 127.5) / 128})[0].ravel()
bfm = (x * stat["std"] + stat["mean"])[12:52]
if bfm.shape != (40,) or not np.isfinite(bfm).all():
    raise ValueError("invalid BFM")
(job / "bfm").mkdir()
(job / "bfm/photo.json").write_text(
    json.dumps(
        dict(
            image=m["input"], crop=m["tensors"], bfm=bfm.tolist(), weights=sha(weights)
        )
    )
)
