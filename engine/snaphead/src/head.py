import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "assets"
I = np.array(
    [
        127,
        234,
        93,
        132,
        58,
        172,
        136,
        150,
        152,
        379,
        365,
        397,
        288,
        361,
        323,
        454,
        356,
        70,
        63,
        105,
        66,
        107,
        336,
        296,
        334,
        293,
        300,
        168,
        6,
        197,
        1,
        98,
        97,
        2,
        326,
        327,
        33,
        160,
        158,
        133,
        153,
        144,
        362,
        385,
        387,
        263,
        373,
        380,
        61,
        40,
        37,
        0,
        267,
        270,
        291,
        321,
        314,
        17,
        84,
        91,
        78,
        81,
        13,
        311,
        308,
        402,
        14,
        178,
    ]
)
REG = {
    "jaw": list(range(2, 15)),
    "brows": list(range(17, 27)),
    "nose": list(range(27, 36)),
    "eyes": list(range(36, 48)),
    "mouth": list(range(48, 68)),
    "inner_lip": list(range(60, 68)),
    "nose_tip": [30],
    "corner_image_left": [48],
    "corner_image_right": [54],
}
OVAL = [
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
]


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(
        json.dumps(
            x,
            ensure_ascii=False,
            allow_nan=False,
            indent=1,
            default=lambda a: a.tolist(),
        )
    )


def img(p):
    return np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-11)


def normals(v, f):
    (a, b, c) = v[f].transpose(1, 0, 2)
    q = np.cross(b - a, c - a)
    return norm(
        np.column_stack(
            [
                np.bincount(f.ravel(), np.repeat(q[:, j], 3), minlength=len(v))
                for j in range(3)
            ]
        )
    )


class Model:
    def __init__(self):
        m = np.load(AS / "head.npz")
        self.V = m["mean"].astype(float)
        self.B = m["B"]
        self.names = m["names"]
        self.F = m["F"].astype(int)
        self.L = np.array(read(AS / "vertex_indices.json")["idx_to_landmark_verts"])
        f = self.F
        k = np.flatnonzero(f[:, 3] >= 0)
        self.T = np.vstack([f[:, :3], f[k][:, [0, 2, 3]]])
        self.owner = np.r_[np.arange(len(f)), k]
        self.skin = self.T[self.owner < 11144]
        self.visible = self.owner < 24692
        self.tag = np.searchsorted(
            [11144, 14034, 17006, 21496, 22296, 23094, 23894, 24692],
            self.owner,
            side="right",
        )
        self.tag[self.tag == 6] = 4
        self.tag[self.tag == 7] = 5

    def decode(self, c):
        return self.V + np.einsum("i,ivk->vk", c, self.B)


@lru_cache(None)
def model():
    return Model()


def detect(rgb):
    import mediapipe as mp
    from mediapipe.tasks.python import vision as vs

    def opts(name):
        return mp.tasks.BaseOptions(model_asset_path=str(AS / name))

    im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    with vs.FaceLandmarker.create_from_options(
        vs.FaceLandmarkerOptions(
            base_options=opts("face_landmarker.task"),
            num_faces=4,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
    ) as reader:
        r = reader.detect(im)
    if len(r.face_landmarks) != 1:
        raise ValueError("expected_one_person")
    (h, w) = rgb.shape[:2]
    p = np.array([[x.x * w, x.y * h, x.z * w] for x in r.face_landmarks[0]])
    with vs.ImageSegmenter.create_from_options(
        vs.ImageSegmenterOptions(
            base_options=opts("hair.tflite"),
            output_category_mask=False,
            output_confidence_masks=True,
        )
    ) as seg:
        hair = seg.segment(im).confidence_masks[1].numpy_view().copy().reshape(h, w)
    vals = {v.category_name: v.score for v in r.face_blendshapes[0]}
    return dict(
        p=p, R=r.facial_transformation_matrixes[0][:3, :3], blend=vals, hair=hair
    )


def project(v, cam):
    return v @ cam[:3] + cam[3]


def unproject(p, cam):
    return (p - cam[3]) @ np.linalg.inv(cam[:3])


def scale(cam):
    return float(np.linalg.norm(cam[:3, 0]))
