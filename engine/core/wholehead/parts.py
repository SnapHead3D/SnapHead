from functools import lru_cache
from headio import common as c
from headio.common import check as need
import cv2, numpy as np

runtime = c.ROOT / "resources/visibility"
models = {"b0": "segformer_b0.onnx", "r18": "resnet18_v2.onnx"}
hashes = {
    "b0": "4054872cbc2e7a3c3c7249ecc5339ea3ee0781df20bf6a9210ba2cd26d42c04a",
    "r18": "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16",
}


@lru_cache(maxsize=2)
def net(name):
    path = runtime / models[name]
    need(c.sha(path) == hashes[name], "分区模型哈希不符")
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.inter_op_num_threads = cfg.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"])


def labels(img, name):
    session = net(name)
    x = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR).astype("f") / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], "f")) / np.array(
        [0.229, 0.224, 0.225], "f"
    )
    key = session.get_inputs()[0].name
    y = session.run(
        [session.get_outputs()[0].name],
        {key: np.ascontiguousarray(x.transpose(2, 0, 1)[None])},
    )[0]
    need(y.shape[0:2] == (1, 19) and np.isfinite(y).all(), "分区输出异常")
    return cv2.resize(
        y[0].argmax(0).astype("uint8"),
        (img.shape[1], img.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
