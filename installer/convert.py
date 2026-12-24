"""Build the local MobileNet predictor from the pinned 3DDFA-V2 files.

Only typed float arrays at known offsets are read. Neither Python pickle nor
PyTorch deserialization is used. See THIRD_PARTY.md for the original model.
"""

from pathlib import Path
import hashlib, json, sys


def convert(cache, tools, destination):
    sys.path.insert(0, str(tools))
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper

    root = Path(__file__).parent
    files = json.loads((root / "sources.json").read_text())

    def read(name):
        item = next(i for i in files if i["key"] == name and i["kind"] == "convert")
        blob = (cache / item["sha256"]).read_bytes()
        if (
            len(blob) != item["bytes"]
            or hashlib.sha256(blob).hexdigest() != item["sha256"]
        ):
            raise ValueError("Checkpoint mismatch")
        return blob

    dest = destination
    dest.mkdir(exist_ok=True, parents=True)
    model = read("mb1_120x120.pth")
    stats = read("param_mean_std_62d_120x120.pkl")
    layout = json.loads((root / "mobile-layout.json").read_text())

    def tensor(name):
        offset, shape = layout[name]
        x = np.frombuffer(
            model, dtype="<f4", count=int(np.prod(shape)), offset=offset
        ).reshape(shape)
        if not np.isfinite(x).all():
            raise ValueError(name)
        return x

    nodes = []
    weights = []

    def param(key, x):
        weights.append(numpy_helper.from_array(x, name=key))
        return key

    v = "image"

    def conv(kernel, batch, stride):
        nonlocal v
        filt = tensor(kernel + ".weight")
        scale = tensor(batch + ".weight") / np.sqrt(
            tensor(batch + ".running_var") + np.float32(1e-5)
        )
        bias = tensor(batch + ".bias") - tensor(batch + ".running_mean") * scale
        weight = filt * scale[:, None, None, None]
        dim = filt.shape[2]
        group = filt.shape[0] if filt.shape[1] == 1 else 1
        nodes.append(
            h.make_node(
                "Conv",
                [v, param(kernel + ".w", weight), param(kernel + ".b", bias)],
                [kernel],
                pads=[dim // 2] * 4,
                strides=[stride] * 2,
                kernel_shape=[dim, dim],
                group=group,
            )
        )
        v = kernel + ".activation"
        nodes.append(h.make_node("Relu", [kernel], [v]))

    conv("conv1", "bn1", 2)
    for block, count in [(2, 2), (3, 2), (4, 2), (5, 6), (6, 1)]:
        for row in range(1, count + 1):
            key = f"dw{block}" + (f"_{row}" if block != 6 else "")
            conv(
                key + ".conv_dw",
                key + ".bn_dw",
                2 if row == count and block != 6 else 1,
            )
            conv(key + ".conv_sep", key + ".bn_sep", 1)
    nodes.extend(
        [
            h.make_node("GlobalAveragePool", [v], ["pool"]),
            h.make_node("Flatten", ["pool"], ["feature"], axis=1),
            h.make_node(
                "Gemm",
                [
                    "feature",
                    param("fc.w", tensor("fc_param.weight")),
                    param("fc.b", tensor("fc_param.bias")),
                ],
                ["parameters"],
                transB=1,
            ),
        ]
    )
    graph = h.make_graph(
        nodes,
        "MobileNet",
        [h.make_tensor_value_info("image", 1, [1, 3, 120, 120])],
        [h.make_tensor_value_info("parameters", 1, [1, 62])],
        weights,
    )
    net = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 15)])
    onnx.checker.check_model(net)
    onnx.save(net, dest / "mobile.onnx")
    np.savez(
        dest / "stats.npz",
        mean=np.frombuffer(stats, "<f4", 62, 163),
        std=np.frombuffer(stats, "<f4", 62, 457),
    )


if __name__ == "__main__":
    convert(*map(Path, sys.argv[1:]))
