"""Frozen, local CLIP features. The fixed ASCII phrases measure appearance, never identity."""

import json
from PIL import Image, ImageOps
import numpy as np

phrases = [
    ("clean", "a clean shaven face", "smooth bare cheeks and chin"),
    ("stubble", "a faint beard shadow", "short sparse stubble on his face"),
    ("lip", "a thick mustache and a shaved chin", "a bushy moustache and no beard"),
    ("ring", "a goatee and a mustache", "a circle beard around the mouth"),
    ("short", "a neatly trimmed short beard", "a close cropped beard and mustache"),
    ("full", "a thick full beard and mustache", "a dense beard covering the jaw"),
    ("long", "a big long bushy beard", "a very long untrimmed beard hanging down"),
    ("dark", "a black beard", "a dark brown beard"),
    ("pale", "a grey and white beard", "a white moustache and beard"),
    ("mixed", "a salt and pepper beard", "a mix of grey and black facial hair"),
]


def inference(root, part, x):
    import onnxruntime as rt

    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    session = rt.InferenceSession(
        str(root / (part + "_model_quantized.onnx")), opt, providers=["CPUExecutionProvider"]
    )
    v = session.run(None, {session.get_inputs()[0].name: x})[0]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def encode(root):
    m = json.loads((root / "tokenizer.json").read_text())["model"]
    merges = {tuple(t.split(" ")): i for i, t in enumerate(m["merges"])}
    vocab = m["vocab"]

    def tokens(word):
        assert word.isalpha() and word.isascii() and word.islower()
        t = list(word)
        t[-1] += m["end_of_word_suffix"]
        while len(t) > 1:
            a = min(zip(t, t[1:]), key=lambda x: merges.get(x, 1e9))
            if a not in merges:
                break
            i = 0
            out = []
            while i < len(t):
                if tuple(t[i : i + 2]) == a:
                    out.append("".join(a))
                    i += 2
                else:
                    out.append(t[i])
                    i += 1
            t = out
        return [vocab[z] for z in t]

    seq = []
    for _, *terms in phrases:
        for term in terms:
            for lead in ["a photo of a man with ", "a close up of a man with "]:
                ids = (
                    [vocab["<|startoftext|>"]]
                    + [k for word in (lead + term).split() for k in tokens(word)]
                    + [vocab["<|endoftext|>"]]
                )
                seq.append(ids)
    a = np.full((len(seq), max(map(len, seq))), 49407, np.int64)
    for row, t in zip(a, seq):
        row[: len(t)] = t
    bank = inference(root, "text", a).reshape(len(phrases), 4, -1).mean(1)
    if bank.shape != (len(phrases), 512) or not np.isfinite(bank).all():
        raise ValueError("Invalid appearance features")
    np.save(root / "words.npy", bank / np.linalg.norm(bank, axis=1, keepdims=True))


def scores(path, root):
    bank = np.load(root / "words.npy", allow_pickle=False)
    im = Image.open(path).convert("RGB")
    W, H = im.size
    cfg = json.loads((root / "preprocessor_config.json").read_text())
    ims = []
    for cy, size in [(0.5, 1.0), (0.694, 0.59)]:
        s = size * min(W, H) / 2
        c = im.crop(tuple(round(i) for i in (W / 2 - s, H * cy - s, W / 2 + s, H * cy + s))).resize(
            (224, 224), Image.Resampling.BICUBIC
        )
        ims.extend([np.array(c), np.array(ImageOps.mirror(c))])
    x = np.array(ims, dtype="f") / 255
    x = (x - np.array(cfg["image_mean"], "f")) / np.array(cfg["image_std"], "f")
    v = inference(root, "vision", np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
    s = v @ bank.T * 100.0
    return {k: [round(float(z), 4) for z in vals] for (k, *_), vals in zip(phrases, s.T)}
