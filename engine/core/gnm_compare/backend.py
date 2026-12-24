from threading import Lock
from pathlib import Path
from ai_edge_litert.interpreter import Interpreter
from gnm.prediction.predictors.backends import base
import numpy as np


class CPU(base.InferenceBackend):
    def __init__(self, path, threads):
        self.lock = Lock()
        self.runtime = Interpreter(model_path=str(path), num_threads=2)
        self.runner = {
            k: self.runtime.get_signature_runner(k)
            for k in self.runtime.get_signature_list()
        }
        self.last = None

    @classmethod
    def from_path(cls, path, *, options=None):
        p = Path(path)
        if p.is_dir():
            p = p / "model.tflite"
        return cls(p, getattr(options, "num_threads", None) or 6)

    @property
    def signature_names(self):
        return tuple(self.runner)

    @staticmethod
    def spec(info):
        return {
            key: base.ArraySpec(
                shape=tuple((None if i < 0 else int(i) for i in d["shape_signature"])),
                dtype=np.dtype(d["dtype"]),
            )
            for (key, d) in info.items()
        }

    def get_input_spec(self, *, signature):
        return self.spec(self.runner[signature].get_input_details())

    def get_output_spec(self, *, signature):
        return self.spec(self.runner[signature].get_output_details())

    def __call__(self, inputs, *, signature):
        with self.lock:
            resources = self.runner[signature](**inputs)
            self.last = {
                **{"in_" + k: v.copy() for (k, v) in inputs.items()},
                **{"out_" + k: v.copy() for (k, v) in resources.items()},
            }
            return resources
