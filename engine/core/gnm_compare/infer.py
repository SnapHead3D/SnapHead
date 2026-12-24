from pathlib import Path
from time import perf_counter as clock
import numpy as np
from .inputs import write, sha, root
from .backend import CPU
from .raw import restore
from gnm.shape import gnm_numpy
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.prediction.fitter import (
    collection,
    parameters,
    sample_data_loader,
)
from gnm.prediction.fitter.processors import (
    box,
    gmr as proc,
    intrinsics,
    landmark_weights,
    landmarks as dense,
    pipeline,
)
from gnm.prediction.fitter.scenarios import collection_builder, scenario

models = root / "models"
names = ("identity", "expression", "rotations", "translation")


def state(p):
    return {
        n: np.asarray(getattr(p.gnm, n).value, dtype=np.float32).squeeze().copy()
        for n in names
    }


def save(m, p, dest):
    a = state(p)
    v = m(**a)
    frontal = a["rotations"].copy()
    frontal[:2] = 0
    rest = m(identity=a["identity"], expression=a["expression"], rotations=frontal)
    (ext, K) = p.camera.get_opencv_matrices()
    assert v.shape == rest.shape == (17821, 3) and np.isfinite(v).all()
    np.savez(
        dest,
        **a,
        world=v,
        canonical=rest,
        extrinsics=np.asarray(ext).squeeze(),
        K=np.asarray(K).squeeze(),
        triangles=m.triangles,
    )
    return sha(dest)


class Runner:
    def __init__(self):
        start = clock()
        self.m = gnm_numpy.GNM.from_custom_file(models / "gnm-v4/v4_0/gnm_head.npz")
        from gnm.prediction import gnm_loader

        gnm_loader.register_fitter_vertex_groups(self.m)
        self.l = landmarks.LandmarkModel.from_custom_dir(
            models / "glr-v4/v4_0/tflite/glr_head_large", backend_cls=CPU
        )
        self.r = gmr.GMRModel.from_custom_dir(
            models / "gmr-v4/v4_0/tflite/gmr_head",
            backend_cls=CPU,
            signature="inference_with_camera_to_image",
        )
        self.detector = iterative_detector.IterativeDetector(model=self.l)
        self.setup_s = clock() - start
        print("setup", self.setup_s, flush=True)

    def run(self, k, row, d):
        assert sha(Path(row["path"])) == row["sha"]
        start = clock()
        sample = sample_data_loader.load_sample(row["path"])
        assert sample.scenario == scenario.Scenario.SINGLE_PERSON_IMAGE
        b = collection_builder.CollectionBuilder.from_scenario(
            sample.scenario, gnm_np=self.m, image_processor=sample.image_processor
        )
        pipe = pipeline.ProcessorPipeline(
            processors=(
                b.processors[0],
                box.IndependentImageBoxProcessor(detector=self.detector),
                dense.DenseLandmarksProcessor(model=self.l, refinement_steps=0),
                *b.processors[1:],
                landmark_weights.OutOfFrameWeightsProcessor(),
                intrinsics.IntrinsicsFromImageSizeProcessor(),
            )
        )
        (obs, p) = pipe.process(collection.Collection(), parameters.FittingParameters())
        assert (
            np.asarray(obs.boxes.mask).all() and obs.landmarks.points.shape[-2] == 729
        ), "invalid detection"
        front = clock()
        (obs, initial) = proc.GMRProcessor(model=self.r, gnm_np=self.m).process(obs, p)
        a = save(self.m, initial, d / "direct.npz")
        direct = clock()
        np.savez(
            d / "tensors.npz",
            **self.r.backend.last,
            points=np.asarray(obs.landmarks.points).squeeze(),
            weights=np.asarray(obs.landmarks.weights).squeeze(),
            valid=np.asarray(obs.landmarks.mask).squeeze(),
            box=np.asarray(obs.boxes.xyxy).squeeze(),
            confidence=np.asarray(obs.boxes.confidence).squeeze(),
            **{"glr_" + key: v for (key, v) in self.l.backend.last.items()},
        )
        meta = dict(
            input=row["sha"],
            source="b59175f5fb5bac72da2c0a030c780913c1c433f1",
            scenario=sample.scenario.value,
            setup_s=self.setup_s,
            detect_landmarks_s=front - start,
            gmr_s=direct - front,
            direct=a,
            tensors=sha(d / "tensors.npz"),
        )
        write(d / "direct.json", meta)
        restore(self.m, k, d.parent)
        print(k, "direct", direct - start, flush=True)
