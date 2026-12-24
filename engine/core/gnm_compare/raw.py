from .inputs import sha, read, write
import numpy as np
from scipy.spatial.transform import Rotation


def restore(m, k, runs):
    p = runs / k
    r = read(p / "direct.json")
    assert (
        sha(p / "tensors.npz") == r["tensors"] and sha(p / "direct.npz") == r["direct"]
    )
    t = np.load(p / "tensors.npz")
    init = np.load(p / "direct.npz")
    raw = t["out_identity.coefficients"].squeeze()
    rms = float(np.sqrt(np.mean(raw**2)))
    ratio = min(1.0, 1.5 / max(rms, 1e-08))
    np.testing.assert_allclose(raw * ratio, init["identity"], atol=1e-06)
    a = dict(
        identity=raw,
        expression=t["out_expression.coefficients"].squeeze(),
        rotations=Rotation.from_matrix(t["out_rotations.rotmats"][0])
        .as_rotvec()
        .astype("f"),
        translation=t["out_translation.camera"].squeeze(),
    )
    for field in ["rotations", "expression", "translation"]:
        np.testing.assert_allclose(init[field], a[field], atol=1e-06)
    world = m(**a)
    rot = a["rotations"].copy()
    rot[:2] = 0
    canonical = m(identity=raw, expression=a["expression"], rotations=rot)
    if ratio == 1:
        np.testing.assert_allclose(world, init["world"], atol=1e-06)
        np.testing.assert_allclose(canonical, init["canonical"], atol=1e-06)
    dest = p / "raw.npz"
    if dest.exists():
        prev = np.load(dest)
        np.testing.assert_array_equal(prev["identity"], raw)
        np.testing.assert_array_equal(prev["world"], world)
        np.testing.assert_array_equal(prev["canonical"], canonical)
    else:
        np.savez(
            dest,
            **a,
            K=init["K"],
            extrinsics=init["extrinsics"],
            world=world,
            canonical=canonical,
            triangles=m.triangles,
        )
    write(
        p / "raw.json",
        dict(
            input=r["input"],
            tensors=r["tensors"],
            raw=sha(dest),
            direct=r["direct"],
            rms=rms,
            ratio=ratio,
        ),
    )
