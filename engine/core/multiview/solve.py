"""One identity for several photos of the same person.

Every photo keeps its own expression, pose and focal length. Only the landmark vertices of the full-head model enter,
so a solve takes seconds. The start and the priors come from the separate prediction for each photo.
"""
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from core.gnm_compare.inputs import read
from core.transfer.capture import gnm, metadata

NOISE = 0.004  # Landmark error as a share of the diagonal of all landmarks.
IDENTITY = 0.5  # Spread around the mean predicted identity.
EXPRESSION = 0.35  # Spread around the predicted expression.
NECK = 0.15  # Spread of the joints other than the root, in radians.
FOCAL = 0.35  # Spread of the logarithm of the focal length.
ROBUST = 2.5


@lru_cache(2)
def model(full=False):
    z = np.load(gnm)
    ids = slice(None)
    if not full:
        ids = np.array(read(metadata)["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"])
    count = len(z["template_vertex_positions"])
    return dict(
        rest=z["template_vertex_positions"][ids].astype(float),
        joints=z["template_joint_positions"].astype(float),
        shape=z["vertex_identity_basis"][:, ids].astype(float),
        joint_shape=z["joint_identity_basis"].astype(float),
        expression=z["expression_basis"][:, ids].astype(float),
        skin=z["skinning_weights"][:, ids].astype(float),
        parents=z["joint_parent_indices"].astype(int),
        correctives=z["pose_correctives_regressor"].reshape(-1, count, 3)[:, ids].astype(float),
        names=[str(s) for s in z["identity_names"]],
        joint_names=[str(s) for s in z["joint_names"]],
    )


def chain(m, rotations, joints):
    """World rotation of every joint, and the translation left once the joint itself is taken out."""
    local = Rotation.from_rotvec(rotations).as_matrix()
    R, t = [], []
    for j, p in enumerate(m["parents"]):
        if p < 0 or p == j:
            R.append(local[j])
            t.append(joints[..., j, :])
        else:
            R.append(R[p] @ local[j])
            t.append(t[p] + (joints[..., j, :] - joints[..., p, :]) @ R[p].T)
    rest = np.stack([t[j] - joints[..., j, :] @ R[j].T for j in range(len(R))], -2)
    return np.stack(R), rest, local


def forward(m, identity, expression, rotations, translation):
    joints = m["joints"] + np.einsum("i,ijk->jk", identity, m["joint_shape"])
    R, c, local = chain(m, rotations, joints)
    bend = (local - np.eye(3)).ravel()
    x = m["rest"] + np.einsum("i,ivk->vk", identity, m["shape"]) + np.einsum("i,ivk->vk", expression, m["expression"])
    x = x + np.einsum("i,ivk->vk", bend, m["correctives"])
    A = np.einsum("jv,jkl->vkl", m["skin"], R)
    return np.einsum("vkl,vl->vk", A, x) + m["skin"].T @ c + translation, A


class View:
    """The prediction for one photo, plus the pose, expression and focal length that the solve updates."""

    def __init__(self, folder):
        raw = np.load(folder / "raw.npz")
        seen = np.load(folder / "tensors.npz")
        self.points = seen["points"].astype(float)
        weight = seen["weights"] * seen["valid"]
        self.size = float(np.linalg.norm(np.ptp(self.points, axis=0)))
        usual = np.median(weight[weight > 0]) if (weight > 0).any() else 1.0
        self.weight = np.where(weight > 0, (weight / usual).clip(1e-3, 4), 0) ** 0.5
        self.identity = raw["identity"].astype(float)
        self.predicted = raw["expression"].astype(float)
        self.extrinsics = raw["extrinsics"].astype(float)[:3]
        self.predicted_focal = float(raw["K"][0, 0])
        self.center = raw["K"][:2, 2].astype(float)
        self.restore((self.predicted.copy(), raw["rotations"].astype(float), raw["translation"].astype(float), 0.0))

    def restore(self, state):
        self.expression, self.rotations, self.translation, self.zoom = state

    def state(self):
        return self.expression, self.rotations, self.translation, self.zoom

    @property
    def focal(self):
        return self.predicted_focal * np.exp(self.zoom)

    def pixels(self, x):
        q = x @ self.extrinsics[:, :3].T + self.extrinsics[:, 3]
        return q[:, :2] / q[:, 2:] * self.focal + self.center, q

    def look(self, m, identity, rotations=None):
        x, A = forward(m, identity, self.expression, self.rotations if rotations is None else rotations, self.translation)
        return (*self.pixels(x), A)

    def error(self, m, identity):
        return np.linalg.norm(self.points - self.look(m, identity)[0], axis=1) / self.size


def cost(m, views, identity, prior, precision, focal=FOCAL):
    total = float(precision @ (identity - prior) ** 2)
    for view in views:
        n = view.error(m, identity) / NOISE
        total += float((view.weight**2 * 2 * ROBUST**2 * (np.sqrt(1 + (n / ROBUST) ** 2) - 1)).sum())
        total += float(((view.expression - view.predicted) ** 2).sum() / EXPRESSION**2 + view.zoom**2 / focal**2)
    return total


def equations(m, view, identity):
    """Linearized landmark equations: for the shared identity, and for what belongs to this photo alone."""
    uv, q, A = view.look(m, identity)
    f = view.focal
    scale = 1 / (NOISE * view.size)
    d = (view.points - uv) * scale
    k = view.weight * (1 + (np.linalg.norm(d, axis=1) / ROBUST) ** 2) ** -0.25
    lens = np.zeros((len(q), 2, 3))
    lens[:, 0, 0] = lens[:, 1, 1] = f / q[:, 2]
    lens[:, :, 2] = -f * q[:, :2] / q[:, 2:] ** 2
    D = np.einsum("vab,bc->vac", lens, view.extrinsics[:, :3])
    DA = np.einsum("vab,vbc->vac", D, A)
    moved = chain(m, view.rotations, m["joint_shape"])[1]
    shared = np.einsum("vab,ivb->via", DA, m["shape"])
    shared += np.einsum("vab,ivb->via", D, np.einsum("jv,ijb->ivb", m["skin"], moved))
    own = [np.einsum("vab,ivb->via", DA, m["expression"])]
    rest = []
    for j in range(view.rotations.size):
        r = view.rotations.copy().ravel()
        r[j] += 1e-4
        rest.append((view.look(m, identity, r.reshape(-1, 3))[0] - uv) / 1e-4)
    rest += [D[:, :, j] for j in range(3)] + [uv - view.center]
    own = np.concatenate(own + [np.stack(rest, 1)], 1)
    w = (scale * k)[:, None, None]

    def stack(J):
        return (J * w).transpose(0, 2, 1).reshape(-1, J.shape[1])

    return stack(shared), stack(own), (d * k[:, None]).ravel()


def solve(views, steps=14, focal=FOCAL):
    """Gauss-Newton on all photos at once, with the parameters of each photo eliminated first."""
    m = model()
    prior = np.mean([view.identity for view in views], axis=0)
    # Teeth do not show in the landmarks. They stay with the prior.
    precision = np.where(["teeth" in name for name in m["names"]], 1e3, 1.0) / IDENTITY**2
    identity = prior.copy()
    n, joints = len(m["expression"]), 3 * len(m["parents"])
    own_precision = np.r_[
        np.full(n, 1 / EXPRESSION**2),
        np.full(3, 1e-2),
        np.full(joints - 3, 1 / NECK**2),
        np.full(3, 1e-2),
        1 / focal**2,
    ]
    now = cost(m, views, identity, prior, precision, focal)
    for _ in range(steps):
        H = np.diag(precision)
        g = precision * (prior - identity)
        blocks = []
        for view in views:
            J, own, y = equations(m, view, identity)
            pull = np.r_[view.predicted - view.expression, np.zeros(joints + 3), -view.zoom]
            cross = J.T @ own
            S = np.linalg.solve(
                own.T @ own + np.diag(own_precision), np.c_[cross.T, own.T @ y + own_precision * pull]
            )
            H += J.T @ J - cross @ S[:, :-1]
            g += J.T @ y - cross @ S[:, -1]
            blocks.append(S)
        change = np.linalg.solve(H, g)
        before = identity, [view.state() for view in views]
        for step in (1.0, 0.5, 0.25, 0.1, 0.03):
            identity = before[0] + step * change
            for view, S, (e, r, t, zoom) in zip(views, blocks, before[1]):
                x = step * (S[:, -1] - S[:, :-1] @ change)
                turn, shift = x[n : n + joints].reshape(-1, 3), x[n + joints : -1]
                view.restore((e + x[:n], r + turn, t + shift, zoom + float(x[-1])))
            new = cost(m, views, identity, prior, precision, focal)
            if new < now:
                break
        else:
            identity = before[0]
            for view, state in zip(views, before[1]):
                view.restore(state)
            break
        done = now - new < 1e-4 * new
        now = new
        if done:
            break
    return identity, [float(np.median(view.error(m, identity))) for view in views]
