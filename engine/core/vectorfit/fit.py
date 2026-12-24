import numpy as np
from core.gain.policy import array, features


def design(a):
    return np.r_[array(a), a["face"]]


def standard(data, mu, sigma, kind, share):
    h = features(data[:, :551], mu[:551], sigma[:551], kind)
    u = data[:, 551:] - mu[551:]
    u = u / np.linalg.norm(u, axis=1, keepdims=True).clip(0.05)
    return np.c_[h * np.sqrt(1 - share), u * np.sqrt(share)]


def predict(z, m):
    vec = standard(
        design(z)[None], m["mu"], m["std"], str(m["kind"]), float(m["share"])
    )[0]
    return vec @ m["beta"] + m["intercept"] + float(m["anchor"]) * z["J"].sum(1)
