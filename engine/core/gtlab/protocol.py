from core.transfer.bridge import model, template
from core.gnm_compare.geometry import regions, visible
from core.reference.fit import blocks
from functools import lru_cache


@lru_cache(None)
def chart():
    (X, F, N) = template()[:3]
    c = X[F].mean(1)
    reg = regions(c - X[model().L[30]])
    return (X, F, N, c, reg, blocks(c), reg["face"] & visible(X, F))
