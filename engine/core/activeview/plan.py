from core.personal.validation import check
from core.transfer.capture import digest


def unbox(r):
    check(
        r["id"] == digest({k: v for (k, v) in r.items() if k != "id"}), "invalid digest"
    )
    return r


def sign(r):
    return dict(r, id=digest(r))
