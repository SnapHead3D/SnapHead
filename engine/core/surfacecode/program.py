def need(ok, msg):
    if not ok:
        raise ValueError(msg)
