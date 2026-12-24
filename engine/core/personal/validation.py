def check(flag, msg):
    if not flag:
        raise ValueError(msg)
