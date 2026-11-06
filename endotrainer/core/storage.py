"""Private result files (POSIX 0600, new output directories 0700).
Windows keeps the directory ACL: choose a private per-user folder there.
Existing directories and unrelated files are never chmod'ed recursively.
"""
from contextlib import contextmanager
import os


def private_dir(path):
    os.makedirs(path, mode=0o700, exist_ok=True)


@contextmanager
def private_open(path, mode="w", encoding="utf-8", newline=None):
    if mode not in ("w", "wb", "a"):
        raise ValueError("private_open supports w, wb or a")
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_EXCL)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        f = os.fdopen(fd, mode, **({} if "b" in mode else {"encoding": encoding, "newline": newline}))
    except BaseException:
        os.close(fd)
        raise
    with f:
        yield f


def private_png(path, image):
    import cv2
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode PNG")
    with private_open(path, "wb") as f:
        f.write(data.tobytes())
