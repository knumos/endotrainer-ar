"""Private result files (POSIX 0600, new output directories 0700).
Windows keeps the directory ACL: choose a private per-user folder there.
Existing directories and unrelated files are never chmod'ed recursively.
"""
from contextlib import contextmanager
import os
import stat


def private_dir(path):
    os.makedirs(path, mode=0o700, exist_ok=True)


_REPARSE = 0x400      # FILE_ATTRIBUTE_REPARSE_POINT (symlink o junction en Windows)


def check_private_dir(path):
    """Comprueba una carpeta YA existente sin seguir enlaces (private_dir usa exist_ok y no la revisa).
    Devuelve None si es apta para resultados privados, o el motivo (texto sin rutas) si no.
    - Todas las plataformas: os.lstat; no puede ser symlink ni (Windows) junction/reparse point y debe ser carpeta.
    - POSIX: dueno = usuario efectivo y sin escritura de grupo/otros (nadie mas puede renombrar ni sustituir entradas).
    - Windows: no hay uid ni bits POSIX utiles; protege la ACL heredada de la carpeta del perfil del usuario
      (p. ej. C:\\Users\\<usuario>\\...), que por defecto solo da acceso al usuario, SYSTEM y Administradores.
    """
    try:
        st = os.lstat(path)
    except OSError as e:
        return f"no se puede revisar la carpeta ({type(e).__name__})"
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & _REPARSE:
        return "la carpeta es un enlace simbolico"
    if not stat.S_ISDIR(st.st_mode):
        return "no es una carpeta"
    if os.name == "posix":
        if st.st_uid != os.geteuid():
            return "la carpeta no es del usuario actual"
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            return "la carpeta tiene escritura de grupo u otros"
    return None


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
