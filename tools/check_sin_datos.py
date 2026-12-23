#!/usr/bin/env python3
"""Comprueba que no se vayan a publicar videos, etiquetas ni imagenes fuera de las carpetas permitidas.

uso:
  python tools/check_sin_datos.py            revisa los archivos preparados para commit (git diff --cached)
  python tools/check_sin_datos.py --todos    revisa todos los archivos versionados (util antes de publicar)

Rechaza (codigo de salida 1):
  - videos: .avi .mp4 .mov .mkv .wmv .m4v .mpg .mpeg .mts .m2ts .webm (y DICOM .dcm), en cualquier carpeta;
  - etiquetas .jsonl, en cualquier carpeta;
  - imagenes .jpg .jpeg .png .bmp .tif .tiff .gif .webp fuera de docs/, screenshots/ y tools/aruco_placa/;
  - 1.3.75: archivos comprimidos .zip .7z .tar .gz .tgz .bz2 .xz .rar (pueden contener videos o frames) y arrays
    .npy .npz (pueden contener frames), en cualquier carpeta.
Si git falla, termina con codigo 2 (falla cerrado). Un argumento desconocido termina con codigo 2.
Solo lee la lista de archivos de git; no modifica nada. Instalacion como hook local: ver tools/ml/README.md.
"""
import os
import subprocess
import sys

VIDEOS = {".avi", ".mp4", ".mov", ".mkv", ".wmv", ".m4v", ".mpg", ".mpeg", ".mts", ".m2ts", ".webm", ".dcm"}
ETIQUETAS = {".jsonl"}
IMAGENES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
COMPRIMIDOS = {".zip", ".7z", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".rar"}
ARRAYS = {".npy", ".npz"}
CARPETAS_IMAGENES = ("docs/", "screenshots/", "tools/aruco_placa/")


def revisar(rutas):
    malos = []
    for r in rutas:
        r = r.replace("\\", "/")
        ext = os.path.splitext(r)[1].lower()
        if ext in VIDEOS:
            malos.append((r, "video"))
        elif ext in ETIQUETAS:
            malos.append((r, "etiquetas"))
        elif ext in COMPRIMIDOS:
            malos.append((r, "archivo comprimido"))
        elif ext in ARRAYS:
            malos.append((r, "array de datos"))
        elif ext in IMAGENES and not r.startswith(CARPETAS_IMAGENES):
            malos.append((r, "imagen fuera de docs/, screenshots/ y tools/aruco_placa/"))
    return malos


def main(argv):
    desconocidos = [a for a in argv if a != "--todos"]
    if desconocidos or argv.count("--todos") > 1:
        print("argumento no reconocido (uso: check_sin_datos.py [--todos])")
        return 2
    raiz = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if raiz.returncode != 0:
        print("no es un repositorio git")
        return 2
    if "--todos" in argv:
        cmd = ["git", "ls-files", "-z"]
    else:
        cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z"]
    out = subprocess.run(cmd, cwd=raiz.stdout.strip(), capture_output=True)
    if out.returncode != 0:
        print(f"ERROR: git termino con codigo {out.returncode}; no se pudo revisar. No se da por bueno.")
        err = out.stderr.decode("utf-8", "replace").strip()
        if err:
            print(err)
        return 2
    rutas = [p.decode("utf-8", "replace") for p in out.stdout.split(b"\0") if p]
    malos = revisar(rutas)
    if malos:
        print("RECHAZADO: hay archivos que pueden contener datos de pacientes o del dataset:")
        for r, motivo in malos:
            print(f"  {r}  ({motivo})")
        print("Quitalos del commit (git restore --staged <archivo>) y guardalos fuera del repositorio.")
        return 1
    print(f"OK: {len(rutas)} archivo(s) revisado(s), sin videos, etiquetas, comprimidos, arrays ni imagenes fuera de sitio")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
