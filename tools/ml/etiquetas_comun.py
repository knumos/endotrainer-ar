"""Utilidades comunes de las herramientas ML de etiquetado (tools/ml). SIN dependencias de ML.

Solo OpenCV, NumPy y PyYAML (los mismos de requirements.txt). No importa ni incluye ultralytics ni ningun
framework de entrenamiento: las etiquetas se guardan en un JSONL neutro y se convierten a COCO-keypoints.

Puntos clave (orden fijo, formato COCO, visibilidad 0 = sin etiquetar, 1 = oculto pero inferido, 2 = visible):
    0 punta        extremo distal (punto medio de las puntas de mordaza si hay dos)
    1 pivote       articulacion de la mordaza (extremo proximal de las fundas)
    2 mordaza_A    punta de la mordaza del lado +perpendicular al eje (mirando hacia la punta)
    3 mordaza_B    punta de la otra mordaza
    4 vastago_1    sobre el eje del vastago, ~0,6 x largo de funda detras del pivote
    5 vastago_2    idem, ~1,2 x largo de funda
"""
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

KEYPOINTS = ["punta", "pivote", "mordaza_A", "mordaza_B", "vastago_1", "vastago_2"]
SKELETON = [[1, 2], [2, 3], [3, 4], [4, 1], [2, 5], [5, 6]]   # indices 1-based (COCO)
CLASES = ["pinza_agarre", "maryland", "tijera", "gancho"]
MANOS = ("izquierda", "derecha")
FORMATO = "endotrainer-ml-keypoints-v1"


def cargar_yaml(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def buscar_config(explicito=None, video=None):
    """config.yaml de SOLO LECTURA: el indicado, el de al lado del video, o el de la raiz del repo."""
    cands = [explicito]
    if video:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(video)), "config.yaml"))
    cands += [os.path.join(RAIZ, "config.yaml"), os.path.join(RAIZ, "config.yaml.example")]
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def rangos_hsv(cfg):
    """{mano: (lower, upper)} desde tracking.markers; si falta, los valores por defecto del repo."""
    t = (cfg or {}).get("tracking") or {}
    mk = t.get("markers")
    if not mk:
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        mk = DEFAULT_MARKERS
    out = {}
    for h in MANOS:
        r = mk.get(h)
        if r and "lower" in r and "upper" in r:
            out[h] = (np.array(r["lower"], np.uint8), np.array(r["upper"], np.uint8))
    return out


def collar_ids(cfg):
    t = (cfg or {}).get("tracking") or {}
    c = t.get("collar") or {}
    ids = c.get("ids") or {"izquierda": [4, 5, 6, 7], "derecha": [8, 9, 10, 11]}
    return {h: [int(i) for i in v] for h, v in ids.items()}, float(c.get("marker_mm", 3.0)), float(c.get("diameter_mm", 5.0))


def cargar_geometria(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "geometria_instrumentos.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def intrinsecos(cfg, w, h, calib=None):
    if calib and os.path.exists(calib):
        with open(calib, encoding="utf-8") as f:
            c = json.load(f)
        return np.asarray(c["K"], float), np.asarray(c.get("dist", [0, 0, 0, 0, 0]), float)
    hfov = float(((cfg or {}).get("camera") or {}).get("hfov_deg", 70.0))
    f = (w / 2) / math.tan(math.radians(hfov) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(5)


def escribir_jsonl(path, filas):
    with open(path, "w", encoding="utf-8") as f:
        for r in filas:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def leer_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
