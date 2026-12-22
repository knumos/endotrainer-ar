#!/usr/bin/env python3
"""Convierte las etiquetas neutras (*.etiquetas.jsonl de autoetiquetar.py) a COCO-keypoints y extrae los cuadros.

uso:
  python tools/ml/a_coco.py SALIDA_ETIQUETAS VIDEO.avi [VIDEO2.avi ...] --salida DATASET_DIR
         [--solo-fuertes] [--val 0.15 --test 0.15] [--enmascarar 0.5 --semilla 0] [--desidentificado]

Privacidad (1.3.73): los cuadros, el COCO, las etiquetas YOLO y el resumen usan el ID neutro (caso_0001...) que
asigno autoetiquetar.py, guardado en SALIDA_ETIQUETAS/casos.json (huella SHA-256 del video, sin su nombre).
Los videos externos exigen --desidentificado.

- Extrae a DATASET_DIR/images/<caso>_<cuadro>.jpg solo los cuadros muestreados que tienen alguna etiqueta.
- Escribe DATASET_DIR/coco_{train,val,test}.json (formato COCO keypoints: bbox, keypoints [x, y, v] x 6, num_keypoints).
- La division es POR VIDEO (nunca por cuadro): videos distintos van a train / val / test.
- --enmascarar p: con probabilidad p por cuadro de TRAIN se ocultan las fundas de color (recoloreadas con el fondo
  cercano) para que el modelo aprenda el instrumento sin marcadores. La mascara viene de autoetiquetar.py.
- Con --yolo DATASET_DIR/yolo se escribe ademas el formato de texto YOLO-pose (solo geometria; no usa ultralytics).
Sin dependencias de ML.
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from etiquetas_comun import (CLASES, KEYPOINTS, SKELETON, cargar_mapa_casos,  # noqa: E402
                             comprobar_desidentificado, comprobar_salida, escribir_imagen_privada,
                             escribir_json_privado, escribir_privado, huella_video, leer_jsonl, preparar_carpeta)


def ocultar_fundas(img, mask):
    """Recolorea la mascara de las fundas con el fondo cercano (inpaint) y conserva algo de textura."""
    m = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    return cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)


def caja(inst, w, h, margen=0.35):
    p = inst["puntos"]
    v = inst["vis"]
    pts = [(p[2 * k], p[2 * k + 1]) for k in range(6) if v[k] > 0]
    x0, y0, x1, y1 = inst.get("caja_funda") or [pts[0][0], pts[0][1], pts[0][0], pts[0][1]]
    for x, y in pts:
        x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
    m = margen * max(x1 - x0, y1 - y0, 10)
    x0, y0 = max(0.0, x0 - m), max(0.0, y0 - m)
    x1, y1 = min(float(w - 1), x1 + m), min(float(h - 1), y1 + m)
    return [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etiquetas_dir")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--solo-fuertes", action="store_true",
                    help="solo etiquetas 'fuerte' (funda + collar de acuerdo). Por defecto tambien entran las 'debil'")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--enmascarar", type=float, default=0.0)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--yolo", action="store_true")
    ap.add_argument("--desidentificado", action="store_true",
                    help="los videos externos ya fueron desidentificados fuera del repositorio (ver tools/ml/README.md)")
    args = ap.parse_args()
    rng = random.Random(args.semilla)
    comprobar_salida(args.salida)
    comprobar_desidentificado(args.videos, args.desidentificado)
    mapa = cargar_mapa_casos(args.etiquetas_dir)
    caso_de = {}
    faltan = []
    for v in args.videos:
        cid = next((c for c, h in mapa.items() if h == huella_video(v)), None)
        if cid is None or not os.path.exists(os.path.join(args.etiquetas_dir, cid + ".etiquetas.jsonl")):
            faltan.append(len(caso_de) + len(faltan) + 1)
            continue
        caso_de[v] = cid
    if faltan:
        raise SystemExit("no hay etiquetas de autoetiquetar.py para el video " + ", ".join(map(str, faltan))
                         + " de la lista (pasa los mismos videos que se etiquetaron y la misma carpeta de etiquetas)")
    preparar_carpeta(args.salida)
    preparar_carpeta(os.path.join(args.salida, "images"))
    vids = sorted(args.videos, key=lambda v: caso_de[v])
    orden = list(vids)
    rng.shuffle(orden)
    n = len(orden)
    n_test = int(round(n * args.test)) if n >= 3 else 0
    n_val = int(round(n * args.val)) if n >= 3 else 0
    if n >= 3:
        n_val, n_test = max(1, n_val), max(1, n_test)
    split_de = {}
    for k, v in enumerate(orden):
        split_de[caso_de[v]] = "test" if k < n_test else ("val" if k < n_test + n_val else "train")
    if n < 3:
        print("[aviso] menos de 3 videos: todo va a train; separa por toma cuando haya mas grabaciones")
    coco = {s: {"info": {"description": "Endotrainer AR - puntos clave de instrumentos (autoetiquetado)"},
                "categories": [{"id": k + 1, "name": c, "keypoints": KEYPOINTS, "skeleton": SKELETON} for k, c in enumerate(CLASES)],
                "images": [], "annotations": []} for s in ("train", "val", "test")}
    img_id, ann_id = 0, 0
    cuenta = {"train": 0, "val": 0, "test": 0, "enmascarados": 0, "sin_etiqueta": 0}
    permitidas = {"fuerte"} if args.solo_fuertes else {"fuerte", "debil"}
    for video in vids:
        base = caso_de[video]
        filas = leer_jsonl(os.path.join(args.etiquetas_dir, base + ".etiquetas.jsonl"))
        cap = cv2.VideoCapture(video)
        split = split_de[base]
        for fila in filas:
            insts = [x for x in fila["instrumentos"] if x["calidad"] in permitidas]
            if not insts:
                cuenta["sin_etiqueta"] += 1
                continue
            i = int(fila["i"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            if not ok:
                continue
            nombre = f"{base}_{i:06d}.jpg"
            if split == "train" and args.enmascarar > 0 and rng.random() < args.enmascarar:
                mp = os.path.join(args.etiquetas_dir, base + "_mascara_fundas", f"{i:06d}.png")
                if os.path.exists(mp):
                    img = ocultar_fundas(img, cv2.imread(mp, cv2.IMREAD_GRAYSCALE))
                    nombre = f"{base}_{i:06d}_oculto.jpg"
                    cuenta["enmascarados"] += 1
            escribir_imagen_privada(os.path.join(args.salida, "images", nombre), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            img_id += 1
            H, W = img.shape[:2]
            coco[split]["images"].append({"id": img_id, "file_name": "images/" + nombre, "width": W, "height": H, "video": base})
            for inst in insts:
                ann_id += 1
                kps = []
                for k in range(6):
                    v = int(inst["vis"][k])
                    kps += [float(inst["puntos"][2 * k]) if v > 0 else 0.0, float(inst["puntos"][2 * k + 1]) if v > 0 else 0.0, v]
                bb = caja(inst, W, H)
                coco[split]["annotations"].append({"id": ann_id, "image_id": img_id,
                                                   "category_id": CLASES.index(inst["clase"]) + 1 if inst["clase"] in CLASES else 1,
                                                   "bbox": bb, "area": round(bb[2] * bb[3], 1), "keypoints": kps,
                                                   "num_keypoints": sum(1 for k in range(6) if inst["vis"][k] > 0),
                                                   "iscrowd": 0, "calidad": inst["calidad"], "fuente": inst["fuente"]})
            cuenta[split] += 1
        cap.release()
    for s, d in coco.items():
        escribir_json_privado(os.path.join(args.salida, f"coco_{s}.json"), d, indent=None)
    if args.yolo:
        for s, d in coco.items():
            ld = os.path.join(args.salida, "yolo", "labels", s)
            preparar_carpeta(ld)
            porimg = {}
            for a in d["annotations"]:
                porimg.setdefault(a["image_id"], []).append(a)
            for im in d["images"]:
                W, H = im["width"], im["height"]
                lineas = []
                for a in porimg.get(im["id"], []):
                    x, y, w, h = a["bbox"]
                    vals = [a["category_id"] - 1, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H]
                    for k in range(6):
                        kx, ky, kv = a["keypoints"][3 * k] / W, a["keypoints"][3 * k + 1] / H, a["keypoints"][3 * k + 2]
                        if kv > 0 and not (0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0):
                            kx, ky, kv = 0.0, 0.0, 0      # fuera de la imagen: sin etiquetar en formato YOLO
                        vals += [kx, ky, kv]
                    lineas.append(" ".join(str(round(v, 6)) if isinstance(v, float) else str(v) for v in vals))
                escribir_privado(os.path.join(ld, os.path.splitext(os.path.basename(im["file_name"]))[0] + ".txt"),
                                 "\n".join(lineas) + ("\n" if lineas else ""))
    cuenta["division_por_video"] = split_de
    escribir_json_privado(os.path.join(args.salida, "resumen_coco.json"), cuenta)
    print(json.dumps(cuenta, ensure_ascii=False))


if __name__ == "__main__":
    main()
