#!/usr/bin/env python3
"""Grabacion guiada del dataset de instrumentos (Fase 1 del plan YOLO-pose).

uso:
  python tools/ml/grabar_dataset.py [--camara 0] [--salida ml_capturas] [--config config.yaml]
         [--izquierda pinza_agarre] [--derecha pinza_agarre] [--sin-marcadores]

Abre la camara por su cuenta (NO usa session.record_video ni cambia config.yaml: solo lo LEE para indice,
resolucion y FOURCC). Muestra en pantalla el bloque del protocolo y guarda, por toma:
  ml_capturas/AAAAMMDD/<bloque>_<instrumento(s)>_<HHMMSS>.avi   video CRUDO MJPG, sin audio
  ml_capturas/AAAAMMDD/<...>.json                               bloque, instrumentos por mano, marcadores si/no, luz
Teclas: ESPACIO empieza/termina una toma (<= 2 min) | N / P bloque siguiente/anterior | M marcadores si/no
        L cambia la luz anotada | 1..4 instrumento de la mano izquierda | 5..8 instrumento de la derecha | Q salir.
Bloques: A limpio con marcadores | B con tejido que tapa | C dos instrumentos | D sin marcadores | E luz.
Sin dependencias de ML. Los videos NO se suben a git (ml_capturas/ esta en .gitignore).
"""
import argparse
import datetime
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from etiquetas_comun import CLASES, RAIZ, buscar_config, cargar_yaml  # noqa: E402

BLOQUES = [
    ("A", "limpio, marcadores visibles: barrido lento, abrir/cerrar cada ~3 s, giro +-90, cerca/lejos, inclinaciones"),
    ("B", "con tejido que tapa: pad, gasa o grasa simulada sobre punta, collar o funda; sujetar y levantar tejido"),
    ("C", "dos instrumentos: cruzandose y tapandose; transferencia de una ficha de mano a mano"),
    ("D", "SIN marcadores (conjunto de prueba real): instrumentos sin funda ni collar"),
    ("E", "luz: LED coaxial al 50 %, al 100 % (reflejos) y luz de cuarto encendida/apagada"),
]
LUCES = ["LED coaxial normal", "LED coaxial 50 %", "LED coaxial 100 %", "luz de cuarto encendida", "luz de cuarto apagada"]
MAX_TOMA_S = 120.0


def abrir_camara(cfg, indice):
    cam = (cfg or {}).get("camera") or {}
    idx = indice if indice is not None else int(cam.get("index", 0))
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
    if not cap.isOpened() and os.name == "nt":
        cap = cv2.VideoCapture(idx)
    fourcc = cam.get("fourcc", "MJPG")
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(fourcc)[:4]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get("width", 1280)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get("height", 720)))
    cap.set(cv2.CAP_PROP_FPS, int(cam.get("fps", 30)))
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camara", type=int)
    ap.add_argument("--salida", default=os.path.join(RAIZ, "ml_capturas"))
    ap.add_argument("--config")
    ap.add_argument("--izquierda", default="pinza_agarre", choices=CLASES)
    ap.add_argument("--derecha", default="pinza_agarre", choices=CLASES)
    ap.add_argument("--sin-marcadores", action="store_true")
    ap.add_argument("--fps-archivo", type=float, default=30.0)
    args = ap.parse_args()
    cfgp = buscar_config(args.config)
    cfg = cargar_yaml(cfgp)
    cap = abrir_camara(cfg, args.camara)
    if not cap.isOpened():
        raise SystemExit("no se pudo abrir la camara (revisa camera.index en config.yaml o usa --camara N)")
    dia = datetime.datetime.now().strftime("%Y%m%d")
    carpeta = os.path.join(args.salida, dia)
    os.makedirs(carpeta, exist_ok=True)
    bloque = 0
    instr = {"izquierda": args.izquierda, "derecha": args.derecha}
    marcadores = not args.sin_marcadores
    luz = 0
    escritor, toma, t0, n_toma, tomas = None, None, 0.0, 0, 0
    print(f"config leida: {cfgp or 'ninguna'} | salida: {carpeta}")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("sin imagen de la camara")
            break
        ahora = time.perf_counter()
        if escritor is not None:
            escritor.write(frame)
            n_toma += 1
            if ahora - t0 >= MAX_TOMA_S:
                tecla_auto = ord(" ")
            else:
                tecla_auto = None
        else:
            tecla_auto = None
        vista = frame.copy()
        b = BLOQUES[bloque]
        lineas = [f"Bloque {b[0]}: {b[1]}",
                  f"Izq: {instr['izquierda']}   Der: {instr['derecha']}   marcadores: {'si' if marcadores else 'no'}   luz: {LUCES[luz]}",
                  ("GRABANDO %.0f s (toma %d cuadros)  ESPACIO = terminar" % (ahora - t0, n_toma)) if escritor is not None
                  else f"ESPACIO = grabar | N/P bloque | M marcadores | L luz | 1-4 izq | 5-8 der | Q salir | tomas: {tomas}"]
        for k, txt in enumerate(lineas):
            col = (0, 0, 255) if (k == 2 and escritor is not None) else (255, 255, 255)
            cv2.putText(vista, txt, (12, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(vista, txt, (12, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)
        cv2.imshow("Endotrainer - grabacion dataset ML", vista)
        k = cv2.waitKey(1) & 0xFF
        if tecla_auto is not None:
            k = tecla_auto
        if k in (ord("q"), 27):
            if escritor is not None:
                k = ord(" ")
            else:
                break
        if k == ord(" "):
            if escritor is None:
                hhmmss = datetime.datetime.now().strftime("%H%M%S")
                nombre = f"{b[0]}_{instr['izquierda']}-{instr['derecha']}_{hhmmss}"
                ruta = os.path.join(carpeta, nombre + ".avi")
                H, W = frame.shape[:2]
                escritor = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"MJPG"), args.fps_archivo, (W, H))
                if not escritor.isOpened():
                    print("no se pudo crear", ruta)
                    escritor = None
                    continue
                toma, t0, n_toma = (nombre, b[0]), ahora, 0
            else:
                escritor.release()
                nombre, bl = toma
                meta = {"bloque": bl, "instrumentos": dict(instr), "marcadores": marcadores, "luz": LUCES[luz],
                        "cuadros": n_toma, "duracion_s": round(ahora - t0, 1), "fecha": dia}
                with open(os.path.join(carpeta, nombre + ".json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=1)
                print("guardada", nombre, meta)
                escritor, toma, tomas = None, None, tomas + 1
            if k in (ord("q"), 27):
                break
        elif escritor is None:
            if k in (ord("n"), ord("N")):
                bloque = (bloque + 1) % len(BLOQUES)
                if BLOQUES[bloque][0] == "D":
                    marcadores = False
            elif k in (ord("p"), ord("P")):
                bloque = (bloque - 1) % len(BLOQUES)
            elif k in (ord("m"), ord("M")):
                marcadores = not marcadores
            elif k in (ord("l"), ord("L")):
                luz = (luz + 1) % len(LUCES)
            elif ord("1") <= k <= ord("4"):
                instr["izquierda"] = CLASES[k - ord("1")]
            elif ord("5") <= k <= ord("8"):
                instr["derecha"] = CLASES[k - ord("5")]
    if escritor is not None:
        escritor.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
