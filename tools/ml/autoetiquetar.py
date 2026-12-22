#!/usr/bin/env python3
"""Autoetiquetado de puntos clave de los instrumentos a partir de grabaciones (Fase 1 del plan YOLO-pose).

uso:
  python tools/ml/autoetiquetar.py VIDEO.avi [VIDEO2.avi ...] --salida SALIDA_DIR
         [--config config.yaml] [--geometria tools/ml/geometria_instrumentos.json] [--calib calib_camera.json]
         [--meta VIDEO.json] [--instrumento izquierda=pinza_agarre --instrumento derecha=maryland]
         [--paso 3] [--vistas 12] [--sin-collar] [--desidentificado] [--config-junto-al-video]

Privacidad (1.3.73): cada video recibe un ID neutro (caso_0001, caso_0002...) y solo ese ID aparece en los nombres de
salida, en el JSONL, en el resumen y en los mensajes. El mapa casos.json de la carpeta de salida guarda la huella
SHA-256 de cada video (no su nombre) para que a_coco.py encuentre sus etiquetas y para reutilizar el mismo ID.
Las tomas de grabar_dataset.py se reconocen por su JSON; cualquier otro video exige --desidentificado.
Las salidas se escriben privadas (storage) y --salida dentro del repositorio solo vale en carpetas ignoradas por git.

Para cada cuadro (uno de cada --paso) y cada mano:
  1. FUNDAS de color (HSV de tracking.markers): componentes de la funda -> eje del vastago buscando la linea oscura
     que sale del centroide de la funda -> sentido (la punta da a fondo claro; detras del pivote sigue el vastago)
     -> punta, pivote, puntas de mordaza y puntos del vastago.
  2. COLLAR ArUco de 3 mm (IDs 4-7 izquierda, 8-11 derecha), si se ve: pose solvePnP IPPE y eje del vastago en la
     imagen. Solo da puntos 3D proyectados si geometria_instrumentos.json tiene las medidas (vernier); si no, se usa
     como comprobacion del eje y del sentido.
  3. Aceptacion: funda valida y, si hay collar, eje y sentido compatibles -> "fuerte"; funda sola -> "debil";
     desacuerdo -> descartado. Huecos cortos (<= 5 cuadros muestreados) se propagan con visibilidad 1.

Salida por video: <caso>.etiquetas.jsonl (formato neutro), <caso>_mascara_fundas/ (mascaras PNG de las fundas,
para el aumento que las oculta), vistas_previas/<caso>_*.png (SOLO revision fuera del simulador) y resumen.json.
No importa ultralytics ni ningun framework de ML. No modifica el simulador ni ninguna configuracion.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from etiquetas_comun import (CLASES, FORMATO, KEYPOINTS, MANOS, MAPA_CASOS, asignar_caso, buscar_config,  # noqa: E402
                             cargar_geometria, cargar_mapa_casos, cargar_yaml, collar_ids, comprobar_desidentificado,
                             comprobar_salida, escribir_imagen_privada, escribir_json_privado, escribir_jsonl,
                             huella_video, intrinsecos, preparar_carpeta, rangos_hsv, sha256_archivo)

MIN_AREA = 150
ESCALA = 0.5


# ----------------------------------------------------------------------------- utilidades de imagen
def componentes(mask, min_area=MIN_AREA):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    return [np.argwhere(lab == i)[:, ::-1].astype(np.float64) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]


def gris_trabajo(frame, escala=ESCALA):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if escala != 1.0:
        g = cv2.resize(g, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)


def _largo_rayo(tx, ty, u, w, h):
    ts = []
    if u[0] > 1e-9:
        ts.append((w - 1 - tx) / u[0])
    elif u[0] < -1e-9:
        ts.append(-tx / u[0])
    if u[1] > 1e-9:
        ts.append((h - 1 - ty) / u[1])
    elif u[1] < -1e-9:
        ts.append(-ty / u[1])
    return max(1.0, min(ts)) if ts else 1.0


def _contraste_linea(gray, tx, ty, a_deg, skip, lado, paso=2.0):
    """Cuanto mas oscuro es el rayo que sus dos lados (linea oscura = vastago)."""
    h, w = gray.shape
    u = (math.cos(math.radians(a_deg)), math.sin(math.radians(a_deg)))
    L = _largo_rayo(tx, ty, u, w, h)
    if L < skip + 10:
        return 0.0
    ts = np.arange(skip, L - 1, paso)
    xs = (tx + ts * u[0]).astype(np.float32)
    ys = (ty + ts * u[1]).astype(np.float32)
    c = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR).ravel()
    n = (-u[1], u[0])
    lados = [cv2.remap(gray, (xs + s * lado * n[0]).astype(np.float32), (ys + s * lado * n[1]).astype(np.float32),
                       cv2.INTER_LINEAR).ravel() for s in (-1, 1)]
    return float(np.mean(np.clip(np.minimum(lados[0] - c, lados[1] - c), 0, 80)))


def eje_vastago(gray, centro, skip=6.0, lado=12.0):
    """Direccion (angulo en grados, sin sentido) de la linea oscura del vastago que pasa por 'centro'."""
    tx, ty = float(centro[0]), float(centro[1])
    angs = np.arange(0.0, 360.0, 2.0)
    sc = np.array([_contraste_linea(gray, tx, ty, a, skip, lado) for a in angs])
    a0 = float(angs[int(np.argmax(sc))])
    fino = np.arange(a0 - 2.0, a0 + 2.01, 0.25)
    fs = np.array([_contraste_linea(gray, tx, ty, a, skip, lado) for a in fino])
    a = float(fino[int(np.argmax(fs))]) % 360.0
    dif = np.abs((angs - a + 180.0) % 360.0 - 180.0)
    segundo = float(sc[(dif > 25.0) & (dif < 155.0)].max()) if np.any((dif > 25.0) & (dif < 155.0)) else 0.0
    return a, float(fs.max()), float(fs.max() - segundo)


def _media_mas_alla(gray, escala, c, eje, t_fin, L, signo):
    vals = []
    for k in np.linspace(0.08, 0.45, 8):
        p = (c + eje * (t_fin + signo * k * L)) * escala
        x = float(np.clip(p[0], 2, gray.shape[1] - 3))
        y = float(np.clip(p[1], 2, gray.shape[0] - 3))
        vals.append(float(cv2.getRectSubPix(gray, (5, 5), (x, y)).mean()))
    return float(np.mean(vals))


def _ang_dif(a, b, periodo=180.0):
    d = abs(a - b) % periodo
    return min(d, periodo - d)


# ----------------------------------------------------------------------------- fundas
def etiquetar_fundas(frame, mask, gray, escala=ESCALA):
    cs = componentes(mask)
    if not cs:
        return None
    todos = np.vstack(cs)
    c = todos.mean(0)
    ang, score, margen = eje_vastago(gray, c * escala)
    # el eje sin sentido: se orienta luego. eje0 = direccion del angulo hallado
    eje = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    t = (todos - c) @ eje
    t0, t1 = float(np.percentile(t, 2)), float(np.percentile(t, 98))
    L = t1 - t0
    if L < 12:
        return None
    b_mas = _media_mas_alla(gray, escala, c, eje, t1, L, +1)    # mas alla del extremo +eje
    b_menos = _media_mas_alla(gray, escala, c, eje, t0, L, -1)  # mas alla del extremo -eje
    # la punta da a fondo claro; detras del pivote sigue el vastago (mas oscuro)
    if b_mas < b_menos:
        eje = -eje
        t = -t
        t0, t1 = -t1, -t0
    prox = c + eje * t0
    perp = np.array([-eje[1], eje[0]])
    mordazas = []
    for p in cs:
        tt = (p - c) @ eje
        k = tt >= np.percentile(tt, 92)
        mordazas.append(p[k].mean(0))
    if len(mordazas) == 1:
        # funda unica (cerrada o una sola pieza): extremos laterales del 8 % distal
        p = cs[0]
        tt = (p - c) @ eje
        dist = p[tt >= np.percentile(tt, 92)]
        q = (dist - c) @ perp
        mordazas = [dist[int(np.argmax(q))], dist[int(np.argmin(q))]]
        if np.linalg.norm(mordazas[0] - mordazas[1]) < 4.0:
            mordazas = [dist.mean(0)]
    mordazas.sort(key=lambda j: -((j - c) @ perp))
    punta = np.mean(mordazas, axis=0) if len(mordazas) >= 2 else mordazas[0]
    vast = [prox - eje * 0.6 * L, prox - eje * 1.2 * L]
    H, W = frame.shape[:2]

    def dentro(p):
        return 0 <= p[0] < W and 0 <= p[1] < H

    kp = [punta, prox] + ([mordazas[0], mordazas[1]] if len(mordazas) >= 2 else [mordazas[0], None]) + vast
    puntos, vis = [], []
    for p in kp:
        if p is None:
            puntos += [0.0, 0.0]
            vis.append(0)
        else:
            puntos += [round(float(p[0]), 1), round(float(p[1]), 1)]
            vis.append(2 if dentro(p) else 1)
    xs, ys = todos[:, 0], todos[:, 1]
    caja = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    return {"puntos": puntos, "vis": vis, "eje_deg": round(math.degrees(math.atan2(eje[1], eje[0])) % 360.0, 1),
            "largo_funda_px": round(L, 1), "contraste": round(score, 1), "margen": round(margen, 1),
            "dif_sentido": round(abs(b_mas - b_menos), 1), "componentes": len(cs), "caja_funda": caja,
            "prox": prox, "eje": eje, "L": L}


# ----------------------------------------------------------------------------- collar
class Collar:
    def __init__(self, cfg, K, dist):
        ids, mm, diam = collar_ids(cfg)
        a = ((cfg or {}).get("aruco") or {}).get("dict", "DICT_4X4_50")
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a)), cv2.aruco.DetectorParameters())
        self.mano_de = {i: h for h, v in ids.items() for i in v}
        s = mm / 2000.0
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
        self.K, self.dist, self.radio = K, dist, diam / 2000.0

    def detectar(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(g)
        out = {}
        if ids is None:
            return out
        for cnr, i in zip(corners, np.ravel(ids)):
            h = self.mano_de.get(int(i))
            if h is None:
                continue
            I = cnr.reshape(4, 2).astype(np.float64)
            ok, r, t = cv2.solvePnP(self.obj, I, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            R, _ = cv2.Rodrigues(r)
            pr, _ = cv2.projectPoints(self.obj, r, t, self.K, self.dist)
            rep = float(np.sqrt(((pr.reshape(-1, 2) - I) ** 2).sum(1).mean()))
            cand = {"id": int(i), "R": R, "t": t.ravel(), "esquinas": I, "reproj": round(rep, 2),
                    "lado_px": round(float(np.mean(np.linalg.norm(I - np.roll(I, -1, axis=0), axis=1))), 1)}
            if h not in out or rep < out[h]["reproj"]:
                out[h] = cand
        return out


def proyectar(P, K, dist):
    p, _ = cv2.projectPoints(np.asarray(P, np.float64).reshape(-1, 3), np.zeros(3), np.zeros(3), K, dist)
    return p.reshape(-1, 2)


def puntos_collar(col, eje_img, geom, tipo, K, dist, gancho=False):
    """Puntos clave proyectados desde la pose del collar. Devuelve None si faltan medidas."""
    g = (geom.get("instrumentos") or {}).get(tipo) or {}
    d_piv, d_punta = g.get("collar_a_pivote_mm"), g.get("pivote_a_punta_mm")
    if d_piv is None or d_punta is None:
        return None
    R, t = col["R"], col["t"]
    centro = t - R[:, 2] * (float((geom.get("collar") or {}).get("diameter_mm", 5.0)) / 2000.0)
    mejor = None
    for k in (0, 1):                      # el eje del vastago es uno de los ejes del plano del marcador
        a3 = R[:, k]
        for s in (1.0, -1.0):
            eje3 = a3 * s
            piv = centro + eje3 * (float(d_piv) / 1000.0)
            pun = piv + eje3 * (float(d_punta) / 1000.0)
            pp = proyectar([piv, pun], K, dist)
            v = pp[1] - pp[0]
            if np.linalg.norm(v) < 1e-6:
                continue
            v = v / np.linalg.norm(v)
            cosang = float(v @ eje_img)
            if mejor is None or cosang > mejor[0]:
                v1 = float(g.get("vastago_1_mm") or 30) / 1000.0
                v2 = float(g.get("vastago_2_mm") or 60) / 1000.0
                mejor = (cosang, pp, proyectar([piv - eje3 * v1, piv - eje3 * v2], K, dist))
    if mejor is None or mejor[0] < 0.8:
        return None
    pp, vv = mejor[1], mejor[2]
    return {"pivote": pp[0], "punta": pp[1], "vastago": vv, "gancho": gancho}


# ----------------------------------------------------------------------------- principal
def leer_meta(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def procesar(video, args, cfg, geom, caso):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"no se pudo abrir el video {caso}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rangos = rangos_hsv(cfg)
    K, dist = intrinsecos(cfg, W, H, args.calib)
    collar = None if args.sin_collar else Collar(cfg, K, dist)
    meta = leer_meta(args.meta or os.path.splitext(video)[0] + ".json")
    tipos = dict((geom.get("por_mano_por_defecto") or {}))
    tipos.update(meta.get("instrumentos") or {})
    for kv in args.instrumento or []:
        k, v = kv.split("=", 1)
        tipos[k.strip()] = v.strip()
    base = caso
    preparar_carpeta(args.salida)
    dir_masks = os.path.join(args.salida, base + "_mascara_fundas")
    dir_prev = os.path.join(args.salida, "vistas_previas")
    preparar_carpeta(dir_masks)
    preparar_carpeta(dir_prev)
    stats = {h: {"fuerte": 0, "debil": 0, "descartado": 0, "sin_funda": 0, "collar_visto": 0, "propagado": 0} for h in MANOS}
    motivos = {}
    filas = []
    ult = {h: None for h in MANOS}     # (indice_muestra, fila_inst) ultimo aceptado
    muestras = list(range(0, n, max(1, args.paso)))
    prev_cada = max(1, len(muestras) // max(1, args.vistas)) if args.vistas else 0
    idx_m = 0
    for i in muestras:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        gray = gris_trabajo(frame)
        cols = collar.detectar(frame) if collar is not None else {}
        mascaras = np.zeros((H, W), np.uint8)
        fila = {"formato": FORMATO, "video": caso, "i": int(i), "w": W, "h": H,
                "bloque": meta.get("bloque"), "instrumentos": []}
        vista = frame.copy() if prev_cada and idx_m % prev_cada == 0 else None
        for mano in MANOS:
            if mano not in rangos:
                continue
            lo, hi = rangos[mano]
            m = cv2.inRange(hsv, lo, hi)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mascaras |= m
            st = stats[mano]
            tipo = tipos.get(mano, "pinza_agarre")
            if mano in cols:
                st["collar_visto"] += 1
            fu = etiquetar_fundas(frame, m, gray)
            inst = None
            if fu is None:
                st["sin_funda"] += 1
            else:
                calidad, motivo = "debil", None
                if fu["dif_sentido"] < args.min_dif_sentido:
                    calidad, motivo = "descartado", "sentido ambiguo"
                elif fu["contraste"] < args.min_contraste:
                    calidad, motivo = "descartado", "vastago poco visible"
                col = cols.get(mano)
                if col is not None and calidad != "descartado":
                    calidad = "fuerte"
                    pc = puntos_collar(col, fu["eje"], geom, tipo, K, dist, gancho=(tipo == "gancho"))
                    if pc is not None:
                        err = float(np.linalg.norm(pc["punta"] - np.array(fu["puntos"][0:2])))
                        fu["error_collar_px"] = round(err, 1)
                        if err > args.max_desacuerdo_px:
                            calidad, motivo = "descartado", "collar y funda no concuerdan"
                if calidad == "descartado":
                    motivos[motivo] = motivos.get(motivo, 0) + 1
                st[calidad] += 1
                if calidad != "descartado":
                    inst = {"mano": mano, "clase": tipo if tipo in CLASES else "pinza_agarre", "calidad": calidad,
                            "fuente": "funda+collar" if (col is not None and calidad == "fuerte") else "funda",
                            "puntos": fu["puntos"], "vis": fu["vis"], "caja_funda": [round(v, 1) for v in fu["caja_funda"]],
                            "eje_deg": fu["eje_deg"], "largo_funda_px": fu["largo_funda_px"]}
                    if "error_collar_px" in fu:
                        inst["error_collar_px"] = fu["error_collar_px"]
                    if tipo == "gancho":
                        inst["vis"][3] = 0
            if inst is None and ult[mano] is not None and idx_m - ult[mano][0] <= args.propagar_muestras:
                prev = ult[mano][1]
                inst = dict(prev)
                inst["calidad"], inst["fuente"] = "debil", "propagado"
                inst["vis"] = [1 if v > 0 else 0 for v in prev["vis"]]
                st["propagado"] += 1
            if inst is not None:
                if inst["fuente"] != "propagado":
                    ult[mano] = (idx_m, inst)
                fila["instrumentos"].append(inst)
                if vista is not None:
                    dibujar(vista, inst)
        escribir_imagen_privada(os.path.join(dir_masks, f"{i:06d}.png"), mascaras)
        if vista is not None:
            escribir_imagen_privada(os.path.join(dir_prev, f"{base}_{i:06d}.png"), vista)
        filas.append(fila)
        idx_m += 1
    cap.release()
    escribir_jsonl(os.path.join(args.salida, base + ".etiquetas.jsonl"), filas)
    return {"video": caso, "cuadros": n, "muestreados": len(filas), "por_mano": stats,
            "motivos_descarte": motivos, "collar_usado": collar is not None}


COLORES = [(0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 255, 0), (0, 165, 255), (0, 165, 255)]


def dibujar(img, inst):
    """Solo para imagenes de revision fuera del simulador."""
    p, v = inst["puntos"], inst["vis"]
    for k in range(6):
        if v[k] > 0:
            cv2.circle(img, (int(p[2 * k]), int(p[2 * k + 1])), 6, COLORES[k], 2 if v[k] == 2 else 1)
    cv2.putText(img, f"{inst['mano'][:3]} {inst['calidad']}", (int(p[2]), int(p[3]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 0, 255), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--config")
    ap.add_argument("--geometria")
    ap.add_argument("--calib")
    ap.add_argument("--meta")
    ap.add_argument("--instrumento", action="append", help="mano=tipo, p. ej. derecha=maryland")
    ap.add_argument("--paso", type=int, default=3, help="toma 1 de cada N cuadros")
    ap.add_argument("--vistas", type=int, default=12, help="imagenes de revision por video (0 = ninguna)")
    ap.add_argument("--sin-collar", action="store_true")
    ap.add_argument("--min-dif-sentido", type=float, default=25.0)
    ap.add_argument("--min-contraste", type=float, default=8.0)
    ap.add_argument("--max-desacuerdo-px", type=float, default=12.0)
    ap.add_argument("--propagar-muestras", type=int, default=2)
    ap.add_argument("--desidentificado", action="store_true",
                    help="los videos externos ya fueron desidentificados fuera del repositorio (ver tools/ml/README.md)")
    ap.add_argument("--config-junto-al-video", action="store_true",
                    help="permite usar un config.yaml que este en la carpeta del video (por defecto se ignora)")
    args = ap.parse_args()
    geom = cargar_geometria(args.geometria)
    comprobar_salida(args.salida)
    origenes = comprobar_desidentificado(args.videos, args.desidentificado,
                                         args.meta if len(args.videos) == 1 else None)
    preparar_carpeta(args.salida)
    mapa = cargar_mapa_casos(args.salida)
    resumen = []
    for v, origen in zip(args.videos, origenes):
        caso = asignar_caso(mapa, huella_video(v))
        escribir_json_privado(os.path.join(args.salida, MAPA_CASOS), mapa)
        cfgp = buscar_config(args.config, v, args.config_junto_al_video)
        cfg = cargar_yaml(cfgp)
        r = procesar(v, args, cfg, geom, caso)
        r["origen"] = origen
        r["config"] = os.path.basename(cfgp) if cfgp else None
        r["config_sha256"] = sha256_archivo(cfgp)
        resumen.append(r)
        print(json.dumps(r, ensure_ascii=False))
    escribir_json_privado(os.path.join(args.salida, "resumen.json"), resumen)


if __name__ == "__main__":
    main()
