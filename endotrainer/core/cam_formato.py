"""1.3.44: verificacion del formato REAL de la camara tras abrirla y reintentos con otras secuencias de apertura.

Hallazgo en la LOQ de Oswaldo (22 nov 2026, Endoskill / Medclimber T3306, indice 1, DirectShow): con MJPG la camara da
22,4 FPS; si el driver se queda en YUY2 o NV12 da 2,0 FPS exactos (~490 ms por lectura) a cualquier resolucion. Es
intermitente: dos sesiones con la misma v1.3.43 quedaron una en MJPG y otra en YUY2. Por eso, tras abrir:
  1. se lee el FOURCC real y se miden los FPS durante ~1 s (como mucho `max_frames` lecturas);
  2. si se pidio un FOURCC y quedo otro, o los FPS medidos son < la mitad de los del driver (o del pedido si el driver no
     informa), se reintenta con OTRA secuencia hasta `reintentos` veces;
  3. se devuelve un informe con todos los intentos y la secuencia que funciono (va al JSON de sesion).
Secuencias:
  ambos           FOURCC antes Y despues del tamano/fps (lo de 1.3.22, el defecto)
  params          FOURCC/tamano/fps como parametros de apertura de VideoCapture (OpenCV >= 4.6)
  antes_tamano    FOURCC solo antes del tamano/fps
  despues_tamano  FOURCC solo despues del tamano/fps
  reabrir         release + pausa corta + reapertura con 'ambos'
Lo usan endotrainer/core/camera.py (simulador) y tools/diag_camara.py (para medir lo mismo que usa el simulador).
Sin dependencias de la GUI; probado con un VideoCapture falso (tests/test_cam_formato.py)."""
import time

import cv2

SECUENCIAS = ("ambos", "params", "antes_tamano", "despues_tamano", "reabrir")
UMBRAL_FRACCION = 0.5        # FPS medidos < 50 % de los del driver = formato lento (YUY2/NV12 por USB 2.0)
PROBE_S = 1.0                # ventana de medida (s)
PROBE_FRAMES = 8             # o este numero de lecturas, lo que llegue antes


def fourcc_str(v):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    s = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))
    return s if v and s.isprintable() else None


def _get(cap, prop):
    try:
        return cap.get(prop)
    except Exception:
        return 0


def orden_reintentos(inicial="ambos"):
    """Secuencias a probar despues de la inicial (sin repetirla)."""
    return [s for s in ("params", "antes_tamano", "despues_tamano", "reabrir", "ambos") if s != inicial]


def abrir_secuencia(cap_cls, index, api, fourcc, w, h, fps, secuencia, extra=None, sleep=time.sleep):
    """Abre y configura con una secuencia. Devuelve (cap abierto o None, dict con lo pedido/aplicado)."""
    code = cv2.VideoWriter_fourcc(*fourcc) if fourcc else None
    det = {"secuencia": secuencia}
    if secuencia == "reabrir":
        sleep(0.3)                    # algunos drivers DirectShow necesitan soltar el dispositivo antes de reabrir
    if secuencia == "params" and code is not None:
        prm = [cv2.CAP_PROP_FOURCC, code, cv2.CAP_PROP_FRAME_WIDTH, int(w), cv2.CAP_PROP_FRAME_HEIGHT, int(h)]
        if fps:
            prm += [cv2.CAP_PROP_FPS, int(fps)]
        try:
            cap = cap_cls(index, api, prm)
        except TypeError:             # OpenCV < 4.6: sin parametros de apertura
            det["nota"] = "OpenCV sin parametros de apertura"
            return None, det
    else:
        cap = cap_cls(index, api)
    if not cap.isOpened():
        cap.release()
        return None, det
    antes = secuencia in ("ambos", "antes_tamano", "reabrir")
    despues = secuencia in ("ambos", "despues_tamano", "reabrir")
    if code is not None and antes:
        cap.set(cv2.CAP_PROP_FOURCC, code)
        det["antes_del_tamano"] = fourcc_str(_get(cap, cv2.CAP_PROP_FOURCC))
    if secuencia != "params":
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
    if code is not None and despues:
        det["set_aceptado"] = bool(cap.set(cv2.CAP_PROP_FOURCC, code))
    det["tras_tamano"] = fourcc_str(_get(cap, cv2.CAP_PROP_FOURCC))
    if extra is not None:
        extra(cap)
    return cap, det


def medir(cap, clock=time.perf_counter, probe_s=PROBE_S, max_frames=PROBE_FRAMES):
    """Lee hasta max_frames frames o probe_s segundos. -> (fps_medido o None, ultimo frame o None, n)."""
    ok, f = cap.read()
    if not (ok and f is not None and getattr(f, "size", 0)):
        return None, None, 0
    last = f; n = 0; t0 = clock(); dt = 0.0
    while n < max_frames:
        ok, fr = cap.read()
        dt = clock() - t0
        if ok and fr is not None and getattr(fr, "size", 0):
            n += 1; last = fr
        if dt >= probe_s:
            break
    fps = round(n / dt, 1) if n and dt > 0 else None
    return fps, last, n


def evaluar(fourcc_pedido, fourcc_real, fps_medido, fps_driver, fps_pedido):
    """-> (ok, motivo). ok = formato aplicado y FPS >= UMBRAL_FRACCION de los del driver (o del pedido)."""
    if fourcc_pedido and fourcc_real and fourcc_real != fourcc_pedido:
        return False, f"formato {fourcc_real} (se pidio {fourcc_pedido})"
    ref = fps_driver or fps_pedido
    if fps_medido is not None and ref and fps_medido < UMBRAL_FRACCION * float(ref):
        return False, f"{fps_medido:.1f} FPS medidos (< {UMBRAL_FRACCION:.0%} de {float(ref):.0f})"
    return True, ""


def abrir_verificado(cap_cls, index, api, fourcc, w, h, fps, inicial="ambos", reintentos=3, extra=None,
                     clock=time.perf_counter, sleep=time.sleep, probe_s=PROBE_S, max_frames=PROBE_FRAMES, log=print):
    """Abre con `inicial`; si el formato o los FPS fallan, reintenta con otras secuencias (como mucho `reintentos`).
    Devuelve (cap, frame_pendiente, informe). cap None = no abre o no entrega imagen con el FOURCC pedido (el llamador
    decide el respaldo). Cada intento fallido se LIBERA antes del siguiente (DirectShow no abre dos veces el mismo
    dispositivo). Si ninguno pasa, se reabre con la mejor secuencia vista (formato correcto y mas FPS)."""
    intentos = []; best = None; seqs = [inicial] + orden_reintentos(inicial)[:max(0, int(reintentos))]
    cap = frame = rec = None
    for k, sec in enumerate(seqs):
        cap, det = abrir_secuencia(cap_cls, index, api, fourcc, w, h, fps, sec, extra, sleep)
        if cap is None:
            intentos.append({**det, "abre": False}); rec = None; continue
        fps_m, frame, n = medir(cap, clock, probe_s, max_frames)
        real = fourcc_str(_get(cap, cv2.CAP_PROP_FOURCC))
        drv = float(_get(cap, cv2.CAP_PROP_FPS) or 0) or None
        if frame is None:
            intentos.append({**det, "abre": True, "imagen": False, "formato": real})
            cap.release(); cap = rec = None
            if k == 0:                # sin imagen con el FOURCC pedido: respaldo del llamador (sin forzar formato)
                break
            continue
        ok, motivo = evaluar(fourcc, real, fps_m, drv, fps)
        rec = {**det, "abre": True, "imagen": True, "formato": real, "fps_medido": fps_m, "fps_driver": drv,
               "lecturas": n, "ok": ok, **({"motivo": motivo} if motivo else {})}
        intentos.append(rec)
        score = (ok, (real == fourcc) if fourcc else True, fps_m or 0.0)
        if best is None or score > best[0]:
            best = (score, sec)
        if ok:
            break
        if k < len(seqs) - 1:
            log(f"[camara] {index}: {motivo} con la secuencia '{sec}'; reintento {k + 1}/{len(seqs) - 1}")
            cap.release(); cap = rec = None
        else:
            log(f"[camara] {index}: {motivo} con la secuencia '{sec}' (sin mas reintentos)")
    info = {"intentos": intentos, "secuencia_ok": None, "lenta": False, "aviso": None}
    if best is None:
        if cap is not None:
            cap.release()
        return None, None, info
    if rec is None or rec["secuencia"] != best[1]:      # el ultimo abierto no es el mejor: reabrir con la mejor
        if cap is not None:
            cap.release()
        cap, det = abrir_secuencia(cap_cls, index, api, fourcc, w, h, fps, best[1], extra, sleep)
        if cap is None:
            return None, None, info
        fps_m, frame, n = medir(cap, clock, probe_s, max_frames)
        if frame is None:
            cap.release(); return None, None, info
        real = fourcc_str(_get(cap, cv2.CAP_PROP_FOURCC)); drv = float(_get(cap, cv2.CAP_PROP_FPS) or 0) or None
        ok, motivo = evaluar(fourcc, real, fps_m, drv, fps)
        rec = {**det, "abre": True, "imagen": True, "formato": real, "fps_medido": fps_m, "fps_driver": drv, "lecturas": n,
               "ok": ok, "reapertura_mejor": True, **({"motivo": motivo} if motivo else {})}
        intentos.append(rec)
    info.update(secuencia=rec["secuencia"], formato=rec["formato"], fps_medido=rec["fps_medido"], fps_driver=rec["fps_driver"])
    if rec["ok"]:
        info["secuencia_ok"] = rec["secuencia"]
    else:
        info["lenta"] = True
        info["aviso"] = (f"CÁMARA LENTA: {rec['fps_medido'] or '?'} FPS en formato {rec['formato'] or '?'} "
                         f"(se pidió {fourcc or 'el del driver'}). Cierra y vuelve a abrir el simulador o reconecta la cámara.")
    return cap, frame, info
