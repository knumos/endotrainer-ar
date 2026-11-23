"""Fuente de video multiplataforma con reintento y fallback sintetico.
1.3.44: tras abrir con FOURCC se verifica el formato REAL y los FPS de ~1 s; si quedo otro formato o va a < la mitad
de los FPS del driver, hasta 3 reintentos con otras secuencias (cam_formato.py) y aviso si sigue lenta.
1.3.22: FOURCC pedido otra vez tras el tamano/fps (DirectShow lo reinicia) y resultado en el informe.
1.3.21: FOURCC (MJPG por defecto en el 3D: en USB 2.0 el YUY2 a 1280x720 suele dar 5-10 fps; sesion real del 9 nov
2026: lectura de camara 136 ms/frame) y captura en hilo con semantica de "ultimo frame": read() espera un frame NUEVO
(o devuelve el anterior con fresh=False tras un tiempo), asi la lectura se solapa con el render y nunca se puntua dos
veces el mismo frame (guardia fresh/congelada de 1.3.12)."""
import math, sys, threading, time
from collections import deque
import cv2
import numpy as np

BACKENDS = {"any": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2,
            "avfoundation": cv2.CAP_AVFOUNDATION}


def auto_backends():
    if sys.platform.startswith("win"):
        return ["dshow", "msmf", "any"]
    if sys.platform == "darwin":
        return ["avfoundation", "any"]
    return ["v4l2", "any"]


MARKER_BGR = {"izquierda": (255, 255, 0), "derecha": (0, 255, 0)}   # cian / verde


def draw_instrument(img, tip, hand, opening=None):
    """Instrumento simulado con marcador de color en la punta (para --test y demos).
    opening (px): dibuja dos mordazas con una marca de color cada una, separadas perpendicularmente al vastago."""
    h, w = img.shape[:2]
    base = (int(w * 0.08), h) if hand == "izquierda" else (int(w * 0.92), h)
    t = max(3, w // 150)
    cv2.line(img, base, tip, (170, 170, 170), t * 2, cv2.LINE_AA)
    cv2.line(img, base, tip, (210, 210, 210), max(1, t // 2), cv2.LINE_AA)
    r = max(5, w // 110)
    if opening:
        dx, dy = tip[0] - base[0], tip[1] - base[1]; n = math.hypot(dx, dy) or 1.0
        px, py = -dy / n * opening / 2, dx / n * opening / 2
        for sgn in (-1, 1):
            j = (int(round(tip[0] + sgn * px)), int(round(tip[1] + sgn * py)))
            cv2.line(img, tip, j, (190, 190, 190), max(2, t), cv2.LINE_AA)
            cv2.circle(img, j, r, MARKER_BGR[hand], -1, cv2.LINE_AA)
    elif opening is None:
        cv2.circle(img, tip, r, MARKER_BGR[hand], -1, cv2.LINE_AA)   # marcador unico (sin mordazas)
    else:
        # 1.3.24: pinza CERRADA (opening=0) = las dos cintas juntas, una por mordaza: un solo blob ~1,7 x el de una cinta
        # (asi la ve la camara con una vuelta de cinta en cada mordaza; antes se dibujaba como UNA sola cinta)
        dx, dy = tip[0] - base[0], tip[1] - base[1]; n = math.hypot(dx, dy) or 1.0
        px, py = -dy / n * r * 0.7, dx / n * r * 0.7
        for sgn in (-1, 1):
            cv2.circle(img, (int(round(tip[0] + sgn * px)), int(round(tip[1] + sgn * py))), r, MARKER_BGR[hand], -1, cv2.LINE_AA)
    return img


def synthetic_frame(w=1280, h=720, t=0.0, tips=None, thread=None, thread_bgr=(170, 40, 150)):
    img = np.full((h, w, 3), (40, 50, 90), np.uint8)
    step = max(20, w // 32)
    img[:, ::step] = (55, 65, 110); img[::step, :] = (55, 65, 110)
    cv2.ellipse(img, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, (70, 90, 160), -1)
    if thread is not None and len(thread) > 1:   # hilo de sutura (px de pantalla)
        cv2.polylines(img, [np.asarray(thread, np.int32)], False, tuple(int(c) for c in thread_bgr), max(3, w // 320), cv2.LINE_AA)
    if tips is None:
        x = int(w * (0.5 + 0.3 * math.sin(t)))
        cv2.line(img, (x, h), (x - w // 20, h // 2), (180, 180, 180), max(3, w // 128))
    else:
        for hand, p in tips.items():
            if p is not None:
                draw_instrument(img, (int(p[0]), int(p[1])), hand, p[2] if len(p) > 2 else None)
    return img


def live_frame(sim, raw, now, fresh, previous=None):
    """No simulation/scoring call at all when capture is stale or unavailable."""
    if fresh:
        return sim.frame(raw, now)
    out = (previous if previous is not None else raw).copy()
    cv2.putText(out, "IMAGEN CONGELADA / SIN IMAGEN NUEVA - PUNTUACION EN PAUSA",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return out


class ScoringClock:
    """Only intervals bounded by two fresh frames count toward training time."""
    def __init__(self):
        self.value = None
        self._last = None
        self._active = False

    def advance(self, now, fresh=True):
        if self.value is None:
            self.value = now
        elif fresh and self._active:
            self.value += max(0.0, now - self._last)
        self._last, self._active = now, bool(fresh)
        return self.value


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


def camera_kwargs(cc):
    """1.3.43: opciones extra de config.yaml camera.* para Camera. Exposicion y balance de blancos quedan OFF (None,
    el driver como siempre) si no se configuran; open_params tambien OFF por defecto."""
    kw = {}
    for k in ("open_params", "auto_exposure", "exposure", "auto_wb", "wb_temperature", "verificar_formato", "reintentos_formato"):
        if (cc or {}).get(k) is not None:
            kw[k] = cc[k]
    return kw


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, backend="auto", test=False,
                 max_failures=15, reopen_interval=2.0, fourcc=None, threaded=False, buffersize=None,
                 open_params=False, auto_exposure=None, exposure=None, auto_wb=None, wb_temperature=None,
                 freeze_timeout_s=0.5, verificar_formato=True, reintentos_formato=3, clock=None):
        self.index, self.w, self.h, self.fps, self.backend = index, width, height, fps, backend
        self.max_failures, self.reopen_interval = max_failures, reopen_interval
        self.fourcc = (fourcc or "").strip().upper()[:4] or None
        self.buffersize = buffersize
        self.open_params = bool(open_params)
        self.auto_exposure, self.exposure = auto_exposure, exposure
        self.auto_wb, self.wb_temperature = auto_wb, wb_temperature
        self.freeze_timeout_s = max(0.15, float(freeze_timeout_s))
        self.cap, self.fail, self.last_try, self.last_frame, self.status = None, 0, 0.0, None, ""
        self.test = test
        self.fresh = False
        self.frame_state = "sintetica" if test else "sin_imagen"
        self.backend_used = None; self.fourcc_real = None; self.fps_reported = None; self.fourcc_check = None
        self.open_params_used = False
        # 1.3.44: tras abrir se verifica el FOURCC real y los FPS de ~1 s; si fallan, otras secuencias (cam_formato.py)
        self.verificar_formato = bool(verificar_formato); self.reintentos_formato = max(0, int(reintentos_formato))
        self.clock = clock or time.perf_counter
        self.formato_verificacion = None; self.aviso_formato = None
        self._pending = None; self._times = deque(maxlen=90)
        self.threaded = bool(threaded) and not test
        self._cond = threading.Condition(); self._seq = 0; self._read_seq = 0; self._latest = None
        self._latest_wall_t = None
        self._stop = threading.Event(); self._thread = None
        # grabacion de sesion (OFF por defecto): on_frame(frame, t_captura) -> indice; se llama en el hilo de captura
        # (o en read() sin hilo) y solo encola (SessionRecorder.submit_raw no bloquea)
        self.on_frame = None; self.frame_index = None; self.frame_t = None; self._latest_meta = (None, None)
        self._meta = (None, None)
        self.wait_s = max(0.25, 3.0 / max(1.0, float(fps or 30)))
        if test:
            self.status = "Modo prueba (sin cámara)"
        else:
            self._open()
            if self.threaded:
                self._thread = threading.Thread(target=self._loop, name="camara", daemon=True); self._thread.start()

    def _configure(self, cap, fourcc):
        """1.3.22: el FOURCC se pide ANTES y otra vez DESPUES del tamano y los fps. Muchos drivers DirectShow vuelven al
        formato por defecto al cambiar el tamano (sesiones reales 1.3.21: se pedia MJPG y llegaba YUY2 a 4,5 fps).
        fourcc_check registra si el segundo intento quedo aplicado (informe tracking.camara).
        1.3.42: soporte opcional de exposicion manual y balance de blancos fijo (reduce motion blur en box-trainer)."""
        code = cv2.VideoWriter_fourcc(*fourcc) if fourcc else None
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, code)
            first = fourcc_str(_get(cap, cv2.CAP_PROP_FOURCC))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
        if self.fps:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        if fourcc:
            ok2 = cap.set(cv2.CAP_PROP_FOURCC, code)
            got = fourcc_str(_get(cap, cv2.CAP_PROP_FOURCC))
            self.fourcc_check = {"pedido": fourcc, "antes_del_tamano": first, "tras_tamano": got,
                                 "set_aceptado": bool(ok2), "aplicado": got == fourcc}
            if got != fourcc:
                print(f"[camara] {self.index}: el driver no aplica {fourcc} tras fijar {self.w}x{self.h} (formato {got or '?'})")
        self._configure_extra(cap)

    def _configure_extra(self, cap):
        """Buffer, exposicion y balance de blancos (lo que no es formato/tamano)."""
        if self.buffersize:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, int(self.buffersize))
        if self.auto_exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, float(self.auto_exposure))
        if self.exposure is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
        if self.auto_wb is not None and hasattr(cv2, "CAP_PROP_AUTO_WB"):
            cap.set(cv2.CAP_PROP_AUTO_WB, float(self.auto_wb))
        if self.wb_temperature is not None and hasattr(cv2, "CAP_PROP_WB_TEMPERATURE"):
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, float(self.wb_temperature))

    def _open_capture(self, api, fourcc):
        """1.3.42: con open_params=True abre VideoCapture pasando FOURCC/tamano/fps como parametros de apertura
        (OpenCV >= 4.6), que algunos drivers DirectShow/MSMF exigen para fijar MJPG a 60/30 fps."""
        self.open_params_used = False
        if self.open_params and fourcc:
            prm = [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc),
                   cv2.CAP_PROP_FRAME_WIDTH, int(self.w), cv2.CAP_PROP_FRAME_HEIGHT, int(self.h)]
            if self.fps:
                prm += [cv2.CAP_PROP_FPS, int(self.fps)]
            try:
                cap = cv2.VideoCapture(self.index, api, prm)
                if cap.isOpened():
                    self.open_params_used = True
                    return cap
                cap.release()
            except TypeError:
                pass
        return cv2.VideoCapture(self.index, api)

    def _open(self):
        self.last_try = time.time()
        for b in (auto_backends() if self.backend == "auto" else [self.backend]):
            api = BACKENDS.get(b, cv2.CAP_ANY)
            if self.fourcc and self.verificar_formato:
                r = self._open_verificado(b, api)
                if r is None:
                    continue
                return r
            cap = self._open_capture(api, self.fourcc)
            if cap.isOpened():
                self._configure(cap, self.fourcc)
                if self.fourcc:
                    ok, f = cap.read()       # algunas camaras aceptan MJPG y luego no entregan imagen: sin FOURCC
                    if not (ok and f is not None and getattr(f, "size", 0)):
                        print(f"[camara] {self.index}: sin imagen con FOURCC {self.fourcc}; se abre sin forzar formato")
                        cap.release(); cap = cv2.VideoCapture(self.index, api)
                        if not cap.isOpened():
                            cap.release(); continue
                        self._configure(cap, None)
                        if self.fourcc_check is not None:
                            self.fourcc_check = {**self.fourcc_check, "aplicado": False, "sin_imagen_con_formato": True}
                    else:
                        self._pending = f
                self.cap, self.fail, self.status = cap, 0, ""
                self.backend_used = b
                try:
                    self.fourcc_real = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)); self.fps_reported = float(cap.get(cv2.CAP_PROP_FPS)) or None
                except Exception:
                    pass
                print(f"[camara] {self.index} abierta con backend {b}"
                      + (f" · formato {self.fourcc_real}" if self.fourcc_real else "")
                      + (f" · {self.fps_reported:.0f} fps driver" if self.fps_reported else ""))
                return True
            cap.release()
        self.cap = None
        self.status = f"Sin cámara {self.index}: reintentando (prueba --camera 1 o 2)"
        return False

    def _open_verificado(self, b, api):
        """1.3.44: apertura con verificacion de formato/FPS y reintentos (ver cam_formato.py). None = probar otro backend."""
        from . import cam_formato as CF
        inicial = "params" if self.open_params else "ambos"
        cap, frame, inf = CF.abrir_verificado(cv2.VideoCapture, self.index, api, self.fourcc, self.w, self.h, self.fps,
                                              inicial=inicial, reintentos=self.reintentos_formato, extra=self._configure_extra,
                                              clock=self.clock)
        it0 = (inf["intentos"] or [{}])[0]
        self.fourcc_check = {"pedido": self.fourcc, "antes_del_tamano": it0.get("antes_del_tamano"), "tras_tamano": it0.get("tras_tamano"),
                             "set_aceptado": bool(it0.get("set_aceptado", True)), "aplicado": False}
        if cap is None:
            if not inf["intentos"] or not it0.get("abre"):
                return None                                    # no abre con este backend
            if it0.get("imagen") is False:                     # sin imagen con el FOURCC: sin forzar formato (como 1.3.21)
                print(f"[camara] {self.index}: sin imagen con FOURCC {self.fourcc}; se abre sin forzar formato")
                cap = cv2.VideoCapture(self.index, api)
                if not cap.isOpened():
                    cap.release(); return None
                self._configure(cap, None)
                self.fourcc_check["sin_imagen_con_formato"] = True
            else:
                return None
        else:
            self._pending = frame
            self.open_params_used = inf.get("secuencia") == "params"
        self.formato_verificacion = inf; self.aviso_formato = inf.get("aviso")
        self.cap, self.fail, self.status = cap, 0, ""
        self.backend_used = b
        try:
            self.fourcc_real = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)); self.fps_reported = float(cap.get(cv2.CAP_PROP_FPS)) or None
        except Exception:
            pass
        self.fourcc_check["aplicado"] = self.fourcc_real == self.fourcc
        print(f"[camara] {self.index} abierta con backend {b}"
              + (f" · formato {self.fourcc_real}" if self.fourcc_real else "")
              + (f" · {self.fps_reported:.0f} fps driver" if self.fps_reported else "")
              + (f" · {inf.get('fps_medido')} fps medidos · secuencia {inf.get('secuencia')}" if inf.get("fps_medido") else ""))
        if self.aviso_formato:
            print("[camara] AVISO:", self.aviso_formato)
        return True

    def _hook(self, f, t):
        cb = self.on_frame
        if cb is None:
            self._meta = (None, t); return
        try:
            self._meta = (cb(f, t), t)
        except Exception:          # noqa: la grabacion nunca debe parar la captura
            self._meta = (None, t)

    def _grab(self):
        """Una lectura del dispositivo -> (ok, frame); actualiza fallos/estado como antes."""
        if self._pending is not None:
            f, self._pending = self._pending, None
            self._hook(f, time.perf_counter())
            return True, f
        ok, f = self.cap.read()
        if ok and f is not None and f.size:
            t = time.perf_counter()
            self.fail, self.status = 0, ""; self._times.append(t)
            self._hook(f, t)
            return True, f
        self.fail += 1
        self.status = f"Fallo de lectura ({self.fail}), reintentando..."
        if self.fail >= self.max_failures:
            self.cap.release(); self.cap = None
        return False, None

    def _loop(self):
        while not self._stop.is_set():
            if self.cap is None:
                if time.time() - self.last_try > self.reopen_interval:
                    self._open()
                else:
                    self._stop.wait(0.05)
                continue
            ok, f = self._grab()
            if ok:
                t_wall = time.perf_counter()
                with self._cond:
                    self._latest = f; self._latest_meta = self._meta; self._latest_wall_t = t_wall
                    self._seq += 1; self._cond.notify_all()
            else:
                self._stop.wait(0.01)

    def capture_fps(self):
        t = self._times
        return None if len(t) < 2 or t[-1] <= t[0] else round((len(t) - 1) / (t[-1] - t[0]), 1)

    @property
    def frozen(self):
        return self.frame_state == "congelada"

    def info(self):
        return {"backend": self.backend_used, "formato": self.fourcc_real, "formato_pedido": self.fourcc,
                "fps_driver": self.fps_reported, "fps_captura": self.capture_fps(), "hilo": self.threaded,
                "open_params": self.open_params_used,
                "fourcc_tras_tamano": None if self.fourcc_check is None else dict(self.fourcc_check),
                **({"verificacion_formato": self.formato_verificacion} if self.formato_verificacion is not None else {}),
                **({"aviso_formato": self.aviso_formato} if self.aviso_formato else {})}

    def read_latest(self, freeze_timeout_s=None):
        """1.3.42: lectura NO bloqueante para desacoplar los FPS de render/fisica (>60 FPS) del FPS de la camara (30 FPS).
        Devuelve (frame, is_new):
          - is_new=True si llego un fotograma nuevo desde la ultima lectura (la vision y la subida cam_tex corren aqui).
          - is_new=False y self.fresh=True si aun no llego otro frame de la camara pero la camara sigue viva
            (edad <= freeze_timeout_s): el 3D sigue renderizando fluido sin pausar ni marcar imagen congelada.
          - self.fresh=False si pasa mas de freeze_timeout_s sin frame nuevo (camara congelada/desconectada)."""
        if self.test:
            return self.read(), True
        if not self.threaded:
            f = self.read()
            return f, bool(self.fresh)
        lim = self.freeze_timeout_s if freeze_timeout_s is None else float(freeze_timeout_s)
        with self._cond:
            if self._seq == 0:
                self._cond.wait_for(lambda: self._seq > 0, timeout=min(self.wait_s, lim))
            if self._seq != self._read_seq:
                self._read_seq = self._seq
                f = self._latest
                self.frame_index, self.frame_t = self._latest_meta
                self.last_frame = f; self.fresh = True; self.frame_state = "vigente"
                return f, True
            last_t = self._latest_wall_t
            last_f = self._latest
        if last_f is not None and last_t is not None and (time.perf_counter() - last_t) <= lim:
            self.last_frame = last_f; self.fresh = True; self.frame_state = "vigente"
            return last_f, False
        self.fresh = False
        self.frame_state = "congelada" if self.last_frame is not None else "sin_imagen"
        if self.cap is not None and not self.status:
            self.status = "Cámara sin imagen nueva..."
        if self.last_frame is not None:
            return self.last_frame.copy(), False
        return synthetic_frame(self.w, self.h, time.time()), False

    def read(self):
        self.fresh = False
        if self.test:
            self.fresh, self.frame_state = True, "sintetica"
            f = synthetic_frame(self.w, self.h, time.time())
            if self.on_frame is not None:
                self._hook(f, time.perf_counter()); self.frame_index, self.frame_t = self._meta
            return f
        if self.threaded:
            with self._cond:
                got = self._cond.wait_for(lambda: self._seq != self._read_seq, timeout=self.wait_s)
                if got:
                    self._read_seq = self._seq; f = self._latest; self.frame_index, self.frame_t = self._latest_meta
            if got:
                self.last_frame = f; self.fresh, self.frame_state = True, "vigente"
                return f
            if self.cap is not None and not self.status:
                self.status = "Cámara sin imagen nueva..."
        elif self.cap is not None:
            ok, f = self._grab()
            if ok:
                self.last_frame = f; self.frame_index, self.frame_t = self._meta
                self.fresh, self.frame_state = True, "vigente"
                return f
        elif not self.test and time.time() - self.last_try > self.reopen_interval:
            self._open()
        self.frame_state = "congelada" if self.last_frame is not None else "sin_imagen"
        if self.last_frame is not None:
            return self.last_frame.copy()
        return synthetic_frame(self.w, self.h, time.time())

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
