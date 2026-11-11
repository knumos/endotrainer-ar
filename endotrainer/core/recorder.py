"""Grabacion de sesion (rama feat/grabacion-sesion, OFF por defecto: session.record_video false).

Que graba
- Video CRUDO de la camara (AVI, MJPG) a la resolucion y fps nativos, sin audio (cv2.VideoWriter no graba audio).
- JSONL por frame procesado junto al AVI: indice del frame de captura, tiempo de captura (s desde el inicio de la
  grabacion), blobs (centroide y area), apertura, estado de la pinza (incl. held), modo de mordazas, marcadores ArUco,
  ms por etapa y eventos de la simulacion (ligadura, corte...). SOLO campos tecnicos: nunca usuario, equipo ni rutas.
- Opcional (session.record_overlay, OFF): video de la pantalla (HUD/overlay) a 640 px de ancho y fps con tope.

Como no frena el bucle principal
- El hilo de captura (Camera._loop, o read() sin hilo) llama a submit_raw(): solo encola el frame en una cola acotada
  (put_nowait). Si la cola esta llena el frame se DESCARTA y se cuenta (frames_descartados); nunca bloquea.
- Un hilo escritor propio codifica el AVI y escribe el JSONL. El bucle principal solo encola diccionarios pequenos.

Seguridad (requisitos de EndoSec)
1) Carpetas con storage.private_dir (0700 en POSIX). El JSONL se abre con storage.private_open (0600, O_EXCL). Para los
   AVI, cv2.VideoWriter no acepta un descriptor: primero se CREA el archivo vacio con storage.private_open(path, "wb")
   (exclusivo, 0600, O_NOFOLLOW) y despues el writer abre ESA ruta ya existente; abrir un archivo existente para
   escribir no cambia sus permisos (0600 se mantiene; hay test). La carpeta es 0700 y del usuario, asi que nadie mas
   puede sustituir el archivo entre los dos pasos. En Windows se heredan las ACL de la carpeta (igual que storage).
2) Nombres de archivo solo fecha-hora (20261111_013000.avi / .jsonl / _overlay.avi); el JSONL no lleva usuario, host
   ni rutas (hay test que lo comprueba).
3) Modo con login: la grabacion se NIEGA mientras haya senal de modo seguro, hasta que los resultados vayan cifrados:
   - variable de entorno ENDOTRAINER_SECURE_MODE=1 (o true/yes/on), o
   - set_secure_mode(True) en tiempo de ejecucion (gancho para el lanzador con login).
   Se registra el motivo en consola y en report()["negada"]. secure_main.py NO se toca aqui.
4) Retencion: al empezar y al terminar se borran las grabaciones mas viejas hasta quedar en <= max_total_gb (5 GB) y
   las de mas de max_age_days (14 dias). Solo se tocan archivos con el patron de nombres de esta grabacion.
"""
import json, os, queue, re, threading, time
from contextlib import ExitStack
from datetime import datetime

from .storage import private_dir, private_open

SECURE_ENV = "ENDOTRAINER_SECURE_MODE"
VIDEO_SUBDIR = "video"
DEFAULTS = {"record_video": False, "record_overlay": False, "overlay_width": 640, "overlay_max_fps": 10.0,
            "max_total_gb": 5.0, "max_age_days": 14.0, "queue_frames": 64, "fourcc": "MJPG"}
NAME_RE = re.compile(r"^(\d{8}_\d{6}(?:_\d+)?)(?:_overlay)?\.(?:avi|jsonl)$")

_secure_runtime = False


def set_secure_mode(on=True):
    """Gancho para el lanzador con login (secure_main.py): mientras este activo, la grabacion se niega."""
    global _secure_runtime
    _secure_runtime = bool(on)


def secure_mode_active():
    v = os.environ.get(SECURE_ENV, "").strip().lower()
    return _secure_runtime or v in ("1", "true", "yes", "on", "si", "sí")


def recorder_cfg(session_cfg):
    s = dict(session_cfg or {})
    return {k: type(v)(s[k]) if k in s and s[k] is not None else v for k, v in DEFAULTS.items()}


def _groups(vdir):
    """{stem: [rutas]} de archivos con el patron de esta grabacion."""
    out = {}
    try:
        names = os.listdir(vdir)
    except FileNotFoundError:
        return out
    for n in names:
        m = NAME_RE.match(n)
        p = os.path.join(vdir, n)
        if m and os.path.isfile(p) and not os.path.islink(p):
            out.setdefault(m.group(1), []).append(p)
    return out


def prune(vdir, max_total_gb=5.0, max_age_days=14.0, keep=(), now=None):
    """Borra grabaciones (por stem, las mas viejas primero) de mas de max_age_days o hasta que el total <= max_total_gb.
    keep: stems que no se borran (la grabacion en curso). Devuelve la lista de stems borrados."""
    now = time.time() if now is None else now
    g = _groups(vdir); info = []
    for stem, paths in g.items():
        st = [os.stat(p) for p in paths]
        info.append((min(s.st_mtime for s in st), stem, sum(s.st_size for s in st), paths))
    info.sort()
    total = sum(i[2] for i in info); lim = float(max_total_gb) * 1024 ** 3; deleted = []
    for mt, stem, size, paths in info:
        if stem in keep:
            continue
        old = max_age_days is not None and max_age_days > 0 and now - mt > float(max_age_days) * 86400
        if old or total > lim:
            for p in paths:
                try:
                    os.remove(p)
                except FileNotFoundError:
                    pass
            total -= size; deleted.append(stem)
    return deleted


def _clean(v):
    """Solo tipos JSON simples (numeros redondeados); nada de objetos ni rutas."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() and abs(f) < 2 ** 53 else round(f, 3)


PERSONAL_KEYS = {"usuario", "user", "username", "host", "hostname", "equipo", "ruta", "path", "archivo", "file", "home",
                 "nombre_usuario", "email", "correo"}


def _technical(k, v):
    """Campo apto para el JSONL: ni claves personales ni textos con forma de ruta."""
    if str(k).lower() in PERSONAL_KEYS:
        return False
    if isinstance(v, str) and ("/" in v or "\\" in v or ":" in v[1:3] or len(v) > 80):
        return False
    return True


def frame_record(i, t_cap, tracker=None, grasp=None, aruco=None, stages=None, events=None, hu=None):
    """Registro JSONL de un frame procesado: SOLO campos tecnicos."""
    r = {"i": i, "t": None if t_cap is None else round(float(t_cap), 4)}
    if tracker is not None:
        r["blobs"] = {k: [[round(p[0], 1), round(p[1], 1), round(a, 1)] for a, p, _b in (bl or [])]
                      for k, bl in (getattr(tracker, "blobs", {}) or {}).items()}
        r["apertura_px"] = {k: (None if o is None else round(float(o), 2)) for k, o in (getattr(tracker, "opening", {}) or {}).items()}
        r["mordazas"] = {k: m for k, m in (getattr(tracker, "jaw_mode", {}) or {}).items()}
        r["held"] = {k: bool(v) for k, v in (getattr(tracker, "jaw_held", {}) or {}).items()}
    if grasp is not None:
        r["pinza"] = {k: v for k, v in grasp.state.items()}
        r["holding"] = {k: bool(v) for k, v in getattr(grasp, "holding", {}).items()}
    if aruco is not None:
        r["aruco"] = int(aruco)
    if stages:
        r["ms"] = {k: round(float(v), 2) for k, v in stages.items()}
    if events:
        r["eventos"] = [{k: v for k, v in e.items() if _technical(k, v)} for e in events if isinstance(e, dict)]
    return _clean(r)


class SessionRecorder:
    def __init__(self, session_cfg=None, base_dir="sessions", clock=time.perf_counter, verbose=True):
        self.cfg = recorder_cfg(session_cfg)
        self.enabled = bool(self.cfg["record_video"])
        self.base_dir = base_dir; self.vdir = os.path.join(base_dir, VIDEO_SUBDIR)
        self.clock = clock; self.verbose = verbose
        self.active = False; self.refused = None; self.stem = None
        self.dropped = 0; self.written = 0; self.overlay_written = 0; self.jsonl_lines = 0; self.jsonl_dropped = 0
        self.overlay_dropped = 0; self.deleted = []; self.errors = []
        self._q = None; self._thr = None; self._stack = None; self._jsonl = None
        self._raw_w = self._ov_w = None; self._t0 = None; self._n = 0; self._ov_last = -1e9; self._fps = None
        self.paths = {}

    # ------------------------------------------------------------------ ciclo de vida
    def _log(self, *a):
        if self.verbose:
            print("[grabacion]", *a)

    def start(self, fps=None):
        """Empieza si session.record_video es true y no hay modo seguro. Devuelve True si graba."""
        if not self.enabled or self.active:
            return self.active
        if secure_mode_active():
            self.refused = "modo con login: grabacion desactivada hasta cifrar los resultados"
            self._log("NO se graba:", self.refused); return False
        private_dir(self.base_dir); private_dir(self.vdir)
        self.deleted += prune(self.vdir, self.cfg["max_total_gb"], self.cfg["max_age_days"])
        stem = datetime.now().strftime("%Y%m%d_%H%M%S"); k = 0
        while True:
            s = stem if k == 0 else f"{stem}_{k}"
            if not any(os.path.exists(os.path.join(self.vdir, s + e)) for e in (".avi", ".jsonl", "_overlay.avi")):
                break
            k += 1
        self.stem = s
        self.paths = {"raw": os.path.join(self.vdir, s + ".avi"), "jsonl": os.path.join(self.vdir, s + ".jsonl")}
        if self.cfg["record_overlay"]:
            self.paths["overlay"] = os.path.join(self.vdir, s + "_overlay.avi")
        self._stack = ExitStack()
        self._jsonl = self._stack.enter_context(private_open(self.paths["jsonl"], "w"))   # 0600, exclusivo
        for key in ("raw", "overlay"):
            if key in self.paths:
                with private_open(self.paths[key], "wb"):                                   # crea vacio 0600 exclusivo
                    pass
        self._fps = float(fps) if fps else None
        self._q = queue.Queue(maxsize=max(2, int(self.cfg["queue_frames"])))   # frames (crudo y overlay)
        self._qj = queue.Queue(maxsize=4096)                                     # lineas JSONL (prioridad)
        self._done = threading.Event()
        self._t0 = self.clock(); self._n = 0; self.active = True
        self._thr = threading.Thread(target=self._writer, name="grabacion", daemon=True); self._thr.start()
        self._log("grabando en", os.path.join(VIDEO_SUBDIR, s + ".avi"), "(sin audio)")
        return True

    def stop(self):
        if not self.active:
            return
        self.active = False
        self._done.set()
        self._thr.join(timeout=60.0)
        self._stack.close(); self._stack = None; self._jsonl = None
        self.deleted += prune(self.vdir, self.cfg["max_total_gb"], self.cfg["max_age_days"])
        self._log(f"fin: {self.written} frames crudos, {self.dropped} descartados, {self.jsonl_lines} lineas JSONL")

    # ------------------------------------------------------------------ productores (no bloquean)
    def _put(self, item):
        try:
            self._q.put_nowait(item); return True
        except queue.Full:
            return False

    def submit_raw(self, frame, t=None):
        """Desde el hilo de captura. Devuelve el indice de captura (o None si no graba). Nunca bloquea."""
        if not self.active or frame is None:
            return None
        i = self._n; self._n += 1
        t = self.clock() if t is None else t
        if not self._put(("raw", i, t - self._t0, frame.copy())):
            self.dropped += 1
        return i

    def log_frame(self, record):
        """Desde el bucle principal: un dict de frame_record(). Nunca bloquea."""
        if not self.active:
            return
        try:
            self._qj.put_nowait(record)
        except queue.Full:
            self.jsonl_dropped += 1

    def submit_overlay(self, img, now=None):
        """Desde el bucle principal (solo con record_overlay): 640 px de ancho, con tope de fps."""
        if not self.active or "overlay" not in self.paths or img is None:
            return
        now = self.clock() if now is None else now
        if now - self._ov_last < 1.0 / max(0.1, float(self.cfg["overlay_max_fps"])):
            return
        self._ov_last = now
        import cv2
        w = int(self.cfg["overlay_width"]); h = max(2, int(round(img.shape[0] * w / img.shape[1])) // 2 * 2)
        small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        if not self._put(("overlay", small)):
            self.overlay_dropped += 1

    def rel_time(self, t):
        return None if t is None or self._t0 is None else t - self._t0

    # ------------------------------------------------------------------ escritor
    def _open_writer(self, path, shape, fps):
        import cv2
        h, w = shape[:2]
        cc = cv2.VideoWriter_fourcc(*self.cfg["fourcc"])
        api = getattr(cv2, "CAP_OPENCV_MJPEG", None)       # escritor MJPG propio de OpenCV (sin FFmpeg), igual en Windows
        vw = cv2.VideoWriter(path, api, cc, float(fps), (int(w), int(h))) if api is not None and self.cfg["fourcc"] == "MJPG" else None
        if vw is None or not vw.isOpened():
            vw = cv2.VideoWriter(path, cc, float(fps), (int(w), int(h)))
        if not vw.isOpened():
            self.errors.append("no se pudo abrir el VideoWriter"); return None
        return vw

    def _drain_jsonl(self):
        while True:
            try:
                rec = self._qj.get_nowait()
            except queue.Empty:
                return
            self._jsonl.write(json.dumps(rec, ensure_ascii=True, separators=(",", ":")) + "\n"); self.jsonl_lines += 1

    def _writer(self):
        raw = ov = None
        try:
            while True:
                self._drain_jsonl()
                try:
                    item = self._q.get(timeout=0.05)
                except queue.Empty:
                    if self._done.is_set() and self._q.empty() and self._qj.empty():
                        break
                    continue
                kind = item[0]
                if kind == "raw":
                    _, i, t, f = item
                    if raw is None:
                        fps = self._fps or 30.0
                        raw = self._open_writer(self.paths["raw"], f.shape, fps)
                        self._raw_w = raw
                    if raw is not None:
                        raw.write(f); self.written += 1
                elif kind == "overlay":
                    if ov is None:
                        ov = self._open_writer(self.paths["overlay"], item[1].shape, self.cfg["overlay_max_fps"])
                    if ov is not None:
                        ov.write(item[1]); self.overlay_written += 1
        except Exception as e:      # noqa: la grabacion nunca debe tumbar la sesion
            self.errors.append(type(e).__name__)
        finally:
            for v in (raw, ov):
                if v is not None:
                    v.release()
            if self._jsonl is not None:
                self._jsonl.flush()

    # ------------------------------------------------------------------ HUD e informe
    def draw_rec(self, img):
        """'● REC' arriba a la derecha mientras se graba (sobre una copia de la imagen mostrada)."""
        if not self.active:
            return img
        import cv2
        h, w = img.shape[:2]; r = max(6, h // 60); x = w - 7 * r; y = 2 * r
        cv2.circle(img, (x, y), r, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(img, "REC", (x + int(1.6 * r), y + int(0.6 * r)), cv2.FONT_HERSHEY_SIMPLEX, r / 12.0, (0, 0, 255), max(1, r // 4), cv2.LINE_AA)
        return img

    def hud_text(self):
        return "● REC" if self.active else ""

    def report(self):
        return {"activada": self.enabled, "grabando": self.active, "negada": self.refused, "nombre": self.stem,
                "frames_crudos": self.written, "frames_descartados": self.dropped, "lineas_jsonl": self.jsonl_lines,
                "lineas_jsonl_descartadas": self.jsonl_dropped, "frames_overlay": self.overlay_written,
                "grabaciones_borradas_retencion": len(self.deleted), "errores": list(self.errors)}
