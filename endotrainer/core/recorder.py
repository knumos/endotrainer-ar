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

Seguridad (requisitos de EndoSec + revision M1/M2/B1/B3)
1) Carpetas con storage.private_dir (0700 en POSIX). Como private_dir usa exist_ok y no revisa una carpeta que ya
   existia, antes de grabar storage.check_private_dir hace lstat de sessions/ y de sessions/video: no symlink (ni
   junction en Windows), carpeta, del usuario actual y sin escritura de grupo/otros (POSIX). Si algo falla NO se graba
   y se registra el motivo (report()["negada"]). Un sessions_dir que sea un symlink tambien se rechaza (decision
   aprobada por EndoSec): en config.yaml pon sessions_dir con la ruta REAL de la carpeta, no la del enlace. sessions/
   se revisa antes de crear sessions/video, asi que no se crea nada en el destino de un enlace.
   Cada sesion se graba en una subcarpeta propia sessions/video/.rec_XXXX creada con tempfile.mkdtemp (0700, nombre
   aleatorio, creacion exclusiva). Dentro, el JSONL se abre con storage.private_open (0600, O_EXCL, O_NOFOLLOW) y los
   AVI se CREAN vacios igual (exclusivo, 0600); cv2.VideoWriter (que no acepta un descriptor y sigue symlinks) abre
   despues ESA ruta, que esta en una carpeta a la que nadie mas puede entrar ni escribir: se cierra la ventana entre
   start() y el primer frame. Tras VideoWriter.release() se comprueba con lstat que el archivo es normal, con el mismo
   (st_dev, st_ino) que el creado por private_open y modo 0600 (POSIX); si no, se DESCARTA y se registra. Al terminar,
   se mueven a sessions/video/ SIN pisar nunca (os.link+os.unlink en POSIX, os.rename en Windows; si el nombre ya
   existe, sufijo _1, _2...) y se borra la subcarpeta. Si el
   programa se cae, lo grabado queda en .rec_XXXX; esas subcarpetas se borran por edad (max_age_days).
   Windows: no hay bits POSIX ni uid. Siguen valiendo el rechazo de symlinks/junctions, la creacion exclusiva, la
   comprobacion de identidad del archivo (indice de archivo NTFS) y la ACL heredada: deja sessions/ dentro del perfil
   del usuario (C:\\Users\\<usuario>\\...), cuya ACL por defecto solo deja entrar al usuario, SYSTEM y Administradores.
2) Nombres de archivo solo fecha-hora (20261111_013000.avi / .jsonl / _overlay.avi); el JSONL no lleva usuario, host
   ni rutas (hay test que lo comprueba).
3) Modo con login: la grabacion se NIEGA mientras haya senal de modo seguro, hasta que los resultados vayan cifrados:
   - variable de entorno ENDOTRAINER_SECURE_MODE con CUALQUIER valor distinto de vacio, "0" o "false" (falla cerrado), o
   - set_secure_mode(True) en tiempo de ejecucion (gancho para el lanzador con login).
   Tambien se comprueba en submit_raw/log_frame/submit_overlay: si el modo seguro se activa a mitad de sesion, la
   grabacion se detiene limpiamente (el hilo escritor cierra y mueve lo ya grabado) y se registra.
   Se registra el motivo en consola y en report()["negada"]. secure_main.py NO se toca aqui.
4) Retencion: al empezar y al terminar se borran las grabaciones mas viejas hasta quedar en <= max_total_gb (5 GB) y
   las de mas de max_age_days (14 dias). Solo se tocan archivos con el patron de nombres de esta grabacion, y nunca
   la sesion recien grabada (keep).
5) Cierre: el hilo escritor es el DUENO de sus archivos (VideoWriter y JSONL): los cierra, verifica y mueve el mismo.
   Si tras join(60 s) sigue vivo, stop() registra un error y NO cierra nada por debajo; el hilo lo hara al terminar.
6) Memoria: la cola tiene tope por cuenta (queue_frames, 64) y por bytes (queue_max_mb, ~64 frames 1080p BGR).
"""
import errno, json, os, queue, re, shutil, stat, tempfile, threading, time
from contextlib import ExitStack
from datetime import datetime

from .storage import check_private_dir, private_dir, private_open

SECURE_ENV = "ENDOTRAINER_SECURE_MODE"
VIDEO_SUBDIR = "video"
TMP_PREFIX = ".rec_"
FRAME_1080P_BYTES = 1920 * 1080 * 3
DEFAULTS = {"record_video": False, "record_overlay": False, "overlay_width": 640, "overlay_max_fps": 10.0,
            "max_total_gb": 5.0, "max_age_days": 14.0, "queue_frames": 64,
            "queue_max_mb": round(64 * FRAME_1080P_BYTES / 1024 ** 2, 1),   # ~380 MiB = 64 frames 1080p BGR
            "fourcc": "MJPG"}
EXTS = {"raw": ".avi", "overlay": "_overlay.avi", "jsonl": ".jsonl"}
NAME_RE = re.compile(r"^(\d{8}_\d{6}(?:_\d+)?)(?:_overlay)?\.(?:avi|jsonl)$")

_secure_runtime = False


def set_secure_mode(on=True):
    """Gancho para el lanzador con login (secure_main.py): mientras este activo, la grabacion se niega."""
    global _secure_runtime
    _secure_runtime = bool(on)


def secure_mode_active():
    """Falla cerrado: cualquier valor de ENDOTRAINER_SECURE_MODE distinto de vacio, "0" o "false" cuenta como modo seguro."""
    v = os.environ.get(SECURE_ENV, "").strip().lower()
    return _secure_runtime or v not in ("", "0", "false")


def sessions_dir(cfg=None):
    """Unica fuente de la carpeta de resultados (config sessions_dir, por defecto "sessions"): informes, progreso.csv
    y grabaciones (sessions_dir/video)."""
    return (cfg or {}).get("sessions_dir") or "sessions"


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
    keep = set(keep or ())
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


def prune_stale_tmp(vdir, max_age_days=14.0, now=None):
    """Borra subcarpetas .rec_XXXX abandonadas (programa caido) cuyo contenido tenga mas de max_age_days. Solo borra
    archivos normales con el patron de nombres (lstat, sin seguir enlaces) y la carpeta si queda vacia."""
    if not max_age_days or max_age_days <= 0:
        return []
    now = time.time() if now is None else now; out = []
    try:
        names = os.listdir(vdir)
    except OSError:
        return out
    for n in names:
        d = os.path.join(vdir, n)
        if not n.startswith(TMP_PREFIX) or check_private_dir(d) is not None:
            continue
        try:
            entries = [(e, os.lstat(os.path.join(d, e))) for e in os.listdir(d)]
            newest = max([os.lstat(d).st_mtime] + [st.st_mtime for _e, st in entries])
            if now - newest <= float(max_age_days) * 86400:
                continue
            for e, st in entries:
                if NAME_RE.match(e) and stat.S_ISREG(st.st_mode):
                    os.remove(os.path.join(d, e))
            os.rmdir(d); out.append(n)
        except OSError:
            continue
    return out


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


def frame_snapshot(tracker=None, grasp=None, aruco=None):
    """Campos de tracking de frame_record (blobs, apertura, mordazas, held, pinza, holding, aruco) tomados AHORA.
    1.5 (Sec H1): con VisionWorker se toman dentro de vision_stage para que el registro sea del mismo frame que su indice."""
    r = {}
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
    return r


def frame_record(i, t_cap, tracker=None, grasp=None, aruco=None, stages=None, events=None, hu=None, snapshot=None):
    """Registro JSONL de un frame procesado: SOLO campos tecnicos. snapshot (de frame_snapshot) sustituye a
    tracker/grasp/aruco vivos (1.5, Sec H1)."""
    r = {"i": i, "t": None if t_cap is None else round(float(t_cap), 4)}
    r.update(frame_snapshot(tracker, grasp, aruco) if snapshot is None else snapshot)
    if stages:
        r["ms"] = {k: round(float(v), 2) for k, v in stages.items()}
    if events:
        r["eventos"] = [{k: v for k, v in e.items() if _technical(k, v)} for e in events if isinstance(e, dict)]
    return _clean(r)


class _Session:
    """Estado de UNA grabacion. Es del hilo escritor: el lo cierra, verifica y mueve (B3)."""
    def __init__(self, tmpdir, stem, paths, idents, q, qj):
        self.tmpdir = tmpdir; self.stem = stem; self.paths = paths; self.idents = idents
        self.q = q; self.qj = qj; self.done = threading.Event(); self.stack = ExitStack(); self.jsonl = None
        self.finished = threading.Event()


class SessionRecorder:
    join_timeout = 60.0      # s; los tests lo bajan para simular un escritor atascado

    def __init__(self, session_cfg=None, base_dir="sessions", clock=time.perf_counter, verbose=True):
        self.cfg = recorder_cfg(session_cfg)
        self.enabled = bool(self.cfg["record_video"])
        self.base_dir = base_dir; self.vdir = os.path.join(base_dir, VIDEO_SUBDIR)
        self.clock = clock; self.verbose = verbose
        self.active = False; self.refused = None; self.stem = None
        self.dropped = 0; self.written = 0; self.overlay_written = 0; self.jsonl_lines = 0; self.jsonl_dropped = 0
        self.overlay_dropped = 0; self.deleted = []; self.errors = []; self.discarded = []
        self._sess = None; self._q = None; self._qj = None; self._thr = None; self._jsonl = None
        self._raw_w = self._ov_w = None; self._t0 = None; self._n = 0; self._ov_last = -1e9; self._fps = None
        self._qbytes = 0; self._qlock = threading.Lock(); self._halt_lock = threading.Lock()
        self._qmax_bytes = int(float(self.cfg["queue_max_mb"]) * 1024 ** 2)
        self.paths = {}

    # ------------------------------------------------------------------ ciclo de vida
    def _log(self, *a):
        if self.verbose:
            print("[grabacion]", *a)

    def _refuse(self, why):
        self.refused = why; self._log("NO se graba:", why); return False

    def _stem_taken(self, s, skip_dir=None):
        """Nombre ya usado por una grabacion terminada (sessions/video) o en curso (.rec_XXXX)."""
        dirs = [self.vdir]
        try:
            dirs += [os.path.join(self.vdir, n) for n in os.listdir(self.vdir) if n.startswith(TMP_PREFIX)]
        except OSError:
            pass
        return any(os.path.lexists(os.path.join(d, s + e)) for d in dirs if d != skip_dir for e in EXTS.values())

    def _free_stem(self, stem, skip_dir=None):
        k = 0
        while True:
            s = stem if k == 0 else f"{stem}_{k}"
            if not self._stem_taken(s, skip_dir):
                return s
            k += 1

    def start(self, fps=None):
        """Empieza si session.record_video es true, no hay modo seguro y las carpetas son seguras. True si graba."""
        if not self.enabled or self.active:
            return self.active
        if secure_mode_active():
            return self._refuse("modo con login: grabacion desactivada hasta cifrar los resultados")
        # M1/N1: se revisa cada carpeta (lstat) ANTES de crear nada dentro: si sessions/ es un symlink se niega sin
        # haber creado video/ en su destino. Un sessions_dir que sea symlink se rechaza: pon en config la ruta real.
        for d, name in ((self.base_dir, "sessions"), (self.vdir, "sessions/video")):
            try:
                private_dir(d)
            except OSError as e:
                return self._refuse(f"no se pudo crear la carpeta de grabacion ({type(e).__name__})")
            why = check_private_dir(d)
            if why:
                return self._refuse(f"{name}: {why}")
        self.deleted += prune(self.vdir, self.cfg["max_total_gb"], self.cfg["max_age_days"])
        prune_stale_tmp(self.vdir, self.cfg["max_age_days"])
        try:
            tmpdir = tempfile.mkdtemp(prefix=TMP_PREFIX, dir=self.vdir)       # 0700, exclusivo, nombre aleatorio
        except OSError as e:
            return self._refuse(f"no se pudo crear la subcarpeta de la sesion ({type(e).__name__})")
        s = self._free_stem(datetime.now().strftime("%Y%m%d_%H%M%S"))
        keys = ["raw", "jsonl"] + (["overlay"] if self.cfg["record_overlay"] else [])
        paths = {k: os.path.join(tmpdir, s + EXTS[k]) for k in keys}
        idents = {}
        q = queue.Queue(maxsize=max(2, int(self.cfg["queue_frames"])))   # frames (crudo y overlay)
        qj = queue.Queue(maxsize=4096)                                     # lineas JSONL (prioridad)
        sess = _Session(tmpdir, s, paths, idents, q, qj)
        try:
            sess.jsonl = sess.stack.enter_context(private_open(paths["jsonl"], "w"))   # 0600, exclusivo
            st = os.fstat(sess.jsonl.fileno()); idents["jsonl"] = (st.st_dev, st.st_ino)
            for key in ("raw", "overlay"):
                if key in paths:
                    with private_open(paths[key], "wb") as f:                          # crea vacio 0600 exclusivo
                        st = os.fstat(f.fileno()); idents[key] = (st.st_dev, st.st_ino)
        except OSError as e:
            sess.stack.close(); shutil.rmtree(tmpdir, ignore_errors=True)
            return self._refuse(f"no se pudieron crear los archivos ({type(e).__name__})")
        self.stem = s; self.paths = dict(paths); self._sess = sess
        self._q = q; self._qj = qj; self._jsonl = sess.jsonl; self._qbytes = 0
        self._fps = float(fps) if fps else None
        self._t0 = self.clock(); self._n = 0; self.active = True
        self._thr = threading.Thread(target=self._writer, args=(sess,), name="grabacion", daemon=True); self._thr.start()
        self._log("grabando en", os.path.join(VIDEO_SUBDIR, s + ".avi"), "(sin audio)")
        return True

    def _halt(self, why):
        """Para la grabacion sin bloquear (vale desde el hilo de captura): el hilo escritor cierra y mueve lo grabado."""
        with self._halt_lock:
            if not self.active:
                return
            self.active = False; self.refused = why
            self._sess.done.set()
        self._log("grabacion detenida:", why)

    def _check_secure(self):
        if secure_mode_active():
            self._halt("modo con login activado durante la sesion: grabacion detenida hasta cifrar los resultados")
            return True
        return False

    def stop(self):
        sess = self._sess
        if sess is None:
            return
        self._sess = None; self.active = False
        sess.done.set()
        self._thr.join(timeout=float(self.join_timeout))
        if self._thr.is_alive():
            # B3: el hilo sigue usando el VideoWriter y el JSONL; NO se cierran por debajo. Los cerrara el al terminar.
            # Decision aprobada: en este caso NO se hace la poda de retencion (la sesion aun no tiene nombre final y su
            # tamano no es definitivo); se hara en el siguiente start(). Si el hilo nunca termina (programa cerrado),
            # su subcarpeta .rec_XXXX queda en sessions/video y prune_stale_tmp la borra por edad (max_age_days).
            msg = f"el hilo de escritura no termino en {self.join_timeout:g} s; cerrara sus archivos al terminar"
            self.errors.append(msg); self._log("ERROR:", msg)
        else:
            self.deleted += prune(self.vdir, self.cfg["max_total_gb"], self.cfg["max_age_days"], keep={self.stem})
        self._jsonl = None
        self._log(f"fin: {self.written} frames crudos, {self.dropped} descartados, {self.jsonl_lines} lineas JSONL")

    # ------------------------------------------------------------------ productores (no bloquean)
    def _put(self, item, nbytes):
        with self._qlock:
            if self._qbytes + nbytes > self._qmax_bytes:
                return False
            self._qbytes += nbytes
        try:
            self._q.put_nowait(item); return True
        except queue.Full:
            with self._qlock:
                self._qbytes -= nbytes
            return False

    def _fits(self, nbytes):
        with self._qlock:
            return self._qbytes + nbytes <= self._qmax_bytes

    def submit_raw(self, frame, t=None):
        """Desde el hilo de captura. Devuelve el indice de captura (o None si no graba). Nunca bloquea."""
        if not self.active or frame is None or self._check_secure():
            return None
        i = self._n; self._n += 1
        t = self.clock() if t is None else t
        nb = int(frame.nbytes)
        if not (self._fits(nb) and self._put(("raw", i, t - self._t0, frame.copy()), nb)):
            self.dropped += 1
        return i

    def log_frame(self, record):
        """Desde el bucle principal: un dict de frame_record(). Nunca bloquea."""
        if not self.active or self._check_secure():
            return
        try:
            self._qj.put_nowait(record)
        except queue.Full:
            self.jsonl_dropped += 1

    def submit_overlay(self, img, now=None):
        """Desde el bucle principal (solo con record_overlay): 640 px de ancho, con tope de fps."""
        if not self.active or "overlay" not in self.paths or img is None or self._check_secure():
            return
        now = self.clock() if now is None else now
        if now - self._ov_last < 1.0 / max(0.1, float(self.cfg["overlay_max_fps"])):
            return
        self._ov_last = now
        import cv2
        w = int(self.cfg["overlay_width"]); h = max(2, int(round(img.shape[0] * w / img.shape[1])) // 2 * 2)
        small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        if not self._put(("overlay", small), int(small.nbytes)):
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

    def _drain_jsonl(self, sess):
        while True:
            try:
                rec = sess.qj.get_nowait()
            except queue.Empty:
                return
            sess.jsonl.write(json.dumps(rec, ensure_ascii=True, separators=(",", ":")) + "\n"); self.jsonl_lines += 1

    @staticmethod
    def _verify(path, ident):
        """M1: tras cerrar, el archivo debe ser el MISMO que creo private_open (lstat: normal, mismo dev/inodo) y 0600."""
        try:
            st = os.lstat(path)
        except OSError:
            return "falta el archivo"
        if not stat.S_ISREG(st.st_mode):
            return "no es un archivo normal"
        if ident is None or (st.st_dev, st.st_ino) != tuple(ident):
            return "el archivo fue sustituido"
        if os.name == "posix" and stat.S_IMODE(st.st_mode) != 0o600:
            return "permisos distintos de 0600"
        return None

    @staticmethod
    def _move_noclobber(src, dst):
        """Mueve src -> dst SIN pisar nunca dst (FileExistsError si ya existe), de forma atomica:
        - POSIX: os.link (falla con EEXIST si dst existe) + os.unlink(src). Si el sistema de archivos no admite enlaces
          duros (FAT/exFAT, algunos SMB), se comprueba lexists y se usa os.rename (carpeta privada del usuario).
        - Windows: os.rename falla si el destino existe (a diferencia de os.replace)."""
        if os.name == "posix":
            try:
                os.link(src, dst, follow_symlinks=False)
            except FileExistsError:
                raise
            except OSError as e:
                if e.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EMLINK, errno.EXDEV):
                    raise
                if os.path.lexists(dst):
                    raise FileExistsError(errno.EEXIST, "existe", dst)
                os.rename(src, dst); return
            os.unlink(src)
        else:
            os.rename(src, dst)

    def _finalize(self, sess):
        """Verifica cada archivo, descarta los dudosos y mueve los buenos a sessions/video sin pisar nombres."""
        good = {}
        for key, p in sess.paths.items():
            why = self._verify(p, sess.idents.get(key))
            if why:
                msg = f"{key} descartado: {why}"
                self.errors.append(msg); self.discarded.append(key); self._log("ERROR:", msg)
                try:
                    os.unlink(p)            # si es un enlace, se borra el enlace, no su destino
                except OSError:
                    pass
            else:
                good[key] = p
        final = dict(good); stem = sess.stem
        for k in range(1000):
            s = sess.stem if k == 0 else f"{sess.stem}_{k}"
            if self._stem_taken(s, skip_dir=sess.tmpdir):
                continue
            moved = {}; clash = False
            for key, p in good.items():
                dst = os.path.join(self.vdir, s + EXTS[key])
                try:
                    self._move_noclobber(p, dst); moved[key] = dst
                except FileExistsError:            # aparecio entre la comprobacion y el movimiento: se deshace y otro sufijo
                    clash = True; break
                except OSError as e:
                    msg = f"{key}: no se pudo mover ({type(e).__name__}); queda en la subcarpeta de la sesion"
                    self.errors.append(msg); self._log("ERROR:", msg)
            if clash:
                for key, dst in moved.items():
                    try:
                        self._move_noclobber(dst, good[key])
                    except OSError:
                        final[key] = dst
                continue
            final.update(moved); stem = s
            break
        try:
            os.rmdir(sess.tmpdir)
        except OSError:
            pass
        if self.stem == sess.stem:
            self.stem = stem; self.paths = final
        sess.stem = stem; sess.paths = final

    def _writer(self, sess):
        raw = ov = None; died = None
        try:
            while True:
                self._drain_jsonl(sess)
                try:
                    item = sess.q.get(timeout=0.05)
                except queue.Empty:
                    if sess.done.is_set() and sess.q.empty() and sess.qj.empty():
                        break
                    continue
                kind = item[0]
                nb = int(item[-1].nbytes) if hasattr(item[-1], "nbytes") else 0
                with self._qlock:
                    self._qbytes = max(0, self._qbytes - nb)
                if kind == "raw":
                    _, i, t, f = item
                    if raw is None:
                        fps = self._fps or 30.0
                        raw = self._open_writer(sess.paths["raw"], f.shape, fps)
                        self._raw_w = raw
                    if raw is not None:
                        raw.write(f); self.written += 1
                elif kind == "overlay":
                    if ov is None:
                        ov = self._open_writer(sess.paths["overlay"], item[1].shape, self.cfg["overlay_max_fps"])
                    if ov is not None:
                        ov.write(item[1]); self.overlay_written += 1
        except Exception as e:      # noqa: la grabacion nunca debe tumbar la sesion
            self.errors.append(type(e).__name__); died = type(e).__name__
        finally:
            if died is not None:
                # N2: si el hilo muere, la grabacion se da por terminada: se apaga REC y los productores dejan de encolar
                with self._halt_lock:
                    if self._sess is sess:
                        self.active = False
                self._log(f"ERROR: el hilo de escritura fallo ({died}); grabacion detenida")
                try:
                    self._drain_jsonl(sess)        # las lineas ya encoladas no se pierden
                except Exception:      # noqa
                    pass
            # B3: el hilo es el dueno de sus archivos; los cierra el, aunque stop() ya haya vuelto por timeout
            for v in (raw, ov):
                if v is not None:
                    try:
                        v.release()
                    except Exception as e:      # noqa
                        self.errors.append(type(e).__name__)
            try:
                sess.stack.close()
            except Exception as e:      # noqa
                self.errors.append(type(e).__name__)
            try:
                self._finalize(sess)
            except Exception as e:      # noqa
                self.errors.append(type(e).__name__)
            sess.finished.set()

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
                "grabaciones_borradas_retencion": len(self.deleted), "archivos_descartados": list(self.discarded),
                "errores": list(self.errors)}
