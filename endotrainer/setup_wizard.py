"""Asistente de primer uso (sin desarrollador): 1) elegir camara, 2) calibrar colores (punta izq. CIAN, punta dcha.
VERDE, hilo VIOLETA/naranja) con clics, 3) comprobar la hoja ArUco (4/4), 4) guardar en config.yaml (copia .bak).
Lanzar: python main3d.py --setup   (run3d_windows.bat lo abre solo la primera vez)."""
import os, shutil, time
from datetime import datetime
import numpy as np
import cv2
import yaml

from endotrainer import shared

WIN = "Endotrainer - Primer uso"
DONE_FLAG = ".primer_uso_ok"
TARGETS = [("izquierda", "punta IZQUIERDA (cinta CIAN)"), ("derecha", "punta DERECHA (cinta VERDE)"), ("hilo", "HILO de sutura")]


def hsv_range_from_samples(frame, clicks, k=6, dh=8, ds=50, dv=60):
    """Rango HSV (OpenCV, H 0-179) que cubre todos los clics: mediana de cada parche +- margen."""
    hsv = cv2.cvtColor(frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2HSV)
    meds = []
    for x, y in clicks:
        p = hsv[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1].reshape(-1, 3)
        if len(p):
            meds.append(np.median(p, 0))
    if not meds:
        return None
    m = np.array(meds); lo, hi = m.min(0), m.max(0)
    return {"lower": [int(max(0, lo[0] - dh)), int(max(30, lo[1] - ds)), int(max(30, lo[2] - dv))],
            "upper": [int(min(179, hi[0] + dh)), 255, 255]}


def mask_of(frame, rng):
    m = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), np.array(rng["lower"]), np.array(rng["upper"]))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def largest_blob(mask):
    n, _, st, cen = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return 0, None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return int(st[i, cv2.CC_STAT_AREA]), tuple(int(v) for v in cen[i])


def apply_results(cfg, res):
    """Mezcla el resultado del asistente en el dict de config.yaml (no toca lo demas)."""
    cfg = dict(cfg or {})
    if res.get("camera") is not None:
        cfg.setdefault("camera", {})["index"] = int(res["camera"])
    mk = res.get("markers") or {}
    if mk:
        t = cfg.setdefault("tracking", {}); ms = t.setdefault("markers", {})
        for k, rng in mk.items():
            base = {**shared.data()["markers_default"].get(k, {}), **(ms.get(k) or {})}
            base.update(lower=list(rng["lower"]), upper=list(rng["upper"])); ms[k] = base
    if res.get("thread"):
        sc = cfg.setdefault("suture", {})
        cols = {k: {"lower": list(v["lower"]), "upper": list(v["upper"])} for k, v in shared.data()["suture"]["colors"].items()}
        cols.update({k: v for k, v in (sc.get("colors") or {}).items()})
        name, rng = res["thread"]; cols[name] = {"lower": list(rng["lower"]), "upper": list(rng["upper"])}
        sc["colors"] = cols; sc["color"] = name
    cfg["primer_uso"] = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "aruco_4de4": bool(res.get("aruco_ok"))}
    return cfg


def save_config(path, cfg):
    if os.path.exists(path):
        shutil.copy(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Editado por el asistente de primer uso (copia anterior: config.yaml.bak)\n")
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _text(img, lines, org=(20, 20), size=22, color=(255, 255, 255), box=True):
    """Texto con acentos (PIL si esta disponible)."""
    try:
        from PIL import Image, ImageDraw
        from endotrainer.core.drawing import _font
        f = _font(size, False); im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
        y = org[1]; lh = int(size * 1.35)
        if box:
            wmax = max(d.textlength(l, font=f) for l in lines) if lines else 0
            ov = img.copy(); cv2.rectangle(ov, (org[0] - 10, org[1] - 8), (int(org[0] + wmax + 10), org[1] + lh * len(lines) + 4), (0, 0, 0), -1)
            img[:] = cv2.addWeighted(ov, 0.6, img, 0.4, 0); im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
        for l in lines:
            d.text((org[0], y), l, font=f, fill=color[::-1]); y += lh
        img[:] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception:
        from endotrainer.core.drawing import ascii_fold
        for i, l in enumerate(lines):
            cv2.putText(img, ascii_fold(l), (org[0], org[1] + 18 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


class Wizard:
    """Maquina de estados independiente de la ventana (se prueba con frames sinteticos): render(frame) + key(k) + click(x,y)."""

    def __init__(self, cams=None, cfg=None):
        self.cams = cams or []                        # [(indice, miniatura BGR)]
        self.cfg = cfg or {}
        self.stage = "camera" if len(self.cams) > 1 else "markers"
        self.camera = self.cams[0][0] if self.cams else None
        self.ti = 0; self.clicks = []; self.res = {"camera": self.camera, "markers": {}, "thread": None, "aruco_ok": False}
        self.thread_color = (self.cfg.get("suture") or {}).get("color") or shared.data()["suture"].get("color", "violeta")
        self.last = None; self.aruco_n = 0; self.done = False; self.cancel = False
        a = shared.data()["sim3d_gpu"]["aruco"]
        self.aruco_ids = set(a["ids"])
        self.aruco = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a["dict"])), cv2.aruco.DetectorParameters())

    # ------------------------------------------------------------- entrada
    def click(self, x, y):
        if self.stage == "markers":
            self.clicks.append((int(x), int(y)))

    def current_range(self):
        return hsv_range_from_samples(self.last, self.clicks) if self.last is not None and self.clicks else None

    def key(self, k):
        if k in (27, ord('q')):
            self.cancel = True; return
        if self.stage == "camera":
            if ord('0') <= k <= ord('9') and any(i == k - ord('0') for i, _ in self.cams):
                self.camera = self.res["camera"] = k - ord('0'); self.stage = "markers"
            elif k == 13:
                self.stage = "markers"
        elif self.stage == "markers":
            name = TARGETS[self.ti][0]
            if k == 8:                                     # retroceso: borra clics
                self.clicks = []
            elif name == "hilo" and k == ord('n'):
                cols = list(shared.data()["suture"]["colors"]); self.thread_color = cols[(cols.index(self.thread_color) + 1) % len(cols)] if self.thread_color in cols else cols[0]
            elif k in (13, 32):                            # ENTER acepta / ESPACIO salta (mantiene el valor actual)
                rng = self.current_range() if k == 13 else None
                if rng:
                    if name == "hilo":
                        self.res["thread"] = (self.thread_color, rng)
                    else:
                        self.res["markers"][name] = rng
                self.clicks = []; self.ti += 1
                if self.ti >= len(TARGETS):
                    self.stage = "aruco"
        elif self.stage == "aruco":
            if k in (13, 32):
                self.stage = "summary"
        elif self.stage == "summary":
            if k == 13:
                self.done = True

    # ------------------------------------------------------------- dibujo
    def render(self, frame):
        self.last = frame
        out = frame.copy(); h, w = out.shape[:2]
        if self.stage == "camera":
            return self._render_cams(w, h)
        if self.stage == "markers":
            name, desc = TARGETS[self.ti]
            rng = self.current_range()
            lines = [f"Paso 2/4 · Colores ({self.ti + 1}/3): {desc}" + (f" · color {self.thread_color.upper()} (n = cambiar)" if name == "hilo" else ""),
                     "Pon la cinta en el centro de la imagen, con la luz del endotrainer encendida.",
                     "Haz CLIC sobre la cinta (3-5 clics en zonas distintas, también en sombra).",
                     "ENTER = aceptar · RETROCESO = borrar clics · ESPACIO = saltar (deja el valor actual) · q = salir"]
            if rng:
                m = mask_of(frame, rng); area, c = largest_blob(m)
                tint = out.copy(); tint[m > 0] = (255, 0, 255); out = cv2.addWeighted(tint, 0.55, out, 0.45, 0)
                if c:
                    cv2.circle(out, c, 14, (255, 255, 255), 2)
                frac = float((m > 0).mean())
                ok = area >= 80 and frac < 0.08
                lines.append(f"Detectado: {area} px · clics {len(self.clicks)} · " + ("BIEN: solo la cinta se ve en magenta" if ok else
                             ("Demasiado: el fondo también se marca → menos clics o más luz" if frac >= 0.08 else "Poco: añade clics sobre la cinta")))
            for p in self.clicks:
                cv2.drawMarker(out, p, (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
            return _text(out, lines)
        if self.stage == "aruco":
            corners, ids, _ = self.aruco.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            got = set(int(i) for i in (ids.ravel() if ids is not None else [])) & self.aruco_ids
            self.aruco_n = len(got); self.res["aruco_ok"] = self.res["aruco_ok"] or self.aruco_n == 4
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(out, corners, ids)
            col = (80, 255, 80) if self.aruco_n == 4 else (80, 200, 255)
            return _text(out, ["Paso 3/4 · Hoja ArUco: coloca la hoja impresa (docs/imprimir/hoja_aruco_A4.pdf) bajo el pad.",
                               f"Marcadores vistos: {self.aruco_n}/4 " + ("✓ registro AR correcto" if self.aruco_n == 4 else "→ que se vean las 4 esquinas, sin reflejos"),
                               "Sin hoja el simulador usa el laparoscopio virtual (tecla v).", "ENTER = continuar"], color=col)
        r = self.res; mk = r["markers"]
        return _text(out, ["Paso 4/4 · Resumen",
                           f"Cámara: #{r['camera']}",
                           "Punta izq. (cian): " + ("calibrada" if "izquierda" in mk else "valor por defecto"),
                           "Punta dcha. (verde): " + ("calibrada" if "derecha" in mk else "valor por defecto"),
                           "Hilo: " + (f"calibrado ({r['thread'][0]})" if r["thread"] else "valor por defecto"),
                           "ArUco: " + ("4/4 visto" if r["aruco_ok"] else "no visto (se usará laparoscopio virtual)"),
                           "ENTER = guardar en config.yaml · q = salir sin guardar"])

    def _render_cams(self, w, h):
        out = np.zeros((h, w, 3), np.uint8); n = len(self.cams); cols = 2 if n <= 4 else 3
        tw, th = w // cols - 20, (h - 120) // ((n + cols - 1) // cols) - 20
        for j, (i, img) in enumerate(self.cams):
            x, y = 10 + (j % cols) * (tw + 20), 110 + (j // cols) * (th + 20)
            if img is not None:
                s = min(tw / img.shape[1], th / img.shape[0]); im = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
                out[y:y + im.shape[0], x:x + im.shape[1]] = im
            cv2.putText(out, str(i), (x + 10, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
        return _text(out, ["Paso 1/4 · ¿Cuál es la cámara del endotrainer? Pulsa su NÚMERO.", "ENTER = la primera · q = salir"])


def _grab_thumbs(indices, backend_name="auto"):
    from endotrainer.core.camera import BACKENDS, auto_backends
    b = auto_backends()[0] if backend_name == "auto" else backend_name
    out = []
    for i in indices:
        cap = cv2.VideoCapture(i, BACKENDS.get(b, cv2.CAP_ANY)); fr = None
        if cap.isOpened():
            for _ in range(5):
                ok, f = cap.read(); fr = f if ok else fr
            out.append((i, fr))
        cap.release()
    return out


def run_wizard(config_path="config.yaml", camera=None):
    from endotrainer.core.camera import Camera
    from endotrainer.localcfg import ensure_config
    ensure_config(config_path)        # parte de la plantilla completa, no de un config vacio
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    cc = cfg.get("camera", {})
    print("Buscando cámaras...")
    cams = _grab_thumbs([camera] if camera is not None else range(5), cc.get("backend", "auto"))
    if not cams:
        print("[ERROR] No se encontró ninguna cámara. Conecta la cámara USB del endotrainer y vuelve a intentarlo.")
        return 1
    wz = Wizard(cams, cfg)
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, cc.get("width", 1280), cc.get("height", 720))
        cv2.setMouseCallback(WIN, lambda ev, x, y, fl, _: wz.click(x, y) if ev == cv2.EVENT_LBUTTONDOWN else None)
    except cv2.error:
        print("[ERROR] OpenCV sin ventanas: instala opencv-contrib-python (no la versión -headless)."); return 1
    cam = None
    while not (wz.done or wz.cancel):
        if wz.stage != "camera" and cam is None:
            cam = Camera(wz.camera, cc.get("width", 1280), cc.get("height", 720), cc.get("fps", 30), cc.get("backend", "auto"), False)
        frame = cam.read() if cam else np.zeros((cc.get("height", 720), cc.get("width", 1280), 3), np.uint8)
        cv2.imshow(WIN, wz.render(frame))
        k = cv2.waitKey(15)
        if k != -1:
            wz.key(k & 0xFF)
        try:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                wz.cancel = True
        except cv2.error:
            pass
    if cam:
        cam.release()
    cv2.destroyAllWindows()
    if wz.cancel:
        print("Asistente cancelado: no se guardó nada."); return 1
    save_config(config_path, apply_results(cfg, wz.res))
    open(DONE_FLAG, "w").write(datetime.now().isoformat())
    print(f"Guardado en {config_path} (copia anterior en {config_path}.bak). Puedes repetirlo con: run3d_windows.bat --setup")
    return 0
