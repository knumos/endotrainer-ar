"""Loop principal: modos, pasos pedagogicos, leyenda/ayuda, tracking y capturas."""
import os, time
from datetime import datetime
import cv2
from endotrainer.core import drawing
from endotrainer.core.camera import Camera, synthetic_frame
from endotrainer.core.drawing import Canvas
from endotrainer.core.hud import draw_hud
from endotrainer.overlays import build_modes
from endotrainer.tracking import ColorMarkerTracker

WINDOW = "Endotrainer AR - Anastomosis / LND / TAMIS / VATS"


class State:
    def __init__(self, cfg):
        self.cfg = cfg
        drawing.set_palette(cfg.get("colors_rgb"))
        self.modes = build_modes(cfg.get("overlays", {}))
        self.mode = cfg.get("start_mode", 0)
        self.steps = {k: 0 for k in self.modes}
        ui = cfg.get("ui", {})
        self.show_help = ui.get("show_help", True)
        self.alpha = cfg.get("overlay", {}).get("alpha", 0.25)
        self.use_pil = ui.get("use_pil_text", True)
        self.status_suffix = ui.get("status_suffix", "Cámara USB 30°")
        self.tracker = None

    def step(self, delta):
        ov = self.modes.get(self.mode)
        if ov and ov.n_steps():
            self.steps[self.mode] = (self.steps[self.mode] + delta) % ov.n_steps()


def render(frame, st, fps=0.0, cam_status=""):
    raw = frame
    cv = Canvas(frame.copy(), st.alpha, st.use_pil)
    ov = st.modes.get(st.mode)
    if ov:
        ov.draw(cv, st.steps[st.mode])
    extra = cam_status or None
    if st.tracker is not None:
        dets = st.tracker.update(raw)
        extra = (extra + " · " if extra else "") + f"Tracking: {len(dets)} punta(s)"
    draw_hud(cv, ov.name if ov else "Sin overlay", ov, st.steps.get(st.mode, 0), fps, extra,
             st.show_help, st.status_suffix)
    out = cv.compose()
    if st.tracker is not None:
        st.tracker.draw(out, dets)
    return out


def render_all(outdir, w, h, cfg):
    os.makedirs(outdir, exist_ok=True)
    st = State(cfg)
    for m in [0] + list(st.modes):
        st.mode = m
        p = os.path.join(outdir, f"mode_{m}.png")
        cv2.imwrite(p, render(synthetic_frame(w, h), st, 0.0, "Modo prueba (sin cámara)")); print("OK", p)
    # paso avanzado de anastomosis (para revisar el resaltado del siguiente punto)
    st.mode, st.steps[1] = 1, 3
    cv2.imwrite(os.path.join(outdir, "mode_1_step4.png"), render(synthetic_frame(w, h), st, 0.0)); 


def run(cfg, camera_index=None, test=False):
    cc, tcfg = cfg.get("camera", {}), cfg.get("tracking", {})
    cam = Camera(cc.get("index", 0) if camera_index is None else camera_index, cc.get("width", 1280),
                 cc.get("height", 720), cc.get("fps", 30), cc.get("backend", "auto"), test,
                 cc.get("max_failures", 15), cc.get("reopen_interval_s", 2.0))
    st = State(cfg)
    mk = lambda: ColorMarkerTracker(tcfg.get("markers"), tcfg.get("min_area", 80))
    st.tracker = mk() if tcfg.get("enabled") else None
    shots = cfg.get("screenshots_dir", "screenshots"); os.makedirs(shots, exist_ok=True)
    fps, last = 0.0, time.time()
    print("=== Endotrainer AR ===  (h = ayuda en pantalla)")
    while True:
        frame = cam.read()
        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - last, 1e-6); last = now
        out = render(frame, st, fps, cam.status)
        try:
            cv2.imshow(WINDOW, out); k = cv2.waitKey(1) & 0xFF
        except cv2.error:
            print("[error] Sin soporte de ventana (OpenCV headless). Usa --render-all DIR."); break
        if k in (ord('q'), 27):
            break
        if ord('0') <= k <= ord('5'):
            st.mode = k - ord('0')
        elif k == ord('n'):
            st.step(1)
        elif k == ord('b'):
            st.step(-1)
        elif k == ord('h'):
            st.show_help = not st.show_help
        elif k == ord('t'):
            st.tracker = None if st.tracker else mk()
        elif k == ord('s'):
            p = os.path.join(shots, datetime.now().strftime("capture_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(p, out); print("Captura guardada:", p)
    cam.release(); cv2.destroyAllWindows()
