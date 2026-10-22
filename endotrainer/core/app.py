"""Loop principal (comportamiento del original + extras)."""
import os, time
from datetime import datetime
import cv2
from endotrainer.core.camera import Camera, synthetic_frame
from endotrainer.core.hud import draw_hud
from endotrainer.overlays import MODES
from endotrainer.tracking import ColorMarkerTracker

WINDOW = "Endotrainer AR - Anastomosis / LND / TAMIS / VATS"


def render(frame, mode, fps, tracker=None, hud=None):
    hud = hud or {}
    raw = frame.copy()
    fn = MODES[mode][1]
    out = fn(frame.copy()) if fn else frame.copy()
    extra = None
    if tracker is not None:
        dets = tracker.update(raw); tracker.draw(out, dets)
        extra = f"Tracking: {len(dets)} punta(s)"
    return draw_hud(out, mode, MODES[mode][0], fps, extra, hud.get("status_suffix", "Camara USB 30 grados"),
                    hud.get("show_help", True))


def render_all(outdir, w, h, hud=None):
    os.makedirs(outdir, exist_ok=True)
    for m in MODES:
        p = os.path.join(outdir, f"mode_{m}.png")
        cv2.imwrite(p, render(synthetic_frame(w, h), m, 0.0, hud=hud)); print("OK", p)


def run(cfg, camera_index=None, test=False):
    cc, hud, tcfg = cfg.get("camera", {}), cfg.get("hud", {}), cfg.get("tracking", {})
    cam = Camera(cc.get("index", 0) if camera_index is None else camera_index, cc.get("width", 1280),
                 cc.get("height", 720), cc.get("fps", 30), cc.get("backend", "auto"), test)
    mk = lambda: ColorMarkerTracker(tcfg.get("markers"), tcfg.get("min_area", 80))
    tracker = mk() if tcfg.get("enabled") else None
    shots = cfg.get("screenshots_dir", "screenshots"); os.makedirs(shots, exist_ok=True)
    mode, fps, last = cfg.get("start_mode", 0), 0.0, time.time()
    print("=== Endotrainer AR ===\nControles: 1-5 modos | 0=Off | t=tracking | s=captura | q/ESC=salir")
    while True:
        frame = cam.read()
        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - last, 1e-6); last = now
        out = render(frame, mode, fps, tracker, hud)
        try:
            cv2.imshow(WINDOW, out); k = cv2.waitKey(1) & 0xFF
        except cv2.error:
            print("[error] Sin soporte de ventana (OpenCV headless). Usa --render-all DIR."); break
        if k in (ord('q'), 27):
            break
        if ord('0') <= k <= ord('5'):
            mode = k - ord('0')
        elif k == ord('t'):
            tracker = None if tracker else mk()
        elif k == ord('s'):
            p = os.path.join(shots, datetime.now().strftime("capture_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(p, out); print("Captura guardada:", p)
    cam.release(); cv2.destroyAllWindows()
