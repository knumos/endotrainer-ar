"""Loop principal de la aplicacion."""
import os, time
from datetime import datetime
import cv2
from endotrainer.core import drawing
from endotrainer.core.camera import Camera, synthetic_frame
from endotrainer.core.hud import draw_hud
from endotrainer.overlays import MODES
from endotrainer.tracking import ColorMarkerTracker


def render(frame, mode, fps, tracker=None):
    fn = MODES[mode][1]
    out = fn(frame) if fn else frame.copy()
    extra = None
    if tracker is not None:
        dets = tracker.update(frame)
        tracker.draw(out, dets)
        extra = f"Tracking: {len(dets)} punta(s)"
    return draw_hud(out, mode, MODES[mode][0], fps, extra)


def render_all(outdir, w, h):
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for m in MODES:
        p = os.path.join(outdir, f"mode_{m}.png")
        cv2.imwrite(p, render(synthetic_frame(w, h), m, 0.0)); paths.append(p)
        print("OK", p)
    return paths


def run(cfg, camera_index=None, test=False):
    cc = cfg.get("camera", {})
    drawing.set_alpha(cfg.get("overlay", {}).get("alpha", drawing.ALPHA))
    cam = Camera(camera_index if camera_index is not None else cc.get("index", 0),
                 cc.get("width", 1280), cc.get("height", 720), test)
    tcfg = cfg.get("tracking", {})
    tracker = ColorMarkerTracker(tcfg.get("markers"), tcfg.get("min_area", 80)) if tcfg.get("enabled") else None
    shots = cfg.get("screenshots_dir", "screenshots"); os.makedirs(shots, exist_ok=True)
    mode, fps, last = cfg.get("overlay", {}).get("start_mode", 1), 0.0, time.time()
    while True:
        frame = cam.read()
        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - last, 1e-6); last = now
        out = render(frame, mode, fps, tracker)
        try:
            cv2.imshow("Endotrainer AR", out); k = cv2.waitKey(1) & 0xFF
        except cv2.error:
            print("[error] Sin soporte de ventana (OpenCV headless). Usa --render-all DIR."); break
        if k == ord('q'):
            break
        if ord('0') <= k <= ord('5'):
            mode = k - ord('0')
        elif k == ord('t'):
            tracker = None if tracker else ColorMarkerTracker(tcfg.get("markers"))
        elif k == ord('s'):
            p = os.path.join(shots, datetime.now().strftime("endotrainer_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(p, out); print("Captura:", p)
    cam.release(); cv2.destroyAllWindows()
