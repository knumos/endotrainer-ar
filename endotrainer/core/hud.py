"""HUD: cabecera (titulo + paso), banner de alerta, estado por mano, dial del bisel, metricas, leyenda y ayuda."""
import math

HUD_MS_EVERY = 4    # 1.3.34 (perf 1.4): refresco del texto de FPS/ms del HUD, en frames (2D y 3D)

HELP = ("1-6 modo · 0 off · n/b paso · [ ] bisel ±15° · r reset · l horizonte · +/- opacidad · "
        "t tracking · k calibrar · g pinza ratón · j calibrar pinza · v calibrar hilo · o color hilo · c contadores · e sesión+imagen · h ayuda · s captura · q salir")


def draw_bevel_dial(cv, center, bevel, lock):
    r = cv.sc(30)
    cv.panel((center[0] - cv.sc(66), center[1] - r - cv.sc(8)), (center[0] + cv.sc(66), center[1] + r + cv.sc(34)))
    cv.circle(center, 30, "referencia", 2)
    for k in range(12):
        a = math.radians(k * 30)
        p1 = (int(center[0] + r * 0.82 * math.sin(a)), int(center[1] - r * 0.82 * math.cos(a)))
        cv.circle(p1, 1.5, "texto2")
    a = math.radians(bevel)
    tip = (int(center[0] + r * math.sin(a)), int(center[1] - r * math.cos(a)))
    cv.polyline([center, tip], "objetivo", 3)
    cv.circle(tip, 5, "objetivo")
    total = int(round(bevel * 2)) % 720          # 30 grados = 1 hora de reloj
    hh, mm = (total // 60) or 12, total % 60
    cv.text(f"Bisel {hh}:{mm:02d} ({bevel:+.0f}°)", (center[0], center[1] + r + cv.sc(6)), "texto", 12, True, "mt")
    cv.text("Horizonte fijo" if lock else "Horizonte libre", (center[0], center[1] + r + cv.sc(20)),
            "trayectoria" if lock else "texto2", 11, False, "mt")


def draw_hud(cv, mode_name, overlay=None, step=0, fps=0.0, extra=None, show_help=True,
             status_suffix="Cámara USB 30°", hands=None, banner=None, metrics=None, bevel=0, lock=False):
    w, h, s = cv.w, cv.h, cv.sc
    if overlay is not None:
        lines = [overlay.step_text(step)] if overlay.n_steps() else []
        cv.panel((0, 0), (w, s(78) if lines else s(48)))
        cv.text(overlay.title, (s(16), s(12)), "texto", 24, True, "lt")
        if lines:
            cv.text(f"Paso {step + 1}/{overlay.n_steps()} → {lines[0]}", (s(16), s(48)), "texto2", 16, False, "lt")
    cv.text(f"FPS {fps:4.1f}", (w - s(12), s(12)), "trayectoria", 15, True, "rt")
    y = s(34)
    for name, hv in (hands or {}).items():
        ok, label, col = hv[:3]; jaw = hv[3] if len(hv) > 3 else None
        txt = f"{label}: {'OK' if ok else '--'}" + (f" · {jaw}" if ok and jaw else "")
        cv.text(txt, (w - s(12), y), ("peligro" if jaw == "CERRADA" else col) if ok else "hecho", 14, True, "rt"); y += s(18)
    if extra:
        cv.text(extra, (w - s(12), y), "texto2", 13, False, "rt"); y += s(18)
    if banner:
        col, msg = banner
        bw = cv.text_size(msg, 20, True)[0] + s(40)
        x0, y0 = (w - bw) // 2, s(92)
        cv.panel((x0, y0), (x0 + bw, y0 + s(36)), 0.75)
        cv.rect((x0, y0), (x0 + bw, y0 + s(36)), col, 3)
        cv.text(msg, (w // 2, y0 + s(18)), col, 20, True, "mm")
    draw_bevel_dial(cv, (w - s(80), y + s(46)), bevel, lock)
    if metrics:
        lh = s(20); x0, y0 = s(12), s(92)
        bw = max(cv.text_size(t, 14)[0] for t in metrics) + s(24)
        cv.panel((x0, y0), (x0 + bw, y0 + lh * len(metrics) + s(10)))
        for i, t in enumerate(metrics):
            cv.text(t, (x0 + s(12), y0 + s(6) + i * lh), "texto", 14, i == 0, "lt")
    if show_help and overlay is not None and overlay.legend:
        lh = s(24); bw = max(cv.text_size(t, 15)[0] for _, t in overlay.legend) + s(48)
        x0, y0 = w - bw - s(12), h - s(60) - lh * len(overlay.legend)
        cv.panel((x0, y0 - s(8)), (x0 + bw, y0 + lh * len(overlay.legend)))
        for i, (col, t) in enumerate(overlay.legend):
            yy = y0 + i * lh + lh // 2
            cv.circle((x0 + s(16), yy - s(2)), 7, col)
            cv.text(t, (x0 + s(32), yy), "texto", 15, False, "lm")
    cv.panel((0, h - s(64) if show_help else h - s(36)), (w, h))
    if show_help:
        cv.text(HELP, (s(16), h - s(42)), "texto2", 13, False, "lm")
    cv.text(f"Modo: {mode_name} | {status_suffix}", (s(16), h - s(16)), "texto", 17, True, "lm")
