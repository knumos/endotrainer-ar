"""HUD: titulo + instruccion del paso, leyenda por modo, ayuda de teclas, barra de estado y FPS."""

HELP = "1-5 modo · 0 sin overlay · n/b paso sig./ant. · h leyenda/ayuda · t tracking · s captura · q/ESC salir"


def draw_hud(cv, mode_name, overlay=None, step=0, fps=0.0, extra=None, show_help=True,
             status_suffix="Cámara USB 30°"):
    w, h, s = cv.w, cv.h, cv.sc
    # cabecera
    if overlay is not None:
        lines = [overlay.step_text(step)] if overlay.n_steps() else []
        cv.panel((0, 0), (w, s(78) if lines else s(48)))
        cv.text(overlay.title, (s(16), s(12)), "texto", 24, True, "lt")
        if lines:
            cv.text(f"Paso {step + 1}/{overlay.n_steps()} → {lines[0]}", (s(16), s(48)), "texto2", 16, False, "lt")
    cv.text(f"FPS {fps:4.1f}", (w - s(12), s(12)), "trayectoria", 15, True, "rt")
    if extra:
        cv.text(extra, (w - s(12), s(34)), "trayectoria", 14, False, "rt")
    # leyenda
    if show_help and overlay is not None and overlay.legend:
        lh = s(24); bw = max(cv.text_size(t, 15)[0] for _, t in overlay.legend) + s(48)
        x0, y0 = w - bw - s(12), h - s(60) - lh * len(overlay.legend)
        cv.panel((x0, y0 - s(8)), (x0 + bw, y0 + lh * len(overlay.legend)))
        for i, (col, t) in enumerate(overlay.legend):
            y = y0 + i * lh + lh // 2
            cv.circle((x0 + s(16), y - s(2)), 7, col)
            cv.text(t, (x0 + s(32), y), "texto", 15, False, "lm")
    # pie
    cv.panel((0, h - s(64) if show_help else h - s(36)), (w, h))
    if show_help:
        cv.text(HELP, (s(16), h - s(42)), "texto2", 14, False, "lm")
    cv.text(f"Modo: {mode_name} | {status_suffix}", (s(16), h - s(16)), "texto", 17, True, "lm")
