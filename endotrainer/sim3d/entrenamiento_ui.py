"""Dibujo (OpenCV + PIL) del calentamiento 1.3.46: tarjeta final del drill, tarjetas del menú y pantallas
«Habilidades» e «Instructor» de Mi progreso. Solo dibuja datos de entrenamiento.py (nada inventado)."""
from __future__ import annotations

import math

import numpy as np

from . import entrenamiento as ent

GOLD, GREY = (0, 200, 255), (90, 90, 90)


def star_pts(cx, cy, r):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append([cx + rr * math.cos(a), cy + rr * math.sin(a)])
    return np.round(np.array(pts)).astype(np.int32)


def draw_stars(img, x, y, n, total=3, r=8, gap=4):
    """n estrellas llenas de 'total' (polígonos: no dependen de la fuente). (x, y) = esquina superior izquierda."""
    import cv2
    for i in range(total):
        cx = x + r + i * (2 * r + gap); cy = y + r
        p = star_pts(cx, cy, r)
        if i < n:
            cv2.fillPoly(img, [p], GOLD, cv2.LINE_AA)
        else:
            cv2.polylines(img, [p], True, GREY, 1, cv2.LINE_AA)
    return total * (2 * r + gap)


def sparkline(img, vals, x, y, w, h, col, vmax=100.0, vmin=0.0, dots=True):
    import cv2
    cv2.rectangle(img, (x, y), (x + w, y + h), (50, 50, 50), -1)
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return
    rng = max(1e-6, vmax - vmin)
    if len(vals) == 1:
        py = y + h - 2 - int((max(vmin, min(vmax, vals[0])) - vmin) / rng * (h - 4))
        cv2.circle(img, (x + w - 4, py), 3, col, -1, cv2.LINE_AA); return
    pts = []
    for i, v in enumerate(vals):
        px = x + 2 + int(i * (w - 4) / (len(vals) - 1))
        py = y + h - 2 - int((max(vmin, min(vmax, v)) - vmin) / rng * (h - 4))
        pts.append([px, py])
    cv2.polylines(img, [np.array(pts, np.int32)], False, col, 2, cv2.LINE_AA)
    if dots:
        cv2.circle(img, tuple(pts[-1]), 3, col, -1, cv2.LINE_AA)


def render_drill_card(img, s):
    """Tarjeta final del drill: puntuación, estrellas, tiempo/errores/recorrido, récord, dificultad, reto, medallas,
    consejos y acciones (N siguiente · R repetir · Q/Esc cerrar)."""
    import cv2
    from .menu import _font, _put
    from .scoring import summary_actions
    h, w = (img.shape[:2] if img is not None else (720, 1280))
    out = np.zeros((h, w, 3), np.uint8)
    if img is not None:
        out = (cv2.GaussianBlur(img, (0, 0), 9) * 0.12).astype(np.uint8)
    k = h / 720.0; sc = lambda v: max(1, int(round(v * k)))
    x0, y0, x1, y1 = sc(60), sc(40), w - sc(60), h - sc(40)
    cv2.rectangle(out, (x0, y0), (x1, y1), (28, 26, 24), -1)
    cv2.rectangle(out, (x0, y0), (x1, y1), (90, 90, 90), 2)
    ok = s.get("completado")
    cv2.rectangle(out, (x0, y0), (x1, y0 + sc(8)), (80, 200, 80) if ok else (40, 160, 255), -1)
    F = _font(); x = x0 + sc(40); y = y0 + sc(24)
    _put(out, f"CALENTAMIENTO · {s.get('_titulo', '')} · {ent.TIER_TXT.get(s.get('dificultad'), '')}", x, y, 22, (240, 240, 240), F, True)
    y += sc(40)
    _put(out, f"{s.get('puntuacion', 0)}", x, y, 28, (255, 255, 255), F, True)
    _put(out, "/100", x + sc(52), y + sc(8), 18, (190, 190, 190), F)
    draw_stars(out, x + sc(120), y + sc(2), int(s.get("estrellas") or 0), r=sc(14), gap=sc(6))
    badges = []
    if s.get("nuevo_record"):
        badges.append("¡NUEVO RÉCORD!")
    if s.get("nuevo_record_tiempo"):
        badges.append("¡MEJOR TIEMPO!")
    if s.get("primer_registro") and ok:
        badges.append("Primer registro")
    if s.get("reto_recien_cumplido"):
        badges.append("¡RETO DEL DÍA CUMPLIDO!")
    _put(out, "  ·  ".join(badges), x + sc(240), y + sc(6), 18, GOLD, F, True)
    y += sc(48)
    st = (f"{'Completado' if ok else 'Sin completar'} · tiempo {s.get('tiempo_s', 0):.1f} s · errores {s.get('errores', 0)}"
          f" · recorrido {float(s.get('recorrido_total_mm') or 0) / 1000:.2f} m"
          + ("" if s.get("precision_mm") in ("", None) else f" · precisión media {float(s['precision_mm']):.1f} mm"))
    _put(out, st, x, y, 18, (230, 230, 230), F); y += sc(28)
    rb = s.get("record_anterior")
    if rb:
        _put(out, f"Récord anterior: {rb['puntuacion']}/100" + (f" · mejor tiempo {rb['tiempo_s']:.1f} s" if rb.get("tiempo_s") else "")
             + f" · {rb['n']} sesión(es)", x, y, 16, (180, 180, 180), F); y += sc(24)
    for ln in s.get("lineas") or []:
        _put(out, ln, x, y, 16, (0, 200, 255), F); y += sc(24)
    if s.get("racha_dias"):
        _put(out, f"Racha: {s['racha_dias']} día(s) seguidos entrenando", x, y, 16, (120, 220, 120), F); y += sc(24)
    r = s.get("reto")
    if r:
        _put(out, r["texto"] + (" · CUMPLIDO" if r.get("cumplido") else ""), x, y, 16, (120, 220, 120) if r.get("cumplido") else (200, 200, 200), F)
        y += sc(24)
    if s.get("medallas_nuevas"):
        _put(out, "Medalla nueva: " + ", ".join(s["medallas_nuevas"]), x, y, 18, GOLD, F, True); y += sc(28)
    if s.get("siguiente_recomendado"):
        _put(out, s["siguiente_recomendado"] + "  (recomienda, no bloquea)", x, y, 16, (210, 210, 210), F); y += sc(28)
    _put(out, "Consejos (de lo medido)", x, y, 18, (240, 240, 240), F, True); y += sc(26)
    for tip in (s.get("consejos") or [])[:4]:
        _put(out, "· " + tip, x, y, 16, (215, 215, 215), F); y += sc(22)
    yb = y1 - sc(64)
    _put(out, "Puntuación orientativa estilo FLS (APROXIMADO, no validada; no es métrica clínica)", x, yb, 14, (160, 160, 160), F)
    acts = "   ·   ".join(f"{kk} = {t}" for kk, t, _ in summary_actions(s))
    _put(out, acts, x, yb + sc(24), 18, (240, 240, 240), F, True)
    return out


def drill_card(img, c, x, y, cw, ch, on, fonts):
    """Tarjeta compacta del grupo «Calentamiento» del menú."""
    import cv2
    from .menu import _fit, _put
    rec = c.get("recommended") or c.get("recommended_drill"); locked = not c.get("unlocked", True)
    bg = (50, 42, 24) if rec else ((34, 33, 32) if locked else (42, 40, 38))
    border = (0, 210, 255) if on else ((0, 180, 255) if rec else (80, 80, 80))
    cv2.rectangle(img, (x, y), (x + cw, y + ch), bg, -1)
    cv2.rectangle(img, (x, y), (x + cw, y + ch), border, 2 if (on or rec) else 1)
    if rec:
        cv2.rectangle(img, (x, y), (x + 8, y + ch), (0, 180, 255), -1)
    _put(img, _fit(f"{c['key']}  {c['title']}", cw - 24, 16, fonts), x + 14, y + 4, 16, (160, 160, 160) if locked else (245, 245, 245), fonts, True)
    sx = x + 14 + draw_stars(img, x + 14, y + 27, int(c.get("stars") or 0), r=7, gap=3)
    txt = ent.TIER_TXT.get(c.get("tier"), "") + (f" · récord {c['best']}" if c.get("best") is not None else "")
    if locked:
        txt = "recomendado tras " + (c.get("after") or "el anterior")
    _put(img, _fit(txt, cw - (sx - x) - 10, 14, fonts), sx + 6, y + 26, 14, (150, 150, 150) if locked else (210, 210, 210), fonts)


def render_skills(img, data, fonts, hits):
    """Pantalla «Habilidades» (Mi progreso, pestaña 2): rango, racha, reto, medallas y curva por habilidad."""
    import cv2
    from .menu import _fit, _put
    h, w = img.shape[:2]
    y = 96
    _put(img, f"Rango de calentamiento: {ent.TIER_TXT.get(data['rango'], data['rango'])}  ·  racha {data['racha']} día(s)  ·  "
              f"{data['n']} drill(s) registrados", 24, y, 18, (240, 240, 240), fonts, True)
    y += 28
    r = data.get("reto")
    if r:
        _put(img, r["texto"] + (" · CUMPLIDO" if r.get("cumplido") else " · pendiente"), 24, y, 16,
             (120, 220, 120) if r.get("cumplido") else (0, 200, 255), fonts)
    y += 30
    cols, cw, chh, gap = 3, 400, 150, 12
    for i, e in enumerate(data["drills"]):
        cx = 24 + (i % cols) * (cw + gap); cy = y + (i // cols) * (chh + gap)
        cv2.rectangle(img, (cx, cy), (cx + cw, cy + chh), (42, 40, 38), -1)
        cv2.rectangle(img, (cx, cy), (cx + cw, cy + chh), (80, 80, 80), 1)
        _put(img, _fit(f"{e['habilidad']} · {e['titulo']}", cw - 20, 16, fonts), cx + 10, cy + 6, 16, (245, 245, 245), fonts, True)
        b = e.get("best")
        sx = cx + 10 + draw_stars(img, cx + 10, cy + 30, e["estrellas"], r=7, gap=3)
        up = "" if e["dificultad"] == ent.TIERS[-1] else f" · {e['racha']}/{e['need']} para subir"
        _put(img, _fit(f"{ent.TIER_TXT[e['dificultad']]}{up} · {e['n']} ses." + (f" · récord {b['puntuacion']}" if b else ""),
                       cw - (sx - cx) - 14, 14, fonts), sx + 6, cy + 29, 14, (210, 210, 210), fonts)
        _put(img, "puntuación", cx + 10, cy + 52, 14, (80, 200, 80), fonts)
        sparkline(img, e["scores"], cx + 10, cy + 72, cw - 20, 34, (80, 200, 80))
        tt = e["tiempos"]
        _put(img, _fit("tiempo (s) completados" + (f": último {tt[-1]:.0f} · mejor {min(tt):.0f}" if tt else ": —"), cw - 20, 14, fonts),
             cx + 10, cy + 110, 14, (200, 180, 80), fonts)
        if tt:
            sparkline(img, [-v for v in tt], cx + 10, cy + 130, cw - 20, 14, (200, 180, 80), vmax=-min(tt) + 1, vmin=-max(tt) - 1, dots=False)
    ny = y + ((len(data["drills"]) + cols - 1) // cols) * (chh + gap)
    # procedimientos (progreso.csv) + medallas
    if ny + 60 < h:
        _put(img, "Procedimientos (puntuación de progreso.csv)", 24, ny, 16, (220, 220, 220), fonts, True)
        sparkline(img, data.get("procedimientos") or [], 24, ny + 22, 380, 30, (80, 180, 255))
        if not data.get("procedimientos"):
            _put(img, "sin sesiones", 30, ny + 28, 14, (150, 150, 150), fonts)
    mx = 440
    _put(img, "Medallas", mx, ny, 16, (220, 220, 220), fonts, True)
    for j, (_mid, name, desc, got) in enumerate(data["medallas"]):
        px = mx + (j % 2) * 400; py = ny + 22 + (j // 2) * 20
        if py + 18 > h:
            break
        cv2.circle(img, (px + 7, py + 9), 6, GOLD if got else GREY, -1 if got else 1, cv2.LINE_AA)
        _put(img, _fit(f"{name}: {desc}", 380, 14, fonts), px + 18, py + 1, 14, (230, 230, 230) if got else (140, 140, 140), fonts)


def render_instructor(img, rows, fonts, hits, sel=None):
    """Pantalla «Instructor» (pestaña 3): tabla comparativa de todos los alumnos del CSV local."""
    import cv2
    from .menu import _fit, _put
    h, w = img.shape[:2]
    y = 96
    _put(img, "Comparativa de alumnos (media de las 5 últimas sesiones por drill; — = sin datos)", 24, y, 18, (240, 240, 240), fonts, True)
    y += 30
    ids = ent.drill_ids(); labels = dict(ent.SKILLS)
    xs = [24, 210, 330]
    head = ["Alumno", "Rango", "Estr."] + [labels.get(d, d) for d in ids] + ["Proced.", "Ses.", "Última"]
    colx = xs + [380 + 105 * i for i in range(len(ids))] + [380 + 105 * len(ids), 380 + 105 * len(ids) + 90, 380 + 105 * len(ids) + 150]
    for t, x in zip(head, colx):
        _put(img, t, x, y, 14, (180, 200, 255), fonts, True)
    y += 24
    if not rows:
        _put(img, "Sin alumnos con nombre en sessions/entrenamiento.csv ni progreso.csv.", 24, y, 16, (170, 170, 170), fonts)
        return
    for i, r in enumerate(rows):
        if y + 22 > h - 10:
            _put(img, f"… y {len(rows) - i} alumno(s) más", 24, y, 14, (170, 170, 170), fonts); break
        on = sel is not None and i == sel
        if on or i % 2 == 0:
            cv2.rectangle(img, (18, y - 2), (w - 18, y + 20), (60, 52, 40) if on else (38, 36, 34), -1)
        vals = [_fit(r["alumno"], 180, 14, fonts), ent.TIER_TXT.get(r["rango"], ""), str(r["estrellas"])]
        vals += ["—" if r["drills"].get(d) is None else f"{r['drills'][d]:.0f}" for d in ids]
        vals += ["—" if r["proc_media"] is None else f"{r['proc_media']:.0f}", f"{r['n_drills']}+{r['n_proc']}", r["ultima"]]
        for t, x in zip(vals, colx):
            _put(img, t, x, y, 14, (225, 225, 225), fonts)
        hits.append((18, y - 2, w - 18, y + 20, "alumno", r["alumno"]))
        y += 24
    _put(img, "Clic en un alumno = ver sus habilidades (pestaña 2). Datos locales de este equipo; sin cuentas.", 24, h - 26, 14,
         (150, 150, 150), fonts)
