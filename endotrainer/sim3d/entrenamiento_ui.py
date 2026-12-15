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
        _put(out, s["siguiente_recomendado"] + "  (recomendado)", x, y, 16, (210, 210, 210), F); y += sc(28)
    _put(out, "Consejos (de lo medido)", x, y, 18, (240, 240, 240), F, True); y += sc(26)
    for tip in (s.get("consejos") or [])[:4]:
        _put(out, "· " + tip, x, y, 16, (215, 215, 215), F); y += sc(22)
    yb = y1 - sc(64)
    _put(out, "Puntuación orientativa estilo FLS (APROXIMADO, no validada; no es métrica clínica)", x, yb, 14, (160, 160, 160), F)
    acts = "   ·   ".join(f"{kk} = {t}" for kk, t, _ in summary_actions(s))
    _put(out, acts, x, yb + sc(24), 18, (240, 240, 240), F, True)
    return out


def draw_lock(img, x, y, s=14, col=(120, 120, 255)):
    """Candado dibujado con formas (las fuentes del sistema no siempre traen el símbolo)."""
    import cv2
    cv2.rectangle(img, (x, y + s // 2), (x + s, y + s + s // 3), col, -1)
    cv2.ellipse(img, (x + s // 2, y + s // 2), (s // 3, s // 2 - 1), 0, 180, 360, col, 2, cv2.LINE_AA)
    cv2.line(img, (x + s // 3, y + s // 2), (x + s // 3, y + s // 2 - 2), col, 2)
    cv2.line(img, (x + s - s // 3, y + s // 2), (x + s - s // 3, y + s // 2 - 2), col, 2)


def drill_card(img, c, x, y, cw, ch, on, fonts):
    """Tarjeta compacta del grupo «Calentamiento» del menú."""
    import cv2
    from .menu import _fit, _put
    rec = c.get("recommended") or c.get("recommended_drill")
    locked = bool(c.get("locked", False)) if "locked" in c else not c.get("unlocked", True)    # 1.3.47: bloqueo obligatorio
    bg = (50, 42, 24) if rec else ((34, 33, 32) if locked else (42, 40, 38))
    border = (0, 210, 255) if on else ((0, 180, 255) if rec else (80, 80, 80))
    cv2.rectangle(img, (x, y), (x + cw, y + ch), bg, -1)
    cv2.rectangle(img, (x, y), (x + cw, y + ch), border, 2 if (on or rec) else 1)
    if rec:
        cv2.rectangle(img, (x, y), (x + 8, y + ch), (0, 180, 255), -1)
    _put(img, _fit(f"{c['key']}  {c['title']}", cw - 24, 16, fonts), x + 14, y + 4, 16, (160, 160, 160) if locked else (245, 245, 245), fonts, True)
    sx = x + 14 + (0 if locked else draw_stars(img, x + 14, y + 27, int(c.get("stars") or 0), r=7, gap=3))
    txt = ent.TIER_TXT.get(c.get("tier"), "") + (f" · récord {c['best']}" if c.get("best") is not None else "")
    if locked:
        draw_lock(img, x + 14, y + 25, 13)
        txt = "requiere ≥2★ en " + (c.get("after") or "el anterior")
        sx = x + 26
    elif "locked" in c and not c.get("unlocked", True):
        txt = "libre · " + txt        # instructor lo dejó abierto antes de cumplir el criterio
    _put(img, _fit(txt, cw - (sx - x) - 10, 14, fonts), sx + 6, y + 26, 14, (150, 150, 150) if locked else (210, 210, 210), fonts)


def render_skills(img, data, fonts, hits):
    """Pantalla «Habilidades» (Mi progreso, pestaña 2): rango, racha, reto, medallas y curva por habilidad.
    UI: rejilla de 4 columnas con tarjetas compactas y títulos en hasta 2 líneas (ancho medido), para que los 11 drills
    y las medallas quepan completos en 720 px (antes: 3 columnas de 166 px; la 4.ª fila y las medallas se salían)."""
    import cv2
    from .menu import _fit, _put, _wrap, _text_w
    h, w = img.shape[:2]
    y = 96
    _put(img, f"Rango de calentamiento: {ent.TIER_TXT.get(data['rango'], data['rango'])}  ·  racha {data['racha']} día(s)  ·  "
              f"{data['n']} drill(s) registrados", 24, y, 18, (240, 240, 240), fonts, True)
    y += 28
    r = data.get("reto")
    if r:
        _put(img, r["texto"] + (" · CUMPLIDO" if r.get("cumplido") else " · pendiente"), 24, y, 16,
             (120, 220, 120) if r.get("cumplido") else (0, 200, 255), fonts)
    y += 28
    n = len(data["drills"])
    cols = 4 if n > 6 else 3
    gap = 10
    cw = (w - 48 - (cols - 1) * gap) // cols
    rows = max(1, (n + cols - 1) // cols)
    foot = 92                                   # procedimientos + medallas (hasta 4 filas)
    chh = max(96, min(166, (h - 10 - foot - y - (rows - 1) * gap) // rows))
    k = chh / 166.0
    tsz = 14 if cw < 360 else 16
    for i, e in enumerate(data["drills"]):
        cx = 24 + (i % cols) * (cw + gap); cy = y + (i // cols) * (chh + gap)
        cv2.rectangle(img, (cx, cy), (cx + cw, cy + chh), (42, 40, 38), -1)
        cv2.rectangle(img, (cx, cy), (cx + cw, cy + chh), (80, 80, 80), 1)
        tl, _ = _wrap(f"{e['habilidad']} · {e['titulo']}", cw - 20 - (18 if not e.get("abierto", True) else 0), tsz, fonts, 2)
        tlh = tsz + 3
        for j, ln in enumerate(tl):
            _put(img, ln, cx + 10, cy + 4 + j * tlh, tsz, (245, 245, 245), fonts, True)
        y1 = cy + 4 + 2 * tlh + 2                  # fila de estrellas (siempre bajo 2 líneas de título: alineada)
        b = e.get("best")
        sx = cx + 10 + draw_stars(img, cx + 10, y1 + 1, e["estrellas"], r=6, gap=3)
        up = "" if e["dificultad"] == ent.TIERS[-1] else f" · {e['racha']}/{e['need']} para subir"
        _put(img, _fit(f"{ent.TIER_TXT[e['dificultad']]}{up} · {e['n']} ses." + (f" · récord {b['puntuacion']}" if b else ""),
                       cx + cw - sx - 12, 13, fonts), sx + 6, y1, 13, (210, 210, 210), fonts)
        sn = e.get("siguiente_nivel") or {}
        bottom_txt = 16 if sn.get("siguiente") else 2
        ys = y1 + 17                               # puntuación
        t_top = cy + chh - bottom_txt - 15         # línea de tiempo
        sp_top = ys + 15
        sp_h = max(8, t_top - 3 - sp_top)
        _put(img, "puntuación", cx + 10, ys, 12, (80, 200, 80), fonts)
        sparkline(img, e["scores"], cx + 10, sp_top, cw - 20, sp_h, (80, 200, 80))
        tt = e["tiempos"]
        _put(img, _fit("tiempo (s) completados" + (f": último {tt[-1]:.0f} · mejor {min(tt):.0f}" if tt else ": —"), cw - 20, 12, fonts),
             cx + 10, t_top, 12, (200, 180, 80), fonts)
        if sn.get("siguiente"):
            off = 16 if sn.get("bloqueado") else 0
            yb = cy + chh - 16
            if sn.get("bloqueado"):
                draw_lock(img, cx + 10, yb + 1, 10)
            snt = sn["texto"]
            if _text_w(snt, 12, fonts) > cw - 20 - off:
                snt = snt.replace("ses. con ", "ses. ")
            ssz = 12 if _text_w(snt, 12, fonts) <= cw - 20 - off else 11
            _put(img, _fit(snt, cw - 20 - off, ssz, fonts), cx + 10 + off, yb, ssz,
                 (130, 130, 255) if sn.get("bloqueado") else (120, 220, 120), fonts)
        if not e.get("abierto", True):
            draw_lock(img, cx + cw - 22, cy + 6, 12)
    ny = y + rows * (chh + gap)
    # procedimientos (progreso.csv) + medallas
    if ny + 50 < h:
        _put(img, "Procedimientos (progreso.csv)", 24, ny, 15, (220, 220, 220), fonts, True)
        sparkline(img, data.get("procedimientos") or [], 24, ny + 22, 300, min(30, h - ny - 26), (80, 180, 255))
        if not data.get("procedimientos"):
            _put(img, "sin sesiones", 30, ny + 28, 14, (150, 150, 150), fonts)
    mx = 350
    med = data["medallas"]
    mcols = 3 if len(med) > 4 else 2
    mcw = (w - 16 - mx) // mcols
    if mcols == 3 and max([_text_w(f"{m[1]}: {m[2]}", 13, fonts) for m in med] or [0]) > mcw - 24:
        mcols = 2; mx = 350; mcw = (w - 16 - mx) // mcols
    _put(img, "Medallas", mx, ny, 15, (220, 220, 220), fonts, True)
    for j, (_mid, name, desc, got) in enumerate(med):
        px = mx + (j % mcols) * mcw; py = ny + 19 + (j // mcols) * 16
        if py + 15 > h:
            break
        cv2.circle(img, (px + 7, py + 7), 5, GOLD if got else GREY, -1 if got else 1, cv2.LINE_AA)
        _put(img, _fit(f"{name}: {desc}", mcw - 24, 13, fonts), px + 18, py, 13, (230, 230, 230) if got else (140, 140, 140), fonts)


def render_instructor(img, rows, fonts, hits, sel=None, msg=None):
    """Pantalla «Instructor» (pestaña 3): tabla comparativa de TODOS los alumnos de los CSV locales (con ventana
    desplazable alrededor del seleccionado), dificultad actual por drill (E/R/C), drills abiertos y botón Libre."""
    import cv2
    from .menu import _fit, _put
    h, w = img.shape[:2]
    y = 96
    _put(img, "Todos los alumnos · media de las 5 últimas sesiones por drill y dificultad actual (E estudiante · R residente · C cirujano; — = sin datos)",
         24, y, 15, (240, 240, 240), fonts, True)
    y += 28
    ids = ent.drill_ids(); labels = dict(ent.SKILLS)
    # UI: columnas con ancho MEDIDO (cabecera y contenido) que se reparten el ancho disponible; antes el paso fijo de
    # 98 px dejaba fuera «Anillos», «Proced.», «Ses.», «Última», «Abiertos» y el botón «Libre» con 11 drills.
    from .menu import _text_w
    head = ["Alumno", "Rango", "Estr."] + [labels.get(d, d) for d in ids] + ["Proced.", "Ses.", "Última", "Abiertos", "Libre"]
    cw_ = [max(_text_w(t, 14, fonts), m) for t, m in zip(head, [150, 76, 34] + [44] * len(ids) + [52, 50, 84, 60, 58])]
    avail = (w - 24) - 24
    extra = max(0, avail - sum(cw_) - 10 * len(cw_))
    colx, x = [], 24
    for cwid in cw_:
        colx.append(x); x += cwid + 10 + extra / len(cw_)
    if x - extra / len(cw_) > w - 16:          # aun así no cabe: paso proporcional
        k = avail / (x - 24); colx = [24 + (c - 24) * k for c in colx]
    colx = [int(c) for c in colx]
    for t, x in zip(head, colx):
        _put(img, t, x, y, 14, (180, 200, 255), fonts, True)
    y += 24
    if not rows:
        _put(img, "Sin alumnos con nombre en sessions/entrenamiento.csv ni progreso.csv.", 24, y, 16, (170, 170, 170), fonts)
        return
    rh = 24
    room = max(1, (h - 44 - y - (40 if msg else 0)) // rh)
    first = 0
    if sel is not None and len(rows) > room:
        first = min(max(0, sel - room // 2), len(rows) - room)
    for i in range(first, min(len(rows), first + room)):
        r = rows[i]
        on = sel is not None and i == sel
        if on or i % 2 == 0:
            cv2.rectangle(img, (18, y - 2), (w - 18, y + 20), (60, 52, 40) if on else (38, 36, 34), -1)
        if on:
            cv2.rectangle(img, (18, y - 2), (w - 18, y + 20), (0, 200, 255), 1)
        vals = [_fit(r["alumno"], 160, 14, fonts), ent.TIER_TXT.get(r["rango"], ""), str(r["estrellas"])]
        for d in ids:
            sc = r["drills"].get(d); t = (r.get("tiers") or {}).get(d, "")
            vals.append("—" if sc is None else f"{sc:.0f}  {t[:1].upper()}")
        vals += ["—" if r["proc_media"] is None else f"{r['proc_media']:.0f}", f"{r['n_drills']}+{r['n_proc']}", r["ultima"],
                 f"{r.get('abiertos', 0)}/{r.get('drills_total', len(ids))}"]
        for t, x in zip(vals, colx):
            _put(img, t, x, y, 14, (225, 225, 225), fonts)
        bx = colx[-1]
        cv2.rectangle(img, (bx, y), (bx + 56, y + 19), (60, 150, 60) if r.get("libre") else (60, 60, 60), -1 if r.get("libre") else 1)
        _put(img, "SÍ" if r.get("libre") else "no", bx + 18, y + 1, 14, (255, 255, 255) if r.get("libre") else (150, 150, 150), fonts, bool(r.get("libre")))
        hits.append((bx, y, bx + 56, y + 19, "libre", r["alumno"]))
        hits.append((18, y - 2, bx - 6, y + 20, "alumno", r["alumno"]))
        y += rh
    if len(rows) > room:
        _put(img, f"alumnos {first + 1}-{min(len(rows), first + room)} de {len(rows)} (↑/↓ para desplazarte)", w - 360, 70, 13, (170, 170, 170), fonts)
    if msg:
        cv2.rectangle(img, (16, h - 74), (w - 16, h - 42), (40, 70, 40), -1)
        _put(img, _fit(msg, w - 56, 16, fonts), 28, h - 68, 16, (230, 255, 230), fonts, True)
    _put(img, "Libre = todos los drills abiertos y dificultad sin tope (el instructor decide; sin cuentas: datos locales de este equipo). "
              "Clic en el alumno = habilidades.", 24, h - 26, 13, (150, 150, 150), fonts)
