"""Menú gráfico de procedimientos N0–N4 (OpenCV) e identidad del alumno (sin cuentas).

Las teclas del menú de consola (1–6, A, B, C, E–N) siguen siendo atajos: pulsar una abre ese
modo. Enter inicia el destacado; P abre «Mi progreso»; 0 o F2 edita el nombre; Esc sale.
1.3.46: grupo «Calentamiento» arriba (drills R–V; 1.3.51: R–X; 1.3.52: R–Z; 1.3.53: + D y O, dificultad adaptativa) y «Mi progreso» con pestañas
1 Procedimientos · 2 Habilidades · 3 Instructor (Tab cambia de pestaña).
"""
from __future__ import annotations

import os

import numpy as np

from . import niveles
from .textsafe import MAX_NAME, _alumno_char_ok, clean_alumno

WINDOW = "Endotrainer 3D · menú"


def resolve_alumno(cfg=None, explicit=None):
    """Prioridad: argumento explícito > config.yaml `alumno` > vacío (el llamador pregunta)."""
    if explicit is not None and str(explicit).strip():
        return clean_alumno(explicit)
    if isinstance(cfg, dict):
        return clean_alumno(cfg.get("alumno") or "")
    return ""


def last_by_procedure(history):
    """Última fila por procedimiento, en el orden del historial."""
    out = {}
    for r in history or []:
        pid = r.get("procedimiento")
        if pid:
            out[pid] = r
    return out


def card_stats(history, alumno=None):
    """Por procedimiento: {id: {score, safety, umbral, n, scores}} a partir del historial del alumno."""
    h = niveles.filter_history(history, alumno)
    acc = {}
    for r in h:
        pid = r.get("procedimiento")
        if not pid:
            continue
        e = acc.setdefault(pid, {"n": 0, "scores": [], "safeties": [], "score": "", "safety": "", "umbral": ""})
        e["n"] += 1
        try:
            e["scores"].append(float(str(r.get("puntuacion") or "").replace(",", ".")))
        except ValueError:
            pass
        try:
            e["safeties"].append(float(str(r.get("seguridad") or "").replace(",", ".")))
        except ValueError:
            pass
        e["score"] = r.get("puntuacion", "")
        e["safety"] = r.get("seguridad", "")
        e["umbral"] = r.get("cumple_umbral", "")
    return acc


def cards(history=None, alumno=None, recommended=None):
    """Tarjetas agrupadas por nivel: [(nivel, nombre_nivel, [card, ...]), ...]."""
    stats = card_stats(history, alumno)
    rec = recommended if recommended is not None else niveles.recommend_from_history(history, alumno)[0]
    groups = []
    for n, name, modes in niveles.levels():
        row = []
        for key, pid, title in modes:
            st = stats.get(pid, {})
            row.append({
                "key": key, "id": pid, "title": title, "nivel": n,
                "score": st.get("score", ""), "safety": st.get("safety", ""),
                "umbral": st.get("umbral", ""), "n": st.get("n", 0),
                "scores": st.get("scores", []), "safeties": st.get("safeties", []),
                "recommended": pid == rec,
            })
        groups.append((n, name, row))
    return groups, rec


DRILL_GROUP = "D"


def drill_group(drill_history=None, alumno=None, today=None):
    """1.3.46: grupo «Calentamiento» (drills FLS en 3D/AR): estrellas, dificultad adaptativa, récord y desbloqueo
    (1.3.47: el bloqueo es OBLIGATORIO por defecto, entrenamiento.progresion.bloqueo_obligatorio; lo salta un alumno
    «libre» del instructor). -> (DRILL_GROUP, nombre, [card, ...])."""
    from . import entrenamiento as ent
    rec = ent.next_drill(drill_history, alumno)
    ids = ent.drill_ids(); row = []
    reto = ent.daily_challenge(drill_history, alumno, today)
    for i, d in enumerate(ids):
        m = ent.meta(d); rows = ent._rows(drill_history, alumno, d); b = ent.best(drill_history, alumno, d)
        row.append({"key": m.get("key", "-"), "id": d, "title": m.get("title", d), "nivel": DRILL_GROUP, "tipo": "drill",
                    "tier": ent.tier_for(drill_history, alumno, d), "stars": max((ent._stars(r) for r in rows), default=0),
                    "best": None if b is None else b["puntuacion"], "n": len(rows),
                    "unlocked": ent.unlocked(drill_history, alumno, d),
                    "locked": not ent.gate(drill_history, alumno, d)[0], "motivo": ent.gate(drill_history, alumno, d)[1],
                    "libre": ent.mandatory() and ent.is_libre(drill_history, alumno) and not ent.unlocked(drill_history, alumno, d),
                    "after": ent.meta(ids[i - 1]).get("title") if i else None,
                    "reto": bool(reto and reto["drill"] == d and not reto["cumplido"]),
                    "score": "", "safety": "", "umbral": "", "scores": [], "safeties": [],
                    "recommended": False, "recommended_drill": d == rec})
    name = "Calentamiento (drills tipo FLS, dificultad adaptativa) · " + (reto["texto"] + (" (cumplido)" if reto["cumplido"] else "") if reto else "")
    return DRILL_GROUP, name, row


def drilled_today(drill_history, alumno, today=None):
    from datetime import date
    from . import entrenamiento as ent
    today = today or date.today()
    return any(ent._day(r) == today for r in ent._rows(drill_history, alumno))


def progress_data(history=None, alumno=None, limit=12):
    """Datos de la pantalla «Mi progreso»: sesiones recientes, tendencia por modo, subida de nivel."""
    h = niveles.filter_history(history, alumno)
    rec_id, rec_txt = niveles.recommend_from_history(h, None)
    stats = card_stats(h, None)
    by_proc = []
    for pid in niveles.route():
        st = stats.get(pid)
        if not st:
            continue
        k = niveles.consecutive_ok(pid, h)
        need = int(niveles._g().get("niveles", {}).get("progresion", {}).get("sesiones_consecutivas", 2))
        by_proc.append({
            "id": pid, "n": st["n"], "score": st["score"], "safety": st["safety"],
            "umbral": st["umbral"], "scores": st["scores"], "safeties": st["safeties"],
            "racha": k, "need": need, "sube": k >= need,
        })
    return {
        "alumno": (alumno or "").strip() or "(sin nombre)",
        "recent": list(h[-limit:]),
        "by_proc": by_proc,
        "recommended": rec_id,
        "recommend_txt": rec_txt,
        "n_sessions": len(h),
    }


def handle_key(key, state, groups):
    """Aplica una tecla (código cv2.waitKey & 0xFF) al estado del menú.

    state: {screen, cursor, alumno, editing, name_buf, action, procedure}
    Devuelve el estado (mutado) y, si hay que salir del bucle, un dict resultado
    ({action, procedure, alumno}) o None para seguir.
    """
    if key in (-1, None):
        return state, None
    kc = key & 0xFF if key >= 0 else key
    if state.get("editing"):
        return _edit_key(kc, state)
    if state.get("msg") and not (state.get("screen") == "progress" and kc in (ord("l"), ord("L"))):
        state.pop("msg", None)                          # el aviso (bloqueado / libre) dura hasta la siguiente tecla
    if state.get("screen") == "progress":
        if kc in (27, ord("q"), ord("Q"), ord("b"), ord("B")):
            state["screen"] = "menu"
        elif kc in (ord("p"), ord("P")):
            state["screen"] = "menu"
        elif kc == 9:                                   # Tab: Procedimientos -> Habilidades -> Instructor
            state["tab"] = TABS[(TABS.index(state.get("tab") or TABS[0]) + 1) % len(TABS)]
        elif kc in (ord("1"), ord("2"), ord("3")):
            state["tab"] = TABS[kc - ord("1")]
            if state["tab"] == "hab":
                state["ver_alumno"] = None; state["skills"] = None
        elif state.get("tab") == "inst":
            arrow = _arrow(key); rows = state.get("inst_rows") or []
            if arrow in ("up", "down") and rows:
                state["inst_sel"] = (int(state.get("inst_sel") or 0) + (1 if arrow == "down" else -1)) % len(rows)
            elif kc in (13, 10) and rows:
                state["ver_alumno"] = rows[int(state.get("inst_sel") or 0) % len(rows)]["alumno"]
                state["tab"] = "hab"; state["skills"] = None
            elif kc in (ord("l"), ord("L")) and rows:       # 1.3.47: instructor alterna «libre» del alumno elegido
                toggle_libre(state, rows[int(state.get("inst_sel") or 0) % len(rows)]["alumno"])
        return state, None
    # pantalla menú
    if kc in (27, ord("q"), ord("Q")):
        return state, {"action": "quit", "procedure": "", "alumno": state.get("alumno", "")}
    if kc in (ord("p"), ord("P")):
        state["screen"] = "progress"
        return state, None
    if kc == ord("0"):
        state["editing"] = True
        state["name_buf"] = state.get("alumno", "")
        return state, None
    flat = [c for _, _, row in groups for c in row]
    if not flat:
        return state, None
    cur = int(state.get("cursor") or 0) % len(flat)
    arrow = _arrow(key)
    if arrow == "left":
        cur = _nav_move(cur, "left", len(flat), groups)
    elif arrow == "right":
        cur = _nav_move(cur, "right", len(flat), groups)
    elif arrow == "up":
        cur = _nav_move(cur, "up", len(flat), groups)
    elif arrow == "down":
        cur = _nav_move(cur, "down", len(flat), groups)
    elif kc in (13, 10):
        return _start(flat[cur], state)
    else:
        ch = chr(kc).upper() if 32 <= kc < 127 else ""
        for c in flat:
            if c["key"].upper() == ch:
                return _start(c, state)
        state["cursor"] = cur
        return state, None
    state["cursor"] = cur
    return state, None


def toggle_libre(state, alumno):
    """Instructor: alterna el modo «libre» de un alumno (todos los drills abiertos y dificultad forzada sin tope),
    lo guarda en sessions/entrenamiento_desbloqueos.csv y refresca los datos de la pantalla."""
    from . import entrenamiento as ent
    sd = state.get("sessions_dir")
    if not sd:
        state["msg"] = "Sin carpeta de sesiones: no se puede guardar el desbloqueo"
        return state
    libre = ent.is_libre(state.get("drill_history") or [], alumno)
    ok, txt = ent.set_libre(sd, alumno, not libre)
    state["msg"] = txt
    if ok:
        state["drill_history"] = ent.read_csv(os.path.join(sd, ent.CSV_NAME))
        state["inst_rows"] = None; state["skills"] = None
    return state


def _nav_move(cur, direction, n, groups):
    """UI: flechas según la geometría del último menú dibujado (columnas de alto variable). Sin geometría (menú aún no
    dibujado) se mantiene el comportamiento anterior: izquierda/derecha ±1, arriba/abajo ±5."""
    pos = NAV.get("pos") if NAV.get("screen") == "menu" else None
    if not pos or cur not in pos or len(pos) < n:
        if direction == "left":
            return (cur - 1) % n
        if direction == "right":
            return (cur + 1) % n
        return (cur + (-1 if direction == "up" else 1) * _cols(groups)) % n
    x0, y0, x1, y1 = pos[cur]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    best, bd = None, None
    for i, (a0, b0, a1, b1) in pos.items():
        if i == cur or i >= n:
            continue
        ox, oy = (a0 + a1) / 2, (b0 + b1) / 2
        if direction == "up" and oy >= cy - 2:
            continue
        if direction == "down" and oy <= cy + 2:
            continue
        if direction == "left" and (ox >= cx - 2 or abs(oy - cy) > max(y1 - y0, b1 - b0)):
            continue
        if direction == "right" and (ox <= cx + 2 or abs(oy - cy) > max(y1 - y0, b1 - b0)):
            continue
        d = (abs(oy - cy) + 0.3 * abs(ox - cx)) if direction in ("up", "down") else (abs(ox - cx) + 2 * abs(oy - cy))
        if bd is None or d < bd:
            best, bd = i, d
    if best is not None:
        return best
    if direction in ("left", "right"):
        return (cur + (-1 if direction == "left" else 1)) % n
    same = [i for i, (a0, b0, a1, b1) in pos.items() if i < n and a0 < cx < a1]
    if same:
        same.sort(key=lambda i: pos[i][1])
        return same[-1] if direction == "up" else same[0]
    return cur


def _cols(groups):
    return NAV.get("cols", 5)


def _start(card, state):
    """Inicia un procedimiento/drill. 1.3.47: un drill BLOQUEADO no arranca: deja el motivo en state['msg']."""
    if card.get("locked"):
        state["msg"] = card.get("motivo") or "Drill bloqueado"
        return state, None
    state.pop("msg", None)
    return state, {"action": "start", "procedure": card["id"], "alumno": state.get("alumno", "")}


TABS = ("proc", "hab", "inst")
TAB_TXT = {"proc": "1 Procedimientos", "hab": "2 Habilidades", "inst": "3 Instructor"}


# Códigos de flecha de waitKeyEx (Windows / X11). Nunca se usan 81-84 solos: chocan con Q/R/S/T y con teclas de procedimiento.
_ARROW = {2424832: "left", 2555904: "right", 2490368: "up", 2621440: "down",
          65361: "left", 65363: "right", 65362: "up", 65364: "down"}


def _arrow(key):
    if key is None or key < 0:
        return None
    if key in _ARROW:
        return _ARROW[key]
    if key > 255 and (key & 0xFF) in (81, 82, 83, 84) and (key >> 8):
        return {81: "left", 82: "up", 83: "right", 84: "down"}[key & 0xFF]
    return None



def _edit_key(kc, state):
    buf = list(state.get("name_buf") or "")
    if kc in (13, 10):
        state["alumno"] = clean_alumno("".join(buf))
        state["editing"] = False
        return state, None
    if kc == 27:
        state["editing"] = False
        return state, None
    if kc in (8, 127):
        if buf:
            buf.pop()
    elif 32 <= kc < 127 and len(buf) < MAX_NAME:
        ch = chr(kc)
        # Cosmético: no mostrar espacio, punto ni guion mientras el buffer está vacío
        # (clean_alumno los quitaría al confirmar).
        if not buf and ch in " .-":
            pass
        elif _alumno_char_ok(ch, after_accepted=bool(buf)):
            buf.append(ch)
    state["name_buf"] = "".join(buf)
    return state, None


def _font():
    try:
        from PIL import ImageFont
        for p in ("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                  "/System/Library/Fonts/Supplemental/Arial.ttf"):
            if os.path.exists(p):
                return {s: ImageFont.truetype(p, s) for s in (11, 12, 13, 14, 15, 16, 18, 22, 28)}   # UI: 11-13/15 para listas densas
    except Exception:
        pass
    return None


def _text_w(text, size, fonts):
    if fonts is None:
        return max(1, int(len(text or "") * (8 if size <= 16 else 12)))
    f = fonts[size] if size in fonts else fonts[min(fonts, key=lambda s: abs(s - size))]
    return int(f.getlength(text or ""))


def _fit(text, max_px, size, fonts):
    text = text or ""
    if _text_w(text, size, fonts) <= max_px:
        return text
    ell = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _text_w(text[:mid] + ell, size, fonts) <= max_px:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo] + ell) if lo else ell


def _put(img, text, x, y, size, bgr, fonts, bold=False):
    import cv2
    if fonts is None:
        cv2.putText(img, _ascii(text), (int(x), int(y) + size), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 if size <= 16 else 0.6, bgr, 1 + int(bold), cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw
    f = fonts[size] if size in fonts else fonts[min(fonts, key=lambda s: abs(s - size))]
    if not text:
        return
    # solo la ROI del texto (antes: copia del lienzo completo BGR<->RGB por cada cadena, ~85 por frame)
    x, y = int(x), int(y)
    H, W = img.shape[:2]
    bx0, by0, bx1, by1 = f.getbbox(text)
    x0, y0 = max(0, x + int(bx0) - 2), max(0, y + int(by0) - 2)
    x1, y1 = min(W, x + int(bx1) + 3), min(H, y + int(by1) + 3)
    if x1 <= x0 or y1 <= y0:
        return
    sub = img[y0:y1, x0:x1]
    im = Image.fromarray(np.ascontiguousarray(sub[:, :, ::-1]))
    ImageDraw.Draw(im).text((x - x0, y - y0), text, font=f, fill=(bgr[2], bgr[1], bgr[0]))
    sub[:] = np.asarray(im)[:, :, ::-1]


def _ascii(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c))


def _umbral_txt(u):
    if u == "si":
        return "umbral sí", (80, 200, 80)
    if u == "no":
        return "umbral no", (40, 160, 255)
    return "sin sesiones", (180, 180, 180)


def render_menu(state, groups, size=(1280, 720)):
    """Pinta el menú o «Mi progreso» sobre un lienzo BGR y devuelve (img, hitboxes).

    hitboxes: lista de (x0,y0,x1,y1, kind, payload) para clics.
    """
    import cv2
    w, h = size
    img = np.full((h, w, 3), 28, np.uint8)
    img[:] = (32, 28, 24)
    fonts = _font()
    hits = []
    if state.get("screen") == "progress":
        return _render_progress(img, state, fonts, hits)
    # cabecera
    alumno = state.get("alumno") or ""
    title = "Endotrainer 3D · elige procedimiento"
    _put(img, title, 24, 10, 22, (240, 240, 240), fonts, True)
    name = f"Alumno: {alumno or '(pulsa 0 para escribir tu nombre o iniciales)'}"
    if state.get("editing"):
        name = f"Alumno: {(state.get('name_buf') or '')}_"
    _put(img, name, 24, 38, 16, (0, 220, 255) if state.get("editing") else (200, 200, 200), fonts)
    has_drills = any(n == DRILL_GROUP for n, _, _ in groups)
    _put(img, "Tecla = atajo" + ("  ·  R–Z, D, O, 7, 8 = calentamiento" if has_drills else "")
         + "  ·  Enter = iniciar destacado  ·  P = mi progreso  ·  0 = nombre  ·  Esc = salir",
         24, 58, 14, (160, 160, 160), fonts)
    hits.append((20, 34, 700, 58, "name", None))

    return _render_menu_list(img, state, groups, fonts, hits)



# ---------------------------------------------------------------------------
# UI (menús): disposición en listas legibles. Antes: rejilla fija de 5 columnas de 240 px (títulos cortados con «…»)
# y 11 drills en UNA fila (~106 px por tarjeta). Ahora: filas-lista agrupadas por categoría, títulos completos en 1-2
# líneas (ancho medido), columnas calculadas según el contenido; las flechas siguen la geometría real.
# ---------------------------------------------------------------------------
# (hasta 1.3.55 los drills iban en una fila, <= 11 tarjetas; ahora van en lista/columnas legibles)
NAV = {"cols": 5, "pos": None, "screen": None}
LAYOUT = {"boxes": []}


def _wrap(text, max_px, size, fonts, max_lines=2):
    """Parte `text` en <= max_lines líneas de <= max_px px (por palabras). Si aun así no cabe, recorta la última
    línea con «…» (último recurso). Devuelve (líneas, recortado)."""
    text = (text or "").strip()
    if _text_w(text, size, fonts) <= max_px:
        return [text], False
    lines, cur = [], ""
    for wd in text.split():
        t = (cur + " " + wd).strip()
        if cur and _text_w(t, size, fonts) > max_px:
            lines.append(cur); cur = wd
        else:
            cur = t
    if cur:
        lines.append(cur)
    if len(lines) <= max_lines:
        return lines, False
    rest = " ".join(lines[max_lines - 1:])
    return lines[:max_lines - 1] + [_fit(rest, max_px, size, fonts)], True


def _lh(size):
    return size + 2


def _drill_meta(c):
    locked = bool(c.get("locked", False)) if "locked" in c else not c.get("unlocked", True)
    if locked:
        return "requiere ≥2★ en " + (c.get("after") or "el anterior"), locked
    from . import entrenamiento as ent
    txt = ent.TIER_TXT.get(c.get("tier"), "") + (f" · récord {c['best']}" if c.get("best") is not None else "")
    if "locked" in c and not c.get("unlocked", True):
        txt = "libre · " + txt
    return txt, locked


def _proc_meta(c):
    score = f"último {c['score']}" if c["score"] != "" else "sin puntuación"
    ut, uc = _umbral_txt(c["umbral"])
    return f"{score}  ·  {ut}" + (f"  ·  {c['n']} ses." if c["n"] else ""), uc


GLH = 15          # alto de la etiqueta de grupo
RGAP = 2          # separación vertical entre filas
PAD = 4           # relleno vertical de cada tarjeta
META_H = 14       # alto de la línea de metadatos (12 px)


def _meta_icon_w(c):
    locked = bool(c.get("locked", False)) if "locked" in c else not c.get("unlocked", True)
    return 15 if locked else 3 * (2 * 6 + 3)


def _drill_meta_lines(c, cw, fonts):
    meta, _ = _drill_meta(c)
    return _wrap(meta, cw - 22 - _meta_icon_w(c) - 6, 12, fonts, 2)[0]


def _row_nl(chunk, cw, size, fonts, drill):
    nl = max(len(_wrap(f"{c['key']}  {c['title']}", cw - 26, size, fonts, 2)[0]) for c in chunk)
    nm = max(len(_drill_meta_lines(c, cw, fonts)) for c in chunk) if drill else 1
    return nl, nm


def _rows_height(row, cols, cw, size, fonts, drill=False):
    """Alto total de las filas de tarjetas de un grupo (sin la etiqueta)."""
    tot = 0
    for i in range(0, len(row), cols):
        nl, nm = _row_nl(row[i:i + cols], cw, size, fonts, drill)
        tot += nl * _lh(size) + nm * META_H + PAD + RGAP
    return tot


def _menu_layout(groups, w, h, fonts, top, bottom):
    """Elige la disposición: tamaño de letra mayor (15..11) que quepa en alto y muestre los títulos completos.
    side = «Calentamiento» en columna izquierda + procedimientos (2 columnas) a la derecha; stack = todo apilado."""
    drill_g = [g for g in groups if g[0] == DRILL_GROUP]
    proc_g = [g for g in groups if g[0] != DRILL_GROUP]
    avail = bottom - top
    gap = 8
    best = None
    for size in (15, 14, 13, 12, 11):
        cands = []
        if drill_g:
            drow = drill_g[0][2]
            dmax = max(_text_w(f"{c['key']}  {c['title']}", size, fonts) for c in drow)
            # ancho: el del título de drill más largo (+margen); el requisito de bloqueo, si no cabe, pasa a 2 líneas
            lw0 = int(max(250, min(dmax + 30, w * 0.34)))
            for lw in sorted({lw0, int(max(250, lw0 - 20))}):
                rx0 = 16 + lw + 12
                rw = w - 16 - rx0
                for pc in (2, 3):
                    cands.append(("side", lw, rx0, rw, pc))
        for pc in (2, 3, 4):
            cands.append(("stack", 0, 16, w - 32, pc))
        for kind, lw, rx0, rw, pc in cands:
            pcw = (rw - (pc - 1) * gap) // pc
            ok = True
            ph = 0
            for n, name, row in proc_g:
                ph += GLH + 2
                for c in row:
                    if _wrap(f"{c['key']}  {c['title']}", pcw - 26, size, fonts, 2)[1]:
                        ok = False
                ph += _rows_height(row, pc, pcw, size, fonts)
            dh = 0
            if drill_g:
                drow = drill_g[0][2]
                if kind == "side":
                    dh = GLH + 2 + _rows_height(drow, 1, lw, size, fonts, True) + 36   # + reto del día (2 líneas)
                    for c in drow:
                        if _wrap(f"{c['key']}  {c['title']}", lw - 26, size, fonts, 2)[1]:
                            ok = False
                    total = max(dh, ph)
                else:
                    dc = 4
                    dcw = (rw - (dc - 1) * gap) // dc
                    dh = GLH + 2 + _rows_height(drow, dc, dcw, size, fonts, True) + 4
                    total = dh + ph
            else:
                total = ph
            if ok and total <= avail:
                best = dict(kind=kind, lw=lw, rx0=rx0, rw=rw, pc=pc, size=size, total=total)
                break
        if best:
            break
    if best is None:
        if drill_g:
            lw = int(w * 0.27); rx0 = 16 + lw + 12
            best = dict(kind="side", lw=lw, rx0=rx0, rw=w - 16 - rx0, pc=2, size=11, total=0)
        else:
            best = dict(kind="stack", lw=0, rx0=16, rw=w - 32, pc=3, size=11, total=0)
    best.update(drill_g=drill_g, proc_g=proc_g)
    return best


def _render_menu_list(img, state, groups, fonts, hits):
    import cv2
    from .entrenamiento_ui import draw_stars, draw_lock
    h, w = img.shape[:2]
    boxes = []
    top = 80
    bottom = h - (56 if state.get("msg") else 8)
    L = _menu_layout(groups, w, h, fonts, top, bottom)
    drill_g, proc_g = L["drill_g"], L["proc_g"]
    size = L["size"]; lh = _lh(size); gap = 8
    flat = [c for _, _, row in groups for c in row]
    cur = int(state.get("cursor") or 0) % max(1, len(flat))
    pos = {}
    side = L["kind"] == "side" and bool(drill_g)

    def frame(c_rec, locked, x, y, cw, rh, on):
        bg = (50, 42, 24) if c_rec else ((34, 33, 32) if locked else (42, 40, 38))
        border = (0, 210, 255) if on else ((0, 180, 255) if c_rec else (80, 80, 80))
        cv2.rectangle(img, (x, y), (x + cw, y + rh), bg, -1)
        cv2.rectangle(img, (x, y), (x + cw, y + rh), border, 2 if (on or c_rec) else 1)
        if c_rec:
            cv2.rectangle(img, (x, y), (x + 6, y + rh), (0, 180, 255), -1)

    def card_proc(c, x, y, cw, rh, idx):
        frame(c["recommended"], False, x, y, cw, rh, idx == cur)
        lines, _ = _wrap(f"{c['key']}  {c['title']}", cw - 26, size, fonts, 2)
        yy = y + 2
        for ln in lines:
            _put(img, ln, x + 14, yy, size, (245, 245, 245), fonts, True); yy += lh
        meta, uc = _proc_meta(c)
        rec = c["recommended"]
        sw = _text_w("★ SIGUIENTE", 12, fonts) + 10 if rec else 0
        _put(img, _fit(meta, cw - 26 - sw, 12, fonts), x + 14, yy + 1, 12, uc, fonts)
        if rec:
            _put(img, "★ SIGUIENTE", x + cw - 10 - _text_w("★ SIGUIENTE", 12, fonts), yy + 1, 12, (0, 200, 255), fonts, True)
        hits.append((x, y, x + cw, y + rh, "card", idx)); boxes.append((x, y, x + cw, y + rh, "card"))
        pos[idx] = (x, y, x + cw, y + rh)

    def card_drill(c, x, y, cw, rh, idx):
        rec = c.get("recommended") or c.get("recommended_drill")
        meta, locked = _drill_meta(c)
        frame(rec, locked, x, y, cw, rh, idx == cur)
        lines, _ = _wrap(f"{c['key']}  {c['title']}", cw - 26, size, fonts, 2)
        yy = y + 2
        for ln in lines:
            _put(img, ln, x + 14, yy, size, (160, 160, 160) if locked else (245, 245, 245), fonts, True); yy += lh
        if locked:
            draw_lock(img, x + 14, yy + 2, 11)
        else:
            draw_stars(img, x + 14, yy + 2, int(c.get("stars") or 0), r=6, gap=3)
        sx = x + 14 + _meta_icon_w(c)
        for ln in _drill_meta_lines(c, cw, fonts):
            _put(img, ln, sx + 6, yy + 1, 12, (150, 150, 150) if locked else (210, 210, 210), fonts); yy += META_H
        if c.get("reto"):
            cv2.rectangle(img, (x + 2, y + rh - 4), (x + cw - 2, y + rh - 2), (120, 220, 120), -1)
        hits.append((x, y, x + cw, y + rh, "card", idx)); boxes.append((x, y, x + cw, y + rh, "card"))
        pos[idx] = (x, y, x + cw, y + rh)

    def label(text, x, y, col):
        _put(img, text, x, y, 15, col, fonts, True)
        boxes.append((x, y, x + _text_w(text, 15, fonts), y + GLH, "label"))

    def draw_rows(row, cols, x0, y, cw, idx, drill):
        for i in range(0, len(row), cols):
            chunk = row[i:i + cols]
            nl, nm = _row_nl(chunk, cw, size, fonts, drill)
            rh = nl * lh + nm * META_H + PAD
            for j, c in enumerate(chunk):
                x = x0 + j * (cw + gap)
                (card_drill if drill else card_proc)(c, x, y, cw, rh, idx); idx += 1
            y += rh + RGAP
        return y, idx

    idx = 0
    y = top
    if drill_g:
        n, name, drow = drill_g[0]
        reto = name.split(" · ", 1)[1] if " · " in name else ""
        if side:
            lw = L["lw"]
            label("Calentamiento (drills tipo FLS)", 16, y, (120, 220, 120))
            y2, idx = draw_rows(drow, 1, 16, y + GLH + 2, lw, idx, True)
            if reto:
                for ln in _wrap(reto, lw - 4, 12, fonts, 2)[0]:
                    if y2 + 15 <= bottom:
                        _put(img, ln, 16, y2 + 2, 12, (120, 220, 120), fonts); y2 += 16
        else:
            label(_fit(name, w - 40, 15, fonts), 16, y, (120, 220, 120))
            dc = 4; dcw = (w - 32 - (dc - 1) * gap) // dc
            y, idx = draw_rows(drow, dc, 16, y + GLH + 2, dcw, idx, True)
            y += 4
    rx0 = L["rx0"] if side else 16
    rw = L["rw"] if side else w - 32
    pc = L["pc"]; pcw = (rw - (pc - 1) * gap) // pc
    yy = top if side else y
    for n, name, row in proc_g:
        label(name, rx0, yy, (180, 200, 255))
        yy, idx = draw_rows(row, pc, rx0, yy + GLH + 2, pcw, idx, False)
    NAV.update(cols=pc, pos=pos, screen="menu")
    LAYOUT["boxes"] = boxes
    LAYOUT["info"] = {k: v for k, v in L.items() if k not in ("drill_g", "proc_g")}
    LAYOUT["bottom_used"] = max([b[3] for b in boxes] or [0])
    if state.get("msg"):
        cv2.rectangle(img, (16, h - 52), (w - 16, h - 14), (30, 30, 120), -1)
        cv2.rectangle(img, (16, h - 52), (w - 16, h - 14), (80, 80, 255), 2)
        _put(img, _fit(state["msg"], w - 56, 17, fonts), 28, h - 44, 17, (235, 235, 255), fonts, True)
    return img, hits

def _tabs(img, state, fonts, hits):
    """1.3.46: pestañas de Mi progreso (arriba a la derecha)."""
    import cv2
    w = img.shape[1]; cur = state.get("tab") or TABS[0]
    x = w - 24
    for t in reversed(TABS):
        tw = 178; x -= tw
        on = t == cur
        cv2.rectangle(img, (x, 14), (x + tw - 8, 44), (70, 58, 36) if on else (44, 42, 40), -1)
        cv2.rectangle(img, (x, 14), (x + tw - 8, 44), (0, 200, 255) if on else (90, 90, 90), 1)
        _put(img, TAB_TXT[t], x + 10, 20, 16, (245, 245, 245) if on else (180, 180, 180), fonts, on)
        hits.append((x, 14, x + tw - 8, 44, "tab", t))


def _render_progress(img, state, fonts, hits):
    import cv2
    h, w = img.shape[:2]
    tab = state.get("tab") or TABS[0]
    if tab in ("hab", "inst"):
        from . import entrenamiento as ent
        from .entrenamiento_ui import render_instructor, render_skills
        dh = state.get("drill_history") or []
        if tab == "hab":
            who = state.get("ver_alumno") or state.get("alumno")
            if state.get("skills") is None:
                state["skills"] = ent.skills_data(dh, who, state.get("history"))
            _put(img, f"Habilidades · {state['skills']['alumno']}", 24, 16, 28, (240, 240, 240), fonts, True)
            _put(img, "Tab o 1/2/3 = pestaña  ·  Esc o P = volver al menú  ·  APROXIMADO (orientativo, no validado)", 24, 56, 14,
                 (170, 170, 170), fonts)
            render_skills(img, state["skills"], fonts, hits)
        else:
            if state.get("inst_rows") is None:
                state["inst_rows"] = ent.instructor_data(dh, state.get("history"))
            _put(img, "Instructor · todos los alumnos", 24, 16, 28, (240, 240, 240), fonts, True)
            _put(img, "↑/↓ elegir · Enter o clic = ver sus habilidades · L = libre/bloqueo del alumno · Tab = pestaña · Esc = menú",
                 24, 56, 14, (170, 170, 170), fonts)
            render_instructor(img, state["inst_rows"], fonts, hits, state.get("inst_sel"), state.get("msg"))
        _tabs(img, state, fonts, hits)
        return img, hits
    data = state.get("progress") or progress_data(state.get("history"), state.get("alumno"))
    _put(img, f"Mi progreso · {data['alumno']}", 24, 16, 28, (240, 240, 240), fonts, True)
    _put(img, f"{data['n_sessions']} sesión(es)  ·  Esc o P = volver al menú", 24, 52, 16, (180, 180, 180), fonts)
    if data.get("recommend_txt"):
        _put(img, data["recommend_txt"], 24, 76, 16, (0, 200, 255), fonts)

    y = 110
    _put(img, "Sesiones recientes", 24, y, 18, (220, 220, 220), fonts, True)
    y += 24
    if not data["recent"]:
        _put(img, "Aún no hay sesiones de este alumno en sessions/progreso.csv.", 24, y, 16, (180, 180, 180), fonts)
        y += 28
    for r in reversed(data["recent"]):
        fecha = (r.get("fecha") or "")[:19].replace("T", " ")
        line = f"{fecha}  ·  {r.get('procedimiento','')}  ·  {r.get('puntuacion','-')}/100  ·  seg. {r.get('seguridad','-')}  ·  umbral {r.get('cumple_umbral') or '—'}"
        _put(img, line, 24, y, 14, (210, 210, 210), fonts)
        y += 20
        if y > 360:
            break

    y = max(y + 16, 390)
    _put(img, "Tendencia por procedimiento (puntuación / seguridad) y subida de nivel (2 sesiones seguidas)",
         24, y, 18, (220, 220, 220), fonts, True)
    y += 26
    # UI: en varias columnas si no cabe en una (antes se cortaba la lista a partir del 7.º procedimiento)
    bp = data["by_proc"]
    tcols = 1
    while tcols < 3 and y + 40 * ((len(bp) + tcols - 1) // tcols) > h - 12:
        tcols += 1
    trows = max(1, (len(bp) + tcols - 1) // tcols)
    trh = 40 if tcols == 1 else max(30, min(40, (h - 12 - y) // trows))
    tcw = (w - 48 - (tcols - 1) * 16) // tcols
    tsz = 14 if tcols == 1 else 13
    for bi, p in enumerate(bp):
        bx = 24 + (bi // trows) * (tcw + 16); by = y + (bi % trows) * trh
        if by + trh - 4 > h - 8:
            continue
        racha = f"{p['racha']}/{p['need']} al umbral"
        sube = " · listo para subir" if p["sube"] else ""
        full = f"{p['id']}: último {p['score'] or '—'}  ·  seg. {p['safety'] or '—'}  ·  {racha}{sube}  · {p['n']} ses."
        if _text_w(full, tsz, fonts) > tcw:
            full = f"{p['id']}: {p['score'] or '—'} · seg. {p['safety'] or '—'} · {p['racha']}/{p['need']}{sube} · {p['n']} ses."
        _put(img, _fit(full, tcw, tsz, fonts),
             bx, by, tsz, (0, 200, 255) if p["id"] == data.get("recommended") else (210, 210, 210), fonts)
        xs, ys = p.get("scores") or [], p.get("safeties") or []
        if xs:
            sx0, sy0, sw, sh = bx, by + tsz + 4, min(280, tcw), max(8, trh - tsz - 8)
            cv2.rectangle(img, (sx0, sy0), (sx0 + sw, sy0 + sh), (50, 50, 50), -1)
            def poly(vals, col):
                if len(vals) == 1:
                    px = sx0 + sw - 2; py = sy0 + sh - 1 - int((max(0, min(100, vals[0])) / 100) * (sh - 2))
                    cv2.circle(img, (px, py), 2, col, -1); return
                pts = []
                for i, v in enumerate(vals[-12:]):
                    px = sx0 + int(i * (sw - 2) / max(1, len(vals[-12:]) - 1))
                    py = sy0 + sh - 1 - int((max(0, min(100, v)) / 100) * (sh - 2))
                    pts.append([px, py])
                cv2.polylines(img, [np.array(pts, np.int32)], False, col, 1, cv2.LINE_AA)
            poly(xs, (80, 200, 80))
            if ys:
                poly(ys, (200, 180, 80))
    hits.append((0, 0, w, 90, "back", None))
    if state.get("drill_history") is not None or "tab" in state:
        _tabs(img, state, fonts, hits)
    return img, hits


def hit_at(hits, x, y):
    for x0, y0, x1, y1, kind, payload in reversed(hits or []):
        if x0 <= x < x1 and y0 <= y < y1:
            return kind, payload
    return None, None


def handle_click(x, y, hits, state, groups):
    """Clic en el menú: selecciona tarjeta (doble lógica: un clic destaca, el llamador puede iniciar)."""
    kind, payload = hit_at(hits, x, y)
    if kind == "card":
        state["cursor"] = int(payload)
        return state, "select"
    if kind == "name":
        state["editing"] = True
        state["name_buf"] = state.get("alumno", "")
        return state, "edit"
    if kind == "back":
        state["screen"] = "menu"
        return state, "back"
    if kind == "tab":
        state["tab"] = payload
        if payload == "hab":
            state["ver_alumno"] = None; state["skills"] = None
        return state, "tab"
    if kind == "alumno":
        state["ver_alumno"] = payload; state["tab"] = "hab"; state["skills"] = None
        return state, "alumno"
    if kind == "libre":
        toggle_libre(state, payload)
        return state, "libre"
    return state, None


def ask_alumno(initial="", get_key=None, size=(640, 220)):
    """Ventana breve para el nombre o iniciales. get_key() si se inyecta (tests); si no, cv2.waitKey.

    Enter confirma, Esc deja el valor inicial (o vacío)."""
    state = {"editing": True, "name_buf": clean_alumno(initial), "alumno": clean_alumno(initial)}
    if get_key is None:
        import cv2
        win = "Endotrainer 3D · alumno"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        while True:
            img = _ask_frame(state, size)
            cv2.imshow(win, img)
            k = cv2.waitKey(0)
            _edit_key(k & 0xFF if k != -1 else -1, state)
            if not state["editing"]:
                break
        cv2.destroyWindow(win)
        return state.get("alumno", "")
    # modo test: se consumen teclas hasta salir de edición
    for k in get_key:
        _edit_key(k if isinstance(k, int) else ord(k), state)
        if not state["editing"]:
            break
    return state.get("alumno", "")


def _ask_frame(state, size):
    import cv2
    w, h = size
    img = np.full((h, w, 3), 32, np.uint8)
    fonts = _font()
    _put(img, "¿Cómo te llamas?", 24, 24, 28, (240, 240, 240), fonts, True)
    _put(img, "Nombre o iniciales (sin cuenta; se guarda en el CSV de progreso).", 24, 64, 16, (180, 180, 180), fonts)
    cv2.rectangle(img, (24, 100), (w - 24, 148), (50, 48, 44), -1)
    cv2.rectangle(img, (24, 100), (w - 24, 148), (0, 200, 255), 2)
    _put(img, (state.get("name_buf") or "") + "_", 36, 112, 22, (230, 230, 230), fonts)
    _put(img, "Enter = continuar   ·   Esc = seguir sin nombre", 24, 168, 14, (160, 160, 160), fonts)
    return img


def run(cfg=None, history_path=None, alumno="", display=True):
    """Abre el menú gráfico. Devuelve {action: start|quit, procedure, alumno}.
    history_path=None -> <sessions_dir de config.yaml>/progreso.csv (misma fuente que app3d.save_report)."""
    if history_path is None:
        from endotrainer.core.recorder import sessions_dir
        history_path = os.path.join(sessions_dir(cfg), "progreso.csv")
    history = niveles.read_history(history_path)
    from . import entrenamiento as ent
    ent.set_local((cfg or {}).get("entrenamiento"))          # 1.3.47: umbrales/bloqueo/corte de config.yaml
    sdir_ = os.path.dirname(history_path) or "."
    drill_history = ent.read_csv(os.path.join(sdir_, ent.CSV_NAME))   # 1.3.46
    alumno = resolve_alumno(cfg, alumno)

    def all_groups(al):
        g, _ = cards(history, al)
        return [drill_group(state["drill_history"], al)] + g if ent.drill_ids() else g
    state = {}
    state.update({"drill_history": drill_history})
    groups = all_groups(alumno)
    # cursor en el recomendado (1.3.46: si hoy aun no hubo calentamiento, en el drill recomendado)
    flat = [c for _, _, row in groups for c in row]
    cur = next((i for i, c in enumerate(flat) if c["recommended"]), 0)
    if not drilled_today(drill_history, alumno):
        cur = next((i for i, c in enumerate(flat) if c.get("recommended_drill")), cur)
    state.update({"screen": "menu", "cursor": cur, "alumno": alumno, "editing": False, "name_buf": alumno,
                  "history": history, "progress": None, "drill_history": drill_history, "tab": TABS[0],
                  "skills": None, "inst_rows": None, "ver_alumno": None, "inst_sel": 0, "sessions_dir": sdir_})
    if not display:
        return state, groups
    import cv2
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)
    box = {"hits": []}

    def on_mouse(ev, x, y, flags, _):
        if ev != cv2.EVENT_LBUTTONUP:
            return
        st, evn = handle_click(x, y, box["hits"], state, groups)
        if evn == "select" and flags & cv2.EVENT_FLAG_LBUTTON:
            # un clic destaca; el segundo Enter inicia (el doble clic se trata como inicio)
            pass
        box["last"] = (evn, x, y, flags)

    cv2.setMouseCallback(WINDOW, on_mouse)
    last_click = None
    try:
        while True:
            if state["screen"] == "progress" and state.get("progress") is None:
                state["progress"] = progress_data(history, state.get("alumno"))
            if state["screen"] == "menu":
                state["progress"] = None; state["skills"] = None; state["inst_rows"] = None
                groups = all_groups(state.get("alumno"))
            img, hits = render_menu(state, groups)
            box["hits"] = hits
            cv2.imshow(WINDOW, img)
            k = cv2.waitKeyEx(20)
            # doble clic = iniciar
            evn = box.pop("last", None)
            if evn and evn[0] == "select":
                now = evn
                if last_click and abs(now[1] - last_click[1]) < 6 and abs(now[2] - last_click[2]) < 6:
                    flat = [c for _, _, row in groups for c in row]
                    _, res = _start(flat[state["cursor"]], state)
                    if res:
                        return res
                last_click = now
            if k == -1:
                continue
            # waitKey a veces entrega flechas en el word alto; se prueban ambos
            _, result = handle_key(k, state, groups)
            if result:
                return result
    finally:
        try:
            cv2.destroyWindow(WINDOW)
        except cv2.error:
            pass
