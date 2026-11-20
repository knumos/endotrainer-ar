"""Menú gráfico de procedimientos N0–N4 (OpenCV) e identidad del alumno (sin cuentas).

Las teclas del menú de consola (1–6, A, B, C, E–N) siguen siendo atajos: pulsar una abre ese
modo. Enter inicia el destacado; P abre «Mi progreso»; 0 o F2 edita el nombre; Esc sale.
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
    if state.get("screen") == "progress":
        if kc in (27, ord("q"), ord("Q"), ord("b"), ord("B")):
            state["screen"] = "menu"
        elif kc in (ord("p"), ord("P")):
            state["screen"] = "menu"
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
        cur = (cur - 1) % len(flat)
    elif arrow == "right":
        cur = (cur + 1) % len(flat)
    elif arrow == "up":
        cur = (cur - _cols(groups)) % len(flat)
    elif arrow == "down":
        cur = (cur + _cols(groups)) % len(flat)
    elif kc in (13, 10):
        c = flat[cur]
        return state, {"action": "start", "procedure": c["id"], "alumno": state.get("alumno", "")}
    else:
        ch = chr(kc).upper() if 32 <= kc < 127 else ""
        for c in flat:
            if c["key"].upper() == ch:
                return state, {"action": "start", "procedure": c["id"], "alumno": state.get("alumno", "")}
        state["cursor"] = cur
        return state, None
    state["cursor"] = cur
    return state, None


def _cols(groups):
    return 5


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
                return {s: ImageFont.truetype(p, s) for s in (14, 16, 18, 22, 28)}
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
    _put(img, "Tecla = atajo  ·  Enter = iniciar destacado  ·  P = mi progreso  ·  0 = nombre  ·  Esc = salir",
         24, 58, 14, (160, 160, 160), fonts)
    hits.append((20, 34, 700, 58, "name", None))

    flat = [c for _, _, row in groups for c in row]
    cur = int(state.get("cursor") or 0)
    cols, cw, ch, gap, x0, y = 5, 240, 68, 8, 16, 80
    # recuadros por nivel
    i_flat = 0
    for n, name, row in groups:
        _put(img, name, x0, y, 16, (180, 200, 255), fonts, True)
        y += 18
        for i, c in enumerate(row):
            col = i % cols
            if col == 0 and i:
                y += ch + gap
            x = x0 + col * (cw + gap)
            if y + ch > h - 16:
                break
            rec = c["recommended"]
            on = (i_flat == cur)
            bg = (50, 42, 24) if rec else (42, 40, 38)
            border = (0, 210, 255) if on else ((0, 180, 255) if rec else (80, 80, 80))
            cv2.rectangle(img, (x, y), (x + cw, y + ch), bg, -1)
            cv2.rectangle(img, (x, y), (x + cw, y + ch), border, 2 if (on or rec) else 1)
            if rec:
                cv2.rectangle(img, (x, y), (x + 8, y + ch), (0, 180, 255), -1)
            _put(img, _fit(f"{c['key']}  {c['title']}", cw - 24, 16, fonts), x + 14, y + 4, 16, (245, 245, 245), fonts, True)
            score = f"último {c['score']}" if c["score"] != "" else "sin puntuación"
            ut, uc = _umbral_txt(c["umbral"])
            _put(img, _fit(score, cw - 24, 14, fonts), x + 14, y + 26, 14, (210, 210, 210), fonts)
            _put(img, _fit(ut + (f"  · {c['n']} ses." if c["n"] else ""), cw - 24, 14, fonts), x + 14, y + 44, 14, uc, fonts)
            if rec:
                _put(img, "★ SIGUIENTE", x + 14, y + ch - 16, 14, (0, 200, 255), fonts, True)
            hits.append((x, y, x + cw, y + ch, "card", i_flat))
            i_flat += 1
        y += ch + gap + 4
    return img, hits


def _render_progress(img, state, fonts, hits):
    import cv2
    h, w = img.shape[:2]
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
    for p in data["by_proc"]:
        if y + 36 > h - 16:
            break
        racha = f"{p['racha']}/{p['need']} al umbral"
        sube = " · listo para subir" if p["sube"] else ""
        _put(img, f"{p['id']}: último {p['score'] or '—'}  ·  seg. {p['safety'] or '—'}  ·  {racha}{sube}  · {p['n']} ses.",
             24, y, 14, (0, 200, 255) if p["id"] == data.get("recommended") else (210, 210, 210), fonts)
        # sparkline de puntuación
        xs, ys = p.get("scores") or [], p.get("safeties") or []
        if xs:
            sx0, sy0, sw, sh = 24, y + 18, 280, 16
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
        y += 40
    hits.append((0, 0, w, 90, "back", None))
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
    alumno = resolve_alumno(cfg, alumno)
    groups, rec = cards(history, alumno)
    # cursor en el recomendado
    flat = [c for _, _, row in groups for c in row]
    cur = next((i for i, c in enumerate(flat) if c["recommended"]), 0)
    state = {"screen": "menu", "cursor": cur, "alumno": alumno, "editing": False, "name_buf": alumno,
             "history": history, "progress": None}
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
                state["progress"] = None
                groups, _ = cards(history, state.get("alumno"))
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
                    c = flat[state["cursor"]]
                    return {"action": "start", "procedure": c["id"], "alumno": state.get("alumno", "")}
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
