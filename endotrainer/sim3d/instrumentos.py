"""1.3.51 (Bloque A): selector rapido de instrumento por mano + Freeze de la mano asistente + Hide UI.

NO cambia la pinza fisica (la misma pinza con cintas de color): solo el ROL que el simulador le asigna a cada mano.
  * Roles: Grasper, Maryland, Tijera, Bipolar, Monopolar/Hook, Engrapadora, Succion/Irrigacion.
  * Teclas: i = siguiente instrumento de la mano IZQUIERDA, I = de la DERECHA, e = energia Min/Max,
    f = Freeze de la mano asistente (config instrumentos.mano_asistente, izquierda por defecto), F = Freeze de la otra,
    H = ocultar/mostrar la interfaz (Hide UI). Clic en la barra inferior = cambiar instrumento / Freeze / Hide UI.
  * Freeze (inspirado en LAP Mentor Distal Gastrectomy): congela la pose (punta + mordaza) de esa mano hasta
    desactivarlo; la traccion se mantiene aunque se suelte la pinza real.
    1.3.59: se suelta con otra pulsacion (f/F o la barra) o REAGARRANDO con la pinza real de esa mano: ABRIR y volver a
    CERRAR cerca del punto congelado (a <= freeze_reagarre_mm del rayo de su punta; 0 = en cualquier sitio). Al reagarrar
    la pinza real retoma el tejido sin soltarlo. Nunca se dibuja una pinza: solo una marca pequena en el punto sujeto
    (draw_freeze_markers) y el aviso FREEZE en el HUD y en la barra (tambien con la interfaz oculta).
apply(tools, now) anade a cada pinza 'role' y 'modo_energia' y sustituye la mano congelada por su pose fija. Los
motores legacy ignoran las claves nuevas (mismo comportamiento que 1.3.50)."""
import numpy as np

HANDS = ("izquierda", "derecha")
ROLES = ("grasper", "maryland", "tijera", "bipolar", "monopolar", "engrapadora", "succion")
ROLE_TXT = {"grasper": "Grasper", "maryland": "Maryland", "tijera": "Tijera", "bipolar": "Bipolar",
            "monopolar": "Monopolar/Hook", "engrapadora": "Engrapadora", "succion": "Succión/Irrig.", "clip": "Clip"}
ROLE_CORTO = {"grasper": "GRS", "maryland": "MRY", "tijera": "TIJ", "bipolar": "BIP", "monopolar": "MONO",
              "engrapadora": "GRAP", "succion": "SUC", "clip": "CLIP"}
ENERGIA = {"bipolar": "bipolar", "monopolar": "mono"}
DEFAULT_ROLES = {"izquierda": "grasper", "derecha": "maryland"}
MODOS = ("Max", "Min")
KEYS = {"cycle_izq": "i", "cycle_der": "I", "energia": "e", "freeze_asist": "f", "freeze_otra": "F", "hide_ui": "H"}
HAND_COL = {"izquierda": (255, 230, 0), "derecha": (40, 220, 40)}     # BGR, como el HUD


class InstrumentSelector:
    def __init__(self, cfg=None):
        c = dict(cfg or {})
        self.roles = dict(DEFAULT_ROLES)
        for h in HANDS:
            r = (c.get("roles") or {}).get(h)
            if r in ROLES:
                self.roles[h] = r
        self.assist = c.get("mano_asistente") if c.get("mano_asistente") in HANDS else "izquierda"
        self.modo = {h: "Max" for h in HANDS}
        self.frozen = {}                     # mano -> {"pos", "jaw"} congelada
        self.reagarre_m = max(0.0, float(c.get("freeze_reagarre_mm", 25.0) or 0.0)) / 1000.0   # 1.3.59
        self._real_prev = {}                 # mano congelada -> mordaza de la pinza REAL en el frame anterior
        self.reagarres = 0
        self.hide_ui = False
        self.bar_visible = bool(c.get("barra", True))
        self.indic = {h: {"seal": False, "cut": False} for h in HANDS}
        self.version = 0; self._hits = []; self.cambios = 0
        self.roles_disp = ROLES                 # 1.3.63: + "clip" solo con sim3d_gpu.clip.on (habilitar_clip)

    def habilitar_clip(self):
        """1.3.63 (Anat, OFF por defecto): aplicador de clips como rol mas del ciclo i/I."""
        if "clip" not in self.roles_disp:
            self.roles_disp = ROLES + ("clip",); self.version += 1

    # --- estado
    def role(self, hand):
        return self.roles.get(hand, "grasper")

    def set_role(self, hand, role):
        if hand in HANDS and role in self.roles_disp and self.roles.get(hand) != role:
            self.roles[hand] = role; self.version += 1; self.cambios += 1
        return self.roles.get(hand)

    def cycle(self, hand, step=1):
        rs = self.roles_disp; i = rs.index(self.role(hand))
        return self.set_role(hand, rs[(i + step) % len(rs)])

    def toggle_mode(self, hand=None):
        for h in ([hand] if hand else HANDS):
            self.modo[h] = MODOS[(MODOS.index(self.modo[h]) + 1) % 2]
        self.version += 1
        return dict(self.modo)

    def toggle_freeze(self, hand, tools=None):
        """Congela la pose ACTUAL de la mano (tools[hand]) o la descongela. -> True si quedo congelada."""
        if hand in self.frozen:
            self.frozen.pop(hand); self.version += 1
            return False
        tl = (tools or {}).get(hand)
        if not tl or tl.get("pos") is None:
            return False
        self.frozen[hand] = {"pos": np.asarray(tl["pos"], float).copy(), "jaw": tl.get("jaw")}
        self._real_prev[hand] = tl.get("jaw")
        self.version += 1
        return True

    def _cerca(self, tl, p):
        """1.3.59: la pinza real esta cerca del punto congelado p (distancia al RAYO de su punta, o 3D sin rayo)."""
        if self.reagarre_m <= 0.0:
            return True
        r = tl.get("rayo")
        if r is not None:
            o, d = np.asarray(r[0], float), np.asarray(r[1], float)
            d = d / max(float(np.linalg.norm(d)), 1e-12)
            v = np.asarray(p, float) - o; t = float(v @ d)
            return float(np.linalg.norm(v - t * d)) <= self.reagarre_m
        q = tl.get("pos")
        return q is not None and float(np.linalg.norm(np.asarray(q, float) - np.asarray(p, float))) <= self.reagarre_m

    def _reagarre(self, tools):
        """1.3.59: pinza REAL de una mano congelada que pasa de ABIERTA a CERRADA cerca del punto congelado -> descongela
        (la pinza real retoma el tejido: el motor ve CERRADA -> CERRADA y no suelta el agarre). -> manos liberadas."""
        out = []
        for h in list(self.frozen):
            tl = (tools or {}).get(h)
            if not tl or tl.get("pos") is None:
                continue
            jaw = tl.get("jaw"); prev = self._real_prev.get(h)
            if jaw is not None:
                self._real_prev[h] = jaw
            if prev == "ABIERTA" and jaw == "CERRADA" and self._cerca(tl, self.frozen[h]["pos"]):
                self.frozen.pop(h); self._real_prev.pop(h, None); self.version += 1; self.reagarres += 1
                out.append(h)
        return out

    def toggle_hide_ui(self):
        self.hide_ui = not self.hide_ui; self.version += 1
        return self.hide_ui

    def set_indicators(self, indic):
        """indic {mano: {"seal": bool, "cut": bool}} (lo escribe el ejercicio de energia)."""
        changed = False
        for h in HANDS:
            new = {"seal": bool((indic or {}).get(h, {}).get("seal")), "cut": bool((indic or {}).get(h, {}).get("cut"))}
            if new != self.indic[h]:
                self.indic[h] = new; changed = True
        if changed:
            self.version += 1

    # --- integracion con las pinzas del frame
    def apply(self, tools, now=None):
        """-> nuevo dict de pinzas con role/modo_energia/energia y la mano congelada sustituida por su pose fija."""
        out = {}
        for h, tl in (tools or {}).items():
            out[h] = dict(tl)
        self.liberadas = self._reagarre(tools)     # 1.3.59: reagarre con la pinza real = soltar el Freeze
        for h, fz in self.frozen.items():
            out[h] = {**out.get(h, {}), "pos": fz["pos"].copy(), "jaw": fz["jaw"], "cautery": False, "frozen": True}
            out[h].pop("rayo", None)          # 1.3.56: pose congelada: el rayo de camara de este frame ya no es suyo
        for h, tl in out.items():
            r = self.role(h)
            tl["role"] = r; tl["modo_energia"] = self.modo.get(h, "Max"); tl["energia"] = ENERGIA.get(r)
        return out

    # --- teclas
    def handle_key(self, kc, tools=None):
        """Tecla (codigo & 0xFF) -> nombre de la accion aplicada o None."""
        if kc is None or kc < 0:
            return None
        ch = chr(kc) if 32 <= kc < 127 else ""
        if ch == KEYS["cycle_izq"]:
            self.cycle("izquierda"); return "cycle_izq"
        if ch == KEYS["cycle_der"]:
            self.cycle("derecha"); return "cycle_der"
        if ch == KEYS["energia"]:
            self.toggle_mode(); return "energia"
        if ch == KEYS["freeze_asist"]:
            self.toggle_freeze(self.assist, tools); return "freeze_asist"
        if ch == KEYS["freeze_otra"]:
            self.toggle_freeze("derecha" if self.assist == "izquierda" else "izquierda", tools); return "freeze_otra"
        if ch == KEYS["hide_ui"]:
            self.toggle_hide_ui(); return "hide_ui"
        return None

    # --- barra en pantalla
    def bar_key(self, w, h):
        return (w, h, self.version, self.hide_ui, self.bar_visible, tuple(sorted(self.frozen)))

    def layout(self, w, h):
        """Rectangulos de la barra compacta (abajo a la derecha): [(accion, arg, (x0, y0, x1, y1)), ...]."""
        k = max(0.6, min(1.6, h / 720.0))
        bw, bh, gap = int(118 * k), int(26 * k), int(4 * k)
        y1 = h - int(8 * k); y0 = y1 - bh
        hits = []
        x = w - int(8 * k)
        x -= int(54 * k); hits.append(("hide_ui", None, (x, y0, x + int(54 * k), y1))); x -= gap
        if self.hide_ui:
            for hd in ("derecha", "izquierda"):          # 1.3.59: con la UI oculta sigue a la vista que mano esta congelada
                if hd in self.frozen:
                    x -= int(84 * k); hits.append(("freeze", hd, (x, y0, x + int(84 * k), y1))); x -= gap
            return hits
        for hd in ("derecha", "izquierda"):
            x -= int(58 * k); hits.append(("freeze", hd, (x, y0, x + int(58 * k), y1))); x -= gap
            x -= bw; hits.append(("cycle", hd, (x, y0, x + bw, y1))); x -= gap
        return hits

    def click(self, x, y, w, h, tools=None):
        """Clic de raton en pantalla -> accion aplicada o None (None = el clic no era de la barra)."""
        if not self.bar_visible:
            return None
        for act, arg, (x0, y0, x1, y1) in self.layout(w, h):
            if x0 <= x <= x1 and y0 <= y <= y1:
                if act == "hide_ui":
                    self.toggle_hide_ui()
                elif act == "freeze":
                    self.toggle_freeze(arg, tools)
                elif act == "cycle":
                    self.cycle(arg)
                return act
        return None

    def freeze_hud(self):
        """1.3.59: texto del HUD con la(s) mano(s) congelada(s) o None."""
        if not self.frozen:
            return None
        manos = " y ".join("IZQ" if h == "izquierda" else "DER" for h in HANDS if h in self.frozen)
        return f"FREEZE {manos}: tejido sujeto · f/F = soltar o vuelve a agarrar con esa pinza"

    def draw_freeze_markers(self, img, proj, rgba=False):
        """1.3.59: marca PEQUENA en el punto de tejido sujeto por cada mano congelada (anillo del color de la mano con cruz).
        No es una pinza: no hay vastago, mordazas ni silueta. proj: (N,3) mundo -> (pixeles, pixeles por metro)."""
        if not self.frozen:
            return 0
        import cv2

        def c(bgr):
            return (bgr[2], bgr[1], bgr[0], 255) if rgba else bgr
        n = 0
        for h, fz in self.frozen.items():
            px, ppm = proj(np.asarray(fz["pos"], float).reshape(1, 3))
            if px is None:
                continue
            x, y = int(round(px[0, 0])), int(round(px[0, 1])); r = int(max(5, min(18, 0.003 * float(ppm[0]))))
            col = HAND_COL.get(h, (200, 200, 200))
            cv2.circle(img, (x, y), r + 2, c((20, 20, 20)), 2, cv2.LINE_AA)
            cv2.circle(img, (x, y), r, c(col), 2, cv2.LINE_AA)
            cv2.line(img, (x - r // 2, y), (x + r // 2, y), c(col), 1, cv2.LINE_AA)
            cv2.line(img, (x, y - r // 2), (x, y + r // 2), c(col), 1, cv2.LINE_AA)
            cv2.putText(img, "F", (x + r + 3, y - r), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c((20, 20, 20)), 3, cv2.LINE_AA)
            cv2.putText(img, "F", (x + r + 3, y - r), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c(col), 1, cv2.LINE_AA)
            n += 1
        return n

    def lines(self):
        """Texto compacto (para informe/HUD de ayuda)."""
        out = []
        for h in HANDS:
            s = f"{h[:3].upper()}: {ROLE_TXT[self.role(h)]}"
            if self.role(h) in ENERGIA:
                s += f" ({self.modo[h]})"
            if h in self.frozen:
                s += " · FREEZE"
            out.append(s)
        return out

    def draw_bar(self, img, rgba=False):
        """Dibuja la barra compacta sobre la imagen BGR (o capa RGBA de GLFW)."""
        if not self.bar_visible:
            return 0
        import cv2
        h, w = img.shape[:2]; k = max(0.6, min(1.6, h / 720.0))
        n = 0

        def c(bgr):
            # capa RGBA premultiplicada de GLFW: opaco (a = 255) -> identico a la salida OpenCV (LINE_AA premultiplica solo)
            return (bgr[2], bgr[1], bgr[0], 255) if rgba else bgr
        for act, arg, (x0, y0, x1, y1) in self.layout(w, h):
            if act == "hide_ui":
                txt = "UI" if self.hide_ui else "Hide UI"; bg = (60, 60, 60)
            elif act == "freeze":
                on = arg in self.frozen
                txt = "FREEZE" if on else "Freeze"; bg = (30, 30, 170) if on else (50, 50, 50)
                if self.hide_ui:
                    txt = "FREEZE " + ("IZQ" if arg == "izquierda" else "DER")
            else:
                r = self.role(arg); txt = ROLE_TXT[r]
                if r in ENERGIA:
                    txt += " " + self.modo[arg]
                bg = (40, 40, 40)
            cv2.rectangle(img, (x0, y0), (x1, y1), c(bg), -1)
            border = HAND_COL.get(arg, (200, 200, 200))
            cv2.rectangle(img, (x0, y0), (x1, y1), c(border), 1, cv2.LINE_AA)
            cv2.putText(img, txt.replace("ó", "o").replace("í", "i"), (x0 + int(5 * k), y1 - int(8 * k)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42 * k, c((255, 255, 255)), 1, cv2.LINE_AA)
            n += 1
        if not self.hide_ui:                       # indicadores Seal / Cut (bipolar tipo LigaSure)
            for i, hd in enumerate(HANDS):
                if self.role(hd) != "bipolar":
                    continue
                x0 = int(12 * k) + i * int(130 * k); y1 = h - int(10 * k); y0 = y1 - int(22 * k)
                for j, (lab, on) in enumerate((("Seal", self.indic[hd]["seal"]), ("Cut", self.indic[hd]["cut"]))):
                    xa = x0 + j * int(60 * k)
                    col = ((0, 200, 255) if lab == "Seal" else (60, 60, 240)) if on else (70, 70, 70)
                    cv2.rectangle(img, (xa, y0), (xa + int(56 * k), y1), c(col), -1)
                    cv2.putText(img, lab, (xa + int(8 * k), y1 - int(6 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k,
                                c((255, 255, 255)), 1, cv2.LINE_AA)
                    n += 1
        return n
