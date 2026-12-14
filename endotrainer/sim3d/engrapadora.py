"""1.3.53 (Bloque C): engrapadora lineal / vascular en el selector rapido de instrumentos (inspirado en LAP Mentor VATS
Lobectomy). Logica pura (NumPy; OpenCV solo para dibujar).

Cuando una mano tiene el rol 'engrapadora' (instrumentos.py, teclas i/I o clic en la barra):
  * cartucho '35mm' (vascular: filas a 1,2 mm del corte) o '60mm' (lineal: filas a 1,8 mm), tecla G;
  * BANDA VERDE AR de alineacion sobre el plano de disparo (de la punta hacia el trocar, la longitud del cartucho):
    verde = vaso/tejido objetivo completamente dentro de la zona grapada, ambar = lo cruza solo en parte (o en el
    extremo), blanca = nada que grapar debajo;
  * cerrar la mordaza = fase de COMPRESION/espera (3,0 s en modo practica, 10,0 s en modo realista; tecla M) con
    barra de progreso en el HUD; abrir antes = cancelado;
  * compresion completa -> LISTA: pedal (espacio / clic derecho con el raton) = DISPARO: dos lineas de grapas
    plateadas paralelas y corte limpio entre ellas. Un vaso dentro de la zona grapada queda dividido SIN sangrado;
    uno que sobresale del cartucho sangra (grapado incompleto).
Valores APROXIMADOS (orientativos, no validados clinicamente)."""
import math

import numpy as np

CARTUCHOS = {"35mm": {"largo_mm": 35.0, "uso": "vascular", "sep_filas_mm": 1.2, "paso_mm": 1.5},
             "60mm": {"largo_mm": 60.0, "uso": "lineal", "sep_filas_mm": 1.8, "paso_mm": 2.0}}
ORDEN_CARTUCHOS = ("35mm", "60mm")
COMPRESION_S = {"practica": 3.0, "realista": 10.0}
MODOS = ("practica", "realista")
KEYS_GRAPADORA = {"cartucho": "G", "modo": "M"}
ROL = "engrapadora"
MARGEN_MM = 1.5                  # el vaso debe quedar a >= 1,5 mm de cada extremo del cartucho
Z_TOL_MM = 8.0
COL_BANDA_OK = (80, 220, 80)     # BGR
COL_BANDA_PARCIAL = (0, 170, 255)
COL_BANDA_LIBRE = (220, 220, 220)
COL_GRAPA = (210, 210, 220)
COL_CORTE = (60, 40, 150)


def _unit(v, fb=(1.0, 0.0, 0.0)):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.asarray(fb, float)


class Objetivo:
    """Vaso/tejido a grapar: capsula a-b de radio r (m). ref = objeto original (p. ej. vessel_energy.Vessel)."""

    def __init__(self, nombre, a, b, r, ref=None):
        self.nombre = nombre; self.a = np.asarray(a, float).copy(); self.b = np.asarray(b, float).copy()
        self.r = float(r); self.ref = ref

    @classmethod
    def from_vessel(cls, v):
        return cls(v.name, v.a, v.b, max(sg.r_curr for sg in v.segs), ref=v)


def cruce(a, b, obj, z_tol=Z_TOL_MM / 1000.0, margen=MARGEN_MM / 1000.0):
    """Linea de grapas a-b frente al objetivo -> None (no lo cruza) o dict(t, s, punto, estado 'dentro'|'parcial', ang)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d1 = (b - a)[:2]; d2 = (obj.b - obj.a)[:2]; L = float(np.linalg.norm(d1)); Lo = float(np.linalg.norm(d2))
    if L < 1e-9 or Lo < 1e-9:
        return None
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    r = (obj.a - a)[:2]
    t = (r[0] * d2[1] - r[1] * d2[0]) / den           # sobre la linea de grapas (0..1)
    s = (r[0] * d1[1] - r[1] * d1[0]) / den           # sobre el objetivo (0..1)
    if not (0.0 <= s <= 1.0):
        return None
    sin = abs(den) / (L * Lo)
    hw = obj.r / max(sin, 0.2)                          # medio ancho del vaso a lo largo de la linea de grapas
    x = t * L
    if x + hw < 0.0 or x - hw > L:
        return None
    p = a + (b - a) * t
    zo = obj.a[2] + (obj.b[2] - obj.a[2]) * s
    if abs(p[2] - zo) > z_tol:
        return None
    dentro = (x - hw) >= margen and (x + hw) <= (L - margen)
    return {"t": float(t), "s": float(s), "punto": p, "estado": "dentro" if dentro else "parcial",
            "ang": round(math.degrees(math.asin(min(1.0, sin))), 1)}


class Grapado:
    def __init__(self, a, b, cartucho, t, resultados):
        self.a = np.asarray(a, float).copy(); self.b = np.asarray(b, float).copy(); self.cartucho = cartucho; self.t = float(t)
        c = CARTUCHOS[cartucho]
        self.u = _unit(self.b - self.a); self.w = _unit(np.cross([0.0, 0.0, 1.0], self.u), fb=(0.0, 1.0, 0.0))
        sep = c["sep_filas_mm"] / 1000.0; paso = c["paso_mm"] / 1000.0
        L = float(np.linalg.norm(self.b - self.a)); n = max(2, int(L / paso))
        xs = np.linspace(paso * 0.5, L - paso * 0.5, n)
        base = self.a[None] + xs[:, None] * self.u[None]
        self.filas = [base + sep * self.w[None], base - sep * self.w[None]]       # dos lineas de grapas paralelas
        self.corte = (self.a + self.u * paso, self.b - self.u * paso)              # corte limpio en medio
        self.resultados = resultados
        self.limpio = all(r["estado"] == "dentro" for r in resultados)


class Engrapadora:
    def __init__(self, cfg=None):
        c = dict(cfg or {})
        self.cartucho = c.get("cartucho") if c.get("cartucho") in CARTUCHOS else "60mm"
        self.modo = c.get("modo") if c.get("modo") in MODOS else "practica"
        self.t_comp = dict(COMPRESION_S)
        for k, v in (c.get("compresion_s") or {}).items():
            if k in self.t_comp:
                try:
                    self.t_comp[k] = max(0.1, float(v))
                except (TypeError, ValueError):
                    pass
        self.auto_disparo = bool(c.get("auto_disparo", False))
        self.disparo_prematuro = False      # 1.3.64 F4 (grapado.on): el pedal dispara tambien durante la compresion
        self.espera_s = None                # 1.3.64 F4: espera 10 s vascular / 15 s parenquima (None = compresion_s)
        self.dibujar_grapas = True          # 1.3.64 F4: con grapado.on las grapas las dibuja el tejido (ancladas)
        self.dibujar_banda = False          # 1.3.65: la banda verde AR (silueta del cartucho) ya NO se dibuja nunca
        self.reset()

    def reset(self):
        self.estado = "abierta"; self.mano = None; self.t0 = None; self.progreso = 0.0
        self.banda = None; self.grapados = []; self.eventos = []; self._jaw_prev = {}
        self.disparos = 0; self.limpios = 0; self.incompletos = 0; self.cancelados = 0
        self.version = 0

    # --- configuracion
    @property
    def compresion_s(self):
        return float(self.t_comp[self.modo])

    @property
    def largo(self):
        return CARTUCHOS[self.cartucho]["largo_mm"] / 1000.0

    def set_cartucho(self, c):
        if c in CARTUCHOS and c != self.cartucho:
            self.cartucho = c; self.version += 1
        return self.cartucho

    def cycle_cartucho(self):
        return self.set_cartucho(ORDEN_CARTUCHOS[(ORDEN_CARTUCHOS.index(self.cartucho) + 1) % len(ORDEN_CARTUCHOS)])

    def toggle_modo(self):
        self.modo = MODOS[(MODOS.index(self.modo) + 1) % len(MODOS)]; self.version += 1
        return self.modo

    def handle_key(self, kc):
        if kc is None or kc < 0:
            return None
        ch = chr(kc & 0xFF) if 32 <= (kc & 0xFF) < 127 else ""
        if ch == KEYS_GRAPADORA["cartucho"]:
            self.cycle_cartucho(); return "cartucho"
        if ch == KEYS_GRAPADORA["modo"]:
            self.toggle_modo(); return "modo"
        return None

    # --- geometria
    def linea(self, tool, hand=""):
        """Plano de disparo: de la punta hacia el trocar (proyeccion horizontal del eje), longitud del cartucho."""
        from .sutura_virtual import tool_axis
        p = np.asarray(tool["pos"], float)
        ax = tool_axis(hand, tool)
        u = _unit(np.array([ax[0], ax[1], 0.0]), fb=(0.0, -1.0, 0.0))
        return p.copy(), p + u * self.largo

    def alineacion(self, a, b, objetivos):
        res = []
        for o in objetivos or ():
            c = cruce(a, b, o)
            if c is not None:
                res.append({**c, "objetivo": o.nombre, "_obj": o})
        if not res:
            return "libre", res
        return ("dentro" if all(r["estado"] == "dentro" for r in res) else "parcial"), res

    # --- ciclo
    def update(self, now, tools, objetivos=(), pedal=False, fxq=None):
        """tools {mano: {'pos', 'jaw', 'role', 'axis'?}} -> eventos nuevos [(tipo, datos)]."""
        now = float(now); ev = []
        hand = next((h for h, tl in (tools or {}).items() if tl and tl.get("pos") is not None and tl.get("role") == ROL), None)
        if hand is None:
            if self.estado != "abierta" or self.banda is not None:
                self.estado = "abierta"; self.mano = None; self.banda = None; self.version += 1
            self._jaw_prev = {h: (tl or {}).get("jaw") for h, tl in (tools or {}).items()}
            return ev
        tl = tools[hand]; jaw = tl.get("jaw"); prev = self._jaw_prev.get(hand)
        self._jaw_prev = {h: (t or {}).get("jaw") for h, t in tools.items()}
        if self.estado == "abierta" or self.mano != hand:
            a, b = self.linea(tl, hand)
        else:
            a, b = self.banda[0], self.banda[1]                    # mordaza cerrada: la linea queda fija
        st, res = self.alineacion(a, b, objetivos)
        nb = (a, b, st, res)
        if self.banda is None or st != self.banda[2] or np.linalg.norm(a - self.banda[0]) > 5e-4:
            self.version += 1
        self.banda = nb; self.mano = hand
        if jaw == "CERRADA" and prev != "CERRADA" and self.estado == "abierta":
            self.estado = "compresion"; self.t0 = now; self.progreso = 0.0; self.version += 1
            ev.append(("compresion", hand))
        elif jaw != "CERRADA" and self.estado in ("compresion", "lista"):
            self.estado = "abierta"; self.cancelados += 1; self.progreso = 0.0; self.version += 1
            ev.append(("cancelado", hand))
        if self.estado == "compresion" and self.disparo_prematuro and pedal:
            ev.append(("disparo", self.disparar(now, objetivos, fxq, hand)))
        if self.estado == "compresion":
            p = min(1.0, (now - self.t0) / max(self.espera_s if self.espera_s else self.compresion_s, 1e-6))
            if int(p * 30) != int(self.progreso * 30):
                self.version += 1
            self.progreso = p
            if p >= 1.0:
                self.estado = "lista"; self.version += 1; ev.append(("lista", hand))
        if self.estado == "lista" and (pedal or self.auto_disparo):
            ev.append(("disparo", self.disparar(now, objetivos, fxq, hand)))
        self.eventos += [(round(now, 2), e[0]) for e in ev]
        return ev

    def disparar(self, now, objetivos=(), fxq=None, hand=""):
        a, b = self.banda[0], self.banda[1]
        st, res = self.alineacion(a, b, objetivos)
        g = Grapado(a, b, self.cartucho, now, [dict(r) for r in res])
        self.grapados.append(g); self.disparos += 1
        for r in res:
            if r["estado"] == "dentro":
                self.limpios += 1
            else:
                self.incompletos += 1
                if fxq is not None:
                    fxq.bleed(r["punto"], now, hand)
        if fxq is not None:
            fxq.push("needle_ok" if g.limpio else "force", 0.5 * (a + b), now, hand, force=True)
        self.estado = "abierta"; self.progreso = 0.0; self.version += 1
        return g

    # --- informe
    def report(self):
        return {"cartucho": self.cartucho, "uso": CARTUCHOS[self.cartucho]["uso"], "modo": self.modo,
                "compresion_s": self.compresion_s, "disparos": int(self.disparos), "grapados_limpios": int(self.limpios),
                "grapados_incompletos": int(self.incompletos), "cancelados": int(self.cancelados),
                "grapados": [{"t": round(g.t, 2), "cartucho": g.cartucho, "limpio": bool(g.limpio),
                              "objetivos": [{"nombre": r["objetivo"], "estado": r["estado"], "angulo_deg": r["ang"]}
                                            for r in g.resultados]} for g in self.grapados]}

    def draw_key(self):
        return (self.version, self.estado, int(self.progreso * 30), len(self.grapados), self.cartucho, self.modo,
                None if self.banda is None else self.banda[2])

    # --- dibujo (BGR o capa RGBA)
    @staticmethod
    def _c(col, rgba):
        return (col[2], col[1], col[0], 255) if rgba else col

    def draw(self, img, proj, rgba=False):
        import cv2
        n = 0
        for g in (self.grapados if self.dibujar_grapas else ()):
            for fila in g.filas:
                P = np.concatenate([fila - g.u[None] * 0.0005, fila + g.u[None] * 0.0005])
                px, _ = proj(P)
                if px is None:
                    continue
                m = len(fila); q = np.round(px).astype(np.int32)
                for i in range(m):
                    cv2.line(img, tuple(int(v) for v in q[i]), tuple(int(v) for v in q[m + i]), self._c(COL_GRAPA, rgba), 2, cv2.LINE_AA)
                n += 1
            px, _ = proj(np.array(g.corte))
            if px is not None:
                q = np.round(px).astype(np.int32)
                cv2.line(img, tuple(int(v) for v in q[0]), tuple(int(v) for v in q[1]), self._c(COL_CORTE, rgba), 1, cv2.LINE_AA)
        if self.banda is not None and self.dibujar_banda:   # 1.3.65: regla de Oswaldo, ningun instrumento virtual dibujado
            a, b, st = self.banda[0], self.banda[1], self.banda[2]
            u = _unit(b - a); w = _unit(np.cross([0.0, 0.0, 1.0], u), fb=(0.0, 1.0, 0.0))
            hw = (CARTUCHOS[self.cartucho]["sep_filas_mm"] + 1.5) / 1000.0
            Q = np.array([a + w * hw, b + w * hw, b - w * hw, a - w * hw])
            px, _ = proj(Q)
            if px is not None:
                col = COL_BANDA_OK if st == "dentro" else (COL_BANDA_PARCIAL if st == "parcial" else COL_BANDA_LIBRE)
                pts = np.round(px).astype(np.int32).reshape(-1, 1, 2)
                x, y, ww, hh = cv2.boundingRect(pts)
                H, W = img.shape[:2]
                x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + ww + 1), min(H, y + hh + 1)
                if x1 > x0 and y1 > y0:
                    roi = img[y0:y1, x0:x1]; over = roi.copy()
                    cv2.fillPoly(over, [pts - np.array([[[x0, y0]]])], self._c(col, rgba), cv2.LINE_AA)
                    cv2.addWeighted(over, 0.35, roi, 0.65, 0, dst=roi)
                cv2.polylines(img, [pts], True, self._c(col, rgba), 2, cv2.LINE_AA)
                n += 1
        return n

    def hud_text(self):
        c = CARTUCHOS[self.cartucho]
        s = f"Engrapadora {self.cartucho} ({c['uso']}) - {self.modo} {self.compresion_s:.0f} s"
        if self.estado == "compresion":
            dur = self.espera_s if self.espera_s else self.compresion_s
            s += f" - COMPRESION {self.progreso * dur:.1f}/{dur:.1f} s"
        elif self.estado == "lista":
            s += " - LISTA: pedal = disparar"
        elif self.banda is not None:
            s += {"dentro": " - alineada (verde)", "parcial": " - el vaso sobresale (ambar)", "libre": " - cierra para comprimir"}[self.banda[2]]
        return s + "  (G cartucho, M modo)"

    def draw_hud(self, img, rgba=False):
        """Barra de progreso de la compresion + estado (arriba al centro). Solo con el rol engrapadora activo."""
        if self.banda is None:
            return 0
        import cv2
        H, W = img.shape[:2]; k = max(0.6, min(1.6, H / 720.0))
        bw, bh = int(360 * k), int(12 * k); x0 = (W - bw) // 2; y0 = int(H * 0.16)
        txt = self.hud_text()
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, 1)
        cv2.rectangle(img, ((W - tw) // 2 - int(6 * k), y0 - th - int(10 * k)), ((W + tw) // 2 + int(6 * k), y0 + bh + int(4 * k)),
                      self._c((30, 30, 30), rgba), -1)
        cv2.putText(img, txt, ((W - tw) // 2, y0 - int(5 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, self._c((235, 235, 235), rgba), 1,
                    cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), self._c((70, 70, 70), rgba), -1)
        fill = int(bw * (1.0 if self.estado == "lista" else self.progreso))
        if fill > 0:
            cv2.rectangle(img, (x0, y0), (x0 + fill, y0 + bh), self._c((80, 220, 80) if self.estado == "lista" else (0, 200, 255), rgba), -1)
        return 1


def objetivos_de_drill(drill):
    """Vasos del drill de energia (vessel_energy) no divididos -> [Objetivo] (vacio si el drill no tiene vasos)."""
    vs = getattr(drill, "vessels", None) or []
    return [Objetivo.from_vessel(v) for v in vs if not v.is_divided()]


def objetivos_de_proc(tissue):
    """1.3.64 F4: objetivos de un procedimiento (Tissue3D): vasos vivos de vaso_proc no divididos o, sin vaso_proc, las
    estructuras ligables (capsula pts[0]-pts[-1]). Sin estructuras ligables (VATS, uniportal...) -> [] (parenquima)."""
    vp = getattr(tissue, "vasos_proc", None)
    if vp is not None:
        return [Objetivo.from_vessel(v) for v in vp.vasos if not v.is_divided()]
    out = []
    for s in getattr(getattr(tissue, "scene", None), "structures", None) or []:
        if s.get("ligate") and not s.get("critical") and len(s.get("pts", [])) >= 2:
            out.append(Objetivo(s["name"], s["pts"][0], s["pts"][-1], float(s.get("radius", 0.001))))
    return out


def aplicar_a_vasos(model, grapado, now):
    """Grapado sobre el modelo de energia (VesselEnergyModel): vaso DENTRO -> sellado + corte limpio sin sangrado;
    PARCIAL -> corte sin sellar (sangrado arterial, como un corte con tijera sin sellos). -> nº de vasos divididos."""
    n = 0
    sep = CARTUCHOS[grapado.cartucho]["sep_filas_mm"] / 1000.0 + 0.001
    for r in grapado.resultados:
        v = getattr(r.get("_obj"), "ref", None)
        if v is None or v not in model.vessels:
            continue
        d, s, k = v.locate(r["punto"])
        if r["estado"] == "dentro":
            L = v.seg_len()
            for i, sg in enumerate(v.segs):
                if abs((i + 0.5) * L - s) <= sep + 0.5 * L:
                    sg.sealed = 1.0; sg.flatten()
            if not v.segs[k].cut:
                v.segs[k].cut = True; model.cortes_limpios += 1; model.version += 1
                model._event("corte_limpio", now, vaso=v.name, s_mm=round(1000 * s, 1), como="engrapadora")
                n += 1
        else:
            if model.cut(v, s, k, now, how="engrapadora") is not None:
                n += 1
    return n
