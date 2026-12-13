"""1.3.53 (Bloque C): dos ejercicios nuevos sobre la base de drills (entrenamiento.Drill, motor 'drill').

  drill_needle_targeting  Needle Targeting (inspirado en Da Vinci Needle Targeting): serie de dianas/arcos 3D a distintas
                          alturas y orientaciones. Con la aguja curva (CurvedNeedle de 1.3.52) en el portaagujas hay que
                          pasar la PUNTA por el centro de cada diana: anillo VERDE (fx 'needle_ok') si la punta entra con
                          un angulo respecto a la normal de la diana <= tolerancia, AMARILLO (fx 'needle_bad') si entra
                          oblicua; golpear el borde o soltar la aguja penaliza (error). Transferencia mano a mano (en
                          residente/cirujano cada diana pide una mano: transfiere la aguja), flechas verdes de
                          pronacion/supinacion (l/L) y Reset Needle (N o boton en pantalla).
  drill_ring_tower        Ring Tower Transfer (inspirado en Da Vinci Ring Tower Transfer): varillas flexibles empotradas
                          (CurveXPBD con w[0] = w[1] = 0 y forma en reposo curva/inclinada) y anillos rigidos de colores que
                          se deslizan a lo largo de la varilla. Agarra el anillo, extraelo siguiendo la curvatura (si tiras
                          en angulo la varilla se dobla: AMBAR y luego ROJO + halo rojo + conteo de exceso de fuerza),
                          pasalo a la otra mano y enhebralo en la torre destino del MISMO color.
Metricas uniformes como los drills de 1.3.51/1.3.52 (economia, colisiones, tension/exceso de fuerza, salidas de campo).
Valores APROXIMADOS (no validados)."""
import math

import numpy as np

from .curve_xpbd import CurveXPBD
from .drills_v1351 import _UniformMixin
from .drills_v1352 import needle_pose_arch
from .entrenamiento import CLOSED, COL, OPEN, Drill, HANDS
from .fx_events import FxQueue
from .sutura_virtual import (COL_AGUJA, COL_FLECHA, GIRO_PASO_DEG, CurvedNeedle, arrow_points, ascii_txt, frame_from_axis,
                             giro_needed, rodrigues, tool_axis)

ROLES_TARGETING = {"izquierda": "maryland", "derecha": "maryland"}
ROLES_TORRES = {"izquierda": "grasper", "derecha": "grasper"}
KEYS_TARGETING = {"reset_needle": ("N",), "pronar": "l", "supinar": "L"}
TROCAR_MEDIO = np.array([0.05, -0.06, 0.11])
COL_DIANA_ACTIVA = (0, 235, 255)     # BGR amarillo: diana actual
COL_DIANA_OK = (80, 220, 80)         # verde: paso limpio
COL_DIANA_OBLICUA = (0, 200, 255)    # ambar-amarillo: paso oblicuo
COL_DIANA_PEND = (150, 150, 150)
COL_VARILLA = (205, 205, 210)
COL_AMBAR = (0, 170, 255)
COL_ROJO = (40, 40, 235)
COLORES_ANILLO = (("rojo", (50, 50, 225)), ("azul", (215, 120, 30)), ("amarillo", (0, 215, 255)), ("verde", (70, 200, 70)))
# (u, v, altura_mm, inclinacion_deg, azimut_deg) de cada diana (el orden es la secuencia del ejercicio)
LAYOUT_DIANAS = ((0.30, 0.42, 8.0, 30.0, 180.0), (0.50, 0.58, 14.0, 30.0, 180.0), (0.68, 0.40, 6.0, 30.0, 0.0),
                 (0.40, 0.70, 18.0, 30.0, 180.0), (0.62, 0.68, 11.0, 30.0, 0.0), (0.24, 0.62, 16.0, 30.0, 180.0),
                 (0.76, 0.58, 9.0, 30.0, 0.0), (0.52, 0.32, 20.0, 30.0, 0.0))
GUIA_T = {"agarra": "Toma la aguja con el portaagujas (cierra la mordaza sobre el cuerpo)",
          "mano": "Transfiere la aguja a la otra mano para esta diana",
          "diana": "Pasa la punta por el centro de la diana amarilla siguiendo su normal",
          "fin": "Completado"}


def _unit(v, fb=(0.0, 0.0, 1.0)):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.asarray(fb, float)


def _perp_basis(n):
    n = _unit(n)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = _unit(np.cross(n, a)); e2 = np.cross(n, e1)
    return e1, e2


def circle3d(c, n, r, k=32):
    e1, e2 = _perp_basis(n)
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return np.asarray(c, float)[None] + r * (np.cos(th)[:, None] * e1[None] + np.sin(th)[:, None] * e2[None])


class Diana:
    """Diana/arco 3D: centro c, normal unitaria n, radio interior r_in (paso limpio) y borde (anillo) de ancho 'borde'."""

    def __init__(self, c, n, r_in, borde):
        self.c = np.asarray(c, float).copy(); self.n = _unit(n); self.r_in = float(r_in); self.borde = float(borde)

    def radial(self, q):
        d = np.asarray(q, float) - self.c
        return float(np.linalg.norm(d - (d @ self.n) * self.n))

    def crossing(self, p0, p1):
        """Segmento p0 -> p1 de la punta: -> punto de cruce del plano de la diana o None."""
        s0 = float((np.asarray(p0, float) - self.c) @ self.n); s1 = float((np.asarray(p1, float) - self.c) @ self.n)
        if s0 == 0.0 and s1 == 0.0:
            return None
        if (s0 > 0.0 >= s1) or (s0 < 0.0 <= s1):
            f = s0 / (s0 - s1)
            return np.asarray(p0, float) + (np.asarray(p1, float) - np.asarray(p0, float)) * f
        return None

    def angle_deg(self, d):
        """Angulo (0-90) entre la direccion d (avance de la punta) y la normal (se acepta entrar por cualquier cara)."""
        return math.degrees(math.acos(min(1.0, abs(float(_unit(d) @ self.n)))))

    def rim_dist(self, q):
        """Distancia de q al eje (circulo medio) del anillo del borde."""
        d = np.asarray(q, float) - self.c; a = float(d @ self.n)
        rho = float(np.linalg.norm(d - a * self.n)); rm = self.r_in + 0.5 * self.borde
        return math.hypot(rho - rm, a)

    def points(self, k=32):
        return circle3d(self.c, self.n, self.r_in + 0.5 * self.borde, k)


class _NeedleUI:
    """Reset Needle (tecla N + boton en pantalla, abajo a la izquierda) y pronar/supinar (l/L) como en 1.3.52."""
    keys = KEYS_TARGETING

    def handle_key(self, kc):
        if kc is None or kc < 0:
            return None
        ch = chr(kc & 0xFF) if 32 <= (kc & 0xFF) < 127 else ""
        if ch in self.keys["reset_needle"]:
            self.reset_needle(); return "reset_needle"
        if ch == self.keys["pronar"]:
            return "pronar" if self.rotate(-GIRO_PASO_DEG) else None
        if ch == self.keys["supinar"]:
            return "supinar" if self.rotate(+GIRO_PASO_DEG) else None
        return None

    def rotate(self, deg):
        ok = self.needle.rotate_in_holder(deg)
        if ok:
            self.rotaciones += 1; self.version += 1
        return ok

    def reset_needle(self, now=None):
        self.needle.reset(); self.resets += 1; self._tip_prev = None
        self._say("Aguja en su soporte (Reset Needle)", self.t if now is None else now)
        self.version += 1

    def button_rect(self, w, h):
        k = max(0.6, min(1.6, h / 720.0))
        x0 = int(12 * k); y1 = h - int(8 * k); y0 = y1 - int(26 * k)
        return (x0, y0, x0 + int(150 * k), y1)

    def click(self, x, y, w, h):
        if self.hide_ui:
            return None
        x0, y0, x1, y1 = self.button_rect(w, h)
        if x0 <= x <= x1 and y0 <= y <= y1:
            self.reset_needle(); return "reset_needle"
        return None


class NeedleTargetingDrill(_NeedleUI, _UniformMixin, Drill):
    roles_sugeridos = ROLES_TARGETING
    usa_eje_pinza = True
    usa_hide_ui = True

    def _setup(self):
        p = self.p
        self.fxq = self.__dict__.get("fxq") or FxQueue()
        self.hide_ui = bool(self.__dict__.get("hide_ui", False))
        n = int(np.clip(int(p.get("dianas", 5)), 3, len(LAYOUT_DIANAS)))
        self.r_in = float(p.get("radio_diana_mm", 5.0)) / 1000.0
        self.borde = float(p.get("borde_mm", 1.5)) / 1000.0
        self.tol = float(p.get("tol_angulo_deg", 25.0))
        self.transfer = bool(p.get("transferencia", True))
        self.targets = []
        for (u, v, hmm, tilt, az) in LAYOUT_DIANAS[:n]:
            c = self.p3(self.xy(u, v), hmm / 1000.0)
            base = _unit(c - TROCAR_MEDIO)                         # direccion natural de avance desde los trocares
            e1, e2 = _perp_basis(base)
            ax = math.cos(math.radians(az)) * e1 + math.sin(math.radians(az)) * e2
            nrm = rodrigues(ax, math.radians(tilt)) @ base
            self.targets.append(Diana(c, nrm, self.r_in, self.borde))
        self.mano_req = [(("derecha" if i % 2 == 0 else "izquierda") if self.transfer else None) for i in range(n)]
        self.estado = ["pend"] * n; self.angulos = [None] * n; self.i = 0
        c, R = needle_pose_arch(self.p3(self.xy(0.86, 0.22)), (1.0, 0.0))
        r = float(p.get("radio_aguja_mm", 12)) / 1000.0
        c = c.copy(); c[2] = self.z0 + 0.001
        self.needle = CurvedNeedle(c, R, radius=r, z_suelo=self.z0)
        self.axes = {}; self.frames = {}; self.giro = (0.0, 0)
        self._tip_prev = None; self._rim_in = False; self._aviso_mano = -1
        self.limpias = 0; self.oblicuas = 0; self.bordes = 0; self.sueltas = 0; self.rotaciones = 0; self.resets = 0

    # --- estado
    def total(self):
        return len(self.targets)

    def done(self):
        return sum(1 for e in self.estado if e in ("ok", "oblicua"))

    def progress_label(self):
        return f"Dianas {self.done()}/{self.total()}"

    def guia_key(self):
        if self.t_fin is not None:
            return "fin"
        if self.needle.holder is None:
            return "agarra"
        req = self.mano_req[self.i] if self.i < len(self.targets) else None
        if req and self.needle.holder != req:
            return "mano"
        return "diana"

    def guia_text(self):
        t = GUIA_T.get(self.guia_key(), "")
        if self.guia_key() == "mano":
            t += f" ({self.mano_req[self.i].upper()})"
        return t

    def instruction(self):
        return self.guia_text() + f" · {self.progress_label()}"

    # --- ciclo
    def _update(self, now, tools):
        self.axes = {h: tool_axis(h, tl) for h, tl in tools.items()}
        self.frames = {h: frame_from_axis(self.axes[h], float(tl.get("roll") or 0.0)) for h, tl in tools.items()}
        tl_ax = {h: {**tl, "axis": self.axes[h]} for h, tl in tools.items()}
        for e in self.needle.update(tl_ax, self.z0, self.frames):
            if e[0] == "agarre":
                self._say("Aguja tomada", now); self.fxq.grasp_ok(self.needle.p, now, e[1])
            elif e[0] == "transferencia":
                self._say(f"Transferencia de la aguja {e[1][:3].upper()} -> {e[2][:3].upper()}", now)
                self.fxq.grasp_ok(self.needle.p, now, e[2])
            elif e[0] == "suelta":
                self.sueltas += 1
                self._error("aguja_suelta", now, "Aguja suelta: penalización (N = Reset Needle)")
                self._tip_prev = None
        hA = self.needle.holder
        tip = self.needle.tip_pos
        if hA is not None and self.i < len(self.targets):
            tg = self.targets[self.i]
            if self._tip_prev is not None:
                q = tg.crossing(self._tip_prev, tip)
                if q is not None:
                    self._on_crossing(now, tg, q, hA)
            if self.i < len(self.targets):
                tg = self.targets[self.i]
                d = tg.rim_dist(tip)
                if not self._rim_in and d < 0.5 * tg.borde + 0.0008:
                    self._rim_in = True; self.bordes += 1
                    self._error("borde_diana", now, "Golpe en el borde de la diana: penalización")
                    self.fxq.force(tip, now, hA)
                elif self._rim_in and d > 0.5 * tg.borde + 0.003:
                    self._rim_in = False
        self._tip_prev = tip.copy() if hA is not None else None
        # flechas de pronacion/supinacion: el plano de la aguja debe CONTENER la normal de la diana
        if hA is not None and self.i < len(self.targets) and hA in self.axes:
            n_t = self.targets[self.i].n; nn = self.needle.normal
            want = nn - (nn @ n_t) * n_t
            want = _unit(want, fb=_perp_basis(n_t)[0])
            self.giro = giro_needed(self.needle, want, self.axes[hA], float(self.p.get("giro_umbral_deg", 25)))
        else:
            self.giro = (0.0, 0)

    def _on_crossing(self, now, tg, q, hand):
        rad = tg.radial(q)
        if rad <= tg.r_in:
            req = self.mano_req[self.i]
            if req and hand != req:
                if self._aviso_mano != self.i:
                    self._aviso_mano = self.i
                    self._say(f"Esta diana se pasa con la mano {req.upper()}: transfiere la aguja", now, True)
                return
            ang = tg.angle_deg(self.needle.tip_dir)
            ok = ang <= self.tol
            self.estado[self.i] = "ok" if ok else "oblicua"; self.angulos[self.i] = round(ang, 1)
            self.prec.append(rad)
            self.fxq.push("needle_ok" if ok else "needle_bad", q, now, hand, force=True)
            if ok:
                self.limpias += 1
                self._say(f"¡Paso limpio! ({ang:.0f}°) · {self.done()}/{self.total()}", now)
            else:
                self.oblicuas += 1
                self._say(f"Paso oblicuo ({ang:.0f}° > {self.tol:.0f}°) · {self.done()}/{self.total()}", now)
            self.i += 1; self._rim_in = False; self.version += 1
        elif rad <= tg.r_in + tg.borde + 0.001:
            if not self._rim_in:
                self._rim_in = True; self.bordes += 1
                self._error("borde_diana", now, "Golpe en el borde de la diana: penalización")
                self.fxq.force(q, now, hand)

    # --- informe / metricas
    def metricas_extra(self):
        return {"dianas_limpias": int(self.limpias)}

    def report(self):
        r = Drill.report(self)
        r["needle_targeting"] = {"limpias": int(self.limpias), "oblicuas": int(self.oblicuas), "bordes": int(self.bordes),
                                 "aguja_suelta": int(self.sueltas), "angulos_deg": list(self.angulos),
                                 "tolerancia_deg": self.tol, "transferencias": int(self.needle.transferencias),
                                 "reset_needle": int(self.resets), "rotaciones_aguja": int(self.rotaciones)}
        r["penalizacion_uniforme"] = round(self._penal(), 2)
        return r

    def _needs_tools(self):
        return True

    def _dyn_key(self):
        return (self.needle.version, tuple(np.round(self.needle.p * 2000).astype(int)),
                tuple(np.round(self.needle.R[:, :2].ravel() * 50).astype(int)), self.i, tuple(self.estado),
                self.hide_ui, self.guia_key(), self.giro[1])

    # --- dibujo
    def _poly(self, img, proj, P, col, rgba, thick=2, closed=False):
        import cv2
        px, _ = proj(np.asarray(P, float))
        if px is None:
            return None
        cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], closed, self._c(col, rgba), thick, cv2.LINE_AA)
        return px

    def draw(self, img, proj, rgba=False):
        import cv2
        for k, tg in enumerate(self.targets):
            st = self.estado[k]
            col = COL_DIANA_OK if st == "ok" else (COL_DIANA_OBLICUA if st == "oblicua" else
                                                    (COL_DIANA_ACTIVA if k == self.i else COL_DIANA_PEND))
            pts = tg.points(32)
            low = pts[int(np.argmin(pts[:, 2]))]
            self._poly(img, proj, np.array([low, [low[0], low[1], self.z0]]), (110, 110, 110), rgba, 2)
            self._disk(img, proj, low[:2], 0.002, (90, 90, 90), rgba)
            self._poly(img, proj, pts, col, rgba, 3 if k == self.i else 2, closed=True)
            if k == self.i and not self.hide_ui:
                self._poly(img, proj, np.array([tg.c + tg.n * 0.007, tg.c]), (255, 255, 255), rgba, 1)
                self._poly(img, proj, np.array([tg.c - tg.n * 0.007, tg.c]), (255, 255, 255), rgba, 1)
        self._poly(img, proj, self.needle.points(), COL_AGUJA, rgba, 3)
        tp, _ = proj(self.needle.tip_pos[None])
        if tp is not None:
            cv2.circle(img, (int(tp[0, 0]), int(tp[0, 1])), 3, self._c((60, 60, 70), rgba), -1, cv2.LINE_AA)
        hA = self.needle.holder
        if not self.hide_ui and self.giro[1] != 0 and hA in self.tools and hA in self.axes:
            P, head = arrow_points(self.tools[hA]["pos"], self.axes[hA], self.giro[1])
            self._poly(img, proj, P, COL_FLECHA, rgba, 3)
            px, _ = proj(head)
            if px is not None:
                cv2.fillPoly(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], self._c(COL_FLECHA, rgba), cv2.LINE_AA)
        for h, tl in self.tools.items():
            self._disk(img, proj, tl["pos"][:2], 0.0012, COL.get(h, COL["neutro"]), rgba, dz=float(tl["pos"][2]) - self.z0)
        if not self.hide_ui:
            _draw_button_guide(self, img, rgba, "Reset Needle (N)", self.guia_text(), self.giro)


def _draw_button_guide(d, img, rgba, label, guia, giro=(0.0, 0)):
    import cv2
    hh, ww = img.shape[:2]
    x0, y0, x1, y1 = d.button_rect(ww, hh); k = max(0.6, min(1.6, hh / 720.0))
    if label:
        cv2.rectangle(img, (x0, y0), (x1, y1), d._c((45, 45, 45), rgba), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), d._c((0, 215, 255), rgba), 1, cv2.LINE_AA)
        cv2.putText(img, label, (x0 + int(6 * k), y1 - int(8 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k,
                    d._c((255, 255, 255), rgba), 1, cv2.LINE_AA)
    txt = ascii_txt(guia)
    if giro[1] != 0:
        txt += "  -  " + ("Supina" if giro[1] > 0 else "Prona") + f" la muneca ({giro[0]:.0f} deg)"
    txt = ascii_txt(txt)
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, 1)
    yb = y0 - int(10 * k)
    cv2.rectangle(img, (x0, yb - th - int(8 * k)), (x0 + tw + int(12 * k), yb + int(4 * k)), d._c((30, 30, 30), rgba), -1)
    cv2.putText(img, txt, (x0 + int(6 * k), yb - int(2 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k,
                d._c((120, 255, 120), rgba), 1, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------------ Ring Tower
def _resample(P, n):
    P = np.asarray(P, float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], int(n))
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)


def rod_rest_shape(base, height, lean_xy, curve=1.0, n=14):
    """Forma en reposo de una varilla: sale vertical de la base y se inclina hacia lean_xy (curva si curve > 1)."""
    t = np.linspace(0, 1, 200)[:, None]
    lean = np.r_[np.asarray(lean_xy, float), 0.0][None]
    P = np.asarray(base, float)[None] + np.array([0.0, 0.0, 1.0])[None] * (t * height) + lean * height * t ** curve
    return _resample(P, n)


class Varilla:
    """Varilla flexible EMPOTRADA: CurveXPBD con w[0] = w[1] = 0 (nodos 0 y 1 fijos: empotramiento rigido de la base y su
    tangente) y vuelta elastica a la forma en reposo (curva/inclinada). push(s, delta): el anillo empuja la varilla."""

    def __init__(self, rest, nombre="", color=None, destino=False, rigidez=0.10):
        self.rest = np.asarray(rest, float).copy(); self.nombre = nombre; self.color = color; self.destino = bool(destino)
        self.curve = CurveXPBD(self.rest, r_hilo=0.0015, masa_total=0.01, substeps=8, compliance_dist=0.0,
                               compliance_bend=1e-8, gravity=(0.0, 0.0, 0.0), damping=0.25, z_suelo=None,
                               self_collision=False, iters=1, lra=False)
        self.curve.pin(0); self.curve.pin(1)                       # empotramiento: w[0] = w[1] = 0
        self.k_rest = float(rigidez)
        self.arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.rest, axis=0), axis=1))])
        self.L = float(self.arc[-1])
        self._push = None; self._rest = True
        self.flex_max = 0.0

    @property
    def x(self):
        return self.curve.x

    @property
    def tip(self):
        return self.curve.x[-1].copy()

    def point(self, s):
        s = float(np.clip(s, 0.0, self.L)); x = self.curve.x
        return np.array([np.interp(s, self.arc, x[:, k]) for k in range(3)])

    def tangent(self, s):
        x = self.curve.x; i = int(np.clip(np.searchsorted(self.arc, float(s)) - 1, 0, len(x) - 2))
        return _unit(x[i + 1] - x[i])

    def nearest_s(self, p):
        """Parametro de arco (reposo) del punto de la varilla actual mas cercano a p."""
        x = self.curve.x; p = np.asarray(p, float)
        A = x[:-1]; B = x[1:]; ab = B - A; L2 = np.maximum((ab * ab).sum(1), 1e-18)
        t = np.clip(((p[None] - A) * ab).sum(1) / L2, 0.0, 1.0)
        d = np.linalg.norm(p[None] - (A + t[:, None] * ab), axis=1); i = int(np.argmin(d))
        return float(self.arc[i] + t[i] * (self.arc[i + 1] - self.arc[i]))

    def push(self, s, delta, alpha=0.6):
        delta = np.asarray(delta, float)
        if float(np.linalg.norm(delta)) < 2e-4:                    # el anillo sigue la curva: sin empuje (sin coste)
            return
        self._push = (float(s), delta * float(alpha))

    def step(self):
        c = self.curve
        if self._push is None and self._rest:
            return 0.0                                             # en reposo y sin empuje: nada que resolver
        if self._push is not None:
            s, dl = self._push
            w = np.exp(-0.5 * ((self.arc - s) / (0.12 * self.L)) ** 2); w[:2] = 0.0
            c.x += w[:, None] * dl[None]
            self._push = None
        c.step()
        free = slice(2, None)
        c.x[free] += self.k_rest * (self.rest[free] - c.x[free])
        c.v[free] *= (1.0 - self.k_rest)
        c.x[0] = self.rest[0]; c.x[1] = self.rest[1]
        f = self.flex()
        self.flex_max = max(self.flex_max, f)
        self._rest = f < 1e-5
        if self._rest:
            c.x[:] = self.rest; c.v[:] = 0.0
        return f

    def flex(self):
        """Flexion = desplazamiento maximo respecto al reposo / longitud (0 = en reposo)."""
        return float(np.linalg.norm(self.curve.x - self.rest, axis=1).max() / max(self.L, 1e-9))


class Anillo:
    def __init__(self, idx, color_i, rod, s, R=0.005, rt=0.001):
        self.idx = idx; self.color_i = int(color_i); self.rod = rod; self.s = float(s); self.R = float(R); self.rt = float(rt)
        self.held = None; self.off = np.zeros(3); self.pos = None; self.normal = np.array([0.0, 0.0, 1.0])
        self.placed = False; self.transfers = 0; self.origen = rod; self.vz = 0.0; self.caido = False; self.settled = True

    def rim_dist(self, q):
        d = np.asarray(q, float) - self.pos; a = float(d @ self.normal)
        rho = float(np.linalg.norm(d - a * self.normal))
        return math.hypot(rho - self.R, a) - self.rt


class RingTowerDrill(_UniformMixin, Drill):
    roles_sugeridos = ROLES_TORRES
    usa_hide_ui = True
    tension_a_metricas = True        # varilla en ROJO (exceso de fuerza) -> tension excesiva en metricas uniformes

    def _setup(self):
        p = self.p
        self.fxq = self.__dict__.get("fxq") or FxQueue()
        self.hide_ui = bool(self.__dict__.get("hide_ui", False))
        nc = int(np.clip(int(p.get("anillos", 3)), 1, len(COLORES_ANILLO)))
        H = float(p.get("alto_mm", 40)) / 1000.0
        self.f_ambar = float(p.get("flex_ambar", 0.10)); self.f_rojo = float(p.get("flex_rojo", 0.22))
        self.transfer = bool(p.get("transferencia", True))
        self.grasp_r = float(p.get("agarre_mm", 4.0)) / 1000.0
        self.slip = float(p.get("desliz_mm", 14.0)) / 1000.0
        R = float(p.get("radio_anillo_mm", 5.0)) / 1000.0
        self.varillas = []
        vs = np.linspace(0.30, 0.70, nc) if nc > 1 else [0.5]
        for i in range(nc):
            nm, col = COLORES_ANILLO[i]
            src = rod_rest_shape(self.p3(self.xy(0.22, vs[i])), H, (0.30, 0.10 * (i - 1)), curve=2.0)
            dst = rod_rest_shape(self.p3(self.xy(0.78, vs[i])), H, (-0.22, -0.08 * (i - 1)), curve=1.0)
            self.varillas.append(Varilla(src, f"origen_{nm}", None, False))
            self.varillas.append(Varilla(dst, f"destino_{nm}", i, True))
        self.anillos = []
        for i in range(nc):
            a = Anillo(i, i, 2 * i, 0.0, R)
            a.s = self._floor(a.rod, a); self._place_on_rod(a)
            self.anillos.append(a)
        self.flex_estado = ["normal"] * len(self.varillas)
        self.excesos = 0; self.transferencias = 0; self.caidas = 0; self.equivocadas = 0; self.sin_transfer = 0
        self.tension_excesiva = False
        self._jaw_prev = {}; self._t_prev = None

    # --- utilidades
    def _floor(self, j, ring):
        """Altura (arco) de reposo de un anillo en la varilla j: base + anillos ya asentados debajo."""
        n = sum(1 for a in self.anillos if a is not ring and a.rod == j and a.held is None and a.settled)
        return 0.003 + n * 0.003

    def _place_on_rod(self, a):
        v = self.varillas[a.rod]
        a.pos = v.point(a.s); a.normal = v.tangent(a.s)

    def total(self):
        return len(self.anillos)

    def done(self):
        return sum(1 for a in self.anillos if a.placed)

    def progress_label(self):
        return f"Anillos {self.done()}/{self.total()}"

    def instruction(self):
        held = [a for a in self.anillos if a.held]
        if not held:
            t = "Agarra un anillo y sácalo siguiendo la curva de su varilla"
        elif any(a.rod is not None and not self.varillas[a.rod].destino for a in held):
            t = "Desliza el anillo hacia la punta sin doblar la varilla"
        elif self.transfer and any(a.transfers == 0 for a in held):
            t = "Pasa el anillo a la otra pinza (transferencia)"
        else:
            t = "Enhebra el anillo en la torre del MISMO color y suéltalo"
        return t + f" · {self.progress_label()}"

    # --- ciclo
    def _update(self, now, tools):
        dt = 1.0 / 60.0 if self._t_prev is None else float(np.clip(now - self._t_prev, 0.0, 0.3))
        self._t_prev = now
        for h, tl in tools.items():
            jaw = tl.get("jaw"); prev = self._jaw_prev.get(h); pos = np.asarray(tl["pos"], float)
            mine = next((a for a in self.anillos if a.held == h), None)
            if mine is not None and jaw != CLOSED:
                mine.held = None; mine.settled = False
                if mine.rod is None:
                    self._say("Anillo suelto fuera de la torre", now)
                self.version += 1
            elif jaw == CLOSED and prev != CLOSED and mine is None:
                cand = sorted(((a.rim_dist(pos), a) for a in self.anillos if not a.placed or a.held is None), key=lambda x: x[0])
                if cand and cand[0][0] <= self.grasp_r:
                    a = cand[0][1]
                    if a.held is not None and a.held != h:
                        a.transfers += 1; self.transferencias += 1
                        self._say(f"Transferencia {a.held[:3].upper()} -> {h[:3].upper()}", now)
                    a.held = h; a.off = a.pos - pos; a.placed = False; a.caido = False; a.settled = False
                    self.fxq.grasp_ok(pos, now, h); self.version += 1
            self._jaw_prev[h] = jaw
        for a in self.anillos:
            if a.held is not None and a.held not in tools:
                a.held = None; a.settled = False
        for a in self.anillos:
            if a.held is not None:
                self._held_ring(a, np.asarray(tools[a.held]["pos"], float) + a.off, now)
            else:
                self._free_ring(a, dt, now)
        exc = False
        for j, v in enumerate(self.varillas):
            f = v.step()
            st = "rojo" if f > self.f_rojo else ("ambar" if f > self.f_ambar else "normal")
            if st == "rojo" and self.flex_estado[j] != "rojo":
                self.excesos += 1
                self.fxq.force(v.tip, now)
                self._say("¡Exceso de fuerza: la varilla se dobla! Sigue su curvatura", now, True); self.msg_err = True
            if st != self.flex_estado[j]:
                self.version += 1
            self.flex_estado[j] = st
            exc = exc or st == "rojo"
        self.tension_excesiva = exc
        for a in self.anillos:
            if a.rod is not None and (a.held is not None or not a.settled):
                self._place_on_rod(a)

    def _held_ring(self, a, target, now):
        if a.rod is not None:
            v = self.varillas[a.rod]
            s = v.nearest_s(target)
            beyond = float((target - v.tip) @ v.tangent(v.L)) > 0.0
            if s >= v.L - 1e-4 and beyond:
                a.rod = None; a.pos = target.copy()
                self._say("Anillo fuera de la varilla", now); self.version += 1
                return
            a.s = max(s, 0.002)
            c = v.point(a.s); e = target - c
            if float(np.linalg.norm(e)) > self.slip:
                a.held = None; a.settled = False
                self._say("Se soltó el anillo (tirón lateral)", now, True); self.version += 1
                return
            v.push(a.s, e)
            a.pos = c; a.normal = v.tangent(a.s)
        else:
            a.pos = target.copy()
            for j, v in enumerate(self.varillas):
                d = float(np.linalg.norm(target - v.tip))
                if d <= a.R * 0.8 and float((target - v.tip) @ v.tangent(v.L)) <= 0.002:
                    a.rod = j; a.s = v.L - 0.0005; a.normal = v.tangent(a.s)
                    self._say("Anillo enhebrado", now); self.version += 1
                    break

    def _free_ring(self, a, dt, now):
        if a.rod is not None:
            if a.settled:
                return
            fl = self._floor(a.rod, a)
            a.s = max(fl, a.s - 0.08 * dt)
            if a.s <= fl + 1e-9:
                a.settled = True; self.version += 1
                v = self.varillas[a.rod]
                if v.destino:
                    if v.color == a.color_i:
                        a.placed = True
                        self.fxq.push("knot_ok", v.point(a.s), now, force=True)
                        if self.transfer and a.transfers == 0:
                            self.sin_transfer += 1
                            self._error("sin_transferencia", now, "Colocado sin pasarlo a la otra mano: penalización")
                        else:
                            self._say(f"¡Anillo colocado! {self.done()}/{self.total()}", now)
                    else:
                        self.equivocadas += 1
                        self._error("torre_equivocada", now, "Torre equivocada: coloca cada anillo en la de su color")
        else:
            zr = self.z0 + a.rt
            if a.pos[2] > zr + 1e-6:
                a.vz -= 9.81 * dt
                a.pos = a.pos + np.array([0.0, 0.0, a.vz * dt])
                if a.pos[2] <= zr:
                    a.pos[2] = zr; a.vz = 0.0; a.normal = np.array([0.0, 0.0, 1.0])
                    if not a.caido:
                        a.caido = True; self.caidas += 1
                        self._error("anillo_caido", now, "Anillo caído: recógelo")
                self.version += 1

    # --- informe / metricas
    def metricas_extra(self):
        return {"anillos_colocados": int(self.done()), "flexion_excesiva_eventos": int(self.excesos)}

    def report(self):
        r = Drill.report(self)
        r["ring_tower"] = {"colocados": int(self.done()), "transferencias": int(self.transferencias),
                           "exceso_fuerza": int(self.excesos), "caidas": int(self.caidas),
                           "torre_equivocada": int(self.equivocadas), "sin_transferencia": int(self.sin_transfer),
                           "flexion_max": round(max(v.flex_max for v in self.varillas), 3),
                           "umbral_ambar": self.f_ambar, "umbral_rojo": self.f_rojo}
        r["penalizacion_uniforme"] = round(self._penal(), 2)
        return r

    def _needs_tools(self):
        return True

    def _dyn_key(self):
        return (tuple(tuple(np.round(a.pos * 2000).astype(int)) for a in self.anillos),
                tuple(tuple(np.round(v.x[-1] * 2000).astype(int)) for v in self.varillas), tuple(self.flex_estado),
                self.hide_ui)

    # --- dibujo
    def draw(self, img, proj, rgba=False):
        import cv2
        for j, v in enumerate(self.varillas):
            st = self.flex_estado[j]
            base_col = COLORES_ANILLO[v.color][1] if v.destino else (120, 120, 120)
            self._disk(img, proj, v.rest[0][:2], 0.005, base_col, rgba)
            col = COL_ROJO if st == "rojo" else (COL_AMBAR if st == "ambar" else COL_VARILLA)
            px, _ = proj(v.x)
            if px is not None:
                cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], False, self._c(col, rgba), 4, cv2.LINE_AA)
        for a in self.anillos:
            P = circle3d(a.pos, a.normal, a.R, 24)
            px, _ = proj(P)
            if px is None:
                continue
            col = COLORES_ANILLO[a.color_i][1]
            cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, self._c(col, rgba), 3, cv2.LINE_AA)
            if a.held:
                cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, self._c((255, 255, 255), rgba), 1,
                              cv2.LINE_AA)
        for h, tl in self.tools.items():
            self._disk(img, proj, tl["pos"][:2], 0.0012, COL.get(h, COL["neutro"]), rgba, dz=float(tl["pos"][2]) - self.z0)
        if not self.hide_ui:
            _draw_button_guide(self, img, rgba, "", self.instruction())

    button_rect = _NeedleUI.button_rect


CLASSES = {"drill_needle_targeting": NeedleTargetingDrill, "drill_ring_tower": RingTowerDrill}


# ------------------------------------------------------------------------------------------------ demos
def _ik_tip(d, hand, tip_target, guess):
    pos = np.asarray(guess, float).copy(); tip_target = np.asarray(tip_target, float)
    for _ in range(10):
        F = frame_from_axis(tool_axis(hand, {"pos": pos}))
        t = d.needle.tip_for(pos, F)
        if t is None:
            return pos
        pos = pos + (tip_target - t)
    return pos


def _tipdir_at(d, hand, pos):
    pr = d.needle.pose_for(pos, frame_from_axis(tool_axis(hand, {"pos": pos})))
    a = d.needle.arc
    return _unit(pr[1] @ np.array([-math.sin(a), math.cos(a), 0.0]))


def demo_targeting(d, run_multi):
    """Guion determinista: toma la aguja con la DERECHA, orienta la aguja (l/L) para cada diana, transfiere cuando la
    diana lo pide y pasa la punta por el centro siguiendo la normal."""
    idle = {"izquierda": d.p3(d.xy(0.10, 0.15), 0.02), "derecha": d.p3(d.xy(0.90, 0.15), 0.02)}
    st = {"izquierda": idle["izquierda"].copy(), "derecha": idle["derecha"].copy(), "j_izquierda": OPEN, "j_derecha": OPEN}

    def go(hand=None, pos=None, jaw=None, n=1, tag=None, other=None):
        p0 = st[hand].copy() if hand else None
        if jaw is not None and hand:
            st["j_" + hand] = jaw
        for k in range(n):
            if hand and pos is not None:
                st[hand] = p0 + (np.asarray(pos, float) - p0) * (k + 1) / n
            run_multi({h: (st[h].copy(), st["j_" + h], False) for h in HANDS}, 1, tag=tag if k == n - 1 else None)

    def go_tip(hand, tip, n):
        t0 = d.needle.tip_pos.copy()
        for k in range(n):
            q = t0 + (np.asarray(tip, float) - t0) * (k + 1) / n
            st[hand] = _ik_tip(d, hand, q, st[hand])
            run_multi({h: (st[h].copy(), st["j_" + h], False) for h in HANDS}, 1)

    A = "derecha"
    top = d.needle.p + d.needle.R @ np.array([0.0, d.needle.radius, 0.0])
    st[A] = top + np.array([0.0, 0.0, 0.02])
    go(A, top, OPEN, 20); go(A, None, CLOSED, 3)
    go(A, top + np.array([0.0, 0.0, 0.03]), None, 15)
    for i, tg in enumerate(d.targets):
        h = d.mano_req[i] or d.needle.holder
        if h != d.needle.holder:
            old = d.needle.holder
            q = d.needle.points()[3]
            go(h, q + np.array([0.0, 0.0, 0.01]), OPEN, 25); go(h, q, None, 10); go(h, None, CLOSED, 3)
            go(old, None, OPEN, 3); go(old, idle[old], None, 15)
        # orientacion: el giro (pasos de l/L) que mejor alinea la punta con la normal de la diana
        best = (1e9, 0, 1.0)
        for k in range(24):
            pos = _ik_tip(d, h, tg.c, st[h]); td = _tipdir_at(d, h, pos)
            ang = tg.angle_deg(td)
            if ang < best[0]:
                best = (ang, k, 1.0 if float(td @ tg.n) >= 0 else -1.0)
            d.needle.rotate_in_holder(GIRO_PASO_DEG)
        for _ in range(best[1] if best[1] <= 12 else 24 - best[1]):
            d.rotate(GIRO_PASO_DEG if best[1] <= 12 else -GIRO_PASO_DEG)
        sg = best[2]
        safe = d.z0 + 0.04
        cur = d.needle.tip_pos.copy()
        go_tip(h, np.array([cur[0], cur[1], max(cur[2], safe)]), 15)
        pre = tg.c - sg * tg.n * 0.02
        go_tip(h, np.array([pre[0], pre[1], max(pre[2], safe)]), 30)
        go_tip(h, pre, 25)
        go_tip(h, tg.c + sg * tg.n * 0.01, 30)
        go(n=2, tag="mitad" if i == len(d.targets) // 2 else None)
        out = d.needle.tip_pos.copy()
        go_tip(h, np.array([out[0], out[1], max(out[2], safe)]), 15)
    go(n=3, tag="final")


def demo_ring_tower(d, run_multi):
    """Guion determinista: la DERECHA saca cada anillo siguiendo la curva de su varilla, lo pasa a la IZQUIERDA y esta
    lo enhebra en la torre destino del mismo color."""
    idle = {"izquierda": d.p3(d.xy(0.10, 0.12), 0.05), "derecha": d.p3(d.xy(0.90, 0.12), 0.05)}
    st = {"izquierda": idle["izquierda"].copy(), "derecha": idle["derecha"].copy(), "j_izquierda": OPEN, "j_derecha": OPEN}

    def go(hand=None, pos=None, jaw=None, n=1, tag=None):
        p0 = st[hand].copy() if hand else None
        if jaw is not None and hand:
            st["j_" + hand] = jaw
        for k in range(n):
            if hand and pos is not None:
                st[hand] = p0 + (np.asarray(pos, float) - p0) * (k + 1) / n
            run_multi({h: (st[h].copy(), st["j_" + h], False) for h in HANDS}, 1, tag=tag if k == n - 1 else None)

    A, B = "derecha", "izquierda"
    for i, a in enumerate(d.anillos):
        src = d.varillas[a.rod]
        e = _unit(np.cross(a.normal, [0.0, 1.0, 0.0]))
        g = a.pos + a.R * e
        go(A, g + np.array([0.0, 0.0, 0.015]), OPEN, 30); go(A, g, None, 12); go(A, None, CLOSED, 3)
        off = a.pos - st[A]
        for s in np.linspace(a.s, src.L, 50):
            go(A, src.rest[0] * 0 + _rest_point(src, s) - off, None, 1)
        tipdir = src.tangent(src.L)
        go(A, _rest_point(src, src.L) + tipdir * 0.012 - off, None, 15)
        go(A, st[A] + np.array([0.0, 0.0, 0.01]), None, 10, tag="mitad" if i == 0 else None)
        g2 = a.pos - a.R * e
        go(B, g2 + np.array([0.0, 0.0, 0.012]), OPEN, 30); go(B, g2, None, 12); go(B, None, CLOSED, 3)
        go(A, None, OPEN, 3); go(A, idle[A], None, 15)
        offB = a.pos - st[B]
        dst = next(v for v in d.varillas if v.destino and v.color == a.color_i)
        tdir = dst.tangent(dst.L)
        go(B, dst.tip + tdir * 0.012 - offB, None, 40)
        for s in np.linspace(dst.L + 0.006, dst.L - 0.012, 30):
            p = _rest_point(dst, s) if s <= dst.L else dst.tip + tdir * (s - dst.L)
            go(B, p - offB, None, 1)
        go(B, None, OPEN, 3)
        go(B, st[B] + np.array([0.0, 0.0, 0.015]), None, 10)
        go(B, idle[B], None, 15)
        go(n=40)
    go(n=3, tag="final")


def _rest_point(v, s):
    s = float(np.clip(s, 0.0, v.L))
    return np.array([np.interp(s, v.arc, v.rest[:, k]) for k in range(3)])


def demo(d, run_multi):
    if isinstance(d, NeedleTargetingDrill):
        demo_targeting(d, run_multi)
    elif isinstance(d, RingTowerDrill):
        demo_ring_tower(d, run_multi)
