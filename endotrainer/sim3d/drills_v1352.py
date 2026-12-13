"""1.3.52 (Bloque B): ejercicios de sutura y nudo virtual SIN hilo fisico (motor en sutura_virtual.py).

  drill_nudo_virtual     Nudo virtual / Knot Tying (Da Vinci Knot Tying + LAP Mentor Vaginal Cuff): punto ya pasado
                         en una incision corta; toma la aguja (portaagujas), envuelve el hilo azul alrededor de la otra
                         pinza (>= 1 vuelta = seminudo, >= 2 = nudo de cirujano), toma la cola amarilla y tensa en
                         escuadra. Requisito por dificultad: 'valor' de lanzadas (cirujano = 2, seminudo = 1).
  drill_sutura_continua  Sutura continua / Railroad Track (Da Vinci Railroad Track + LapSim Jejunojejunal Suturing):
                         cierre de enterotomia de bordes paralelos con 4 puntos guiados (amarillo -> verde), aproximacion
                         progresiva de los bordes al tensar cada punto y nudo final.
Teclas (solo con estos ejercicios): N = Reset Needle (tambien boton en pantalla, abajo a la izquierda; 1.3.53: R ya no,
porque en OpenCV/GTK la flecha arriba llega como 82 = 'R' y reiniciaba la aguja sin querer),
l = pronar / L = supinar la aguja en el portaagujas (emula el giro de muneca: la camara no ve el roll de la pinza).
Hide UI (H) oculta la micro-guia, las flechas y el boton. Metricas uniformes como en los drills de 1.3.51 (economia,
colisiones, tension excesiva del hilo, salidas de campo). Valores APROXIMADOS (no validados)."""
import math

import numpy as np

from .drills_v1351 import _UniformMixin
from .entrenamiento import CLOSED, COL, OPEN, Drill, HANDS
from .fx_events import FxQueue
from .sutura_virtual import (AGARRE_COLA_M, COL_AGUJA, COL_COLA, COL_FLECHA, COL_HILO, COL_OBJ_ACTIVO, COL_OBJ_OK,
                             COL_OBJ_PEND, GIRO_PASO_DEG, GUIA, TENSION_EXCESIVA, TENSION_OK, CurvedNeedle, Herida,
                             HiloVirtual, KnotTracker, StitchTracker, arrow_points, ascii_txt, frame_from_axis, giro_needed,
                             tool_axis)
from .tool_collider import ToolCollider

ROLES_SUTURA = {"izquierda": "grasper", "derecha": "maryland"}
KEYS_SUTURA = {"reset_needle": ("N",), "pronar": "l", "supinar": "L"}     # 1.3.53: sin "R" (flecha arriba en GTK)
ANCLA_ANIM_S = 0.4


def loop_path(p0, p1, length, n, perp):
    """n puntos EQUIESPACIADOS (longitud de arco total 'length') de p0 a p1 con una comba sinusoidal en 'perp'."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); perp = np.asarray(perp, float)
    perp = perp / max(np.linalg.norm(perp), 1e-12)
    u = np.linspace(0, 1, 400)[:, None]
    chord = float(np.linalg.norm(p1 - p0))

    def curve(b):
        return p0[None] * (1 - u) + p1[None] * u + b * np.sin(np.pi * u) * perp[None]

    def L(b):
        c = curve(b)
        return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
    if length <= chord + 1e-9:
        c = curve(0.0)
    else:
        lo, hi = 0.0, length
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if L(mid) < length else (lo, mid)
        c = curve(0.5 * (lo + hi))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    t = np.linspace(0, s[-1], int(n))
    return np.stack([np.interp(t, s, c[:, k]) for k in range(3)], 1)


def needle_pose_arch(center, tangent_xy):
    """Aguja 'en puente' (arco hacia arriba, punta hacia abajo) con el plano perpendicular a tangent_xy: R con
    normal = -tangente. La punta queda en +n (n = normal en el plano de la tangente) y el ojo en -n."""
    t = np.r_[np.asarray(tangent_xy, float), 0.0]; t /= max(np.linalg.norm(t), 1e-12)
    n = np.array([-t[1], t[0], 0.0])
    x_l = -n; y_l = np.array([0.0, 0.0, 1.0]); z_l = np.cross(x_l, y_l)
    return np.asarray(center, float), np.stack([x_l, y_l, z_l], 1)


class _SuturaBase(_UniformMixin, Drill):
    roles_sugeridos = ROLES_SUTURA
    usa_eje_pinza = True               # app3d anade tools[mano]['axis'] (trocar -> punta) para orientar la aguja
    usa_hide_ui = True                 # app3d copia instr.hide_ui en self.hide_ui
    tension_a_metricas = True          # tension excesiva del hilo -> metricas uniformes
    keys = KEYS_SUTURA

    # --- montaje comun
    def _setup(self):
        p = self.p
        self.fxq = self.__dict__.get("fxq") or FxQueue()
        self.hide_ui = bool(self.__dict__.get("hide_ui", False))
        self.n_nodos = int(np.clip(int(p.get("nodos", 72)), 60, 96))
        self.hilo_m = float(p.get("hilo_mm", 75)) / 1000.0
        self.tension_ok = float(p.get("tension_ok", TENSION_OK))
        self.axes = {}; self.frames = {}; self.cols = {}
        self._jaw_prev = {}; self.tension_excesiva = False; self._tens_prev = False; self._held_off = {}; self.estiramiento = 1.0
        self.rotaciones = 0; self.resets = 0; self.giro = (0.0, 0)
        self.ancla = None; self._ancla_anim = None
        self.knot = KnotTracker(self.tension_ok, float(p.get("angulo_escuadra_deg", 120)), float(p.get("sostener_s", 0.15)),
                                float(p.get("ventana_lazo_s", 3.0)))
        self.vueltas_max = 0.0
        self._setup_escena()
        self.ki = self.hilo.cola_i0

    def _make_needle(self, center, tangent_xy):
        c, R = needle_pose_arch(center, tangent_xy)
        r = float(self.p.get("radio_aguja_mm", 12)) / 1000.0
        c = c.copy(); c[2] = self.z0 + 0.001
        return CurvedNeedle(c, R, radius=r, z_suelo=self.z0)

    # --- teclas / boton
    def handle_key(self, kc):
        """Tecla (codigo) -> accion aplicada o None. N Reset Needle, l pronar, L supinar."""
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
        """Reset Needle: aguja a su soporte, hilo recolocado y sin nodos pegados/agarrados (la cola sigue en su sitio)."""
        self.needle.reset(); self.resets += 1
        self.hilo.release_sticky()
        for h in list(self.hilo.held):
            node = self.hilo.held.pop(h)
            if node != self.ki:
                self.hilo.unpin(node)
        self._relayout_thread()
        self._on_reset_needle()
        self.knot.estado = "envolver"; self.knot.reset_barrido(); self.knot._hist = []
        self._say("Aguja en su soporte (Reset Needle)", self.t if now is None else now)
        self.version += 1

    def _on_reset_needle(self):
        pass

    def _relayout_thread(self):
        eye = self.needle.eye_pos
        if self.ancla is not None:
            a = self.ancla
            pts = loop_path(a, eye, self.hilo.arc_rest(0, self.ki), self.ki + 1, [0.0, 1.0, 0.0])[::-1]
            self.hilo.x[:self.ki + 1] = pts; self.hilo.v[:self.ki + 1] = 0.0
        else:
            pts = loop_path(eye, eye + np.array([-0.02, -0.015, 0.0]), self.hilo.rest_length(), self.hilo.n, [0.0, -1.0, 0.0])
            self.hilo.x[:] = pts; self.hilo.v[:] = 0.0
        self.hilo.xp[:] = self.hilo.x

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

    # --- ancla del hilo en el tejido
    def set_ancla(self, pos, now=None, anim=True):
        """Paso del hilo por el tejido (nodo ki anclado). Con now y anim: el ancla se desliza en ANCLA_ANIM_S."""
        pos = np.asarray(pos, float).copy()
        if self.ki not in self.hilo.anchor:
            self.hilo.pin(self.ki, self.hilo.x[self.ki].copy() if (anim and now is not None) else pos)
        if anim and now is not None:
            self._ancla_anim = (self.hilo.x[self.ki].copy(), pos, float(now))
        else:
            self._ancla_anim = None; self.hilo.set_anchor(self.ki, pos)
        self.ancla = pos

    def _ancla_now(self, now):
        if self.ancla is None:
            return None
        if self._ancla_anim is None:
            return self.ancla
        p0, p1, t0 = self._ancla_anim
        f = float(np.clip((now - t0) / ANCLA_ANIM_S, 0.0, 1.0))
        if f >= 1.0:
            self._ancla_anim = None
        return p0 + (p1 - p0) * f

    # --- ciclo
    def _fase_nudo(self):
        return True

    def _plano_ataque(self):
        return None

    def _update(self, now, tools):
        self.axes = {h: tool_axis(h, tl) for h, tl in tools.items()}
        self.frames = {h: frame_from_axis(self.axes[h], float(tl.get("roll") or 0.0)) for h, tl in tools.items()}
        self.cols = {h: ToolCollider.from_tool(h, tl, axis=self.axes[h]) for h, tl in tools.items()}
        tl_ax = {h: {**tl, "axis": self.axes[h]} for h, tl in tools.items()}
        held_prev = self.needle.holder
        for e in self.needle.update(tl_ax, self.z0, self.frames):
            if e[0] == "agarre":
                self._say("Aguja tomada", now); self.fxq.grasp_ok(self.needle.p, now, e[1])
            elif e[0] == "transferencia":
                self._say(f"Transferencia de la aguja {e[1][:3].upper()} -> {e[2][:3].upper()}", now)
                self.fxq.grasp_ok(self.needle.p, now, e[2])
            elif e[0] == "suelta":
                self._say("Aguja suelta (N = Reset Needle)", now)
        if held_prev is not None and self.needle.holder is None:
            self.hilo.release_sticky()
        H = self.hilo
        # cola amarilla: una pinza que cierra cerca la toma; abrir la suelta
        for h, tl in tools.items():
            jaw = tl.get("jaw"); closing = jaw == CLOSED and self._jaw_prev.get(h) != CLOSED
            if h in H.held and jaw != CLOSED:
                node = H.held.pop(h)
                if node != self.ki:
                    H.unpin(node)
            if closing and h != self.needle.holder and h not in H.held and self.ancla is not None:
                pos = np.asarray(tl["pos"], float)
                d = np.linalg.norm(H.x[self.ki + 1:] - pos[None], axis=1)
                j = int(np.argmin(d)) if len(d) else -1
                if j >= 0 and d[j] <= AGARRE_COLA_M:
                    node = self.ki + 1 + j
                    if node in H.sticky:
                        H.sticky.pop(node)
                    # sin tiron: el nodo se ancla donde esta y sigue a la punta con ese desfase (<= 4 mm)
                    H.held[h] = node; self._held_off[h] = H.x[node] - pos; H.pin(node); self.fxq.grasp_ok(pos, now, h)
            self._jaw_prev[h] = jaw
        for h in list(H.held):
            if h not in tools:
                node = H.held.pop(h)
                if node != self.ki:
                    H.unpin(node)
        # anclajes: ojo de la aguja, cola agarrada, paso por el tejido, nodos pegados a la pinza contraria
        H.set_anchor(0, self.needle.eye_pos)
        for h, node in H.held.items():
            H.set_anchor(node, np.asarray(tools[h]["pos"], float) + self._held_off.get(h, 0.0))
        a = self._ancla_now(now)
        if a is not None:
            H.set_anchor(self.ki, a)
        H.update_sticky({h: np.asarray(tl["pos"], float) for h, tl in tools.items()}, self.frames)
        H.colliders = list(self.cols.values())
        H.skip_tool = {self.needle.holder: np.arange(0, 6)} if self.needle.holder else {}
        H.step()
        hA = self.needle.holder; hB = None if hA is None else ("derecha" if hA == "izquierda" else "izquierda")
        if self._fase_nudo() and self.ancla is not None and hB in self.cols and self.knot.estado == "envolver":
            H.capture(self.cols[hB], self.frames[hB], hB, self.ki - 1)
        # tension excesiva del hilo (estiramiento medio entre ojo y ancla o de todo el hilo)
        # (mientras hay nodos pegados a la pinza contraria -enrollando- la friccion simulada no cuenta como tension)
        # tension excesiva = los extremos del tramo se separan MAS que su longitud en reposo (cuerda / reposo > 1,12:
        # se esta estirando el hilo); el estiramiento medio de la polilinea queda en el informe como dato
        self.estiramiento = H.stretch_between(0, self.ki) if self.ancla is not None else H.stretch_between(0, H.n - 1)
        cr = [H.chord_ratio(0, self.ki)] if self.ancla is not None else [0.0]
        cr += [H.chord_ratio(self.ki, nd) for nd in H.held.values() if nd > self.ki + 2]
        self.tension_excesiva = bool(max(cr) > TENSION_EXCESIVA and not H.sticky)
        if self.tension_excesiva and not self._tens_prev:
            self.fxq.force(self.ancla if self.ancla is not None else self.needle.eye_pos, now)
            self._say("¡Tensión excesiva del hilo!", now, True); self.msg_err = True
        self._tens_prev = self.tension_excesiva
        self._update_sutura(now, tools)
        if self._fase_nudo() and self.ancla is not None:
            for e in self.knot.update(now, H, self.needle, tools, self.cols, self.ki, self._ancla_now(now), self.fxq):
                if e[0] == "lazo":
                    H.release_sticky()
                    H.lay_straight(0, self.ki, H.x[0], H.x[self.ki])
                    self._say("Lazo hecho" + (" (2 vueltas: nudo de cirujano)" if e[1] >= 2 else " (1 vuelta)")
                              + ": tensa en escuadra", now)
                elif e[0] == "nudo":
                    H.release_sticky(); H.lay_straight(0, self.ki, H.x[0], H.x[self.ki])
                    self._on_knot(now, e[1])
                elif e[0] == "cola_suelta":
                    self._say("Se soltó la cola: vuelve a envolver", now)
            self.vueltas_max = max(self.vueltas_max, self.knot.vueltas)
        pl = self._plano_ataque()
        if pl is not None and hA is not None:
            self.giro = giro_needed(self.needle, pl, self.axes[hA], float(self.p.get("giro_umbral_deg", 25)))
        else:
            self.giro = (0.0, 0)

    def _update_sutura(self, now, tools):
        pass

    def _on_knot(self, now, tipo):
        pass

    # --- micro-guia
    def guia_key(self):
        if self.t_fin is not None:
            return "fin"
        if self.needle.holder is None and self.knot.estado != "traccion":
            return "agarra"
        k = self.knot
        if k.estado == "soltar":
            return "suelta"
        if k.estado == "traccion":
            return k.aviso if k.aviso in ("aprieta", "escuadra") else "cola"
        return "cola" if k.vueltas >= 0.9 else "envuelve"

    def guia_text(self):
        return GUIA.get(self.guia_key(), "")

    def instruction(self):
        return self.guia_text() + f" · {self.progress_label()}"

    # --- informe
    def report(self):
        r = Drill.report(self)
        k = self.knot
        r["sutura"] = {"lanzadas": list(k.lanzadas), "valor_nudo": k.valor(), "nudos_cirujano": k.n_cirujano(),
                       "seminudos": k.n_seminudos(), "vueltas_max": round(float(self.vueltas_max), 2),
                       "avisos_aprieta": int(k.avisos.get("aprieta", 0)), "avisos_escuadra": int(k.avisos.get("escuadra", 0)),
                       "agarres_aguja": int(self.needle.agarres), "transferencias": int(self.needle.transferencias),
                       "reset_needle": int(self.resets), "rotaciones_aguja": int(self.rotaciones)}
        r["penalizacion_uniforme"] = round(self._penal(), 2)
        return r

    def _needs_tools(self):
        return True

    def _dyn_key(self):
        H = self.hilo
        return (self.needle.version, tuple(np.round(self.needle.p * 2000).astype(int)),
                tuple(np.round(self.needle.R[:, :2].ravel() * 50).astype(int)),
                tuple(np.round(H.x[::3] * 1000).astype(int).ravel()), self.hide_ui, self.guia_key(), self.giro[1],
                self.knot.version, self._esc_key())

    def _esc_key(self):
        return None

    # --- dibujo
    def _poly(self, img, proj, P, col, rgba, thick=2, closed=False):
        import cv2
        px, _ = proj(np.asarray(P, float))
        if px is None:
            return None
        pts = np.round(px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], closed, self._c(col, rgba), thick, cv2.LINE_AA)
        return pts

    def _draw_escena(self, img, proj, rgba):
        pass

    def draw(self, img, proj, rgba=False):
        import cv2
        self._draw_escena(img, proj, rgba)
        H = self.hilo
        self._poly(img, proj, H.x[:self.ki + 1], COL_HILO, rgba, 2)
        self._poly(img, proj, H.x[self.ki:], COL_COLA, rgba, 3)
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
            hh, ww = img.shape[:2]
            x0, y0, x1, y1 = self.button_rect(ww, hh); k = max(0.6, min(1.6, hh / 720.0))
            cv2.rectangle(img, (x0, y0), (x1, y1), self._c((45, 45, 45), rgba), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), self._c((0, 215, 255), rgba), 1, cv2.LINE_AA)
            cv2.putText(img, "Reset Needle (N)", (x0 + int(6 * k), y1 - int(8 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k,
                        self._c((255, 255, 255), rgba), 1, cv2.LINE_AA)
            txt = ascii_txt(self.guia_text())
            if self.giro[1] != 0:
                txt += "  ·  " + ("Supina" if self.giro[1] > 0 else "Prona") + f" la muneca ({self.giro[0]:.0f} deg)"
            txt = ascii_txt(txt)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, 1)
            yb = y0 - int(10 * k)
            cv2.rectangle(img, (x0, yb - th - int(8 * k)), (x0 + tw + int(12 * k), yb + int(4 * k)), self._c((30, 30, 30), rgba), -1)
            cv2.putText(img, txt, (x0 + int(6 * k), yb - int(2 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k,
                        self._c((120, 255, 120), rgba), 1, cv2.LINE_AA)


class NudoVirtualDrill(_SuturaBase):
    def _setup_escena(self):
        p = self.p
        c = self.xy(0.5, 0.5)
        self.herida = Herida(self.xy(0.38, 0.5), self.xy(0.62, 0.5), self.z0, float(p.get("gap_mm", 4)), 1,
                             float(p.get("mordida_mm", 3)), 0.5, 0.5)
        self.knot_pt = self.p3(c)
        self.needle = self._make_needle(self.p3(self.xy(0.78, 0.62)), (1.0, 0.0))
        n = self.n_nodos; seg = self.hilo_m / (n - 1); ki = int(round(0.85 * (n - 1)))
        eye = self.needle.eye_pos
        side = loop_path(self.knot_pt, eye, ki * seg, ki + 1, [0.0, -1.0, 0.0])[::-1]           # nodo 0 = ojo
        tail = self.knot_pt[None] + np.array([-1.0, 0.0, 0.0])[None] * (np.arange(1, n - ki)[:, None] * seg)
        self.hilo = HiloVirtual(np.concatenate([side, tail]), z_suelo=self.z0)
        self.hilo.cola_i0 = ki
        self.ki = ki
        self.set_ancla(self.knot_pt, anim=False)
        self.req = int(p.get("valor_req", 2)); self.req_cir = bool(p.get("requiere_cirujano", False))

    def total(self):
        return self.req

    def done(self):
        v = min(self.knot.valor(), self.req)
        if self.req_cir and self.knot.n_cirujano() < 1:
            v = min(v, self.req - 1)
        return v

    def progress_label(self):
        k = self.knot
        return f"Nudo {self.done()}/{self.total()} (cirujano {k.n_cirujano()} · seminudos {k.n_seminudos()})"

    def _on_knot(self, now, tipo):
        if not self.herida.bloqueada:
            self.herida.aproximar(0, 0.92); self.herida.bloqueada = True        # nudo: cierre inmediato y bloqueado
        self._say(("¡Nudo de cirujano!" if tipo == "cirujano" else "¡Seminudo!") + f" {self.done()}/{self.total()}", now)

    def _update_sutura(self, now, tools):
        self.herida.update(now)

    def _esc_key(self):
        return self.herida.version

    def _draw_escena(self, img, proj, rgba):
        _draw_herida(self, img, proj, rgba, self.herida)

    def report(self):
        r = _SuturaBase.report(self)
        r["sutura"].update({"valor_requerido": self.req, "requiere_cirujano": self.req_cir,
                            "gap_final_mm": round(1000 * self.herida.gap_puntos(), 2)})
        return r


def _draw_herida(d, img, proj, rgba, hd):
    import cv2
    e1, e2 = hd.edges()
    px1, _ = proj(e1); px2, _ = proj(e2)
    if px1 is None or px2 is None:
        return
    poly = np.concatenate([px1, px2[::-1]]).round().astype(np.int32).reshape(-1, 1, 2)
    # pad alrededor (tejido) y hueco de la herida (rojo oscuro)
    m = hd.mordida * 3.0
    C = np.concatenate([e1 + np.r_[hd.nrm * m, 0.0], (e2 - np.r_[hd.nrm * m, 0.0])[::-1]])
    pc, _ = proj(C)
    if pc is not None:
        cv2.fillPoly(img, [pc.round().astype(np.int32).reshape(-1, 1, 2)], d._c((120, 140, 215), rgba), cv2.LINE_AA)
    cv2.fillPoly(img, [poly], d._c((40, 30, 120), rgba), cv2.LINE_AA)
    cv2.polylines(img, [px1.round().astype(np.int32).reshape(-1, 1, 2)], False, d._c((150, 120, 235), rgba), 2, cv2.LINE_AA)
    cv2.polylines(img, [px2.round().astype(np.int32).reshape(-1, 1, 2)], False, d._c((150, 120, 235), rgba), 2, cv2.LINE_AA)


class SuturaContinuaDrill(_SuturaBase):
    def _setup_escena(self):
        p = self.p
        self.herida = Herida(self.xy(0.25, 0.5), self.xy(0.75, 0.5), self.z0, float(p.get("gap_mm", 6)), int(p.get("puntos", 4)),
                             float(p.get("mordida_mm", 3)), 0.15, 0.85)
        self.st = StitchTracker(self.herida, float(p.get("radio_objetivo_mm", 3)), self.tension_ok, float(p.get("aprox", 0.75)))
        self.needle = self._make_needle(self.p3(self.xy(0.18, 0.78)), (1.0, 0.0))
        n = self.n_nodos
        eye = self.needle.eye_pos
        pts = loop_path(eye, eye + np.array([-0.012, -0.02, 0.0]), self.hilo_m, n, [-1.0, 0.0, 0.0])
        self.hilo = HiloVirtual(pts, z_suelo=self.z0)
        self.ki = self.hilo.cola_i0
        self.valor_nudo = int(p.get("valor_nudo", 2))
        self.malos = 0; self.knot_pt = None; self.cruces = []      # (entrada_xy, salida_xy) de cada punto pasado

    def _fase_nudo(self):
        return self.st.fase == "fin"

    def _plano_ataque(self):
        if self.st.fase in ("pasar", "salir"):
            return np.r_[self.herida.t, 0.0]
        return None

    def _on_reset_needle(self):
        if self.st.fase in ("salir", "extraer"):            # la aguja estaba en el tejido: se repite el punto
            self.st.ok[self.st.i] = [False, False]; self.st.fase = "pasar"; self.st.version += 1
        self.st._tip_prev = None

    def _update_sutura(self, now, tools):
        hd = self.herida
        hd.update(now)
        for e in self.st.update(now, self.needle, self.hilo, self.ki if self.ancla is not None else None, self.fxq,
                                self.needle.holder or ""):
            if e[0] == "entrada":
                if e[3]:
                    self._say(f"Entrada correcta ({e[2]:.0f}° con la normal)", now)
                else:
                    self.malos += 1
                    self._say(f"Ángulo de entrada mejorable ({e[2]:.0f}°): entra perpendicular", now)
            elif e[0] == "salida":
                self._say("Salida correcta: extrae la aguja", now)
            elif e[0] == "fuera":
                self._error("punto_fuera", now, "Error: la aguja no pasó por el punto amarillo")
            elif e[0] == "extraida":
                i = e[1]
                self.cruces.append((hd.target_xy(i, 0).copy(), hd.target_xy(i, 1).copy()))
                self.set_ancla(self.p3(e[2]), now, anim=True)
                self._say("Tensa el hilo para aproximar los bordes", now)
            elif e[0] == "tensado":
                self._say(f"Punto {e[1] + 1}/{self.st.n()}: bordes aproximados", now)
                if self.st.fase == "fin":
                    self.knot_pt = self.ancla.copy()

    def _on_knot(self, now, tipo):
        if self.knot.valor() >= self.valor_nudo and not self.herida.bloqueada:
            self.herida.bloqueada = True
            for i in range(self.st.n()):
                self.herida.aproximar(i, 0.5)                                # nudo final: cierre inmediato
        self._say(("¡Nudo de cirujano!" if tipo == "cirujano" else "¡Seminudo!")
                  + (" Cierre bloqueado" if self.herida.bloqueada else f" · nudo {self.knot.valor()}/{self.valor_nudo}"), now)

    def total(self):
        return self.st.n() + 1

    def done(self):
        return self.st.hechos() + (1 if self.knot.valor() >= self.valor_nudo else 0)

    def progress_label(self):
        return f"Puntos {self.st.hechos()}/{self.st.n()} · nudo {min(self.knot.valor(), self.valor_nudo)}/{self.valor_nudo}"

    def guia_key(self):
        if self.t_fin is not None:
            return "fin"
        f = self.st.fase
        if f == "fin":
            return _SuturaBase.guia_key(self)
        if self.needle.holder is None and f in ("pasar", "salir"):
            return "agarra"
        return {"pasar": "pasa", "salir": "sal", "extraer": "extrae", "tensar": "tensa_punto"}[f]

    def _esc_key(self):
        return (self.herida.version, self.st.version, self.st.i, self.st.fase)

    def _draw_escena(self, img, proj, rgba):
        hd = self.herida
        _draw_herida(self, img, proj, rgba, hd)
        z = 0.0004
        for a, b in self.cruces:                         # puntos pasados: hilo cruzando la herida (railroad)
            self._poly(img, proj, np.array([[a[0], a[1], self.z0 + z], [b[0], b[1], self.z0 + z]]), COL_HILO, rgba, 2)
        act = self.st.active_target()
        for i in range(self.st.n()):
            for lado in (0, 1):
                xy = hd.target_xy(i, lado)
                ok = self.st.ok[i][lado]
                on = act == (i, lado)
                col = COL_OBJ_OK if ok else (COL_OBJ_ACTIVO if on else COL_OBJ_PEND)
                r = self.st.r_obj * (0.8 if on else 0.5)
                self._disk(img, proj, xy, r, col, rgba, dz=z)
                if on:
                    self._disk(img, proj, xy, self.st.r_obj * 1.3, COL_OBJ_ACTIVO, rgba, fill=False, dz=z)

    def report(self):
        r = _SuturaBase.report(self)
        r["sutura"].update({"puntos": self.st.n(), "puntos_hechos": self.st.hechos(),
                            "angulos_entrada_deg": [round(a, 1) for a in self.st.angles], "entradas_suboptimas": int(self.malos),
                            "gap_inicial_mm": round(1000 * self.herida.gap0, 2), "gap_final_mm": round(1000 * self.herida.gap_puntos(), 2),
                            "valor_nudo_requerido": self.valor_nudo})
        return r


CLASSES = {"drill_nudo_virtual": NudoVirtualDrill, "drill_sutura_continua": SuturaContinuaDrill}


# ------------------------------------------------------------------------------------------------ demo determinista
def demo(d, run_multi):
    """Guion determinista (prueba de logica y de la capa; no mide habilidad): toma la aguja con la DERECHA, pasa los
    puntos (sutura continua) y hace un nudo de cirujano (2 vueltas alrededor de la IZQUIERDA)."""
    A, B = "derecha", "izquierda"
    z0 = d.z0
    idle = d.p3(d.xy(0.12, 0.2), 0.012)
    state = {"a": None, "b": idle.copy(), "ja": OPEN, "jb": OPEN}

    def go(a=None, b=None, ja=None, jb=None, n=1, tag=None):
        a0 = state["a"] if state["a"] is not None else a
        b0 = state["b"]
        a1 = a0 if a is None else np.asarray(a, float); b1 = b0 if b is None else np.asarray(b, float)
        state["ja"] = ja or state["ja"]; state["jb"] = jb or state["jb"]
        for k in range(n):
            f = (k + 1) / n
            pa = a0 + (a1 - a0) * f; pb = b0 + (b1 - b0) * f
            run_multi({A: (pa, state["ja"], False), B: (pb, state["jb"], False)}, 1, tag=tag if k == n - 1 else None)
        state["a"] = a1; state["b"] = b1

    # 1) tomar la aguja por la cima del arco
    top = d.needle.p + d.needle.R @ np.array([0.0, d.needle.radius, 0.0])
    state["a"] = top + np.array([0.0, 0.0, 0.02])
    go(a=top, ja=OPEN, n=20)
    go(ja=CLOSED, n=3)
    lift = top + np.array([0.0, 0.0, 0.015])
    go(a=lift, n=15)
    if isinstance(d, SuturaContinuaDrill):
        hd = d.herida
        for i in range(d.st.n()):
            ent = hd.target_xy(i, 0); sal = hd.target_xy(i, 1)
            ik = lambda q: _grip_for_tip(d, A, q, state["a"])
            go(a=ik(np.array([ent[0], ent[1], z0 + 0.02])), n=30)
            go(a=ik(np.array([ent[0], ent[1], z0 + 0.003])), n=15)
            go(a=ik(np.array([ent[0], ent[1], z0 - 0.003])), n=10, tag="mitad" if i == 1 else None)
            go(a=ik(np.array([sal[0], sal[1], z0 - 0.003])), n=20)
            go(a=ik(np.array([sal[0], sal[1], z0 + 0.003])), n=10)
            go(a=state["a"] + np.array([0.0, 0.0, 0.03]), n=20)
            go(n=int(60 * ANCLA_ANIM_S) + 2)
            anc = d.ancla
            pull = anc + _pull_dir(d, anc) * (1.06 * d.tension_ok * d.hilo.arc_rest(0, d.ki)) + (d.needle.p - d.needle.eye_pos) * 0
            pull = pull - (d.needle.eye_pos - state["a"])
            go(a=pull, n=40)
            go(n=4)
    _demo_nudo(d, go, state, A, B)
    go(a=state["a"], b=idle, jb=OPEN, n=15, tag="final")


def _grip_for_tip(d, hand, tip_target, guess):
    """Posicion de la pinza que deja la PUNTA de la aguja en tip_target (la orientacion depende del eje trocar ->
    punta, asi que se itera)."""
    pos = np.asarray(guess, float).copy(); tip_target = np.asarray(tip_target, float)
    for _ in range(8):
        ax = d.axes.get(hand) if False else tool_axis(hand, {"pos": pos, "axis": d._axis_fn(hand, pos) if hasattr(d, "_axis_fn") else None})
        t = d.needle.tip_for(pos, frame_from_axis(ax))
        if t is None:
            return pos
        pos = pos + (tip_target - t)
    return pos


def _pull_dir(d, anc):
    """Direccion de traccion del lado de la aguja (arriba y hacia el centro del campo, sin salir de el)."""
    c = np.array([d.fx * 0.5, d.fy * 0.5, d.z0])
    h = anc[:2] - c[:2]
    h = np.array([0.0, -1.0]) if np.linalg.norm(h) < 1e-6 else h / np.linalg.norm(h)
    v = np.array([h[0] * 0.55, h[1] * 0.55 - 0.45, 0.70])
    return v / np.linalg.norm(v)


def _demo_nudo(d, go, state, A, B):
    """Envolver 2,9 vueltas alrededor de la pinza B, tomar la cola con B y traccionar en direcciones opuestas."""
    anc = d.ancla.copy()
    pB = anc + np.array([0.0, 0.012, 0.016])
    go(b=pB, jb=OPEN, n=30)
    go(n=2)
    ax = d.axes[B]
    e1 = np.cross(ax, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    c = pB + ax * 0.008
    off = d.needle.eye_pos - state["a"]
    start = c + 0.009 * e1 - off
    go(a=start, n=40)
    n = 340; turns = 2.9
    for k in range(n):
        th = 2 * np.pi * turns * (k + 1) / n
        go(a=c + 0.009 * (np.cos(th) * e1 + np.sin(th) * e2) - off, n=1)
    # tomar la cola amarilla con B (cerca del extremo)
    H = d.hilo
    j = H.n - 3
    go(b=H.x[j].copy() + np.array([0.0, 0.0, 0.0005]), n=40)
    go(b=H.x[j].copy(), n=3)
    go(jb=CLOSED, n=3)
    # traccion en escuadra: A hacia un lado, B hacia el opuesto (horizontal), ambas por encima del umbral
    knot = d.ancla.copy()
    dirA = _pull_dir(d, knot)
    LA = d.hilo.arc_rest(0, d.ki); LB = d.hilo.arc_rest(d.ki, H.held.get(B, j))
    a_t = knot + dirA * (1.08 * d.tension_ok * LA) - (d.needle.eye_pos - state["a"])
    hb = -dirA[:2] / max(np.linalg.norm(dirA[:2]), 1e-9)
    b_t = knot + np.array([hb[0], hb[1], 0.0]) * (1.1 * d.tension_ok * LB) + np.array([0.0, 0.0, 0.0015]) - d._held_off.get(B, 0.0)
    go(a=a_t, b=b_t, n=45)
    go(n=int(60 * d.knot.sostener_s) + 6)
    go(jb=OPEN, n=3)
