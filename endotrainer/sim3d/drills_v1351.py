"""1.3.51 (Bloque A): ejercicios nuevos montados sobre la base de drills (entrenamiento.Drill, motor 'drill'):

  drill_energia  Disseccion con energia (Vessel Energy Dissection): fascia vaporizable sobre un plano de vasos,
                 sellado bipolar tipo LigaSure (Seal/Cut, Min/Max), corte limpio entre sellos vs sangrado arterial
                 pulsatil controlable con coagulacion. Fisica en vessel_energy.py.
  drill_esponja  Esponja movil de sutura (Mobile Suture Sponge): cuerpo rigido 3 GDL con stick-slip; hay que
                 sujetar la esponja (contratraccion) mientras la otra mano 'pasa la aguja' por los puntos marcados.
                 Fisica en mobile_sponge.py.
El rol de cada mano llega en tools[mano]['role'] (selector rapido, instrumentos.py); sin selector se usan los roles
sugeridos del ejercicio. Penalizacion de metricas uniformes (colisiones, tension, salidas de campo) restada de la
puntuacion SOLO en estos ejercicios (penal_uniforme, lo escribe Sim3D). Valores APROXIMADOS."""
import math

import numpy as np

from . import entrenamiento as ent
from .entrenamiento import CLOSED, COL, Drill, HANDS
from .mobile_sponge import MobileSponge
from .vessel_energy import SELLADO_OK, Vessel, VesselEnergyModel

ROLES_ENERGIA = {"izquierda": "bipolar", "derecha": "tijera"}
ROLES_ESPONJA = {"izquierda": "grasper", "derecha": "maryland"}


class _UniformMixin:
    usa_metricas_uniformes = True

    def _penal(self):
        return float(getattr(self, "penal_uniforme", 0.0) or 0.0)

    def score(self):
        return max(0, int(round(Drill.score(self) - self._penal())))

    def _roles(self, tools, defaults):
        return {h: (tl.get("role") or defaults.get(h, "grasper")) for h, tl in tools.items()}


class EnergiaDrill(_UniformMixin, Drill):
    roles_sugeridos = ROLES_ENERGIA

    def _setup(self):
        p = self.p
        nv = int(p.get("vasos", 1)); vs = [0.5] if nv == 1 else list(np.linspace(0.32, 0.68, nv))
        r0 = float(p.get("radio_vaso_mm", 2.0)) / 1000.0
        self.vessels = [Vessel(f"vaso_{i + 1}", self.p3(self.xy(0.12, v)), self.p3(self.xy(0.88, v)), r0) for i, v in enumerate(vs)]
        from .fx_events import FxQueue
        self.fxq = self.__dict__.get("fxq") or FxQueue()   # (self.fx es el ancho del campo en Drill)
        rect = (tuple(self.xy(0.08, 0.15)), tuple(self.xy(0.92, 0.85))) if p.get("fascia", True) else None
        self.model = VesselEnergyModel(self.vessels, self.z0, rect, float(p.get("celda_fascia_mm", 2.0)) / 1000.0, p, self.fxq)
        self._n_err = {"sangrado": 0, "lesion": 0, "carbon": set()}
        self._ev_seen = 0

    def total(self):
        return len(self.vessels)

    def done(self):
        return self.model.divided_clean()

    def instruction(self):
        if self.model.active_bleeds():
            return "¡SANGRADO ARTERIAL! coagula el muñón (bipolar cerrada + energía, o monopolar)"
        return ("despeja la fascia (monopolar), sella dos veces cada vaso (bipolar cerrada + energía) y córtalo entre "
                f"los sellos (tijera) o deja que la cuchilla corte (Cut) · {self.done()}/{self.total()} vasos")

    def progress_label(self):
        return f"Vasos {self.done()}/{self.total()}"

    def _update(self, now, tools):
        roles = self._roles(tools, ROLES_ENERGIA)
        tt = {h: {**tl, "role": roles[h]} for h, tl in tools.items()}
        self.model.update(now, tt)
        for e in self.model.eventos[self._ev_seen:]:
            k = e["tipo"]
            if k == "sangrado_arterial":
                self._error("sangrado_arterial", now, "¡Sangrado arterial! Vaso cortado sin sellar: coagula el muñón")
            elif k == "lesion_vaso":
                self._error("lesion_vaso", now, "Error: monopolar sobre un vaso sin sellar")
            elif k == "sangrado_controlado":
                self._say("Sangrado controlado", now)
            elif k == "corte_limpio":
                self._say(f"Corte limpio · {self.done()}/{self.total()}", now)
        self._ev_seen = len(self.model.eventos)
        for v in self.vessels:
            if v.name not in self._n_err["carbon"] and max(s.charred for s in v.segs) >= 0.8:
                self._n_err["carbon"].add(v.name)
                self._error("carbonizacion", now, "Error: energía de más (tejido carbonizado)")
        self.version += 1 if self.model.version != getattr(self, "_mv", -1) else 0
        self._mv = self.model.version

    def completed(self):
        return self.done() >= self.total() and not self.model.active_bleeds()

    def indicators(self):
        out = {}
        for h in HANDS:
            ind = self.model.indic.get(h) or {}
            out[h] = {"seal": bool(ind.get("seal")), "cut": (self.t - float(ind.get("cut", -1e9))) < 0.6}
        return out

    def hud_lines(self, extra=None):
        ml = self.model.pool_ml()
        e = [f"Sangrado {ml:.1f} ml" + (" · ACTIVO" if self.model.active_bleeds() else "")
             + f" · fascia retirada {100 * self.model.fascia_cleared_frac():.0f} %"]
        return Drill.hud_lines(self, e + list(extra or []))

    def report(self):
        r = Drill.report(self)
        r["energia"] = self.model.report(); r["penalizacion_uniforme"] = round(self._penal(), 2)
        return r

    def _needs_tools(self):
        return True

    def _dyn_key(self):
        return (self.model.version, int(self.t * 15) if self.model.active_bleeds() else None)

    def draw(self, img, proj, rgba=False):
        import cv2
        m = self.model
        # vasos: un poligono por segmento con su color (rojo -> blanco -> carbon) y ancho r_curr
        for v in self.vessels:
            ab = v.b - v.a; u = ab / max(np.linalg.norm(ab), 1e-9); nrm = np.array([-u[1], u[0], 0.0])
            for sg in v.segs:
                if sg.cut:
                    continue
                P = np.array([sg.p0 + nrm * sg.r_curr, sg.p1 + nrm * sg.r_curr, sg.p1 - nrm * sg.r_curr, sg.p0 - nrm * sg.r_curr])
                px, _ = proj(P)
                if px is None:
                    continue
                c = sg.color(); bgr = (int(255 * c[2]), int(255 * c[1]), int(255 * c[0]))
                cv2.fillPoly(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], self._c(bgr, rgba), cv2.LINE_AA)
        # fascia restante: una sola llamada fillPoly con todas las celdas
        if m.fascia is not None and m.fascia.any():
            (x0, y0), _ = m.f_rect; cs = m.f_cell
            ii, jj = np.nonzero(m.fascia > 0)
            if len(ii):
                xa = x0 + jj * cs; ya = y0 + ii * cs; z = np.full(len(ii), self.z0 + 0.0008)
                C = np.stack([np.stack([xa, ya, z], 1), np.stack([xa + cs, ya, z], 1), np.stack([xa + cs, ya + cs, z], 1),
                              np.stack([xa, ya + cs, z], 1)], 1).reshape(-1, 3)
                px, _ = proj(C)
                if px is not None:
                    polys = np.round(px).astype(np.int32).reshape(-1, 4, 1, 2)
                    over = img.copy()
                    cv2.fillPoly(over, list(polys), self._c((150, 205, 230), rgba))
                    cv2.addWeighted(over, 0.55, img, 0.45, 0, dst=img)
        # sangrado: charco (crece con el volumen) + chorro pulsatil
        for b in m.bleeds:
            r = 0.002 + 0.0035 * math.sqrt(max(b.pool_ml, 0.0))
            self._disk(img, proj, b.pos[:2], min(r, 0.02), (20, 10, 140), rgba, dz=0.0005)
            if b.active():
                k = 0.5 + 0.5 * max(0.0, math.sin(2 * math.pi * 1.2 * (self.t - b.t0)))
                self._disk(img, proj, b.pos[:2], 0.0015 + 0.004 * k, (30, 20, 220), rgba, fill=False, thick=2, dz=0.001)
        for h, tl in self.tools.items():
            self._disk(img, proj, tl["pos"][:2], 0.0012, COL.get(h, COL["neutro"]), rgba)


class EsponjaDrill(_UniformMixin, Drill):
    roles_sugeridos = ROLES_ESPONJA

    def _setup(self):
        p = self.p
        from .fx_events import FxQueue
        self.fxq = self.__dict__.get("fxq") or FxQueue()   # (self.fx es el ancho del campo en Drill)
        sz = p.get("tamano_mm", [50, 35])
        self.sp = MobileSponge(self.xy(0.5, 0.5), (sz[0] / 1000.0, sz[1] / 1000.0), float(p.get("alto_mm", 8)) / 1000.0, self.z0,
                               float(p.get("masa_kg", 0.03)), float(p.get("mu_s", 0.6)), None, float(p.get("k_arrastre", 20.0)),
                               float(p.get("presion_N", 0.3)), z_tol=float(p.get("z_tol_mm", 12)) / 1000.0)
        n = int(p.get("puntos", 3))
        us = np.linspace(-0.35, 0.35, n) * self.sp.w
        self.targets = [np.array([u, 0.0]) for u in us]          # coordenadas LOCALES de la esponja (se mueven con ella)
        self.t_ok = [False] * n
        self.r_t = float(p.get("radio_punto_mm", 3.5)) / 1000.0
        self.need_ct = bool(p.get("contratraccion", True))
        self.d_max = float(p.get("desplazamiento_max_mm", 10)) / 1000.0
        self.g_max = float(p.get("giro_max_deg", 15))
        self._ref = (self.sp.pos.copy(), self.sp.yaw); self._exc = False; self._dwell = {}; self._t_prev = None
        self.tension_excesiva = False

    def total(self):
        return len(self.targets)

    def done(self):
        return sum(self.t_ok)

    def instruction(self):
        ct = "sujeta la esponja con una pinza (contratracción) y " if self.need_ct else ""
        return f"{ct}pasa la aguja por cada punto marcado (otra pinza, mantén 0,3 s) · {self.done()}/{self.total()}"

    def progress_label(self):
        return f"Puntos {self.done()}/{self.total()}"

    def _update(self, now, tools):
        dtv = None if self._t_prev is None else now - self._t_prev
        self._t_prev = now
        st = self.sp.step(tools, dt_vel=dtv)
        d = float(np.linalg.norm(self.sp.pos - self._ref[0])); g = abs(math.degrees(self.sp.yaw - self._ref[1]))
        if (d > self.d_max or g > self.g_max) and not self._exc:
            self._exc = True
            self._error("esponja_desplazada", now, "Error: la esponja se movió (falta contratracción)")
            self.fxq.force(np.array([self.sp.pos[0], self.sp.pos[1], self.sp.top_z()]), now)
        elif d < 0.5 * self.d_max and g < 0.5 * self.g_max:
            self._exc = False
        self.tension_excesiva = bool(self.sp.holds and d > 1.5 * self.d_max)
        held_by = set(self.sp.holds)
        for h, tl in tools.items():
            if h in held_by:
                continue
            p = np.asarray(tl["pos"], float)
            if not self.sp.contact(p):
                self._dwell.pop(h, None); continue
            q = self.sp.to_local(p[:2])
            k = next((i for i, t in enumerate(self.targets) if not self.t_ok[i] and np.linalg.norm(q - t) <= self.r_t), None)
            if k is None:
                self._dwell.pop(h, None); continue
            if self.need_ct and not held_by:
                if self._dwell.get(h) != "aviso":
                    self._say("Sujeta la esponja con la otra pinza (contratracción)", now); self._dwell[h] = "aviso"
                continue
            t0 = self._dwell.get(h)
            if not isinstance(t0, float):
                self._dwell[h] = now; continue
            if now - t0 >= float(self.p.get("permanencia_s", 0.3)):
                self.t_ok[k] = True; self._dwell.pop(h, None); self.prec.append(float(np.linalg.norm(q - self.targets[k])))
                self._ref = (self.sp.pos.copy(), self.sp.yaw)
                wp = self.sp.to_world(self.targets[k])
                self.fxq.needle(np.array([wp[0], wp[1], self.sp.top_z()]), now, 0.0, h)
                self._say(f"¡Punto correcto! {self.done()}/{self.total()}", now)
        if st["slip"] or held_by:
            self.version += 1

    def report(self):
        r = Drill.report(self)
        r["esponja"] = {"desplazamiento_max_mm": round(1000 * self.sp.desplazamiento_max, 1), "giro_max_deg": round(self.sp.giro_max, 1),
                        "frames_desliza": self.sp.slip_frames, "frames_pegada": self.sp.stick_frames}
        r["penalizacion_uniforme"] = round(self._penal(), 2)
        return r

    def _needs_tools(self):
        return True

    def _dyn_key(self):
        return (tuple(np.round(self.sp.pos * 2000).astype(int)), int(round(math.degrees(self.sp.yaw) * 2)), tuple(sorted(self.sp.holds)))

    def draw(self, img, proj, rgba=False):
        import cv2
        sp = self.sp
        C = np.concatenate([sp.corners(), np.full((4, 1), self.z0)], 1)
        px, _ = proj(C)
        if px is not None:
            cv2.fillPoly(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], self._c((60, 150, 215), rgba), cv2.LINE_AA)
        T = np.concatenate([sp.corners(), np.full((4, 1), sp.top_z())], 1)
        px, _ = proj(T)
        if px is not None:
            cv2.fillPoly(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], self._c((90, 190, 245), rgba), cv2.LINE_AA)
            cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True,
                          self._c((0, 215, 255) if sp.holds else (40, 110, 170), rgba), 2, cv2.LINE_AA)
        for i, t in enumerate(self.targets):
            w = sp.to_world(t)
            self._disk(img, proj, w, self.r_t * 0.6, COL["ok"] if self.t_ok[i] else COL["diana"], rgba, dz=sp.height + 0.0005)
        for h, tl in self.tools.items():
            self._disk(img, proj, tl["pos"][:2], 0.0012, COL.get(h, COL["neutro"]), rgba, dz=sp.height)


CLASSES = {"drill_energia": EnergiaDrill, "drill_esponja": EsponjaDrill}
