"""1.3.51 (Bloque A): fisica de la DISECCION CON ENERGIA (Vessel Energy Dissection). Logica pura (NumPy).

Escena: plano de vasos (z = z0) cubierto por una fascia deformable/vaporizable (rejilla de celdas de 2 mm).
Cada vaso es una cadena de VesselSegment(p0, p1, r0, r_curr, temp, sealed, charred, cut).

  * Monopolar / Hook (energia): vaporiza la fascia bajo la punta (humo + chispas). Sobre un vaso SIN sellar lo
    lesiona (sangrado arterial). Sobre un tramo sellado lo divide (corte limpio).
  * Bipolar / LigaSure (mordaza CERRADA + energia): calienta y sella el tramo entre las mordazas: sealed 0 -> 1 en
    ~1,0 s (modo Max) o ~1,5 s (Min); aplanamiento permanente r_curr = r0 (1 - 0,55 sealed); color rojo -> blanco
    -> carbon (charred sube si se sigue aplicando energia ya sellado). Arco azul. Indicador Seal / Cut.
    Seguir con energia 'corte_tras_sello_s' tras completar el sello acciona la cuchilla (Cut, corte limpio).
  * Tijera (cerrar la mordaza sobre el vaso): corte. LIMPIO si el punto de corte queda entre dos sellados
    separados >= 'separacion_sellos_mm' (6-8 mm) o sobre un tramo totalmente sellado; si no, SANGRADO ARTERIAL
    pulsatil (chorro + charco que se acumula) y se registra la complicacion.
  * El sangrado se controla AL INSTANTE aplicando coagulacion (bipolar cerrada o monopolar con energia) sobre el
    munon (<= 'radio_control_mm'); queda registrado como complicacion controlada (como LAP Mentor Hysterectomy).
Valores APROXIMADOS (orientativos, no validados clinicamente)."""
import math
from dataclasses import dataclass

import numpy as np

from .tool_collider import point_segment

SELLADO_OK = 0.95
APLANAMIENTO = 0.55
T_SELLO = {"Max": 1.0, "Min": 1.5}          # s hasta sealed = 1
T_CARBON_S = 1.5                            # s de energia extra (ya sellado) hasta charred = 1
PULSO_HZ = 1.2                              # ~72 lpm
COLOR_ROJO = np.array([0.72, 0.10, 0.10]); COLOR_BLANCO = np.array([0.93, 0.90, 0.86]); COLOR_CARBON = np.array([0.12, 0.10, 0.09])


@dataclass
class VesselSegment:
    p0: np.ndarray
    p1: np.ndarray
    r0: float
    r_curr: float
    temp: float = 37.0
    sealed: float = 0.0
    charred: float = 0.0
    cut: bool = False
    clip: bool = False                      # 1.3.63 (Anat): tramo cerrado por un clip (rol clip, OFF por defecto)

    def mid(self):
        return 0.5 * (self.p0 + self.p1)

    def flatten(self):
        """Aplanamiento permanente por el sellado."""
        self.r_curr = self.r0 * (1.0 - APLANAMIENTO * float(np.clip(self.sealed, 0.0, 1.0)))

    def color(self):
        """rojo -> blanco (sealed) -> carbon (charred), RGB 0-1. Un clip no blanquea el vaso (se ve el clip)."""
        if self.clip and self.charred <= 0.0:
            return COLOR_ROJO.copy()
        c = COLOR_ROJO * (1 - self.sealed) + COLOR_BLANCO * self.sealed
        return c * (1 - self.charred) + COLOR_CARBON * self.charred


class Vessel:
    def __init__(self, name, a, b, r0, n_seg=40, arterial=True):
        a = np.asarray(a, float); b = np.asarray(b, float)
        self.name, self.arterial = name, bool(arterial)
        t = np.linspace(0, 1, n_seg + 1)
        pts = a[None] * (1 - t[:, None]) + b[None] * t[:, None]
        self.segs = [VesselSegment(pts[i].copy(), pts[i + 1].copy(), float(r0), float(r0)) for i in range(n_seg)]
        self.length = float(np.linalg.norm(b - a)); self.a, self.b = a, b

    def seg_len(self):
        return self.length / len(self.segs)

    def locate(self, p):
        """-> (distancia al eje, s en m desde a, indice de segmento)."""
        d, t, _ = point_segment(p, self.a, self.b)
        s = t * self.length
        k = int(min(len(self.segs) - 1, max(0, math.floor(s / self.seg_len()))))
        return d, s, k

    def seal_zones(self):
        """Tramos contiguos con sealed >= SELLADO_OK -> lista de (s_ini, s_fin) en m."""
        out = []; L = self.seg_len(); st = None
        for i, sg in enumerate(self.segs):
            if sg.sealed >= SELLADO_OK and st is None:
                st = i
            if (sg.sealed < SELLADO_OK or i == len(self.segs) - 1) and st is not None:
                end = i + 1 if sg.sealed >= SELLADO_OK else i
                out.append((st * L, end * L)); st = None
        return out

    def is_divided(self):
        return any(sg.cut for sg in self.segs)


class Bleed:
    def __init__(self, pos, t0, vessel, k, rate_ml_s=1.5):
        self.pos = np.asarray(pos, float).copy(); self.t0 = float(t0); self.vessel = vessel; self.k = int(k)
        self.rate = float(rate_ml_s); self.pool_ml = 0.0; self.controlled_t = None; self.t_last = float(t0)

    def active(self):
        return self.controlled_t is None

    def flow(self, now):
        """Flujo pulsatil (ml/s): sistole/diastole a PULSO_HZ."""
        ph = math.sin(2 * math.pi * PULSO_HZ * (float(now) - self.t0))
        return self.rate * (0.45 + 0.55 * max(0.0, ph))

    def update(self, now):
        dt = min(max(float(now) - self.t_last, 0.0), 0.3); self.t_last = float(now)
        if self.active():
            self.pool_ml += self.flow(now) * dt


class VesselEnergyModel:
    """Estado fisico del ejercicio. update(now, tools) con tools {mano: {pos, jaw, cautery, role, modo_energia}}."""

    def __init__(self, vessels, z0, fascia_rect=None, fascia_cell_m=0.002, p=None, fx=None):
        self.p = dict(p or {}); self.vessels = list(vessels); self.z0 = float(z0); self.fx = fx
        self.sep_min = float(self.p.get("separacion_sellos_mm", 6.0)) / 1000.0
        self.tol = float(self.p.get("tolerancia_vaso_mm", 3.0)) / 1000.0
        self.jaw_half = float(self.p.get("ancho_mordaza_mm", 5.0)) / 2000.0
        self.r_vapor = float(self.p.get("radio_vapor_mm", 2.5)) / 1000.0
        self.r_ctrl = float(self.p.get("radio_control_mm", 5.0)) / 1000.0
        self.z_tol = float(self.p.get("z_tol_mm", 12)) / 1000.0
        self.cut_after = float(self.p.get("corte_tras_sello_s", 0.3))
        self.need_clear = bool(self.p.get("requiere_fascia_libre", False))
        if fascia_rect is not None:
            (x0, y0), (x1, y1) = fascia_rect
            nx = max(1, int(round((x1 - x0) / fascia_cell_m))); ny = max(1, int(round((y1 - y0) / fascia_cell_m)))
            self.fascia = np.ones((ny, nx), np.float32); self.f_rect = ((x0, y0), (x1, y1)); self.f_cell = fascia_cell_m
        else:
            self.fascia = None; self.f_rect = None; self.f_cell = fascia_cell_m
        self.bleeds = []; self.complicaciones = []; self.eventos = []
        self.lesiones = 0; self.cortes_limpios = 0; self.cortes_sangrantes = 0
        self.fugas_biliares = 0; self.clips = []           # 1.3.63 (Anat)
        self.clip_half = 0.5 * float(self.p.get("ancho_clip_mm", 2.0)) / 1000.0
        self.indic = {}                                 # mano -> {"seal": bool, "cut": float t del ultimo Cut}
        self._prev_jaw = {}; self._sealed_at = {}; self._t = None; self.version = 0
        self.fascia_ini = None if self.fascia is None else float(self.fascia.size)

    # --- fascia
    def fascia_at(self, xy):
        if self.fascia is None:
            return 0.0
        (x0, y0), _ = self.f_rect
        i = int((xy[1] - y0) / self.f_cell); j = int((xy[0] - x0) / self.f_cell)
        if 0 <= i < self.fascia.shape[0] and 0 <= j < self.fascia.shape[1]:
            return float(self.fascia[i, j])
        return 0.0

    def vaporize(self, xy, r):
        if self.fascia is None:
            return 0
        (x0, y0), _ = self.f_rect
        ny, nx = self.fascia.shape
        jj, ii = np.meshgrid((np.arange(nx) + 0.5) * self.f_cell + x0, (np.arange(ny) + 0.5) * self.f_cell + y0)
        m = ((jj - xy[0]) ** 2 + (ii - xy[1]) ** 2 <= r * r) & (self.fascia > 0)
        n = int(m.sum())
        if n:
            self.fascia[m] = 0.0; self.version += 1
        return n

    def fascia_cleared_frac(self):
        return 0.0 if self.fascia is None else 1.0 - float(self.fascia.sum()) / max(1.0, self.fascia_ini)

    # --- utilidades
    def _near_vessel(self, pos):
        best = None
        for v in self.vessels:
            d, s, k = v.locate(pos)
            if d <= v.segs[k].r0 + self.tol and (best is None or d < best[0]):
                best = (d, v, s, k)
        return best

    def _segs_in_jaw(self, v, s):
        L = v.seg_len()
        return [i for i in range(len(v.segs)) if abs((i + 0.5) * L - s) <= self.jaw_half + 0.5 * L]

    def _fx(self, kind, pos, now, hand=""):
        if self.fx is not None:
            self.fx.push(kind, pos, now, hand)

    def _event(self, kind, now, **kw):
        self.eventos.append({"t": round(float(now), 3), "tipo": kind, **kw})

    # --- corte
    def cut_clean_at(self, v, s):
        """¿Corte limpio en s? Entre dos sellados separados >= sep_min, o sobre un tramo totalmente sellado."""
        k = int(min(len(v.segs) - 1, max(0, s // v.seg_len())))
        if v.segs[k].sealed >= SELLADO_OK:
            return True
        zones = v.seal_zones()
        left = [0.5 * (a + b) for a, b in zones if b <= s + 1e-9]
        right = [0.5 * (a + b) for a, b in zones if a >= s - 1e-9]
        return bool(left and right and (min(right) - max(left)) >= self.sep_min)

    def cut(self, v, s, k, now, hand="", how="tijera"):
        if v.segs[k].cut:
            return None
        clean = self.cut_clean_at(v, s)
        v.segs[k].cut = True; self.version += 1
        p = v.segs[k].mid()
        if clean:
            self.cortes_limpios += 1
            self._event("corte_limpio", now, vaso=v.name, s_mm=round(1000 * s, 1), como=how)
        elif getattr(v, "biliar", False):              # 1.3.63 (Anat): el conducto cortado sin clipar NO sangra: fuga biliar
            self.fugas_biliares += 1
            self.complicaciones.append({"tipo": "fuga_biliar", "vaso": v.name, "t": round(float(now), 2), "controlado_t": None, "como": how})
            self._event("fuga_biliar", now, vaso=v.name, s_mm=round(1000 * s, 1), como=how)
        else:
            self.cortes_sangrantes += 1
            self.bleeds.append(Bleed(p, now, v, k, float(self.p.get("flujo_ml_s", 1.5))))
            self.complicaciones.append({"tipo": "sangrado_arterial", "vaso": v.name, "t": round(float(now), 2), "controlado_t": None,
                                        "como": how})
            self._event("sangrado_arterial", now, vaso=v.name, s_mm=round(1000 * s, 1), como=how)
            self._fx("bleed", p, now, hand)
        return clean

    def clip_at(self, v, s, now, hand=""):
        """1.3.63 (Anat, rol clip OFF por defecto): clip de ~2 mm (ancho_clip_mm) centrado en s: cierra ese tramo
        (sealed = 1, sin carbon ni calor). Devuelve el dict del clip."""
        L = v.seg_len(); ks = [i for i in range(len(v.segs)) if abs((i + 0.5) * L - s) <= self.clip_half + 0.5 * L and not v.segs[i].cut]
        if not ks:
            return None
        for i in ks:
            sg = v.segs[i]; sg.sealed = 1.0; sg.clip = True; sg.flatten()
        sg = v.segs[ks[len(ks) // 2]]
        d = sg.p1 - sg.p0; d = d / max(float(np.linalg.norm(d)), 1e-12)
        c = {"vaso": v.name, "s_mm": round(1000 * s, 1), "a_mm": round(1000 * ks[0] * L, 2), "b_mm": round(1000 * (ks[-1] + 1) * L, 2),
             "k": ks[len(ks) // 2], "dir": d, "t": round(float(now), 3)}
        if self.p.get("control_estricto"):             # 1.3.64 (Phys): un clip a <= 3 mm del cabo que sangra lo controla (spec F3: clip o bipolar)
            for b in self.bleeds:
                if b.active() and b.vessel is v and abs((b.k + 0.5) * L - s) <= self.clip_half + 0.003:
                    b.controlled_t = float(now)
                    for cp_ in self.complicaciones:
                        if cp_["vaso"] == v.name and cp_["controlado_t"] is None:
                            cp_["controlado_t"] = round(float(now), 2); break
                    self._event("sangrado_controlado", now, vaso=v.name, ml=round(b.pool_ml, 2), como="clip")
        self.clips.append(c); self.version += 1
        self._event("clip", now, vaso=v.name, s_mm=c["s_mm"], a_mm=c["a_mm"], b_mm=c["b_mm"])
        return c

    # --- ciclo
    def update(self, now, tools):
        now = float(now)
        dt = 0.0 if self._t is None else min(max(now - self._t, 0.0), 0.3)
        self._t = now
        out = []
        for h, tl in (tools or {}).items():
            pos = tl.get("pos")
            if pos is None:
                self._prev_jaw.pop(h, None); continue
            pos = np.asarray(pos, float)
            role = tl.get("role") or "grasper"; jaw = tl.get("jaw"); energy = bool(tl.get("cautery"))
            mode = tl.get("modo_energia") or "Max"
            prev = self._prev_jaw.get(h); self._prev_jaw[h] = jaw
            ind = self.indic.setdefault(h, {"seal": False, "cut": -1e9})
            ind["seal"] = False
            if (pos[2] - self.z0) > self.z_tol:
                self._sealed_at.pop(h, None); continue
            nv = self._near_vessel(pos)
            # control de sangrado: cualquier energia sobre el munon
            coag = energy and (role in ("bipolar", "monopolar") or role == "maryland")
            estricto = bool(self.p.get("control_estricto"))   # 1.3.62 F3: solo bipolar CERRADA hasta SELLADO_OK
            if estricto:
                coag = energy and role == "bipolar" and jaw == "CERRADA"
            if coag:
                for b in self.bleeds:
                    if b.active() and float(np.linalg.norm(b.pos[:2] - pos[:2])) <= self.r_ctrl:
                        if estricto:
                            b.sello_s = getattr(b, "sello_s", 0.0) + dt; b.sello_t = now
                            if b.sello_s < T_SELLO.get(mode, T_SELLO["Max"]) * SELLADO_OK:
                                continue
                        b.controlled_t = now; sg = b.vessel.segs[b.k]
                        sg.sealed = 1.0; sg.charred = max(sg.charred, 0.3); sg.flatten()
                        for c in self.complicaciones:
                            if c["vaso"] == b.vessel.name and c["controlado_t"] is None:
                                c["controlado_t"] = round(now, 2); break
                        self._event("sangrado_controlado", now, vaso=b.vessel.name, ml=round(b.pool_ml, 2))
                        self._fx("coag", b.pos, now, h); out.append("controlado"); self.version += 1
            if role == "monopolar" and energy:
                had_fascia = self.fascia_at(pos) > 0.0          # la fascia protege el vaso en ESTE frame
                n = self.vaporize(pos, self.r_vapor)
                if n:
                    self._fx("mono", pos, now, h)
                if nv is not None:
                    d, v, s, k = nv
                    sg = v.segs[k]
                    if not sg.cut and sg.sealed < SELLADO_OK:
                        if not had_fascia:
                            self.lesiones += 1
                            self._event("lesion_vaso", now, vaso=v.name, como="monopolar")
                            self.cut(v, s, k, now, h, how="monopolar"); out.append("lesion")
                    elif not sg.cut:
                        sg.charred = min(1.0, sg.charred + dt / T_CARBON_S)
                        self.cut(v, s, k, now, h, how="monopolar"); out.append("corte")
            elif role == "bipolar" and jaw == "CERRADA" and energy and nv is not None:
                d, v, s, k = nv
                if self.need_clear and self.fascia_at(pos) > 0.0:
                    out.append("fascia"); continue
                ind["seal"] = True
                self._fx("bipolar", pos, now, h)
                rate = dt / T_SELLO.get(mode, T_SELLO["Max"])
                done = True
                for i in self._segs_in_jaw(v, s):
                    sg = v.segs[i]
                    if sg.cut:
                        continue
                    if sg.sealed < 1.0:
                        sg.sealed = min(1.0, sg.sealed + rate); done = False
                    else:
                        sg.charred = min(1.0, sg.charred + dt / T_CARBON_S)
                    sg.temp = 37.0 + 63.0 * sg.sealed + 100.0 * sg.charred
                    sg.flatten()
                self.version += 1
                if done:
                    t_ok = self._sealed_at.setdefault(h, now)
                    if now - t_ok >= self.cut_after and not v.segs[k].cut:
                        self.cut(v, s, k, now, h, how="bipolar"); ind["cut"] = now; out.append("corte")
                else:
                    self._sealed_at.pop(h, None)
            elif role == "clip" and prev == "ABIERTA" and jaw == "CERRADA" and nv is not None:
                d, v, s, k = nv
                if self.clip_at(v, s, now, h) is not None:
                    out.append("clip")
                self._sealed_at.pop(h, None)
            elif role == "tijera" and prev == "ABIERTA" and jaw == "CERRADA" and nv is not None:
                d, v, s, k = nv
                self.cut(v, s, k, now, h, how="tijera"); ind["cut"] = now; out.append("corte")
                self._sealed_at.pop(h, None)
            else:
                self._sealed_at.pop(h, None)
        for b in self.bleeds:
            b.update(now)
            if getattr(b, "sello_s", 0.0) > 0.0 and now - getattr(b, "sello_t", now) > 0.3:
                b.sello_s = 0.0                              # 1.3.64 (Phys): el sellado exige contacto continuo (reinicio tras 0,3 s)
        return out

    # --- resumen
    def active_bleeds(self):
        return [b for b in self.bleeds if b.active()]

    def pool_ml(self):
        return float(sum(b.pool_ml for b in self.bleeds))

    def divided_clean(self):
        """Vasos divididos SIN sangrado activo y con al menos un corte limpio."""
        n = 0
        for v in self.vessels:
            if v.is_divided() and not any(b.active() and b.vessel is v for b in self.bleeds):
                n += 1
        return n

    def report(self):
        return {"cortes_limpios": self.cortes_limpios, "cortes_sangrantes": self.cortes_sangrantes, "lesiones": self.lesiones,
                "sangrado_ml": round(self.pool_ml(), 2), "complicaciones": list(self.complicaciones),
                "fascia_retirada_pct": round(100 * self.fascia_cleared_frac(), 1),
                "vasos": [{"nombre": v.name, "dividido": v.is_divided(), "sellado_max": round(max(s.sealed for s in v.segs), 2),
                           "carbon_max": round(max(s.charred for s in v.segs), 2)} for v in self.vessels]}
