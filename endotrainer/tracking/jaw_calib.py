"""Calibracion GUIADA por mano (v1.3.48): mordazas + alineacion de la punta. Una pinza a la vez, captura automatica.

Problema (Oswaldo, 10 dic 2026): con las dos pinzas en las manos y el teclado a la vez, la calibracion de 2 pasos
(todas cerradas -> C, todas abiertas -> C) era dificil y a veces quedaba mal. Ahora es una secuencia por mano que se
CAPTURA SOLA: cuando las cintas de esa mano se ven como se espera y la lectura se mantiene estable ~1,5 s (cuenta atras
visible). No hace falta teclear con las manos ocupadas.

Secuencia por mano (IZQ y luego DER):
  1) pinza ABIERTA      (el tracker aprende el tamano de UNA cinta, jaw_ref; con la cerrada primero no hay referencia)
  2) pinza CERRADA      -> umbrales de esa mano (GraspMonitor.calibrate, los MISMOS umbrales por mano que antes)
  3) ALINEACION: tocar con la punta CERRADA los 4 marcadores ArUco de la hoja (centros de los IDs 0-1-2-3, puntos 3D
     conocidos en z = 0). Se compara la punta rastreada (rayo de la camara cortado con el plano de la hoja) con el punto
     real: traslacion por mano y, solo si es robusto, una pequena escala/giro. Se aplica a la punta de interaccion
     (invisible) y se muestra el error residual en mm.

Comprobacion de color en el mismo flujo: por mano se muestra el % de la imagen que marca su color y el numero de cintas
(blobs) visibles; si el color marca demasiado (fondo/piel del mismo tono) no se captura y se explica por que.

Sin dependencias de vision: recibe lecturas {mano: {opening, blobs, mode, mask_pct, tip_world, pose_ok}}.
Lo usa sim3d/app3d.py (teclas c, 1, 2, a, 3, 4, z).
"""
import math
from statistics import median

import numpy as np

HOLD_S = 1.5            # segundos estables para la captura automatica
TOL_CERRADA = 0.03      # dispersion maxima (apertura normalizada) con la pinza cerrada
TOL_ABIERTA = 0.04      # ... y con la abierta: max(TOL_ABIERTA, TOL_ABIERTA_FRAC * mediana)
TOL_ABIERTA_FRAC = 0.15
MASK_MAX_PCT = 5.0      # igual que color_marker.MASK_MAX_FRAC (5 %)
HINT_AFTER_S = 25.0     # tras este tiempo sin capturar se anade la pista de montaje
MAX_REINTENTOS = 5
# alineacion
TOL_TOQUE_MM = 3.0      # la punta (en el plano de la hoja) no se mueve mas de esto durante la cuenta atras
MAX_LEJOS_MM = 60.0     # punta mas lejos que esto del marcador pedido: no se captura (tocas otro sitio)
MAX_RESIDUAL_MM = 15.0  # tras el ajuste, error medio mayor que esto = toma mala: se repiten los 4 toques
SIM_ESCALA = (0.90, 1.10)   # el modelo con escala/giro solo si ambos quedan dentro de estos limites
SIM_GIRO_MAX_DEG = 6.0
SIM_MEJORA_MIN_MM = 1.0     # ... y mejora el error al menos esto (y a 3/4 o menos) respecto a la sola traslacion

PHASE_TXT = {"open": "ABIERTA", "closed": "CERRADA"}
HAND_TXT = {"izquierda": "IZQUIERDA", "derecha": "DERECHA"}
HAND_SHORT = {"izquierda": "IZQ", "derecha": "DER"}
# esquinas de la hoja tal como las ve la camara (ID 0 arriba-izq., 1 arriba-der., 2 abajo-der., 3 abajo-izq.)
POS_TXT = ("arriba-izquierda", "arriba-derecha", "abajo-derecha", "abajo-izquierda")


def _hn(k):
    return HAND_TXT.get(k, str(k).upper())


def _hs(k):
    return HAND_SHORT.get(k, str(k).upper())


def is_touch(phase):
    return str(phase).startswith("touch")


def fit_alineacion(meas, truth):
    """Ajuste 2D medido -> real (metros, plano de la hoja). meas/truth: (N,2). Devuelve dict:
    modelo 'traslacion' | 'similitud', mc (centroide medido), gc (centroide real), s (escala), rot (rad),
    residual_antes_mm, residual_mm (RMS tras aplicar el modelo). La similitud solo se usa si es robusta."""
    M = np.asarray(meas, float).reshape(-1, 2); G = np.asarray(truth, float).reshape(-1, 2)
    mc, gc = M.mean(0), G.mean(0)
    rms = lambda P: float(np.sqrt(((P - G) ** 2).sum(1).mean())) * 1000.0
    antes = rms(M)
    res_t = rms(M - mc + gc)
    out = {"modelo": "traslacion", "mc": mc.tolist(), "gc": gc.tolist(), "s": 1.0, "rot": 0.0,
           "residual_antes_mm": antes, "residual_mm": res_t}
    if len(M) >= 4:
        A, B = M - mc, G - gc
        denom = float((A ** 2).sum())
        if denom > 1e-9:
            U, S, Vt = np.linalg.svd(A.T @ B)
            d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0 else -1.0
            Rm = Vt.T @ np.diag([1.0, d]) @ U.T
            s = float((S * np.array([1.0, d])).sum() / denom)
            rot = math.atan2(Rm[1, 0], Rm[0, 0])
            res_s = rms(s * A @ Rm.T + gc)
            if (SIM_ESCALA[0] <= s <= SIM_ESCALA[1] and abs(math.degrees(rot)) <= SIM_GIRO_MAX_DEG
                    and res_s <= 0.75 * res_t and res_t - res_s >= SIM_MEJORA_MIN_MM):
                out.update(modelo="similitud", s=s, rot=rot, residual_mm=res_s)
    return out


def aplicar_alineacion(model, xy):
    """Aplica el modelo de fit_alineacion (o su version guardada) a un punto (x, y) en metros."""
    mc = np.asarray(model["mc"], float); gc = np.asarray(model["gc"], float)
    s = float(model.get("s", 1.0)); r = float(model.get("rot", 0.0))
    c, sn = math.cos(r), math.sin(r)
    d = np.asarray(xy[:2], float) - mc
    return gc + s * np.array([c * d[0] - sn * d[1], sn * d[0] + c * d[1]])


def alineacion_a_json(model):
    """Modelo -> dict para config/archivo (mm y grados, legible)."""
    return {"modelo": model["modelo"],
            "medido_mm": [round(v * 1000.0, 2) for v in model["mc"]], "real_mm": [round(v * 1000.0, 2) for v in model["gc"]],
            "escala": round(float(model["s"]), 4), "giro_deg": round(math.degrees(float(model["rot"])), 3),
            "residual_mm": None if model.get("residual_mm") is None else round(float(model["residual_mm"]), 2)}


def alineacion_de_json(d):
    """Inverso tolerante de alineacion_a_json; None si el dict no es valido."""
    try:
        mc = [float(v) / 1000.0 for v in d["medido_mm"]]; gc = [float(v) / 1000.0 for v in d["real_mm"]]
        s = float(d.get("escala", 1.0)); rot = math.radians(float(d.get("giro_deg", 0.0)))
        if len(mc) != 2 or len(gc) != 2 or not all(math.isfinite(v) for v in mc + gc + [s, rot]):
            return None
        if not (0.5 <= s <= 2.0) or abs(math.degrees(rot)) > 45.0:
            return None
        r = d.get("residual_mm")
        return {"modelo": str(d.get("modelo", "traslacion")), "mc": mc, "gc": gc, "s": s, "rot": rot,
                "residual_mm": None if r is None else float(r)}
    except (KeyError, TypeError, ValueError):
        return None


class JawCalibrator:
    def __init__(self, grasp, hold_s=HOLD_S, tol_cerrada=TOL_CERRADA, tol_abierta=TOL_ABIERTA,
                 tol_abierta_frac=TOL_ABIERTA_FRAC, mask_max_pct=MASK_MAX_PCT, tol_toque_mm=TOL_TOQUE_MM,
                 max_lejos_mm=MAX_LEJOS_MM):
        self.grasp = grasp
        self.hold_s = max(0.2, float(hold_s)); self.tol_c = float(tol_cerrada); self.tol_a = float(tol_abierta)
        self.tol_af = float(tol_abierta_frac); self.mask_max = float(mask_max_pct)
        self.tol_toque = float(tol_toque_mm) / 1000.0; self.max_lejos = float(max_lejos_mm) / 1000.0
        self.active = False; self.auto = True     # auto=False: solo captura manual (tecla c)
        self.targets = []                         # [(id, (x, y) m, texto)] puntos a tocar (centros de los marcadores)
        self.steps = []; self.i = 0
        self.values = {}                 # (mano, fase) -> lectura capturada
        self.done = {}                   # mano -> (cierre, apertura)
        self.align = {}                  # mano -> modelo de alineacion
        self.failed = {}                 # mano -> texto
        self.afailed = {}                # mano -> texto (alineacion)
        self.retries = {}
        self.result = None               # al terminar (o cancelar): dict
        self.msg = None                  # ultimo mensaje (HUD / consola)
        self._reset_hold(); self._t_step = None
        self.live = {}; self.reason = ""; self.ok_now = False
        self.last_color = {}; self._last_t = 0.0

    # ------------------------------------------------------------ control
    def build_steps(self, hands, jaws=True, align=True):
        out = []
        for h in hands:
            if jaws:
                out += [(h, "open"), (h, "closed")]
            if align and self.targets:
                out += [(h, f"touch{j}") for j in range(len(self.targets))]
        return out

    def start(self, hands, now=None, jaws=True, align=True):
        """hands: manos a calibrar EN ESTE ORDEN (una sola = recalibrar solo esa). jaws/align: que partes. 'k/n'."""
        self.steps = self.build_steps(list(hands), jaws, align)
        if not self.steps:
            return None
        self.jaws, self.do_align = bool(jaws), bool(align and self.targets)
        self.active = True; self.i = 0; self.values = {}; self.done = {}; self.align = {}; self.failed = {}
        self.afailed = {}; self.retries = {}
        self.result = None; self.msg = None; self._t_step = now; self._reset_hold()
        return self.progress_txt()

    def cancel(self):
        if not self.active:
            return None
        self.active = False
        self.msg = "Calibración de pinzas CANCELADA (se conservan los valores anteriores) · C = empezar de nuevo"
        self.result = {"ok": False, "cancelada": True, "umbrales": {k: [round(a, 4), round(b, 4)] for k, (a, b) in self.done.items()},
                       "invertidas": [], "cerrada": {}, "abierta": {}, "alineacion": {}}
        return self.msg

    @property
    def step(self):
        return self.steps[self.i] if self.active and self.i < len(self.steps) else None

    def progress_txt(self):
        return f"{min(self.i + 1, len(self.steps))}/{len(self.steps)}"

    def _reset_hold(self):
        self._hold_t0 = None; self._vals = []

    # ------------------------------------------------------------ evaluacion
    def _touch_idx(self, phase):
        return int(str(phase)[5:])

    def evaluate(self, hand, phase, info):
        """(ok, motivo) de UNA lectura. info: {opening, blobs, mode, mask_pct, tip_world, pose_ok}."""
        info = info or {}
        o, nb, mp = info.get("opening"), info.get("blobs"), float(info.get("mask_pct") or 0.0)
        if o is None or nb is None:
            return False, f"No veo la pinza {_hs(hand)}: acércala con las cintas a la vista"
        if mp > self.mask_max:
            return False, f"Color {_hs(hand)} marca {mp:.1f} % de la imagen (máx {self.mask_max:.0f} %): fondo/piel del mismo tono"
        if is_touch(phase):
            if nb > 1:
                return False, "Veo 2 cintas: CIERRA la pinza y toca con la punta"
            if not info.get("pose_ok", True):
                return False, "La hoja ArUco no se ve bien (necesito ≥ 2 marcadores): no la tapes del todo"
            tw = info.get("tip_world")
            if tw is None:
                return False, f"No localizo la punta {_hs(hand)} sobre la hoja"
            tid, txy, _ = self.targets[self._touch_idx(phase)]
            d = float(np.hypot(tw[0] - txy[0], tw[1] - txy[1]))
            if d > self.max_lejos:
                return False, f"La punta está a {d * 1000:.0f} mm del marcador ID {tid}: toca el CENTRO de ese marcador"
            return True, ""
        if phase == "open":
            if nb < 2:
                return False, "Veo 1 sola cinta: abre más la pinza y enseña las DOS cintas"
            return True, ""
        if nb > 1:
            return False, "Veo 2 cintas: cierra del todo hasta que se junten"
        op = self.values.get((hand, "open"))
        span = float(self.grasp.cfg.get("calib_min_span", 0.0)) if self.grasp is not None else 0.0
        if op is not None and op - o < span:
            return False, f"Casi igual que ABIERTA ({o:.2f} vs {op:.2f}): cierra más"
        return True, ""

    def _sample(self, phase, info):
        if is_touch(phase):
            return (float(info["tip_world"][0]), float(info["tip_world"][1]))
        return float(info["opening"])

    def _spread_ok(self, phase, vals, new):
        if is_touch(phase):
            P = np.array(vals + [new], float); c = np.median(P, axis=0)
            return float(np.max(np.hypot(*(P - c).T))) <= self.tol_toque
        allv = vals + [new]; lo, hi = min(allv), max(allv)
        tol = self.tol_c if phase == "closed" else max(self.tol_a, self.tol_af * median(allv))
        return hi - lo <= tol

    def _median(self, phase, vals):
        if is_touch(phase):
            return tuple(np.median(np.array(vals, float), axis=0).tolist())
        return float(median(vals))

    def feed(self, now, live):
        """Un frame de vision. live: {mano: info}. Devuelve True si cambio el estado (paso/fin). Captura sola."""
        if not self.active:
            return False
        self.live = live or {}; self._last_t = now
        hand, phase = self.step
        info = self.live.get(hand)
        for k, v in self.live.items():                      # comprobacion de color de todas las manos (HUD)
            self.last_color[k] = (float(v.get("mask_pct") or 0.0), v.get("blobs"))
        if self._t_step is None:
            self._t_step = now
        ok, why = self.evaluate(hand, phase, info)
        self.ok_now = ok
        if not ok:
            self.reason = why; self._reset_hold()
            if now - self._t_step >= HINT_AFTER_S and not is_touch(phase):
                self.reason += " · " + "revisa: una cinta en la cara VISIBLE de cada mordaza, cerca de la punta, que se JUNTEN al cerrar"
            return False
        o = self._sample(phase, info)
        moved = self._hold_t0 is not None and bool(self._vals) and not self._spread_ok(phase, self._vals, o)
        if moved:
            self._reset_hold()                               # se movio: reinicia la cuenta atras con esta lectura
        if self._hold_t0 is None:
            self._hold_t0 = now; self._vals = []
        self._vals.append(o)
        self.reason = "Mantén la pinza QUIETA" if moved else ""
        if self.auto and now - self._hold_t0 >= self.hold_s:
            return self._capture(now, self._median(phase, self._vals))
        return False

    def capture_now(self, now=None):
        """Captura manual (tecla c en pleno flujo): la lectura actual si es valida; si no, el motivo."""
        if not self.active:
            return None
        hand, phase = self.step
        info = self.live.get(hand)
        ok, why = self.evaluate(hand, phase, info)
        if not ok:
            self.reason = why
            return why
        self._capture(now, self._sample(phase, info))
        return self.msg

    def _capture(self, now, value):
        hand, phase = self.step
        self.values[(hand, phase)] = value
        if is_touch(phase):
            j = self._touch_idx(phase)
            self.msg = f"{_hs(hand)} punto {j + 1}/{len(self.targets)} guardado (marcador ID {self.targets[j][0]})"
        else:
            self.msg = f"{_hs(hand)} {PHASE_TXT[phase].lower()} guardada ({value:.2f})"
        self._reset_hold(); self._t_step = now
        if phase == "closed":
            self._finish_hand(hand)
        elif is_touch(phase) and self._touch_idx(phase) == len(self.targets) - 1:
            self._finish_align(hand)
        else:
            self.i += 1
        if self.i >= len(self.steps):
            self._finish()
        return True

    def _finish_hand(self, hand):
        c, o = self.values[(hand, "closed")], self.values[(hand, "open")]
        inv = self.grasp.inverted_hands({hand: c}, {hand: o})
        try:
            r = self.grasp.calibrate({hand: c}, {hand: o})
        except ValueError:
            r = {}
        if hand in r:
            self.done[hand] = r[hand]; self.failed.pop(hand, None)
            self.msg = f"{_hs(hand)} OK (cierra < {r[hand][0]:.2f}, abre > {r[hand][1]:.2f})"
            self.i += 1
            return
        n = self.retries[hand] = self.retries.get(hand, 0) + 1
        self.failed[hand] = (f"salió INVERTIDA (cerrada {c:.2f} > abierta {o:.2f})" if hand in inv
                             else f"casi no cambió (cerrada {c:.2f} / abierta {o:.2f})")
        if n >= MAX_REINTENTOS:
            # sin umbrales de esta mano no tiene sentido alinear su punta: se saltan sus toques
            self.i += 1
            while self.i < len(self.steps) and self.steps[self.i][0] == hand and is_touch(self.steps[self.i][1]):
                self.i += 1
            self.msg = f"{_hs(hand)} FALLÓ: {self.failed[hand]}"
            return
        j = self.steps.index((hand, "open")); self.i = j           # repetir SOLO esta mano desde la abierta
        for key in [(hand, "open"), (hand, "closed")]:
            self.values.pop(key, None)
        self.msg = f"{_hs(hand)} {self.failed[hand]}: repite {_hs(hand)} (abierta → cerrada)"

    def _finish_align(self, hand):
        n = len(self.targets)
        meas = [self.values[(hand, f"touch{j}")] for j in range(n)]
        truth = [t[1] for t in self.targets]
        fit = fit_alineacion(meas, truth)
        if fit["residual_mm"] <= MAX_RESIDUAL_MM:
            self.align[hand] = fit; self.afailed.pop(hand, None)
            self.msg = (f"{_hs(hand)} alineada: error {fit['residual_mm']:.1f} mm (antes {fit['residual_antes_mm']:.1f} mm, "
                        f"{'traslación + escala/giro' if fit['modelo'] == 'similitud' else 'traslación'})")
            self.i += 1
            return
        k = self.retries[(hand, "align")] = self.retries.get((hand, "align"), 0) + 1
        self.afailed[hand] = f"error residual {fit['residual_mm']:.1f} mm (> {MAX_RESIDUAL_MM:.0f} mm)"
        if k >= MAX_REINTENTOS:
            self.i += 1
            self.msg = f"{_hs(hand)} alineación FALLÓ: {self.afailed[hand]}"
            return
        j = self.steps.index((hand, "touch0")); self.i = j
        for q in range(n):
            self.values.pop((hand, f"touch{q}"), None)
        self.msg = f"{_hs(hand)} alineación con {self.afailed[hand]}: repite los 4 toques"

    def _finish(self):
        self.active = False
        hands = []
        for h, _ in self.steps:
            if h not in hands:
                hands.append(h)
        partes = []; ok = True
        for h in hands:
            seg = []
            if self.jaws:
                if h in self.done:
                    a, b = self.done[h]; seg.append(f"mordazas OK (cierra < {a:.2f}, abre > {b:.2f})")
                else:
                    seg.append(f"mordazas FALLÓ: {self.failed.get(h, 'sin datos')}"); ok = False
            if self.do_align:
                if h in self.align:
                    f = self.align[h]
                    seg.append(f"alineación OK: error {f['residual_mm']:.1f} mm (antes {f['residual_antes_mm']:.1f})")
                else:
                    seg.append(f"alineación FALLÓ: {self.afailed.get(h, 'sin datos')}"); ok = False
            partes.append(f"{_hs(h)} " + " · ".join(seg))
        cerr = {h: self.values.get((h, "closed")) for h in hands if (h, "closed") in self.values}
        abi = {h: self.values.get((h, "open")) for h in hands if (h, "open") in self.values}
        self.result = {"ok": ok, "umbrales": {k: [round(a, 4), round(b, 4)] for k, (a, b) in self.done.items()},
                       "invertidas": sorted(h for h in hands if h in self.failed and "INVERTIDA" in self.failed[h]),
                       "cerrada": cerr, "abierta": abi,
                       "alineacion": {h: alineacion_a_json(m) | {"residual_antes_mm": round(m["residual_antes_mm"], 2)}
                                      for h, m in self.align.items()}}
        self.msg = ("PINZAS CALIBRADAS: " if ok else "CALIBRACIÓN INCOMPLETA: ") + " | ".join(partes)
        if not ok:
            self.msg += " · C = repetir (1 = solo IZQ, 2 = solo DER)"

    def yaml_snippet(self):
        """Texto para config.yaml (grasp.por_mano) con las manos calibradas."""
        if not self.done:
            return ""
        return "grasp:\n  por_mano:\n" + "".join(f"    {k}: [{a:.4f}, {b:.4f}]\n" for k, (a, b) in sorted(self.done.items()))

    # ------------------------------------------------------------ presentacion
    def color_txt(self, hand):
        mp, nb = self.last_color.get(hand, (None, None))
        if mp is None:
            return f"Color {_hs(hand)}: sin datos"
        bad = mp > self.mask_max or not nb
        return f"Color {_hs(hand)}: {mp:.1f} % de la imagen · {nb or 0} cinta(s) · " + ("REVISA" if bad else "OK")

    def touch_txt(self, hand, phase):
        j = self._touch_idx(phase); tid, txy, _ = self.targets[j]
        tw = (self.live.get(hand) or {}).get("tip_world")
        if tw is None:
            return f"Punto {j + 1} de {len(self.targets)} · marcador ID {tid} · punta sin localizar"
        d = float(np.hypot(tw[0] - txy[0], tw[1] - txy[1])) * 1000.0
        return f"Punto {j + 1} de {len(self.targets)} · marcador ID {tid} · punta a {d:.0f} mm del centro"

    def big(self):
        """Contenido del cartel grande (hashable) o None: (titulo, instruccion, estado, progreso 0-100, ok, linea, extra)."""
        if not self.active or self.step is None:
            return None
        hand, phase = self.step
        if is_touch(phase):
            j = self._touch_idx(phase); tid, _, pos = self.targets[j]
            title = f"ALINEAR PINZA · {_hn(hand)} · paso {self.i + 1} de {len(self.steps)}"
            instr = f"TOCA con la punta CERRADA el marcador {tid} ({pos})"
            linea = self.touch_txt(hand, phase)
        else:
            title = f"CALIBRAR MORDAZAS · {_hn(hand)} · paso {self.i + 1} de {len(self.steps)}"
            instr = (f"ABRE la pinza {_hn(hand)} del todo" if phase == "open" else f"CIERRA la pinza {_hn(hand)} por completo")
            linea = self.color_txt(hand)
        if self.ok_now and self._hold_t0 is not None and self._vals:
            rest = max(0.0, self.hold_s - (self._last_t - self._hold_t0))
            prog = int(round(100 * (1.0 - rest / self.hold_s)))
            status = f"Mantenla quieta… {rest:.1f} s"
        else:
            prog = 0
            status = self.reason or "Buscando las cintas…"
        return (title, instr, status, prog, bool(self.ok_now), linea,
                "Se captura sola · C = capturar ya · Z o Retroceso = cancelar")

    def lines(self):
        """Lineas de texto del HUD (modo compacto las conserva: empiezan por CALIBRAR MORDAZAS)."""
        b = self.big()
        if b is None:
            return []
        t = b[0].replace("ALINEAR PINZA", "CALIBRAR MORDAZAS (alineación)")
        return [f"{t}: {b[1]} · {b[2]}"]
