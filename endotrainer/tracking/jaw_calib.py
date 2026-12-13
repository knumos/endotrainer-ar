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
# 1.3.49 (Phys): antes de calibrar, la punta cruda (centroide) quedaba a 60+ mm y no se capturaba nunca. Ahora el toque vale
# si el marcador PEDIDO es el mas cercano de los 4 y la punta esta a <= MAX_LEJOS_MM de el (la toma mala se sigue
# rechazando con MAX_RESIDUAL_MM tras fit_alineacion).
MAX_LEJOS_MM = 100.0
MAX_RESIDUAL_MM = 15.0  # tras el ajuste, error medio mayor que esto = toma mala: se repiten los 4 toques
SIM_ESCALA = (0.90, 1.10)   # el modelo con escala/giro solo si ambos quedan dentro de estos limites
SIM_GIRO_MAX_DEG = 6.0
SIM_MEJORA_MIN_MM = 1.0     # ... y mejora el error al menos esto (y a 3/4 o menos) respecto a la sola traslacion
# 1.3.49 (Phys): marker_mm EFECTIVO por mano (tracking.depth.marker_mm = diametro equivalente de UNA funda) medido en los
# 4 toques: distancia real camara -> marcador a lo largo del rayo (pose congelada) y area del blob CERRADO. El blob cerrado
# es la fusion de las dos fundas (A_cerrada ~1,25-1,6 x UNA funda por el solape), y _tip_depth usa UNA funda (area / 2 con
# dos cintas): se divide por k_fusion = A_cerrada / A_una (pasos ABIERTA/CERRADA de la misma mano), acotado a [1, 2].
MARKER_MM_RANGO = (5.0, 35.0)
K_FUSION_RANGO = (1.0, 2.0)
K_FUSION_DEFECTO = 1.5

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


def k_fusion(a_closed, a_single):
    """A_cerrada / A_una funda acotado a K_FUSION_RANGO; K_FUSION_DEFECTO si falta alguna."""
    try:
        a_closed, a_single = float(a_closed), float(a_single)
    except (TypeError, ValueError):
        return K_FUSION_DEFECTO
    if not (math.isfinite(a_closed) and math.isfinite(a_single)) or a_closed <= 0 or a_single <= 0:
        return K_FUSION_DEFECTO
    return min(K_FUSION_RANGO[1], max(K_FUSION_RANGO[0], a_closed / a_single))


def marker_mm_de_toques(toques, f_px, a_single=None, a_closed=None):
    """marker_mm (mm, diametro equivalente de UNA funda) desde los toques [(distancia por el rayo en m, area del blob
    cerrado en px)], con la focal f_px. Inversa de depth_from_area: d = f * D / diam -> D = d * diam / f. Mediana de los
    toques validos, acotada a MARKER_MM_RANGO; None sin toques validos."""
    k = k_fusion(a_closed, a_single); vals = []
    for d_m, a in toques or ():
        try:
            d_m, a = float(d_m), float(a)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(d_m) and math.isfinite(a)) or d_m <= 0 or a <= 0 or not f_px or f_px <= 0:
            continue
        diam = math.sqrt(4.0 * (a / k) / math.pi)
        vals.append(d_m * diam / float(f_px) * 1000.0)
    if not vals:
        return None
    return float(min(MARKER_MM_RANGO[1], max(MARKER_MM_RANGO[0], median(vals))))


def ray_distance(target_xy, cam_o):
    """Distancia (m) del centro optico o = -R^T t al punto (x, y, 0) de la hoja (a lo largo del rayo, no z_cam)."""
    if cam_o is None:
        return None
    o = np.asarray(cam_o, float).ravel()
    if o.size != 3 or not np.all(np.isfinite(o)):
        return None
    return float(np.linalg.norm(np.array([target_xy[0], target_xy[1], 0.0]) - o))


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
        self.k_fusion_por_mano = {}      # 1.3.50: mano -> k_fusion (A_cerrada / A_una funda) de los pasos ABIERTA/CERRADA
        self.marker_mm = {}              # 1.3.49: mano -> marker_mm efectivo (UNA funda) medido en los toques
        self.extra = {}                  # 1.3.49: (mano, fase) -> {area, jaw_ref, d_rayo, f_px} capturados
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
        self.marker_mm = {}; self.extra = {}; self.k_fusion_por_mano = {}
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
        self._hold_t0 = None; self._vals = []; self._xvals = []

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
            if info.get("pose_movida"):
                return False, "Se movió la hoja o la cámara: deja ver los 4 marcadores para volver a fijar la hoja"
            if not info.get("pose_ok", True):
                return False, "La hoja ArUco no se ve bien (necesito ≥ 2 marcadores): no la tapes del todo"
            tw = info.get("tip_world")
            if tw is None:
                return False, f"No localizo la punta {_hs(hand)} sobre la hoja"
            j = self._touch_idx(phase); tid, txy, _ = self.targets[j]
            d = float(np.hypot(tw[0] - txy[0], tw[1] - txy[1]))
            # 1.3.49: el marcador pedido debe ser el MAS CERCANO de los 4 y estar a <= max_lejos
            ds = [float(np.hypot(tw[0] - t_[1][0], tw[1] - t_[1][1])) for t_ in self.targets]
            jn = int(np.argmin(ds))
            if jn != j:
                return False, (f"La punta está más cerca del marcador ID {self.targets[jn][0]} ({ds[jn] * 1000:.0f} mm): "
                               f"toca el ID {tid}")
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
            self._hold_t0 = now; self._vals = []; self._xvals = []
        self._vals.append(o); self._xvals.append(self._extra_sample(phase, info))
        self.reason = "Mantén la pinza QUIETA" if moved else ""
        if self.auto and now - self._hold_t0 >= self.hold_s:
            return self._capture(now, self._median(phase, self._vals), self._extra_median(self._xvals))
        return False

    def _extra_sample(self, phase, info):
        """1.3.49: lecturas para marker_mm por mano: area del blob, area de UNA cinta (jaw_ref), distancia por el rayo."""
        x = {"area": info.get("area"), "jaw_ref": info.get("jaw_ref"), "f_px": info.get("f_px")}
        if is_touch(phase) and self.targets:
            x["d_rayo"] = ray_distance(self.targets[self._touch_idx(phase)][1], info.get("cam_o"))
        return x

    @staticmethod
    def _extra_median(xs):
        out = {}
        for k in ("area", "jaw_ref", "f_px", "d_rayo"):
            v = []
            for x in xs or ():
                try:
                    f = float(x.get(k))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(f) and f > 0:
                    v.append(f)
            out[k] = float(median(v)) if v else None
        return out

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
        self._capture(now, self._sample(phase, info), self._extra_median([self._extra_sample(phase, info)]))
        return self.msg

    def _capture(self, now, value, extra=None):
        hand, phase = self.step
        self.values[(hand, phase)] = value
        self.extra[(hand, phase)] = dict(extra or {})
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
            mm = self.marker_mm_mano(hand)
            if mm is not None:
                self.marker_mm[hand] = mm
                self.k_fusion_por_mano[hand] = self.k_fusion_mano(hand)
            self.msg = (f"{_hs(hand)} alineada: error {fit['residual_mm']:.1f} mm (antes {fit['residual_antes_mm']:.1f} mm, "
                        f"{'traslación + escala/giro' if fit['modelo'] == 'similitud' else 'traslación'})"
                        + (f" · tamaño de funda {mm:.1f} mm" if mm is not None else ""))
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

    def k_fusion_mano(self, hand):
        """1.3.50: k_fusion de la mano = A_cerrada / A_una funda (pasos ABIERTA/CERRADA), acotado a [1, 2]; 1,5 si falta algo."""
        op = self.extra.get((hand, "open")) or {}; cl = self.extra.get((hand, "closed")) or {}
        a_single = op.get("jaw_ref") or (None if not op.get("area") else op["area"] / 2.0)
        return k_fusion(cl.get("area"), a_single)

    def jaw_ref_mano(self, hand):
        """1.3.57: area (px) de UNA cinta/funda con la pinza ABIERTA en el paso de calibracion (jaw_ref; o area / 2)."""
        op = self.extra.get((hand, "open")) or {}
        v = op.get("jaw_ref") or (None if not op.get("area") else op["area"] / 2.0)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) and v > 0 else None

    def marker_mm_mano(self, hand):
        """1.3.49: marker_mm efectivo de la mano con sus 4 toques (o None si faltan distancias/areas/focal)."""
        toques = []; f_px = None
        for j in range(len(self.targets)):
            x = self.extra.get((hand, f"touch{j}")) or {}
            toques.append((x.get("d_rayo"), x.get("area"))); f_px = f_px or x.get("f_px")
        op = self.extra.get((hand, "open")) or {}; cl = self.extra.get((hand, "closed")) or {}
        a_single = op.get("jaw_ref") or (None if not op.get("area") else op["area"] / 2.0)
        return marker_mm_de_toques(toques, f_px, a_single, cl.get("area"))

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
                                      for h, m in self.align.items()},
                       "marker_mm": {h: round(v, 2) for h, v in self.marker_mm.items()},
                       "k_fusion": {h: round(v, 3) for h, v in self.k_fusion_por_mano.items()},
                       "jaw_ref": {h: round(v, 1) for h in hands for v in [self.jaw_ref_mano(h)] if v}}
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
