"""Tracking HSV de dos instrumentos (izquierda = marcador cian, derecha = verde; configurable).
Suavizado exponencial, retencion breve al perder el marcador, estelas y longitud de recorrido por mano.
Calibracion: hsv_from_sample() a partir de un clic sobre el marcador.
Opcional (OFF por defecto): scale_norm -> apertura = separacion de mordazas / sqrt(area media de blob) (adimensional,
independiente de la distancia a la camara) y se rechaza un 2o blob de area muy distinta; roll_proxy -> angulo (grados,
solo visual) de la linea entre las dos mordazas como aproximacion del giro del vastago."""
import math
from collections import deque
import cv2
import numpy as np
from .base import InstrumentTracker, TipDetection
from .filters import OneEuro

from endotrainer import shared
# valores por defecto compartidos con la web; config.yaml (tracking.markers) los sobrescribe por maquina
DEFAULT_MARKERS = {k: dict(v) for k, v in shared.data()["markers_default"].items()}


# Sanidad de rangos HSV (v1.3.21). Caso real 9 nov 2026: el asistente guardo izquierda H 0-91 S>=30 y derecha
# H 0-91 S>=30 (clics fuera de la cinta / muestreados en un frame posterior): las dos manos detectaban fondo/piel el
# 100 % del tiempo. Una cinta de un color ocupa <= ~25 unidades de H; con margenes, mas de 40 no es una cinta.
HUE_MAX_SPAN = 40
SAT_MIN = 50            # S minima por debajo de esto entran blancos, grises y piel
MASK_MAX_FRAC = 0.05    # si un color marca > 5 % de la imagen no es la cinta de una mordaza


def hsv_problems(markers):
    """{mano: [motivos]} de rangos imposibles para una cinta (ventana H > HUE_MAX_SPAN, S minima < SAT_MIN,
    lower > upper) y solapes de H entre manos (> 5 unidades: las dos manos verian el mismo blob)."""
    out = {}
    for k, r in markers.items():
        lo, hi = list(r["lower"]), list(r["upper"]); why = []
        if any(l > u for l, u in zip(lo, hi)):
            why.append(f"rango invertido {lo}-{hi}")
        elif hi[0] - lo[0] > HUE_MAX_SPAN:
            why.append(f"ventana de tono H {lo[0]}-{hi[0]} ({hi[0] - lo[0]} > {HUE_MAX_SPAN})")
        if lo[1] < SAT_MIN:
            why.append(f"saturacion minima S>={lo[1]} (< {SAT_MIN}: entra fondo/piel)")
        if why:
            out[k] = why
    ks = list(markers)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = markers[ks[i]], markers[ks[j]]
            ov = min(a["upper"][0], b["upper"][0]) - max(a["lower"][0], b["lower"][0])
            if ov > 5:
                for k, o in ((ks[i], ks[j]), (ks[j], ks[i])):
                    out.setdefault(k, []).append(f"tono solapado con {o} ({ov} unidades de H)")
    return out


def sanitize_markers(markers, defaults=None):
    """(markers, avisos). Un rango imposible (ventana H, S minima o invertido) se sustituye por el de fabrica de esa
    mano (config.yaml no se modifica) y se avisa; un solape entre manos solo se avisa."""
    defaults = DEFAULT_MARKERS if defaults is None else defaults
    out = {k: dict(v) for k, v in markers.items()}; warns = []
    for k, why in hsv_problems(out).items():
        fatal = [w for w in why if not w.startswith("tono solapado")]
        d = defaults.get(k)
        if fatal and d is not None:
            bad = f"H {out[k]['lower'][0]}-{out[k]['upper'][0]} S>={out[k]['lower'][1]}"
            out[k]["lower"], out[k]["upper"] = list(d["lower"]), list(d["upper"])
            warns.append(f"Color {k}: rango {bad} no valido ({'; '.join(fatal)}) -> se usa el de fabrica "
                         f"H {d['lower'][0]}-{d['upper'][0]}. Recalibra con --setup")
    for k, why in hsv_problems(out).items():
        warns += [f"Color {k}: {w}. Recalibra con --setup" for w in why]
    return out, warns


def hsv_from_sample(frame, x, y, k=7, dh=10, ds=70, dv=70):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    patch = hsv[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1].reshape(-1, 3)
    h, s, v = np.median(patch, 0).astype(int)
    return {"lower": [max(0, h - dh), max(0, s - ds), max(0, v - dv)], "upper": [min(179, h + dh), 255, 255]}


class ColorMarkerTracker(InstrumentTracker):
    def __init__(self, markers=None, min_area=80, trail_len=40, smoothing=0.5, hold_frames=5, min_step_px=1.5, one_euro=None,
                 scale_norm=False, area_ratio_min=1 / 3, roll_proxy=False):
        """one_euro: None = EMA clasico (smoothing); dict {min_cutoff, beta, d_cutoff} = filtro One-Euro (opcional)."""
        self.one_euro = dict(one_euro) if one_euro else None
        self._f = {}
        self.scale_norm, self.area_ratio_min, self.roll_proxy = bool(scale_norm), float(area_ratio_min), bool(roll_proxy)
        self.markers = {k: dict(v) for k, v in (markers or DEFAULT_MARKERS).items()}
        self.min_area, self.smoothing, self.hold, self.min_step = min_area, smoothing, hold_frames, min_step_px
        self.trails = {k: deque(maxlen=trail_len) for k in self.markers}
        self.reset_metrics()
        self.state = {k: None for k in self.markers}
        self.opening = {k: None for k in self.markers}   # apertura de mordazas (px de pantalla) o None
        self.area_total = {k: None for k in self.markers}  # area (px) de las DOS marcas (o del blob fusionado al cerrar) o None
        self._total = None
        self.lost = {k: 0 for k in self.markers}
        self.mask_frac = {k: 0.0 for k in self.markers}   # fraccion de la imagen que marca cada color (sanidad)
        self.blobs = {k: [] for k in self.markers}        # [(area, (x, y), (x, y, w, h))] de los 3 mayores (depuracion d)
        self.roll = {k: None for k in self.markers}      # grados (proxy visual) o None
        self._ang = None
        # 1.3.22, solo diagnostico (no cambia la deteccion): 2 = se emparejaron dos blobs (mordazas separadas),
        # 1 = un solo blob; motivo del blob unico: sin_segundo | segundo_pequeno | segundo_lejos. None = no detectado
        self.jaw_blobs = {k: None for k in self.markers}; self.pair_reason = {k: None for k in self.markers}
        self._pair = None

    def reset_metrics(self):
        self.path_length = {k: 0.0 for k in self.markers}   # px de pantalla

    def calibrate(self, name, frame, x, y):
        self.markers[name].update(hsv_from_sample(frame, x, y))
        return self.markers[name]

    def _detect(self, hsv, r, second_ratio=0.25, max_jaw_px=None, name=None):
        """Blob mayor del color; si hay un segundo blob cercano (otra mordaza) devuelve el punto medio y la apertura (px).
        Un solo blob = mordazas juntas (apertura 0) o marcador unico."""
        mask = cv2.inRange(hsv, np.array(r["lower"]), np.array(r["upper"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]   # 3.x devolvia 3 valores
        if name is not None:
            self.mask_frac[name] = cv2.countNonZero(mask) / float(mask.size)
            self.blobs[name] = []
        if not cnts:
            return None
        blobs = sorted(((cv2.contourArea(c), c) for c in cnts), key=lambda b: -b[0])
        if name is not None:
            for a_, c_ in blobs[:3]:
                m_ = cv2.moments(c_)
                if m_["m00"] > 0:
                    self.blobs[name].append((float(a_), (m_["m10"] / m_["m00"], m_["m01"] / m_["m00"]), cv2.boundingRect(c_)))
        a, c = blobs[0]
        if a < self.min_area:
            return None
        m = cv2.moments(c)
        x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
        opening = 0.0; self._ang = None; self._total = a
        self._pair = "sin_segundo" if len(blobs) < 2 else None
        for a2, c2 in blobs[1:3]:
            if a2 < max(self.min_area * 0.5, second_ratio * a) or a2 <= 0:
                self._pair = self._pair or "segundo_pequeno"
                break
            if self.scale_norm and a2 < self.area_ratio_min * a:
                self._pair = self._pair or "segundo_pequeno"
                break                                   # 2o blob de area muy distinta: no es la otra mordaza
            m2 = cv2.moments(c2)
            x2, y2 = m2["m10"] / m2["m00"], m2["m01"] / m2["m00"]
            d = float(np.hypot(x2 - x, y2 - y))
            self._pair = self._pair or "segundo_lejos"
            if max_jaw_px is None or d <= max_jaw_px:
                self._pair = "dos"
                self._ang = math.degrees(math.atan2(y2 - y, x2 - x)) % 180.0   # linea sin sentido: [0, 180)
                if self.scale_norm:
                    d = d / math.sqrt((a + a2) / 2)
                x, y, opening = (x + x2) / 2, (y + y2) / 2, d
                self._total = a + a2
                break
        return x, y, a, opening

    def _filt(self, name, x, y, op, now):
        f = self._f.get(name)
        if f is None:
            f = self._f[name] = [OneEuro(**self.one_euro) for _ in range(3)]
        return f[0](x, now), f[1](y, now), (None if op is None else f[2](op, now))   # apertura puede faltar (jaw_scale_norm)

    def update(self, frame, max_jaw_px=None, second_ratio=0.25, now=None):
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        dets = []
        for name, r in self.markers.items():
            d = self._detect(hsv, r, second_ratio, max_jaw_px, name)
            prev = self.state[name]
            if d is None:
                self.lost[name] += 1
                self.area_total[name] = None
                self.jaw_blobs[name] = None; self.pair_reason[name] = None
                if prev is not None and self.lost[name] <= self.hold:
                    dets.append(TipDetection(name, int(prev[0]), int(prev[1]), 0.5, 0))
                else:
                    self.state[name] = None; self.trails[name].clear(); self.opening[name] = None; self.roll[name] = None
                    for f in self._f.get(name, []):
                        f.reset()
                continue
            self.lost[name] = 0
            x, y, a, op = d
            self.area_total[name] = self._total
            self.pair_reason[name] = self._pair or "sin_segundo"
            self.jaw_blobs[name] = 2 if self._pair == "dos" else 1
            if self.one_euro is not None:
                import time as _t
                x, y, op = self._filt(name, x, y, op, _t.perf_counter() if now is None else now)
            self.opening[name] = op
            self.roll[name] = self._ang if self.roll_proxy else None
            if prev is not None:
                if self.one_euro is None:
                    k = self.smoothing
                    x, y = k * prev[0] + (1 - k) * x, k * prev[1] + (1 - k) * y
                step = float(np.hypot(x - prev[0], y - prev[1]))
                if step >= self.min_step:
                    self.path_length[name] += step
            self.state[name] = (x, y)
            self.trails[name].append((int(x), int(y)))
            dets.append(TipDetection(name, int(x), int(y), 1.0, a))
        return dets

    def opening_units(self, o, unit):
        """Apertura para GraspMonitor: px/unit (v1.3.0) o adimensional si scale_norm."""
        return None if o is None else (o if self.scale_norm else o / unit)

    def tips(self, dets):
        out = {k: None for k in self.markers}
        for d in dets:
            out[d.name] = (d.x, d.y)
        return out

    def draw(self, frame, detections, trail=None):
        from endotrainer.core.drawing import bgr
        for name, t in self.trails.items():
            col = bgr(self.markers[name].get("color", "mano_der"))
            for i in range(1, len(t)):
                cv2.line(frame, t[i - 1], t[i], col, 1 + (2 * i) // max(1, len(t)), cv2.LINE_AA)
            ang, st = self.roll.get(name), self.state.get(name)
            if self.roll_proxy and ang is not None and st is not None:     # solo visual
                L = 28; c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                p0 = (int(st[0] - L * c), int(st[1] - L * s_)); p1 = (int(st[0] + L * c), int(st[1] + L * s_))
                cv2.line(frame, p0, p1, col, 2, cv2.LINE_AA)
                cv2.putText(frame, f"{ang:.0f}", (int(st[0]) + 10, int(st[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        return frame


# umbrales para la apertura adimensional (separacion / sqrt(area de blob)). APROXIMADOS: dos trozos de cinta iguales
# tocandose dan ~1.0; se recomienda calibrar con la tecla j. Solo se usan con tracking.jaw_scale_norm: true.
SCALE_NORM_GRASP = {"close_threshold": 1.4, "open_threshold": 2.0, "calib_min_span": 0.3}


def grasp_cfg(base, tracking_cfg):
    """cfg de GraspMonitor segun el flag: sin flag = base intacta; con flag = umbrales adimensionales (config grasp_norm)."""
    t = tracking_cfg or {}
    if not t.get("jaw_scale_norm", False):
        return base
    return {**base, **SCALE_NORM_GRASP, **(t.get("grasp_norm") or {})}


def tracker_kwargs(t):
    t = t or {}
    return dict(scale_norm=bool(t.get("jaw_scale_norm", False)), area_ratio_min=float(t.get("jaw_area_ratio_min", 1 / 3)),
                roll_proxy=bool(t.get("roll_proxy", False)))
