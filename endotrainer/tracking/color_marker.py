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
# 1.3.49 (Phys): techo del minimo de V (brillo) al calibrar un color. Con SAT_MIN ya se filtran grises/piel; un V minimo
# alto (caso real: 243 - 60 = 183) solo hace que la funda en sombra desaparezca. lower V = min(V_MIN_TECHO, max(30, v - dv)).
V_MIN_TECHO = 85
V_MIN_PISO = 30
V_MIN_AVISO = 120       # hsv_problems avisa (no es fatal) si lower V > esto

# Mordazas (1.3.24, config.yaml tracking.jaw_<clave>). APROXIMADOS.
JAW_DEFAULTS = {
    # 1.3.59 (docs/propuestas_deteccion_pinzas.md, bajo riesgo, APAGADAS por defecto hasta validarlas con grabaciones):
    "eje_suave": False,     # 1.4b: eje de la punta distal = mezcla CONTINUA PCA <-> vastago (sin salto pca/vastago entre frames)
    "ref_persist_s": 0.0,   # 1.3a: s que se CONSERVA jaw_ref tras perder la pinza del todo (0 = como antes: vuelve a la semilla).
                            #       No toca hold_frames ni la retencion de la punta: solo la referencia de UNA cinta abierta.
    "morph_open": 3,        # px del nucleo OPEN (1.3.23: 5, borraba la cinta de 3-4 px de una Maryland); 0 = sin OPEN
    "morph_close": 3,       # px del nucleo CLOSE tras el OPEN (rellena huecos de la cinta); 0 = sin CLOSE
    "second_min_area": 20,  # px minimos del 2o blob (ademas de second_blob_min_ratio x el principal); 1.3.23: min_area/2 = 40
    "max_area_frac": 0.05,  # un blob mayor que esta fraccion de la imagen no es una cinta (= MASK_MAX_FRAC); 0 = sin limite
    "max_jump_frac": 0.25,  # salto maximo (fraccion de la altura) para preferir el blob cercano a la posicion previa
    "merge_ratio": 1.25,    # 1 blob >= este factor x area de UNA cinta abierta = cintas fusionadas = CERRADA real
    "hold_s": 0.4,          # s maximos con apertura retenida si falta la 2a cinta; luego apertura 0 (como 1.3.23)
    # 1.3.45 (sesion real LOQ, 22 nov 2026: SIN pinzas, la mano izquierda se detecto el 100 % de los frames con 175 cambios
    # de estado, agarres, desgarros y puntaje): un objeto fijo de la caja (plastico verde-azulado) entraba por el borde
    # superior de la imagen dentro del rango cian. Un blob que toca el borde de la imagen no es la cinta de la punta (esta
    # siempre dentro del campo; si se sale, la medida no vale): se descarta, y tambien los fragmentos pegados a el.
    "border_px": 2,         # px desde el borde que cuentan como "toca el borde" (0 = sin filtro, comportamiento 1.3.44)
    "border_margin_frac": 0.03,  # fragmentos a menos de esta fraccion de la altura de un blob de borde: mismo objeto
    # 1.3.48 (sesion real LOQ, 10 dic 2026: de 3509 frames con un solo blob, la izquierda tuvo 1145 "segundo_lejos" y 1206
    # "segundo_pequeno"; la derecha 1867 "sin_segundo": dos blobs solo el 9,6 % / 27 % del tiempo). El limite de separacion
    # era FIJO (max_jaw_distance x media altura = 108 px a 720p) aunque la pinza se acerque a la camara y la cinta (y la
    # separacion real de las mordazas) crezca. Ahora:
    "second_far_size_mult": 7.0,   # separacion maxima = max(limite fijo, esto x sqrt(area de UNA cinta)); 0 = solo el limite fijo (1.3.47)
    "second_far_cap_mult": 3.0,    # ... nunca mas de esto x el limite fijo
    "second_far_area_min": 0.4,    # un 2o blob mas alla del limite fijo debe medir entre estas fracciones (x area de UNA cinta:
    "second_far_area_max": 2.5,    #   jaw_ref, o el blob principal sin ref) para ser la otra mordaza y no ruido
    # 1.3.57: punta CURVA (Maryland, tijera curva): el extremo sobre el eje recto del blob cae al costado de la punta real
    # (en la sesion del 13 dic el "+" de la derecha quedaba ~10-15 mm al lado del final de la funda Maryland). Con tip_curva
    # el eje se toma del TRAMO DISTAL (fraccion tip_curva_frac del blob mas lejana del vastago), que sigue la curva.
    "tip_curva": False,            # OFF por defecto (= 1.3.56); tracking.jaw_tip_curva: true para Maryland / tijera curva
    "tip_curva_frac": 0.35,        # fraccion distal del blob usada para el eje local
    "second_ref_base": True,       # el minimo del 2o blob (second_blob_min_ratio) se mide contra UNA cinta (min(principal, jaw_ref)), no
                                   # contra un principal inflado; False = 1.3.47
    # 1.3.49 (pruebas con las fundas reales de Oswaldo: grasper 18,6 mm, Maryland 17,5 mm, tijera 16,8 mm, portaagujas 11 mm
    # de largo interior): el CENTROIDE de la funda quedaba ~9-10 mm detras de la punta real. La punta es ahora el EXTREMO
    # DISTAL robusto de la funda: eje = PCA del blob si es alargado (l1/l2 >= tip_pca_ratio) y esta a <= tip_pca_max_deg
    # de la direccion del vastago (entrada del vastago -> centroide; sin entrada, esquina inferior de la mano); si no, la
    # direccion del vastago. Se toma el percentil tip_pct de los pixeles sobre ese eje (no el pixel extremo, que tiembla) y
    # el desplazamiento desde el centroide se acota a tip_max_off_mult x sqrt(area). Con 2 cintas se usa la UNION de las dos
    # (mismo criterio abierta y cerrada: no salta al abrir/cerrar). La apertura sigue midiendose entre centroides.
    "tip_mode": "distal",          # distal | centroide (= 1.3.48)
    "tip_pct": 95.0,
    "tip_pca_ratio": 2.5,
    "tip_pca_max_deg": 40.0,
    "tip_max_off_mult": 1.5,
    # 1.3.49 (Phys): el filtro de borde (1.3.45) tambien quitaba la cinta REAL al tocar el marcador ID 3 o una esquina. Un blob
    # de borde se CONSERVA si esta a <= max_jump_frac de la posicion previa de esa mano (continuidad); sin posicion previa
    # o lejos, se descarta como antes (objetos fijos de la caja).
    "border_continuity": True,
    # 1.3.50 (Phys): radio de esa continuidad (fraccion de la altura): 0,10 (~70 px en 720p). Antes 0,25 (max_jump_frac, ~180 px):
    # un objeto fijo del borde a ~150 px de la mano podia entrar y ganar por area.
    "border_continuity_frac": 0.10,
}

# PROTOTIPO phys/deteccion-mordazas (tracking.jaw_robust, OFF por defecto = 1.3.24 identico). APROXIMADOS.
# 1) una cinta perdida mas de hold_s NUNCA da apertura 0 (CERRADA): pasa a "sin dato" (None) y GraspMonitor suelta/no cierra;
# 2) un blob unico solo es cierre (fusion) si ademas de area >= merge_ratio x ref se vio a las mordazas ACERCARSE en los
#    ultimos approach_s, o si el area es >= strong_merge_ratio x ref (una sola cinta que crece al acercarse no cierra);
# 3) la retencion de posicion al perder el marcador es en SEGUNDOS (lost_hold_s) y GraspMonitor cuenta su tope de oclusion
#    desde el PRIMER frame sin marcador (stale_hands), no despues de hold_frames.
ROBUST_DEFAULTS = {
    "enabled": False,
    "lost_hold_s": 0.17,        # ~5 frames a 30 fps (hold_frames 5 de 1.3.24), igual a cualquier fps
    "approach_s": 0.6,          # ventana para ver a las dos cintas acercarse antes de fusionarse
    "approach_frac": 0.6,       # apertura (2 blobs) <= 0,6 x la maxima de la ventana = se estaban cerrando
    "approach_open_frac": 0.03, # o apertura (2 blobs) <= 0,03 x altura (= open_threshold 0,06 x media altura)
    "strong_merge_ratio": 1.7,  # sin acercamiento visto: area >= 1,7 x una cinta (dos cintas juntas ~2x) = cierre rapido
    "unknown_without_ref": True,  # un blob unico sin haber visto la pinza abierta = sin dato (no CERRADA al reentrar)
    # 1.3.26 "fix C": dos blobs de area parecida separados MAS que max_jaw_distance (pinza muy abierta o cerca de la
    # camara) no son un blob unico (que acababa en CERRADA a los ~0,5 s). Todo relativo: separacion hasta far_max_mult x
    # max_jaw_distance (fraccion de la media altura de la imagen) y area del 2o blob entre far_area_min y far_area_max x la
    # de UNA cinta calibrada (jaw_ref; sin ref, x el blob principal). Se retiene el estado previo hasta hold_s y despues se
    # lee ABIERTA saturada (apertura = max_jaw_distance); nunca CERRADA.
    "far_pair": True,
    "far_max_mult": 2.0,
    "far_area_min": 0.5,
    "far_area_max": 2.0,
    # 1.3.26: area del blob CERRADO calibrada con la tecla j (tracking.jaw_closed_area_px {mano: px}). Con ella, un blob
    # unico >= punto medio entre UNA cinta abierta y el blob cerrado es cierre aunque no se viera el acercamiento
    # (recupera el cierre brusco con cintas solapadas). Sin calibrar: solo strong_merge_ratio.
    "use_closed_area": True,
}


def robust_cfg(v):
    """tracking.jaw_robust: false | true | {enabled, ...} -> dict completo."""
    if isinstance(v, dict):
        return {**ROBUST_DEFAULTS, "enabled": True, **v}
    return {**ROBUST_DEFAULTS, "enabled": bool(v)}


def closed_area_cfg(v):
    """tracking.jaw_closed_area_px: {mano: px} (tecla j). Ausente, vacio o invalido = {} (ficheros viejos)."""
    out = {}
    for k, a in (v or {}).items() if isinstance(v, dict) else ():
        try:
            a = float(a)
        except (TypeError, ValueError):
            continue
        if a > 0:
            out[str(k)] = a
    return out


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
        if len(lo) > 2 and lo[2] > V_MIN_AVISO:
            why.append(f"brillo minimo V>={lo[2]} (> {V_MIN_AVISO}: la funda en sombra se pierde; recalibra o baja lower V)")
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
        fatal = [w for w in why if not (w.startswith("tono solapado") or w.startswith("brillo minimo"))]   # 1.3.49: V solo avisa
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
    return {"lower": [max(0, h - dh), max(0, s - ds), v_min(v, dv)], "upper": [min(179, h + dh), 255, 255]}


def v_min(v, dv):
    """1.3.49: minimo de V de un rango calibrado, con techo (V_MIN_TECHO) y piso (V_MIN_PISO)."""
    return int(min(V_MIN_TECHO, max(V_MIN_PISO, int(v) - int(dv))))


def blob_pixels(contours):
    """Pixeles (N, 2) float (x, y) del interior de uno o varios contornos."""
    pts = np.vstack([np.asarray(c).reshape(-1, 2) for c in contours])
    x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
    m = np.zeros((max(1, h), max(1, w)), np.uint8)
    cv2.drawContours(m, [np.asarray(c, np.int32) for c in contours], -1, 255, -1, offset=(-x, -y))
    ys, xs = np.nonzero(m)
    if not len(xs):
        return pts.astype(float)
    return np.stack([xs + x, ys + y], 1).astype(float)


def distal_tip(pts, ref_dir=None, pct=95.0, ratio_min=2.5, max_deg=40.0, max_off_mult=1.5, area=None, curva=False,
               curva_frac=0.35, suave=False):
    """1.3.49: extremo distal robusto de una funda (o de la union de las dos cintas). pts: (N, 2) pixeles; ref_dir:
    direccion del vastago (entrada -> centroide). Devuelve (punta (x, y), eje u, 'pca' | 'vastago' | 'centroide')."""
    P = np.asarray(pts, float).reshape(-1, 2)
    C = P.mean(0)
    if len(P) < 3 or ref_dir is None:
        return (float(C[0]), float(C[1])), None, "centroide"
    v = np.asarray(ref_dir, float); nv = float(np.hypot(v[0], v[1]))
    if nv < 1e-9:
        return (float(C[0]), float(C[1])), None, "centroide"
    v = v / nv
    w_, V = np.linalg.eigh(np.cov((P - C).T))
    l1, l2 = float(w_[1]), max(float(w_[0]), 1e-9)
    u_p = V[:, 1]; cosang = float(u_p @ v)
    if suave:                                            # 1.3.59 (1.4b): peso continuo por alargamiento y por angulo al vastago
        up = u_p if cosang > 0 else -u_p
        wr = min(1.0, max(0.0, (l1 / l2 - 1.0) / max(float(ratio_min) - 1.0, 1e-6)))
        c0, c1 = math.cos(math.radians(min(89.0, max_deg + 15.0))), math.cos(math.radians(max_deg))
        wa = min(1.0, max(0.0, (abs(cosang) - c0) / max(c1 - c0, 1e-6)))
        wgt = wr * wa
        um = wgt * up + (1.0 - wgt) * v; nm = float(np.hypot(um[0], um[1]))
        u = um / nm if nm > 1e-9 else v; src = "pca" if wgt >= 0.5 else "vastago"
    elif l1 / l2 >= ratio_min and abs(cosang) >= math.cos(math.radians(max_deg)):
        u = u_p if cosang > 0 else -u_p; src = "pca"
    else:
        u = v; src = "vastago"                           # escorzo o blob corto: el eje PCA gira con el ruido
    s = (P - C) @ u
    if curva and len(P) >= 12:
        Pd = P[s >= float(np.percentile(s, 100.0 * (1.0 - min(0.9, max(0.1, float(curva_frac))))))]
        Cd = Pd.mean(0)
        if len(Pd) >= 6:
            wd, Vd = np.linalg.eigh(np.cov((Pd - Cd).T))
            ud = Vd[:, 1] if float(Vd[:, 1] @ u) > 0 else -Vd[:, 1]
            if float(wd[1]) / max(float(wd[0]), 1e-9) < 1.5:       # tramo distal corto/redondo: direccion centroide -> tramo distal
                g = Cd - C; ng = float(np.hypot(g[0], g[1]))
                ud = g / ng if ng > 1e-6 else u
            if float(ud @ u) >= math.cos(math.radians(60.0)):     # la curva no gira mas de 60 grados
                sd = (Pd - Cd) @ ud
                offd = max(0.0, float(np.percentile(sd, pct)))
                capd = float(max_off_mult) * math.sqrt(float(area) if area else float(len(P)))
                tip = Cd + min(offd, capd) * ud
                if float(np.hypot(*(tip - C))) <= capd * 1.5:
                    return (float(tip[0]), float(tip[1])), (float(ud[0]), float(ud[1])), src + "+curva"
    off = float(np.percentile(s, pct))
    cap = float(max_off_mult) * math.sqrt(float(area) if area else float(len(P)))
    off = max(0.0, min(off, cap, float(s.max())))
    return (float(C[0] + off * u[0]), float(C[1] + off * u[1])), (float(u[0]), float(u[1])), src


class ColorMarkerTracker(InstrumentTracker):
    def __init__(self, markers=None, min_area=80, trail_len=40, smoothing=0.5, hold_frames=5, min_step_px=1.5, one_euro=None,
                 scale_norm=False, area_ratio_min=1 / 3, roll_proxy=False, jaw=None, robust=None, closed_area=None):
        """one_euro: None = EMA clasico (smoothing); dict {min_cutoff, beta, d_cutoff} = filtro One-Euro (opcional).
        jaw: dict con las claves de JAW_DEFAULTS (1.3.24, tracking.jaw_* de config.yaml); None = valores por defecto."""
        self.jaw = {**JAW_DEFAULTS, **(jaw or {})}
        self.one_euro = dict(one_euro) if one_euro else None
        self._eu_ap = None
        if self.one_euro is not None:        # 1.3.70: la apertura puede llevar su propio filtro (claves *_apertura); sin ellas = igual que x/y (1.3.69)
            ap_ = {}
            if "min_cutoff_apertura" in self.one_euro:
                ap_["min_cutoff"] = float(self.one_euro.pop("min_cutoff_apertura"))
            if "beta_apertura" in self.one_euro:
                ap_["beta"] = float(self.one_euro.pop("beta_apertura"))
            if ap_:
                self._eu_ap = {**self.one_euro, **ap_}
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
        self.border_now = {k: False for k in self.markers}   # 1.3.45: este frame se descarto un blob en el borde
        self.shaft_ref = {}      # 1.3.49: {mano: (x, y)} pixel de entrada del vastago (app3d, ShaftEstimator); None = esquina
        self.tip_src = {k: None for k in self.markers}       # 1.3.49: pca | vastago | centroide (eje de la punta distal)
        self.tip_counts = {k: {"pca": 0, "vastago": 0, "centroide": 0} for k in self.markers}
        self.border_kept = {k: 0 for k in self.markers}      # 1.3.49: frames con un blob de borde conservado por continuidad
        self._tip = None
        self.blobs = {k: [] for k in self.markers}        # [(area, (x, y), (x, y, w, h))] de los 3 mayores (depuracion d)
        self.roll = {k: None for k in self.markers}      # grados (proxy visual) o None
        self._ang = None
        # 1.3.22, solo diagnostico (no cambia la deteccion): 2 = se emparejaron dos blobs (mordazas separadas),
        # 1 = un solo blob; motivo del blob unico: sin_segundo | segundo_pequeno | segundo_lejos. None = no detectado
        self.ext_pairs = {}      # 1.3.48: frames con pareja aceptada gracias al limite de separacion escalado
        self.jaw_blobs = {k: None for k in self.markers}; self.pair_reason = {k: None for k in self.markers}
        self._pair = None
        # 1.3.24: con un solo blob la apertura es DESCONOCIDA salvo que el blob sea la fusion de las dos cintas (cerrada).
        # jaw_mode: dos | fusion (cerrada real) | retenida (se conserva estado y apertura previos) | agotada (retencion
        # > jaw_hold_s: vuelve a apertura 0 como 1.3.23) | sin_referencia (aun no se vieron 2 blobs: apertura 0 como 1.3.23)
        self.jaw_mode = {k: None for k in self.markers}; self.jaw_held = {k: False for k in self.markers}
        self.jaw_ref = {k: None for k in self.markers}      # area (px) de UNA cinta con la pinza abierta (EMA de frames con 2 blobs)
        self._ref_lost_t = {}                                # 1.3.59: mano -> t en que se perdio (ref_persist_s)
        self.jaw_ref_seed = {}                               # 1.3.57: jaw_ref guardado en la calibracion (si tracking.jaw_ref_semilla)
        self.jaw_counts = {k: {"retenida": 0, "fusion": 0, "agotada": 0, "sin_referencia": 0, "reenganche": 0, "descartado_grande": 0,
                                "descartado_borde": 0}
                           for k in self.markers}
        self._held_t0 = {k: None for k in self.markers}; self._raw = {k: None for k in self.markers}
        self._a2 = None; self._big = 0; self._reacq = False
        self.robust = robust_cfg(robust); self._rob = bool(self.robust["enabled"]); self._h = None
        self.stale = {k: False for k in self.markers}; self._lost_t0 = {k: None for k in self.markers}
        self._two = {k: deque(maxlen=128) for k in self.markers}   # (t, apertura) de frames con 2 blobs (solo robust)
        self._info = {k: None for k in self.markers}       # ultimo modo informativo (dos | fusion), solo robust
        # 1.3.26: area (px) del blob cerrado calibrada con j; solo la usa jaw_robust (OFF = sin efecto)
        self.closed_area = closed_area_cfg(closed_area)
        self._far = None; self._maxj = None
        self.robust_counts = {k: {"fusion_rechazada": 0, "sin_dato": 0, "lejos_retenida": 0, "lejos_abierta": 0, "fusion_area_cerrada": 0}
                              for k in self.markers}

    def reset_metrics(self):
        self.path_length = {k: 0.0 for k in self.markers}   # px de pantalla

    def calibrate(self, name, frame, x, y):
        self.markers[name].update(hsv_from_sample(frame, x, y))
        return self.markers[name]

    def mask(self, hsv, r):
        """Mascara del color con la morfologia de mordazas (1.3.24): OPEN k_open y luego CLOSE k_close (0 = sin ese paso).
        1.3.23 usaba solo OPEN 5x5, que borra una cinta de 3-4 px (mordaza Maryland)."""
        mask = cv2.inRange(hsv, np.array(r["lower"]), np.array(r["upper"]))
        ko, kc = int(self.jaw["morph_open"]), int(self.jaw["morph_close"])
        if ko > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
        if kc > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
        return mask

    def _detect(self, hsv, r, second_ratio=0.25, max_jaw_px=None, name=None):
        """Blob principal del color; si hay un segundo blob cercano (otra mordaza) devuelve el punto medio y la apertura (px).
        Un solo blob: apertura 0.0 aqui; update() decide si es cierre real (fusion) o una mordaza perdida (retenida).
        1.3.24: el principal se elige por cercania a la posicion previa (y area), no siempre el mayor; un blob mayor que
        jaw_max_area_frac de la imagen no es una cinta."""
        mask = self.mask(hsv, r)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]   # 3.x devolvia 3 valores
        self._a2 = None; self._big = 0; self._reacq = False; self._far = None; self._border = 0; self._tip = None
        self._border_kept = 0
        if name is not None:
            self.mask_frac[name] = cv2.countNonZero(mask) / float(mask.size)
            self.blobs[name] = []
        if not cnts:
            return None
        blobs = []
        for c in cnts:
            a_ = cv2.contourArea(c); m_ = cv2.moments(c)
            if m_["m00"] > 0:
                blobs.append((float(a_), (m_["m10"] / m_["m00"], m_["m01"] / m_["m00"]), c))
        blobs.sort(key=lambda b: -b[0])
        if name is not None:
            self.blobs[name] = [(a_, p_, cv2.boundingRect(c_)) for a_, p_, c_ in blobs[:3]]
        bpx = int(self.jaw.get("border_px", 0) or 0)
        if bpx > 0 and blobs:                            # 1.3.45: objetos que entran por el borde (no son la cinta)
            hh, ww = mask.shape[:2]; rects = [cv2.boundingRect(b[2]) for b in blobs]
            en_borde = [r_[0] < bpx or r_[1] < bpx or r_[0] + r_[2] > ww - bpx or r_[1] + r_[3] > hh - bpx for r_ in rects]
            prev_b = self._raw.get(name) if name is not None else None
            cont = [False] * len(blobs)
            if prev_b is not None and self.jaw.get("border_continuity", True):
                # 1.3.49: continuidad: la cinta seguida que llega al borde (toque del ID 3 / esquinas) se conserva
                jump_b = float(self.jaw.get("border_continuity_frac", 0.10)) * hh   # 1.3.50: radio propio (antes max_jump_frac)
                cont = [e and float(np.hypot(b[1][0] - prev_b[0], b[1][1] - prev_b[1])) <= jump_b for e, b in zip(en_borde, blobs)]
            self._border_kept = sum(cont)
            borde = [r_ for r_, e, k_ in zip(rects, en_borde, cont) if e and not k_]
            if borde:
                mg = float(self.jaw.get("border_margin_frac", 0.0)) * hh
                def junto(r_):
                    return any(r_[0] < q[0] + q[2] + mg and q[0] - mg < r_[0] + r_[2] and r_[1] < q[1] + q[3] + mg and q[1] - mg < r_[1] + r_[3]
                               for q in borde)
                keep = [b for b, r_, k_ in zip(blobs, rects, cont) if k_ or not junto(r_)]
                mx = float(self.jaw["max_area_frac"]) * mask.size
                self._big = sum(1 for b in blobs if b not in keep and mx > 0 and b[0] > mx)   # se siguen contando como grandes
                self._border = len(blobs) - len(keep); blobs = keep
                if not blobs:
                    return None
        max_a = float(self.jaw["max_area_frac"]) * mask.size
        # candidato principal desde min_area/2: una pareja de cintas finas (2 x 3 px) cuenta si JUNTAS llegan a min_area
        cands = [b for b in blobs if b[0] >= 0.5 * self.min_area and (max_a <= 0 or b[0] <= max_a)]
        self._big += sum(1 for b in blobs if max_a > 0 and b[0] > max_a)
        if not cands:
            return None
        prev = self._raw.get(name) if name is not None else None
        best = cands[0]                                  # primer frame / sin posicion previa: el mayor (como 1.3.23)
        if prev is not None and len(cands) > 1:
            jump = float(self.jaw["max_jump_frac"]) * hsv.shape[0]
            near = [(b, float(np.hypot(b[1][0] - prev[0], b[1][1] - prev[1]))) for b in cands]
            near = [(b, d) for b, d in near if d <= jump]
            if near:                                     # area penalizada por distancia: un blob lejano no roba la mano
                best = max(near, key=lambda bd: bd[0][0] * (1.0 - 0.5 * bd[1] / max(jump, 1e-6)))[0]
            else:
                self._reacq = True                       # nada cerca: se re-engancha al mayor
        elif prev is not None:
            jump = float(self.jaw["max_jump_frac"]) * hsv.shape[0]
            self._reacq = float(np.hypot(best[1][0] - prev[0], best[1][1] - prev[1])) > jump
        a, (x, y), _c = best
        tip_cnts = [_c]                                  # 1.3.49: contornos de la funda (o de las dos cintas) para la punta
        opening = 0.0; self._ang = None; self._total = a
        others = [b for b in blobs if b is not best]
        self._pair = "sin_segundo" if not others else None
        floor = float(self.jaw["second_min_area"])
        ref_ = self.jaw_ref.get(name) if name is not None else None
        one = min(a, ref_) if (ref_ and self.jaw.get("second_ref_base", True)) else a      # area de UNA cinta (1.3.48)
        sz_mult = float(self.jaw.get("second_far_size_mult", 0.0) or 0.0)
        lim_px = max_jaw_px
        if max_jaw_px is not None and sz_mult > 0:
            lim_px = min(max(max_jaw_px, sz_mult * math.sqrt(max(ref_ or a, 1.0))),
                         max(1.0, float(self.jaw.get("second_far_cap_mult", 3.0))) * max_jaw_px)
        for a2, (x2, y2), c2_ in others[:3]:
            if a2 < max(floor, second_ratio * one) or a2 <= 0:
                self._pair = self._pair or "segundo_pequeno"
                break
            if self.scale_norm and a2 < self.area_ratio_min * one:
                self._pair = self._pair or "segundo_pequeno"
                break                                   # 2o blob de area muy distinta: no es la otra mordaza
            d = float(np.hypot(x2 - x, y2 - y))
            self._pair = self._pair or "segundo_lejos"
            if self._far is None and max_jaw_px is not None and d > max_jaw_px:
                self._far = (float(a2), d)               # solo lo usa jaw_robust (fix C); OFF no lee esto
            ext_ok = False
            if max_jaw_px is not None and lim_px is not None and max_jaw_px < d <= lim_px:
                base = float(ref_ or a)                  # mas alla del limite fijo: el 2o blob debe parecerse a UNA cinta
                ext_ok = (float(self.jaw.get("second_far_area_min", 0.4)) * base <= a2
                          <= float(self.jaw.get("second_far_area_max", 2.5)) * base)
            if max_jaw_px is None or d <= max_jaw_px or ext_ok:
                if ext_ok and name is not None:
                    self.ext_pairs[name] = self.ext_pairs.get(name, 0) + 1
                self._pair = "dos"
                self._ang = math.degrees(math.atan2(y2 - y, x2 - x)) % 180.0   # linea sin sentido: [0, 180)
                if self.scale_norm:
                    d = d / math.sqrt((a + a2) / 2)
                x, y, opening = (x + x2) / 2, (y + y2) / 2, d
                self._total = a + a2; self._a2 = a2; tip_cnts.append(c2_)
                break
        if (self._total if self._pair == "dos" else a) < self.min_area:
            return None                                  # por debajo de min_area (pareja: sumando las dos cintas)
        if str(self.jaw.get("tip_mode", "distal")).lower() == "distal":
            self._tip = self.distal_of(tip_cnts, (x, y), name, hsv.shape[1], hsv.shape[0])
        return x, y, a, opening

    def shaft_dir(self, name, c, w, h):
        """Direccion del vastago (entrada -> centroide c) para la punta distal. Entrada: shaft_ref[name] (ShaftEstimator)
        o, si no hay, la esquina inferior de la mano (izquierda abajo-izq., derecha abajo-der., otra abajo-centro)."""
        e = (self.shaft_ref or {}).get(name) if name is not None else None
        if e is None:
            e = {"izquierda": (0.0, h - 1.0), "derecha": (w - 1.0, h - 1.0)}.get(name, (w / 2.0, h - 1.0))
        d = (float(c[0]) - float(e[0]), float(c[1]) - float(e[1]))
        return None if math.hypot(*d) < 1e-6 else d

    def distal_of(self, contours, c, name, w, h):
        """((x, y) punta distal, fuente) de la funda (1 contorno) o de la union de las dos cintas (2 contornos)."""
        pts = blob_pixels(contours)
        C = pts.mean(0)
        j = self.jaw
        tip, _u, src = distal_tip(pts, self.shaft_dir(name, C, w, h), float(j.get("tip_pct", 95.0)),
                                  float(j.get("tip_pca_ratio", 2.5)), float(j.get("tip_pca_max_deg", 40.0)),
                                  float(j.get("tip_max_off_mult", 1.5)), area=len(pts),
                                  curva=bool(j.get("tip_curva", False)), curva_frac=float(j.get("tip_curva_frac", 0.35)),
                                  suave=bool(j.get("eje_suave", False)))
        return tip, src

    def _jaw_single(self, name, a, now):
        """Un solo blob. Regla (1.3.24): fusion (cierre real) si su area >= jaw_merge_ratio x el area de UNA cinta vista
        abierta (jaw_ref); si no, es una mordaza perdida/delgada: se RETIENE apertura y estado (sin dato nuevo para el
        antirrebote) como mucho jaw_hold_s; despues, o sin referencia, apertura 0 como 1.3.23. Devuelve (modo, apertura)."""
        ref = self.jaw_ref.get(name)
        if ref is None:
            return "sin_referencia", (None if self._rob and self.robust["unknown_without_ref"] else 0.0)
        if self._rob:
            return self._jaw_single_robust(name, a, now, ref)
        if a >= float(self.jaw["merge_ratio"]) * ref:
            return "fusion", 0.0
        if self.opening.get(name) is None:
            return "sin_referencia", 0.0
        t0 = self._held_t0.get(name)
        if t0 is None:
            t0 = self._held_t0[name] = now
        if now - t0 <= float(self.jaw["hold_s"]) + 1e-9:
            return "retenida", None
        return "agotada", 0.0

    def _approach(self, name, now):
        """Se vio a las dos cintas acercarse (o casi cerradas) en los ultimos approach_s."""
        c = self.robust; h = [(t, o) for t, o in self._two[name] if now - t <= max(1.0, c["approach_s"])]
        if not h:
            return False
        recent = [o for t, o in h if now - t <= c["approach_s"]]
        if not recent:
            return False
        mx = max(o for _, o in h); last = recent[-1]
        lim = c["approach_open_frac"] * (self._h or 720) if not self.scale_norm else None
        return last <= c["approach_frac"] * mx or (lim is not None and last <= lim)

    def _far_pair(self, name, a, ref):
        """fix C (solo robust): el 2o blob rechazado por lejano parece la otra mordaza (area parecida a UNA cinta y
        separacion <= far_max_mult x max_jaw_distance)."""
        c = self.robust
        if not c.get("far_pair", True) or self._far is None or self._maxj is None:
            return False
        a2, d = self._far; base = ref if ref else a
        return (d <= float(c["far_max_mult"]) * self._maxj and float(c["far_area_min"]) * base <= a2 <= float(c["far_area_max"]) * base
                and float(c["far_area_min"]) * base <= a <= float(c["far_area_max"]) * base)

    def _jaw_far(self, name, now):
        """fix C: dos cintas muy separadas. Retiene estado y apertura previos hasta hold_s; despues ABIERTA saturada."""
        if self.opening.get(name) is not None:
            t0 = self._held_t0.get(name)
            if t0 is None:
                t0 = self._held_t0[name] = now
            if now - t0 <= float(self.jaw["hold_s"]) + 1e-9:
                self.robust_counts[name]["lejos_retenida"] += 1
                return "lejos", None
        self.robust_counts[name]["lejos_abierta"] += 1
        d = float(self._maxj)
        return "lejos", (d / math.sqrt(max(self._far[0], 1.0)) if self.scale_norm else d)

    def _jaw_single_robust(self, name, a, now, ref):
        c = self.robust; merge = a >= float(self.jaw["merge_ratio"]) * ref
        if self._info.get(name) == "fusion":            # ya cerrada (fusion vista): el blob unico sigue siendo la pareja
            return "fusion", 0.0                         # cerrada aunque encoja (= 1.3.24, que daba apertura 0 al agotar)
        if merge and (a >= c["strong_merge_ratio"] * ref or self._approach(name, now)):
            return "fusion", 0.0
        ca = self.closed_area.get(name) if c.get("use_closed_area", True) else None
        if merge and ca is not None and ca > ref and a >= 0.5 * (ref + ca):
            self.robust_counts[name]["fusion_area_cerrada"] += 1
            return "fusion", 0.0                         # area calibrada con j: punto medio cinta abierta / blob cerrado
        if merge:
            self.robust_counts[name]["fusion_rechazada"] += 1
        if self.opening.get(name) is None:               # ya sin dato: sigue sin dato hasta 2 cintas o una fusion valida
            return "agotada", None
        t0 = self._held_t0.get(name)
        if t0 is None:
            t0 = self._held_t0[name] = now
        if now - t0 <= float(self.jaw["hold_s"]) + 1e-9:
            return "retenida", None
        return "agotada", None

    def stale_hands(self):
        """Manos cuya posicion es RETENIDA este frame (marcador no visto). Solo con jaw_robust; si no, vacio."""
        return {k for k, v in self.stale.items() if v}

    def _filt(self, name, x, y, op, now):
        f = self._f.get(name)
        if f is None:
            f = self._f[name] = [OneEuro(**self.one_euro), OneEuro(**self.one_euro), OneEuro(**(self._eu_ap or self.one_euro))]
        return f[0](x, now), f[1](y, now), (None if op is None else f[2](op, now))   # apertura puede faltar (jaw_scale_norm)

    def update(self, frame, max_jaw_px=None, second_ratio=0.25, now=None):
        import time as _t
        tnow = _t.perf_counter() if now is None else now
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        self._h = hsv.shape[0]; self._maxj = max_jaw_px
        dets = []
        for name, r in self.markers.items():
            d = self._detect(hsv, r, second_ratio, max_jaw_px, name)
            prev = self.state[name]
            self.jaw_counts[name]["descartado_grande"] += self._big
            self.jaw_counts[name]["descartado_borde"] += int(self._border > 0)
            self.border_now[name] = self._border > 0
            if d is None:
                self.lost[name] += 1
                self.area_total[name] = None
                self.jaw_blobs[name] = None; self.pair_reason[name] = None; self.jaw_mode[name] = None
                if self._rob:
                    if self._lost_t0[name] is None:
                        self._lost_t0[name] = tnow
                    keep = prev is not None and tnow - self._lost_t0[name] <= float(self.robust["lost_hold_s"]) + 1e-9
                else:
                    keep = prev is not None and self.lost[name] <= self.hold
                self.stale[name] = bool(keep and self._rob)
                if keep:
                    dets.append(TipDetection(name, int(prev[0]), int(prev[1]), 0.5, 0))
                    self.jaw_held[name] = False
                else:
                    self.state[name] = None; self.trails[name].clear(); self.opening[name] = None; self.roll[name] = None
                    self.jaw_held[name] = False; self._held_t0[name] = None; self._raw[name] = None
                    rp = float(self.jaw.get("ref_persist_s", 0.0) or 0.0)
                    if rp > 0.0 and self.jaw_ref.get(name) is not None:     # 1.3.59 (1.3a): conserva la ref unos segundos
                        t0 = self._ref_lost_t.setdefault(name, tnow)
                        if tnow - t0 > rp:
                            self.jaw_ref[name] = (self.jaw_ref_seed or {}).get(name); self._ref_lost_t.pop(name, None)
                    else:
                        self.jaw_ref[name] = (self.jaw_ref_seed or {}).get(name); self._ref_lost_t.pop(name, None)
                    self._two[name].clear(); self._info[name] = None
                    for f in self._f.get(name, []):
                        f.reset()
                continue
            self.lost[name] = 0; self.stale[name] = False; self._lost_t0[name] = None
            self._ref_lost_t.pop(name, None)
            x, y, a, op = d
            self._raw[name] = (x, y)                     # continuidad / eleccion del blob: centroide (sin cambios)
            self.border_kept[name] += int(self._border_kept > 0)
            if self._tip is not None:                    # 1.3.49: punta = extremo distal (la apertura no cambia)
                (x, y), src_ = self._tip
                self.tip_src[name] = src_; self.tip_counts[name][src_] = self.tip_counts[name].get(src_, 0) + 1
            else:
                self.tip_src[name] = None
            if self._reacq:
                self.jaw_counts[name]["reenganche"] += 1
            self.area_total[name] = self._total
            self.pair_reason[name] = self._pair or "sin_segundo"
            self.jaw_blobs[name] = 2 if self._pair == "dos" else 1
            if self._pair == "dos":
                one = max(a, self._a2 or 0.0)            # area de UNA cinta abierta (la mayor: la delgada puede erosionarse)
                ref = self.jaw_ref.get(name)
                self.jaw_ref[name] = one if ref is None else 0.7 * ref + 0.3 * one
                mode = "dos"; self._held_t0[name] = None
                if self._rob:
                    self._two[name].append((tnow, float(op)))
            elif self._rob and self._far_pair(name, a, self.jaw_ref.get(name)):
                mode, op = self._jaw_far(name, tnow)      # fix C: nunca CERRADA (no cuenta en jaw_counts: modo nuevo)
            else:
                mode, op = self._jaw_single(name, a, tnow)
                if mode not in ("retenida", "agotada"):     # agotada sigue agotada hasta una medida real (sin ciclos)
                    self._held_t0[name] = None
                self.jaw_counts[name][mode] += 1
            self.jaw_mode[name] = mode; self.jaw_held[name] = mode == "retenida" or (mode == "lejos" and op is None)
            if mode in ("dos", "fusion"):
                self._info[name] = mode
            if self.one_euro is not None:
                x, y, op_f = self._filt(name, x, y, op, tnow)
                op = op_f if op is not None else None
            if op is not None:                           # retenida: se conserva la apertura previa tal cual
                self.opening[name] = op
            elif self._rob and mode in ("agotada", "sin_referencia"):        # robust: sin dato (None), nunca apertura 0 por una cinta perdida
                self.opening[name] = None; self.robust_counts[name]["sin_dato"] += 1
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

    def closed_blob_area(self, name):
        """Area (px) del blob unico (cintas fusionadas) este frame, o None si no hay exactamente un blob (tecla j)."""
        if self.jaw_blobs.get(name) != 1:
            return None
        a = self.area_total.get(name)
        return None if a is None else float(a)

    def set_closed_area(self, areas):
        """Guarda el area del blob cerrado por mano (tecla j). Solo la usa jaw_robust."""
        self.closed_area.update(closed_area_cfg(areas))
        return dict(self.closed_area)

    def seed_jaw_ref(self, refs):
        """1.3.57: area de UNA cinta (px) por mano guardada en calibracion_pinzas.json -> punto de partida de jaw_ref (y valor
        tras una perdida). La EMA con frames de 2 cintas sigue actualizandola; solo valores finitos > 0."""
        out = {}
        for k, v in (refs or {}).items():
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if k in self.jaw_ref and math.isfinite(v) and v > 0:
                out[k] = v
                if self.jaw_ref.get(k) is None:
                    self.jaw_ref[k] = v
        self.jaw_ref_seed = out
        return out

    def held_hands(self):
        """Manos con apertura retenida este frame (GraspMonitor.update(held=...) no cambia su estado)."""
        return {k for k, v in self.jaw_held.items() if v}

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


def jaw_cfg(t):
    """tracking.jaw_* de config.yaml -> dict para ColorMarkerTracker(jaw=...). Claves ausentes = JAW_DEFAULTS."""
    t = t or {}; out = dict(JAW_DEFAULTS)
    for k in JAW_DEFAULTS:
        v = t.get("jaw_" + k)
        if v is not None:
            if isinstance(JAW_DEFAULTS[k], bool):         # 1.3.57: "false"/"off" en texto no es True
                out[k] = v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on", "si", "sí")
            else:
                out[k] = type(JAW_DEFAULTS[k])(v)
    return out


def tracker_kwargs(t):
    t = t or {}
    return dict(scale_norm=bool(t.get("jaw_scale_norm", False)), area_ratio_min=float(t.get("jaw_area_ratio_min", 1 / 3)),
                roll_proxy=bool(t.get("roll_proxy", False)), jaw=jaw_cfg(t), robust=t.get("jaw_robust", False),
                closed_area=t.get("jaw_closed_area_px"))
