"""Bucle del simulador 3D principal: camara USB -> registro ArUco (o laparoscopio virtual) -> puntas y estado de
mordazas (marcadores de color, o raton) -> tejido XPBD en GPU -> render laparoscopico -> HUD, alertas, informe."""
import json, math, os, re, time
from datetime import datetime
import numpy as np
import cv2
from collections import deque

from endotrainer import shared, __version__
from . import backend
from endotrainer.core.grasp import AperturaAuto
from .ar import ArucoRegistrar, CollarTracker, VirtualScope, intrinsics, pixel_ray, display_to_source, sheet_object_points, hoja_giro_deg

WINDOW = "Endotrainer 3D (GPU)"
OPEN, CLOSED = "ABIERTA", "CERRADA"
# feat/oclusion-pinza: profundidad monocular ON por defecto (sin ella la punta siempre se apoya en el tejido y el tejido
# queda delante de la pinza). config.yaml tracking.depth.enabled: false la apaga (con config_version >= 3).
DEPTH_DEFAULT_ON = True
COLLAR_MIN_SIDE_PX = 20.0   # APROXIMADO: por debajo el ID de 4x4 bits es intermitente o falso
COLLAR_MIN_RATE = 0.5       # fraccion minima de frames con el collar detectado
COLLAR_WINDOW = 30          # frames (~1 s) de la ventana por mano
COLLAR_MIN_FRAMES = 10


def cfg3d():
    return shared.data()["sim3d_gpu"]


PROCEDURES = ["pelvis", "anastomosis", "anastomosis_colon", "vats", "tamis", "uniportal", "tamis_cierre", "ivor_abdominal", "ivor_toracica", "ivor_anastomosis", "hemicolectomia_der", "hemicolectomia_izq", "anastomosis_ileocolica", "gastrectomia_distal", "anastomosis_gastroyeyunal", "resection_anterior_baja", "anastomosis_colorrectal", "apendicectomia", "colecistectomia"]


def _merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def proc_cfg(procedure="pelvis"):
    """Configuracion efectiva: sim3d_gpu + sobrescritura de procedures[procedure] (las listas se sustituyen)."""
    base = cfg3d()
    if procedure not in PROCEDURES:
        from . import entrenamiento as _ent
        if _ent.is_drill(procedure):        # 1.3.46: calentamiento (almohadilla plana sin anatomia ni fisica)
            esc = {k: v for k, v in (_ent.cfg().get("escena") or {}).items() if not k.startswith("_")}
            return _merge(base, {**esc, "title": _ent.meta(procedure).get("title", procedure), "drill": procedure})
        raise ValueError(f"procedimiento desconocido: {procedure}")
    return _merge(base, base.get("procedures", {}).get(procedure, {}))


def engine_of(procedure):
    from . import entrenamiento as _ent
    if procedure not in PROCEDURES and _ent.is_drill(procedure):
        return "drill"
    c = cfg3d().get("procedures", {}).get(procedure, {})
    return c.get("engine", "anastomosis" if procedure == "anastomosis" else "tissue")


def report_key(procedure):
    e = engine_of(procedure)
    return "anastomosis_3d" if e == "anastomosis" else ("entrenamiento_3d" if e == "drill" else "diseccion_3d")


def drill_ids():
    """1.3.46: ids de los drills de calentamiento (fuera de PROCEDURES: no entran en la jerarquia N0-N4)."""
    from . import entrenamiento as _ent
    return _ent.drill_ids()


def seg_seg_dist(p1, q1, p2, q2, n=24):
    """Distancia minima (muestreo denso + refinado simple) entre dos segmentos y los puntos mas cercanos."""
    t = np.linspace(0, 1, n)[:, None]
    A = p1 + t * (q1 - p1); B = p2 + t * (q2 - p2)
    D = np.linalg.norm(A[:, None] - B[None], axis=2); i, j = np.unravel_index(np.argmin(D), D.shape)
    return float(D[i, j]), A[i], B[j]


PRESET_CACHE = "preset_medido.json"     # escrito por --check / --selftest (preset elegido por FPS medido en ESTA maquina)
PRESET_LADDER = ["ultra", "alta", "media", "baja"]


def _cache_key(active):
    return f"{active}|{backend.nvidia_info() or 'sin-nvidia'}"


def cached_preset(active, path=PRESET_CACHE):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("clave") == _cache_key(active) and d.get("preset") in PRESET_LADDER:
            return d["preset"]
    except Exception:
        pass
    return None


# GPU NVIDIA con poca VRAM (p. ej. GTX 1050 2 GB de portatil): en auto no pasar de este preset. APROXIMADO (criterio de
# rendimiento, no medido en esa GPU): con CUDA la tabla daba 'ultra' (107k tets, 24 subpasos) y la parte CPU (raycast,
# normales, desgarro) escala con la malla. --preset explicito lo ignora.
LOW_VRAM_MIB = 4096
LOW_VRAM_MAX_PRESET = "media"


def nvidia_vram_mib(info=None):
    """VRAM total (MiB) de la primera GPU de nvidia-smi ('nombre, driver, 2048 MiB') o None."""
    info = backend.nvidia_info() if info is None else info
    try:
        return float(str(info).splitlines()[0].split(",")[-1].strip().split()[0])
    except (ValueError, IndexError, AttributeError):
        return None


def cap_low_vram(preset, active, vram_mib=None):
    """Baja un preset de auto a LOW_VRAM_MAX_PRESET si el backend es CUDA y la GPU tiene < LOW_VRAM_MIB."""
    vram = nvidia_vram_mib() if vram_mib is None else vram_mib
    if active != "cuda" or vram is None or vram >= LOW_VRAM_MIB or preset not in PRESET_LADDER:
        return preset
    return PRESET_LADDER[max(PRESET_LADDER.index(preset), PRESET_LADDER.index(LOW_VRAM_MAX_PRESET))]


# 1.3.26 (de phys/exp-rendimiento 2829f2b, solo el tope por NOMBRE): una GTX 1050 de 4 GB da 4096 MiB en Windows y el
# tope < 4096 MiB no la cubre (auto elegia ultra). GPU NVIDIA de la clase GTX 9xx / GTX 1010-1060 (incl. Ti), MX y GT:
# en auto y SIN preset medido, como mucho 'media'. APROXIMADO (criterio de rendimiento). No hay tope por VRAM < 6 GB.
MODEST_GPU_PATTERNS = (r"\bGTX\s*(9\d\d|10[1-6]0)", r"\bMX\s*\d", r"\bGT\s*\d")


def modest_gpu_name(info=None):
    """True si el nombre de la primera GPU de nvidia-smi es de la clase GTX 9xx/10x0 (hasta 1060), MX o GT."""
    import re
    info = backend.nvidia_info() if info is None else info
    if not info:
        return False
    name = str(info).splitlines()[0].split(",")[0]
    return any(re.search(p, name, re.I) for p in MODEST_GPU_PATTERNS)


def cap_modest_gpu(preset, active, info=None):
    """Baja un preset de la tabla a LOW_VRAM_MAX_PRESET con CUDA y GPU modesta por nombre."""
    if active != "cuda" or preset not in PRESET_LADDER or not modest_gpu_name(info):
        return preset
    return PRESET_LADDER[max(PRESET_LADDER.index(preset), PRESET_LADDER.index(LOW_VRAM_MAX_PRESET))]


def choose_preset(active, requested=None):
    """Orden: preset pedido > preset medido en esta maquina (preset_medido.json) > tabla por backend.
    En auto, con CUDA y < 4 GB de VRAM, nunca por encima de 'media' (cap_low_vram). 1.3.26: sin preset medido, una GPU
    de la clase GTX 10xx / MX / GT tampoco pasa de 'media' (cap_modest_gpu); el preset medido manda."""
    c = cfg3d()
    if requested and requested != "auto":
        return requested
    measured = cached_preset(active)
    if measured:
        return cap_low_vram(measured, active)
    return cap_modest_gpu(cap_low_vram(c["auto_preset"].get(active, "baja"), active), active)


def pick_by_fps(results, target_ms):
    """results: [(preset, frame_ms)] en orden de calidad descendente -> el mejor que cumple el objetivo (o el mas ligero)."""
    for name, ms in results:
        if ms is not None and ms <= target_ms:
            return name
    return results[-1][0] if results else "baja"


def measure_preset(active, procedure="pelvis", target_fps=30, frames=45, path=PRESET_CACHE, log=print):
    """Mide frame_ms real con escena sintetica bajando por PRESET_LADDER desde el preset de la tabla; guarda el elegido."""
    first = cap_low_vram(cfg3d()["auto_preset"].get(active, "baja"), active)
    start = PRESET_LADDER.index(first) if first in PRESET_LADDER else 3
    target_ms = 1000.0 / target_fps; res = []
    for name in PRESET_LADDER[start:]:
        try:
            b = bench(name, active, frames=frames, procedure=procedure, tools=True); ms = b["frame_ms"]
        except Exception as e:      # noqa
            log(f"  preset {name}: ERROR {e!r}"[:200]); ms = None
        res.append((name, ms))
        log(f"  preset {name}: " + ("-" if ms is None else f"{ms:.1f} ms/frame ({1000 / ms:.0f} FPS)"))
        if ms is not None and ms <= target_ms:
            break
    best = pick_by_fps(res, target_ms)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"clave": _cache_key(active), "preset": best, "medidas_ms": dict(res), "objetivo_fps": target_fps,
                       "fecha": datetime.now().strftime("%Y-%m-%d %H:%M")}, f, indent=1)
    except OSError:
        pass
    return best, res


def bar_state(pct, ok_at, mid_frac=0.5):
    """Color del chip (solo visualizacion; no cambia umbrales): ok >= ok_at, mid >= mid_frac*ok_at, si no low."""
    pct = float(pct)
    return "ok" if pct >= ok_at else ("mid" if pct >= mid_frac * ok_at else "low")


def tension_state(frac):
    """Tension del hilo / umbral de corte (cheese_N): verde < 60 %, ambar < 90 %, rojo >= 90 %."""
    return "ok" if frac < 0.6 else ("mid" if frac < 0.9 else "low")


from endotrainer.core.hud import HUD_MS_EVERY  # noqa: E402  (1.3.34, perf 1.4: refresco del texto de ms)


class _Fuentes(dict):
    """1.3.45: fuentes TTF por tamano, cargadas al pedirlas (el HUD escala la letra con la resolucion)."""
    def __init__(self, path):
        super().__init__(); self.path = path

    def __missing__(self, size):
        from PIL import ImageFont
        f = ImageFont.truetype(self.path, int(size)); self[size] = f
        return f


def fmt_tiempo(seg):
    """1.3.45: cronometro de sesion mm:ss (h:mm:ss a partir de una hora)."""
    from .scoring import fmt_tiempo as _f
    return _f(seg)


class HUD:
    # 1.3.45: HUD compacto por defecto (Oswaldo: tapaba demasiado). Lineas que SIEMPRE se ven en el compacto
    COMPACT_KEEP = ("AVISO", "PELIGRO", "Cerca:", "Mordazas SIN CALIBRAR", "CALIBRAR MORDAZAS", "CVS: LOGRADA", "Fase:",
                    "Siguiente:")

    def __init__(self, panel=False):
        self.panel = panel          # fisica-perf B (hud_panel): una mezcla para todo el panel de lineas
        self.compact = False        # 1.3.45: lo fija Sim3D en cada frame (tecla h / d = detalle completo)
        self.compact_head = None    # linea de cabecera del compacto (procedimiento · paso · cronometro · puntaje)
        self.compact_keep = ()      # lineas extra que el compacto no debe ocultar (p. ej. aviso_hud de TAMIS)
        self.big = None             # 1.3.48: cartel grande de la calibracion de mordazas (jaw_cal_big) o None
        self.big_center = False     # 1.3.49: cartel en el CENTRO (pasos de toque); False = abajo (abierta / cerrada)
        try:
            from PIL import ImageFont   # noqa: F401
            cands = ["C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
            self.font = _Fuentes(next(p for p in cands if os.path.exists(p)))
            for z in (16, 20, 28):
                self.font[z]
        except Exception:
            self.font = None

    def compact_lines(self, lines):
        """1.3.45: bloque compacto a partir de las lineas completas (los tests y el informe siguen viendo las mismas
        lineas): cabecera (procedimiento, paso, cronometro, puntaje, alertas criticas), fase, TODAS las filas de chips
        unidas en una (se envuelven al ancho), avisos/peligros, estado de las pinzas en una linea y "h = detalle"."""
        lines = list(lines or [])
        head = self.compact_head or (lines[0] if lines and isinstance(lines[0], str) else "")
        out, chips, hands = [head], [], []
        for it in lines[1:]:
            if self.is_bars(it):
                lab = (it[1] or "").strip().rstrip(":")
                for i, c in enumerate(it[2]):
                    chips.append(((f"{lab}: " if lab and i == 0 else "") + c[0], c[1], c[2]))
                continue
            if not isinstance(it, str):
                continue
            m = re.match(r"^(izquierda|derecha): (.*)$", it)
            if m:
                st = m.group(2).split(" · apertura")[0].split(" · giro")[0]
                hands.append(("Izq " if m.group(1) == "izquierda" else "Der ") + st)
            elif it.startswith(self.COMPACT_KEEP) or "NO LIGAR" in it or it in self.compact_keep:
                out.append(it)
        if chips:
            out.insert(1 + sum(1 for l in out[1:] if l.startswith("Fase:")), ("bars", "", chips))
        out.append(" · ".join(hands + ["h = detalle"]))
        return out

    def _text_width(self, s, size=16):
        """Ancho en px de una cadena (aprox. si no hay TTF)."""
        if self.font is None:
            return max(1, int(len(s) * (9 if size <= 16 else 14)))
        return int(self._mask(s, size).shape[1])

    def _wrap_lines(self, lines, max_w, size=16):
        """Parte lineas para que ninguna rebase max_w px (el fondo del panel puede ajustarse al contenido)."""
        out = []
        for s in lines:
            if s is None or s == "":
                out.append("")
                continue
            if self._text_width(s, size) <= max_w:
                out.append(s)
                continue
            buf = ""
            for tok in s.split(" "):
                cand = tok if not buf else buf + " " + tok
                if self._text_width(cand, size) <= max_w:
                    buf = cand
                    continue
                if buf:
                    out.append(buf)
                if self._text_width(tok, size) <= max_w:
                    buf = tok
                    continue
                # token mas largo que el panel: se corta por caracteres
                piece = ""
                for ch in tok:
                    nxt = piece + ch
                    if piece and self._text_width(nxt, size) > max_w:
                        out.append(piece)
                        piece = ch
                    else:
                        piece = nxt
                buf = piece
            if buf:
                out.append(buf)
        return out

    # ---- chips de progreso (lote 2): una fila = ("bars", etiqueta, [(nombre, pct 0-100, estado)]) ----
    BAR_W, CHIP_GAP = 34, 10
    STATE_BGR = {"ok": (80, 200, 80), "mid": (0, 190, 255), "low": (60, 60, 230), "info": (200, 200, 200)}

    @staticmethod
    def is_bars(item):
        return isinstance(item, tuple) and len(item) == 3 and item[0] == "bars"

    def _chip_w(self, name, size=16):
        return self._text_width(name, size) + 6 + self.BAR_W + self.CHIP_GAP

    def _layout_bars(self, item, max_w, size=16):
        """Parte una fila de chips en filas que quepan en max_w -> [(etiqueta_o_vacia, [chips])]."""
        _, label, chips = item
        if not chips:
            return [], (self._text_width(label, size) + 8 if label else 0)
        rows, cur, w0 = [], [], self._text_width(label, size) + 8 if label else 0
        w = w0
        for ch in chips:
            cw = self._chip_w(ch[0], size)
            if cur and w + cw > max_w:
                rows.append((label if not rows else "", cur)); cur = []; w = w0
            cur.append(ch); w += cw
        rows.append((label if not rows else "", cur))
        return rows, w0

    def _row_w(self, label_w, chips, size=16):
        return label_w + sum(self._chip_w(c[0], size) for c in chips)

    def _draw_bars_row(self, img, x, y, label_w, label, chips, size=16):
        if label:
            self._put(img, label, x, y, size, (240, 240, 240))
        cx = x + label_w
        for name, pct, state in chips:
            self._put(img, name, cx, y, size, (235, 235, 235))
            bx = cx + self._text_width(name, size) + 6; by0 = y + int(round(size * 0.31)); by1 = y + int(round(size * 0.88))
            col = self.STATE_BGR.get(state, self.STATE_BGR["info"])
            cv2.rectangle(img, (bx, by0), (bx + self.BAR_W, by1), (70, 70, 70), -1)
            fw = int(round(self.BAR_W * max(0.0, min(100.0, float(pct))) / 100.0))
            if fw > 0:
                cv2.rectangle(img, (bx, by0), (bx + fw, by1), col, -1)
            cx = bx + self.BAR_W + self.CHIP_GAP

    def _put(self, img, s, x, y, size, bgr):
        if self.font is None:
            cv2.putText(img, shared_ascii(s), (x, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1, cv2.LINE_AA)
        else:
            self._text(img, s, x, y, size, bgr)

    @staticmethod
    def _key(lines):
        """Clave hashable del contenido del HUD (las filas de chips llevan listas)."""
        return tuple((it[0], it[1], tuple(tuple(c) for c in it[2])) if HUD.is_bars(it) else it for it in (lines or []))

    def _layout(self, h, w, lines, banner, hint, row_h, size, hint_size=16, banner_size=28):
        """1.3.34 (perf 1.4): envoltura de lineas, chips y tamano del panel. Solo depende del texto y del tamano del
        frame: se cachea (el HUD cambia pocas veces por segundo; antes se recalculaba todo en cada frame).
        1.3.45: tamanos de letra escalados a la resolucion y modo compacto en la clave."""
        key = (h, w, self._key(lines), bool(banner), hint, row_h, size, hint_size, banner_size, self.BAR_W, self.compact)
        c = self.__dict__.get("_lay")
        if c is not None and c[0] == key:
            return c[1]
        hint_lines, hint_h = [], 0
        if hint:
            hint_lines = self._wrap_lines([hint], max(40, w - 28), hint_size)
            hint_h = 6 + (hint_size + 4) * len(hint_lines)
        banner_h = banner_size + 28 if banner else 0
        max_panel_w = (min(w - 16, max(360, int(w * 0.42))) if self.compact else min(w - 16, max(420, int(w * 0.50))))
        wrapped = []        # str o ("__row__", label_w, label, chips)
        for it in (lines or []):
            if self.is_bars(it):
                rows, lw = self._layout_bars(it, max_panel_w - 24, size)
                wrapped += [("__row__", lw, lab, chips) for lab, chips in rows]
            else:
                wrapped += self._wrap_lines([it], max_panel_w - 24, size)
        max_rows = max(1, (h - hint_h - banner_h - 16) // row_h)
        wrapped = wrapped[:max_rows]
        width_of = lambda s: self._row_w(s[1], s[3], size) if isinstance(s, tuple) else self._text_width(s, size)
        pw = 24
        if wrapped:
            pw = min(max_panel_w, max(24 + width_of(s) for s in wrapped) + 24)
        y0, x0 = 8, 8
        lay = (hint_lines, hint_h, wrapped, any(isinstance(s, tuple) for s in wrapped),
               min(h - hint_h - 4, y0 + 8 + row_h * max(1, len(wrapped))), min(w, x0 + pw))
        self._lay = (key, lay)
        return lay

    def draw(self, img, lines, banner=None, alert=None, hint=None):
        """Solo se tocan las regiones del HUD (antes: 2 copias + 2 mezclas del frame completo y conversion PIL del
        frame entero, ~15 ms en CPU de escritorio y ~35 ms en portatil). El texto se rasteriza una vez por cadena
        (cache) y se mezcla con su mascara: mismo aspecto, ~1-3 ms.
        El fondo semitransparente se dimensiona al texto envuelto: ninguna linea se dibuja fuera del rectangulo.
        1.3.34 (perf 1.4): layout cacheado por contenido (_layout) y, en el panel compacto, los pixeles de texto de
        todo el panel cacheados (_text_panel); el oscurecido sigue siendo solo la ROI del panel."""
        h, w = img.shape[:2]
        k = h / 720.0                              # 1.3.45: letra un poco mas chica y escalada a la resolucion
        if self.compact:
            lines = self.compact_lines(lines)
            size = max(11, int(round(13 * k))); row_h = size + 5; self.BAR_W = max(14, int(round(size * 1.6)))
        else:
            size = max(12, int(round(15 * k))); row_h = size + 6; self.BAR_W = max(20, int(round(size * 2.1)))
        hint_size = max(12, int(round(15 * k))); banner_size = max(18, int(round(26 * k)))
        hint_lines, hint_h, wrapped, has_rows, y1, x1 = self._layout(h, w, lines, banner, hint, row_h, size, hint_size, banner_size)
        if hint:
            r = img[h - hint_h:h]
            r[:] = cv2.addWeighted(np.full_like(r, (60, 40, 0)), 0.7, r, 0.3, 0)
        y0, x0 = 8, 8
        panel = not self.big             # 1.3.49: durante la calibracion guiada no se dibuja el panel de arriba-izq. (tapa el ID 0)
        if panel:
            r = img[y0:y1, x0:x1]
            r[:] = cv2.convertScaleAbs(r, alpha=0.40)
        if alert:
            col = (0, 0, 255) if alert[0] == 2 else (0, 200, 255)
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, 6 if alert[0] == 2 else 3)
        if self.font is None:
            for i, s in enumerate(wrapped if panel else ()):
                yy = 30 + row_h * i
                if yy >= y1 - 2:
                    break
                if isinstance(s, tuple):
                    self._draw_bars_row(img, 16, yy - 14, s[1], s[2], s[3], size)
                else:
                    cv2.putText(img, shared_ascii(s), (16, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
            if banner:
                cv2.putText(img, shared_ascii(banner), (w // 2 - 300, h - 40 - hint_h), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            for i, s in enumerate(hint_lines):
                cv2.putText(img, shared_ascii(s), (12, h - hint_h + 16 + (hint_size + 4) * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 200), 1, cv2.LINE_AA)
            self._draw_big(img)
            return img
        # El panel compacto solo es identico al camino por linea si el texto cabe en el interlineado.
        if panel and (has_rows or not (self.panel and self._text_panel(img, wrapped, 16, 14, row_h, size, (240, 240, 240)))):
            for i, s in enumerate(wrapped):
                yy = 14 + row_h * i
                if yy + 4 >= y1:
                    break
                if isinstance(s, tuple):
                    self._draw_bars_row(img, 16, yy, s[1], s[2], s[3], size)
                else:
                    self._text(img, s, 16, yy, size, (240, 240, 240))
        if banner:
            tw = self.font[banner_size].getlength(banner)
            by1 = h - 30 - hint_h
            by0 = by1 - banner_size - 20
            cv2.rectangle(img, (int(w / 2 - tw / 2 - 14), by0), (int(w / 2 + tw / 2 + 14), by1), self.__dict__.get("banner_col") or (0, 0, 150), -1)
            self._text(img, banner, int(w / 2 - tw / 2), by0 + 4, banner_size, (255, 255, 255))
        for i, s in enumerate(hint_lines):
            self._text(img, s, 12, h - hint_h + 3 + (hint_size + 4) * i, hint_size, (210, 255, 255))
        self._draw_big(img)
        return img

    def _draw_big(self, img):
        """1.3.48: cartel GRANDE centrado de la calibracion guiada de mordazas: titulo, instruccion, estado/cuenta atras
        con barra de progreso y comprobacion de color de la mano. Solo existe mientras dura la calibracion."""
        b = self.big
        if not b:
            return
        title, instr, status, prog, ok, color, extra = b
        h, w = img.shape[:2]; k = h / 720.0
        s_t, s_s = max(14, int(round(20 * k))), max(18, int(round(30 * k)))
        pw = int(min(w - 24, max(640 * k, w * 0.74))); ph = int(round(262 * k))
        x0 = (w - pw) // 2; y0 = max(0, h - ph - int(64 * k))            # abajo: no tapa el campo ni las pinzas
        if self.big_center:                                                # 1.3.49: toques: al centro (la pinza va a las esquinas)
            y0 = max(0, (h - ph) // 2)
        pad = int(18 * k)
        s_i = max(22, int(round(46 * k)))
        while s_i > 22 and self.font is not None and self._text_width(instr, s_i) > pw - 2 * pad:
            s_i -= 2                                                       # la instruccion cabe en una linea
        while s_s > 13 and self.font is not None and self._text_width(status, s_s) > pw - 2 * pad:
            s_s -= 1                                                       # el estado tambien cabe en una linea
        r = img[y0:y0 + ph, x0:x0 + pw]
        r[:] = cv2.addWeighted(np.full_like(r, (30, 20, 10)), 0.78, r, 0.22, 0)
        col = (80, 200, 80) if ok else (0, 190, 255)
        cv2.rectangle(img, (x0, y0), (x0 + pw - 1, y0 + ph - 1), col, max(2, int(3 * k)))
        by = y0 + ph - int(44 * k); bh = max(10, int(20 * k))
        if self.font is None:
            for i, (txt, sc, c) in enumerate(((title, 0.6, (230, 230, 230)), (instr, 0.9, (255, 255, 255)), (status, 0.8, col),
                                               (color, 0.6, (230, 230, 230)))):
                cv2.putText(img, shared_ascii(txt), (x0 + pad, y0 + int(34 * k) + int(46 * k) * i), cv2.FONT_HERSHEY_SIMPLEX, sc * k, c, 2, cv2.LINE_AA)
        else:
            self._text(img, title, x0 + pad, y0 + pad, s_t, (230, 230, 230))
            self._text(img, instr, x0 + pad, y0 + pad + int(32 * k), s_i, (255, 255, 255))
            self._text(img, status, x0 + pad, y0 + pad + int(32 * k) + s_i + int(14 * k), s_s, col)
            self._text(img, color, x0 + pad, y0 + ph - int(88 * k), s_t, (200, 255, 200) if "OK" in color else (150, 200, 255))
        cv2.rectangle(img, (x0 + pad, by), (x0 + pw - pad, by + bh), (70, 70, 70), -1)
        fw = int(round((pw - 2 * pad) * max(0, min(100, prog)) / 100.0))
        if fw > 0:
            cv2.rectangle(img, (x0 + pad, by), (x0 + pad + fw, by + bh), (80, 200, 80), -1)
        if self.font is None:
            cv2.putText(img, shared_ascii(extra), (x0 + pad, by + bh + int(20 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, (210, 210, 210), 1, cv2.LINE_AA)
        else:
            self._text(img, extra, x0 + pad, by + bh + int(4 * k), max(12, int(15 * k)), (210, 210, 210))

    def _mask(self, s, size):
        """Mascara alfa (uint8) del texto con la misma fuente/tamano que ImageDraw.text; cache acotada (se vacia al llegar a 512)."""
        cache = self.__dict__.setdefault("_cache", {})
        key = (s, size)
        m = cache.get(key)
        if m is None:
            from PIL import Image, ImageDraw
            f = self.font[size]; x0, y0, x1, y1 = f.getbbox(s)
            im = Image.new("L", (max(1, x1), max(1, y1)), 0); ImageDraw.Draw(im).text((0, 0), s, font=f, fill=255)
            m = np.asarray(im)
            if len(cache) >= 512:
                cache.clear()
            cache[key] = m
        return m

    def _text(self, img, s, x, y, size, bgr):
        m = self._mask(s, size); h, w = img.shape[:2]
        x0, y0 = max(0, x), max(0, y); x1, y1 = min(w, x + m.shape[1]), min(h, y + m.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        a = m[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)[..., None] / 255.0
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * (1.0 - a) + np.array(bgr, np.float32) * a + 0.5).astype(np.uint8)


    def _sparse(self, s, size):
        """(ys, xs, alfa float32 (N,1)) de los pixeles de texto (mascara > 0) de la cadena; cache junto a _mask."""
        cache = self.__dict__.setdefault("_scache", {})
        key = (s, size); v = cache.get(key)
        if v is None:
            m = self._mask(s, size); ys, xs = np.nonzero(m)
            v = (ys, xs, m[ys, xs].astype(np.float32)[:, None] / 255.0)
            if len(cache) >= 512:
                cache.clear()
            cache[key] = v
        return v

    def _text_panel(self, img, lines, x, y, dy, size, bgr):
        """B (hud_panel): todas las lineas del panel en UNA mezcla float32, y solo sobre los pixeles de texto
        (mascara > 0, indices cacheados por cadena) con la misma formula que _text. Donde la mascara es 0 _text
        devuelve el pixel intacto, asi que el resultado es identico bit a bit al camino por linea siempre que dos
        lineas no compartan pixeles: garantizado si ninguna mascara es mas alta que el interlineado; si no, devuelve
        False y el llamador usa el camino por linea. (Mezclar el rectangulo entero del panel de una vez era MAS
        lento en la caja: el coste es la aritmetica por pixel, no las llamadas.)"""
        if not lines:
            return True
        h, w = img.shape[:2]
        key = (tuple(lines), x, y, dy, size, h, w)         # 1.3.34 (perf 1.4): bitmap del panel cacheado
        c = self.__dict__.get("_pcache")
        if c is not None and c[0] == key:
            Y, X, a = c[1]
        else:
            parts = [self._sparse(s, size) for s in lines]
            if max(self._mask(s, size).shape[0] for s in lines) > dy:
                return False
            Y = np.concatenate([p[0] + (y + dy * i) for i, p in enumerate(parts)])
            X = np.concatenate([p[1] + x for p in parts]); a = np.concatenate([p[2] for p in parts])
            if len(Y) and (Y.min() < 0 or X.min() < 0 or Y.max() >= h or X.max() >= w):
                k = (Y >= 0) & (Y < h) & (X >= 0) & (X < w); Y, X, a = Y[k], X[k], a[k]
            self._pcache = (key, (Y, X, a))
        if not len(Y):
            return True
        px = img[Y, X]
        img[Y, X] = (px * (1.0 - a) + np.array(bgr, np.float32) * a + 0.5).astype(np.uint8)
        return True


def shared_ascii(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


PORT_REARM_S = 0.1   # APROXIMADO: tiempo sin contacto para contar un nuevo choque de ejes
# Suelo de la calidad adaptativa relativo a los subpasos nominales del preset. APROXIMADO (medido en CPU 2026-10-31,
# pelvis/ivor_toracica/TAMIS, reposo): bajar ultra (24) a 14/12/10 subpasos deja 13-15/144-165/403-503 tets invertidos
# mientras dura la degradacion; alta (20) a 12/10 deja 2-6/13-48. Con >= 16 (ultra) y >= 14 (alta): 0 invertidos.
ADAPT_MIN_FRAC = 0.7


def adapt_floor(nominal, min_substeps, frac=ADAPT_MIN_FRAC):
    """Minimo de subpasos al que puede bajar _adapt: el mayor de min_substeps (global) y ceil(frac * nominal)."""
    return max(int(min_substeps), int(math.ceil(float(frac) * int(nominal))))


def new_occ_stats():
    return {"frames": 0, "frames_con_oclusor": 0, "por_mano": {}, "sin_eje": {}, "dentro_tejido": {}, "alternada": 0}


class _GLFrame:
    """1.3.43: marcador que devuelve frame_from_vision con salida GPU: la imagen esta en el FBO de presentacion
    (window_gl.PresentTarget.read_bgr() la lee bajo demanda)."""
    def __repr__(self):
        return "GL_FRAME"


GL_FRAME = _GLFrame()


OVERRIDES_SIM3D_GPU = ("malla", "tear", "vaso_proc", "vaso", "retorno", "amort", "soporte", "sangrado_proc", "sangrado", "succion", "clip", "grasp", "vesicula", "clear", "proxy")


def overrides_sim3d_gpu(c, local_cfg):
    """config.yaml sim3d_gpu.<bloque> mezcla clave a clave sobre el JSON: un config.yaml viejo sin la clave toma el
    defecto del JSON y una clave explicita (p. ej. grasp.lift_pausa_aviso: false) se respeta. 1.3.64: + grasp."""
    loc = (local_cfg or {}).get("sim3d_gpu") or {}
    for k in OVERRIDES_SIM3D_GPU:
        lv = loc.get(k)
        if isinstance(lv, dict):
            c[k] = {**(c.get(k) or {}), **lv}
    return c


class Sim3D:
    # 1.3.48: valores por defecto de clase (instancias creadas con __new__ en pruebas/guiones no pasan por __init__)
    pose_ar = False; jcal = None; pinza_virtual_ar = False; pinza_virtual = False; pinza_sombra_ar = False; cal_path = None; cal_cfg = {}
    pinza_virtual_frames = None; apertura_auto = None; jaw_auto = None; perfil_170 = None; depth_snap = None      # 1.3.55: contadores de pinza virtual dibujada / apertura automatica

    def __init__(self, w=1280, h=720, preset="auto", backend_name=None, local_cfg=None, calib=None, verbose=True, procedure="pelvis",
                 gl_ctx=None):
        self.c = proc_cfg(procedure); local_cfg = local_cfg or {}
        # 1.3.43: gl_ctx = contexto de la ventana GLFW (salida GPU opcional, --display glfw); None = OpenCV (defecto)
        self.gl_out = None; self.display_backend = "opencv"
        lt = (local_cfg.get("sim3d_gpu") or {}).get("timers")      # config.yaml: sim3d_gpu.timers (anula el JSON)
        if lt:
            self.c["timers"] = {**(self.c.get("timers") or {}), **lt}
        from .timers import timers_cfg
        self.timers = timers_cfg(self.c); self._t_frame_last = None
        ls = (local_cfg.get("sim3d_gpu") or {}).get("sombra")      # config.yaml: sim3d_gpu.sombra (solo dibujo)
        if isinstance(ls, dict):
            self.c["sombra"] = {**(self.c.get("sombra") or {}), **ls}
        # opcion D (render_d.py): config.yaml sim3d_gpu.render_d (o sim3d.render_d); defaults en codigo, todo off
        lrd = {**((local_cfg.get("sim3d") or {}).get("render_d") or {}), **((local_cfg.get("sim3d_gpu") or {}).get("render_d") or {})}
        if lrd:
            self.c["render_d"] = {**(self.c.get("render_d") or {}), **lrd}
        _lr6 = local_cfg.get("render") if isinstance(local_cfg.get("render"), dict) else {}
        _lp77 = local_cfg.get("peritoneo")                  # 1.3.77: peritoneo.lamina_calot de config.yaml (OFF por defecto)
        if _lp77 is not None:
            self.c["peritoneo"] = {**(self.c.get("peritoneo") or {}), **(_lp77 if isinstance(_lp77, dict) else {"lamina_calot": _lp77})}
        if "areolar" in _lr6:                               # 1.3.77: render.areolar de config.yaml (OFF por defecto)
            self.c["render"] = {**self.c["render"], "areolar": _lr6["areolar"]}
        if isinstance(_lr6.get("f6"), dict):                # 1.3.66 Bloque D F6: render.f6 de config.yaml (todo off por defecto)
            self.c["render"] = {**self.c["render"], "f6": {**((self.c["render"].get("f6") or {})), **_lr6["f6"]}}
        # fisica-perf (fisica_perf.py): config.yaml sim3d_gpu.fisica_perf; kill switches, defaults en codigo
        from .fisica_perf import fisica_perf_cfg
        self.c["fisica_perf"], _fpa = fisica_perf_cfg((local_cfg.get("sim3d_gpu") or {}).get("fisica_perf"))
        for _m in _fpa:
            print("[aviso]", _m)
        self.c = overrides_sim3d_gpu(self.c, local_cfg)   # 1.3.61: overrides de config.yaml sim3d_gpu (1.3.64: + grasp)
        # 1.3.44: contexto anatomico (organos alrededor del campo, contacto que puntua, aspecto realista, halo). 1.3.64:
        # ENCENDIDO por defecto en la colecistectomia (aprobado por Oswaldo); --contexto off / config.yaml contexto: off lo
        # apaga. Apagado: self.c intacto (imagen y puntaje de v1.3.43, el golden).
        from . import contexto as _cx
        self.contexto_on = bool(_cx.pedido(local_cfg) and _cx.disponible(procedure))
        _cx_pedido_expl = (local_cfg or {}).get("contexto") is not None   # 1.3.64: el aviso solo si se pidio a mano
        self.contexto_aviso = "" if self.contexto_on or not (_cx.pedido(local_cfg) and _cx_pedido_expl) else \
            f"contexto anatómico no disponible en {procedure} (solo colecistectomía en la 1.3.44)"
        if self.contexto_aviso:
            print("[aviso]", self.contexto_aviso)
        if self.contexto_on:
            self.c = _cx.aplicar(self.c, procedure, local_cfg)
        elif isinstance((self.c.get("render") or {}).get("f6"), dict):
            # 1.3.68 (2): los efectos F6 por defecto de la colecistectomia solo con el contexto encendido; contexto apagado = golden.
            # render.f6 explicito en config.yaml se respeta.
            _lf6 = (local_cfg.get("render") or {}).get("f6") if isinstance(local_cfg.get("render"), dict) else None
            _lf6 = _lf6 if isinstance(_lf6, dict) else {}
            self.c["render"] = {**self.c["render"], "f6": {**{k: (v if (k.startswith("_") or k in _lf6) else False)
                                                            for k, v in self.c["render"]["f6"].items()}, **_lf6}}
        self.active = backend.init([backend_name] if backend_name else self.c["backend_order"], verbose=verbose)
        from .tissue import Tissue3D
        from .render_gl import LapRenderer
        self.preset = choose_preset(self.active, preset)
        self.procedure = procedure
        from .niveles import level_of
        _n = level_of(procedure)
        self.level_hud = "" if _n is None else f"Nivel {_n} · "     # jerarquia N0-N4 en la linea de titulo del HUD
        self.engine = engine_of(procedure)
        if self.engine == "anastomosis":      # anastomosis intestinal (delgado/colon) y sleeve bronquial (uniportal)
            from .bowel import Anastomosis3D
            self.tissue = Anastomosis3D(self.c, self.preset)
        elif self.engine == "drill":          # 1.3.46: calentamiento FLS (sin fisica); malla como mucho 'baja'
            from .drill_engine import DrillTissue
            pm = self.c.get("preset_max")
            if pm in PRESET_LADDER and self.preset in PRESET_LADDER and PRESET_LADDER.index(self.preset) < PRESET_LADDER.index(pm):
                self.preset = pm
            self.tissue = DrillTissue(self.c, self.preset, procedure)
            self.level_hud = "Calentamiento · " + self.tissue.drill.tier.capitalize() + " · "
        else:   # disección: pelvis, VATS, TAMIS (mismo motor, anatomia del JSON)
            self.tissue = Tissue3D(self.c, self.preset)
            try:                                       # 1.3.64 (Phys): pre-calienta kernels/caches (baja el pico del primer sello)
                self.tissue.calentar()
            except Exception as e:  # noqa  (solo optimizacion: nunca impide abrir la sesion)
                print("[aviso] calentar:", repr(e))
        self.title = self.c.get("title", procedure)
        self.hints = list(self.c.get("hints", [])); self.hint_i = 0
        self.port = self.c.get("port"); self.port_hits = 0; self.port_conflict_s = 0.0; self._port_in = False; self._port_last_hit = -1e9; self.port_min_mm = None
        self.max_sub = self.tissue.substeps
        self.w, self.h = w, h
        from .shader_realista import resolver as _sr_resolver         # 1.3.54: render.shader_realista (auto por procedimiento)
        self.c["render"] = {**self.c["render"], "shader_realista": _sr_resolver(self.c, local_cfg, procedure)}
        self.renderer = LapRenderer(self.tissue, w, h, self.c, self.c["colors"], ctx=gl_ctx)
        self.K, self.dist = intrinsics(w, h, self.c["camera"]["hfov_deg"], calib)
        self.reg = ArucoRegistrar(self.c, self.K, self.dist)
        mm = (local_cfg.get("aruco") or {}).get("min_markers")     # config.yaml (aruco.min_markers); por defecto 3
        if mm is not None:
            self.reg.min_markers = max(1, min(4, int(mm)))
        _ar = local_cfg.get("aruco") or {}                           # 1.3.48: seguimiento con 2 marcadores (ver ar.py)
        if _ar.get("dos_marcadores") is not None:
            self.reg.dos_modo = str(_ar["dos_marcadores"]).lower()
        for _k, _a in (("dos_max_reproj_px", "dos_max_reproj"), ("dos_max_giro_deg", "dos_max_giro"), ("dos_suavizado", "dos_k")):
            if _ar.get(_k) is not None:
                setattr(self.reg, _a, float(_ar[_k]))
        if _ar.get("dos_max_traslacion_mm") is not None:
            self.reg.dos_max_tras = float(_ar["dos_max_traslacion_mm"]) / 1000.0
        if _ar.get("dos_max_giro_ancla_deg") is not None:                # 1.3.49: guardas acumuladas respecto al ancla
            self.reg.dos_ancla_giro = float(_ar["dos_max_giro_ancla_deg"])
        if _ar.get("dos_max_traslacion_ancla_mm") is not None:
            self.reg.dos_ancla_tras = float(_ar["dos_max_traslacion_ancla_mm"]) / 1000.0
        self.scope = VirtualScope(self.c)
        self.mode = "auto"                  # auto (AR si hay marcadores) | virtual
        self._mode_prev = None; self.mode_changes = 0; self._virt_i = 0; self.sheet_visible_virtual = False
        self.pose_frames = {"ar": 0, "virtual": 0, "sin_hoja": 0}
        mc = local_cfg.get("mouse") or {}
        self.mouse = {"hand": mc.get("hand", local_cfg.get("mouse_hand", "izquierda")), "enabled": mouse_default_enabled(local_cfg, True), "px": None, "closed": False, "cautery": False, "lift": 0.0}
        self.pedal_until = -1.0
        self.opacity = 0.97
        self.mirror = bool(self.c.get("mirror", False))
        self.tracker = None; self.grasp = None
        dc = (local_cfg.get("tracking") or {}).get("depth") or {}
        self.depth_cfg = {"enabled": bool(dc.get("enabled", DEPTH_DEFAULT_ON)), "marker_mm": float(dc.get("marker_mm", 10.0)),
                          "snap_mm": float(dc.get("snap_mm", 4.0))}
        self.depth_snap = None                         # 1.3.70: histeresis del snap a la superficie (OFF = depth_point sin estado, 1.3.69)
        if str(dc.get("snap_histeresis", False)).strip().lower() in ("1", "true", "on", "yes", "si"):
            from .v170 import DepthSnap
            self.depth_cfg.update({"snap_histeresis": True, "snap_hold_mm": float(dc.get("snap_hold_mm", 9.0)),
                                   "snap_soltar_frames": int(dc.get("snap_soltar_frames", 6))})
            self.depth_snap = DepthSnap(self.depth_cfg)
        self._areas = {}; self._depth_frozen = {}
        self._jaw_blobs = {}; self._jaw_mode = {}   # 1.3.43: cintas vistas / modo de mordaza (profundidad x1,41)
        cc = (local_cfg.get("tracking") or {}).get("collar") or {}
        # collar ArUco OPCIONAL (off por defecto desde 1.3.20): solo diagnostico (HUD/informe); nunca mueve la punta
        self.collar = CollarTracker(self.c, self.K, self.dist, {k: v for k, v in cc.items() if k != "enabled"}) if cc.get("enabled", False) else None
        self._collar = {}; self._collar_hist = {}; self.collar_status = {}
        self.reg.full_res = self.collar is not None     # collar de 3 mm: deteccion ArUco a resolucion completa
        self.hud = HUD(panel=self.c["fisica_perf"]["hud_panel"] == "on")
        self.show_help = False   # h: atajos; por defecto HUD de entrenamiento (sin telemetria ni lista de teclas)
        self.show_dev = bool(((local_cfg or {}).get("hud") or {}).get("dev", False))  # telemetria: hud.dev o tecla d
        self.debug = False   # d: panel de depuracion del tracking de color (+ telemetria de desarrollador)
        self.frame_ms = []; self.render_ms = []; self.t_start = None; self.last_pose_src = "virtual"
        self._slow = self._fast = 0
        self.frame_size = None; self._track_frames = 0; self._track_hits = {}; self._mouse_frames = 0
        from endotrainer.tracking.shaft import ShaftEstimator
        # 1.3.22: eje del vastago virtual desde la entrada del instrumento REAL en la imagen (solo visual)
        self.shaft = ShaftEstimator((local_cfg.get("tracking") or {}).get("shaft"))
        self._entry_px = {}; self.axis_src = {}
        self._jaw_diag = {}      # diagnostico de mordazas por mano (solo informe; no cambia umbrales)
        from endotrainer.tracking.quality import TrackingQuality
        self.tq = TrackingQuality()   # 1.3.26: calidad del tracking (solo informe)
        self.stage_ms = {}; self._mark = None          # tiempos por etapa (ms) del frame 3D, para el informe
        import threading
        self.vision_lock = threading.RLock(); self._vmark = None; self._closing = {}   # 1.5: VisionWorker
        self.vision_reset_pend_drops = 0; self.informes_fallidos = 0     # 1.3.39 (Sec/Phys): contadores del informe
        self.vision_epoch = 0; self.vision_epoch_drops = 0; self.vision_epoch_drops_main = 0   # Phys: epoca de reinicio (tecla r)
        self._reset_pendiente = False; self._reporte_pendiente = False                            # Phys: r/j que no obtuvieron el lock
        self.lock_skips = {}; self._notice = None; self._vis_record = None; self._vnames = []   # 1.5: Sec H1/H2
        self.show_gl = False                            # tecla g: panel de pasadas GL (opcion D, F0)
        # oclusion de la pinza REAL (feat/oclusion-pinza): config.yaml oclusion_pinza; tecla x la alterna en vivo
        from .oclusion import occ_cfg
        self.renderer.occ_cfg = occ_cfg((local_cfg or {}).get("oclusion_pinza"))
        _lo = (local_cfg or {}).get("oclusion_pinza")
        if self.contexto_on and (self.c.get("contexto_cfg") or {}).get("interaccion_contexto_defecto") and not (isinstance(_lo, dict) and "excluir_aruco" in _lo):
            self.renderer.occ_cfg["excluir_aruco"] = True     # 1.3.69 (Oswaldo, 14 dic 17:26): ON por defecto solo con el contexto; oclusion_pinza.excluir_aruco explicito manda
        if self.contexto_on and (self.c.get("contexto_cfg") or {}).get("perfil_171_efectivo"):
            from .oclusion import OCC_PERFIL_171       # 1.3.71: perfil opt-in (perfil_171: on); una clave explicita de oclusion_pinza manda
            for k_, v_ in OCC_PERFIL_171.items():
                if not (isinstance(_lo, dict) and k_ in _lo):
                    self.renderer.occ_cfg[k_] = v_
        if self.contexto_on and (self.c.get("contexto_cfg") or {}).get("perfil_172_efectivo"):
            from .oclusion import OCC_PERFIL_172       # 1.3.72: nucleo solo en mordazas, vastago con la regla normal; clave explicita manda
            for k_, v_ in OCC_PERFIL_172.items():
                if not (isinstance(_lo, dict) and k_ in _lo):
                    self.renderer.occ_cfg[k_] = v_
        self._aruco2d = {}                             # 1.3.71: cache de esquinas 2D por id (oclusion_pinza.aruco_2d)
        _cm = (local_cfg or {}).get("calibracion_mordazas")           # 1.3.48: calibracion guiada (hold_s, auto, tolerancias)
        self.cal_cfg = dict(_cm) if isinstance(_cm, dict) else {}
        # 1.3.49: pose CONGELADA de la hoja durante los 4 toques (calibracion_mordazas.pose_congelada) y marker_mm por mano
        from .ar import FrozenPose
        _pc = self.cal_cfg.get("pose_congelada") if isinstance(self.cal_cfg.get("pose_congelada"), dict) else {}
        _pk = {}
        for _src, _dst in (("frames", "n_frames"), ("movimiento_px", "move_px"), ("movimiento_frames", "move_frames"),
                           ("max_traslacion_mm", "max_dt_mm"), ("max_giro_deg", "max_deg")):
            try:
                if _pc.get(_src) is not None:
                    _pk[_dst] = float(_pc[_src])
            except (TypeError, ValueError):
                pass
        self.pose_congelada_on = bool(_pc.get("activar", True))
        self.cal_pose = FrozenPose(self.reg.obj, self.K, self.dist, max_reproj=self.reg.max_reproj, **_pk)
        self.k_fusion_mano = {}          # 1.3.50: mano -> k_fusion (A_cerrada / A_una funda) de la calibracion; vacio = K_FUSION_DEFECTO
        self.marker_mm_mano = {}         # mano -> marker_mm efectivo (UNA funda), de los toques; vacio = tracking.depth.marker_mm
        self._shaft_ref = {}             # entrada del vastago del frame anterior -> direccion de la punta distal
        self._cal_tip_px = {}            # punta (px de la camara) de la mano en calibracion (mira del cartel de toques)
        self.cal_pose_frames = 0
        _rn = (local_cfg or {}).get("render")                          # 1.3.48: render.pinza_virtual_ar (false = sin pinza virtual en AR)
        # 1.3.56: la pinza virtual se ELIMINO. render.pinza_virtual / pinza_virtual_ar / pinza_sombra_ar se siguen leyendo (sin
        # error con configs viejas; el informe dice que estaba configurado) pero NUNCA activan el dibujo: siempre False.
        self.pinza_virtual_cfg = {k: cfg_bool(_rn.get(k), False) for k in ("pinza_virtual", "pinza_virtual_ar", "pinza_sombra_ar")
                                  if k in _rn} if isinstance(_rn, dict) else {}
        self.pinza_virtual_ar = False
        self.pinza_virtual = False
        self.pinza_sombra_ar = False
        self.pinza_virtual_frames = {}          # 1.3.55: mano -> frames en que SE DIBUJO una pinza virtual (debe ser {} con pinza_virtual: false)
        _aa = (local_cfg or {}).get("tracking"); _aa = _aa.get("apertura_auto") if isinstance(_aa, dict) else None
        self.apertura_auto = AperturaAuto(_aa if isinstance(_aa, dict) else None)    # 1.3.55: umbral de apertura inalcanzable -> efectivo
        self.jcal = None; self.pose_ar = False; self.align_models = {}; self.cal_path = None
        self._real_hands = set(); self._occ_pos = {}; self._occ_raw = {}
        self.occ_stats = new_occ_stats()
        self.jaw_cal = None; self.jaw_cal_closed = {}; self.jaw_cal_msg = None; self._openings = {}
        self.jaw_cal_from_cfg = False; self._jaw_msg_until = 0.0; self.jaw_cal_result = None
        self._init_v1351(local_cfg)

    def setup_tracking(self, markers, tracking_cfg=None, grasp_cfg=None):
        from endotrainer.tracking.color_marker import ColorMarkerTracker, tracker_kwargs
        from endotrainer.tracking.color_marker import grasp_cfg as norm_grasp_cfg
        from endotrainer.core.grasp import GraspMonitor
        from endotrainer.tracking.color_marker import sanitize_markers
        t = tracking_cfg or {}
        self.markers_cfg = {k: {"lower": list(map(int, v["lower"])), "upper": list(map(int, v["upper"]))} for k, v in (markers or {}).items()}
        # rangos imposibles (H 0-91, S>=30...) -> fabrica + aviso (caso real 9 nov 2026); config.yaml no se toca
        markers, self.color_warnings = sanitize_markers(markers or {})
        for w_ in self.color_warnings:
            print("[aviso color]", w_)
        self._mask_hist = {}; self.color_live_warn = {}; self._border_hist = {}
        self.tracker = ColorMarkerTracker(markers, t.get("min_area", 80), t.get("trail_len", 40), t.get("smoothing", 0.5), t.get("hold_frames", 5),
                                          one_euro=t.get("one_euro"), **tracker_kwargs(t))
        # base compartida -> umbrales adimensionales si jaw_scale_norm -> config local de la maquina (mismo merge que la app 2D)
        self.grasp = GraspMonitor({**norm_grasp_cfg(shared.data()["grasp"], t), **(grasp_cfg or {})})
        for w_ in getattr(self.grasp, "avisos", []):
            print("[aviso pinza]", w_)
        self._last_px = {}
        self.jaw_auto = None; self._ja_save_t = 0.0; self._ja_avisado = set()
        ja_ = t.get("jaw_auto")                                 # 1.3.70: calibracion automatica de mordazas (solo con la clave; el perfil la pone con el contexto)
        if ja_ and not (isinstance(ja_, dict) and str(ja_.get("enabled", True)).strip().lower() in ("false", "off", "no", "0")):
            from .v170 import JawAuto
            gcf_ = self.grasp.cfg
            self.jaw_auto = JawAuto(ja_ if isinstance(ja_, dict) else None, scale_norm=bool(getattr(self.tracker, "scale_norm", False)),
                                    close_frac=float(gcf_.get("calib_close_frac", 0.35)), open_frac=float(gcf_.get("calib_open_frac", 0.65)),
                                    min_span=float(gcf_.get("calib_min_span", 0.02)))
            for h_ in ((grasp_cfg or {}).get("por_mano") or {}):
                self.jaw_auto.marcar_manual(str(h_))            # config.yaml grasp.por_mano manda
        # 1.3.57: tracking.jaw_ref_semilla (OFF): jaw_ref arranca con el area de UNA funda guardada en la calibracion
        v_ = t.get("jaw_ref_semilla", False)
        self.jaw_ref_semilla = v_ if isinstance(v_, bool) else str(v_).strip().lower() in ("1", "true", "yes", "on", "si")
        if self.jaw_ref_semilla and getattr(self, "jaw_ref_cal", None):
            self.tracker.seed_jaw_ref(self.jaw_ref_cal)

    # ---------------------------------------------------------------- pose
    def collar_seen(self, raw):
        """Collar ArUco por mano (IDs propios, la hoja 0-3 se ignora). Reutiliza la deteccion de la hoja si la hubo."""
        if self.collar is None:
            return {}
        last = getattr(self.reg, "last", None) if self.mode != "virtual" else None
        return self.collar.detect(raw) if last is None else self.collar.detect(corners=last[0], ids=last[1])

    def _aruco_2d_quads(self, now):
        """1.3.71 (oclusion_pinza.aruco_2d): {id: cuadro suv} con las esquinas 2D detectadas en este frame o en los ultimos
        aruco_2d_cache_s (las pinzas tapan los marcadores). Solo lectura del ultimo resultado del registrador."""
        from .oclusion import aruco_quad_2d
        oc = self.renderer.occ_cfg; cache = self.__dict__.setdefault("_aruco2d", {})
        last = getattr(getattr(self, "reg", None), "last", None)
        if last is not None and last[1] is not None:
            obj = getattr(self.reg, "obj", {}) or {}
            for c_, i_ in zip(last[0], np.ravel(last[1])):
                if int(i_) in obj:
                    cache[int(i_)] = (now, np.asarray(c_, float).reshape(4, 2))
        ttl = float(oc.get("aruco_2d_cache_s", 3.0))
        return {i: aruco_quad_2d(q, self.w, self.h, oc.get("aruco_2d_dilat", 0.25), oc.get("aruco_2d_etiqueta", 0.3))
                for i, (t0, q) in cache.items() if 0.0 <= now - t0 <= ttl}

    def pose(self, frame):
        if self.mode != self._mode_prev:
            if self._mode_prev is not None:
                self.mode_changes += 1
                print("[modo]", "VIRTUAL: la superposicion NO sigue la camara (v = volver a AR)" if self.mode == "virtual" else "AR (hoja ArUco)")
            self._mode_prev = self.mode
        ok_ = self.mode != "virtual" and self.reg.update(frame)
        fz = self._cal_pose_tick() if self.mode != "virtual" else None
        if fz is not None:                     # 1.3.49: toques de la calibracion: pose congelada aunque se tapen esquinas
            self.last_pose_src = (f"AR ArUco · pose CONGELADA para los toques ({self.reg.n_seen}/4 vistos"
                                  + (f", {self.cal_pose.last_err:.1f} px" if self.cal_pose.last_err is not None else "") + ")")
            self.pose_frames["ar"] += 1; self.pose_ar = True; self.cal_pose_frames += 1
            return fz[0], np.ravel(fz[1])
        if ok_:
            held = getattr(self.reg, "held", False)
            self.last_pose_src = (f"AR ArUco ({self.reg.n_seen}/4, {self.reg.reproj or 0:.1f} px)"
                                  + (f" · pose retenida (< {self.reg.min_markers} marcadores)" if held else "")
                                  + (" · pose seguida con 2 marcadores" if getattr(self.reg, "refined", False) else "")
                                  + (" · AVISO hoja" if self.reg.warning else ""))
            self._warn_sheet()
            self.pose_frames["ar"] += 1; self.pose_ar = True
            return self.reg.pose()
        self._warn_sheet(); self.pose_ar = False
        if self.mode == "virtual":
            self.pose_frames["virtual"] += 1
            self._virt_i += 1
            if self._virt_i % 15 == 1:            # en virtual se comprueba de vez en cuando si la hoja esta a la vista
                corners, ids = self.reg.detect(frame)
                ids = set() if ids is None else set(int(i) for i in np.ravel(ids)) & set(self.reg.obj)
                self.sheet_visible_virtual = len(ids) >= getattr(self.reg, "min_markers", 3)
        else:
            self.pose_frames["sin_hoja"] += 1
        self.last_pose_src = "Laparoscopio virtual 30°" + (" (tecla v)" if self.mode == "virtual" else " (hoja ArUco no vista)")
        return self.scope.pose()

    def cal_touch_phase(self):
        """True si la calibracion guiada esta en un paso de toque (alineacion)."""
        jc = getattr(self, "jcal", None)
        if jc is None or not jc.active or jc.step is None:
            return False
        from endotrainer.tracking.jaw_calib import is_touch
        return is_touch(jc.step[1])

    def _cal_pose_tick(self):
        """1.3.49 (hilo de vision, tras reg.update): alimenta la pose congelada mientras dura la calibracion guiada y
        aplica la guarda anti-movimiento. Devuelve (R, t) congelada durante los toques, o None."""
        fp = getattr(self, "cal_pose", None)
        jc = getattr(self, "jcal", None)
        if fp is None or not getattr(self, "pose_congelada_on", True) or jc is None or not jc.active:
            if fp is not None and (fp.frozen or fp.buf or fp.moved):
                fp.reset()
            return None
        touch = self.cal_touch_phase()
        lf = getattr(self.reg, "last_full", None)
        if lf is not None:
            fp.feed(lf[0], lf[1], lf[3], lf[2], lock=touch)
        else:
            fp.feed(None, None, getattr(self.reg, "n_seen", 0), None, lock=touch)
        if fp.frozen and touch:
            last = getattr(self.reg, "last", None)
            if last is not None:
                fp.check(*last)
        return fp.pose() if touch else None

    def mode_hud(self):
        """Linea de aviso del modo: en virtual la imagen 3D no se alinea con la camara (es intencionado)."""
        if self.mode != "virtual":
            return None
        return ("AVISO: MODO VIRTUAL (tecla v): la superposición NO sigue la cámara"
                + (" · la hoja ArUco está a la vista: pulsa v para AR" if self.sheet_visible_virtual else ""))

    def _color_sanity(self):
        """Fraccion de la imagen que marca cada color (mediana de 30 frames): > MASK_MAX_FRAC = fondo/piel, no cinta."""
        from endotrainer.tracking.color_marker import MASK_MAX_FRAC
        for k, f in getattr(self.tracker, "mask_frac", {}).items():
            h = self._mask_hist.setdefault(k, deque(maxlen=30)); h.append(f)
            med = float(np.median(h))
            self.color_live_warn[k] = (f"color {k} marca el {100 * med:.0f} % de la imagen (fondo/piel, no la cinta): recalibra con --setup"
                                       if len(h) >= 10 and med > MASK_MAX_FRAC else None)
            hb = self._border_hist.setdefault(k, deque(maxlen=30)); hb.append(bool(getattr(self.tracker, "border_now", {}).get(k)))
            if self.color_live_warn[k] is None and len(hb) >= 10 and sum(hb) > len(hb) / 2:    # 1.3.45
                self.color_live_warn[k] = f"color {k}: objeto fijo en el borde de la imagen (no es la pinza), descartado"

    def _collar_reliable(self, seen, tips):
        """Ventana de COLLAR_WINDOW frames por mano con la pinza a la vista: se ignora el collar si su lado medio es
        < COLLAR_MIN_SIDE_PX o se detecta en < COLLAR_MIN_RATE de los frames (3 mm a 15-25 cm: 11-18 px, intermitente)."""
        if self.collar is None:
            self.collar_status = {}
            return {}
        out = {}
        for hand in self.collar.c["ids"]:
            if tips.get(hand) is None and hand not in seen:
                continue
            h = self._collar_hist.setdefault(hand, deque(maxlen=COLLAR_WINDOW))
            cs = seen.get(hand); h.append(None if cs is None else cs.get("side_px", 0.0))
            sides = [v for v in h if v is not None]
            rate = len(sides) / len(h); side = float(np.median(sides)) if sides else 0.0
            usable = len(h) >= COLLAR_MIN_FRAMES and rate >= COLLAR_MIN_RATE and side >= COLLAR_MIN_SIDE_PX
            note = None if usable else (f"lado {side:.0f} px < {COLLAR_MIN_SIDE_PX:.0f}" if sides and side < COLLAR_MIN_SIDE_PX
                                        else f"detección {100 * rate:.0f}% < {100 * COLLAR_MIN_RATE:.0f}%")
            self.collar_status[hand] = {"deteccion_pct": round(100 * rate), "lado_px": round(side, 1), "fiable": usable, "nota": note}
            if usable and cs is not None:
                out[hand] = cs
        return out

    def _axis_hud(self, hand):
        """Origen del vastago virtual: imagen (borde por el que entra la pinza real) o trocar fijo."""
        if self.tracker is None:
            return ""
        from endotrainer.tracking.shaft import edge_name
        e = self._entry_px.get(hand)
        if e is not None and self.axis_src.get(hand) == "imagen":
            return f" · eje: imagen (borde {edge_name(e, self.w, self.h)})"
        last = self.shaft.last.get(hand) or {}
        return " · eje: trocar fijo" + (f" ({last['reason']})" if last.get("reason") else "")

    def _apertura_auto_tick(self, openings, tips):
        """1.3.55: alimenta AperturaAuto con las aperturas de frames con DOS cintas (mordazas separadas) y deja en
        GraspMonitor.open_eff el umbral de apertura efectivo de cada mano (vacio = el calibrado, como 1.3.54)."""
        aa = self.apertura_auto
        if aa is None or self.grasp is None or not aa.enabled:
            return
        tr = self.tracker; blobs = getattr(tr, "jaw_blobs", None) or {}; modes = getattr(tr, "jaw_mode", None) or {}
        for k in tips:
            lo, hi = self.grasp.thresholds(k)
            o = openings.get(k)
            if tips.get(k) is not None and o is not None and blobs.get(k) == 2 and modes.get(k) in (None, "dos"):
                aa.add(k, float(o))
            eff = aa.efectivo(k, lo, hi)
            if eff is None:
                self.grasp.open_eff.pop(k, None)
            else:
                if k not in getattr(aa, "avisado", set()):
                    aa.avisado = getattr(aa, "avisado", set()) | {k}
                    print(f"[aviso] pinza {k}: el umbral de ABIERTA calibrado ({hi:.2f}) no se alcanza nunca (2 cintas <= {aa.p90(k):.2f}); "
                          f"uso {eff:.2f} automaticamente. Recalibra esa mano (tecla {'1' if k == 'izquierda' else '2'}) a la distancia de trabajo.")
                self.grasp.open_eff[k] = eff

    def _jaw_auto_tick(self, openings, tips, now):
        """1.3.70: alimenta JawAuto con aperturas de frames con DOS cintas y le deja ajustar los umbrales por mano (la manual gana)."""
        ja = self.jaw_auto
        if ja is None or self.grasp is None or not ja.enabled:
            return
        tr = self.tracker; blobs = getattr(tr, "jaw_blobs", None) or {}; modes = getattr(tr, "jaw_mode", None) or {}
        for k in tips:
            o = openings.get(k)
            if tips.get(k) is not None and o is not None and blobs.get(k) == 2 and modes.get(k) in (None, "dos"):
                ja.add(k, float(o), now)
        for h in ja.tick(now, self.grasp):
            if h not in self._ja_avisado:
                self._ja_avisado.add(h); c_, o_ = self.grasp.thresholds(h)
                print(f"[pinza auto] {h}: umbrales {c_:.3f}/{o_:.3f} ajustados con la apertura observada "
                      f"({len(ja.win.get(h) or ())} muestras); la tecla c (calibracion manual) manda sobre esto")
        if ja.sucio and now - self._ja_save_t >= float(ja.c["guardar_cada_s"]):
            self._ja_save_t = now
            if self.cal_save_auto():
                ja.sucio = False

    def _jaw_stats(self, openings):
        """Solo informe (1.3.22): por mano, frames con 2 blobs (mordazas separadas) frente a 1, motivo del blob unico y
        apertura (unidades de GraspMonitor) cuando hay 2 blobs. Distingue "no se ve la 2a cinta" de "apertura < 0,06"."""
        tr = self.tracker; blobs = getattr(tr, "jaw_blobs", None) or {}     # trackers sin diagnostico: nada
        for k in list(blobs):
            nb = blobs.get(k)
            if nb is None:
                continue
            d = self._jaw_diag.setdefault(k, {"n": 0, "dos": 0, "uno": 0, "motivos": {}, "ap": deque(maxlen=5000), "modos": {}})
            d["n"] += 1
            md = (getattr(tr, "jaw_mode", None) or {}).get(k)        # 1.3.24: dos | fusion | retenida | agotada | sin_referencia
            if md is not None:
                d.setdefault("modos", {})[md] = d.setdefault("modos", {}).get(md, 0) + 1
            if nb == 2:
                d["dos"] += 1
                if openings.get(k) is not None:
                    d["ap"].append(float(openings[k]))
            else:
                d["uno"] += 1; why = (getattr(tr, "pair_reason", None) or {}).get(k) or "sin_segundo"
                d["motivos"][why] = d["motivos"].get(why, 0) + 1

    def jaw_report(self):
        out = {}
        for k, d in self._jaw_diag.items():
            n = max(1, d["n"]); ap = np.asarray(d["ap"], float)
            lo, hi = self.grasp.thresholds(k) if self.grasp is not None else (None, None)
            pct = lambda v: round(100.0 * v / n, 1)
            q = (lambda x: round(float(np.percentile(ap, x)), 4)) if len(ap) else (lambda x: None)
            out[k] = {"frames_detectada": d["n"], "dos_blobs": d["dos"], "un_blob": d["uno"],
                      "dos_blobs_pct": pct(d["dos"]), "un_blob_pct": pct(d["uno"]),
                      "un_blob_motivo": dict(d["motivos"]),
                      "apertura_dos_blobs": {"n": int(len(ap)), "p10": q(10), "p50": q(50), "p90": q(90)},
                      "dos_blobs_bajo_cierre_pct": None if not len(ap) or lo is None else round(100.0 * float((ap < lo).mean()), 1),
                      "dos_blobs_entre_umbrales_pct": None if not len(ap) or lo is None else round(100.0 * float(((ap >= lo) & (ap <= hi)).mean()), 1),
                      "dos_blobs_sobre_apertura_pct": None if not len(ap) or hi is None else round(100.0 * float((ap > hi).mean()), 1)}
            md = d.get("modos") or {}; jc = (getattr(self.tracker, "jaw_counts", None) or {}).get(k) or {}
            out[k].update({"frames_apertura_retenida": md.get("retenida", 0), "frames_cierre_fusion": md.get("fusion", 0),
                           "frames_retencion_agotada": md.get("agotada", 0), "frames_sin_referencia": md.get("sin_referencia", 0),
                           "apertura_retenida_pct": pct(md.get("retenida", 0)),
                           "reenganches": jc.get("reenganche", 0), "blobs_descartados_grandes": jc.get("descartado_grande", 0),
                           "frames_blob_en_borde_descartado": jc.get("descartado_borde", 0),
                           "frames_pareja_separacion_escalada": int((getattr(self.tracker, "ext_pairs", None) or {}).get(k, 0)),
                           "area_cinta_ref_px": None if getattr(self.tracker, "jaw_ref", {}).get(k) is None
                           else round(float(self.tracker.jaw_ref[k]), 1)})
        return out

    def _collar_hud(self, hand):
        st = self.collar_status.get(hand)
        if self.collar is None or st is None:
            return ""
        if hand in self._collar:
            return f" · collar ID {self._collar[hand]['id']} ({st['lado_px']:.0f} px)"
        return " · collar ignorado (" + (st["nota"] or "no visto") + ")"

    def marker_mm_de(self, hand):
        """1.3.49: marker_mm de la mano: el calibrado en los toques (calibracion guiada) o tracking.depth.marker_mm."""
        v = (getattr(self, "marker_mm_mano", None) or {}).get(hand)
        return float(v) if v else self.depth_cfg["marker_mm"]

    def k_fusion_de(self, hand):
        """1.3.50: k_fusion = A_cerrada / A_una funda de la mano (calibracion guiada, acotado a [1, 2]) o K_FUSION_DEFECTO (1,5)."""
        from endotrainer.tracking.jaw_calib import K_FUSION_DEFECTO, K_FUSION_RANGO
        v = (getattr(self, "k_fusion_mano", None) or {}).get(hand)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return K_FUSION_DEFECTO
        return min(K_FUSION_RANGO[1], max(K_FUSION_RANGO[0], v)) if math.isfinite(v) else K_FUSION_DEFECTO

    def _tip_depth(self, hand):
        """Profundidad monocular APROXIMADA de la punta (m) o None (= superficie). Usa el area de las dos marcas /2
        (tracking.depth.marker_mm = diametro de UNA marca) y se congela mientras la pinza cierra o esta cerrada:
        al cerrar, la profundidad es la del ultimo frame abierto (antes el blob fusionado acercaba la punta 2-4 cm)."""
        g = self.grasp; snap = getattr(self, "_closing", None) or {}
        if hand in snap:                       # 1.5: estado copiado por vision_stage para ESTE frame (sin leer el grasp vivo)
            closing = bool(snap[hand])
        else:
            closing = g is not None and (g.state.get(hand) == CLOSED or hand in getattr(g, "_pending", {}))
        if closing and hand in self._depth_frozen:
            return self._depth_frozen[hand]
        # 1.3.43 (fix x1,41 de la 1.3.42): con UNA sola cinta vista y sin fusion (modo retenida / agotada /
        # sin_referencia) el area ya es la de una marca: /2 la alejaba x1,41 (+5-8 cm). Se congela la ultima
        # profundidad valida si existe; si no, se usa el area de una cinta tal cual.
        nb = (getattr(self, "_jaw_blobs", None) or {}).get(hand)
        md = (getattr(self, "_jaw_mode", None) or {}).get(hand)
        single = nb == 1 and md in ("retenida", "agotada", "sin_referencia")
        if single and hand in self._depth_frozen:
            return self._depth_frozen[hand]
        a = self._areas.get(hand)
        if a and closing and nb == 1:
            # 1.3.50: pinza cerrada SIN frame abierto previo (nada congelado): el blob son las 2 fundas fusionadas
            # (A_cerrada ~ k_fusion x A_una) y marker_mm es de UNA funda: se divide por k_fusion, no por 2 ni se usa tal cual.
            a_ef = float(a) / self.k_fusion_de(hand)
        else:
            a_ef = None if not a else (float(a) if single else a / 2.0)
        z = depth_from_area(a_ef, float(self.K[0, 0]), self.marker_mm_de(hand))
        if closing:
            return z
        if z is None:
            self._depth_frozen.pop(hand, None)
        else:
            self._depth_frozen[hand] = z
        return z

    def _stage(self, name):
        now = time.perf_counter()
        if self._mark is not None:
            self.stage_ms.setdefault(name, deque(maxlen=600)).append((now - self._mark) * 1000)
        self._mark = now

    def stage_report(self):
        """{etapa: {medio, p95}} en ms (ultimos 600 frames). tejido_paso incluye el solver (sim_ms) y la logica Python."""
        return {k: {"medio": round(float(np.mean(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)}
                for k, v in self.stage_ms.items() if len(v)}

    def _warn_sheet(self):
        """Aviso de consola una vez por cambio (el HUD lo muestra en cada frame)."""
        w = getattr(self.reg, "warning", None)
        if w != getattr(self, "_sheet_warned", None):
            self._sheet_warned = w
            if w:
                print("[aviso]", w)

    def tool_axis(self, hand, p, R=None, tv=None):
        """Direccion punta -> trocar del vastago VIRTUAL (solo dibujo). 1.3.22: si hay entrada fiable del instrumento
        real en la imagen (ShaftEstimator) y pose de camara, el "trocar" es un punto del rayo de ese pixel de entrada a
        la altura del trocar fijo: el vastago proyectado va de la punta al borde por el que entra la pinza real.
        Sin estimacion fiable (o en puerto unico, donde los ejes se usan para colisiones): trocares fijos de 1.3.21."""
        return self._tool_geom(hand, p, R, tv)[0]

    def _tool_geom(self, hand, p, R=None, tv=None):
        tro = np.asarray(self.c["virtual_scope"]["trocars_tools"].get(hand, [0.05, -0.06, 0.11]), float)
        p = np.asarray(p, float); e = self._entry_px.get(hand)
        if e is None or R is None or self.port:
            self.axis_src[hand] = "trocar"
            return tro - p, 0.12
        o, d = pixel_ray(e, self.K, R, tv)
        dist_tip = float(np.linalg.norm(p - o)); q = None
        if abs(d[2]) > 1e-6:
            s_ = (tro[2] - o[2]) / d[2]
            if 0.02 < s_ < 1.5 * dist_tip:
                q = o + s_ * d
        if q is None or np.linalg.norm(q - p) < 0.02:
            q = o + d * (0.5 * dist_tip)          # delante de la camara y en el rayo de entrada
        ax = q - p; n = float(np.linalg.norm(ax))
        if n < 1e-6:
            self.axis_src[hand] = "trocar"
            return tro - p, 0.12
        self.axis_src[hand] = "imagen"
        return ax, min(0.40, max(0.12, n + 0.02))

    # ---------------------------------------------------------------- frame
    def frame(self, raw, now, tips_px=None, jaws=None, cautery=None, tips_3d=None):
        """tips_px/jaws/cautery: guion opcional; tips_3d fija profundidad en demos.
        Sin guion se usan tracker + ratón, sin cambios en el control clínico.
        1.5: secuencial = vision_stage + frame_from_vision en el mismo hilo (mismo resultado que v1.3.33). En vivo con
        tracking.vision_worker on, run_live llama a vision_stage desde el hilo VisionWorker y frame_from_vision aqui."""
        t0 = time.perf_counter()
        vis = self.vision_stage({"raw": raw, "now": now, "scripted": bool(tips_px or tips_3d), "tips_given": bool(tips_px), "t0": t0})
        return self.frame_from_vision(vis, tips_px, jaws, cautery, tips_3d, t0=t0)

    def vision_stage(self, job):
        """1.5: TODO lo que lee la imagen de la camara (reescalado, pose ArUco de la hoja, tracker de color, collar,
        GraspMonitor, calidad del tracking, eje del vastago). Puede correr en el hilo VisionWorker: toma vision_lock
        (el estado del tracker/registrador/grasp solo se modifica aqui y el hilo principal lo lee con el mismo lock).
        job = {raw, now, scripted, [mouse], [t0]} -> dict con TODO lo que necesita frame_from_vision (resultado nuevo
        por frame: el hilo principal no comparte buffers mutables con el hilo de vision)."""
        with self.vision_lock:
            ep = job.get("epoch")
            if ep is not None and ep != self.vision_epoch:
                # Phys: el job se envio ANTES de pulsar r. Procesarlo escribiria tracker/grasp con una imagen anterior al
                # reinicio (agarre fantasma). No se toca ningun estado vivo; el resultado se descarta.
                self.vision_epoch_drops += 1
                return {"descartado_epoca": True, "epoch": ep, "meta": job.get("meta"), "seq": job.get("seq")}
            vis = self._vision(job)
            vis["epoch"] = ep
            return vis

    def _vision(self, job):
        raw, now, scripted = job["raw"], job["now"], job.get("scripted", False)
        tips_given = job.get("tips_given", scripted)
        m = job.get("mouse") or self.mouse
        t0 = job.get("t0") or time.perf_counter()
        frame_size = (int(raw.shape[1]), int(raw.shape[0]))
        self.frame_size = frame_size                                   # resolucion REAL de la camara (informe)
        if frame_size != (self.w, self.h):
            # la camara no entrega la resolucion de config.yaml: K, tracker y ArUco esperan w x h -> se reescala
            # (antes solo el fondo se reescalaba y el overlay quedaba desplazado/escalado respecto a las pinzas)
            self.size_warning = (f"Cámara {frame_size[0]}x{frame_size[1]} ≠ config {self.w}x{self.h}: "
                                 f"pon camera.width/height = {frame_size[0]}/{frame_size[1]} en config.yaml")
            if not getattr(self, "_size_warned", False):
                self._size_warned = True; print("[aviso]", self.size_warning)
            raw = cv2.resize(raw, (self.w, self.h), interpolation=cv2.INTER_AREA)
        else:
            self.size_warning = None
        self._vmark = t0; self._vstage("reescalado")
        R, tv = self.pose(raw)
        self._vstage("aruco_hoja")
        vis = {"raw": raw, "now": now, "R": R, "tv": tv, "pose_ar": bool(self.pose_ar), "tips_px": {}, "jaws": {}, "tracked": [], "areas": None,
               "collar": None, "closing": {}, "entry_px": {}, "meta": job.get("meta"), "seq": job.get("seq")}
        if self.tracker is not None and not tips_given:
            hu = self.h / 2
            self.tracker.shaft_ref = dict(self._shaft_ref)   # 1.3.49: direccion del vastago para la punta distal
            dets = self.tracker.update(raw, shared.data()["grasp"]["max_jaw_distance"] * hu, shared.data()["grasp"]["second_blob_min_ratio"])
            tips = self.tracker.tips(dets)
            self._vstage("color_hsv")
            # area de las DOS marcas (abierta) o del blob fusionado (cerrada): no salta al cerrar; None = posicion retenida
            vis["areas"] = {k: getattr(self.tracker, "area_total", {}).get(k) for k in tips}
            vis["jaw_blobs"] = {k: (getattr(self.tracker, "jaw_blobs", None) or {}).get(k) for k in tips}
            vis["jaw_mode"] = {k: (getattr(self.tracker, "jaw_mode", None) or {}).get(k) for k in tips}
            vis["collar"] = self._collar_reliable(self.collar_seen(raw), tips)
            self._vstage("collar")
            self._track_frames += 1
            for k, v in tips.items():
                self._track_hits[k] = self._track_hits.get(k, 0) + (v is not None)
            self._color_sanity()
            openings = {k: (None if tips.get(k) is None else self.tracker.opening_units(self.tracker.opening.get(k), hu)) for k in tips}
            self._openings = dict(openings)            # tecla c (calibracion de mordazas en 3D)
            if self.jcal is not None and self.jcal.active:
                self.jaw_cal_feed(now, openings, vis, tips, R, tv)  # 1.3.48: captura automatica por mano (cuenta atras ~1,5 s)
            held = self.tracker.held_hands() if hasattr(self.tracker, "held_hands") else None
            stale = self.tracker.stale_hands() if hasattr(self.tracker, "stale_hands") else None
            self._apertura_auto_tick(openings, tips)       # 1.3.55: umbral de apertura inalcanzable -> efectivo por mano
            self._jaw_auto_tick(openings, tips, now)       # 1.3.70: calibracion automatica de mordazas (la manual gana)
            self.grasp.update(openings, tips, [], None, now, held=held, stale=stale)
            self._jaw_stats(openings)
            self.tq.update(self.tracker, self.grasp, now, None if self.mode == "virtual" else getattr(self.reg, "n_seen", None))
            g = self.grasp
            for k, p in tips.items():
                if p is None and g.holding.get(k) and k in self._last_px:
                    p = self._last_px[k]               # oclusion breve con pinza cerrada: ultima posicion conocida
                if p is not None:
                    self._last_px[k] = p
                    vis["tips_px"][k] = p; vis["jaws"][k] = g.state.get(k); vis["tracked"].append(k)
                # estado de cierre de ESTE frame para la profundidad monocular (_tip_depth), copiado aqui
                vis["closing"][k] = g.state.get(k) == CLOSED or k in getattr(g, "_pending", {})
        if self.tracker is not None and not scripted:
            # eje del vastago: solo pinzas reales (la mano del raton, si el cursor esta activo, no cuenta)
            real = {k: v for k, v in vis["tips_px"].items() if not (k == m["hand"] and mouse_overlay_active(m))}
            vis["entry_px"] = self.shaft.update(raw, real)
            self._shaft_ref = {k: v for k, v in (vis["entry_px"] or {}).items() if v is not None}
            vis["real_hands"] = set(real)             # 1.3.36: pinzas reales de este frame (oclusor)
        self._vstage("eje_vastago")
        if job.get("record"):              # Sec H1: campos de frame_record de ESTE frame (no del tracker vivo de N+1)
            from endotrainer.core.recorder import frame_snapshot
            vis["record"] = frame_snapshot(self.tracker, self.grasp, None if self.mode == "virtual" else getattr(self.reg, "n_seen", None))
            vis["record_ms"] = {k: self.stage_ms[k][-1] for k in self._vnames if len(self.stage_ms.get(k, ()))}
        self._vnames = []
        return vis

    def _vstage(self, name):
        """Como _stage, con su propia marca (el hilo de vision no pisa la del hilo principal)."""
        now = time.perf_counter()
        if self._vmark is not None:
            self.stage_ms.setdefault(name, deque(maxlen=600)).append((now - self._vmark) * 1000)
            self._vnames.append(name)
        self._vmark = now

    # ---------------------------------------------- 1.5 (Sec H2): el hilo principal nunca se bloquea con vision_lock
    def try_vision_lock(self, what, timeout=None, pendiente=False):
        """acquire(timeout) de vision_lock. Si un job de vision lo retiene mas de VISION_LOCK_TIMEOUT_S, devuelve False,
        cuenta el salto en lock_skips[what] y deja un aviso breve en el HUD (el llamador omite ese paso).
        pendiente=True (teclas r/j): el paso NO se pierde, se aplica en el siguiente frame -> el aviso dice «pendiente».
        La linea de consola se limita: la primera vez de cada paso siempre y despues como maximo una por segundo POR PASO
        (1.3.39: antes un solo reloj para todos; el skip de otro paso en el mismo segundo no se veia)."""
        if self.vision_lock.acquire(timeout=VISION_LOCK_TIMEOUT_S if timeout is None else timeout):
            return True
        self.lock_skips[what] = self.lock_skips.get(what, 0) + 1
        estado = "pendiente" if pendiente else "omitido"
        now = time.perf_counter()
        self._notice = (f"VISION OCUPADA: {what} {estado}", now + 2.0)
        pt = getattr(self, "_lock_print_t", None)
        if not isinstance(pt, dict):
            pt = self._lock_print_t = {}
        last = pt.get(what)
        if last is None or now - last >= 1.0:
            pt[what] = now
            print(f"[aviso] vision_lock ocupado: {what} {estado}")
        return False

    def draw_notice(self, img):
        """Aviso breve (2 s) de un paso omitido por vision_lock ocupado. Devuelve img (copia solo si hay aviso)."""
        n = self._notice
        if n is None or time.perf_counter() > n[1]:
            self._notice = None
            return img
        img = img.copy()
        cv2.putText(img, n[0], (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        return img

    def frame_from_vision(self, vis, tips_px=None, jaws=None, cautery=None, tips_3d=None, t0=None):
        """Fisica + render + HUD del frame cuya vision es vis (hilo principal: GL y Taichi viven aqui)."""
        t0 = time.perf_counter() if t0 is None else t0
        raw, now, R, tv = vis["raw"], vis["now"], vis["R"], vis["tv"]
        self._pose_rt = (R, tv)               # 1.3.46: proyeccion de la capa del drill
        if self.t_start is None:
            self.t_start = now
        self._mark = time.perf_counter()
        scripted = bool(tips_px or tips_3d)
        tips_px = dict(tips_px or {}); jaws = dict(jaws or {}); cautery = dict(cautery or {})
        if vis["areas"] is not None:
            self._areas = vis["areas"]
        if vis.get("jaw_blobs") is not None:
            self._jaw_blobs = vis["jaw_blobs"]
        if vis.get("jaw_mode") is not None:
            self._jaw_mode = vis["jaw_mode"]
        if vis["collar"] is not None:
            self._collar = vis["collar"]
        self._closing = vis.get("closing") or {}
        self._vis_record = (vis["record"], vis.get("record_ms") or {}) if "record" in vis else None   # Sec H1
        self._entry_px = vis["entry_px"]
        if not tips_px:
            for k in vis["tracked"]:
                tips_px[k] = vis["tips_px"][k]; jaws[k] = vis["jaws"][k]
                cautery[k] = now < self.pedal_until and k == self.mouse["hand"]
        m = self.mouse
        if mouse_overlay_active(m):
            self._mouse_frames += 1
            mpx = (self.w - 1 - m["px"][0], m["px"][1]) if self.mirror else m["px"]
            tips_px[m["hand"]] = display_to_source(mpx, self.w, self.h, self.c["render"]["fisheye_k"])
            jaws[m["hand"]] = CLOSED if m["closed"] else OPEN
            cautery[m["hand"]] = m["cautery"] or now < self.pedal_until
        for k in [k for k in self._depth_frozen if k not in tips_px]:
            self._depth_frozen.pop(k)                  # mano perdida: no reutilizar una profundidad vieja
        if self.depth_snap is not None:
            for k in [k for k in self.depth_snap.st if k not in tips_px]:
                self.depth_snap.olvidar(k)             # 1.3.70: sin la mano, la histeresis vuelve a "libre"
        if self.tracker is not None and not scripted:
            self._real_hands = set(vis.get("real_hands") or ())   # pinzas REALES de este frame (oclusor); raton y guion: no
        else:
            self._real_hands = set()
        self._occ_pos = {}; self._occ_raw = {}
        tools = {}
        for hand, px in tips_px.items():
            o, d = pixel_ray(px, self.K, R, tv)
            g = self.tissue.grab.get(hand); surf_ = None
            ves_ = getattr(self.tissue, "vesicula", None)
            if g is None and ves_ is not None and ves_.tiene_agarre(hand) and "anchor" in ves_.grabs[hand] \
                    and str((ves_.p or {}).get("plano_agarre", False)).strip().lower() in ("1", "true", "on", "yes", "si", "sí"):
                g = ves_.grabs[hand]                   # 1.3.71 (OFF): agarrando la vesicula tambien se corta el rayo con el plano del agarre
            if tips_3d and hand in tips_3d:
                p = np.asarray(tips_3d[hand], float)
            elif g is not None and abs(d[2]) > 1e-6:
                # agarrando: el rayo se corta con el plano del agarre (evita realimentacion con el tejido levantado)
                s_ = (g["anchor"][2] - o[2]) / d[2]
                p = o + s_ * d if s_ > 0 else g["anchor"].copy()
            elif hasattr(self.tissue, "tool_from_ray"):
                p = self.tissue.tool_from_ray(hand, o, d)
            else:
                p = self.tissue.surface_point(o, d)
                if ves_ is not None and str((ves_.p or {}).get("snap", False)).strip().lower() in ("1", "true", "on", "yes", "si", "sí"):
                    pv_ = ves_.ray_hit(o, d)            # 1.3.71 (OFF): la pared vesicular delante de la grasa es la superficie del snap
                    if pv_ is not None and (p is None or float(np.dot(pv_ - o, d)) < float(np.dot(np.asarray(p, float) - o, d))):
                        p = pv_
                mouse_hand = hand == m["hand"] and mouse_overlay_active(m)
                if self.depth_cfg["enabled"] and not scripted and not mouse_hand:
                    z_ = self._tip_depth(hand); surf_ = p
                    if self.depth_snap is not None and surf_ is not None:
                        p, _ = self.depth_snap.punto(hand, o, d, z_, surf_, self.depth_cfg["snap_mm"] / 1000.0)
                    else:
                        p = depth_point(o, d, z_, surf_, self.depth_cfg["snap_mm"] / 1000.0)
                    q_ = occ_inside_point(o, d, z_, surf_, self.depth_cfg["snap_mm"] / 1000.0,
                                          self.renderer.occ_cfg["max_dentro_mm"] / 1000.0)
                    if q_ is not None:                 # punta estimada DENTRO del tejido: solo para el oclusor
                        self._occ_pos[hand] = q_
            if p is None:
                continue
            self.__dict__.setdefault("_occ_raw", {})[hand] = np.asarray(p, float).copy()   # 1.3.56: oclusor en el rayo de la punta REAL (sin alineacion ni elevacion)
            if surf_ is not None and getattr(self.tissue, "es_drill", False) and self.depth_cfg.get("xy_superficie_drills", True):
                # 1.3.56: drills (almohadilla plana): XY = donde el rayo de la punta toca la almohadilla (lo que se VE en la imagen) y
                # la profundidad monocular solo da la ALTURA. Antes un error de profundidad desplazaba la punta en XY a lo largo del
                # rayo (13 dic 2026: pinza derecha con altura mediana +39 mm -> XY desplazada 2-4 cm; fichas fuera de la diana).
                p = np.array([float(surf_[0]), float(surf_[1]), float(p[2])])
            if getattr(self, "align_models", None) and hand in self._real_hands and not scripted:
                p = self._align_xy(hand, p)          # 1.3.48: alineacion punta-hoja por mano (punta de interaccion invisible)
            if hand == m["hand"] and m["px"] is not None:
                p = p + np.array([0, 0, m["lift"]])
            tools[hand] = {"pos": p, "jaw": jaws.get(hand), "cautery": bool(cautery.get(hand))}
            if hand in self._real_hands and not scripted:
                cz_ = self._cierre_continuo(hand)     # 1.3.58: cierre 0..1 (clip, tijera y pelota se ven cerrarse con la mordaza)
                if cz_ is not None:
                    tools[hand]["cierre"] = cz_
            _pr = self.__dict__.get("_occ_raw", {}).get(hand)
            if _pr is not None:                   # 1.3.56: rayo de camara de la punta REAL (transferencia bimanual por cercania en la imagen)
                _dn = np.asarray(d, float); _dn = _dn / max(float(np.linalg.norm(_dn)), 1e-12)
                tools[hand]["rayo"] = (np.asarray(o, float), _dn, np.asarray(_pr, float))
        tools = self._instr_apply(tools, now)     # 1.3.51: rol de instrumento por mano + Freeze (sin cambiar la pinza fisica)
        self._tool_axes_drill(tools)              # 1.3.52: eje trocar -> punta por pinza (aguja curva / hilo virtual)
        self._stage("pinzas_y_puntas_3d")
        step_tools = tools
        _cl_ = (getattr(self.tissue, "cfg", None) or {}).get("clear")
        if isinstance(_cl_, dict) and _cl_.get("diseccion_roma") not in (None, False, "off", "false", "0", 0) and R is not None:
            # 1.3.69 (clear.diseccion_roma): eje de la pinza (punta -> entrada) para orientar la lente de la apertura; solo con la bandera
            step_tools = {h_: ({**t_, "axis": self._tool_geom(h_, t_["pos"], R, tv)[0]} if t_.get("pos") is not None and t_.get("axis") is None else t_)
                          for h_, t_ in step_tools.items()}
        if self.tracker is not None and not scripted and any(h not in tools for h in getattr(self.tissue, "grab", {})):
            # marcador perdido (tras el tope de oclusion): soltar, nunca pegado (solo para la fisica; no se dibuja)
            step_tools = {**tools, **{h: {"pos": None, "jaw": None, "cautery": False} for h in self.tissue.grab if h not in tools}}
        dt = 1.0 / 60.0
        from .timers import event_dt
        tdt = event_dt(self.timers, dt, now, self._t_frame_last); self._t_frame_last = now   # solo temporizadores
        if self.port:
            self._port_collide(tools, tdt, now)
        t_sim = now - self.t_start           # reloj de la sesion: el mismo para fisica (b['t0'], b['coag']) y render del sangrado
        self.tissue.step(dt, step_tools, t_sim)
        self._metricas_tick(t_sim, tools)     # 1.3.51: metricas uniformes + fx (colision, tension) + indicadores Seal/Cut
        solape = self.c["fisica_perf"]["solape_gpu"] == "on"
        if not solape:
            self._adapt()
        self._stage("tejido_paso")
        r0 = time.perf_counter()
        draw_tools = []
        ar_now = bool(vis.get("pose_ar", self.mode != "virtual"))
        # 1.3.48 -> 1.3.55: la pinza virtual se ocultaba segun render.pinza_virtual(_ar). 1.3.56: ELIMINADA del todo (no hay
        # malla de instrumento en AR ni en el laparoscopio virtual, ni para el cursor del raton). La punta rastreada sigue
        # siendo el punto de interaccion (agarre, contacto, corte) y el oclusor deja ver la pinza REAL.
        occ_en = bool(self.renderer.occ_cfg.get("enabled", True)); self.occ_stats["frames"] += 1; n_occ = 0
        for hand, tl in tools.items():
            pos = tl["pos"] + (np.array([0, 0, self.c["grasp"]["lift_m"]]) if hand in self.tissue.grab else 0)
            ax, L = self._tool_geom(hand, pos, R, tv)
            dt_ = {"pos": pos, "axis": ax, "len": L, "jaw": tl["jaw"], "cautery": tl["cautery"]}
            dt_["novis"] = True               # 1.3.56: pinza virtual ELIMINADA: ninguna mano (real, congelada, perdida, raton, guion) se dibuja
            if occ_en and ar_now and hand in self._real_hands:   # pinza real seguida (1.3.48: solo en AR): oclusor (pose perdida = sin oclusor, como 1.3.35)
                dt_["occ"] = True; dt_["occ_eje"] = self.axis_src.get(hand) == "imagen"; n_occ += 1
                st_ = self.occ_stats
                st_["por_mano"][hand] = st_["por_mano"].get(hand, 0) + 1
                if not dt_["occ_eje"]:
                    st_["sin_eje"][hand] = st_["sin_eje"].get(hand, 0) + 1
                _raw = self.__dict__.get("_occ_raw", {}).get(hand)
                if hand in self._occ_pos and hand not in self.tissue.grab:
                    st_["dentro_tejido"][hand] = st_["dentro_tejido"].get(hand, 0) + 1
                    if self.renderer.occ_cfg.get("profundidad", False):
                        dt_["occ_pos"] = self._occ_pos[hand]
                    elif _raw is not None:
                        dt_["occ_pos"] = _raw
                elif _raw is not None:
                    dt_["occ_pos"] = _raw     # 1.3.56: antes el oclusor iba en la punta ALINEADA (+ elevacion al agarrar) -> desfasado
            draw_tools.append(dt_)
        if n_occ:
            self.occ_stats["frames_con_oclusor"] += 1
        if n_occ and self.renderer.occ_cfg.get("aruco_2d"):
            self.renderer.occ_aruco_2d = self._aruco_2d_quads(t_sim)    # 1.3.71 (OFF)
        if self.gl_out is not None:   # 1.3.43 salida GPU (--display glfw): al FBO de presentacion, sin readback
            self.renderer.render_to_screen(raw, self.K, R, tv, t_sim, draw_tools, self.opacity, mirror=self.mirror,
                                           target_fbo=self.gl_out.begin())
            self.render_ms.append((time.perf_counter() - r0) * 1000)
            return self._gl_finish(raw, tools, solape, t0)
        out = self.renderer.render(raw, self.K, R, tv, t_sim, draw_tools, self.opacity)
        if self.mirror:   # espejo: practicar el lado contralateral (la anatomia del JSON es la pared DERECHA)
            out = np.ascontiguousarray(out[:, ::-1])
        if self.engine == "drill":            # 1.3.46: objetivos/fichas/vaso/linea del drill, debajo del HUD
            self.drill_draw(out, rgba=False)
        self.render_ms.append((time.perf_counter() - r0) * 1000)
        if solape:          # fisica-perf E: el render ya leyo posiciones (sync); _adapt ve el sim_ms de ESTE paso
            from .fisica_perf import sync_fisica
            sync_fisica(self.tissue); self._adapt()
        self._stage("render")
        for k_, v_ in self.renderer.last_timings.items():   # solo con --gl-timers (vacio si off)
            self.stage_ms.setdefault(k_, deque(maxlen=600)).append(v_)
        if self.try_vision_lock("HUD"):        # 1.5: el HUD lee tracker/grasp/registrador (los escribe vision_stage)
            try:
                self._hud(out, tools)
                if self.show_gl:
                    self.gl_panel(out)
                if self.debug and self.tracker is not None:
                    self.debug_overlay(out, raw)
                self.overlay_v1351(out, rgba=False)    # 1.3.51: fx_events + barra de instrumentos, encima (como en GLFW)
            finally:
                self.vision_lock.release()
        else:                                  # Sec H2: job de vision atascado -> sin HUD este frame, nunca bloquear
            cv2.putText(out, "HUD OMITIDO: VISION OCUPADA", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        self._stage("hud")
        self.frame_ms.append((time.perf_counter() - t0) * 1000)
        return out

    def _gl_finish(self, raw, tools, solape, t0):
        """1.3.43 (salida GPU): mismo final que frame_from_vision con OpenCV (sync de solape, timers, HUD), pero el HUD,
        el panel g y la depuracion se convierten en una capa RGBA (overlay_layer: las MISMAS funciones de dibujo) que se
        mezcla en la GPU dentro del FBO de presentacion. El FBO queda = out de OpenCV (captura s, grabacion, tarjeta)."""
        from .window_gl import overlay_layer
        if solape:
            from .fisica_perf import sync_fisica
            sync_fisica(self.tissue); self._adapt()
        self._stage("render")
        for k_, v_ in self.renderer.last_timings.items():
            self.stage_ms.setdefault(k_, deque(maxlen=600)).append(v_)
        # 1.3.45 (HUD lento en la LOQ: hud.medio 17.5 ms con salida GLFW vs 3.7 ms en perf_bench, que mide OpenCV):
        # antes CADA frame se dibujaba el HUD dos veces sobre lienzos de pantalla completa (overlay_layer), se
        # comparaba la capa entera con la anterior (np.array_equal de w*h*4 bytes) y, si cambiaba (el panel g
        # cambiaba siempre), se subia la textura entera. Ahora la capa se rehace SOLO si cambia su contenido (clave =
        # lineas, banner, nivel de alerta, paso, panel g refrescado 1 vez/s, tamano); si no, se reutiliza la textura.
        rgba, dirty = None, False
        if self.try_vision_lock("HUD"):
            try:
                n_hud = self.__dict__.get("_hud_n", 0)
                args = self._hud_args(tools)
                glp = self.gl_panel_lines() if self.show_gl else None
                dbg = bool(self.debug and self.tracker is not None)
                cal_ov = self.jaw_cal_overlay_data()      # 1.3.49: mira de los toques (cambia con la punta)
                key = (self.w, self.h, HUD._key(args[0]), args[1], None if not args[2] else int(args[2][0]), args[3],
                       self.hud.compact, self.hud.compact_head, self.hud.compact_keep, glp, self.hud.big, self.hud.big_center, cal_ov,
                       id(self.renderer), id(self.renderer.__dict__.get("hud_tex")))   # textura nueva -> subir
                prev = self.__dict__.get("_gl_hud_prev")
                if dbg or prev is None or prev[0] != key:    # depuracion d: miniaturas de camara, cambia cada frame

                    def draw(img):
                        self._hud_n = n_hud                # dos lienzos, un solo frame de HUD (refresco del texto de ms)
                        self.hud.draw(img, *args)
                        self.jaw_cal_overlay(img, cal_ov)
                        if self.show_gl:
                            self.gl_panel(img)
                        if dbg:
                            self.debug_overlay(img, raw)
                        return img
                    rgba, _ = overlay_layer(draw, self.w, self.h)
                    self._gl_hud_prev = (None if dbg else key, rgba); dirty = True
                    self.hud_capas = getattr(self, "hud_capas", 0) + 1
                else:
                    rgba = prev[1]
            finally:
                self.vision_lock.release()
        else:
            rgba, _ = overlay_layer(lambda img: cv2.putText(img, "HUD OMITIDO: VISION OCUPADA", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                                            0.55, (0, 0, 255), 2, cv2.LINE_AA), self.w, self.h)
            self._gl_hud_prev = None; dirty = True
        if self.engine == "drill":            # 1.3.46: capa del drill sobre la del HUD; se rehace solo si cambia algo visible
            dk = (self.tissue.drill.draw_key(), id(rgba), self.mirror)
            prev_d = self.__dict__.get("_gl_drill_prev")
            if dirty or prev_d is None or prev_d[0] != dk:
                comp = rgba.copy(); self.drill_draw(comp, rgba=True)
                self._gl_drill_prev = (dk, comp); dirty = True
            rgba = self._gl_drill_prev[1]
        vk = self.overlay_v1351_key()          # 1.3.51: fx_events + barra de instrumentos; se rehace solo si cambia
        if vk is not None:
            prev_v = self.__dict__.get("_gl_v1351_prev")
            if dirty or prev_v is None or prev_v[0] != (vk, id(rgba)):
                # mismas funciones de dibujo que la salida OpenCV (overlay_layer: lienzo negro + blanco -> RGBA
                # premultiplicado) y composicion 'over' premultiplicada sobre la capa HUD/drill -> paridad de pixeles
                top, any_ = overlay_layer(lambda img: self.overlay_v1351(img, rgba=False), self.w, self.h)
                if any_:                       # solo en el rectangulo con contenido (barra + efectos): barato por frame
                    x_, y_, w_, h_ = cv2.boundingRect(top[..., 3])
                    comp = rgba.copy(); t_ = top[y_:y_ + h_, x_:x_ + w_].astype(np.float32)
                    a_ = t_[..., 3:4] / 255.0
                    comp[y_:y_ + h_, x_:x_ + w_] = np.clip(t_ + (1.0 - a_) * rgba[y_:y_ + h_, x_:x_ + w_].astype(np.float32) + 0.5,
                                                           0, 255).astype(np.uint8)
                else:
                    comp = rgba
                self._gl_v1351_prev = ((vk, id(rgba)), comp); dirty = True
            rgba = self._gl_v1351_prev[1]
        self.renderer.blend_hud(rgba, dirty, self.gl_out.fbo)
        self.gl_frames = getattr(self, "gl_frames", 0) + 1
        self._stage("hud")
        self.frame_ms.append((time.perf_counter() - t0) * 1000)
        return GL_FRAME

    # ------------------------------------------------------------------ 1.3.51 (Bloque A)
    def _init_v1351(self, local_cfg):
        """Selector rapido de instrumento (instrumentos.py), metricas uniformes, cola fx_events y mapa de tension.
        Todo opcional y aditivo: los motores legacy ignoran 'role' y las metricas pesan 0 en sus puntuaciones."""
        from .fx_events import FxQueue
        from .instrumentos import InstrumentSelector
        from .metricas_uniformes import MetricasUniformes
        lc = local_cfg or {}
        self.instr = InstrumentSelector(lc.get("instrumentos") if isinstance(lc.get("instrumentos"), dict) else None)
        if str((self.c.get("clip") or {}).get("on", False)).strip().lower() in ("1", "true", "on", "yes", "si", "sí"):
            self.instr.habilitar_clip()              # 1.3.63 (Anat): rol clip (OFF por defecto)
        d = getattr(self.tissue, "drill", None)
        for h_, r_ in (getattr(d, "roles_sugeridos", None) or {}).items():
            self.instr.set_role(h_, r_)
        self.instr.cambios = 0
        mu = {**(self.c.get("metricas_uniformes") or {}), **(lc.get("metricas_uniformes") or {})}
        self.metricas = MetricasUniformes(self.procedure, mu, self.c.get("field_m"))
        self.fx = FxQueue()
        try:
            self.tissue.fx = self.fx               # Tissue3D: pinzado correcto / traccion excesiva -> fx
        except AttributeError:
            pass
        _rn = lc.get("render") if isinstance(lc.get("render"), dict) else {}
        self.renderer.tension_on = bool(_rn.get("mapa_tension", True))   # render.mapa_tension (true por defecto)
        self._last_tools = {}
        self._init_v1353(lc)

    # ------------------------------------------------------------------ 1.3.53 (Bloque C)
    def _init_v1353(self, lc):
        """Engrapadora lineal/vascular (rol 'engrapadora' del selector rapido) y modo de identificacion anatomica AR
        (tecla A). Aditivo: sin el rol engrapadora ni la tecla A nada cambia respecto a 1.3.52."""
        from .engrapadora import Engrapadora
        self.grapadora = Engrapadora(lc.get("engrapadora") if isinstance(lc.get("engrapadora"), dict) else None)
        self.anat = None
        self._anat_cfg = lc.get("anatomia_ar") if isinstance(lc.get("anatomia_ar"), dict) else None
        self._anat_topo = None
        self._pedal_now = False

    def toggle_anatomia(self):
        """Tecla A: activa/desactiva el modo de identificacion anatomica AR (preset segun el procedimiento)."""
        from .anatomia_ar import AnatomiaAR, preset_para
        if self.__dict__.get("anat") is not None and self.anat.activo:
            self.anat.activo = False
            return False
        if self.__dict__.get("anat") is None:
            T = self.tissue; d = getattr(T, "drill", None)
            z0 = float(getattr(d, "z0", 0.0)) if d is not None else 0.0
            sc = getattr(T, "scene", None)
            self.anat = AnatomiaAR(preset_para(self.procedure), self.c.get("field_m") or (0.1, 0.07), z0,
                                   getattr(sc, "structures", None) if d is None else None, cfg=self._anat_cfg)
            self._anat_mesh()
        self.anat.activo = True
        return True

    def _anat_mesh(self):
        """Malla real del tejido (superficie de los tets activos) si el motor la tiene; si no, relieve sintetico."""
        T = self.tissue
        if getattr(T, "drill", None) is not None or not hasattr(T, "surface") or not hasattr(T, "positions"):
            return False
        topo = getattr(T, "topo", None)
        if topo == self._anat_topo:
            return True
        try:
            self.anat.set_mesh(T.positions(), T.surface()); self._anat_topo = topo
            return True
        except Exception as e:  # noqa  (sin malla valida: se queda el relieve sintetico)
            print("[aviso] anatomia AR sin malla del tejido:", repr(e)); self._anat_topo = topo
            return False

    def _tick_v1353(self, t_sim, tools):
        """Engrapadora (objetivos = vasos del drill de energia) + anatomia AR + columnas nuevas de metricas."""
        from .engrapadora import aplicar_a_vasos, objetivos_de_drill
        T = self.tissue; d = getattr(T, "drill", None)
        g = self.__dict__.get("grapadora")
        if g is not None:
            fx = self.fx_queue()
            pedal = bool(self.__dict__.get("_pedal_now")) or any(tl.get("cautery") for tl in tools.values()
                                                                    if tl.get("role") == "engrapadora")
            gp_ = getattr(T, "grapado", None)                       # 1.3.64 F4 (grapado.on): engrapado sobre el tejido
            if gp_ is not None:
                from .engrapadora import objetivos_de_proc
                g.disparo_prematuro = True; g.dibujar_grapas = False
            objs = objetivos_de_drill(d) if d is not None else (objetivos_de_proc(T) if gp_ is not None else ())
            for kind, arg in g.update(t_sim, tools, objs, pedal=pedal, fxq=fx):
                if kind == "disparo" and d is not None and hasattr(getattr(d, "model", None), "vessels"):
                    aplicar_a_vasos(d.model, arg, t_sim); d.version += 1
                if gp_ is None:
                    continue
                if kind == "compresion":
                    tipo = "vascular" if g.banda is not None and g.banda[2] in ("dentro", "parcial") else "parenquima"
                    g.espera_s = gp_.espera(tipo); gp_.iniciar(g.banda[0], g.banda[1], t_sim, tipo)
                elif kind == "cancelado":
                    gp_.cancelar(t_sim)
                elif kind == "disparo":
                    gp_.disparar(t_sim, arg.cartucho)
                    vp_ = getattr(T, "vasos_proc", None)
                    if vp_ is not None:
                        aplicar_a_vasos(vp_.model, arg, t_sim); vp_.version += 1
            if gp_ is not None and g.estado in ("compresion", "lista") and gp_.banda is not None:
                gp_.comprimir(t_sim, g.compresion_s)
        a = self.__dict__.get("anat")
        if a is not None and a.activo:
            V = None
            if not a._sint and hasattr(T, "positions"):
                self._anat_mesh(); V = T.positions()
            a.update(t_sim, tools, V)
        m = self.__dict__.get("metricas")
        if m is not None:
            ex = {}
            if d is not None and hasattr(d, "metricas_extra"):
                ex.update(d.metricas_extra())
            if a is not None:
                ex.update(anatomia_aciertos=a.aciertos, anatomia_errores=a.errores)
            if g is not None:
                ex.update(grapados=g.disparos)
            vp_ = getattr(T, "vasos_proc", None)        # 1.3.62 F3: columnas de Phys (0 si el modo no las usa)
            if vp_ is not None:
                ex.update(sellados_bipolares=vp_.sellados, cortes_sangrantes_proc=int(vp_.model.cortes_sangrantes))
            gp2 = getattr(T, "grapado", None); ct_ = getattr(T, "contra", None)      # 1.3.64 F4: columnas de Phys
            if gp2 is not None:
                ex.update(grapado_espera_s=gp2.espera_media())
            if ct_ is not None and ct_.n_total:
                ex.update(contratraccion_pct=ct_.pct())
            ve_ = getattr(T, "vesicula", None)
            if ve_ is not None:                         # 1.3.67 F5: columna vesicula_perforaciones (0 con vesicula.on false)
                ex.update(vesicula_perforaciones=int(ve_.perforaciones))
            fl_ = getattr(T, "fluido", None)
            if fl_ is not None:
                ex.update(sangre_ml=round(fl_.emitido_ml, 2), sangrado_control_s=round(fl_.control_s(), 2),
                          succion_ml=round(fl_.succion_b_ml + fl_.succion_w_ml, 2))
            p1_ = getattr(T, "p1", None)
            if p1_ is not None:                         # 1.3.68: columnas P1 (solo con banderas; al final)
                ex.update(p1_.csv())
            m.extra.update(ex)

    def fx_queue(self):
        """Cola activa: la del drill nuevo si la tiene (sus efectos), si no la de la sesion."""
        d = getattr(self.tissue, "drill", None)
        q = getattr(d, "fxq", None)
        return q if q is not None else self.__dict__.get("fx")

    def _instr_apply(self, tools, now):
        ins = self.__dict__.get("instr")
        if ins is None:
            return tools
        out = ins.apply(tools, now)
        self._pedal_now = now < float(getattr(self, "pedal_until", -1.0))   # 1.3.53: pedal = disparo de la engrapadora
        if now < float(getattr(self, "pedal_until", -1.0)):
            # pedal (espacio) -> tambien la mano con rol de ENERGIA (bipolar/monopolar) del selector; solo se AÑADE
            # energia (la mano del raton sigue como antes): con los roles por defecto nada cambia respecto a 1.3.50
            suc = str((self.c.get("succion") or {}).get("on", False)).strip().lower() in ("1", "true", "on", "yes", "si", "sí")
            for t_ in out.values():
                if (t_.get("energia") or (suc and t_.get("role") == "succion")) and not t_.get("frozen"):
                    t_["cautery"] = True             # 1.3.62 F3: con succion.on el pedal tambien irriga con la canula
        self._last_tools = out
        return out

    def _cierre_continuo(self, hand):
        """1.3.58: cierre de la mordaza 0 (abierta calibrada) .. 1 (cerrada calibrada) desde la apertura medida este frame y los
        umbrales EFECTIVOS de la mano (calibracion + AperturaAuto): se invierte umbral = C + frac * (O - C) con
        calib_close_frac / calib_open_frac. None sin dato (una sola cinta, mano retenida): el drill usa ABIERTA/CERRADA."""
        g = self.__dict__.get("grasp"); op = (self.__dict__.get("_openings") or {}).get(hand)
        if g is None or op is None:
            return None
        try:
            c_, o_ = g.thresholds_eff(hand)
            cf = float(g.cfg.get("calib_close_frac", 0.35)); of = float(g.cfg.get("calib_open_frac", 0.65))
            span = (float(o_) - float(c_)) / max(of - cf, 1e-6)
            if span <= 1e-9:
                return None
            C = float(c_) - cf * span
            return float(np.clip((C + span - float(op)) / span, 0.0, 1.0))
        except (TypeError, ValueError, KeyError):
            return None

    def _tool_axes_drill(self, tools):
        """1.3.52: los drills de sutura (usa_eje_pinza) orientan la aguja con el eje de cada pinza: el mismo que se usa
        para dibujarla (_tool_geom: entrada en la imagen o, sin ella, el trocar)."""
        d = getattr(getattr(self, "tissue", None), "drill", None)
        if d is None or not getattr(d, "usa_eje_pinza", False):
            return tools
        rt = self.__dict__.get("_pose_rt") or (None, None)
        for h_, t_ in tools.items():
            if t_.get("pos") is not None and t_.get("axis") is None:
                ax_, _ = self._tool_geom(h_, t_["pos"], rt[0], rt[1])
                n_ = float(np.linalg.norm(ax_))
                if n_ > 1e-9:
                    t_["axis"] = np.asarray(ax_, float) / n_
        return tools

    def _metricas_tick(self, t_sim, tools):
        m = self.__dict__.get("metricas")
        if m is None:
            return
        T = self.tissue
        tension = bool(getattr(T, "tension_excesiva", False))
        d0 = getattr(T, "drill", None)
        if d0 is not None and getattr(d0, "tension_a_metricas", False):     # 1.3.52: hilo virtual estirado de mas
            tension = tension or bool(getattr(d0, "tension_excesiva", False))
        if d0 is not None and getattr(d0, "usa_hide_ui", False) and self.__dict__.get("instr") is not None:
            if d0.hide_ui != self.instr.hide_ui:                               # 1.3.52: Hide UI oculta micro-guia/flechas
                d0.hide_ui = self.instr.hide_ui; d0.version += 1
        st = getattr(T, "last_stretch", None)
        if st is not None and len(st):
            try:
                tension = tension or float(np.max(st)) > float(self.c["tear"]["warn_stretch"])
            except (KeyError, TypeError, ValueError):
                pass
        fx = self.fx_queue()
        for kind, arg in m.update(t_sim, tools, tension=tension):
            if fx is not None and kind == "colision":
                fx.collision(arg, t_sim)
        tick_ = getattr(self, "_tick_v1353", None)
        if tick_ is not None:
            tick_(t_sim, tools)        # 1.3.53: engrapadora + anatomia AR + columnas nuevas
        d = getattr(T, "drill", None)
        if d is not None and getattr(d, "usa_metricas_uniformes", False):
            d.penal_uniforme = m.penalizacion()
            if hasattr(d, "indicators") and self.__dict__.get("instr") is not None:
                self.instr.set_indicators(d.indicators())
        if fx is not None:
            fx.pump(t_sim)

    def overlay_v1351_key(self):
        ins = self.__dict__.get("instr"); fx = self.fx_queue()
        if ins is None and fx is None:
            return None
        t = float(getattr(self.tissue, "t", 0.0))
        g = self.__dict__.get("grapadora"); a = self.__dict__.get("anat")
        k = (None if fx is None else fx.draw_key(t), None if ins is None else ins.bar_key(self.w, self.h), self.mirror,
             None if g is None else g.draw_key(), None if a is None else a.draw_key(t))      # 1.3.53
        gp_ = getattr(self.tissue, "grapado", None); vl_ = getattr(self.tissue, "vloop", None)
        if gp_ is not None or vl_ is not None:                                           # 1.3.64 F4
            k = k + ((None if gp_ is None else gp_.draw_key(), None if vl_ is None else vl_.draw_key()),)
        return k

    def overlay_v1351(self, img, rgba=False):
        """Efectos fx_events (anillos/halos/chispas sobre el tejido) + barra de instrumentos (abajo a la derecha)."""
        try:
            fx = self.fx_queue()
            t_ = float(getattr(self.tissue, "t", 0.0))
            a_ = self.__dict__.get("anat"); g_ = self.__dict__.get("grapadora")
            if self.__dict__.get("_pose_rt") is not None:      # 1.3.53: parches anatomicos y grapas, bajo los efectos
                if a_ is not None and a_.activo:
                    a_.draw(img, self.drill_project, t_, rgba=rgba)
                if g_ is not None:
                    g_.draw(img, self.drill_project, rgba=rgba)
                gp_ = getattr(self.tissue, "grapado", None); vl_ = getattr(self.tissue, "vloop", None)
                if gp_ is not None:                    # 1.3.64 F4: linea de grapas anclada al tejido
                    gp_.draw(img, self.drill_project, rgba=rgba)
                if vl_ is not None:                    # 1.3.64 F4: vessel loop (silicona), no es un instrumento
                    vl_.draw(img, self.drill_project, rgba=rgba)
            if a_ is not None and a_.activo:
                a_.draw_hud(img, rgba=rgba)
            if g_ is not None:
                g_.draw_hud(img, rgba=rgba)
            if fx is not None and self.__dict__.get("_pose_rt") is not None:
                fx.draw(img, self.drill_project, t_, rgba=rgba)
            ins = self.__dict__.get("instr")
            if ins is not None and ins.frozen and self.__dict__.get("_pose_rt") is not None:
                ins.draw_freeze_markers(img, self.drill_project, rgba=rgba)   # 1.3.59: marca en el tejido sujeto (no es una pinza)
            if ins is not None:
                ins.draw_bar(img, rgba=rgba)
        except Exception as e:  # noqa  (la capa nunca debe tumbar la sesion)
            if not self.__dict__.get("_v1351_err"):
                print("[aviso] capa 1.3.51:", repr(e)); self._v1351_err = True

    def instrumentos_report(self):
        ins = self.__dict__.get("instr")
        if ins is None:
            return {}
        return {"roles": dict(ins.roles), "modo_energia": dict(ins.modo), "cambios": int(ins.cambios),
                "freeze_activo": sorted(ins.frozen), "ui_oculta": bool(ins.hide_ui),
                "freeze_soltados_por_reagarre": int(getattr(ins, "reagarres", 0))}

    def drill_project(self, P):
        """1.3.46: puntos del mundo (N,3) -> (pixeles de PANTALLA (N,2), pixeles por metro (N,)) con la misma camara
        (K, R, tv), la distorsion de la optica (inversa del postproceso, display_to_source) y el espejo que la imagen.
        None si algun punto queda detras de la camara."""
        rt = self.__dict__.get("_pose_rt")
        if rt is None or rt[0] is None:
            return None, None
        R, tv = rt
        P = np.asarray(P, float).reshape(-1, 3)
        C = P @ np.asarray(R, float).T + np.ravel(tv)[None]
        z = C[:, 2]
        if np.any(z <= 1e-4):
            return None, None
        K = self.K
        u = K[0, 0] * C[:, 0] / z + K[0, 2]; v = K[1, 1] * C[:, 1] / z + K[1, 2]
        k1 = float(self.c["render"]["fisheye_k"]); w, h = self.w, self.h; asp = w / h
        sx, sy = u / w * 2 - 1, 1 - v / h * 2                 # origen normalizado -> pantalla: punto fijo de display_to_source
        dx, dy = sx.copy(), sy.copy()
        for _ in range(6):
            f = 1 + k1 * (dx * dx + dy * dy / (asp * asp))
            dx, dy = sx / f, sy / f
        px = (dx + 1) / 2 * w; py = (1 - dy) / 2 * h
        if self.mirror:
            px = (w - 1) - px
        return np.stack([px, py], 1), K[0, 0] / z

    def drill_draw(self, img, rgba=False):
        """1.3.46: dibuja el drill (objetivos, fichas, vaso, linea de corte) sobre la imagen de salida (BGR) o sobre
        la capa RGBA premultiplicada de la salida GLFW."""
        d = getattr(self.tissue, "drill", None)
        if d is None or self.__dict__.get("_pose_rt") is None:
            return
        try:
            d.draw(img, self.drill_project, rgba=rgba)
        except Exception as e:  # noqa  (el dibujo del drill nunca debe tumbar la sesion)
            if not self.__dict__.get("_drill_draw_err"):
                print("[aviso] dibujo del drill:", repr(e)); self._drill_draw_err = True

    def _shafts(self, tools):
        """Ejes 3D por el puerto unico: instrumentos (trocar->punta) y optica (trocar->aim, scope_len)."""
        vs = self.c["virtual_scope"]; P = self.port; out = {}
        for hand, tl in tools.items():
            tro = np.asarray(vs["trocars_tools"].get(hand, P["center"]), float); out[hand] = (tro, np.asarray(tl["pos"], float))
        tro = np.asarray(vs["trocar"], float); d = np.asarray(vs["aim"], float) - tro; d /= np.linalg.norm(d)
        out["optica"] = (tro, tro + d * P["scope_len_m"])
        return out

    def _port_collide(self, tools, dt, now):
        """Colision de ejes en el puerto (choque de instrumentos / con la optica): se separa la punta de la mano
        derecha lo justo para que los ejes no se interpenetren; se cuentan choques y tiempo en conflicto."""
        P = self.port; r2 = 2 * P["shaft_r_m"]; hit = False
        for it in range(4):                       # iteraciones: al separar una punta cambia la geometria del eje
            sh = self._shafts(tools); names = list(sh.keys()); dmin = 1e9; hit_it = False
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    (p1, q1), (p2, q2) = sh[a], sh[b]
                    # se ignora el tramo dentro de la incision (los ejes comparten el puerto)
                    skip = P["radius_m"]
                    u1 = (q1 - p1) / max(np.linalg.norm(q1 - p1), 1e-9); u2 = (q2 - p2) / max(np.linalg.norm(q2 - p2), 1e-9)
                    d, c1, c2 = seg_seg_dist(p1 + u1 * skip, q1, p2 + u2 * skip, q2)
                    dmin = min(dmin, d)
                    if d < r2:
                        hit = hit_it = True
                        # determinista (docstring): se mueve la mano derecha; contra la optica, el instrumento
                        mov = "derecha" if {a, b} == {"izquierda", "derecha"} else (b if b in tools else (a if a in tools else None))
                        if mov is not None and mov != "optica":
                            sep = (c2 - c1) if mov == b else (c1 - c2); n = np.linalg.norm(sep)
                            sep = sep / n if n > 1e-9 else np.array([1.0, 0, 0])
                            pm, qm, cm = (p2, q2, c2) if mov == b else (p1, q1, c1)
                            lever = np.linalg.norm(qm - pm) / max(np.linalg.norm(cm - pm), 1e-3)   # pivote en el trocar
                            tools[mov]["pos"] = np.asarray(tools[mov]["pos"], float) + sep * (r2 - d + 2e-4) * min(lever, 4.0)
            if not hit_it:
                break
        self.port_min_mm = round(dmin * 1000, 1) if dmin < 1e8 else None
        if hit:
            self.port_conflict_s += dt
            if not self._port_in:
                self.port_hits += 1
                self.tissue.events.append({"t": round(now - (self.t_start or 0), 2), "tipo": "choque_instrumentos"})
                self.tissue.banner, self.tissue.banner_until = "CHOQUE DE INSTRUMENTOS EN EL PUERTO (cambia de plano)", self.tissue.t + 1.2
        if hit:
            self._port_last_hit = now
        # histeresis temporal: un roce que parpadea cuenta una vez; se re-arma tras PORT_REARM_S sin contacto
        self._port_in = hit or (self._port_in and now - self._port_last_hit < PORT_REARM_S)

    def _adapt(self):
        """Calidad adaptativa: baja/sube subpasos segun el presupuesto de simulacion (ms)."""
        ms = self.tissue.sim_ms[-1]; b = self.c["budget_sim_ms"]; T = self.tissue
        self._slow = self._slow + 1 if ms > b else 0
        self._fast = self._fast + 1 if ms < 0.6 * b else 0
        floor = adapt_floor(self.max_sub, self.c["min_substeps"], self.c.get("min_substeps_frac", ADAPT_MIN_FRAC))
        if self._slow >= 20 and T.substeps > floor:   # alta/ultra: no bajar a min_substeps (tets invertidos)
            T.substeps = max(floor, T.substeps - 2); self._slow = 0
        elif self._fast >= 120 and T.substeps < self.max_sub:
            T.substeps += 1; self._fast = 0

    def _node_hud_lines(self):
        """Optional wrapping for dense station sets; existing layouts stay unchanged."""
        entries = [f"{nd['name'].replace('Ganglio ', '')} {100 * self.tissue.node_exposure(i):.0f}%"
                   for i, nd in enumerate(self.c["nodes"])]
        width = max(1, int(self.c.get("hud_nodes_per_line", len(entries))))
        lab = self.c.get("hud_nodes_label", "Ganglios: ")      # G11: p. ej. "Referencias: " (colecistectomía)
        return [(lab if i == 0 else " " * len(lab)) + ", ".join(entries[i:i + width])
                for i in range(0, len(entries), width)]

    def dev_mode(self):
        """Telemetria de desarrollador visible: tecla d (depuracion) o config hud.dev."""
        return bool(getattr(self, "show_dev", False) or getattr(self, "debug", False))

    def _node_bars(self):
        """Chips de exposicion por ganglio (mismo umbral node_exposed_fraction que el informe; solo visual)."""
        nodes = self.c.get("nodes") or []
        if not nodes:
            return None
        thr = 100.0 * float(self.c.get("node_exposed_fraction", 0.6))
        chips = []
        for i, nd in enumerate(nodes):
            short = nd["name"].replace("Ganglio ", "").split(" (")[0]
            pct = 100.0 * self.tissue.node_exposure(i)
            chips.append((f"{short} {pct:.0f}%", pct, bar_state(pct, thr)))
        return ("bars", self.c.get("hud_nodes_label", "Ganglios: ").strip(), chips)

    def _hud(self, out, tools):
        self.hud.draw(out, *self._hud_args(tools))
        self.jaw_cal_overlay(out, self.jaw_cal_overlay_data())

    def _src_to_screen(self, uv):
        """Pixeles de la CAMARA (N, 2) -> pixeles de PANTALLA (distorsion de la optica + espejo), como drill_project."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        k1 = float(self.c["render"]["fisheye_k"]); w, h = self.w, self.h; asp = w / h
        sx, sy = uv[:, 0] / w * 2 - 1, 1 - uv[:, 1] / h * 2
        dx, dy = sx.copy(), sy.copy()
        for _ in range(6):
            f = 1 + k1 * (dx * dx + dy * dy / (asp * asp))
            dx, dy = sx / f, sy / f
        px = (dx + 1) / 2 * w; py = (1 - dy) / 2 * h
        if self.mirror:
            px = (w - 1) - px
        return np.stack([px, py], 1)

    def jaw_cal_overlay_data(self):
        """1.3.49: mira del marcador pedido (proyectado con la pose CONGELADA) y punta detectada de la mano, en pantalla,
        durante los toques. Tupla hashable (clave de la capa GPU) o None."""
        if not self.cal_touch_phase():
            return None
        jc = self.jcal; hand, phase = jc.step
        j = int(str(phase)[5:])
        if j >= len(jc.targets):
            return None
        fp = getattr(self, "cal_pose", None)
        rt = fp.pose() if (fp is not None and fp.pose() is not None) else self.__dict__.get("_pose_rt")
        if rt is None or rt[0] is None:
            return None
        R, tv = np.asarray(rt[0], float), np.ravel(np.asarray(rt[1], float))
        txy = jc.targets[j][1]; K = self.K
        P = np.array([[txy[0], txy[1], 0.0], [txy[0] + 0.0125, txy[1], 0.0]])   # centro y radio (~12,5 mm)
        C = P @ R.T + tv[None]
        if np.any(C[:, 2] <= 1e-4):
            return None
        # 1.3.50 (Phys): con la distorsion de la camara (self.dist) para empatar con reproj_error; dist None/0 = pinhole de antes
        dist = getattr(self, "dist", None)
        uv = cv2.projectPoints(P.reshape(-1, 1, 3), cv2.Rodrigues(R)[0], tv.reshape(3, 1), np.asarray(K, float),
                               None if dist is None else np.asarray(dist, float))[0].reshape(-1, 2)
        sc = self._src_to_screen(uv)
        c = (int(round(sc[0, 0])), int(round(sc[0, 1]))); rad = max(6, int(round(float(np.hypot(*(sc[1] - sc[0]))))))
        tp = (self._cal_tip_px or {}).get(hand)
        tip = None
        if tp is not None:
            q = self._src_to_screen([tp])[0]; tip = (int(round(q[0])), int(round(q[1])))
        frozen = bool(fp is not None and fp.frozen)
        return (c, rad, tip, frozen, bool(fp is not None and fp.moved and not fp.frozen))

    @staticmethod
    def jaw_cal_overlay(img, data):
        """Dibuja la mira (verde = pose congelada; naranja = en vivo; roja = hoja movida) y la punta (+ linea de offset)."""
        if not data:
            return img
        c, rad, tip, frozen, moved = data
        col = (0, 0, 255) if moved else ((80, 220, 80) if frozen else (0, 170, 255))
        cv2.circle(img, c, rad, col, 2, cv2.LINE_AA)
        cv2.line(img, (c[0] - rad - 8, c[1]), (c[0] + rad + 8, c[1]), col, 1, cv2.LINE_AA)
        cv2.line(img, (c[0], c[1] - rad - 8), (c[0], c[1] + rad + 8), col, 1, cv2.LINE_AA)
        if tip is not None:
            cv2.line(img, c, tip, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(img, tip, 7, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, tip, 5, (255, 60, 255), -1, cv2.LINE_AA)
        return img

    def _score_vivo(self):
        """1.3.45: puntuacion orientativa en vivo (la misma de la tarjeta final, scoring.summarize) recalculada UNA vez
        por segundo de sesion (cache por int(t)): el HUD no cambia mas de una vez por segundo por ella."""
        T = self.tissue; k = int(getattr(T, "t", 0.0))
        if getattr(T, "es_drill", False):     # 1.3.46: el drill muestra su propia puntuacion (no la de diseccion)
            return None
        c = self.__dict__.get("_score_c")
        if c is not None and c[0] == k:
            return c[1]
        v = None
        try:
            from .scoring import summarize
            rep = {"procedimiento": self.procedure, "titulo": self.title, "duracion_s": float(getattr(T, "t", 0.0)),
                   report_key(self.procedure): T.report()}
            sm = summarize(rep)
            v = {"puntuacion": sm.get("puntuacion"), "seguridad": sm.get("seguridad"),
                 "alertas_criticas": sm.get("alertas_criticas") or 0}
        except Exception:
            v = None
        self._score_c = (k, v)
        return v

    def _hud_args(self, tools):
        """1.3.45: contenido del HUD (lineas, banner, alerta, paso) SIN dibujar: la salida GPU lo usa como clave de su
        cache de capa (solo redibuja cuando cambia el texto)."""
        T = self.tissue
        if getattr(T, "es_drill", False):     # 1.3.46: mensajes de acierto en verde; los errores siguen en rojo
            self.hud.banner_col = (40, 120, 40) if (T.banner and not T.drill.msg_err) else None
        worst = None
        for hand, (lvl, name, dist) in T.alert_levels.items():
            if lvl and (worst is None or lvl > worst[0]):
                worst = (lvl, name, dist)
        sd = self.c.get("side", "derecha")
        side = (sd.upper() + " (espejo)") if self.mirror else sd.upper()
        dev = self.dev_mode()
        # Linea de titulo (entrenamiento): nivel + procedimiento + lado + paso i/n
        step_txt = f" · Paso {self.hint_i + 1}/{len(self.hints)}" if self.hints else ""
        lines = [f"{getattr(self, 'level_hud', '')}{self.title} · lado {side}{step_txt}"]
        # 1.3.45: cronometro de sesion (mismo reloj que duracion_s del informe: tissue.t) y puntaje orientativo
        tiempo = fmt_tiempo(round(float(getattr(T, "t", 0.0)), 1)); sv = self._score_vivo()   # = duracion_s redondeado
        sc_txt = "" if not sv or sv.get("puntuacion") in (None, "") else f" · puntaje {sv['puntuacion']}"
        crit = int((sv or {}).get("alertas_criticas") or 0)
        t_line = (f"Tiempo {tiempo}" + ("" if not sc_txt else f" · puntaje orientativo {sv['puntuacion']}/100 (seguridad {sv['seguridad']})")
                  + (f" · alertas críticas {crit}" if crit else ""))
        self.hud.compact_head = (f"{getattr(self, 'level_hud', '')}{self.title.split(' · ')[0]}{step_txt} · {tiempo}{sc_txt}"
                                 + (f" · críticas {crit}" if crit else ""))
        dev_lines = []; pelvis_lines = []
        if dev:
            dev_lines.append(f"Endotrainer 3D v{__version__}  ·  {self.active.upper()}  ·  {T.scene.preset} {T.scene.n_tets} tets  ·  {T.substeps} subpasos")
            dev_lines.append(f"Pose: {self.last_pose_src}")
            _cc = getattr(T, "ctx_contacto", None)
            if _cc is not None:
                _ms = _cc.ms[-120:] or [0.0]
                dev_lines.append(f"Contexto ON · {T.contexto.n_tris} tris · contacto {float(np.median(_ms)):.3f} ms · suprimidos {_cc.suprimidos}")
        if hasattr(T, "hud_lines"):
            lines += T.hud_lines()
            cut = float((getattr(T, "a", None) or {}).get("cheese_N") or 0)
            if cut > 0:
                fr = float(getattr(T, "tension", 0.0)) / cut
                lines.insert(2, ("bars", "", [(f"Tensión {T.tension:.2f}/{cut:.1f} N (APROXIMADO)", 100 * min(1.0, fr), tension_state(fr))]))
        else:
            gp = float(T.cleared_pct())
            pelvis_lines = [("bars", "", [(f"Grasa retirada {gp:.0f}%", gp, bar_state(gp, 90))]),
                            f"agarres {T.grasps}  ·  desgarros {T.tears}  ·  energía {T.cautery_s:.1f}s"]
            nb = self._node_bars()
            if nb:
                pelvis_lines.append(nb)
            lines += pelvis_lines
        if dev:   # 1.3.34 (perf 1.4): el texto de ms se rehace cada HUD_MS_EVERY frames (mismo dato, menos cadenas nuevas)
            n_ = self.__dict__.get("_hud_n", 0); self._hud_n = n_ + 1
            if n_ % HUD_MS_EVERY == 0 or self.__dict__.get("_hud_ms_txt") is None:
                self._hud_ms_txt = f"sim {np.mean(T.sim_ms[-30:]):.1f} ms  ·  render {np.mean(self.render_ms[-30:] or [0]):.1f} ms"
            dev_lines.append(self._hud_ms_txt)
        hemi = getattr(T, "hemi_status", lambda: None)()
        if hemi:
            tot = max(1, int(hemi["total"])); pd = 100.0 * hemi["pediculos"] / tot; mob = float(hemi["movilizacion_pct"])
            chips = ([(f"Pedículos {hemi['pediculos']}/{hemi['total']}", pd, bar_state(pd, 100))] if hemi["total"] else []) \
                + [(f"Movilización {mob:.0f}%", mob, bar_state(mob, 90))]
            lines.insert(1, f"Fase: {hemi['fase']} (APROXIMADO)")
            lines.insert(2, ("bars", "", chips))
            if hemi.get("cvs"):                 # G5: estado de la compuerta CVS en el HUD
                cv = hemi["cvs"]
                if cv["lograda"]:
                    lines.insert(3, "CVS: LOGRADA · ya puedes ligar cístico y A. cística")
                else:
                    mp = float(cv["min_pct"])
                    lines.insert(3, ("bars", "CVS:", [(f"{k} {v:.0f}%", v, bar_state(v, mp)) for k, v in (hemi.get("zonas_hud") or cv["zonas"]).items()]))
                    lines.insert(4, f"CVS: cada zona ≥{mp:.0f}% · NO LIGAR todavía" + (f" · bloqueos {cv['bloqueos']}" if cv["bloqueos"] else ""))
            elif hemi.get("zonas_hud"):         # G6 sin compuerta
                lines.insert(3, ("bars", "Zonas:", [(f"{k} {v:.0f}%", v, bar_state(v, 90)) for k, v in hemi["zonas_hud"].items()]))
            if hemi.get("siguiente") and (hemi["completo"] or self.hint_i == len(self.hints) - 1):
                lines.append("Siguiente: " + hemi["siguiente"]["mode"] + " (menú " + hemi["siguiente"]["menu"] + ")")
        ex = getattr(T, "excision_report", lambda: None)()
        if ex:   # TAMIS: sin lineas de pelvis (grasa/ganglios)
            lines = [lines[0], f"agarres {T.grasps}  ·  desgarros {T.tears}  ·  energía {T.cautery_s:.1f}s",
                     ("bars", "Escisión:", [(f"anillo {ex['anillo_marcado_pct']:.0f}%", ex["anillo_marcado_pct"], bar_state(ex["anillo_marcado_pct"], 100)),
                                            (f"espesor completo {ex['espesor_completo_pct']:.0f}%", ex["espesor_completo_pct"], bar_state(ex["espesor_completo_pct"], 100))]),
                     "Margen mín " + ("-" if ex["margen_lateral_min_mm"] is None else f"{ex['margen_lateral_min_mm']:.0f} mm") + f" · avisos {ex['avisos_margen']}"] \
                + [l for l in lines[1:] if not any(l is d for d in pelvis_lines)]
        if self.port:
            lines.append(f"Puerto único: choques {self.port_hits} · conflicto {self.port_conflict_s:.1f} s · separación mín ejes {'-' if self.port_min_mm is None else self.port_min_mm} mm")
        for hand, tl in tools.items():
            rp = getattr(self.tracker, "roll", {}).get(hand) if self.tracker is not None else None   # proxy visual (flag roll_proxy)
            held_ = bool((getattr(self.tracker, "jaw_held", None) or {}).get(hand)) if self.tracker is not None else False
            lines.append(f"{hand}: {tl['jaw'] or '?'}{' + ENERGÍA' if tl['cautery'] else ''}" + (" · AGARRANDO" if hand in T.grab else "")
                         + (" · apertura retenida (falta 1 cinta)" if held_ else "")
                         + ("" if (rp is None or not dev) else f" · giro≈{rp:.0f}°")
                         + (self._axis_hud(hand) if dev else "")
                         + (self._collar_hud(hand) if dev else ""))
        if worst and not hasattr(T, "hud_lines"):
            lines.append(f"{'PELIGRO' if worst[0] == 2 else 'Cerca'}: {worst[1]} a {worst[2] * 1000:.1f} mm")
        if getattr(self, "size_warning", None):
            lines.append("AVISO: " + self.size_warning)
        self.hud.big = self.jaw_cal_big() if getattr(self, "jaw_cal", None) is not None else None
        self.hud.big_center = bool(self.hud.big) and self.cal_touch_phase()       # 1.3.49
        # (1.3.48: la calibracion en curso se dice en el cartel grande de HUD.draw, no se repite en el panel)
        if getattr(self, "jaw_cal_msg", None):
            if time.perf_counter() > getattr(self, "_jaw_msg_until", 0.0):
                self.jaw_cal_msg = None
            else:
                lines.insert(1, self.jaw_cal_msg)
        if (self.tracker is not None and getattr(self, "jaw_cal", None) is None and not getattr(self, "jaw_cal_msg", None)
                and hasattr(self, "jaw_calibrated") and not self.jaw_calibrated()):
            if self.t_start is not None and getattr(T, "t", 0.0) < 30.0:
                lines.insert(1, "Mordazas SIN CALIBRAR: presiona C (guiada, una mano a la vez; 1 = solo IZQ, 2 = solo DER) para que ABIERTA/CERRADA no se inviertan")
            else:
                lines.append("C = calibrar mordazas (sin calibrar)")
        if self.mode != "virtual" and getattr(self.reg, "warning", None):
            lines.append("AVISO: " + self.reg.warning)
        mh = self.mode_hud()
        if mh:
            lines.insert(1, mh)
        for w_ in getattr(self, "color_warnings", []):
            lines.append("AVISO: " + w_)
        for w_ in getattr(self, "color_live_warn", {}).values():
            if w_:
                lines.append("AVISO: " + w_)
        _cam_av = getattr(getattr(self, "cam", None), "aviso_formato", None)
        if isinstance(_cam_av, str) and _cam_av:   # 1.3.44: la camara siguio lenta tras los reintentos de formato
            lines.append("AVISO: " + _cam_av)
        if self.c.get("aviso_hud"):                # aviso fijo sin malla 3D (TAMIS: pared anterior fuera del campo, R11.4)
            lines.append(self.c["aviso_hud"])
        if not self.mouse.get("enabled", True):
            if dev:
                lines.append("Cursor: off (u)")
        elif self.tracker is not None:
            lines.append(f"AVISO: el RATÓN controla la pinza {self.mouse['hand'].upper()} (no la cámara) · u = apagar")
        if dev_lines:
            lines += ["— diagnóstico —"] + dev_lines
        if self.show_help and not self.debug:
            if getattr(T, "es_drill", False):
                lines.append("Ratón (cursor on): mantener clic izq. = pinza CERRADA (soltar = abrir) · der. energía · rueda levantar · r repetir")
                if hasattr(getattr(T, "drill", None), "handle_key"):
                    lines.append("Sutura: N = Reset Needle (o botón) · l/L = pronar/supinar la aguja · H = ocultar guía")
            elif hasattr(T, "hud_lines"):
                lines.append("Porta (izq.): mantener clic = clavar · soltar = sacar · t = pinza dcha. · k nudo 2-1-1 · K lazo")
            else:
                lines.append("Ratón (cursor on): izq. cerrar · der. energía · rueda tracción · espacio pedal")
            lines.append("A anatomía AR (D preset) · engrapadora: rol en la barra (i/I), G cartucho 35/60 mm, M práctica/realista")
            lines += ["n/b paso · h ayuda · d diagnóstico · q salir y resumen",
                      "u cursor · v AR/virtual · [ ] óptica · , . horizonte · +/- avance",
                      "o opacidad · m espejo · r reiniciar · j informe · s captura",
                      "x pinza real delante (oclusión) · c calibrar mordazas (guiada, una mano a la vez; 1/2 = solo IZQ/DER)"]
        elif not self.debug:
            lines.append("h = ayuda")
        hint = f"Paso {self.hint_i + 1}/{len(self.hints)}: {self.hints[self.hint_i]}   (n = siguiente · b = anterior)" if self.hints else None
        lines.insert(1, t_line)                    # al final: no desplaza las inserciones por indice de arriba
        # 1.3.45: compacto salvo detalle (h), depuracion (d) o calibracion de mordazas en curso
        self.hud.compact = not (self.show_help or dev or getattr(self, "jaw_cal", None) is not None
                                or getattr(self, "jaw_cal_msg", None))
        self.hud.compact_keep = tuple(x for x in (self.c.get("aviso_hud"),) if x)
        ins = self.__dict__.get("instr")
        fz_txt = ins.freeze_hud() if (ins is not None and hasattr(ins, "freeze_hud")) else None
        if ins is not None and ins.hide_ui and not self.debug and getattr(self, "jaw_cal", None) is None:
            # 1.3.51 Hide UI (tecla H / boton): solo el cronometro; banner y alertas de seguridad se mantienen
            # 1.3.59: los mensajes de ACIERTO del drill (verdes) tambien se ocultan; los errores y avisos de seguridad no
            bn = T.banner
            if getattr(T, "es_drill", False) and bn and not getattr(T.drill, "msg_err", False):
                bn = None
            fz_c = "" if not ins.frozen else " · FREEZE " + "+".join("IZQ" if h == "izquierda" else "DER" for h in ("izquierda", "derecha") if h in ins.frozen)
            self.hud.compact = True; self.hud.compact_head = f"{tiempo} · UI oculta (H){fz_c}"
            return [f"Tiempo {tiempo} · UI oculta (H = mostrar){fz_c}"], bn, worst, None
        if fz_txt:
            lines.insert(1, fz_txt)                # 1.3.59: que mano esta congelada (Freeze)
            self.hud.compact_keep = tuple(self.hud.compact_keep) + (fz_txt,)   # se rehace en cada frame
        return lines, T.banner, worst, hint

    GL_PANEL_REFRESH_S = 1.0     # 1.3.45: el texto del panel g (medias de 120 frames) se recalcula 1 vez por segundo

    def gl_panel_lines(self):
        """Lineas del panel g cacheadas GL_PANEL_REFRESH_S: antes cambiaban en CADA frame (medias moviles), lo que
        obligaba a la salida GPU a rehacer toda la capa del HUD por frame (hud.medio 17.5 ms en la LOQ)."""
        now = time.perf_counter(); c = self.__dict__.get("_glp_c")
        if c is not None and now - c[0] < self.GL_PANEL_REFRESH_S:
            return c[1], c[2]
        from .render_d import panel_lines
        r = self.renderer
        lines, ok = panel_lines(r.timers, r.preset, r.tier, r.info, r.rd, getattr(self, "gl_aviso", None))
        lines = tuple(shared_ascii(l) for l in lines)
        self._glp_c = (now, lines, ok)
        return lines, ok

    def gl_panel(self, out):
        """Tecla g (opcion D, F0): media y p95 de cada pasada GL y etapa CPU del render (ultimos 120 frames).
        1.3.45: mas compacto (letra escalada a la resolucion, ancho ajustado al texto) y texto refrescado 1 vez/s."""
        lines, ok = self.gl_panel_lines()
        h, w = out.shape[:2]; k = h / 720.0
        fs = 0.36 * k; lh = max(11, int(round(14 * k)))
        key = (lines, h, w); c = self.__dict__.get("_glp_w")
        if c is None or c[0] != key:
            tw = max([cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] for l in lines] or [100])
            c = self._glp_w = (key, min(w, tw + 12))
        pw = c[1]; ph = lh * len(lines) + 6
        y0 = max(0, h - ph - int(round(40 * k)))
        roi = out[y0:y0 + ph, w - pw:w]; roi[:] = cv2.convertScaleAbs(roi, alpha=0.35)
        col = (255, 255, 255) if ok is None else ((80, 220, 80) if ok else (60, 60, 255))
        for i, l in enumerate(lines):
            cv2.putText(out, l, (w - pw + 6, y0 + lh - 2 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        col if i == len(lines) - 1 else (240, 240, 240), 1, cv2.LINE_AA)
        return out

    def debug_lines(self):
        """Texto del panel d por mano: rango HSV, blobs (area px), mascara %, apertura vs umbrales y estado."""
        tr, g = self.tracker, self.grasp; out = []
        for k, r in tr.markers.items():
            bl = tr.blobs.get(k) or []
            op = g.opening.get(k) if g is not None else None
            lo, hi = g.thresholds(k) if g is not None else (None, None)
            out.append(f"{k}: H {r['lower'][0]}-{r['upper'][0]} S≥{r['lower'][1]} V≥{r['lower'][2]} · máscara {100 * tr.mask_frac.get(k, 0):.1f}% · "
                       f"blobs {len(bl)}: " + (", ".join(f"{a:.0f}" for a, _, _ in bl) or "-") + " px")
            nb, why, md = (getattr(tr, "jaw_blobs", {}) or {}).get(k), (getattr(tr, "pair_reason", {}) or {}).get(k), (getattr(tr, "jaw_mode", {}) or {}).get(k)
            jt = ""
            if nb is not None:                     # 1.3.24: cintas vistas y como se interpreto el blob unico
                jt = {"dos": "2 cintas", "fusion": "1 blob = cintas juntas (cerrada)", "retenida": "1 cinta · apertura retenida",
                      "agotada": "1 cinta · retención agotada (apertura 0)", "sin_referencia": "1 blob · sin referencia abierta",
                      "lejos": "2 cintas muy separadas (pinza muy abierta; jaw_robust)"}.get(md, f"{nb} blob(s)")
                jt = " · mordazas: " + jt + ("" if nb == 2 or not why else f" ({why})")
            out.append(f"   apertura {'-' if op is None else f'{op:.3f}'} (cierra < {lo:.3f} · abre > {hi:.3f}) · "
                       f"{(g.state.get(k) if g is not None else None) or 'sin pinza'}"
                       + (" · retenida" if tr.lost.get(k) else "") + jt)
        return out

    def debug_overlay(self, out, raw):
        """Panel d (para capturar con s y enviar): miniatura con la mascara de cada color, cajas de los 3 blobs mayores
        con su area y el texto de debug_lines(). En coordenadas de la camara (sin distorsion ni espejo de la vista)."""
        from endotrainer.core.drawing import bgr
        h, w = out.shape[:2]; tw = max(160, w // 4); s = tw / raw.shape[1]; th = int(raw.shape[0] * s)
        thumb = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV); tint = thumb.copy()
        for k, r in self.tracker.markers.items():
            col = bgr(r.get("color", "mano_der"))
            m = cv2.inRange(hsv, np.array(r["lower"]), np.array(r["upper"])) > 0
            tint[m] = col
            for a, c, (x, y, bw, bh) in self.tracker.blobs.get(k) or []:
                p0 = (int(x * s), int(y * s)); p1 = (int((x + bw) * s), int((y + bh) * s))
                cv2.rectangle(tint, p0, p1, (255, 255, 255), 1)
                cv2.putText(tint, f"{a:.0f}", (p0[0], max(10, p0[1] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        x0, y0 = w - tw - 8, 8
        out[y0:y0 + th, x0:x0 + tw] = cv2.addWeighted(tint, 0.7, thumb, 0.3, 0)
        cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + tw, y0 + th), (255, 255, 255), 1)
        lines = ["DEPURACIÓN (d) · colores detectados en la cámara · s = captura"] + self.debug_lines()
        lh = 20; ph = lh * len(lines) + 8; py0 = y0 + th + 6           # bajo la miniatura (la ayuda h se oculta con d)
        tw_ = 600 if self.hud.font is None else max(self.hud._mask(l, 16).shape[1] for l in lines) + 12
        px0 = max(0, w - tw_ - 8)
        if py0 + ph < h:
            roi = out[py0:py0 + ph, px0:w]; roi[:] = cv2.convertScaleAbs(roi, alpha=0.35)
            for i, l in enumerate(lines):
                if self.hud.font is None:
                    cv2.putText(out, shared_ascii(l), (px0 + 6, py0 + 16 + i * lh), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                else:
                    self.hud._text(out, l, px0 + 6, py0 + 4 + i * lh, 16, (255, 255, 255))
        return out

    def step_hint(self, d):
        if self.hints:
            self.hint_i = int(np.clip(self.hint_i + d, 0, len(self.hints) - 1))

    def close(self):
        """Libera el renderer (texturas, FBOs y contexto GL propio). Idempotente. No usar el renderer despues."""
        r = getattr(self, "renderer", None)
        if r is not None and hasattr(r, "release"):
            r.release()

    def report(self):
        fm = np.array(self.frame_ms[-600:] or [0]); rm = np.array(self.render_ms[-600:] or [0])
        return {"version": __version__, "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "backend": self.active, "backend_descartados": dict(backend.ERRORS),
                "gl": self.renderer.info, "registro": self.last_pose_src, "frame_ms_medio": round(float(fm.mean()), 2),
                "frame_ms_p95": round(float(np.percentile(fm, 95)), 2), "render_ms_medio": round(float(rm.mean()), 2),
                "procedimiento": self.procedure,
                "duracion_s": round(float(getattr(self.tissue, "t", 0.0)), 1),
                "titulo": self.title,
                "informes_fallidos": getattr(self, "informes_fallidos", 0),    # 1.3.39: save_report que fallo (r/j) en esta sesion
                **({"puerto": {"choques": self.port_hits, "conflicto_s": round(self.port_conflict_s, 2)}} if self.port else {}),
                report_key(self.procedure): self.tissue.report(), "tracking": self.tracking_report(),
                **({"render_d": self.renderer.render_d_report()} if getattr(self.renderer, "rd_on", False) else {}),
                **({"aviso_gpu": self.gl_aviso} if getattr(self, "gl_aviso", None) else {}),     # Optimus: GL fuera de la NVIDIA
                **({"contexto": self.contexto_report()} if getattr(self, "contexto_on", False) else {}),   # 1.3.44
                **({"metricas_uniformes": self.metricas.report(), "instrumentos": self.instrumentos_report()}
                   if self.__dict__.get("metricas") is not None else {}),                                  # 1.3.51
                **({"engrapadora": self.grapadora.report()}
                   if self.__dict__.get("grapadora") is not None and self.grapadora.disparos else {}),      # 1.3.53
                **({"anatomia_ar": self.anat.report()} if self.__dict__.get("anat") is not None else {}),
                "_nota": "Métricas de entrenamiento APROXIMADAS; no validadas clínicamente."}

    def contexto_report(self):
        """1.3.44: escena de contexto (organos, triangulos, build_ms, halo, optica virtual propia, caja)."""
        T = self.tissue; cx = getattr(T, "contexto", None)
        out = {"activo": True, "halo": bool((self.c.get("contexto_cfg") or {}).get("halo", True)),
               "caja": {k: v for k, v in (self.c.get("caja") or {}).items() if not k.startswith("_")},
               "virtual_scope": {k: v for k, v in self.c.get("virtual_scope", {}).items() if not k.startswith("_")}}
        if cx is not None:
            out.update(cx.informe())
        return out

    def occ_report(self):
        """Oclusion de la pinza real (feat/oclusion-pinza): config efectiva y frames con oclusor por mano."""
        st = self.occ_stats; n = max(1, st["frames"])
        return {"activado": bool(self.renderer.occ_cfg.get("enabled", True)), "cfg": dict(self.renderer.occ_cfg),
                "frames": st["frames"], "frames_con_oclusor_pct": round(100.0 * st["frames_con_oclusor"] / n, 1),
                "por_mano": dict(st["por_mano"]), "sin_eje_imagen": dict(st["sin_eje"]),
                "punta_dentro_tejido": dict(st["dentro_tejido"]), "alternada_tecla_x": st["alternada"],
                "nota": "APROXIMADO: geometria estimada (punta por color, eje por imagen, profundidad por superficie)"}

    def toggle_occlusion(self):
        """Tecla x. Bajo vision_lock con timeout (Sec 1.3.38): occ_stats/occ_cfg los lee el hilo de vision. Con el lock
        ocupado no cambia nada (aviso en el HUD) y devuelve el estado actual."""
        if not self.try_vision_lock("tecla x"):
            return bool(self.renderer.occ_cfg.get("enabled", True))
        try:
            return self._toggle_occlusion()
        finally:
            self.vision_lock.release()

    def _toggle_occlusion(self):
        c = self.renderer.occ_cfg; c["enabled"] = not c.get("enabled", True); self.occ_stats["alternada"] += 1
        print("[oclusion]", "pinza REAL delante del tejido (x = apagar)" if c["enabled"] else "apagada: compuesto de 1.3.35 (pinza virtual)")
        return c["enabled"]

    JAW_CAL_TIPS = "Revisa: una cinta en la cara VISIBLE de cada mordaza, cerca de la punta, que se JUNTEN al cerrar"

    def _hand_name(self, k):
        return {"izquierda": "IZQ", "derecha": "DER"}.get(k, str(k).upper())

    def jaw_cal_hands(self):
        return sorted(self.tracker.markers) if self.tracker is not None else []

    def jaw_calibrated(self):
        """True si hay umbrales calibrados (tecla c en esta sesion) o fijados en config.yaml (grasp)."""
        g = self.grasp
        return bool(self.jaw_cal_from_cfg or (g is not None and g.thr))

    def jaw_cal_lines(self):
        """Lineas del HUD durante la calibracion (1.3.48: secuencia por mano; el cartel grande lo dibuja HUD.draw)."""
        jc = self.jcal
        if self.jaw_cal is None or jc is None:
            return []
        return jc.lines()

    def jaw_cal_big(self):
        """Cartel grande de la calibracion guiada (hashable, entra en la clave de la capa GPU) o None."""
        jc = self.jcal
        return jc.big() if (jc is not None and self.jaw_cal is not None) else None

    def _jaw_cal_sync(self):
        """Copia el estado del calibrador a los campos publicos (jaw_cal = fase del paso actual; resultado; mensaje)."""
        jc = self.jcal
        if jc is None:
            return
        st = jc.step
        self.jaw_cal = None if st is None else st[1]
        if not jc.active and jc.result is not None and jc.result is not self.jaw_cal_result:
            self.jaw_cal_result = jc.result
            if getattr(self, "jaw_auto", None) is not None:
                for h_ in (jc.done or {}):
                    self.jaw_auto.marcar_manual(str(h_))     # 1.3.70: la calibracion manual (c) gana
            for h_, m_ in jc.align.items():
                self.__dict__.setdefault("align_models", {})[h_] = m_              # 1.3.48: se aplica de inmediato a la punta de interaccion
            for h_, v_ in (getattr(jc, "k_fusion_por_mano", None) or {}).items():
                self.__dict__.setdefault("k_fusion_mano", {})[h_] = float(v_)       # 1.3.50: para _tip_depth con la pinza cerrada
            for h_, v_ in (getattr(jc, "marker_mm", None) or {}).items():
                self.__dict__.setdefault("marker_mm_mano", {})[h_] = float(v_)     # 1.3.49: profundidad con el tamano de SU funda
                self._depth_frozen.pop(h_, None)
            self.jaw_cal_msg = jc.msg
            self._jaw_msg_until = time.perf_counter() + (10.0 if jc.result.get("ok") else 15.0)
            print("[pinza]", jc.msg)
            sn = jc.yaml_snippet()
            if sn:
                print("[pinza] válido en esta sesión; para fijarlo copia a config.yaml:\n" + sn.rstrip())
            for h_, m_ in jc.align.items():
                print(f"[alineacion] {h_}: {m_['modelo']} · error {m_['residual_mm']:.1f} mm (antes {m_['residual_antes_mm']:.1f} mm)")
            for h_, v_ in (getattr(jc, "marker_mm", None) or {}).items():
                print(f"[profundidad] {h_}: marker_mm efectivo {v_:.1f} mm (una funda, medido en los toques)")
            if not jc.result.get("cancelada"):
                self.cal_save(jc)

    def tip_world_xy(self, px, R, tv):
        """Punta (pixel de la imagen) -> (x, y) en el plano de la hoja (z = 0 del mundo) cortando el rayo de la camara.
        None si el rayo no corta delante de la camara. Es la medida cruda (sin la correccion de alineacion)."""
        if px is None or R is None:
            return None
        o, d = pixel_ray(px, self.K, R, tv)
        if abs(d[2]) < 1e-6:
            return None
        s_ = -o[2] / d[2]
        if s_ <= 0:
            return None
        q = o + s_ * d
        return (float(q[0]), float(q[1]))

    def jaw_cal_feed(self, now, openings, vis, tips=None, R=None, tv=None):
        """Hilo de vision (despues de leer las cintas): alimenta la captura automatica de la calibracion guiada."""
        jc = self.jcal
        if jc is None or not jc.active:
            return
        tr = self.tracker
        stale = set(tr.stale_hands()) if hasattr(tr, "stale_hands") else set()
        # 1.3.49 (Phys): con jaw_robust off, stale queda False aunque el marcador se perdiera (lost > 0, posicion RETENIDA):
        # esos frames no son "pinza quieta" -> sin lectura (la cuenta atras se reinicia).
        lost = {k for k in self.jaw_cal_hands() if int((getattr(tr, "lost", None) or {}).get(k, 0) or 0) > 0}
        fp = getattr(self, "cal_pose", None)
        frozen = (fp is not None and self.cal_touch_phase() and fp.pose() is not None)
        moved = bool(fp is not None and self.cal_touch_phase() and fp.moved and not fp.frozen)
        if frozen:                             # 1.3.49: toques con la pose congelada (aunque se tapen esquinas)
            R, tv = fp.pose(); pose_ok = True
        else:
            pose_ok = bool(vis.get("pose_ar")) and int(getattr(self.reg, "n_seen", 0) or 0) >= 2
        cam_o = None
        if R is not None and tv is not None:
            cam_o = -np.asarray(R, float).T @ np.ravel(np.asarray(tv, float))
        areas = vis.get("areas") or {}; jref = getattr(tr, "jaw_ref", None) or {}
        live = {}; self._cal_tip_px = {}
        for k in self.jaw_cal_hands():
            gone = k in stale or k in lost
            tw = None if (gone or not pose_ok) else self.tip_world_xy((tips or {}).get(k), R, tv)
            if not gone and (tips or {}).get(k) is not None:
                self._cal_tip_px[k] = tuple(float(v) for v in tips[k])
            live[k] = {"opening": None if gone else openings.get(k), "blobs": None if gone else (vis.get("jaw_blobs") or {}).get(k),
                       "mode": (vis.get("jaw_mode") or {}).get(k),
                       "mask_pct": 100.0 * float((getattr(tr, "mask_frac", None) or {}).get(k, 0.0)),
                       "tip_world": tw, "pose_ok": pose_ok, "pose_movida": moved,
                       "area": None if gone else areas.get(k), "jaw_ref": jref.get(k), "cam_o": cam_o,
                       "f_px": float(self.K[0, 0])}
        jc.feed(now, live)
        self._jaw_cal_sync()

    def jaw_calibration_cancel(self):
        if self.jaw_cal is None or self.jcal is None:
            return None
        self.jcal.cancel()
        self.jaw_cal = None; self.jaw_cal_closed = {}
        self.jaw_cal_msg = self.jcal.msg
        self._jaw_msg_until = time.perf_counter() + 6.0
        return self.jaw_cal_msg

    def jaw_calibration_step(self, hand=None, modo="todo"):
        """Tecla c (3D) = calibracion guiada de AMBAS manos (IZQ y luego DER); teclas 1 / 2 = SOLO izquierda / derecha
        (hand='izquierda'|'derecha'). Con el flujo en marcha, c captura YA la lectura actual (la captura normal es
        automatica). Bajo vision_lock con timeout (Sec 1.3.38): el hilo de vision escribe _openings/grasp."""
        if not self.try_vision_lock("tecla c"):
            self.jaw_cal_msg = "Visión ocupada: vuelve a presionar C"
            self._jaw_msg_until = time.perf_counter() + 3.0
            return self.jaw_cal_msg
        try:
            return self._jaw_calibration_step(hand, modo)
        finally:
            self.vision_lock.release()

    def _jaw_cal_new(self):
        from endotrainer.tracking.jaw_calib import JawCalibrator, POS_TXT
        cc = getattr(self, "cal_cfg", None) or {}
        al = cc.get("alineacion") if isinstance(cc.get("alineacion"), dict) else {}
        kw = {}
        for k_src, k_dst, dic in (("hold_s", "hold_s", cc), ("tolerancia_cerrada", "tol_cerrada", cc),
                                  ("tolerancia_abierta", "tol_abierta", cc), ("tolerancia_mm", "tol_toque_mm", al),
                                  ("max_lejos_mm", "max_lejos_mm", al)):
            try:
                if dic.get(k_src) is not None:
                    kw[k_dst] = float(dic[k_src])
            except (TypeError, ValueError):
                pass
        jc = JawCalibrator(self.grasp, **kw); jc.auto = bool(cc.get("auto", True))
        # puntos de alineacion: centro de cada marcador de la hoja (ID 0 arriba-izq. ... 3 abajo-izq.), z = 0
        ids = list(self.c["aruco"]["ids"])
        for n_, i_ in enumerate(ids[:4]):
            o_ = self.reg.obj.get(int(i_))
            if o_ is not None:
                c_ = np.asarray(o_, float).mean(0)
                jc.targets.append((int(i_), (float(c_[0]), float(c_[1])), POS_TXT[n_]))
        return jc

    def alineacion_activa(self):
        """config.yaml calibracion_mordazas.alineacion.activar (por defecto true): pasos de toque en la calibracion."""
        al = (getattr(self, "cal_cfg", None) or {}).get("alineacion")
        return bool(al.get("activar", True)) if isinstance(al, dict) else True

    def alineacion_aplicar(self):
        al = (getattr(self, "cal_cfg", None) or {}).get("alineacion")
        return bool(al.get("aplicar", True)) if isinstance(al, dict) else True

    def _align_xy(self, hand, p):
        """Aplica el modelo de alineacion de la mano al punto 3D p (solo x, y; z intacta). Sin modelo: p."""
        m = getattr(self, "align_models", {}).get(hand)
        if m is None or not self.alineacion_aplicar():
            return p
        from endotrainer.tracking.jaw_calib import aplicar_alineacion
        q = np.array(p, float); q[:2] = aplicar_alineacion(m, q[:2])
        return q

    def _jaw_calibration_step(self, hand=None, modo="todo"):
        """modo: 'todo' (mordazas + alineacion), 'alineacion' (solo toques). hand=None -> todas las manos."""
        if self.grasp is None or self.tracker is None:
            self.jaw_cal_msg = "No hay tracking de color: no se pueden calibrar las pinzas"
            self._jaw_msg_until = time.perf_counter() + 6.0; return self.jaw_cal_msg
        hands = [h for h in ("izquierda", "derecha") if h in self.jaw_cal_hands()] + \
                [h for h in self.jaw_cal_hands() if h not in ("izquierda", "derecha")]      # IZQ primero, luego DER
        if self.jcal is not None and self.jcal.active and hand is None and modo == "todo":
            r = self.jcal.capture_now(time.perf_counter()); self._jaw_cal_sync()
            return r if isinstance(r, str) else self.jcal.progress_txt()
        if hand is not None:
            if hand not in hands:
                self.jaw_cal_msg = f"No hay seguimiento de la mano {hand}"; self._jaw_msg_until = time.perf_counter() + 5.0
                return self.jaw_cal_msg
            hands = [hand]
        if not hands:
            self.jaw_cal_msg = "No hay manos configuradas para calibrar"; self._jaw_msg_until = time.perf_counter() + 5.0
            return self.jaw_cal_msg
        if self.jcal is None:
            self.jcal = self._jaw_cal_new()
        jaws = modo != "alineacion"
        align = self.alineacion_activa() and bool(self.jcal.targets) and bool(self.pose_ar)
        if not jaws and not align:
            self.jaw_cal_msg = ("La alineación necesita la hoja ArUco a la vista (modo AR): pon la hoja y repite"
                                if self.alineacion_activa() else "Alineación desactivada en config.yaml (calibracion_mordazas.alineacion.activar)")
            self._jaw_msg_until = time.perf_counter() + 6.0
            return self.jaw_cal_msg
        self.jaw_cal_result = None; self.jaw_cal_msg = None; self.jaw_cal_closed = {}
        txt = self.jcal.start(hands, jaws=jaws, align=align)
        self._jaw_cal_sync()
        return txt

    # ---- 1.3.48: archivo de calibracion (umbrales de mordazas + alineacion por mano)
    def cal_save(self, jc):
        """Guarda/mezcla umbrales y alineacion de las manos calibradas en self.cal_path (None = no guarda: tests)."""
        path = getattr(self, "cal_path", None)
        if not path:
            return False
        import json as _json
        try:
            d = {}
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    d = _json.load(f)
                    d = d if isinstance(d, dict) else {}
            d["version"] = __version__; d["fecha"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if jc.done:
                d.setdefault("mordazas", {}).update({k: [round(a, 4), round(b, 4)] for k, (a, b) in jc.done.items()})
                _sn = bool(getattr(getattr(self, "tracker", None), "scale_norm", False))      # 1.3.70: unidades de cada mano (adimensional o px/unidad)
                d.setdefault("escala_norm", {}).update({k: _sn for k in jc.done})
                for k in jc.done:
                    (d.get("auto_mordazas") or {}).pop(k, None)         # la manual sustituye a la automatica
            if jc.align:
                from endotrainer.tracking.jaw_calib import alineacion_a_json
                d.setdefault("alineacion", {}).update({k: alineacion_a_json(m) for k, m in jc.align.items()})
            if getattr(jc, "marker_mm", None):          # 1.3.49 (archivos viejos sin la clave: se usa tracking.depth.marker_mm)
                d.setdefault("marker_mm", {}).update({k: round(float(v), 2) for k, v in jc.marker_mm.items()})
            if getattr(jc, "k_fusion_por_mano", None):  # 1.3.50 (archivos viejos sin la clave: K_FUSION_DEFECTO = 1,5)
                d.setdefault("k_fusion", {}).update({k: round(float(v), 3) for k, v in jc.k_fusion_por_mano.items()})
            jr = {}
            for h_ in {h for h, _ in getattr(jc, "steps", [])}:
                v_ = jc.jaw_ref_mano(h_) if hasattr(jc, "jaw_ref_mano") else None
                if v_:
                    jr[h_] = round(float(v_), 1)
            if jr:                                      # 1.3.57: area de UNA funda abierta (semilla opcional de jaw_ref)
                d.setdefault("jaw_ref", {}).update(jr)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                _json.dump(d, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)
            print(f"[pinza] calibración guardada en {path} (se carga sola al abrir; config.yaml grasp.por_mano manda sobre ella)")
            return True
        except (OSError, ValueError) as e:
            print("[pinza] no se pudo guardar la calibración:", e)
            return False

    def cal_save_auto(self):
        """1.3.70: guarda los umbrales automaticos (auto_mordazas) en el archivo de calibracion, sin tocar la calibracion manual."""
        path = getattr(self, "cal_path", None); ja = getattr(self, "jaw_auto", None)
        if not path or ja is None or not ja.thr:
            return False
        import json as _json
        try:
            d = {}
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    d = _json.load(f)
                    d = d if isinstance(d, dict) else {}
            am = d.setdefault("auto_mordazas", {})
            for h, thr in ja.thr.items():
                if h in ja.manual or ja.estado.get(h) != "ok":
                    continue
                am[h] = {"umbrales": [round(thr[0], 4), round(thr[1], 4)], "escala_norm": bool(ja.scale_norm),
                         "observado": list(ja.obs.get(h) or ()), "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                _json.dump(d, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)
            return True
        except (OSError, ValueError) as e:
            print("[pinza auto] no se pudo guardar:", e)
            return False

    def cal_load(self, path, cfg_hands=()):
        """Carga umbrales y alineacion del archivo. Los umbrales de config.yaml (cfg_hands) tienen prioridad."""
        import json as _json
        self.cal_path = path
        if not path or not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = _json.load(f)
        except (OSError, ValueError) as e:
            print("[pinza] archivo de calibración ilegible, se ignora:", e); return {}
        if not isinstance(d, dict):
            return {}
        out = {}
        sn_ = bool(getattr(getattr(self, "tracker", None), "scale_norm", False)); ja_ = getattr(self, "jaw_auto", None)
        en_ = d.get("escala_norm") if isinstance(d.get("escala_norm"), dict) else {}
        for h, pair in (d.get("mordazas") or {}).items():
            try:
                lo, hi = float(pair[0]), float(pair[1])
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            # 1.3.70: unidades de la calibracion (flag por mano; archivos viejos: adimensional si el umbral de cierre es >= 0,9)
            u_norm = bool(en_[h]) if h in en_ else lo >= 0.9
            if sn_ != u_norm and h not in cfg_hands:
                out.setdefault("unidades_distintas", []).append(h)
                print(f"[pinza] calibración manual de {h} en otras unidades ({'adimensional' if u_norm else 'px/unidad'}) que las actuales "
                      f"({'adimensional' if sn_ else 'px/unidad'}): se ignora; recalibra con la tecla c a la altura de trabajo (mientras, calibración automática)")
                continue
            if self.grasp is not None and h not in cfg_hands and lo < hi:
                self.grasp.thr[str(h)] = (lo, hi); out.setdefault("mordazas", []).append(h)
                if ja_ is not None:
                    ja_.marcar_manual(str(h))
        for h, v in (d.get("auto_mordazas") or {}).items() if isinstance(d.get("auto_mordazas"), dict) else ():
            try:
                lo, hi = float(v["umbrales"][0]), float(v["umbrales"][1])
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            if ja_ is not None and bool(v.get("escala_norm", False)) == sn_ and lo < hi and h not in cfg_hands and h not in ja_.manual:
                ja_.cargar(str(h), (lo, hi)); self.grasp.thr[str(h)] = (lo, hi); out.setdefault("auto", []).append(h)
        from endotrainer.tracking.jaw_calib import alineacion_de_json
        for h, m in (d.get("alineacion") or {}).items():
            mm = alineacion_de_json(m) if isinstance(m, dict) else None
            am = self.__dict__.setdefault("align_models", {})
            if mm is not None and h not in am:
                am[str(h)] = mm; out.setdefault("alineacion", []).append(h)
        from endotrainer.tracking.jaw_calib import MARKER_MM_RANGO
        for h, v in (d.get("marker_mm") or {}).items() if isinstance(d.get("marker_mm"), dict) else ():
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v) and MARKER_MM_RANGO[0] <= v <= MARKER_MM_RANGO[1]:
                self.__dict__.setdefault("marker_mm_mano", {})[str(h)] = v; out.setdefault("marker_mm", []).append(h)
        from endotrainer.tracking.jaw_calib import K_FUSION_RANGO
        for h, v in (d.get("k_fusion") or {}).items() if isinstance(d.get("k_fusion"), dict) else ():
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v) and K_FUSION_RANGO[0] <= v <= K_FUSION_RANGO[1]:
                self.__dict__.setdefault("k_fusion_mano", {})[str(h)] = v; out.setdefault("k_fusion", []).append(h)
        jr = d.get("jaw_ref") if isinstance(d.get("jaw_ref"), dict) else {}
        self.jaw_ref_cal = {str(h): v for h, v in jr.items()}             # 1.3.57: siempre se lee; se usa con jaw_ref_semilla
        tr = getattr(self, "tracker", None)
        if jr and getattr(self, "jaw_ref_semilla", False) and hasattr(tr, "seed_jaw_ref"):
            out["jaw_ref"] = sorted(tr.seed_jaw_ref(self.jaw_ref_cal))
        return out

    def cal_cfg_align(self, por_mano):
        """config.yaml calibracion_mordazas.alineacion.por_mano: {mano: {medido_mm, real_mm, escala, giro_deg}}."""
        from endotrainer.tracking.jaw_calib import alineacion_de_json
        for h, m in (por_mano or {}).items():
            mm = alineacion_de_json(m) if isinstance(m, dict) else None
            if mm is not None:
                self.__dict__.setdefault("align_models", {})[str(h)] = mm

    def tracking_report(self):
        """Diagnostico del montaje (1.3.20): camara real vs configurada, hoja ArUco, pinzas (GraspMonitor), HSV,
        profundidad y collar. Permite revisar a distancia una sesion con problemas de seguimiento."""
        reg = self.reg; r1 = lambda v: None if v is None else round(float(v), 1)
        out = {"modo": self.mode, "espejo": bool(self.mirror),
               "frames_pose": dict(self.pose_frames), "cambios_modo_v": self.mode_changes,
               "camara": {"configurada": [self.w, self.h], "real": None if self.frame_size is None else list(self.frame_size),
                          "coincide": None if self.frame_size is None else tuple(self.frame_size) == (self.w, self.h),
                          "aviso": getattr(self, "size_warning", None),
                          **(self.cam.info() if hasattr(getattr(self, "cam", None), "info") else {})},
               "hoja_aruco": {"reproyeccion_px": r1(reg.reproj), "max_reproyeccion_px": r1(getattr(reg, "max_reproj", None)),
                              "giro_deg": r1(getattr(reg, "rotation_deg", None)), "aviso": getattr(reg, "warning", None),
                              "poses_aceptadas": getattr(reg, "accepted", 0), "poses_rechazadas": getattr(reg, "rejected", 0),
                              "reproyeccion_rechazada_px": r1(getattr(reg, "last_rejected_reproj", None)),
                              "min_marcadores": getattr(reg, "min_markers", None),
                              "frames_pose_retenida": getattr(reg, "held_frames", 0),
                              "dos_marcadores": getattr(reg, "dos_modo", None),
                              "frames_pose_refinada_2_marcadores": getattr(reg, "refined_frames", 0),
                              "refinados_rechazados": getattr(reg, "refine_rejected", 0),
                              "refinados_rechazados_ancla": getattr(reg, "refine_rejected_ancla", 0)},
               "calibracion_pinzas": {
                   "umbrales": {k: [round(a, 4), round(b, 4)] for k, (a, b) in (self.grasp.thr.items() if self.grasp is not None else [])},
                   "alineacion": {k: {"modelo": m["modelo"], "error_mm": None if m.get("residual_mm") is None else round(float(m["residual_mm"]), 2),
                                      "escala": round(float(m["s"]), 4), "giro_deg": round(math.degrees(float(m["rot"])), 3),
                                      "traslacion_mm": [round((m["gc"][0] - m["mc"][0]) * 1000.0, 2), round((m["gc"][1] - m["mc"][1]) * 1000.0, 2)]}
                                  for k, m in getattr(self, "align_models", {}).items()},
                   "alineacion_aplicada": bool(getattr(self, "align_models", None)) and self.alineacion_aplicar(),
                   "pinza_virtual_ar": bool(self.pinza_virtual_ar), "archivo": getattr(self, "cal_path", None),
                   "marker_mm_por_mano": {k: round(float(v), 2) for k, v in (getattr(self, "marker_mm_mano", None) or {}).items()},
                   "k_fusion_por_mano": {k: round(float(v), 3) for k, v in (getattr(self, "k_fusion_mano", None) or {}).items()},
                   "pinza_virtual": False, "pinza_virtual_eliminada": True,     # 1.3.56: funcion eliminada (se ignora la config)
                   "pinza_virtual_config_ignorada": dict(getattr(self, "pinza_virtual_cfg", None) or {}),
                   "pinza_virtual_frames_dibujadas": dict(getattr(self, "pinza_virtual_frames", None) or {}),
                   "apertura_auto": (self.apertura_auto.report() if getattr(self, "apertura_auto", None) is not None else {}),
                   **({"jaw_auto": self.jaw_auto.report()} if getattr(self, "jaw_auto", None) is not None else {}),     # 1.3.70
                   "pose_congelada": {"activada": bool(getattr(self, "pose_congelada_on", True)),
                                      "frames": getattr(self, "cal_pose_frames", 0),
                                      "congelados": getattr(getattr(self, "cal_pose", None), "freezes", 0),
                                      "movimientos_detectados": getattr(getattr(self, "cal_pose", None), "moves", 0)}},
               "eje_vastago": self.shaft.report(),
               "profundidad": dict(self.depth_cfg),
               **({"perfil_170": dict(self.perfil_170)} if getattr(self, "perfil_170", None) else {}),     # 1.3.70
               "oclusion_pinza": self.occ_report(),
               "collar": {"activado": self.collar is not None, "estado": {k: dict(v) for k, v in self.collar_status.items()}},
               "raton": {"activado": bool(self.mouse.get("enabled", True)), "mano": self.mouse.get("hand"),
                         "frames_controlando": self._mouse_frames},
               "tiempos_ms": self.stage_report(),
               "bucle_ms": {k: {"medio": round(float(np.mean(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)}
                            for k, v in getattr(self, "loop_ms", {}).items() if len(v)},
               # 1.3.43: salida de video (opencv | glfw) y, con glfw, fps de pantalla/camara y fotogramas en GPU
               "salida": {"backend": getattr(self, "display_backend", "opencv"), **(getattr(self, "salida", None) or {})}}
        if self.tracker is not None:
            out["hsv"] = {k: {"lower": list(map(int, v["lower"])), "upper": list(map(int, v["upper"]))} for k, v in self.tracker.markers.items()}
            out["hsv_config"] = getattr(self, "markers_cfg", None)
            out["hsv_avisos"] = list(getattr(self, "color_warnings", [])) + [w for w in getattr(self, "color_live_warn", {}).values() if w]
            out["mascara_pct"] = {k: round(100.0 * float(np.median(h)), 2) for k, h in getattr(self, "_mask_hist", {}).items() if len(h)}
            n = max(1, self._track_frames)
            out["deteccion_color_pct"] = {k: round(100.0 * self._track_hits.get(k, 0) / n, 1) for k in self.tracker.markers}
            out["frames_tracking"] = self._track_frames
        if self.grasp is not None:
            out["pinzas"] = {**self.grasp.report(), "umbrales": {k: [round(a, 4), round(b, 4)] for k, (a, b) in
                                                                   ((h, self.grasp.thresholds(h)) for h in (self.tracker.markers if self.tracker else {}))},
                             "mordazas_diag": self.jaw_report(),
                             "mordazas_cfg": dict(getattr(self.tracker, "jaw", None) or {}),
                             "avisos_umbrales": list(getattr(self.grasp, "avisos", []))}
        if self.tracker is not None:
            q = self.tq.report(self.stage_report())
            rob = getattr(self.tracker, "robust", None) or {}
            q["jaw_robust"] = bool(rob.get("enabled", False))
            if q["jaw_robust"]:
                q["jaw_robust_conteos"] = {k: dict(v) for k, v in getattr(self.tracker, "robust_counts", {}).items()}
            q["area_cerrada_px"] = {k: round(v, 1) for k, v in (getattr(self.tracker, "closed_area", None) or {}).items()}
            q["punta"] = {"modo": str((getattr(self.tracker, "jaw", None) or {}).get("tip_mode", "centroide")),     # 1.3.49
                          "eje_frames": {k: dict(v) for k, v in (getattr(self.tracker, "tip_counts", None) or {}).items()},
                          "borde_conservado_frames": dict(getattr(self.tracker, "border_kept", None) or {})}
            out["calidad_tracking"] = q
        if getattr(self, "vision_worker", None) is not None:      # 1.5: hilo de vision (enviados/devueltos/ms)
            out["vision_worker"] = self.vision_worker.info()
            out["vision_worker"]["lock_omitidos"] = dict(self.lock_skips)      # Sec H2
            out["vision_worker"]["descartados_epoca"] = self.vision_epoch_drops + self.vision_epoch_drops_main   # Phys
            out["vision_worker"]["descartados_reset_pendiente"] = getattr(self, "vision_reset_pend_drops", 0)   # 1.3.39: r pendiente
            out["vision_worker"]["epoca"] = self.vision_epoch
        return out


# ---------------------------------------------------------------------- demo/sintetico
def synthetic_box_frame(sim, R, tv, w, h, sheet_img=None):
    """Imagen sintetica de la caja: fondo de caja + hoja de marcadores proyectada con la pose dada."""
    img = np.full((h, w, 3), (38, 46, 70), np.uint8)
    cv2.circle(img, (w // 2, h // 2), int(h * 0.7), (60, 70, 105), -1)
    if sheet_img is None:
        return img
    c = sim.c; dpm = sheet_img.shape[1] / 0.297
    W, H = c["field_m"]
    # pixel de la hoja (u,v) -> hoja centrada (u/dpm - 0.1485, 0.105 - v/dpm) -> mundo: centro del campo + giro de la
    # hoja (1.3.45, ar.girar_campo; con giro 0: x = u/dpm - (0.1485 - W/2), y = (0.105 + H/2) - v/dpm)
    from .ar import giro_hoja_a_campo
    S = np.array([[1 / dpm, 0, -0.1485], [0, -1 / dpm, 0.105], [0, 0, 1]])
    Rg = np.eye(3); Rg[:2, :2] = giro_hoja_a_campo(hoja_giro_deg(c)); Rg[:2, 2] = (W / 2, H / 2)
    A = Rg @ S
    Hw = sim.K @ np.column_stack([R[:, 0], R[:, 1], tv])
    M = Hw @ A
    sheet = cv2.cvtColor(sheet_img, cv2.COLOR_GRAY2BGR)
    warped = cv2.warpPerspective(sheet, M, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(sheet_img.shape, 255, np.uint8), M, (w, h)) > 0
    img[mask] = (warped[mask] * 0.85).astype(np.uint8)
    return img


def _demo_drill(sim, run_multi):
    """1.3.46: guion determinista que COMPLETA el drill con las puntas exactas (prueba de la logica y de la capa;
    no mide habilidad). Capturas: inicio, mitad y final."""
    d = sim.tissue.drill; z = d.z0; P = lambda xy, dz=0.0: np.array([xy[0], xy[1], z + dz])
    L, Rh = "izquierda", "derecha"
    run_multi({L: (P(d.xy(0.05, 0.05)), OPEN, False)}, 3, tag="inicio")
    if d.id == "drill_posicion":
        for j, q in enumerate(d.targets):
            hd = d.hand_req[j] or L
            run_multi({hd: (P(q), OPEN, False)}, int(60 * float(d.p.get("permanencia_s", 0.3))) + 4,
                      tag="mitad" if j == len(d.targets) // 2 else None)
    elif d.id in ("drill_agarre", "drill_transferencia"):
        for i, o in enumerate(list(d.obj)):
            g = d.goals[i]; s0 = o["xy"].copy()
            run_multi({L: (P(s0), OPEN, False)}, 3); run_multi({L: (P(s0), CLOSED, False)}, 3)
            mid = (s0 + g) / 2
            for k in range(12):
                run_multi({L: (P(s0 + (mid - s0) * (k + 1) / 12, 0.01), CLOSED, False)}, 1)
            if d.id == "drill_transferencia":
                run_multi({L: (P(mid, 0.01), CLOSED, False), Rh: (P(mid, 0.01), OPEN, False)}, 3)
                run_multi({L: (P(mid, 0.01), CLOSED, False), Rh: (P(mid, 0.01), CLOSED, False)}, 3, tag="mitad" if i == 0 else None)
                run_multi({L: (P(d.xy(0.3, 0.9)), OPEN, False), Rh: (P(mid, 0.01), CLOSED, False)}, 3)
                hd = Rh
            else:
                hd = L
            for k in range(12):
                run_multi({hd: (P(mid + (g - mid) * (k + 1) / 12, 0.01), CLOSED, False)}, 1,
                          tag="mitad" if (d.id == "drill_agarre" and i == 0 and k == 6) else None)
            run_multi({hd: (P(g), OPEN, False)}, 10)     # 1.3.56: soltar exige ABIERTA sostenida (soltar_s 0,12 s)
    elif d.id == "drill_clipaje":
        ap = d.mano_clip if d.mano_clip in (L, Rh) else Rh      # 1.3.58: aplicador = pinza DERECHA por defecto
        for i, zf in enumerate(d.zones):
            c = d.a + zf * (d.b - d.a)
            run_multi({ap: (P(c), OPEN, False)}, 3)
            run_multi({ap: (P(c), CLOSED, False)}, int(60 * float(d.p.get("cierre_s", 0.4))) + 4, tag="mitad" if i == 0 else None)
            run_multi({ap: (P(c), OPEN, False)}, 3)
    elif d.id == "drill_corte":
        if getattr(d, "modo", "barrido") == "tijera":   # 1.3.58: un tijeretazo (ABRIR -> CERRAR) por sector, hojas sobre la linea
            for k in range(d.ns):
                a = 2 * np.pi * (k + 0.5) / d.ns; q = P(d.c + d.R * np.array([np.cos(a), np.sin(a)]))
                run_multi({Rh: (q, OPEN, False)}, 3)
                run_multi({Rh: (q, CLOSED, False)}, 12, tag="mitad" if k == d.ns // 2 else None)
        else:
            n = 4 * d.ns
            for k in range(n + 4):
                a = 2 * np.pi * k / n
                run_multi({Rh: (P(d.c + d.R * np.array([np.cos(a), np.sin(a)])), CLOSED, False)}, 1, tag="mitad" if k == n // 2 else None)
    elif d.id == "drill_energia":              # 1.3.51: dos sellos bipolares por vaso y corte con tijera entre ellos
        idle = P(d.xy(0.05, 0.05))
        for i, v in enumerate(d.vessels):
            pa = v.a + 0.40 * (v.b - v.a); pb = v.a + 0.60 * (v.b - v.a); pm = 0.5 * (pa + pb)
            n_seal = int(60 * 1.0) + 2                # modo Max ~1,0 s; se suelta antes de la cuchilla (corte_tras_sello_s)
            for q in (pa, pb):
                run_multi({L: (q, CLOSED, True), Rh: (idle, OPEN, False)}, n_seal, tag="mitad" if i == 0 and q is pb else None)
                run_multi({L: (q, OPEN, False), Rh: (idle, OPEN, False)}, 2)
            run_multi({L: (idle + np.array([0.0, 0.02, 0.0]), OPEN, False), Rh: (pm, OPEN, False)}, 3)
            run_multi({L: (idle + np.array([0.0, 0.02, 0.0]), OPEN, False), Rh: (pm, CLOSED, False)}, 3)
            run_multi({L: (idle + np.array([0.0, 0.02, 0.0]), OPEN, False), Rh: (pm, OPEN, False)}, 2)
    elif d.id in ("drill_nudo_virtual", "drill_sutura_continua"):   # 1.3.52: aguja curva + hilo virtual + nudo
        from .drills_v1352 import demo
        demo(d, run_multi)
        return
    elif d.id in ("drill_needle_targeting", "drill_ring_tower"):   # 1.3.53: dianas 3D y torres de anillos
        from .drills_v1353 import demo as demo_1353
        demo_1353(d, run_multi)
        return
    elif d.id in ("drill_recorrer_intestino", "drill_cateter"):  # 1.3.59: intestino mano sobre mano y cateter
        from .drills_v1359 import demo as demo_1359
        demo_1359(d, run_multi)
        return
    elif d.id == "drill_esponja":              # 1.3.51: IZQ sujeta la esponja (contratraccion) y DER pasa la aguja
        sp = d.sp; hold = P(sp.to_world(np.array([-0.45 * sp.w, 0.35 * sp.h])))
        run_multi({L: (hold, OPEN, False)}, 2); run_multi({L: (hold, CLOSED, False)}, 3)
        for j, t in enumerate(d.targets):
            q = P(sp.to_world(t))
            run_multi({L: (hold, CLOSED, False), Rh: (q + np.array([0, 0, 0.03]), OPEN, False)}, 2)
            run_multi({L: (hold, CLOSED, False), Rh: (q, CLOSED, False)}, int(60 * float(d.p.get("permanencia_s", 0.3))) + 4,
                      tag="mitad" if j == len(d.targets) // 2 else None)
            run_multi({L: (hold, CLOSED, False), Rh: (q + np.array([0, 0, 0.03]), CLOSED, False)}, 2)
        run_multi({L: (hold, OPEN, False)}, 2)
    run_multi({L: (P(d.xy(0.05, 0.05)), OPEN, False)}, 3, tag="final")


def run_demo(outdir, w=1280, h=720, preset="auto", backend_name=None, save=True, verbose=True, procedure="pelvis"):
    """Guion determinista: AR con marcadores sinteticos, agarre+traccion, desgarro, diseccion roma con pinza
    abierta, energia junto a la vena, coagulacion. Guarda capturas + informe JSON."""
    from .ar import make_sheet
    os.makedirs(outdir, exist_ok=True)
    sim = Sim3D(w, h, preset, backend_name, verbose=verbose, procedure=procedure)
    pre = "py3d" if procedure == "pelvis" else f"py3d_{procedure}"
    sheet = make_sheet(sim.c, os.path.join(outdir, "_sheet.png"), dpi=100)
    R0, t0 = VirtualScope(sim.c).pose()
    proj = lambda p: (sim.K @ (R0 @ np.asarray(p) + t0))[:2] / (sim.K @ (R0 @ np.asarray(p) + t0))[2]
    shots = {}
    now = 0.0; dt = 1 / 60
    def run(n, hand_px, jaw, caut=False, tag=None, move=None, hand="izquierda", world=None):
        nonlocal now
        img = None
        for i in range(n):
            px = hand_px if move is None else move(i)
            hd = hand(px) if callable(hand) else hand
            raw = synthetic_box_frame(sim, R0, t0, w, h, sheet)
            img = sim.frame(raw, now, {hd: px}, {hd: jaw}, {hd: caut}, tips_3d={hd: world} if world is not None else None)
            now += dt
        if tag:
            shots[tag] = img
            if save:
                cv2.imwrite(os.path.join(outdir, f"{pre}_{tag}.png"), img)
        return img
    def run_multi(tools, n=1, tag=None):
        """1.3.46 (drills): varias pinzas a la vez; tools = {mano: (punto_mundo, mordaza, energia)}."""
        nonlocal now
        img = None
        for _ in range(n):
            raw = synthetic_box_frame(sim, R0, t0, w, h, sheet)
            img = sim.frame(raw, now, {k: tuple(proj(v[0])) for k, v in tools.items()}, {k: v[1] for k, v in tools.items()},
                            {k: v[2] for k, v in tools.items()}, tips_3d={k: v[0] for k, v in tools.items()})
            now += dt
        if tag:
            shots[tag] = img
            if save:
                cv2.imwrite(os.path.join(outdir, f"{pre}_{tag}.png"), img)
        return img
    if sim.engine == "drill":
        _demo_drill(sim, run_multi)
    elif procedure == "tamis":
        _demo_tamis(sim, run, proj)
    elif procedure == "vats":
        _demo_vats(sim, run, proj)
    elif procedure != "pelvis":
        _demo_generic(sim, run, proj)
    else:
        _demo_pelvis(sim, run, proj)
    rep = sim.report()
    if save:
        with open(os.path.join(outdir, f"{pre}_report.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False, default=float)
    return sim, rep, shots


def _demo_pelvis(sim, run, proj):
    g = proj([0.045, 0.04, 0.022])
    run(20, g, OPEN, tag="1_inicio")
    run(4, g, CLOSED)
    run(60, None, CLOSED, tag="2_traccion", move=lambda i: (g[0] - i * 0.25, g[1] - i * 0.8))
    run(90, None, CLOSED, tag="3_desgarro", move=lambda i: (g[0] - 15 - i * 1.2, g[1] - 48 - i * 2.5))
    run(5, g, OPEN)
    node = proj(sim.c["nodes"][1]["c"][:2] + [0.02])
    run(360, None, OPEN, tag="4_diseccion", move=lambda i: (node[0] + 14 * math.sin(i * 0.21), node[1] + 10 * math.cos(i * 0.13)))
    if sim.tissue.bleeds:   # coagular el punto sangrante del desgarro
        bp = proj(sim.tissue.bleeds[0]["p"])
        run(40, None, OPEN, caut=True, move=lambda i: (bp[0] + 6 * math.sin(i * 0.5), bp[1] + 4 * math.cos(i * 0.4)))
    vena = proj([0.06, 0.036, 0.016])
    run(60, vena, OPEN, caut=True, tag="5_energia")


def _demo_vats(sim, run, proj):
    """VATS izquierda: traccion de la pleura mediastinica, diseccion roma de 4L (ventana aortopulmonar) y 10L,
    energia junto al recurrente (aviso), coagulacion."""
    c = sim.c; n4, n7, n10 = (np.asarray(nd["c"]) for nd in c["nodes"])
    g = proj([n4[0] + 0.006, n4[1] - 0.008, c["fat_thickness_m"]])
    run(20, g, OPEN, tag="1_inicio")
    run(4, g, CLOSED)
    run(60, None, CLOSED, tag="2_traccion", move=lambda i: (g[0] + i * 0.3, g[1] + i * 0.7))
    run(5, g, OPEN)
    a = proj([n4[0], n4[1], 0.02])
    run(300, None, OPEN, tag="3_diseccion_4L", move=lambda i: (a[0] + 16 * math.sin(i * 0.21), a[1] + 9 * math.cos(i * 0.13)))
    b = proj([n10[0], n10[1], 0.02])
    run(200, None, OPEN, tag="4_diseccion_10L", move=lambda i: (b[0] + 12 * math.sin(i * 0.23), b[1] + 8 * math.cos(i * 0.17)))
    if sim.tissue.bleeds:
        bp = proj(sim.tissue.bleeds[0]["p"])
        run(40, None, OPEN, caut=True, move=lambda i: (bp[0] + 6 * math.sin(i * 0.5), bp[1] + 4 * math.cos(i * 0.4)))
    for lap in range(3):                                  # apertura de la ventana aortopulmonar con energia (profundiza)
        run(90, None, OPEN, caut=True, move=lambda i: (a[0] + 14 * math.cos(i * 0.07), a[1] + 10 * math.sin(i * 0.07)))
    rln = proj([0.026, 0.0476, 0.004])
    run(60, rln, OPEN, caut=True, tag="5_energia")


def _demo_generic(sim, run, proj):
    """Modos de diseccion v1.3 (Ivor Lewis, hemicolectomias D2): traccion, diseccion roma de los dos primeros ganglios
    (D2: intermedio y pericolico), coagulacion y energia junto a la primera estructura critica (aviso)."""
    c = sim.c; top = c["fat_thickness_m"]; nodes = [np.asarray(nd["c"]) for nd in c["nodes"]]
    if not nodes:   # G2: sin ganglios (p. ej. apendicectomía) -> dos pasadas sobre la zona de movilización o el 1.er pedículo
        mob = c.get("mobilization"); lig = [st for st in c["structures"] if st.get("ligate") and not st.get("critical")]
        mob = mob[0] if isinstance(mob, list) and mob else mob     # G6: lista de zonas -> la primera
        if mob:
            ctr = (np.asarray(mob["min"], float) + np.asarray(mob["max"], float)) / 2
            dx = 0.25 * (mob["max"][0] - mob["min"][0])
            nodes = [ctr - [dx, 0, 0], ctr + [dx, 0, 0]]
        elif lig:
            nodes = [np.asarray(lig[0]["pts"], float).mean(0)]
        else:
            nodes = [np.array([c["field_m"][0] / 2, c["field_m"][1] / 2, top])]
    g = proj([nodes[0][0] + 0.006, nodes[0][1] - 0.008, top])
    run(20, g, OPEN, tag="1_inicio")
    run(4, g, CLOSED)
    run(60, None, CLOSED, tag="2_traccion", move=lambda i: (g[0] + i * 0.3, g[1] + i * 0.7))
    run(5, g, OPEN)
    for k, nd in enumerate(nodes[:2]):
        a = proj([nd[0], nd[1], 0.02])
        run(280, None, OPEN, tag=f"{3 + k}_diseccion", move=lambda i, a=a: (a[0] + 15 * math.sin(i * 0.21), a[1] + 9 * math.cos(i * 0.13)))
    if sim.tissue.bleeds:
        bp = proj(sim.tissue.bleeds[0]["p"])
        run(40, None, OPEN, caut=True, move=lambda i: (bp[0] + 6 * math.sin(i * 0.5), bp[1] + 4 * math.cos(i * 0.4)))
    pedicles = [st for st in c["structures"] if st.get("ligate") and not st.get("critical")]
    if pedicles:
        # Profundidad 3D explícita en el guion: el rayo 2D puede quedar ocluido por ganglios.
        st = pedicles[0]; q = np.asarray(st["pts"][-1]) + [0, 0, st["radius"]]
        run(45, proj(q), OPEN, caut=True, tag="4b_ligadura", world=q)
    crit = [st for st in c["structures"] if st.get("critical")][0]
    q = np.asarray(crit["pts"]); q = (q[0] + q[-1]) / 2
    if pedicles:
        from .scene import poly_dist
        x = sim.tissue.positions()[np.unique(sim.tissue.surface())]
        q = x[np.argmin(np.abs(poly_dist(x, np.asarray(crit["pts"])) - crit["radius"]))]
        run(60, proj(q), OPEN, caut=True, tag="5_energia", world=q)
    else:
        run(60, proj([q[0], q[1], q[2] + crit["radius"] + 0.002]), OPEN, caut=True, tag="5_energia")


def _demo_tamis(sim, run, proj):
    """TAMIS: marcado del margen de 1 cm con coagulacion puntual, reseccion de espesor completo siguiendo el anillo
    (pasadas repetidas que profundizan), un sector demasiado cerca de la lesion (aviso de margen) y liberacion."""
    c = sim.c; les = c["nodes"][0]; cx, cy = les["c"][:2]; R = les["r"] + c["excision"]["margin_m"]
    top = c["fat_thickness_m"]
    cxp = proj([cx, cy, top])[0]
    side = lambda px: "derecha" if px[0] > cxp + 4 else "izquierda"    # cada pinza trabaja su lado (sin cruzar ejes)
    ring = lambda k, n, rr=R: proj([cx + rr * math.cos(2 * math.pi * k / n), cy + rr * math.sin(2 * math.pi * k / n), top])
    run(20, ring(0, 16), OPEN, tag="1_inicio")
    for k in range(16):                                   # marcado (puntos de coagulacion)
        run(6, ring(k, 16), OPEN, caut=True, hand=side)
    run(2, ring(0, 16), OPEN, tag="2_marcado")
    n = 96
    for lap in range(8):                                  # reseccion: vueltas sobre el anillo (cada vuelta mas profunda)
        run(n, None, OPEN, caut=True, tag="3_reseccion" if lap == 3 else None,
            move=lambda i, lap=lap: ring(i + 0.5 * (lap % 2), n, R + 0.003 * (lap > 0)), hand=side)   # +3 mm: la optica oblicua ve la pared interna del surco
    run(40, None, OPEN, caut=True, tag="4_margen", move=lambda i: ring(4 + i / 40, 16, les["r"] + 0.005), hand=side)   # error: 5 mm
    run(30, proj([cx, cy - R - 0.012, top]), OPEN, tag="5_final")


def run_demo_anastomosis(outdir, w=1280, h=720, preset="auto", backend_name=None, save=True, verbose=True, procedure="anastomosis", knot=True):
    """Guion determinista de anastomosis: 5 puntos A->B segun el plan, tirando del hilo tras cada punto
    (el 4.o con tension excesiva para mostrar el aviso). Capturas + informe JSON."""
    from .ar import make_sheet
    os.makedirs(outdir, exist_ok=True)
    sim = Sim3D(w, h, preset, backend_name, verbose=verbose, procedure=procedure)
    pre = "py3d_anast" if procedure == "anastomosis" else f"py3d_{procedure}"
    sheet = make_sheet(sim.c, os.path.join(outdir, "_sheet.png"), dpi=100)
    R0, t0 = VirtualScope(sim.c).pose()
    proj = lambda p: (sim.K @ (R0 @ np.asarray(p) + t0))[:2] / (sim.K @ (R0 @ np.asarray(p) + t0))[2]
    shots = {}; now = 0.0; dt = 1 / 60; T = sim.tissue
    def run(n, px, jaw, tag=None, move=None, hand="izquierda"):
        nonlocal now
        img = None
        for i in range(n):
            raw = synthetic_box_frame(sim, R0, t0, w, h, sheet)
            img = sim.frame(raw, now, {hand: px if move is None else move(i)}, {hand: jaw})
            now += dt
        if tag:
            shots[tag] = img
            if save:
                cv2.imwrite(os.path.join(outdir, f"{pre}_{tag}.png"), img)
    def cross(src, dst):
        nonlocal now
        for i in range(40):
            f = min(i, 30) / 30
            img = sim.frame(synthetic_box_frame(sim, R0, t0, w, h, sheet), now,
                            {"izquierda": src, "derecha": (src[0] + (dst[0] - src[0]) * f, src[1] + (dst[1] - src[1]) * f)},
                            {"izquierda": OPEN, "derecha": OPEN})
            now += dt
            if i == 30:
                shots["choque"] = img
                if save:
                    cv2.imwrite(os.path.join(outdir, f"{pre}_choque.png"), img)
    ac = sim.c["anastomosis"]
    run(20, proj(T.plan[0]["A"]), OPEN, tag="1_inicio")
    for k, pl in enumerate(T.plan):
        for q in ("A", "B"):
            px = proj(pl[q]); run(3, px, OPEN)
            run(int(ac["demo_drive_s"] * 60), px, CLOSED, tag="2_aguja" if (k, q) == (0, "A") else None)
            run(3, px, OPEN)
            if os.environ.get("ENDO_DEBUG"): print("DBG", k, q, len(T.anchors), getattr(T, "banner", None))
        # tirar del hilo: la pinza sujeta el hilo en el aire y se aleja del ultimo anclaje lo justo para la tension objetivo
        last = T._anchor_pos(T.anchors[-1]); cam = R0[2]; u = np.array([0.35, -0.45, 0.82])
        u = u - (u @ cam) * cam; u /= np.linalg.norm(u)      # en el plano frente a la optica (plano de traccion)
        L_in = T._path_len(include_tail=False); L0 = T.rest_len + ac["slack_m"]
        target_N = ac["demo_pull_N"][k]
        dist = L0 * (1 + target_N / ac["EA_N"]) - L_in + 0.0005
        a3 = last + u * 0.006; b3 = last + u * max(dist, 0.006)
        run(3, proj(a3), OPEN, hand="derecha")
        run(45, None, CLOSED, move=lambda i, a3=a3, b3=b3: proj(a3 + (b3 - a3) * min(1.0, i / 30)),
            tag="3_tension" if k == 1 else ("4_exceso" if k == 3 else None), hand="derecha")
        if sim.port and k == 2:     # uniportal: la pinza cruza por delante del porta (choque de ejes en el puerto)
            cross(proj(T.plan[k]["A"]), proj(T.plan[0]["A"] + np.array([-0.012, -0.004, 0.0])))
        run(20, None, CLOSED, move=lambda i, b3=b3: proj(b3), hand="derecha")
        run(3, proj(b3), OPEN, hand="derecha")
    if knot:
        ok = T.tie_knot(T.t)
        if os.environ.get("ENDO_DEBUG"): print("KNOT", ok, len(T.stitches), T.pending_A, T.cur)
        run(400, proj([ac["center"][0], ac["center"][1], ac["air_z"]]), OPEN, tag="6_nudo")
    run(30, proj([ac["center"][0], ac["center"][1], ac["air_z"]]), OPEN, tag="5_final")
    rep = sim.report()
    if save:
        with open(os.path.join(outdir, f"{pre}_report.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False, default=float)
    return sim, rep, shots


def _bench_tool(i, w, h):
    """Punta sintetica (una mano): circulo lento por el campo y pinza cerrada 1 s de cada 3 s (como tools/perf_bench)."""
    t = i / 60; ph = t * 0.6
    px = (w * 0.42 + 0.12 * w * math.cos(ph), h * 0.5 + 0.12 * h * math.sin(ph))
    return {"izquierda": px}, {"izquierda": CLOSED if t % 3.0 < 1.0 else OPEN}


def bench(preset="auto", backend_name=None, frames=180, w=1280, h=720, procedure="pelvis", warmup=10, tools=False, local_cfg=None):
    """tools=True: con una pinza sintetica (raycast, agarre, desgarro y diseccion cuentan, como en uso real).
    Sin pinza el frame no incluye esa parte CPU, que escala con la malla, y el preset medido quedaba optimista."""
    sim = Sim3D(w, h, preset, backend_name, local_cfg=local_cfg, verbose=False, procedure=procedure)
    sim.max_sub = sim.tissue.substeps   # sin adaptacion durante la medida
    sim._adapt = lambda: None
    R0, t0 = sim.scope.pose(); raw = synthetic_box_frame(sim, R0, t0, w, h)
    fr = (lambda i: sim.frame(raw, i / 60, *_bench_tool(i, w, h))) if tools else (lambda i: sim.frame(raw, i / 60))
    for i in range(warmup):                 # compilacion JIT de kernels / shaders fuera de la medida
        fr(i)
    sim.frame_ms.clear(); sim.render_ms.clear(); sim.tissue.sim_ms.clear()
    for i in range(warmup, warmup + frames):
        fr(i)
    r = sim.report(); d = r[report_key(procedure)]
    out = {"backend": sim.active, "preset": sim.preset, "tets": d["tets"], "subpasos": d["subpasos"],
           "sim_ms": d["sim_ms_medio"], "sim_p95": d["sim_ms_p95"], "render_ms": r["render_ms_medio"],
           "frame_ms": r["frame_ms_medio"], "gl": r["gl"], "build_s": round(sim.tissue.build_s, 1)}
    if "render_d" in r:                     # opcion D: tier, flags y (con gl_timers) ms por pasada
        out["render_d"] = r["render_d"]
        out["gl_ms"] = {k: v for k, v in sim.stage_report().items() if k.startswith(("gl_", "cpu_"))}
    sim.close()                             # sin fuga de contextos GL entre las ~26 llamadas de selftest/measure_*
    return out


def measure_render_d(active, preset, procedure="pelvis", frames=120, reps=2, path=PRESET_CACHE, log=print, bench_fn=None):
    """Opcion D (--check/--selftest, tras measure_preset, sin cambiarlo): por cada efecto IMPLEMENTADO mide render_ms
    con OFF y con solo ese efecto (intercalados, reps pares) y AÑADE la seccion render_d a preset_medido.json
    (clave_gl, tier, preset, presupuesto_ms, efectos {ms: delta medio, ok}). El resto del JSON no cambia."""
    from .render_d import IMPLEMENTED, medido_section, write_medido, effect_budget_ms, render_tier
    from .render_gl import create_context
    bench_fn = bench_fn or bench
    ctx = create_context(); info = dict(ctx.info); ctx.release()
    tier = render_tier(info.get("GL_RENDERER", ""), info.get("GL_VENDOR", ""))
    efectos = {}
    for e in IMPLEMENTED:
        off, on = [], []
        for _ in range(reps):
            for lst, cfg in ((off, {"modo": "off"}), (on, {"modo": "por_efecto", e: "on"})):
                b = bench_fn(preset, active, frames=frames, procedure=procedure, tools=True,
                             local_cfg={"sim3d_gpu": {"render_d": cfg}})
                lst.append(b["render_ms"])
        ms = round(float(np.mean(on) - np.mean(off)), 3)
        lim = effect_budget_ms(e, preset, tier) * 1.2
        efectos[e] = {"ms": ms, "ok": ms <= lim, "off_ms": round(float(np.mean(off)), 3), "on_ms": round(float(np.mean(on)), 3)}
        log(f"  render D {e}: {ms:+.2f} ms/frame (limite {lim:.2f}) -> {'ok' if ms <= lim else 'NO'}")
    sec = medido_section(info, tier, preset, efectos)
    try:
        write_medido(path, sec)
    except OSError as e_:
        log(f"  render D: no se pudo escribir {path}: {e_!r}")
    return sec


# ---------------------------------------------------------------------- cursor (raton) on/off
def mouse_default_enabled(local_cfg, test=False, tracking=True):
    """Camara real + tracking de color: SIEMPRE arranca apagado (1.3.21; tecla u lo enciende). Caso real 9 nov 2026:
    el cursor encendido controlaba la pinza IZQUIERDA y el tracker de color nunca la mostraba. mouse.enabled de
    config.yaml solo se respeta con --test o sin tracking; sin definir: encendido con --test o sin tracking."""
    v = (local_cfg or {}).get("mouse", {}).get("enabled")
    if tracking and not test:
        return False
    if v is not None:
        return bool(v)
    return bool(test or not tracking)


def toggle_mouse(m):
    """Tecla u. Al apagar suelta la mano para que el tracker de color la recupere al instante."""
    m["enabled"] = not m.get("enabled", True)
    if not m["enabled"]:
        m["px"] = None; m["closed"] = False; m["cautery"] = False; m["lift"] = 0.0
    return m["enabled"]


def cfg_bool(v, default=False):
    """1.3.55: booleano de config.yaml tolerante: true/false, 1/0 y texto (si/no/on/off/true/false). None -> default.
    bool("false") era True: una clave escrita entre comillas encendia la pinza virtual."""
    if v is None:
        return bool(default)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ("false", "no", "off", "0", "n", "f", "", "none", "null"):
            return False
        if t in ("true", "yes", "si", "sí", "on", "1", "y", "t"):
            return True
        return bool(default)
    return bool(v)


def mouse_overlay_active(m):
    return bool(m.get("enabled", True)) and m.get("px") is not None


# ---------------------------------------------------------------------- profundidad monocular (APROXIMADO)
def depth_from_area(area_px, f_px, marker_mm):
    """Distancia (m) a lo largo del rayo por tamano aparente del marcador: d = f * D / diametro_px. None si no fiable."""
    if not area_px or area_px <= 0 or not marker_mm or f_px <= 0:
        return None
    diam = math.sqrt(4.0 * float(area_px) / math.pi)
    return f_px * (marker_mm / 1000.0) / diam


# feat/oclusion-pinza: en la sesion EN VIVO 3D (no en 2D/web ni en los tests de Sim3D) mordazas robustas y apertura
# adimensional por defecto. Sesion del 16 nov 2026 (apendicectomia, 3 informes): con dos cintas visibles la apertura
# p10 era 0,06-0,08 (> umbral de apertura 0,06) -> casi nunca se leia CERRADA con 2 cintas (cerrada con cintas
# separadas = ABIERTA), y 130-170 frames de "retencion agotada" forzaban CERRADA con una sola cinta (abierta = CERRADA).
# 1.3.38 (Phys, defaults conservadores): vuelven a OFF (en 1.3.36/1.3.37 eran ON en vivo). Para encenderlos:
# config_version: 4 + tracking: {jaw_robust: true, jaw_scale_norm: true} (con scale_norm recalibra las mordazas con c).
LIVE_JAW_DEFAULTS = {"jaw_robust": False, "jaw_scale_norm": False}


def live_jaw_defaults(t, grasp=None):
    """(tracking, grasp, notas) para la sesion en vivo: jaw_robust y jaw_scale_norm segun LIVE_JAW_DEFAULTS (OFF desde
    1.3.38) salvo que config.yaml los fije.
    Con scale_norm, umbrales grasp en unidades viejas (< 0,5: fraccion de media altura) no valen: se ignoran con aviso
    (hay que calibrar con c)."""
    t = dict(t or {}); notas = []
    for k, v in LIVE_JAW_DEFAULTS.items():
        if k not in t:
            t[k] = v
            if v:
                notas.append(f"tracking.{k}: true (defecto 3D)")
    g = dict(grasp or {})
    if t.get("jaw_scale_norm") and any(k in g and float(g[k]) < 0.5 for k in ("close_threshold", "open_threshold")):
        notas.append(f"grasp close/open_threshold {g.get('close_threshold')}/{g.get('open_threshold')} son de la apertura en px "
                     "(sin jaw_scale_norm): se ignoran; calibra las mordazas con la tecla c")
        g = {k: v for k, v in g.items() if k not in ("close_threshold", "open_threshold", "por_mano")}
    return t, (g or None), notas


def occ_inside_point(o, d, dist, surf, snap_m=0.004, max_m=0.025):
    """Solo para el oclusor: si la profundidad monocular pone la punta DETRAS de la superficie (mas alla de snap_m),
    el punto real estimado (como mucho max_m bajo la superficie, por el error de la estimacion); si no, None.
    depth_point la sigue pegando a la superficie para la fisica (sin cambios)."""
    if dist is None or surf is None:
        return None
    o = np.asarray(o, float); d = np.asarray(d, float)
    ds = float(np.dot(np.asarray(surf, float) - o, d))
    if dist < ds + snap_m:
        return None
    return o + min(dist, ds + max_m) * d


def depth_point(o, d, dist, surf, snap_m=0.004):
    """Punta en o + dist*d; si queda detras del tejido o a < snap_m de la superficie -> superficie (contacto).
    Sin distancia fiable -> superficie (comportamiento de 1.3.13)."""
    if dist is None:
        return surf
    p = np.asarray(o, float) + dist * np.asarray(d, float)
    if surf is None:
        return p
    ds = float(np.dot(np.asarray(surf, float) - np.asarray(o, float), d))
    return surf if dist >= ds - snap_m else p


# ---------------------------------------------------------------------- bucle en vivo
VISION_LOCK_TIMEOUT_S = 0.25   # 1.5 (Sec H2): espera maxima del hilo principal por vision_lock (HUD, grabacion, r, j)
def display_choice(local_cfg, display=None):
    """1.3.43: salida de video: 'opencv' (defecto, como siempre) o 'glfw' (ventana OpenGL nativa, opcional).
    --display de main3d.py tiene prioridad sobre config.yaml display.backend. Valor desconocido -> opencv."""
    v = display if display else ((local_cfg or {}).get("display") or {}).get("backend", "opencv")
    v = str(v or "opencv").strip().lower()
    return v if v in ("opencv", "glfw") else "opencv"


def _open_gl_window(local_cfg, display, w, h, backend_name, procedure):
    """1.3.43: ventana GLFW si se pide (--display glfw / display.backend: glfw); si no hay glfw o falla -> None (OpenCV)."""
    if display_choice(local_cfg, display) != "glfw":
        return None
    from .window_gl import GLWindow, glfw_available
    if not glfw_available():
        print("[aviso] salida glfw pedida pero el paquete `glfw` no esta instalado (pip install glfw); se usa OpenCV.")
        return None
    # Taichi antes que la ventana (Optimus: CUDA despierto antes del contexto WGL). Sin try/except: si el backend
    # falla, el error es el mismo que daria Sim3D (no se oculta). init() es idempotente.
    backend.init([backend_name] if backend_name else proc_cfg(procedure)["backend_order"], verbose=True)
    disp = (local_cfg or {}).get("display") or {}
    try:
        return GLWindow(w, h, WINDOW, vsync=bool(disp.get("vsync", False)))
    except Exception as e:  # noqa
        print(f"[aviso] ventana OpenGL (GLFW) no disponible ({e!r}); se usa OpenCV.")
        return None


def run_live(local_cfg, camera_index=None, test=False, preset="auto", backend_name=None, calib_path=None, virtual=False, procedure="pelvis", alumno="",
             display=None):
    gate = drill_gate(local_cfg, procedure, alumno)         # 1.3.47: drill bloqueado -> no abre camara ni ventana
    if gate:
        print("[bloqueado]", gate)
        return {"action": "bloqueado", "procedure": procedure, "motivo": gate}
    from . import v170                                      # 1.3.70: perfil de uso real con el contexto (glfw, vision_worker, One Euro, jaw_scale_norm...)
    _perfil = v170.perfil_on(local_cfg, procedure)
    _avisos170 = v170.avisos_config(local_cfg, _perfil)
    local_cfg = v170.local_defecto(local_cfg, _perfil)
    from endotrainer.core.camera import Camera, ScoringClock, camera_kwargs
    cc = local_cfg.get("camera", {})
    w, h = cc.get("width", 1280), cc.get("height", 720)
    cam = Camera(cc.get("index", 0) if camera_index is None else camera_index, w, h, cc.get("fps", 30), cc.get("backend", "auto"), test,
                 cc.get("max_failures", 15), cc.get("reopen_interval_s", 2.0), fourcc=cc.get("fourcc", "MJPG"), threaded=cc.get("threaded", True), buffersize=cc.get("buffersize", 1),
                 **camera_kwargs(cc))
    if calib_path and os.path.exists(calib_path):
        with open(calib_path, encoding="utf-8") as _f:
            calib = json.load(_f)
    else:
        calib = None
    gl_win = _open_gl_window(local_cfg, display, w, h, backend_name, procedure)
    try:
        sim = Sim3D(w, h, preset, backend_name, local_cfg, calib, procedure=procedure,
                    gl_ctx=gl_win.ctx if gl_win is not None else None)
    except Exception:
        if gl_win is not None:
            gl_win.close()
        raise
    sim.display_backend = "glfw" if gl_win is not None else "opencv"
    sim.perfil_170 = {"activo": bool(_perfil), "avisos_config": list(_avisos170), "display": sim.display_backend} if _perfil else None
    if _perfil:
        print("    Perfil 1.3.70 (contexto): One Euro, jaw_scale_norm, vision_worker, glfw, proxy de contacto, jaw_auto (perfil_170: off lo apaga)")
        for a_ in _avisos170:
            print("    [aviso perfil 1.3.70]", a_)
    from .textsafe import clean_alumno
    sim.alumno = clean_alumno(alumno)

    sim.cam = cam                    # informe: formato, backend y fps reales de captura
    if virtual:
        sim.mode = "virtual"
    from endotrainer.tracking.color_marker import DEFAULT_MARKERS
    t = local_cfg.get("tracking", {})
    markers = {k: {**DEFAULT_MARKERS.get(k, {}), **v} for k, v in (t.get("markers") or DEFAULT_MARKERS).items()}
    if t.get("enabled", True):
        t, g_, notas_ = live_jaw_defaults(t, local_cfg.get("grasp"))
        for n_ in notas_:
            print("[pinza]", n_)
        sim.setup_tracking(markers, t, g_)
        sim.jaw_cal_from_cfg = bool(g_ and (("close_threshold" in g_ and "open_threshold" in g_) or g_.get("por_mano")))
        # 1.3.48: calibracion guardada (umbrales por mano + alineacion). config.yaml grasp.por_mano manda sobre el archivo.
        _al = sim.cal_cfg.get("alineacion") if isinstance(sim.cal_cfg.get("alineacion"), dict) else {}
        sim.cal_cfg_align(_al.get("por_mano"))
        _ruta = sim.cal_cfg.get("archivo", "calibracion_pinzas.json")
        _got = sim.cal_load(str(_ruta) if _ruta else None, set((g_ or {}).get("por_mano") or {}))
        if _got.get("mordazas"):
            sim.jaw_cal_from_cfg = True
            print(f"    Umbrales de mordazas cargados de {_ruta}: {', '.join(_got['mordazas'])}")
        if sim.align_models:
            print(f"    Alineación de punta cargada: {', '.join(sorted(sim.align_models))}"
                  + ("" if sim.alineacion_aplicar() else " (NO se aplica: alineacion.aplicar = false)"))
    sim.mouse["enabled"] = mouse_default_enabled(local_cfg, test, bool(t.get("enabled", True)) and sim.tracker is not None)
    if (local_cfg.get("mouse") or {}).get("enabled") and not sim.mouse["enabled"]:
        print("    mouse.enabled de config.yaml ignorado con cámara y pinzas físicas (u lo enciende si lo necesitas)")
    print(f"    Cursor: {'on' if sim.mouse['enabled'] else 'off'} (u = activar/desactivar)")
    nv = backend.nvidia_info()
    from .render_d import optimus_aviso
    sim.gl_aviso = optimus_aviso(sim.renderer.info, getattr(sim.renderer, "gl_vendor", ""), nv)   # consola, informe y panel g
    print(f"=== Endotrainer 3D v{__version__} · backend {sim.active} · preset {sim.preset} ({sim.tissue.scene.n_tets} tets) · GL {sim.renderer.info}")
    print(f"    Salida: {'GPU (ventana OpenGL GLFW, sin lectura por frame)' if gl_win is not None else 'OpenCV'} (--display / display.backend)")
    print(f"    GPU NVIDIA: {nv or 'no detectada (nvidia-smi)'}")
    if sim.gl_aviso:                        # siempre (aunque render_d este off): pulsa g para verlo en pantalla
        print(f"    [AVISO GPU] {sim.gl_aviso}")
    rd_csv = None
    if sim.renderer.rd_on:
        from .render_d import gl_is_nvidia, PassCSV, flags_hash
        r_ = sim.renderer
        print(f"    Render D: tier {r_.tier} · efectos {r_.rd_act or '-'} · timers GL {'on' if r_.timers.enabled else 'off'}"
              + (f" ({r_.timers.aviso})" if r_.timers.aviso else ""))
        if r_.timers.enabled and r_.rd.get("csv", True):
            os.makedirs("informes", exist_ok=True)
            rd_csv = PassCSV(os.path.join("informes", datetime.now().strftime("render_pasadas_%Y%m%d_%H%M%S.csv")))
            rd_fh = flags_hash(r_.rd); print("    CSV de pasadas:", rd_csv.path)
    m = sim.mouse

    def on_mouse(ev, x, y, flags, _):
        d_ = getattr(sim.tissue, "drill", None)
        if ev == cv2.EVENT_LBUTTONDOWN and d_ is not None and hasattr(d_, "click") and d_.click(x, y, sim.w, sim.h):
            return                             # 1.3.52: boton Reset Needle del ejercicio de sutura/nudo
        if ev == cv2.EVENT_LBUTTONDOWN and getattr(sim, "instr", None) is not None and \
                sim.instr.click(x, y, sim.w, sim.h, getattr(sim, "_last_tools", {})):
            return                             # 1.3.51: clic en la barra de instrumentos (no cierra la pinza del raton)
        if not m.get("enabled", True):
            return
        if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            m["px"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN: m["closed"] = True
        elif ev == cv2.EVENT_LBUTTONUP: m["closed"] = False; m["lift"] = 0.0
        elif ev == cv2.EVENT_RBUTTONDOWN: m["cautery"] = True
        elif ev == cv2.EVENT_RBUTTONUP: m["cautery"] = False
        elif ev == cv2.EVENT_MOUSEWHEEL:
            m["lift"] = float(np.clip(m["lift"] + (0.001 if flags > 0 else -0.001), 0, 0.03))

    if gl_win is not None:
        gl_win.set_mouse_callback(on_mouse)
    else:
        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL); cv2.resizeWindow(WINDOW, w, h); cv2.setMouseCallback(WINDOW, on_mouse)
        except cv2.error:
            print("[error] OpenCV sin ventana (headless). Instala opencv-contrib-python (no -headless)."); sim.close(); return
    from endotrainer.core.storage import private_dir, private_png
    from endotrainer.core.recorder import SessionRecorder, frame_record, sessions_dir
    sdir = sessions_dir(local_cfg)      # una sola fuente: informes, progreso.csv y grabaciones (sdir/video)
    private_dir(sdir); private_dir("screenshots")
    clock = ScoringClock()
    import atexit
    rec = SessionRecorder(local_cfg.get("session"), sdir)   # OFF por defecto
    if rec.start(cam.fps_reported or cc.get("fps", 30)):
        cam.on_frame = rec.submit_raw; atexit.register(rec.stop)
    sim.recorder = rec; sim.sessions_dir = sdir
    if sim.engine == "drill":       # 1.3.46: dificultad adaptativa del alumno + recordatorio de recorde y reto del dia
        drill_context(sim, sdir, local_cfg.get("dificultad_drill"))
    sim.loop_ms = {"camara_lectura": deque(maxlen=600), "frame_3d": deque(maxlen=600), "pantalla": deque(maxlen=600)}
    # 1.5: vision (ArUco + color + collar + grasp + eje) en el hilo dedicado; tracking.vision_worker: off = secuencial
    from endotrainer.tracking.vision_worker import VisionWorker, vision_worker_on
    worker = VisionWorker(sim.vision_stage).start() if vision_worker_on(local_cfg) else None
    sim.vision_worker = worker
    print(f"    Visión: {'hilo dedicado (VisionWorker)' if worker else 'secuencial'} (tracking.vision_worker)")
    ok = False; res = (None, None)
    try:
        if gl_win is not None:
            _run_live_loop_gl(sim, gl_win, cam, clock, rec, worker, rd_csv, rd_fh if rd_csv is not None else None, m, frame_record, private_png)
        else:
            _run_live_loop(sim, cam, clock, rec, worker, rd_csv, rd_fh if rd_csv is not None else None, m, frame_record, private_png)
        ok = True
    finally:                    # Sec H3: el cierre completo corre SIEMPRE (tambien con VisionWorkerError u otra excepcion)
        try:
            res = _live_teardown(sim, cam, rec, worker, rd_csv, raise_errors=ok)
        finally:
            sim.close()         # libera el contexto GL (al repetir/siguiente main3d crea otro Sim3D)
            if gl_win is not None:
                gl_win.close()  # 1.3.43: despues del renderer (que usa su contexto)
    out, summ = res
    return _summary_card(out, summ, procedure)


def drill_gate(local_cfg, procedure, alumno):
    """1.3.47: '' si el alumno puede abrir el procedimiento/drill; si es un drill bloqueado (progresion obligatoria),
    el motivo. Aplica el bloque entrenamiento: de config.yaml. Nunca falla: ante un error deja pasar."""
    if not str(procedure or "").startswith("drill_"):
        return ""
    try:
        from . import entrenamiento as _ent
        from .textsafe import clean_alumno
        from endotrainer.core.recorder import sessions_dir
        _ent.set_local((local_cfg or {}).get("entrenamiento"))
        ok, why = _ent.gate(_ent.read_csv(_ent.csv_path(sessions_dir(local_cfg))), clean_alumno(alumno or ""), procedure)
        return "" if ok else why
    except Exception as e:  # noqa
        print("[aviso] bloqueo de drills no evaluado:", repr(e))
        return ""


def drill_context(sim, sdir, forced=None):
    """1.3.46: lee <sdir>/entrenamiento.csv y fija la dificultad del drill para este alumno (progresion adaptativa;
    forced = estudiante|residente|cirujano la fuerza: config.yaml dificultad_drill o --dificultad), y el recorde y
    el reto del dia que muestra el HUD. Nunca tumba la sesion."""
    from . import entrenamiento as _ent
    try:
        hist = _ent.read_csv(_ent.csv_path(sdir))
        d = sim.tissue.drill_id
        aviso_nivel = ""
        tier, aviso = _ent.cap_tier(hist, sim.alumno, d, forced)     # 1.3.47: forzada solo hasta la ganada (bloqueo)
        sim.tissue.set_tier(tier)
        sim.drill_tier_forzada = forced in _ent.TIERS and tier == forced
        if aviso:
            print("[bloqueado]", aviso)
            aviso_nivel = aviso
        sim.level_hud = "Calentamiento · " + _ent.TIER_TXT[sim.tissue.drill.tier] + " · "
        sim.tissue.contexto_drill = {"record": _ent.best(hist, sim.alumno, d, sim.tissue.drill.tier),
                                     "reto": _ent.daily_challenge(hist, sim.alumno),
                                     "aviso": aviso_nivel}
    except Exception as e:  # noqa
        print("[aviso] progresion del drill:", repr(e))


def _live_teardown(sim, cam, rec, worker, rd_csv, raise_errors=True):
    """Sec H3: para el hilo, cierra grabacion, CSV de pasadas, informe final y camara, en ese orden (el de v1.3.33).
    Cada paso corre aunque falle otro. raise_errors=True (salida normal): re-lanza el primer error al final;
    False (ya hay una excepcion en curso): solo avisa, para no taparla. Devuelve (ultimo out, resumen)."""
    errs = []

    def step(name, fn):
        try:
            return fn()
        except Exception as e:  # noqa
            print(f"[aviso] cierre ({name}) fallo: {e!r}"); errs.append(e)

    done = True
    if worker is not None:
        done = bool(step("hilo de vision", lambda: worker.stop(2.0)))
        if not done:
            print("[aviso] el hilo de vision no termino en 2 s (daemon: no bloquea la salida)")
    out = getattr(sim, "_last_out", None)

    def stop_rec():
        cam.on_frame = None; rec.stop()
    step("grabacion", stop_rec)
    if rd_csv is not None:
        def close_csv():
            rd_csv.close(); print("CSV de pasadas:", rd_csv.path)
        step("csv", close_csv)
    summ = step("informe", lambda: _final_report(sim, done))
    step("camara", cam.release)
    if errs and raise_errors:
        raise errs[0]
    return out, summ


def _final_report(sim, worker_done):
    """Sec H3: informe final solo si el hilo de vision termino; si no, bajo vision_lock con timeout; si tampoco se
    consigue el lock (job atascado escribiendo el tracker), informe marcado incompleto sin leer el estado de vision."""
    if worker_done:
        return save_report(sim)
    if sim.try_vision_lock("informe final", timeout=2.0):
        try:
            return save_report(sim)
        finally:
            sim.vision_lock.release()
    return save_report(sim, incomplete="hilo de vision atascado: estado de tracking no leido")


def _run_live_loop(sim, cam, clock, rec, worker, rd_csv, rd_fh, m, frame_record, private_png):
    from endotrainer.core.camera import live_frame
    from endotrainer.tracking.vision_worker import live_frame_worker
    last_out = None; ev_n = 0; out = None; sim._last_out = None
    while True:
        q0 = time.perf_counter()
        raw = cam.read()
        q1 = time.perf_counter()
        now = clock.advance(time.monotonic(), cam.fresh)
        if _apply_pending_keys(sim): ev_n = 0          # Phys: r/j que no consiguieron el lock en su momento
        if worker is None:
            out = live_frame(sim, raw, now, cam.fresh, last_out); scored = cam.fresh; meta = (cam.frame_index, cam.frame_t)
        else:                       # se puntua el frame anterior (su raw/now/meta viajan con el resultado)
            out, scored, meta = live_frame_worker(sim, worker, raw, now, cam.fresh, last_out, (cam.frame_index, cam.frame_t))
        if scored:
            last_out = out
        sim._last_out = out
        if rec.active:
            if scored:
                ev_n = _log_rec_frame(sim, rec, meta, ev_n, worker is not None, frame_record)
                rec.submit_overlay(out)
            shown = rec.draw_rec(out.copy())
        else:
            shown = out
        shown = sim.draw_notice(shown)          # Sec H2: aviso de paso omitido (sin aviso: el mismo objeto)
        q2 = time.perf_counter()
        cv2.imshow(WINDOW, shown); k = cv2.waitKeyEx(1)
        sim.loop_ms["camara_lectura"].append((q1 - q0) * 1000); sim.loop_ms["frame_3d"].append((q2 - q1) * 1000)
        sim.loop_ms["pantalla"].append((time.perf_counter() - q2) * 1000)
        if rd_csv is not None and scored:
            r_ = sim.renderer
            rd_csv.row({"frame": (meta or (cam.frame_index,))[0], "t": round(now, 4), "preset": sim.preset, "gl_renderer": r_.info,
                        "tier": r_.tier, "flags_hash": rd_fh, **r_.last_timings,
                        "render_ms": sim.render_ms[-1] if sim.render_ms else None,
                        "frame_ms": sim.frame_ms[-1] if sim.frame_ms else None,
                        **{k_: v_[-1] for k_, v_ in sim.loop_ms.items() if len(v_)}})
        kc = _cv_keycode(k)                    # 1.3.53: flechas/navegacion ignoradas (flecha arriba = 'R' en GTK)
        act = _handle_key(sim, kc, clock, m, lambda: out, private_png)
        if act == "quit": break
        elif act == "reset": ev_n = 0


def _cv_keycode(k):
    """1.3.53: codigo de waitKeyEx -> tecla (& 0xFF) o -1. Las flechas y teclas de navegacion de GTK (0xFF50-0xFF58,
    teclado numerico 0xFF95-0xFF9F) darian 'Q', 'R', 'S', 'T'... al quedarse con el byte bajo (flecha arriba = 82 = 'R'
    disparaba Reset Needle en 1.3.52): se descartan. En Windows las flechas ya dan 0 en el byte bajo."""
    if k is None or k == -1:
        return -1
    low16 = k & 0xFFFF
    if 0xFF50 <= low16 <= 0xFF58 or 0xFF95 <= low16 <= 0xFF9F:
        return -1
    return k & 0xFF


def _v1353_key(sim, kc):
    """1.3.53: A = anatomia AR on/off, D = siguiente preset (con el modo activo), G = cartucho 35/60 mm,
    M = modo practica/realista de la engrapadora. -> accion o None."""
    if kc is None or kc < 0:
        return None
    if kc == ord('A') and hasattr(sim, "toggle_anatomia"):
        return "anatomia_on" if sim.toggle_anatomia() else "anatomia_off"
    a = getattr(sim, "anat", None)
    if kc == ord('D') and a is not None and a.activo:
        a.next_preset(); sim._anat_topo = None
        if hasattr(sim, "_anat_mesh"):
            sim._anat_mesh()
        return "anatomia_preset"
    g = getattr(sim, "grapadora", None)
    if g is not None:
        return g.handle_key(kc)
    return None


def _drill_key(sim, kc):
    """1.3.52: teclas propias del drill activo (sutura/nudo y dianas: N Reset Needle, l/L pronar/supinar). -> accion o None."""
    d = getattr(getattr(sim, "tissue", None), "drill", None)
    if d is None or not hasattr(d, "handle_key"):
        return None
    return d.handle_key(kc)


def _handle_key(sim, kc, clock, m, get_out, private_png):
    """Teclas del bucle en vivo (las mismas con OpenCV y con la ventana GLFW de 1.3.43). get_out() -> imagen BGR del
    frame mostrado (captura s). Devuelve 'quit', 'reset' (r aplicado: ev_n = 0) o None."""
    if kc in (ord('q'), 27): return "quit"
    elif kc == ord(' '): sim.pedal_until = clock.value + 0.35
    elif kc == ord('v'): sim.mode = "virtual" if sim.mode == "auto" else "auto"
    elif kc == ord(']'): sim.scope.phi += math.radians(10)
    elif kc == ord('['): sim.scope.phi -= math.radians(10)
    elif kc == ord('.'): sim.scope.roll += math.radians(5)
    elif kc == ord(','): sim.scope.roll -= math.radians(5)
    elif kc in (ord('+'), ord('=')): sim.scope.advance = min(getattr(sim.scope, "advance0", 0.0) + 0.05, sim.scope.advance + 0.004)
    elif kc == ord('-'): sim.scope.advance = max(getattr(sim.scope, "advance0", 0.0) - 0.03, sim.scope.advance - 0.004)
    elif kc == ord('o'): sim.opacity = 0.75 if sim.opacity > 0.9 else 0.97
    elif kc == ord('m'): sim.mirror = not sim.mirror
    elif kc == ord('x'): sim.toggle_occlusion()
    elif kc in (ord('c'), ord('C')): sim.jaw_calibration_step()
    elif kc == ord('1') and sim.tracker is not None: sim.jaw_calibration_step("izquierda")   # 1.3.48: recalibrar SOLO la izquierda
    elif kc == ord('2') and sim.tracker is not None: sim.jaw_calibration_step("derecha")      # ... o SOLO la derecha
    elif kc == ord('a') and sim.tracker is not None: sim.jaw_calibration_step(None, "alineacion")        # 1.3.48: solo alineacion (ambas)
    elif kc == ord('3') and sim.tracker is not None: sim.jaw_calibration_step("izquierda", "alineacion")  # ... solo alineacion IZQ
    elif kc == ord('4') and sim.tracker is not None: sim.jaw_calibration_step("derecha", "alineacion")    # ... solo alineacion DER
    elif kc in (8, ord('z')) and sim.jaw_cal is not None: sim.jaw_calibration_cancel()
    elif kc in (ord('k'), ord('K')) and hasattr(sim.tissue, "tie_knot"):
        sim.tissue.tie_knot(sim.tissue.t, [2, 1, 1] if kc == ord('k') else [1, 1, 1])
    elif kc == ord('t'): m["hand"] = "derecha" if m["hand"] == "izquierda" else "izquierda"   # porta <-> pinza del hilo
    elif kc == ord('u'): toggle_mouse(m)
    elif kc == ord('h'): sim.show_help = not sim.show_help
    elif kc == ord('d'): sim.debug = not sim.debug
    elif kc == ord('g'): sim.show_gl = not sim.show_gl      # panel de pasadas GL (opcion D; datos con --gl-timers)
    elif kc == ord('w') and getattr(sim.renderer, "realista", False):   # 1.3.54: shader realista ON/OFF en vivo
        print("Shader realista:", "ON" if sim.renderer.set_realista(not sim.renderer.real_on) else "OFF")
    elif kc in (ord('n'), ord('p')): sim.step_hint(+1)       # n oficial; p alias (versiones <= 1.3.32)
    elif kc == ord('b'): sim.step_hint(-1)
    elif kc == ord('r'):
        if _key_reset(sim): return "reset"
    elif kc == ord('s'):
        img = get_out()
        if img is not None:
            p = os.path.join("screenshots", datetime.now().strftime("py3d_%Y%m%d_%H%M%S_%f.png")); private_png(p, img); print("Captura:", p)
    elif kc == ord('j'):
        _key_report(sim)
    elif _drill_key(sim, kc):
        pass                                   # 1.3.52: N Reset Needle · l/L pronar/supinar la aguja (drills de sutura)
    elif _v1353_key(sim, kc):
        pass                                   # 1.3.53: A anatomia AR · D preset · G cartucho 35/60 · M practica/realista
    elif getattr(sim, "instr", None) is not None and sim.instr.handle_key(kc, getattr(sim, "_last_tools", {})):
        pass                                   # 1.3.51: i/I instrumento IZQ/DER · e Min/Max · f/F Freeze · H Hide UI
    return None


FROZEN_TXT = "IMAGEN CONGELADA / SIN IMAGEN NUEVA - PUNTUACION EN PAUSA"


def _run_live_loop_gl(sim, win, cam, clock, rec, worker, rd_csv, rd_fh, m, frame_record, private_png):
    """1.3.43: bucle en vivo con la ventana GLFW (salida GPU opcional). MISMO ritmo que el de OpenCV: un paso de fisica
    + vision + render por fotograma NUEVO de la camara (Camera.read_latest no bloquea, asi la ventana sigue atendiendo
    teclado/raton entre fotogramas; sin fotograma nuevo no se simula ni se redibuja). Sin lectura a la CPU por frame:
    la imagen se lee del FBO de presentacion solo para la tecla s, la grabacion con overlay y la tarjeta final
    (nunca del back buffer despues de swap_buffers)."""
    from endotrainer.core.camera import live_frame
    from endotrainer.tracking.vision_worker import live_frame_worker
    ev_n = 0; have = False; sim._last_out = None; last_present = 0.0
    sim.gl_out = win.target
    pres_t = deque(maxlen=120); sim.salida = {"backend": "glfw"}

    def capture():
        return win.read_screen_bgr() if have else None
    try:
        while not win.should_close():
            q0 = time.perf_counter()
            raw, is_new = cam.read_latest()
            q1 = time.perf_counter()
            win.poll_events()
            frozen = not cam.fresh
            if is_new or (frozen and q1 - last_present >= 0.25):   # congelada: aviso a ~4 Hz (como cam.read con espera)
                now = clock.advance(time.monotonic(), cam.fresh)
                if _apply_pending_keys(sim): ev_n = 0
                if worker is None:
                    res = live_frame(sim, raw, now, cam.fresh, None); scored = cam.fresh; meta = (cam.frame_index, cam.frame_t)
                else:
                    res, scored, meta = live_frame_worker(sim, worker, raw, now, cam.fresh, None, (cam.frame_index, cam.frame_t))
                scored = bool(scored) and res is GL_FRAME
                have = have or scored
                if rec.active and scored:
                    ev_n = _log_rec_frame(sim, rec, meta, ev_n, worker is not None, frame_record)
                    if "overlay" in getattr(rec, "paths", {}):
                        rec.submit_overlay(win.read_screen_bgr())   # del FBO propio (antes del swap da igual: no es la pantalla)
                notice = sim._notice is not None
                layer = None
                if frozen or rec.active or notice or not have:
                    def screen(img, raw=raw, frozen=frozen):
                        if not have:            # aun sin frame 3D: la imagen de la camara (como live_frame sin previo)
                            img[:] = cv2.resize(raw, (img.shape[1], img.shape[0])) if raw.shape[:2] != img.shape[:2] else raw
                        if frozen:
                            cv2.putText(img, FROZEN_TXT, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
                        img = rec.draw_rec(img)
                        return sim.draw_notice(img)
                    from .window_gl import overlay_layer
                    layer, _ = overlay_layer(screen, sim.w, sim.h)
                q2 = time.perf_counter()
                win.present(screen_layer=layer)
                last_present = time.perf_counter(); pres_t.append(last_present)
                sim.loop_ms["camara_lectura"].append((q1 - q0) * 1000); sim.loop_ms["frame_3d"].append((q2 - q1) * 1000)
                sim.loop_ms["pantalla"].append((last_present - q2) * 1000)
                if len(pres_t) >= 2:
                    sim.salida["fps_pantalla"] = round((len(pres_t) - 1) / max(1e-6, pres_t[-1] - pres_t[0]), 1)
                if rd_csv is not None and scored:
                    r_ = sim.renderer
                    rd_csv.row({"frame": (meta or (cam.frame_index,))[0], "t": round(now, 4), "preset": sim.preset, "gl_renderer": r_.info,
                                "tier": r_.tier, "flags_hash": rd_fh, **r_.last_timings,
                                "render_ms": sim.render_ms[-1] if sim.render_ms else None,
                                "frame_ms": sim.frame_ms[-1] if sim.frame_ms else None,
                                **{k_: v_[-1] for k_, v_ in sim.loop_ms.items() if len(v_)}})
            else:
                time.sleep(0.001)
            quit_ = False
            while True:
                kc = win.poll_key()
                if kc == -1:
                    break
                act = _handle_key(sim, kc, clock, m, capture, private_png)
                if act == "quit":
                    quit_ = True; break
                elif act == "reset":
                    ev_n = 0
            if quit_:
                break
    finally:
        try:
            sim._last_out = capture()          # tarjeta final y teardown: ultimo out (del FBO, antes de cerrar la ventana)
        except Exception as e:  # noqa
            print(f"[aviso] lectura final de la ventana GL fallo: {e!r}")
        sim.salida["fps_camara"] = cam.capture_fps() if hasattr(cam, "capture_fps") else None
        sim.salida["fotogramas_gpu"] = int(getattr(sim, "gl_frames", 0))
        sim.gl_out = None


def _log_rec_frame(sim, rec, meta, ev_n, threaded, frame_record):
    """Una linea JSONL del frame puntuado. Sec H1: con hilo, tracker/grasp/aruco y ms de vision salen de la
    instantanea tomada en vision_stage para ESE frame (sim._vis_record), no del estado vivo (ya del frame siguiente).
    Sec H2: si vision_lock no se consigue a tiempo, se omite la linea (los eventos pasan a la siguiente)."""
    evs = getattr(sim.tissue, "events", None) or []
    ev_n = 0 if len(evs) < ev_n else ev_n
    fi, ft = meta if meta is not None else (None, None)
    snap = sim._vis_record if threaded else None
    if not sim.try_vision_lock("registro de grabacion"):
        return ev_n
    try:
        stages = {k_: v_[-1] for k_, v_ in sim.stage_ms.items() if len(v_)}
        if snap is not None:
            stages.update(snap[1])
        rec.log_frame(frame_record(fi, rec.rel_time(ft), sim.tracker, sim.grasp,
                                   None if sim.mode == "virtual" else getattr(sim.reg, "n_seen", None),
                                   stages, evs[ev_n:], snapshot=None if snap is None else snap[0]))
    finally:
        sim.vision_lock.release()
    return len(evs)


def _save_report_safe(sim, que="el informe", despues="la sesion sigue"):
    """save_report(sim) sin que un fallo (disco lleno, CSV abierto) termine la sesion (Sec 1.3.38/1.3.39): se registra,
    suma sim.informes_fallidos (se publica en el informe de sesion) y devuelve None."""
    try:
        return save_report(sim)
    except Exception as e:  # noqa
        sim.informes_fallidos = getattr(sim, "informes_fallidos", 0) + 1
        print(f"[aviso] {que} no se guardo ({e!r}); {despues}")
        return None


def _reset_locked(sim):
    """Reinicio de un intento (tecla r). El llamador TIENE vision_lock. Cubre el review 1.3.36 (item 7): todo el estado de
    sesion (oclusion, tiempos de bucle, poses, areas, profundidad congelada, ultimas puntas, sangrado en GPU, metricas)."""
    if getattr(sim.tissue, "t", 0) > 10:                        # cada intento queda en progreso.csv
        _save_report_safe(sim, "el informe del intento anterior", "el reinicio se aplica igual")
    sim.vision_epoch += 1          # Phys: los jobs de vision enviados antes de r (en vuelo o ya devueltos) se descartan
    sim.tissue.reset(); sim.t_start = None; sim.hint_i = 0; sim._t_frame_last = None
    sim.port_hits = 0; sim.port_conflict_s = 0.0; sim._port_in = False; sim._port_last_hit = -1e9; sim.port_min_mm = None
    sim.scope_clean = True
    sim.frame_ms.clear(); sim.render_ms.clear(); sim._track_frames = 0; sim._track_hits = {}; sim.stage_ms.clear(); sim._mouse_frames = 0; sim._jaw_diag = {}; sim.tq.reset()
    for q_ in (getattr(sim, "loop_ms", None) or {}).values():
        q_.clear()
    sim.occ_stats = new_occ_stats()
    sim.pose_frames = {"ar": 0, "virtual": 0, "sin_hoja": 0}; sim.mode_changes = 0; sim._mode_prev = None
    sim._areas.clear(); sim._depth_frozen.clear(); sim._last_px.clear()
    sim._jaw_blobs = {}; sim._jaw_mode = {}
    sim._real_hands = set(); sim._occ_pos = {}; sim._vis_record = None
    sv = getattr(sim.renderer, "sangrado", None)
    if sv is not None:             # charcos, gotas y mancha del sangrado visual (la textura GPU se limpia en el siguiente frame)
        sv.reset()
    if sim.grasp is not None: sim.grasp.reset()
    if getattr(sim, "grapadora", None) is not None:          # 1.3.53: grapas y estado de la engrapadora
        sim.grapadora.reset()
    if getattr(sim, "anat", None) is not None:               # 1.3.53: aciertos/errores del modo anatomia
        sim.anat.reset_quiz()
    if sim.tracker is not None and hasattr(sim.tracker, "reset_metrics"):
        sim.tracker.reset_metrics()


def _key_reset(sim):
    """Tecla r (nuevo intento). Bajo vision_lock con timeout (Sec H2): el hilo de vision no escribe tracker/grasp/tq
    mientras se reinicia. Phys: si el lock no se consigue en VISION_LOCK_TIMEOUT_S el reinicio NO se pierde:
    sim._reset_pendiente = True y se aplica en el siguiente frame (_apply_pending_keys). True si se reinicio ahora."""
    if not sim.try_vision_lock("tecla r", pendiente=True):
        sim._reset_pendiente = True
        return False
    try:
        _reset_locked(sim); sim._reset_pendiente = False
    finally:
        sim.vision_lock.release()
    return True


def _apply_pending_keys(sim):
    """Phys: aplica r/j que no consiguieron vision_lock (sin esperar: acquire no bloqueante, un intento por frame).
    Informe antes que reinicio. Devuelve True si se aplico un reinicio (el bucle pone ev_n = 0)."""
    if not (sim._reset_pendiente or sim._reporte_pendiente):
        return False
    if not sim.vision_lock.acquire(timeout=0.0):
        return False
    reset = False
    try:
        if sim._reporte_pendiente:
            sim._reporte_pendiente = False; _save_report_safe(sim, "el informe de la tecla j")
        if sim._reset_pendiente:
            sim._reset_pendiente = False; _reset_locked(sim); reset = True
    finally:
        sim.vision_lock.release()
    return reset


def _key_report(sim):
    """Tecla j (informe). Bajo vision_lock con timeout (Sec H2); si no se consigue, queda pendiente (Phys)."""
    if not sim.try_vision_lock("tecla j", pendiente=True):
        sim._reporte_pendiente = True
        return None
    try:
        sim._reporte_pendiente = False
        return _save_report_safe(sim, "el informe de la tecla j")
    finally:
        sim.vision_lock.release()


def _summary_card(out, summ, procedure):
    action = {"action": "close", "procedure": procedure}
    if summ:
        from .scoring import render_summary, summary_key_action
        try:
            if summ.get("_tipo") == "entrenamiento":      # 1.3.46: tarjeta del drill (estrellas, recorde, reto)
                from .entrenamiento_ui import render_drill_card
                card = render_drill_card(out, summ)
            else:
                card = render_summary(out, summ)
            while True:                       # teclas explicitas: N siguiente · R repetir · Q/Esc cerrar (el resto se ignora)
                cv2.imshow(WINDOW, card); kk = cv2.waitKey(0)
                if kk == -1:
                    break
                a = summary_key_action(kk & 0xFF, summ)
                if a:
                    action["action"] = a
                    if a == "next":
                        action["procedure"] = summ.get("siguiente_recomendado_id") or procedure
                    break
        except cv2.error:
            pass
    cv2.destroyAllWindows()
    return action


def save_report(sim, out_dir=None, incomplete=None):
    """JSON completo + fila en <sessions_dir>/progreso.csv. Devuelve el resumen pedagogico (o None si falla).
    Sin out_dir usa la misma carpeta que la grabacion (sim.sessions_dir, de recorder.sessions_dir(config)).
    incomplete="motivo" (Sec H3): JSON minimo marcado incompleto, sin leer tracker/grasp/registrador ni fila en progreso.csv."""
    from endotrainer.core.storage import private_dir, private_open
    out_dir = out_dir or getattr(sim, "sessions_dir", None) or "sessions"
    private_dir(out_dir)
    if incomplete:
        rep = {"version": __version__, "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "incompleto": True,
               "motivo": str(incomplete), "procedimiento": getattr(sim, "procedure", None),
               "_nota": "Informe incompleto: no se leyo el estado de tracking (hilo de vision sin terminar)."}
        p = os.path.join(out_dir, datetime.now().strftime("sesion3d_%Y%m%d_%H%M%S_%f_incompleto.json"))
        with private_open(p) as f:
            json.dump(rep, f, indent=1, ensure_ascii=False, default=float)
        print("Informe INCOMPLETO:", p)
        return None
    rep = sim.report()
    if getattr(sim, "recorder", None) is not None and sim.recorder.enabled:
        rep["grabacion"] = sim.recorder.report()
    if getattr(sim, "engine", None) == "drill":
        return _save_drill_report(sim, rep, out_dir)
    p = os.path.join(out_dir, datetime.now().strftime("sesion3d_%Y%m%d_%H%M%S_%f.json"))
    try:
        from .scoring import summarize, append_csv
        from .niveles import read_history
        if getattr(sim, "alumno", None):
            rep["alumno"] = sim.alumno
        # 1.3.44: con el contexto encendido el puntaje no es comparable con el de siempre -> CSV aparte
        csv_name = "progreso_contexto.csv" if rep.get("contexto") else "progreso.csv"
        summ = summarize(rep, read_history(os.path.join(out_dir, csv_name)))
        if csv_name != "progreso.csv":
            summ["lineas"] = [ln.replace("sessions/progreso.csv", "sessions/" + csv_name) for ln in summ["lineas"]]
        rep["resumen"] = {k: v for k, v in summ.items() if k != "lineas"}
    except Exception as e:      # noqa  (el resumen nunca debe impedir guardar el informe)
        summ = None; rep["resumen_error"] = repr(e)
    with private_open(p) as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=float)
    print("Informe:", p)
    if summ:
        print("Progreso:", append_csv(summ, os.path.join(out_dir, csv_name)), "· puntuación", summ["puntuacion"])
    return summ


def _save_drill_report(sim, rep, out_dir):
    """1.3.46: drill de calentamiento -> JSON (entreno3d_*.json) + fila en <out_dir>/entrenamiento.csv (no en
    progreso.csv: no es un procedimiento y no mezcla puntuaciones). Devuelve el resumen de la tarjeta final."""
    from endotrainer.core.storage import private_open
    from . import entrenamiento as _ent
    if getattr(sim, "alumno", None):
        rep["alumno"] = sim.alumno
    p = os.path.join(out_dir, datetime.now().strftime("entreno3d_%Y%m%d_%H%M%S_%f.json"))
    csv_p = _ent.csv_path(out_dir)
    try:
        drep = rep.get("entrenamiento_3d") or {}
        if rep.get("metricas_uniformes"):                 # 1.3.51: columnas nuevas al final de entrenamiento.csv
            drep = {**drep, "metricas_uniformes": rep["metricas_uniformes"]}
        summ = _ent.summarize(drep, _ent.read_csv(csv_p), getattr(sim, "alumno", "") or "", __version__)
        if getattr(sim, "drill_tier_forzada", False):
            summ["lineas"].append("Dificultad forzada (config/CLI): esta sesión no cuenta para subir o bajar")
        rep["resumen"] = {k: v for k, v in summ.items() if k not in ("lineas", "fila")}
    except Exception as e:  # noqa
        summ = None; rep["resumen_error"] = repr(e)
    with private_open(p) as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=float)
    print("Informe:", p)
    if summ:
        print("Entrenamiento:", _ent.append_csv(summ["fila"], csv_p), "· puntuación", summ["puntuacion"], "·", summ["estrellas"], "estrellas")
    return summ
