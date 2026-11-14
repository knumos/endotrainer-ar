"""Lienzo de overlay: colores por nombre (RGB -> BGR centralizado), coordenadas relativas,
rellenos translucidos en UNA capa con un solo blend, contornos nitidos encima y texto con acentos (PIL)."""
import os
import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    HAVE_PIL = True
except ImportError:  # fallback ASCII
    HAVE_PIL = False

# Semantica de color comun a todos los modos (RGB)
PALETTE = {
    "trayectoria": (40, 220, 90),    # verde: trayectoria / zona segura
    "objetivo": (255, 210, 0),       # amarillo: objetivos (puntos, estaciones, margen)
    "peligro": (240, 40, 40),        # rojo: estructura critica / conflicto
    "referencia": (60, 170, 255),    # azul: referencia anatomica / plataforma / campo
    "siguiente": (255, 0, 220),      # magenta: siguiente paso
    "hecho": (150, 150, 150),        # gris: pasos completados
    "arteria": (225, 45, 55),
    "vena": (60, 110, 235),
    "nervio": (255, 235, 140),
    "ureter": (245, 240, 230),
    "bronquio": (200, 230, 255),
    "ligamento": (205, 200, 185),
    "nogo": (255, 120, 140),
    "grasa": (238, 205, 120),
    "mano_izq": (0, 230, 255),
    "mano_der": (40, 230, 60),
    "texto": (255, 255, 255),
    "texto2": (215, 215, 215),
}
REF_W, REF_H = 1280, 720
try:  # colores compartidos con la version web
    from endotrainer import shared as _shared
    PALETTE.update({k: tuple(v) for k, v in _shared.data()["colors_rgb"].items()})
except Exception:
    pass
FONT_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "fonts")
_font_cache = {}


def bgr(name):
    r, g, b = PALETTE[name] if isinstance(name, str) else name
    return (b, g, r)


def set_palette(overrides):
    for k, v in (overrides or {}).items():
        PALETTE[k] = tuple(v)


def _font(size, bold):
    key = (size, bold)
    if key not in _font_cache:
        f = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        win_f = "segoeuib.ttf" if bold else "segoeui.ttf"
        mac_f = "Arial Bold.ttf" if bold else "Arial.ttf"
        for p in (os.path.join(FONT_DIR, f), f"/usr/share/fonts/truetype/dejavu/{f}",
                  f"C:/Windows/Fonts/{win_f}", f"/System/Library/Fonts/Supplemental/{mac_f}"):
            if os.path.exists(p):
                _font_cache[key] = ImageFont.truetype(p, size); break
        else:
            _font_cache[key] = ImageFont.load_default()
    return _font_cache[key]


def ascii_fold(s):
    import unicodedata
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


class Canvas:
    """Coordenadas: pt(dx, dy) = desplazamiento en pixeles de referencia 1280x720 desde un centro relativo."""

    def __init__(self, frame, alpha=0.25, use_pil=True, T=None, struct_alpha=None):
        from .geometry import Transform
        self.frame = frame
        self.h, self.w = frame.shape[:2]
        self.T = T or Transform(self.w, self.h)
        self.s = min(self.w / REF_W, self.h / REF_H)   # escala de UI (texto, grosores), sin escala de modo
        self.alpha = alpha
        self.struct_alpha = min(0.95, alpha * 2.6) if struct_alpha is None else struct_alpha
        self.struct_layer = np.zeros_like(frame)
        self.struct_mask = np.zeros(frame.shape[:2], np.uint8)
        self.post_fill = []   # callbacks(frame) tras el blend y antes de contornos/texto (p.ej. capa de grasa)
        self.fill_layer = np.zeros_like(frame)
        self.fill_mask = np.zeros(frame.shape[:2], np.uint8)
        self.strokes, self.texts = [], []
        self.use_pil = use_pil and HAVE_PIL

    # --- geometria relativa ---
    def pt(self, dx, dy):
        """Desplazamiento en px de referencia (1280x720) desde el centro, via la Transform comun."""
        return self.T.to_px(dx / 360.0, dy / 360.0)

    def ptn(self, x, y):
        return self.T.to_px(x, y)

    # --- formas en coordenadas de referencia (rotan/escalan con la Transform) ---
    def rect_poly(self, a, b):
        return np.array([self.pt(a[0], a[1]), self.pt(b[0], a[1]), self.pt(b[0], b[1]), self.pt(a[0], b[1])], np.int32)

    def ref_ellipse(self, c_ref, axes_ref, color, t=2, fill=False):
        c = self.pt(*c_ref); ax = (max(1, int(axes_ref[0] * self.T.s)), max(1, int(axes_ref[1] * self.T.s)))
        if fill:
            self.fill_ellipse(c, ax, color, self.T.rot_deg)
        else:
            self.ellipse(c, ax, color, t, self.T.rot_deg)

    # --- capa de estructuras (un solo blend, mas opaca) ---
    def struct_line(self, pts, wpx, color, closed=False):
        a = np.asarray(pts, np.int32)
        cv2.polylines(self.struct_layer, [a], closed, bgr(color), max(1, wpx), cv2.LINE_AA)
        cv2.polylines(self.struct_mask, [a], closed, 255, max(1, wpx))

    def struct_circle(self, c, rpx, color):
        cv2.circle(self.struct_layer, c, rpx, bgr(color), -1, cv2.LINE_AA); cv2.circle(self.struct_mask, c, rpx, 255, -1)

    def circle_px(self, c, rpx, color, t=-1):
        self.strokes.append(lambda f: cv2.circle(f, c, max(1, rpx), bgr(color), t, cv2.LINE_AA))

    def sc(self, v):
        return max(1, int(round(v * self.s)))

    # --- rellenos (capa unica) ---
    def fill_rect(self, p1, p2, color):
        cv2.rectangle(self.fill_layer, p1, p2, bgr(color), -1); cv2.rectangle(self.fill_mask, p1, p2, 255, -1)

    def fill_ellipse(self, c, axes, color, angle=0):
        cv2.ellipse(self.fill_layer, c, axes, angle, 0, 360, bgr(color), -1)
        cv2.ellipse(self.fill_mask, c, axes, angle, 0, 360, 255, -1)

    def fill_poly(self, pts, color):
        pts = np.array(pts, np.int32)
        cv2.fillPoly(self.fill_layer, [pts], bgr(color)); cv2.fillPoly(self.fill_mask, [pts], 255)

    # --- contornos nitidos (diferidos) ---
    def rect(self, p1, p2, color, t=2):
        self.strokes.append(lambda f: cv2.rectangle(f, p1, p2, bgr(color), self.sc(t), cv2.LINE_AA))

    def ellipse(self, c, axes, color, t=2, angle=0):
        self.strokes.append(lambda f: cv2.ellipse(f, c, axes, angle, 0, 360, bgr(color), self.sc(t), cv2.LINE_AA))

    def polyline(self, pts, color, t=2, closed=False):
        a = np.array(pts, np.int32)
        self.strokes.append(lambda f: cv2.polylines(f, [a], closed, bgr(color), self.sc(t), cv2.LINE_AA))

    def circle(self, c, r, color, t=-1):
        self.strokes.append(lambda f: cv2.circle(f, c, self.sc(r), bgr(color), -1 if t < 0 else self.sc(t), cv2.LINE_AA))

    def text(self, s, org, color="texto", size=16, bold=False, anchor="ls"):
        """org en pixeles de frame; size en px de referencia (escala con el frame)."""
        self.texts.append((s, org, color, max(8, int(size * self.s)), bold, anchor))

    def text_size(self, s, size=16, bold=False):
        px = max(8, int(size * self.s))
        if self.use_pil:
            b = _font(px, bold).getbbox(s); return b[2] - b[0], px
        (tw, th), _ = cv2.getTextSize(ascii_fold(s), cv2.FONT_HERSHEY_SIMPLEX, px / 30, 1); return tw, px

    def panel(self, p1, p2, alpha=0.55):
        """Panel oscuro detras de texto (leyenda/HUD)."""
        x1, y1 = max(p1[0], 0), max(p1[1], 0); x2, y2 = min(p2[0], self.w), min(p2[1], self.h)
        self.strokes.insert(0, lambda f: f.__setitem__((slice(y1, y2), slice(x1, x2)),
                            (f[y1:y2, x1:x2] * (1 - alpha)).astype(np.uint8)))

    # --- composicion final ---
    def compose(self):
        f = self.frame
        for layer, mask, al in ((self.fill_layer, self.fill_mask, self.alpha),
                                (self.struct_layer, self.struct_mask, self.struct_alpha)):
            # 1.3.34 (perf 1.4): mezcla solo en la caja de la mascara (mismos pixeles que mezclar el frame completo)
            x, y, bw, bh = cv2.boundingRect(mask)
            if bw and bh:
                fr, m = f[y:y + bh, x:x + bw], mask[y:y + bh, x:x + bw] > 0
                fr[m] = cv2.addWeighted(fr, 1 - al, layer[y:y + bh, x:x + bw], al, 0)[m]
        for cb in self.post_fill:
            cb(f)
        for d in self.strokes:
            d(f)
        if self.texts:
            self._draw_texts(f)
        return f

    TEXT_ROI_PAD = 4

    def _text_roi(self):
        """Caja (x0, y0, x1, y1) en el frame que contiene todos los textos PIL (None si ninguno cae dentro). Si algun
        origen no es entero (el desplazamiento cambiaria el rasterizado) o falla textbbox: el frame completo."""
        x0 = y0 = 1 << 30; x1 = y1 = -(1 << 30); p = self.TEXT_ROI_PAD
        try:
            d = ImageDraw.Draw(Image.new("L", (1, 1)))
            for s, org, color, px, bold, anchor in self.texts:
                if not all(float(v).is_integer() for v in org):
                    return 0, 0, self.w, self.h
                b = d.textbbox(org, s, font=_font(px, bold), anchor=anchor, stroke_width=max(1, px // 8))
                x0, y0, x1, y1 = min(x0, b[0]), min(y0, b[1]), max(x1, b[2]), max(y1, b[3])
        except Exception:  # noqa
            return 0, 0, self.w, self.h
        x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(self.w, x1 + p), min(self.h, y1 + p)
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

    def _draw_texts(self, f):
        if self.use_pil:
            # 1.3.34 (perf 1.4): solo la ROI que cubre los textos (union de sus cajas con trazo + margen) pasa a PIL y
            # vuelve; antes se convertia el frame completo dos veces. Origen entero desplazado: mismos pixeles.
            roi = self._text_roi()
            if roi is None:
                return
            x0, y0, x1, y1 = roi
            sub = f[y0:y1, x0:x1]
            img = Image.fromarray(cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(img)
            for s, org, color, px, bold, anchor in self.texts:
                d.text((org[0] - x0, org[1] - y0), s, font=_font(px, bold), fill=PALETTE[color] if isinstance(color, str) else color,
                       stroke_width=max(1, px // 8), stroke_fill=(0, 0, 0), anchor=anchor)
            sub[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        else:
            for s, (x, y), color, px, bold, anchor in self.texts:
                s = ascii_fold(s); sc = px / 30; th = 2 if bold else 1
                if anchor[0] == "m":
                    x -= cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, th)[0][0] // 2
                if anchor[1] in ("t", "a"):
                    y += px
                cv2.putText(f, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), th + 3, cv2.LINE_AA)
                cv2.putText(f, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, bgr(color), th, cv2.LINE_AA)
