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
    "texto": (255, 255, 255),
    "texto2": (215, 215, 215),
}
REF_W, REF_H = 1280, 720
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
        for p in (os.path.join(FONT_DIR, f), f"/usr/share/fonts/truetype/dejavu/{f}"):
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

    def __init__(self, frame, alpha=0.25, use_pil=True):
        self.frame = frame
        self.h, self.w = frame.shape[:2]
        self.s = min(self.w / REF_W, self.h / REF_H)
        self.alpha = alpha
        self.fill_layer = np.zeros_like(frame)
        self.fill_mask = np.zeros(frame.shape[:2], np.uint8)
        self.strokes, self.texts = [], []
        self.use_pil = use_pil and HAVE_PIL

    # --- geometria relativa ---
    def pt(self, dx, dy, cx=0.5, cy=0.5):
        return int(self.w * cx + dx * self.s), int(self.h * cy + dy * self.s)

    def sc(self, v):
        return max(1, int(round(v * self.s)))

    # --- rellenos (capa unica) ---
    def fill_rect(self, p1, p2, color):
        cv2.rectangle(self.fill_layer, p1, p2, bgr(color), -1); cv2.rectangle(self.fill_mask, p1, p2, 255, -1)

    def fill_ellipse(self, c, axes, color):
        cv2.ellipse(self.fill_layer, c, axes, 0, 0, 360, bgr(color), -1)
        cv2.ellipse(self.fill_mask, c, axes, 0, 0, 360, 255, -1)

    def fill_poly(self, pts, color):
        pts = np.array(pts, np.int32)
        cv2.fillPoly(self.fill_layer, [pts], bgr(color)); cv2.fillPoly(self.fill_mask, [pts], 255)

    # --- contornos nitidos (diferidos) ---
    def rect(self, p1, p2, color, t=2):
        self.strokes.append(lambda f: cv2.rectangle(f, p1, p2, bgr(color), self.sc(t), cv2.LINE_AA))

    def ellipse(self, c, axes, color, t=2):
        self.strokes.append(lambda f: cv2.ellipse(f, c, axes, 0, 0, 360, bgr(color), self.sc(t), cv2.LINE_AA))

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
        m = self.fill_mask > 0
        if m.any():
            f[m] = cv2.addWeighted(f, 1 - self.alpha, self.fill_layer, self.alpha, 0)[m]
        for d in self.strokes:
            d(f)
        if self.texts:
            self._draw_texts(f)
        return f

    def _draw_texts(self, f):
        if self.use_pil:
            img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(img)
            for s, org, color, px, bold, anchor in self.texts:
                d.text(org, s, font=_font(px, bold), fill=PALETTE[color] if isinstance(color, str) else color,
                       stroke_width=max(1, px // 8), stroke_fill=(0, 0, 0), anchor=anchor)
            f[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        else:
            for s, (x, y), color, px, bold, anchor in self.texts:
                s = ascii_fold(s); sc = px / 30; th = 2 if bold else 1
                if anchor[0] == "m":
                    x -= cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, th)[0][0] // 2
                if anchor[1] in ("t", "a"):
                    y += px
                cv2.putText(f, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), th + 3, cv2.LINE_AA)
                cv2.putText(f, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, bgr(color), th, cv2.LINE_AA)
