"""1.3.34 (perf 1.4): HUD por ROI + cache. Mismos pixeles que v1.3.33:
- Canvas.compose (2D): mezcla de rellenos solo en la caja de la mascara y texto PIL solo en la ROI de los textos.
- HUD 3D: layout y bitmap del panel cacheados por contenido (identico a recalcular en cada frame).
- El texto de ms (3D, modo diagnostico) y el FPS (2D) se refrescan cada HUD_MS_EVERY = 4 frames."""
import importlib.util
import unittest

import cv2
import numpy as np

from endotrainer.core import drawing
from endotrainer.core.drawing import Canvas, PALETTE, _font
from endotrainer.core.hud import HUD_MS_EVERY

HAVE_PIL = drawing.HAVE_PIL


def _compose_v1333(cv):
    """Referencia: Canvas.compose de v1.3.33 (frame completo)."""
    from PIL import Image, ImageDraw
    f = cv.frame
    for layer, mask, al in ((cv.fill_layer, cv.fill_mask, cv.alpha), (cv.struct_layer, cv.struct_mask, cv.struct_alpha)):
        m = mask > 0
        if m.any():
            f[m] = cv2.addWeighted(f, 1 - al, layer, al, 0)[m]
    for cb in cv.post_fill:
        cb(f)
    for d in cv.strokes:
        d(f)
    if cv.texts:
        img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(img)
        for s, org, color, px, bold, anchor in cv.texts:
            d.text(org, s, font=_font(px, bold), fill=PALETTE[color] if isinstance(color, str) else color,
                   stroke_width=max(1, px // 8), stroke_fill=(0, 0, 0), anchor=anchor)
        f[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return f


def _scene(fr, i, rng):
    cv = Canvas(fr)
    cv.panel((0, 0), (fr.shape[1], 78)); cv.text("Hemicolectomía izquierda", (16, 12), "texto", 24, True, "lt")
    cv.text(f"FPS {30 + i % 7:4.1f}", (fr.shape[1] - 12, 12), "trayectoria", 15, True, "rt")
    cv.text("Bisel 3:00 (+90°)", (int(rng.integers(0, fr.shape[1])), int(rng.integers(0, fr.shape[0]))), "texto", 12, True, "mt")
    if i % 3 == 0:
        cv.text("borde", (fr.shape[1] - 1, fr.shape[0] - 1), "texto", 16, False, "ls"); cv.text("mm", (0, 0), "texto2", 13, False, "lt")
    if i % 4 == 0:
        cv.fill_rect((100, 100), (300, 200), "grasa"); cv.struct_line([(10, 10), (500, 400)], 6, "texto")
    if i % 5 == 0:
        cv.fill_ellipse((340, 160), (100, 50), "grasa")
    if i % 6 == 0:
        cv.text("origen no entero", (40.5, 300.25), "texto", 14, False, "ls")
    return cv


class Canvas2D(unittest.TestCase):
    @unittest.skipUnless(HAVE_PIL, "PIL no instalado")
    def test_compose_igual_a_v1333(self):
        rng = np.random.default_rng(1)
        for i in range(30):
            fr = (rng.random((360, 640, 3)) * 255).astype(np.uint8)
            s = int(rng.integers(1 << 30))
            a = _scene(fr.copy(), i, np.random.default_rng(s)).compose()
            b = _compose_v1333(_scene(fr.copy(), i, np.random.default_rng(s)))
            self.assertTrue(np.array_equal(a, b), i)

    @unittest.skipUnless(HAVE_PIL, "PIL no instalado")
    def test_roi_no_es_el_frame_completo(self):
        cv = Canvas(np.zeros((720, 1280, 3), np.uint8)); cv.text("FPS 30.0", (1268, 12), "trayectoria", 15, True, "rt")
        x0, y0, x1, y1 = cv._text_roi()
        self.assertLess((x1 - x0) * (y1 - y0), 720 * 1280 // 50)

    def test_sin_mascara_no_toca_el_frame(self):
        fr = np.full((90, 160, 3), 77, np.uint8); cv = Canvas(fr.copy(), use_pil=False)
        self.assertTrue(np.array_equal(cv.compose(), fr))


@unittest.skipUnless(importlib.util.find_spec("taichi") or importlib.util.find_spec("PIL"), "sin dependencias del HUD 3D")
class HUD3D(unittest.TestCase):
    def test_cache_igual_a_sin_cache(self):
        from endotrainer.sim3d.app3d import HUD
        rng = np.random.default_rng(7)
        words = ["Pelvis", "Grasa retirada 45%", "agarres 3 · desgarros 1 · energía 2.0s", "sim 12.3 ms  ·  render 8.1 ms",
                 "Nivel N2 · Hemicolectomía izquierda · lado DERECHA", "una línea muy larga " * 6]
        for panel in (False, True):
            a, b = HUD(panel=panel), HUD(panel=panel)
            base = (rng.random((360, 640, 3)) * 255).astype(np.uint8); prev = None
            for i in range(40):
                lines = [words[int(k)] for k in rng.integers(0, len(words), int(rng.integers(1, 9)))]
                if i % 3 == 0:
                    lines.insert(1, ("bars", "CVS:", [("A 40%", 40.0, "low"), ("B 95%", 95.0, "ok")]))
                if i % 4 == 1 and prev is not None:
                    lines = prev                                   # mismo contenido: sale de la cache
                prev = lines
                args = (lines, "PELIGRO" if i % 7 == 0 else None, (2, "x", 0.001) if i % 5 == 0 else None,
                        "Paso 2/5: diseca" if i % 2 else None)
                x, y = base.copy(), base.copy()
                a.draw(x, *args)
                b.__dict__.pop("_lay", None); b.__dict__.pop("_pcache", None); b.draw(y, *args)   # sin cache
                self.assertTrue(np.array_equal(x, y), (panel, i))

    @unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado")
    def test_ms_cada_4_frames(self):
        from endotrainer.sim3d import app3d
        self.assertEqual(HUD_MS_EVERY, 4)
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False); sim.show_dev = True
        seen = []; orig = sim.hud.draw
        sim.hud.draw = lambda img, lines, *a, **k: (seen.append(next(l for l in lines if isinstance(l, str) and l.startswith("sim "))), orig(img, lines, *a, **k))[1]
        R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
        for i in range(9):
            sim.render_ms.append(10.0 + 7 * i)                 # cambia en cada frame
            sim.frame(raw.copy(), 100.0 + i / 30, {"derecha": (160, 90)}, {"derecha": app3d.OPEN}, {"derecha": False})
        self.assertEqual(len(seen), 9)
        for k in range(9):                                       # mismo texto dentro de cada bloque de 4 frames
            self.assertEqual(seen[k], seen[k - k % 4])
        self.assertNotEqual(seen[0], seen[4])
        sim.renderer.release()


if __name__ == "__main__":
    unittest.main()
