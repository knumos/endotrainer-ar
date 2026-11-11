"""PROTOTIPO phys/deteccion-mordazas: tracking.jaw_robust (OFF por defecto). Frames sinteticos 1280x720 (cintas verdes mate).
OFF: identico a 1.3.24 (tracker + GraspMonitor, frame a frame). ON: una cinta perdida no cierra; una cinta que crece
(acercamiento) no cierra; cierre real si; tope de oclusion de 0,3 s contado desde el primer frame sin marcador a cualquier fps."""
import unittest
import numpy as np
import cv2

from endotrainer import shared
from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS, tracker_kwargs, robust_cfg
from endotrainer.core.grasp import GraspMonitor, OPEN, CLOSED

W, H = 1280, 720
G = shared.data()["grasp"]; HU = H / 2; MAXJ = G["max_jaw_distance"] * HU; SR = G["second_blob_min_ratio"]
GREEN = (60, 170, 60)


def frame(strips=()):
    img = np.full((H, W, 3), (40, 50, 90), np.uint8)
    for cx, cy, w, h in strips:
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2)); img[y0:y0 + h, x0:x0 + w] = GREEN
    return img


def jaws(gap=60, w=12, cx=640, drop=False):
    s = [(cx - gap / 2, 380, w, 40), (cx + gap / 2, 380, w, 40)]
    return s[:1] if drop else s


def make(robust=False, **kw):
    tr = ColorMarkerTracker({"derecha": dict(DEFAULT_MARKERS["derecha"])}, smoothing=0.0, **tracker_kwargs({"jaw_robust": robust, **kw}))
    return tr, GraspMonitor(G)


def step(tr, g, img, t):
    dets = tr.update(img, MAXJ, SR, now=t); tips = tr.tips(dets)
    ops = {k: (None if tips.get(k) is None else tr.opening_units(tr.opening.get(k), HU)) for k in tips}
    g.update(ops, tips, [], None, t, held=tr.held_hands(), stale=tr.stale_hands())
    return g.state.get("derecha")


def step_1324(tr, g, img, t):     # llamada exacta de 1.3.24 (sin stale)
    dets = tr.update(img, MAXJ, SR, now=t); tips = tr.tips(dets)
    ops = {k: (None if tips.get(k) is None else tr.opening_units(tr.opening.get(k), HU)) for k in tips}
    g.update(ops, tips, [], None, t, held=tr.held_hands())
    return g.state.get("derecha")


class Off(unittest.TestCase):
    def test_default_off(self):
        self.assertFalse(robust_cfg(None)["enabled"]); self.assertFalse(tracker_kwargs({})["robust"])
        self.assertEqual(make()[0].stale_hands(), set())

    def test_off_identical_to_1324_random(self):
        """Secuencia aleatoria (abrir, cerrar, perder una cinta, perder la mano, crecer) a 10 y 30 fps: mismos estados,
        aperturas, puntas, modos y metricas con la llamada nueva (stale) que con la de 1.3.24."""
        rng = np.random.default_rng(7)
        for fps in (10, 30):
            a, ga = make(); b, gb = make()
            kinds = rng.integers(0, 6, 400)
            for i, k in enumerate(kinds):
                img = frame({0: jaws(60), 1: jaws(60, drop=True), 2: [(640, 380, 24, 40)], 3: [], 4: [(610, 380, 15, 50)],
                             5: jaws(20)}[int(k)])
                t = i / fps
                sa = step(a, ga, img, t); sb = step_1324(b, gb, img, t)
                self.assertEqual(sa, sb, (fps, i)); self.assertEqual(a.opening, b.opening); self.assertEqual(a.state, b.state)
                self.assertEqual(a.jaw_mode, b.jaw_mode); self.assertEqual(ga.holding, gb.holding)
            self.assertEqual(ga.report(), gb.report()); self.assertEqual(a.jaw_counts, b.jaw_counts)


class On(unittest.TestCase):
    def open_ref(self, tr, g, fps, t0=0.0, n=None):
        n = n or int(0.5 * fps)
        for k in range(n):
            step(tr, g, frame(jaws(60)), t0 + k / fps)
        return t0 + n / fps

    def test_lost_tape_never_closes(self):
        for fps in (8, 10, 30):
            for w in (4, 12):
                tr, g = make(True); t = 0.0
                for k in range(int(0.5 * fps)):
                    step(tr, g, frame(jaws(60, w)), k / fps)
                t = int(0.5 * fps) / fps
                for k in range(int(2.0 * fps)):
                    st = step(tr, g, frame(jaws(60, w, drop=True)), t + k / fps)
                    self.assertNotEqual(st, CLOSED, (fps, w, k))
                self.assertEqual(g.grasps.get("derecha", 0), 0)
                # 1.3.24 (OFF) si cierra pasado jaw_hold_s 0,4 s: es el falso CERRADA que corrige el prototipo
                tr, g = make(False)
                for k in range(int(0.5 * fps)):
                    step(tr, g, frame(jaws(60, w)), k / fps)
                st = [step(tr, g, frame(jaws(60, w, drop=True)), t + k / fps) for k in range(int(2.0 * fps))]
                self.assertIn(CLOSED, st, (fps, w))

    def test_growing_single_tape_does_not_close(self):
        """Una cinta tapada y la otra 1,4x de area (acercarse ~15 %): OFF cierra (fusion por area), ON no."""
        for robust, expect in ((False, True), (True, False)):
            tr, g = make(robust); t = self.open_ref(tr, g, 30)
            st = [step(tr, g, frame([(610, 380, 14, 48)]), t + k / 30) for k in range(30)]
            self.assertEqual(CLOSED in st, expect, robust)

    def test_real_close_detected(self):
        for fps in (8, 10, 30):
            # cierre brusco (1 frame) a dos cintas juntas (~2x area): por strong_merge_ratio
            tr, g = make(True); t = self.open_ref(tr, g, fps)
            st = [step(tr, g, frame([(640, 380, 24, 40)]), t + k / fps) for k in range(int(0.5 * fps))]
            self.assertIn(CLOSED, st, fps); self.assertEqual(g.grasps.get("derecha"), 1)
            # cierre con cintas solapadas (1,4x) visto acercarse: por acercamiento
            tr, g = make(True); t = self.open_ref(tr, g, fps); n = max(1, int(round(0.2 * fps)))
            for k in range(n):
                step(tr, g, frame(jaws(60 - 34 * (k + 1) / n)), t + k / fps)
            t += n / fps
            st = [step(tr, g, frame([(640, 380, 17, 40)]), t + k / fps) for k in range(int(0.5 * fps))]
            self.assertIn(CLOSED, st, fps)
            # ya CERRADA, el blob encoge (giro): sigue CERRADA (no suelta)
            st = [step(tr, g, frame([(640, 380, 12, 40)]), t + 0.5 + k / fps) for k in range(int(1.0 * fps))]
            self.assertTrue(all(s == CLOSED for s in st), fps)

    def test_occlusion_budget_from_first_missing_frame(self):
        for fps in (8, 10, 12, 30):
            for robust in (False, True):
                tr, g = make(robust); t = self.open_ref(tr, g, fps)
                for k in range(int(0.5 * fps)):
                    step(tr, g, frame([(640, 380, 24, 40)]), t + k / fps)
                t += int(0.5 * fps) / fps
                self.assertEqual(g.state["derecha"], CLOSED)
                rel = None
                for k in range(int(3 * fps)):
                    if step(tr, g, frame([]), t + k / fps) is None:
                        rel = k / fps; break
                if robust:
                    self.assertLessEqual(rel, 0.3 + 1.0 / fps + 1e-9, fps)   # tope global 0,3 s (+ cuantizacion de 1 frame)
                else:
                    self.assertGreater(rel, 0.3 + 1.0 / fps, fps)          # 1.3.24: hold_frames + 0,3 s

    def test_reentry_single_blob_not_closed(self):
        tr, g = make(True)
        st = [step(tr, g, frame(jaws(60, drop=True)), k / 30) for k in range(10)]
        self.assertTrue(all(s is None for s in st))
        st = step(tr, g, frame(jaws(60)), 10 / 30); self.assertEqual(st, OPEN)


if __name__ == "__main__":
    unittest.main()
