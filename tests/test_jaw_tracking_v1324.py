"""Tracking de mordazas (v1.3.24). Caso real 10 nov 2026: grasper bien, Maryland (mordazas finas) mal.
Causas confirmadas en 1.3.23: (1) un solo blob -> apertura 0.0 -> CERRADA tras el antirrebote aunque solo se haya
perdido una mordaza; (2) MORPH_OPEN 5x5 borra una cinta de 3-4 px; (3) siempre el blob mayor (sin coherencia espacial).
Frames sinteticos 1280x720 con cintas verdes (mano derecha) sobre fondo de caja."""
import unittest
import numpy as np
import cv2

from endotrainer import shared
from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS, JAW_DEFAULTS, jaw_cfg, tracker_kwargs
from endotrainer.core.grasp import GraspMonitor, OPEN, CLOSED
from endotrainer.sim3d import app3d

W, H = 1280, 720
G = shared.data()["grasp"]; HU = H / 2; MAXJ = G["max_jaw_distance"] * HU; SR = G["second_blob_min_ratio"]
GREEN = (60, 170, 60)    # verde de cinta MATE (HSV ~60,165,170), no el verde puro saturado del modo prueba
LEGACY = {"morph_open": 5, "morph_close": 0, "second_min_area": 40, "max_area_frac": 0, "max_jump_frac": 0.25,
          "merge_ratio": 1.25, "hold_s": 0.4}


def frame(strips=(), blobs=()):
    """strips: (cx, cy, ancho_px, alto_px) rectangulos verdes (cinta de una mordaza); blobs: (cx, cy, r) circulos verdes."""
    img = np.full((H, W, 3), (40, 50, 90), np.uint8)
    for cx, cy, w, h in strips:
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        img[y0:y0 + h, x0:x0 + w] = GREEN
    for cx, cy, r in blobs:
        cv2.circle(img, (int(cx), int(cy)), int(r), GREEN, -1)
    return img


def maryland(cx=640, cy=380, gap=60, w=4, h=40):
    """Dos cintas finas (una por mordaza) separadas gap px (centro a centro)."""
    return [(cx - gap / 2, cy, w, h), (cx + gap / 2, cy, w, h)]


def tracker(**jaw):
    return ColorMarkerTracker({"derecha": dict(DEFAULT_MARKERS["derecha"])}, smoothing=0.0, jaw={**JAW_DEFAULTS, "tip_mode": "centroide", **jaw})   # 1.3.49: estas pruebas miden el CENTROIDE (la punta distal es nueva por defecto)


def step(tr, g, img, t):
    dets = tr.update(img, MAXJ, SR, now=t)
    tips = tr.tips(dets)
    ops = {k: (None if tips.get(k) is None else tr.opening_units(tr.opening.get(k), HU)) for k in tips}
    g.update(ops, tips, [], None, t, held=tr.held_hands())
    return g.state.get("derecha")


class Morphology(unittest.TestCase):
    def test_morph_keeps_thin_strip(self):
        for w in (3, 4):
            img = frame([(640, 380, w, 40)])
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            r = DEFAULT_MARKERS["derecha"]
            self.assertGreater(cv2.countNonZero(tracker().mask(hsv, r)), 0.8 * w * 40, w)
            self.assertEqual(cv2.countNonZero(tracker(**LEGACY).mask(hsv, r)), 0, w)   # causa 2: 5x5 la borraba

    def test_thin_two_blob_open(self):
        tr = tracker(); tr.update(frame(maryland(w=4)), MAXJ, SR, now=0.0)
        self.assertEqual(tr.jaw_blobs["derecha"], 2); self.assertEqual(tr.jaw_mode["derecha"], "dos")
        self.assertAlmostEqual(tr.opening["derecha"], 60, delta=3)
        self.assertLess(abs(tr.state["derecha"][0] - 640) + abs(tr.state["derecha"][1] - 380), 3)

    def test_thin_strip_after_gaussian_blur_legacy_lost(self):
        """Con la canalizacion de 1.3.23 (OPEN 5x5) la Maryland de 3-4 px no se detecta en absoluto."""
        for w in (3, 4):
            tr = tracker(**LEGACY); tr.update(frame(maryland(w=w)), MAXJ, SR, now=0.0)
            self.assertIsNone(tr.jaw_blobs["derecha"], w)

    def test_three_px_pair_counts_together(self):
        """Cintas de 3 x 40 px (~78 px cada una tras el filtro) < min_area 80: la pareja junta si cuenta; una sola no."""
        tr = tracker(); tr.update(frame(maryland(w=3)), MAXJ, SR, now=0.0)
        self.assertEqual(tr.jaw_blobs["derecha"], 2)
        tr = tracker(); tr.update(frame([maryland(w=3)[0]]), MAXJ, SR, now=0.0)
        self.assertIsNone(tr.jaw_blobs["derecha"])
        tr = tracker(); tr.update(frame(maryland(w=3, h=12)), MAXJ, SR, now=0.0)   # 2 x ~20 px < 80: ruido, no pinza
        self.assertIsNone(tr.jaw_blobs["derecha"])

    def test_config_keys(self):
        self.assertEqual(jaw_cfg({}), JAW_DEFAULTS)
        c = jaw_cfg({"jaw_morph_open": 5, "jaw_morph_close": 0, "jaw_hold_s": "0.2"})
        self.assertEqual((c["morph_open"], c["morph_close"], c["hold_s"]), (5, 0, 0.2))
        self.assertEqual(tracker_kwargs({"jaw_merge_ratio": 1.5})["jaw"]["merge_ratio"], 1.5)
        self.assertEqual(JAW_DEFAULTS["morph_open"], 3); self.assertEqual(JAW_DEFAULTS["morph_close"], 3)


class ClosedVsLost(unittest.TestCase):
    def open_then(self, tr, g, t=0.0, n=4):
        for i in range(n):
            self.assertEqual(step(tr, g, frame(maryland()), t + 0.1 * i), OPEN)
        return t + 0.1 * n

    def test_one_jaw_lost_holds_state(self):
        tr, g = tracker(), GraspMonitor(G)
        t = self.open_then(tr, g); op0 = tr.opening["derecha"]
        one = [maryland()[0]]
        for i in range(4):                       # 0,0-0,3 s con una sola cinta: > antirrebote (0,08 s) y sigue ABIERTA
            self.assertEqual(step(tr, g, frame(one), t + 0.1 * i), OPEN)
            self.assertEqual(tr.jaw_mode["derecha"], "retenida"); self.assertTrue(tr.jaw_held["derecha"])
            self.assertEqual(tr.opening["derecha"], op0)
            self.assertEqual(tr.pair_reason["derecha"], "sin_segundo")
        self.assertNotIn("derecha", g._pending)
        self.assertEqual(g.grasps.get("derecha", 0), 0)
        self.assertEqual(tr.jaw_counts["derecha"]["retenida"], 4)

    def test_hold_is_bounded_then_falls_back(self):
        tr, g = tracker(hold_s=0.4), GraspMonitor(G)
        t = self.open_then(tr, g); one = [maryland()[0]]
        states = [step(tr, g, frame(one), t + 0.1 * i) for i in range(9)]
        self.assertEqual(states[:5], [OPEN] * 5)           # 0-0,4 s retenida
        self.assertEqual(tr.jaw_mode["derecha"], "agotada")
        self.assertEqual(states[-1], CLOSED)               # despues: como 1.3.23 (apertura 0 + antirrebote)
        self.assertEqual(tr.opening["derecha"], 0.0)

    def test_merged_closed_tapes_close(self):
        tr, g = tracker(), GraspMonitor(G)
        t = self.open_then(tr, g)
        merged = [(638, 380, 4, 40), (642, 380, 4, 40)]   # cintas juntas: un blob de ~8 x 40 (2 x una cinta)
        states = [step(tr, g, frame(merged), t + 0.05 * i) for i in range(4)]
        self.assertEqual(tr.jaw_blobs["derecha"], 1); self.assertEqual(tr.jaw_mode["derecha"], "fusion")
        self.assertEqual(states[-1], CLOSED); self.assertEqual(g.grasps["derecha"], 1)
        self.assertFalse(tr.jaw_held["derecha"])

    def test_reopen_after_hold_uses_real_measure(self):
        tr, g = tracker(), GraspMonitor(G)
        t = self.open_then(tr, g)
        step(tr, g, frame([maryland()[0]]), t)
        self.assertEqual(step(tr, g, frame(maryland(gap=70)), t + 0.1), OPEN)
        self.assertEqual(tr.jaw_mode["derecha"], "dos"); self.assertAlmostEqual(tr.opening["derecha"], 70, delta=3)

    def test_no_reference_keeps_legacy(self):
        """Sin haber visto nunca 2 cintas (marcador unico o arranca cerrada): apertura 0, como 1.3.23."""
        tr, g = tracker(), GraspMonitor(G)
        self.assertEqual(step(tr, g, frame([(640, 380, 8, 40)]), 0.0), CLOSED)
        self.assertEqual(tr.jaw_mode["derecha"], "sin_referencia")

    def test_small_second_strip_pairs(self):
        """Mordaza Maryland parcialmente tapada (cinta de 4 x 14 px, ~35 px tras el filtro) junto a la otra entera
        (4 x 40, ~117 px): se empareja; con el minimo fijo de 1.3.23 (min_area/2 = 40 px) era segundo_pequeno."""
        img = frame([(610, 380, 4, 40), (670, 380, 4, 14)])
        tr = tracker(); tr.update(img, MAXJ, SR, now=0.0)
        self.assertEqual(tr.jaw_blobs["derecha"], 2, tr.blobs)
        tr2 = tracker(second_min_area=40); tr2.update(img, MAXJ, SR, now=0.0)
        self.assertEqual(tr2.pair_reason["derecha"], "segundo_pequeno")


class SpatialCoherence(unittest.TestCase):
    def test_far_distractor_ignored(self):
        tr = tracker(); tr.update(frame(maryland()), MAXJ, SR, now=0.0)
        big = (150, 120, 25)                                   # objeto verde mayor y lejos (otra cosa del color)
        for i in range(3):
            tr.update(frame(maryland(), [big]), MAXJ, SR, now=0.1 * (i + 1))
            self.assertLess(abs(tr.state["derecha"][0] - 640) + abs(tr.state["derecha"][1] - 380), 3)
            self.assertEqual(tr.jaw_blobs["derecha"], 2)
        self.assertEqual(tr.jaw_counts["derecha"]["reenganche"], 0)

    def test_first_frame_takes_largest(self):
        tr = tracker(); tr.update(frame(maryland(), [(150, 120, 25)]), MAXJ, SR, now=0.0)
        self.assertLess(abs(tr.state["derecha"][0] - 150), 3)

    def test_reacquire_when_nothing_near(self):
        tr = tracker(); tr.update(frame(maryland()), MAXJ, SR, now=0.0)
        tr.update(frame(maryland(cx=200, cy=150)), MAXJ, SR, now=0.1)    # salto > 0,25 x altura: se re-engancha
        self.assertLess(abs(tr.state["derecha"][0] - 200), 3)
        self.assertEqual(tr.jaw_counts["derecha"]["reenganche"], 1)

    def test_max_area_guard(self):
        img = frame(maryland()); img[0:300, 0:300] = GREEN               # 90 000 px > 5 % de la imagen: no es cinta
        tr = tracker(); tr.update(img, MAXJ, SR, now=0.0)
        self.assertLess(abs(tr.state["derecha"][0] - 640), 3)
        self.assertEqual(tr.jaw_counts["derecha"]["descartado_grande"], 1)


class GraspHeld(unittest.TestCase):
    def test_held_does_not_touch_debounce_or_state(self):
        g = GraspMonitor(G)
        g.update({"derecha": 0.1}, {}, [], None, 0.0); self.assertEqual(g.state["derecha"], OPEN)
        g.update({"derecha": 0.02}, {}, [], None, 0.1); t0 = g._pending["derecha"]
        g.update({"derecha": 0.02}, {}, [], None, 0.15, held={"derecha"})
        self.assertEqual(g.state["derecha"], OPEN); self.assertEqual(g._pending["derecha"], t0)
        g.update({"derecha": 0.1}, {}, [], None, 0.3, held={"derecha"})       # retenida: no reabre ni cancela
        self.assertEqual(g._pending["derecha"], t0)
        g.update({"derecha": 0.02}, {}, [], None, 0.35); self.assertEqual(g.state["derecha"], CLOSED)

    def test_held_closed_accumulates_time(self):
        g = GraspMonitor({**G, "close_debounce_s": 0.0})
        g.update({"derecha": 0.1}, {}, [], None, 0.0); g.update({"derecha": 0.0}, {}, [], None, 0.1)
        g.update({"derecha": 0.0}, {}, [], None, 0.3, held={"derecha"})
        self.assertEqual(g.state["derecha"], CLOSED); self.assertAlmostEqual(g.closed_time["derecha"], 0.2)

    def test_held_without_state_is_ignored(self):
        g = GraspMonitor(G)
        g.update({"derecha": 0.0}, {}, [], None, 0.0, held={"derecha"})       # sin estado previo: se procesa normal
        self.assertEqual(g.state["derecha"], CLOSED)


class SessionReport(unittest.TestCase):
    def test_report_counts(self):
        sim = app3d.Sim3D.__new__(app3d.Sim3D)
        sim.h = H; sim._jaw_diag = {}
        sim.tracker = tracker(); sim.grasp = GraspMonitor(G)
        seq = [frame(maryland())] * 3 + [frame([maryland()[0]])] * 2 + [frame([(638, 380, 4, 40), (642, 380, 4, 40)])] * 2
        for i, img in enumerate(seq):
            dets = sim.tracker.update(img, MAXJ, SR, now=0.1 * i); tips = sim.tracker.tips(dets)
            ops = {k: sim.tracker.opening_units(sim.tracker.opening.get(k), HU) for k in tips}
            sim.grasp.update(ops, tips, [], None, 0.1 * i, held=sim.tracker.held_hands()); sim._jaw_stats(ops)
        r = sim.jaw_report()["derecha"]
        self.assertEqual(r["dos_blobs"], 3); self.assertEqual(r["un_blob"], 4)
        self.assertEqual(r["frames_apertura_retenida"], 2); self.assertEqual(r["frames_cierre_fusion"], 2)
        self.assertEqual(r["frames_retencion_agotada"], 0); self.assertAlmostEqual(r["apertura_retenida_pct"], 28.6)
        self.assertEqual(r["un_blob_motivo"], {"sin_segundo": 4})
        self.assertGreater(r["area_cinta_ref_px"], 100)
        lines = "\n".join(sim.debug_lines())
        self.assertIn("cintas juntas", lines)


if __name__ == "__main__":
    unittest.main()
