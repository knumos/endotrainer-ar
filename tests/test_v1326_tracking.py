"""1.3.26: fix C (dos cintas muy separadas no son CERRADA, solo con jaw_robust), area del blob cerrado de la tecla j
(solo jaw_robust; ficheros viejos sin la clave) y metricas de calidad del tracking (solo informe)."""
import unittest
import numpy as np

from endotrainer import shared
from endotrainer.tracking.color_marker import (ColorMarkerTracker, DEFAULT_MARKERS, tracker_kwargs, robust_cfg,
                                               closed_area_cfg)
from endotrainer.tracking.quality import TrackingQuality
from endotrainer.core.grasp import GraspMonitor, OPEN, CLOSED

W, H = 1280, 720
G = shared.data()["grasp"]; HU = H / 2; MAXJ = G["max_jaw_distance"] * HU; SR = G["second_blob_min_ratio"]
GREEN = (60, 170, 60)


def frame(strips=(), h=H, w=W):
    img = np.full((h, w, 3), (40, 50, 90), np.uint8)
    for cx, cy, sw, sh in strips:
        x0, y0 = int(round(cx - sw / 2)), int(round(cy - sh / 2)); img[y0:y0 + sh, x0:x0 + sw] = GREEN
    return img


def jaws(gap=60, w=12, cx=640, cy=380, sh=40):
    return [(cx - gap / 2, cy, w, sh), (cx + gap / 2, cy, w, sh)]


def make(robust=False, **kw):
    tr = ColorMarkerTracker({"derecha": dict(DEFAULT_MARKERS["derecha"])}, smoothing=0.0, **tracker_kwargs({"jaw_robust": robust, "jaw_second_far_size_mult": 0.0, **kw}))   # 1.3.48: limite fijo (el escalado es nuevo)
    return tr, GraspMonitor(G)


def step(tr, g, img, t, maxj=MAXJ, hu=HU, q=None):
    dets = tr.update(img, maxj, SR, now=t); tips = tr.tips(dets)
    ops = {k: (None if tips.get(k) is None else tr.opening_units(tr.opening.get(k), hu)) for k in tips}
    g.update(ops, tips, [], None, t, held=tr.held_hands(), stale=tr.stale_hands())
    if q is not None:
        q.update(tr, g, t)
    return g.state.get("derecha")


def wide_open_run(robust, gap, fps=30, n=60, h=H, w=W, scale=1.0):
    """10 frames abierta normal y luego la pinza muy abierta (separacion gap px). Devuelve los estados tras abrir."""
    tr, g = make(robust); out = []
    maxj = G["max_jaw_distance"] * h / 2
    for k in range(n):
        gp = (60 if k < 10 else gap) * scale
        st = step(tr, g, frame(jaws(gp, int(12 * scale), w // 2, int(380 * scale), int(40 * scale)), h, w), k / fps, maxj, h / 2)
        if k >= 10:
            out.append(st)
    return out, tr


class FixC(unittest.TestCase):
    def test_off_still_closes_like_1324(self):
        """OFF = 1.3.24/1.3.25: con 115 y 140 px (> 108 px a 720p) acaba en CERRADA (~0,53 s). Sin cambios."""
        for gap in (115, 140):
            st, tr = wide_open_run(False, gap)
            self.assertIn(CLOSED, st, gap); self.assertEqual(tr.pair_reason["derecha"], "segundo_lejos")

    def test_on_never_closes_wide_open(self):
        for fps in (8, 10, 30):
            for gap in (115, 140, 200):
                st, tr = wide_open_run(True, gap, fps=fps)
                self.assertNotIn(CLOSED, st, (fps, gap)); self.assertEqual(tr.jaw_mode["derecha"], "lejos")
                self.assertEqual(st[-1], OPEN)                  # tras la retencion: ABIERTA saturada
                self.assertGreater(tr.robust_counts["derecha"]["lejos_abierta"], 0)

    def test_relative_to_frame_size(self):
        """Mismo caso escalado a 480p: el limite es relativo a la altura (no px absolutos)."""
        st, _ = wide_open_run(True, 140, h=480, w=854, scale=480 / 720)
        self.assertNotIn(CLOSED, st)
        st_off, _ = wide_open_run(False, 140, h=480, w=854, scale=480 / 720)
        self.assertIn(CLOSED, st_off)

    def test_holds_last_state_first(self):
        """Primero se retiene el estado previo (mano en held_hands), sin tocar el antirrebote."""
        tr, g = make(True)
        for k in range(10):
            step(tr, g, frame(jaws(60)), k / 30)
        step(tr, g, frame(jaws(140)), 10 / 30)
        self.assertEqual(tr.jaw_mode["derecha"], "lejos"); self.assertIn("derecha", tr.held_hands())
        self.assertEqual(g.state["derecha"], OPEN)

    def test_dissimilar_far_blob_not_a_jaw(self):
        """Un blob ajeno lejano de area muy distinta no activa fix C (sigue la regla del prototipo: sin dato, no CERRADA)."""
        tr, g = make(True); st = []
        for k in range(10):
            step(tr, g, frame(jaws(60)), k / 30)
        for k in range(10, 40):
            st.append(step(tr, g, frame([(570, 380, 12, 40), (900, 380, 40, 60)]), k / 30))
        self.assertNotEqual(tr.jaw_mode["derecha"], "lejos"); self.assertNotIn(CLOSED, st)

    def test_too_far_not_a_jaw(self):
        """Mas alla de far_max_mult x max_jaw_distance no es la otra mordaza."""
        st, tr = wide_open_run(True, 2.2 * MAXJ)
        self.assertNotEqual(tr.jaw_mode["derecha"], "lejos"); self.assertNotIn(CLOSED, st)

    def test_far_pair_can_be_disabled(self):
        tr, g = make({"far_pair": False}); st = []
        for k in range(10):
            step(tr, g, frame(jaws(60)), k / 30)
        for k in range(10, 40):
            st.append(step(tr, g, frame(jaws(140)), k / 30))
        self.assertNotEqual(tr.jaw_mode["derecha"], "lejos"); self.assertNotIn(CLOSED, st)


class ClosedArea(unittest.TestCase):
    def test_cfg_backward_compatible(self):
        self.assertEqual(closed_area_cfg(None), {}); self.assertEqual(closed_area_cfg("x"), {})
        self.assertEqual(closed_area_cfg({"derecha": "900", "izquierda": None, "x": -1}), {"derecha": 900.0})
        self.assertEqual(tracker_kwargs({})["closed_area"], None)
        tr = ColorMarkerTracker(**tracker_kwargs({}))     # config sin la clave (ficheros anteriores a 1.3.26)
        self.assertEqual(tr.closed_area, {})

    def _abrupt(self, robust, closed_area=None):
        """Abierta y luego cierre brusco a cintas solapadas (1,4x de area) sin acercamiento visto."""
        kw = {} if closed_area is None else {"jaw_closed_area_px": {"derecha": closed_area}}
        tr, g = make(robust, **kw); st = []
        for k in range(15):
            step(tr, g, frame(jaws(80)), k / 30)
        for k in range(15, 45):
            st.append(step(tr, g, frame([(640, 380, 17, 40)]), k / 30))
        return st, tr

    def test_on_without_closed_area_misses_abrupt_close(self):
        st, _ = self._abrupt(True)
        self.assertNotIn(CLOSED, st)                     # coste conocido del prototipo (informe 4)

    def test_on_with_closed_area_detects_abrupt_close(self):
        st, tr = self._abrupt(True, closed_area=12 * 40 * 1.45)
        self.assertEqual(st[-1], CLOSED); self.assertGreater(tr.robust_counts["derecha"]["fusion_area_cerrada"], 0)

    def test_off_ignores_closed_area(self):
        a, _ = self._abrupt(False); b, _ = self._abrupt(False, closed_area=12 * 40 * 1.45)
        self.assertEqual(a, b)

    def test_j_step_captures_closed_area(self):
        from types import SimpleNamespace
        from endotrainer.core.app import jaw_calibration_step
        tr, g = make(False)
        st = SimpleNamespace(jaw_cal=None, jaw_cal_closed=None, msg="", tracker=tr, grasp=g, hand_names={}, openings={})
        jaw_calibration_step(st)                          # 1) pide cerrar
        step(tr, g, frame([(640, 380, 24, 40)]), 0.0)    # blob unico (cerrada)
        st.openings = {"derecha": 0.0}
        jaw_calibration_step(st)                          # 2) guarda cerrada (apertura + area)
        self.assertAlmostEqual(st.jaw_cal_closed_area["derecha"], tr.area_total["derecha"])
        step(tr, g, frame(jaws(80)), 0.1); st.openings = {"derecha": 80 / HU}
        jaw_calibration_step(st)                          # 3) abierta: umbrales + area cerrada en el tracker
        self.assertIn("derecha", tr.closed_area); self.assertIn("derecha", g.thr)


class Quality(unittest.TestCase):
    def test_report_fields(self):
        tr, g = make(False); q = TrackingQuality(); t = 0.0
        seq = [jaws(60)] * 20 + [jaws(60)[:1]] * 30 + [[]] * 10 + [jaws(60)] * 20
        for k, s in enumerate(seq):
            step(tr, g, frame(s), k / 30, q=q)
        r = q.report({"color_hsv": {"medio": 1.0, "p95": 2.0}})
        m = r["por_mano"]["derecha"]
        self.assertEqual(r["frames"], len(seq)); self.assertIn("etapas_ms", r)
        self.assertAlmostEqual(sum(m["blobs_pct"].values()), 100.0, delta=0.2)
        self.assertGreater(m["blobs_pct"]["0"], 0); self.assertGreater(m["blobs_pct"]["1"], 0)
        self.assertGreaterEqual(m["retenciones"], 1); self.assertGreaterEqual(m["retenciones_agotadas"], 1)
        self.assertGreaterEqual(m["cierres_sospechosos"], 1)   # OFF: cinta perdida -> agotada -> CERRADA (1.3.24)
        self.assertGreaterEqual(m["oclusiones"], 1)
        self.assertIsNotNone(m["cambios_estado_por_min"])
        self.assertNotIn("aruco_marcadores_medio", r)

    def test_aruco_counts(self):
        tr, g = make(False); q = TrackingQuality()
        for k, n in enumerate([4, 4, 2, 3, 0]):
            q.update(tr, g, k / 30, n)
        r = q.report()
        self.assertEqual(r["aruco_marcadores_medio"], 2.6); self.assertEqual(r["aruco_3_o_mas_pct"], 60.0)

    def test_does_not_change_tracking(self):
        tr1, g1 = make(False); tr2, g2 = make(False); q = TrackingQuality()
        rng = np.random.default_rng(3)
        for k in range(120):
            s = [jaws(60), jaws(20), jaws(60)[:1], [], [(640, 380, 24, 40)]][int(rng.integers(0, 5))]
            a = step(tr1, g1, frame(s), k / 10, q=q); b = step(tr2, g2, frame(s), k / 10)
            self.assertEqual(a, b)
        self.assertEqual(g1.report(), g2.report())

    def test_2d_session_report_has_quality(self):
        from endotrainer.core.session import Session
        from types import SimpleNamespace
        tr, g = make(False); q = TrackingQuality(); step(tr, g, frame(jaws(60)), 0.0, q=q)
        st = SimpleNamespace(modes={}, mode=0, grasp=g, bevel=0, horizon_lock=False, tq=q, tracker=tr)
        alerts = SimpleNamespace(invasions=0, per_structure={}, collisions=0)
        rep = Session().report(st, alerts, now=1.0)
        self.assertIn("calidad_tracking", rep); self.assertIn("pinza", rep)


import importlib.util
SIM = importlib.util.find_spec("taichi") is not None


@unittest.skipUnless(SIM, "taichi no disponible")
class Quality3D(unittest.TestCase):
    def test_3d_report_has_quality(self):
        import json, cv2
        from endotrainer.sim3d.app3d import Sim3D
        sim = Sim3D(640, 360, "test", "cpu", {}, procedure="pelvis", verbose=False)
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None); sim.mouse["enabled"] = False
        img = np.full((360, 640, 3), (70, 80, 110), np.uint8)
        cv2.rectangle(img, (300, 200), (315, 230), (230, 200, 0), -1)
        for i in range(5):
            sim.frame(img, i / 30)
        q = json.loads(json.dumps(sim.report(), default=float))["tracking"]["calidad_tracking"]
        self.assertEqual(q["frames"], 5); self.assertFalse(q["jaw_robust"]); self.assertEqual(q["area_cerrada_px"], {})
        self.assertEqual(q["por_mano"]["izquierda"]["cinta_detectada_pct"], 100.0)
        self.assertEqual(q["por_mano"]["derecha"]["blobs_pct"]["0"], 100.0)
        self.assertIn("etapas_ms", q)


if __name__ == "__main__":
    unittest.main()
