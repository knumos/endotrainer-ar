"""1.3.50: _tip_depth con la pinza cerrada sin referencia abierta (k_fusion por mano, persistido en calibracion_pinzas.json),
sin pinza virtual en NINGUNA modalidad (AR y laparoscopio virtual), mira de calibracion con dist (Phys) y radio propio de la
continuidad de borde (border_continuity_frac = 0.10, Phys). Logica pura salvo el bloque de render (taichi + moderngl)."""
import importlib.util
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from endotrainer import shared
from endotrainer.core.grasp import GraspMonitor
from endotrainer.sim3d.ar import FrozenPose, intrinsics
from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS, JAW_DEFAULTS, jaw_cfg
from endotrainer.tracking.jaw_calib import JawCalibrator, K_FUSION_DEFECTO, ray_distance
from tests import test_v1_3_48 as T48
from tests import test_v1_3_49 as T49

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("moderngl") is not None
W, H = 640, 360


def app3d():
    from endotrainer.sim3d import app3d as A
    return A


def fake_sim(areas, closing, nb, frozen=None, k=None, marker=None, mode=None):
    """Objeto falso con lo que lee _tip_depth / k_fusion_de / marker_mm_de."""
    A = app3d(); K, _ = intrinsics(W, H)
    sim = SimpleNamespace(grasp=None, _closing=dict(closing), _depth_frozen=dict(frozen or {}), _jaw_blobs=dict(nb), _jaw_mode=dict(mode or {}),
                          _areas=dict(areas), K=K, depth_cfg={"marker_mm": 10.0}, marker_mm_mano=dict(marker or {}), k_fusion_mano=dict(k or {}))
    sim.marker_mm_de = lambda h: A.Sim3D.marker_mm_de(sim, h)
    sim.k_fusion_de = lambda h: A.Sim3D.k_fusion_de(sim, h)
    return A, sim


class TipDepthCerradaSinReferencia(unittest.TestCase):
    def test_cerrada_sin_congelada_divide_por_k_fusion_de_la_mano(self):
        A, sim = fake_sim({"izquierda": 600.0}, {"izquierda": True}, {"izquierda": 1}, k={"izquierda": 1.5}, marker={"izquierda": 13.6})
        z = A.Sim3D._tip_depth(sim, "izquierda")
        f = float(sim.K[0, 0])
        self.assertAlmostEqual(z, A.depth_from_area(600.0 / 1.5, f, 13.6), places=12)         # UNA funda, igual que marker_mm
        self.assertLess(z, A.depth_from_area(600.0 / 2.0, f, 13.6))                          # antes (/2): punta de mas lejos que la real
        self.assertGreater(z, A.depth_from_area(600.0, f, 13.6))                             # y el blob fusionado tal cual la acercaria de mas
        self.assertNotIn("izquierda", sim._depth_frozen)                                      # cerrada: no congela
        sim.k_fusion_mano["izquierda"] = 1.2                                                  # k propio de la mano
        self.assertAlmostEqual(A.Sim3D._tip_depth(sim, "izquierda"), A.depth_from_area(600.0 / 1.2, f, 13.6), places=12)

    def test_k_fusion_defecto_y_acotado(self):
        A, sim = fake_sim({"derecha": 600.0}, {"derecha": True}, {"derecha": 1})
        self.assertEqual(A.Sim3D.k_fusion_de(sim, "derecha"), K_FUSION_DEFECTO)
        self.assertEqual(K_FUSION_DEFECTO, 1.5)
        z = A.Sim3D._tip_depth(sim, "derecha"); f = float(sim.K[0, 0])
        self.assertAlmostEqual(z, A.depth_from_area(600.0 / 1.5, f, 10.0), places=12)
        sim.k_fusion_mano["derecha"] = 7.0; self.assertEqual(A.Sim3D.k_fusion_de(sim, "derecha"), 2.0)
        sim.k_fusion_mano["derecha"] = 0.2; self.assertEqual(A.Sim3D.k_fusion_de(sim, "derecha"), 1.0)
        sim.k_fusion_mano["derecha"] = float("nan"); self.assertEqual(A.Sim3D.k_fusion_de(sim, "derecha"), 1.5)

    def test_abierta_con_1_blob_no_divide_y_congelada_se_conserva(self):
        A, sim = fake_sim({"izquierda": 400.0}, {"izquierda": False}, {"izquierda": 1}, k={"izquierda": 1.5}, mode={"izquierda": "retenida"})
        f = float(sim.K[0, 0])
        z = A.Sim3D._tip_depth(sim, "izquierda")                                              # 1.3.43: area de UNA funda tal cual
        self.assertAlmostEqual(z, A.depth_from_area(400.0, f, 10.0), places=12)
        sim2 = fake_sim({"izquierda": 400.0}, {"izquierda": False}, {"izquierda": 1}, k={"izquierda": 1.5}, mode={"izquierda": "fusion"})[1]
        self.assertAlmostEqual(A.Sim3D._tip_depth(sim2, "izquierda"), A.depth_from_area(200.0, f, 10.0), places=12)   # sin cambio: /2
        A, sim3 = fake_sim({"izquierda": 600.0}, {"izquierda": True}, {"izquierda": 1}, frozen={"izquierda": 0.123}, k={"izquierda": 1.5})
        self.assertEqual(A.Sim3D._tip_depth(sim3, "izquierda"), 0.123)                       # cerrada con profundidad congelada: igual que 1.3.49

    def test_cerrada_con_2_blobs_sin_cambio(self):
        A, sim = fake_sim({"izquierda": 800.0}, {"izquierda": True}, {"izquierda": 2}, k={"izquierda": 1.5})
        self.assertAlmostEqual(A.Sim3D._tip_depth(sim, "izquierda"), A.depth_from_area(400.0, float(sim.K[0, 0]), 10.0), places=12)


class K_FusionPersistencia(unittest.TestCase):
    def test_guardar_cargar_y_compatibilidad_hacia_atras(self):
        A = app3d()
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "cal.json")
            json.dump({"version": "1.3.49", "mordazas": {}, "alineacion": {}, "marker_mm": {"izquierda": 13.6}}, open(p, "w"))
            fake = SimpleNamespace(grasp=None, cal_path=p)
            out = A.Sim3D.cal_load(fake, p)                                                   # JSON viejo: sin k_fusion, sin error
            self.assertNotIn("k_fusion", out); self.assertEqual(getattr(fake, "k_fusion_mano", {}), {})
            self.assertEqual(fake.marker_mm_mano, {"izquierda": 13.6})
            fake.k_fusion_de = lambda h: A.Sim3D.k_fusion_de(fake, h)
            self.assertEqual(fake.k_fusion_de("izquierda"), K_FUSION_DEFECTO)
            jc = SimpleNamespace(done={}, align={}, marker_mm={}, k_fusion_por_mano={"izquierda": 1.43219, "derecha": 1.8})
            self.assertTrue(A.Sim3D.cal_save(fake, jc))
            d = json.load(open(p)); self.assertEqual(d["k_fusion"], {"izquierda": 1.432, "derecha": 1.8})
            self.assertEqual(d["marker_mm"], {"izquierda": 13.6})                              # lo anterior se conserva
            d["k_fusion"]["derecha"] = 9.0; d["k_fusion"]["x"] = "no"; json.dump(d, open(p, "w"))   # fuera de rango / basura: se ignora
            fake2 = SimpleNamespace(grasp=None)
            self.assertEqual(A.Sim3D.cal_load(fake2, p)["k_fusion"], ["izquierda"])
            self.assertEqual(fake2.k_fusion_mano, {"izquierda": 1.432})

    def test_calibrador_calcula_k_fusion_por_mano(self):
        jc = JawCalibrator(GraspMonitor({**shared.data()["grasp"]}), hold_s=0.3); jc.targets = list(T49.TARGETS)
        jc.start(["izquierda"])
        o = np.array([0.125, 0.085, 0.35]); F = 800.0; a1 = 300.0
        base = {"mask_pct": 0.5, "pose_ok": True, "cam_o": o, "f_px": F}
        t = [0.0]
        def run(info):
            for _ in range(15):
                jc.feed(t[0], {"izquierda": dict(base, **info)}); t[0] += 1 / 22
        run({"opening": 0.30, "blobs": 2, "area": 2 * a1, "jaw_ref": a1})
        run({"opening": 0.0, "blobs": 1, "area": 1.4 * a1, "jaw_ref": a1})
        for _, xy, _ in T49.TARGETS:
            d = ray_distance(xy, o); diam = F * 0.011 / d
            run({"opening": 0.0, "blobs": 1, "tip_world": (xy[0] + 0.004, xy[1]), "area": 1.4 * math.pi * diam ** 2 / 4.0})
        self.assertTrue(jc.result["ok"])
        self.assertAlmostEqual(jc.k_fusion_por_mano["izquierda"], 1.4, places=6)
        self.assertAlmostEqual(jc.result["k_fusion"]["izquierda"], 1.4, places=3)

    def test_informe_incluye_k_fusion_por_mano(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn('"k_fusion_por_mano"', src)


class SinPinzaVirtualPorDefecto(unittest.TestCase):
    def test_por_defecto_false_en_clase_y_helpers(self):
        A = app3d()
        self.assertFalse(A.Sim3D.pinza_virtual); self.assertFalse(A.Sim3D.pinza_virtual_ar)
        ex = open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read()
        self.assertIn("pinza_virtual: false", ex); self.assertIn("pinza_virtual_ar: false", ex)


@unittest.skipUnless(HAVE_SIM, "requiere taichi + moderngl")
class SinPinzaVirtualEnLaApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d as A
        cls.app3d = A
        cls.sim = A.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq")
        R, t = cls.sim.scope.pose()
        for i in range(2):
            cls.sim.frame(A.synthetic_box_frame(cls.sim, R, t, 320, 180), i / 30)
        cls.sim.mouse["enabled"] = False

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def frame(self, pose_ar):
        return T48.SinPinzaVirtualEnAR._frame_con_pinza(self, self.sim, pose_ar)

    def test_ni_en_ar_ni_en_virtual_por_defecto(self):
        self.assertFalse(self.sim.pinza_virtual); self.assertFalse(self.sim.pinza_virtual_ar)
        for ar in (True, False):                                                              # AR y laparoscopio virtual (v)
            tools = self.frame(ar)
            self.assertTrue(tools and all(x.get("novis") for x in tools), f"pose_ar={ar}")
            self.assertTrue(all("pos" in x for x in tools))                                   # la punta sigue siendo el punto de interaccion

    def test_se_puede_activar_explicitamente(self):
        sim = self.sim
        sim.pinza_virtual = True
        try:
            tools = self.frame(False); self.assertTrue(tools and all(x.get("novis") for x in tools))      # 1.3.56: eliminada
            tools = self.frame(True); self.assertTrue(tools and all(x.get("novis") for x in tools))    # AR sigue mandando pinza_virtual_ar
        finally:
            sim.pinza_virtual = False
        sim.pinza_virtual_ar = True
        try:
            tools = self.frame(True); self.assertTrue(tools and all(x.get("novis") for x in tools))       # 1.3.56: eliminada
        finally:
            sim.pinza_virtual_ar = False

    def test_zz_config_render_pinza_virtual(self):   # ultimo: crea y libera un 2o contexto GL
        A = self.app3d
        s2 = A.Sim3D(160, 90, "test", "cpu", verbose=False, procedure="hemicolectomia_izq", local_cfg={"render": {"pinza_virtual": True}})
        try:
            self.assertFalse(s2.pinza_virtual); self.assertFalse(s2.pinza_virtual_ar)     # 1.3.56: se lee y se ignora
            self.assertEqual(s2.pinza_virtual_cfg, {"pinza_virtual": True})
        finally:
            s2.renderer.release()


class MiraConDistorsion(unittest.TestCase):
    def fake(self, dist):
        A = app3d(); K, _ = intrinsics(W, H); R, t = T49.top_pose()
        fp = FrozenPose(T49.sheet_obj(), K, dist)
        for _ in range(8):
            fp.feed(cv2.Rodrigues(R)[0], t, 4, 1.0)
        jc = JawCalibrator(None); jc.targets = list(T49.TARGETS); jc.active = True; jc.steps = [("izquierda", "touch0")]; jc.i = 0
        fake = SimpleNamespace(jcal=jc, cal_pose=fp, K=K, dist=dist, c={"render": {"fisheye_k": 0.0}}, w=W, h=H, mirror=False, _cal_tip_px={})
        fake.cal_touch_phase = lambda: A.Sim3D.cal_touch_phase(fake)
        fake._src_to_screen = lambda uv: A.Sim3D._src_to_screen(fake, uv)
        return A, fake, K, R, t

    def test_usa_self_dist_en_project_points(self):
        dist = np.array([-0.30, 0.10, 0.001, -0.001, 0.0])
        A, fake, K, R, t = self.fake(dist)
        calls = []
        orig = cv2.projectPoints
        def spy(*a, **k):
            calls.append(a); return orig(*a, **k)
        with mock.patch.object(cv2, "projectPoints", spy):
            c, rad, tip, frozen, moved = A.Sim3D.jaw_cal_overlay_data(fake)
        self.assertTrue(calls); self.assertTrue(np.allclose(np.asarray(calls[0][4], float).ravel(), dist))
        q = orig(np.array([[0.0, 0.17, 0.0]]).reshape(-1, 1, 3), cv2.Rodrigues(R)[0], t.reshape(3, 1), K, dist)[0].reshape(2)
        self.assertLess(float(np.hypot(c[0] - q[0], c[1] - q[1])), 1.0)                       # empata con reproj_error (con dist)
        q0 = K @ (R @ np.array([0.0, 0.17, 0.0]) + t); q0 = q0[:2] / q0[2]
        self.assertGreater(float(np.hypot(q[0] - q0[0], q[1] - q0[1])), 3.0)                  # y NO con el pinhole sin dist

    def test_sin_dist_identico_al_pinhole(self):
        for dist in (None, np.zeros(5)):
            A, fake, K, R, t = self.fake(dist)
            c, *_ = A.Sim3D.jaw_cal_overlay_data(fake)
            q = K @ (R @ np.array([0.0, 0.17, 0.0]) + t); q = q[:2] / q[2]
            self.assertLess(float(np.hypot(c[0] - q[0], c[1] - q[1])), 1.0)


class BordeRadioPropio(unittest.TestCase):
    def tr(self, **jaw):
        return T49.tracker(**jaw)

    def test_defecto_0_10(self):
        self.assertEqual(JAW_DEFAULTS["border_continuity_frac"], 0.10)
        self.assertEqual(jaw_cfg({})["border_continuity_frac"], 0.10)
        self.assertEqual(jaw_cfg({"jaw_border_continuity_frac": 0.2})["border_continuity_frac"], 0.2)
        self.assertEqual(JAW_DEFAULTS["max_jump_frac"], 0.25)                                 # el otro radio no cambia

    def caso(self, dy, **jaw):
        """Cinta seguida en (320, 180); al siguiente frame llega al borde superior (y = 8) desde dy px mas abajo."""
        tr = self.tr(**jaw)
        tr.update(T49.rect(T49.frame(), (300, 8 + dy), (1, 0), 40, 14), 108, 0.25)           # posicion previa
        tr.update(T49.rect(T49.frame(), (300, 8), (1, 0), 40, 14), 108, 0.25)                # ahora toca el borde superior
        return tr

    def test_conserva_dentro_de_0_10_hh_y_descarta_a_0_20_hh(self):
        hh = H
        dentro = self.caso(int(0.08 * hh))                                                    # 0.08 * hh < 0.10 * hh: continuidad
        self.assertEqual(dentro.border_kept["izquierda"], 1); self.assertEqual(dentro.lost["izquierda"], 0)
        fuera = self.caso(int(0.20 * hh))                                                     # 0.20 * hh > 0.10 * hh (pero < 0.25: antes se conservaba)
        self.assertEqual(fuera.border_kept["izquierda"], 0); self.assertGreater(fuera.lost["izquierda"], 0)
        self.assertEqual(fuera.jaw_counts["izquierda"]["descartado_borde"], 1)
        antes = self.caso(int(0.20 * hh), border_continuity_frac=0.25)                       # configurable: 0.25 = 1.3.49
        self.assertEqual(antes.border_kept["izquierda"], 1)


class VersionYDocs(unittest.TestCase):
    def _read(self, rel):
        return open(os.path.join(ROOT, rel), encoding="utf-8").read()

    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.73")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.73")
        for rel in ("README.md", "FEATURES.md"):
            self.assertIn("1.3.50", self._read(rel), rel)
        e = self._read("config.yaml.example")
        for k in ("jaw_border_continuity_frac", "pinza_virtual: false"):
            self.assertIn(k, e)


if __name__ == "__main__":
    unittest.main()
