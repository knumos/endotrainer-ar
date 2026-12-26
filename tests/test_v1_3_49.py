"""1.3.49 (revisado con Phys): UI de la calibracion guiada, pose congelada en los 4 toques + ancla del seguimiento con 2
marcadores, punta = extremo distal robusto de la funda, marker_mm por mano (distancia por el rayo + k_fusion), filtro de
borde por continuidad, V minimo con techo, frames retenidos fuera de la calibracion, compuerta de toques (100 mm, mas
cercano) y actualizar.bat. Logica pura (sin taichi): los metodos de Sim3D se prueban con un objeto falso."""
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from endotrainer.sim3d import ar as AR
from endotrainer.sim3d.ar import FrozenPose, intrinsics
from endotrainer.tracking import color_marker as CM
from endotrainer.tracking.color_marker import (ColorMarkerTracker, DEFAULT_MARKERS, distal_tip, hsv_problems, sanitize_markers,
                                               hsv_from_sample, v_min, JAW_DEFAULTS)
from endotrainer.tracking import jaw_calib as JC
from endotrainer.tracking.jaw_calib import (JawCalibrator, k_fusion, marker_mm_de_toques, ray_distance, MAX_RESIDUAL_MM,
                                            MAX_LEJOS_MM)
from endotrainer.core.grasp import GraspMonitor
from endotrainer import shared

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 640, 360
CYAN = (255, 255, 0)          # BGR -> H 90 (rango de fabrica de la mano izquierda)
TARGETS = [(0, (0.00, 0.17), "arriba-izquierda"), (1, (0.25, 0.17), "arriba-derecha"),
           (2, (0.25, 0.00), "abajo-derecha"), (3, (0.00, 0.00), "abajo-izquierda")]


# ---------------------------------------------------------------- utilidades
def sheet_obj(s=0.025):
    obj = {}
    for i, (x, y) in enumerate(((0.0, 0.17), (0.225, 0.17), (0.225, 0.025), (0.0, 0.025))):
        obj[i] = np.array([[x, y, 0], [x + s, y, 0], [x + s, y - s, 0], [x, y - s, 0]], float)
    return obj


def top_pose(cam=(0.125, 0.085, 0.35)):
    R = np.diag([1.0, -1.0, -1.0]); t = -R @ np.asarray(cam, float)
    return R, t


def corners_of(obj, K, R, t, ids=(0, 1, 2, 3), shift_px=(0.0, 0.0)):
    rv = cv2.Rodrigues(R)[0]; cs = []
    for i in ids:
        pr, _ = cv2.projectPoints(obj[i], rv, t.reshape(3, 1), K, None)
        cs.append((pr.reshape(1, 4, 2) + np.asarray(shift_px)).astype(np.float32))
    return tuple(cs), np.array(ids, np.int32).reshape(-1, 1)


def rect(img, c, u, L, Wd, col=CYAN):
    u = np.asarray(u, float); u /= np.linalg.norm(u); n = np.array([-u[1], u[0]]); c = np.asarray(c, float)
    P = np.array([c + u * L / 2 + n * Wd / 2, c + u * L / 2 - n * Wd / 2, c - u * L / 2 - n * Wd / 2, c - u * L / 2 + n * Wd / 2])
    cv2.fillConvexPoly(img, np.round(P).astype(np.int32), col)
    return img


def frame():
    return np.full((H, W, 3), (40, 40, 40), np.uint8)


def tracker(mode="distal", **jaw):
    return ColorMarkerTracker({"izquierda": dict(DEFAULT_MARKERS["izquierda"])}, smoothing=0.0, jaw={**JAW_DEFAULTS, "tip_mode": mode, **jaw})


def app3d():
    from endotrainer.sim3d import app3d as A
    return A


U_IZQ = np.array([320.0, 180.0]) - np.array([0.0, H - 1.0])        # esquina inferior izquierda -> centro (fallback de la izquierda)
U_IZQ = U_IZQ / np.linalg.norm(U_IZQ)


# ---------------------------------------------------------------- 1. pose congelada
class PoseCongelada(unittest.TestCase):
    def setUp(self):
        self.K, _ = intrinsics(W, H); self.obj = sheet_obj(); self.R, self.t = top_pose()
        self.rng = np.random.default_rng(7)

    def noisy(self):
        rv = cv2.Rodrigues(self.R)[0].ravel() + self.rng.normal(0, 0.002, 3)
        return rv, self.t + self.rng.normal(0, 0.0005, 3)

    def frozen(self, n=8):
        fp = FrozenPose(self.obj, self.K, None, n_frames=n)
        for _ in range(n):
            fp.feed(*self.noisy(), 4, 1.0)
        return fp

    def test_congela_con_8_frames_estables_mediana_y_svd(self):
        fp = FrozenPose(self.obj, self.K, None)
        self.assertEqual(fp.n, 8); self.assertTrue(5 <= AR.FREEZE_FRAMES <= 10)
        for i in range(7):
            fp.feed(*self.noisy(), 4, 1.0); self.assertFalse(fp.frozen, i)      # nunca con un solo frame
        fp.feed(*self.noisy(), 4, 1.0); self.assertTrue(fp.frozen)
        R, t = fp.pose()
        self.assertLess(np.linalg.norm(t - self.t), 0.001); self.assertLess(AR.rot_angle_deg(R, self.R), 0.3)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)

    def test_solo_frames_con_4_marcadores_y_reproyeccion_valida(self):
        fp = FrozenPose(self.obj, self.K, None, n_frames=5)
        for k in range(4):
            fp.feed(*self.noisy(), 4, 1.0)
        fp.feed(*self.noisy(), 3, 1.0)                           # 3 marcadores: corta la racha
        fp.feed(*self.noisy(), 4, 1.0); self.assertFalse(fp.frozen)
        fp.feed(*self.noisy(), 4, 99.0); self.assertFalse(fp.frozen)   # reproyeccion > max_reproj
        for _ in range(5):
            fp.feed(*self.noisy(), 4, 1.0)
        self.assertTrue(fp.frozen)

    def test_ventana_que_se_mueve_no_congela(self):
        fp = FrozenPose(self.obj, self.K, None, n_frames=6)
        for k in range(12):
            fp.feed(cv2.Rodrigues(self.R)[0], self.t + np.array([0.002 * k, 0, 0]), 4, 1.0)
        self.assertFalse(fp.frozen)

    def test_toques_usan_la_pose_con_menos_de_2_marcadores(self):
        fp = self.frozen(); R0, t0 = fp.pose()
        for _ in range(30):                                       # la pinza tapa 3 esquinas: 1 marcador visible
            fp.feed(None, None, 1, None, lock=True)
            self.assertIsNone(fp.check(*corners_of(self.obj, self.K, self.R, self.t, ids=(2,))))
        self.assertTrue(fp.frozen); np.testing.assert_allclose(fp.pose()[1], t0)
        fp.feed(*self.noisy(), 4, 1.0, lock=True)                # lock: no se refresca durante los toques
        np.testing.assert_allclose(fp.pose()[1], t0)
        o = fp.origin(); np.testing.assert_allclose(o, [0.125, 0.085, 0.35], atol=0.002)

    def test_guarda_antimovimiento_12_15_px_varios_frames(self):
        self.assertTrue(12.0 <= AR.FREEZE_MOVE_PX <= 15.0); self.assertTrue(5 <= AR.FREEZE_MOVE_FRAMES <= 8)
        fp = self.frozen()
        ok = corners_of(self.obj, self.K, self.R, self.t, ids=(0, 1), shift_px=(6.0, 0.0))     # 6 px: dentro de tolerancia
        for _ in range(20):
            self.assertLess(fp.check(*ok), AR.FREEZE_MOVE_PX)
        self.assertTrue(fp.frozen)
        mov = corners_of(self.obj, self.K, self.R, self.t, ids=(0, 1), shift_px=(20.0, 0.0))   # hoja movida 20 px
        for i in range(AR.FREEZE_MOVE_FRAMES - 1):
            self.assertGreater(fp.check(*mov), AR.FREEZE_MOVE_PX); self.assertTrue(fp.frozen, i)
        fp.check(*mov)
        self.assertFalse(fp.frozen); self.assertTrue(fp.moved); self.assertEqual(fp.moves, 1); self.assertIsNone(fp.pose())
        for _ in range(8):                                        # re-congela al volver a ver los 4 estables
            fp.feed(*self.noisy(), 4, 1.0, lock=True)
        self.assertTrue(fp.frozen); self.assertFalse(fp.moved); self.assertEqual(fp.freezes, 2)

    def test_movimiento_breve_no_descongela(self):
        fp = self.frozen()
        mov = corners_of(self.obj, self.K, self.R, self.t, ids=(0, 1, 3), shift_px=(25.0, 0.0))
        ok = corners_of(self.obj, self.K, self.R, self.t, ids=(0, 1, 3))
        for _ in range(10):
            for _ in range(AR.FREEZE_MOVE_FRAMES - 1):
                fp.check(*mov)
            fp.check(*ok)                                         # frames SEGUIDOS: uno bueno reinicia la cuenta
        self.assertTrue(fp.frozen)

    def test_sim_tick_congela_en_toques_y_jaw_cal_feed_usa_la_pose(self):
        A = app3d()
        fp = FrozenPose(self.obj, self.K, None)
        jc = JawCalibrator(None); jc.targets = list(TARGETS)
        jc.active = True; jc.steps = [("izquierda", "open"), ("izquierda", "touch0")]; jc.i = 0
        reg = SimpleNamespace(last_full=None, n_seen=4, last=((), None))
        fake = SimpleNamespace(cal_pose=fp, jcal=jc, pose_congelada_on=True, reg=reg)
        fake.cal_touch_phase = lambda: A.Sim3D.cal_touch_phase(fake)
        for _ in range(8):                                        # paso ABIERTA: se va congelando, pero no se usa aun
            rv, tv = self.noisy(); reg.last_full = (rv, tv, 1.0, 4)
            self.assertIsNone(A.Sim3D._cal_pose_tick(fake))
        self.assertTrue(fp.frozen)
        jc.i = 1                                                  # toque: pose congelada aunque no se vea nada
        reg.last_full = None; reg.n_seen = 0
        got = A.Sim3D._cal_pose_tick(fake)
        self.assertIsNotNone(got); np.testing.assert_allclose(got[1], fp.t)
        jc.active = False; self.assertIsNone(A.Sim3D._cal_pose_tick(fake)); self.assertFalse(fp.frozen)   # fin: se limpia


# ---------------------------------------------------------------- 2. ancla de _refine_dos
class AnclaDosMarcadores(unittest.TestCase):
    from tests.test_overlay_v1322 import PoseGuard as _PG
    setUpClass = classmethod(_PG.setUpClass.__func__)
    frame = _PG.frame; reg = _PG.reg

    def _deriva(self, r, pasos=12, por_paso=1.0, reps=6):
        ang = 0.0
        for k in range(1, pasos + 1):
            for _ in range(reps):
                r.update(self.frame(rot_deg=k * por_paso, hide=(0, 1)))
        R0 = cv2.Rodrigues(r._anchor_rvec)[0]
        return AR.rot_angle_deg(R0, r.pose()[0])

    def test_ancla_se_guarda_con_3_o_mas_marcadores(self):
        r = self.reg(); self.assertIsNone(r._anchor_rvec)
        r.update(self.frame(hide=(0, 1))); self.assertIsNone(r._anchor_rvec)        # sin pose previa ni ancla
        r.update(self.frame(hide=(0,))); self.assertIsNotNone(r._anchor_rvec)     # 3 marcadores: ancla
        a = r._anchor_tvec.copy(); r.update(self.frame(rot_deg=1.0, hide=(0, 1)))
        np.testing.assert_allclose(r._anchor_tvec, a)                              # el refinado con 2 no mueve el ancla
        self.assertIsNone(r.last_full)                                             # last_full = solo solvePnP completo de ESTE frame
        r.update(self.frame()); self.assertEqual(r.last_full[3], 4)

    def test_rechaza_deriva_acumulada_respecto_al_ancla(self):
        r = self.reg(); r.update(self.frame())
        giro = self._deriva(r)                                    # 12 grados en pasos de 1 (cada frame pasa la guarda por frame)
        self.assertGreater(r.refine_rejected_ancla, 0)
        self.assertLess(giro, AR.DOS_MAX_GIRO_ANCLA_DEG + 1.5)
        libre = self.reg(dos_max_giro_ancla_deg=360, dos_max_traslacion_ancla_mm=1e6); libre.update(self.frame())
        giro_libre = self._deriva(libre)                          # sin ancla (1.3.48): la bisagra se acumula
        self.assertEqual(libre.refine_rejected_ancla, 0); self.assertGreater(giro_libre, 9.0)
        self.assertIn("giro_ancla_deg", r.last_refine)

    def test_pequeno_movimiento_sigue_refinando(self):
        r = self.reg(); r.update(self.frame())
        self.assertTrue(r.update(self.frame(shift=(0.002, -0.001), rot_deg=1.5, hide=(0, 1))))
        self.assertTrue(r.refined); self.assertEqual(r.refine_rejected_ancla, 0)


# ---------------------------------------------------------------- 3. extremo distal
class ExtremoDistal(unittest.TestCase):
    C = (320.0, 180.0)

    def test_funda_alargada_pca_percentil_95(self):
        tr = tracker(); img = rect(frame(), self.C, U_IZQ, 60, 14)
        tr.update(img, 108, 0.25)
        tip = np.array(tr.state["izquierda"])
        self.assertEqual(tr.tip_src["izquierda"], "pca")
        esperado = np.array(self.C) + 0.45 * 60 * U_IZQ               # p95 de una funda uniforme = 0,45 x largo
        self.assertLess(np.linalg.norm(tip - esperado), 3.0)
        self.assertGreater(float((tip - np.array(self.C)) @ U_IZQ), 20.0)
        tc = tracker("centroide"); tc.update(img, 108, 0.25)
        self.assertLess(np.linalg.norm(np.array(tc.state["izquierda"]) - np.array(self.C)), 2.0)   # 1.3.48: centroide

    def test_consistencia_1_vs_2_blobs_y_apertura_intacta(self):
        n = np.array([-U_IZQ[1], U_IZQ[0]])
        abierta = rect(rect(frame(), np.array(self.C) + 12 * n, U_IZQ, 60, 6), np.array(self.C) - 12 * n, U_IZQ, 60, 6)
        cerrada = rect(frame(), self.C, U_IZQ, 60, 14)
        ta = tracker(); ta.update(abierta, 108, 0.25); tb = tracker(); tb.update(cerrada, 108, 0.25)
        self.assertEqual(ta.jaw_blobs["izquierda"], 2); self.assertEqual(tb.jaw_blobs["izquierda"], 1)
        pa, pb = np.array(ta.state["izquierda"]), np.array(tb.state["izquierda"])
        self.assertLess(np.linalg.norm(pa - pb), 3.0)            # mismo punto abierta / cerrada (antes ~medio largo)
        self.assertGreater(float((pa - np.array(self.C)) @ U_IZQ), 20.0)   # en dos: extremo distal, no centroide
        tc = tracker("centroide"); tc.update(abierta, 108, 0.25)
        self.assertAlmostEqual(ta.opening["izquierda"], tc.opening["izquierda"], places=6)   # apertura: entre centroides
        self.assertAlmostEqual(ta.opening["izquierda"], 24.0, delta=1.5)

    def test_blob_corto_usa_el_vastago(self):
        tr = tracker(); tr.update(rect(frame(), self.C, (1, 0), 20, 20), 108, 0.25)
        self.assertEqual(tr.tip_src["izquierda"], "vastago")
        d = np.array(tr.state["izquierda"]) - np.array(self.C)
        self.assertGreater(float(d @ U_IZQ), 5.0); self.assertLess(abs(float(d @ np.array([-U_IZQ[1], U_IZQ[0]]))), 1.5)

    def test_pca_lejos_del_vastago_usa_el_vastago(self):
        n = np.array([-U_IZQ[1], U_IZQ[0]])
        tr = tracker(); tr.update(rect(frame(), self.C, n, 60, 14), 108, 0.25)      # alargada en perpendicular
        self.assertEqual(tr.tip_src["izquierda"], "vastago")
        d = np.array(tr.state["izquierda"]) - np.array(self.C)
        self.assertLess(abs(float(d @ n)), 2.0)

    def test_usa_la_entrada_del_vastago_si_existe(self):
        tr = tracker(); tr.shaft_ref = {"izquierda": (320.0, 0.0)}        # vastago entra por ARRIBA
        tr.update(rect(frame(), self.C, (1, 0), 20, 20), 108, 0.25)
        self.assertGreater(tr.state["izquierda"][1], self.C[1] + 5)          # punta hacia abajo

    def test_funcion_pura_percentil_tope_y_fallback(self):
        u = np.array([1.0, 0.0])
        pts = np.array([[x, y] for x in np.arange(0, 100.0) for y in (0.0, 1.0, 2.0)])
        tip, uu, src = distal_tip(pts, u, area=1e6); self.assertEqual(src, "pca")
        self.assertAlmostEqual(tip[0] - pts[:, 0].mean(), np.percentile(pts[:, 0] - pts[:, 0].mean(), 95), delta=0.6)
        out = np.vstack([pts, [[400.0, 1.0]]])                             # un pixel suelto lejano no arrastra la punta
        self.assertLess(abs(distal_tip(out, u, area=1e6)[0][0] - tip[0]), 2.0)
        capped, _, _ = distal_tip(pts, u, area=16.0)                       # tope: 1,5 x sqrt(area) = 6 px
        self.assertAlmostEqual(capped[0] - pts[:, 0].mean(), 6.0, places=6)
        self.assertEqual(distal_tip(pts, None)[2], "centroide")
        cuad = np.array([[x, y] for x in range(10) for y in range(10)], float)   # l1/l2 < 2,5
        self.assertEqual(distal_tip(cuad, (0.0, 1.0))[2], "vastago")
        self.assertEqual(JAW_DEFAULTS["tip_mode"], "distal"); self.assertEqual(JAW_DEFAULTS["tip_pct"], 95.0)
        self.assertEqual(JAW_DEFAULTS["tip_pca_ratio"], 2.5); self.assertEqual(JAW_DEFAULTS["tip_pca_max_deg"], 40.0)


# ---------------------------------------------------------------- 4. marker_mm por mano
class MarkerMmPorMano(unittest.TestCase):
    F = 800.0

    def area_de(self, D_mm, d_m):
        diam = self.F * (D_mm / 1000.0) / d_m
        return math.pi * diam ** 2 / 4.0

    def test_k_fusion_clamp_y_defecto(self):
        self.assertEqual(k_fusion(140, 100), 1.4); self.assertEqual(k_fusion(300, 100), 2.0); self.assertEqual(k_fusion(80, 100), 1.0)
        self.assertEqual(k_fusion(None, 100), 1.5); self.assertEqual(k_fusion(100, None), 1.5); self.assertEqual(k_fusion(0, 5), 1.5)

    def test_inversa_de_depth_from_area_con_k_fusion(self):
        A = app3d(); D = 12.0; a1 = self.area_de(D, 0.35); ac = 1.4 * a1
        toques = [(0.33, 1.4 * self.area_de(D, 0.33)), (0.35, ac), (0.37, 1.4 * self.area_de(D, 0.37)), (0.36, 1.4 * self.area_de(D, 0.36))]
        mm = marker_mm_de_toques(toques, self.F, a1, ac)
        self.assertAlmostEqual(mm, D, places=6)
        self.assertAlmostEqual(A.depth_from_area(a1, self.F, mm), 0.35, places=9)      # coherente con _tip_depth (UNA funda)
        sin = marker_mm_de_toques(toques, self.F, None, None)                         # sin pasos 1-2: k = 1,5
        self.assertAlmostEqual(sin, D * math.sqrt(1.4 / 1.5), places=6)
        crudo = marker_mm_de_toques(toques, self.F, 1.0, 1.0)                         # k = 1 (sin corregir): +18 %
        self.assertAlmostEqual(crudo, D * math.sqrt(1.4), places=6)

    def test_mediana_y_rango_fisico(self):
        toques = [(0.35, self.area_de(12, 0.35)), (0.35, self.area_de(12, 0.35)), (0.35, self.area_de(12, 0.35)), (0.35, self.area_de(60, 0.35))]
        self.assertAlmostEqual(marker_mm_de_toques(toques, self.F, 1, 1), 12.0, places=6)   # mediana: un toque raro no manda
        self.assertEqual(marker_mm_de_toques([(0.35, 3.0)], self.F, 1, 1), 5.0)
        self.assertEqual(marker_mm_de_toques([(0.35, 1e6)], self.F, 1, 1), 35.0)
        self.assertIsNone(marker_mm_de_toques([(None, 100), (0.3, None)], self.F))
        self.assertEqual(JC.MARKER_MM_RANGO, (5.0, 35.0))

    def test_distancia_por_el_rayo_no_z_cam(self):
        o = np.array([0.30, 0.20, 0.30])
        d = ray_distance((0.0, 0.0), o)
        self.assertAlmostEqual(d, float(np.linalg.norm(o)), places=12); self.assertGreater(d, 0.30 + 0.05)
        self.assertIsNone(ray_distance((0, 0), None))

    def test_calibrador_mide_marker_mm_en_los_toques(self):
        jc = JawCalibrator(GraspMonitor({**shared.data()["grasp"]}), hold_s=0.3); jc.targets = list(TARGETS)
        jc.start(["izquierda"])
        o = np.array([0.125, 0.085, 0.35]); D = 11.0; a1 = 300.0
        base = {"mask_pct": 0.5, "pose_ok": True, "cam_o": o, "f_px": self.F}
        def run(info):
            t = getattr(self, "_t", 0.0)
            for _ in range(15):
                jc.feed(t, {"izquierda": dict(base, **info)}); t += 1 / 22
            self._t = t
        run({"opening": 0.30, "blobs": 2, "area": 2 * a1, "jaw_ref": a1})
        run({"opening": 0.0, "blobs": 1, "area": 1.5 * a1, "jaw_ref": a1})
        for _, xy, _ in TARGETS:
            d = ray_distance(xy, o)
            run({"opening": 0.0, "blobs": 1, "tip_world": (xy[0] + 0.004, xy[1]), "area": 1.5 * self.area_de(D, d)})
        self.assertFalse(jc.active); self.assertTrue(jc.result["ok"])
        self.assertAlmostEqual(jc.marker_mm["izquierda"], D, delta=0.05)
        self.assertIn("izquierda", jc.result["marker_mm"])

    def test_guardar_cargar_y_tip_depth_por_mano(self):
        A = app3d()
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "cal.json")
            json.dump({"version": "1.3.48", "mordazas": {}, "alineacion": {}}, open(p, "w"))
            fake = SimpleNamespace(grasp=None, cal_path=p)
            self.assertNotIn("marker_mm", A.Sim3D.cal_load(fake, p))                 # JSON viejo: sin clave, sin error
            self.assertEqual(getattr(fake, "marker_mm_mano", {}), {})
            jc = SimpleNamespace(done={}, align={}, marker_mm={"izquierda": 11.234})
            self.assertTrue(A.Sim3D.cal_save(fake, jc))
            d = json.load(open(p)); self.assertEqual(d["marker_mm"], {"izquierda": 11.23})
            d["marker_mm"]["derecha"] = 99.0; json.dump(d, open(p, "w"))         # fuera de rango: se ignora
            fake2 = SimpleNamespace(grasp=None)
            self.assertEqual(A.Sim3D.cal_load(fake2, p)["marker_mm"], ["izquierda"])
            self.assertEqual(fake2.marker_mm_mano, {"izquierda": 11.23})
        K, _ = intrinsics(W, H)
        sim = SimpleNamespace(grasp=None, _closing={}, _depth_frozen={}, _jaw_blobs={}, _jaw_mode={}, _areas={"izquierda": 400.0, "derecha": 400.0},
                              K=K, depth_cfg={"marker_mm": 10.0}, marker_mm_mano={"izquierda": 20.0})
        sim.marker_mm_de = lambda h: A.Sim3D.marker_mm_de(sim, h)
        zi, zd = A.Sim3D._tip_depth(sim, "izquierda"), A.Sim3D._tip_depth(sim, "derecha")
        self.assertAlmostEqual(zi / zd, 2.0, places=9)                             # 20 mm vs 10 mm del config


# ---------------------------------------------------------------- 5. borde, V, lost
class BordeVYLost(unittest.TestCase):
    def test_borde_por_continuidad(self):
        tr = tracker()
        tr.update(rect(frame(), (40, 180), (1, 0), 40, 14), 108, 0.25); self.assertIsNotNone(tr.state["izquierda"])
        tr.update(rect(frame(), (18, 180), (1, 0), 40, 14), 108, 0.25)          # llega al borde izquierdo (toque ID 3)
        self.assertEqual(tr.lost["izquierda"], 0); self.assertEqual(tr.border_kept["izquierda"], 1)
        nuevo = tracker(); nuevo.update(rect(frame(), (18, 180), (1, 0), 40, 14), 108, 0.25)
        self.assertGreater(nuevo.lost["izquierda"], 0); self.assertEqual(nuevo.jaw_counts["izquierda"]["descartado_borde"], 1)
        img = rect(rect(frame(), (320, 180), (1, 0), 40, 14), (600, 8), (1, 0), 60, 20)   # objeto fijo arriba, lejos de la mano
        tr2 = tracker(); tr2.update(rect(frame(), (320, 180), (1, 0), 40, 14), 108, 0.25); tr2.update(img, 108, 0.25)
        self.assertEqual(tr2.jaw_counts["izquierda"]["descartado_borde"], 1); self.assertLess(abs(tr2._raw["izquierda"][0] - 320), 3)
        off = tracker(border_continuity=False)
        off.update(rect(frame(), (40, 180), (1, 0), 40, 14), 108, 0.25); off.update(rect(frame(), (18, 180), (1, 0), 40, 14), 108, 0.25)
        self.assertGreater(off.lost["izquierda"], 0)                               # false = 1.3.45

    def test_hold_frames_intacto(self):
        import inspect
        self.assertEqual(inspect.signature(ColorMarkerTracker.__init__).parameters["hold_frames"].default, 5)
        self.assertEqual(ColorMarkerTracker().hold, 5)

    def test_piso_y_techo_de_v(self):
        self.assertEqual(v_min(243, 60), 85); self.assertEqual(v_min(50, 60), 30); self.assertEqual(v_min(120, 60), 60)
        self.assertEqual(CM.V_MIN_TECHO, 85)
        img = np.full((40, 40, 3), (250, 250, 0), np.uint8)                   # cian muy brillante (V 250)
        self.assertLessEqual(hsv_from_sample(img, 20, 20)["lower"][2], 85)
        from endotrainer.setup_wizard import range_from_hsv_samples
        rng, _ = range_from_hsv_samples([np.array([90, 230, 243]), np.array([91, 220, 240])])
        self.assertEqual(rng["lower"][2], 85)
        self.assertEqual(range_from_hsv_samples([np.array([90, 230, 70])])[0]["lower"][2], 30)

    def test_aviso_v_alto_no_anula_el_rango(self):
        m = {"izquierda": {"lower": [80, 120, 130], "upper": [100, 255, 255]}}
        self.assertTrue(any("brillo minimo" in w for w in hsv_problems(m)["izquierda"]))
        self.assertNotIn("izquierda", hsv_problems({"izquierda": {"lower": [80, 120, 120], "upper": [100, 255, 255]}}))
        out, warns = sanitize_markers(m)
        self.assertEqual(out["izquierda"]["lower"], [80, 120, 130])               # solo aviso (no se cambia por el de fabrica)
        self.assertTrue(any("brillo minimo" in w for w in warns))

    def test_jaw_cal_feed_descarta_frames_retenidos(self):
        A = app3d(); K, _ = intrinsics(W, H)
        tr = SimpleNamespace(lost={"izquierda": 2, "derecha": 0}, mask_frac={}, jaw_ref={"izquierda": 100.0})   # jaw_robust off: sin stale_hands
        got = {}
        jc = SimpleNamespace(active=True, feed=lambda now, live: got.update(live), step=("izquierda", "closed"))
        fake = SimpleNamespace(jcal=jc, tracker=tr, cal_pose=None, reg=SimpleNamespace(n_seen=4), K=K, _cal_tip_px={})
        fake.cal_touch_phase = lambda: False; fake.jaw_cal_hands = lambda: ["derecha", "izquierda"]
        fake._jaw_cal_sync = lambda: None
        fake.tip_world_xy = lambda px, R, tv: None if px is None else (0.0, 0.0)
        R, t = top_pose()
        A.Sim3D.jaw_cal_feed(fake, 1.0, {"izquierda": 0.0, "derecha": 0.0}, {"pose_ar": True, "jaw_blobs": {"izquierda": 1, "derecha": 1}},
                             {"izquierda": (100, 100), "derecha": (200, 100)}, R, t)
        self.assertIsNone(got["izquierda"]["opening"]); self.assertIsNone(got["izquierda"]["blobs"]); self.assertIsNone(got["izquierda"]["tip_world"])
        self.assertEqual(got["derecha"]["opening"], 0.0); self.assertEqual(got["derecha"]["tip_world"], (0.0, 0.0))
        np.testing.assert_allclose(got["derecha"]["cam_o"], [0.125, 0.085, 0.35], atol=1e-9)
        jcal = JawCalibrator(GraspMonitor({**shared.data()["grasp"]}))
        ok, why = jcal.evaluate("izquierda", "closed", got["izquierda"]); self.assertFalse(ok); self.assertIn("No veo", why)


# ---------------------------------------------------------------- 6. compuerta de los toques
class CompuertaToques(unittest.TestCase):
    def jc(self):
        j = JawCalibrator(None); j.targets = list(TARGETS); return j

    def info(self, tw):
        return {"opening": 0.0, "blobs": 1, "mask_pct": 0.5, "tip_world": tw, "pose_ok": True}

    def test_constantes(self):
        self.assertEqual(MAX_LEJOS_MM, 100.0); self.assertEqual(MAX_RESIDUAL_MM, 15.0)
        self.assertAlmostEqual(self.jc().max_lejos, 0.100)

    def test_marcador_pedido_mas_cercano_y_100_mm(self):
        j = self.jc()
        self.assertEqual(j.evaluate("izquierda", "touch0", self.info((0.08, 0.17)))[0], True)    # 80 mm, mas cerca del 0
        ok, why = j.evaluate("izquierda", "touch0", self.info((0.15, 0.17)))                       # mas cerca del ID 1
        self.assertFalse(ok); self.assertIn("ID 1", why); self.assertIn("toca el ID 0", why)
        ok, why = j.evaluate("izquierda", "touch0", self.info((-0.11, 0.17)))                      # 110 mm: demasiado lejos
        self.assertFalse(ok); self.assertIn("110 mm", why)
        ok, why = j.evaluate("izquierda", "touch0", dict(self.info((0.0, 0.17)), pose_movida=True))
        self.assertFalse(ok); self.assertIn("Se movió la hoja", why)

    def test_residual_15_mm_sigue_rechazando(self):
        j = JawCalibrator(GraspMonitor({**shared.data()["grasp"]}), hold_s=0.3); j.targets = list(TARGETS)
        j.start(["izquierda"], jaws=False)
        t = 0.0
        malos = [(0.06, 0.17), (0.25, 0.17), (0.25, 0.00), (0.0, 0.06)]                       # toques incoherentes (~37 mm)
        for xy in malos:
            for _ in range(12):
                j.feed(t, {"izquierda": self.info(xy)}); t += 1 / 22
        self.assertIn("izquierda", j.afailed); self.assertEqual(j.step, ("izquierda", "touch0"))


# ---------------------------------------------------------------- UI y version
class UICalibracion(unittest.TestCase):
    BIG = ("ALINEAR PINZA · IZQUIERDA · paso 3 de 6", "TOCA con la punta CERRADA el marcador 0 (arriba-izquierda)",
           "Mantenla quieta… 0.8 s", 45, True, "Punto 1 de 4", "Se captura sola")

    def hud(self):
        from endotrainer.sim3d.app3d import HUD
        return HUD()

    def test_panel_arriba_izquierda_oculto_durante_la_calibracion(self):
        h = self.hud(); base = np.full((360, 640, 3), 200, np.uint8)
        a = h.draw(base.copy(), ["Linea 1 larga del panel", "Linea 2"])
        self.assertLess(a[12:30, 10:80].mean(), 150)                              # sin calibracion: panel oscurecido
        h.big = self.BIG; b = h.draw(base.copy(), ["Linea 1 larga del panel", "Linea 2"])
        self.assertEqual(int(np.abs(b[0:40, 0:120].astype(int) - 200).sum()), 0)   # el ID 0 queda a la vista

    def test_cartel_centrado_solo_en_toques(self):
        h = self.hud(); base = np.full((360, 640, 3), 200, np.uint8); h.big = self.BIG
        abajo = h.draw(base.copy(), ["x"]); h.big_center = True; centro = h.draw(base.copy(), ["x"])
        rows = lambda img: np.where(np.abs(img.astype(int) - 200).sum((1, 2)) > 0)[0]
        ra, rc = rows(abajo), rows(centro)
        self.assertGreater(ra.min(), 360 * 0.15); self.assertLess(abs((rc.min() + rc.max()) / 2 - 180), 25)
        self.assertLess(rc.min(), ra.min())

    def test_mira_y_punta_en_pantalla(self):
        A = app3d(); K, _ = intrinsics(W, H); R, t = top_pose()
        fp = FrozenPose(sheet_obj(), K, None)
        for _ in range(8):
            fp.feed(cv2.Rodrigues(R)[0], t, 4, 1.0)
        jc = JawCalibrator(None); jc.targets = list(TARGETS); jc.active = True; jc.steps = [("izquierda", "touch0")]; jc.i = 0
        fake = SimpleNamespace(jcal=jc, cal_pose=fp, K=K, c={"render": {"fisheye_k": 0.0}}, w=W, h=H, mirror=False,
                               _cal_tip_px={"izquierda": (100.0, 120.0)})
        fake.cal_touch_phase = lambda: A.Sim3D.cal_touch_phase(fake)
        fake._src_to_screen = lambda uv: A.Sim3D._src_to_screen(fake, uv)
        data = A.Sim3D.jaw_cal_overlay_data(fake)
        c, rad, tip, frozen, moved = data
        q = K @ (R @ np.array([0.0, 0.17, 0.0]) + t); q = q[:2] / q[2]
        self.assertLess(np.hypot(c[0] - q[0], c[1] - q[1]), 1.0); self.assertEqual(tip, (100, 120)); self.assertTrue(frozen)
        self.assertGreater(rad, 6); hash(data)                                       # hashable: clave de la capa GPU
        img = np.zeros((H, W, 3), np.uint8); A.Sim3D.jaw_cal_overlay(img, data)
        self.assertTrue((img[120, 100] > 0).any()); self.assertTrue(img[c[1] - rad - 1:c[1] + rad + 2, c[0]].any())
        jc.steps = [("izquierda", "open")]; self.assertIsNone(A.Sim3D.jaw_cal_overlay_data(fake))


class VersionYActualizar(unittest.TestCase):
    def _read(self, rel):
        return open(os.path.join(ROOT, rel), encoding="utf-8").read()

    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.78")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.78")
        for rel in ("README.md", "FEATURES.md", os.path.join("docs", "GUIA_PRIMER_USO.md")):
            self.assertIn("1.3.49", self._read(rel), rel)
        e = self._read("config.yaml.example")
        for k in ("jaw_tip_mode", "dos_max_giro_ancla_deg", "pose_congelada", "max_lejos_mm: 100", "jaw_border_continuity"):
            self.assertIn(k, e)

    def test_actualizar_bat(self):
        raw = open(os.path.join(ROOT, "actualizar.bat"), "rb").read(); raw.decode("ascii")
        self.assertIn(b"\r\n", raw)
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))
        lines = [l.strip() for l in raw.decode().splitlines()]
        self.assertEqual(lines[0], "@echo off")
        # 1.3.58: git de GitHub Desktop si no hay git en el PATH, copia de si mismo en %TEMP% (git puede reemplazar el .bat
        # al actualizar) y expansion retardada (!GIT!, !ARGS!) dentro de un unico bloque ( )
        self.assertIn("setlocal EnableExtensions EnableDelayedExpansion", lines)
        src = raw.decode()
        self.assertIn("GitHubDesktop", src); self.assertIn("%TEMP%\\endotrainer_actualizar.bat", src)
        i_cd = next(i for i, l in enumerate(lines) if l.startswith("if defined ENDO_ACT_DIR (cd /d"))
        i_pull = lines.index('"!GIT!" pull --ff-only'); i_run = lines.index("call run3d_windows.bat !ARGS!")
        self.assertLess(i_cd, i_pull); self.assertLess(i_pull, i_run)
        self.assertIn("pause", lines[i_pull:i_run]); self.assertIn("if errorlevel 1 (", lines[i_pull:i_run])
        self.assertIn("actualizar.bat", self._read("README.md"))


if __name__ == "__main__":
    unittest.main()
