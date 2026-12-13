"""Superposicion del instrumento virtual (v1.3.22). Sesion real 1.3.21 del 9 nov 2026: la pinza real se veia "detras"
del tejido y los vastagos grises no seguian a los reales (apuntaban a trocares virtuales fijos; la pinza derecha entra
por el borde derecho y la virtual iba hacia abajo).
- A: eje del vastago virtual desde la entrada de la pinza real en la imagen (solo visual; trocar fijo si no es fiable).
- B: instrumento virtual dibujado delante del tejido.
- C: pose de la hoja solo con >= aruco.min_markers (3) marcadores; con menos se conserva la ultima.
- E: diagnostico de mordazas en el informe (2 blobs frente a 1, apertura p50) sin tocar umbrales.
Tolerancia del eje proyectado: SHAFT_TOL_PX (frame 1280x720)."""
import importlib.util
import math
import os
import tempfile
import unittest
import numpy as np
import cv2

from endotrainer import shared
from endotrainer.tracking.shaft import estimate_entry, ShaftEstimator, edge_name
from endotrainer.tracking.color_marker import ColorMarkerTracker, DEFAULT_MARKERS
from endotrainer.core.grasp import GraspMonitor, DEBOUNCE_S, OCCLUSION_HOLD_S
from endotrainer.sim3d import app3d
from endotrainer.sim3d.ar import intrinsics, VirtualScope, pixel_ray, ArucoRegistrar, make_sheet, MIN_MARKERS

HAVE_TAICHI = importlib.util.find_spec("taichi") is not None
HAVE_ARUCO = hasattr(cv2, "aruco")
SHAFT_TOL_PX = 8.0      # distancia maxima (px) del vastago virtual proyectado a la linea del vastago real dibujado
W, H = 1280, 720


def paper_frame(tip, entry, width=22, shade=30, seed=0):
    """Hoja blanca con ruido, un recuadro oscuro (distractor tipo ArUco), vastago oscuro de entry a tip y dos cintas."""
    rng = np.random.default_rng(seed)
    img = np.clip(np.full((H, W, 3), 200.0) + rng.normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (90, 90), (260, 260), (35, 35, 35), -1)
    cv2.line(img, tuple(map(int, entry)), tuple(map(int, tip)), (shade, shade, shade), width, cv2.LINE_AA)
    for sg in (-1, 1):
        cv2.circle(img, (int(tip[0]), int(tip[1] + sg * 12)), 7, (0, 255, 0), -1)
    return img


def line_dist(p, a, b):
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    d = b - a
    return abs(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / np.linalg.norm(d)


def geom_sim(procedure="hemicolectomia_izq"):
    """Sim3D minimo (sin taichi/GL) para la geometria de tool_axis."""
    sim = app3d.Sim3D.__new__(app3d.Sim3D)
    sim.c = app3d.proc_cfg(procedure); sim.w, sim.h = W, H; sim.port = sim.c.get("port")
    sim.K, sim.dist = intrinsics(W, H, sim.c["camera"]["hfov_deg"])
    sim._entry_px = {}; sim.axis_src = {}
    return sim


CASES = [((700, 380), (1279, 250)), ((420, 330), (0, 610)), ((640, 300), (800, 719)), ((900, 500), (1279, 700))]


class ShaftEstimate(unittest.TestCase):
    def test_entry_on_drawn_shaft(self):
        for tip, entry in CASES:
            e = estimate_entry(paper_frame(tip, entry), tip)
            self.assertTrue(e["reliable"], e)
            self.assertLess(line_dist(e["entry_px"], tip, entry), SHAFT_TOL_PX, (tip, entry, e))
            self.assertLess(np.linalg.norm(np.subtract(e["entry_px"], entry)), 40, (tip, entry, e))

    def test_bright_metal_shaft_and_edge_name(self):
        img = np.full((H, W, 3), (40, 50, 90), np.uint8)
        cv2.line(img, (1279, 650), (760, 360), (175, 175, 175), 18, cv2.LINE_AA)
        e = estimate_entry(img, (760, 360))
        self.assertTrue(e["reliable"]); self.assertEqual(e["polarity"], "bright")
        self.assertEqual(edge_name(e["entry_px"], W, H), "der.")

    def test_no_shaft_is_unreliable(self):
        img = np.clip(np.full((H, W, 3), 190.0) + np.random.default_rng(1).normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)
        e = estimate_entry(img, (640, 360))
        self.assertFalse(e["reliable"]); self.assertIn("débil", e["reason"])
        est = ShaftEstimator()
        self.assertEqual(est.update(img, {"derecha": (640, 360)}), {"derecha": None})

    def test_estimator_hold_then_fallback(self):
        tip, entry = CASES[0]
        est = ShaftEstimator({"hold_frames": 3}); good = paper_frame(tip, entry)
        blank = np.full((H, W, 3), 190, np.uint8)
        self.assertIsNotNone(est.update(good, {"derecha": tip})["derecha"])
        for _ in range(3):
            self.assertIsNotNone(est.update(blank, {"derecha": tip})["derecha"])   # retencion breve
        self.assertIsNone(est.update(blank, {"derecha": tip})["derecha"])          # -> trocar fijo
        rep = est.report()["por_mano"]["derecha"]
        self.assertEqual(rep["frames"], 5); self.assertEqual(rep["fiable_pct"], 20.0)

    def test_disabled(self):
        est = ShaftEstimator({"enabled": False})
        self.assertEqual(est.update(paper_frame(*CASES[0]), {"derecha": CASES[0][0]}), {"derecha": None})


class ShaftProjection(unittest.TestCase):
    """El vastago virtual proyectado corre sobre el vastago real dibujado (a menos de SHAFT_TOL_PX)."""

    def project(self, sim, R, t, P):
        c = (R @ np.asarray(P, float).T).T + t
        return (sim.K @ c.T).T[:, :2] / c[:, 2:3]

    def test_projected_shaft_follows_real_shaft(self):
        sim = geom_sim(); R, t = VirtualScope(sim.c).pose()
        for tip, entry in CASES:
            e = estimate_entry(paper_frame(tip, entry), tip)
            o, d = pixel_ray(tip, sim.K, R, t)
            p = o + d * ((0.02 - o[2]) / d[2])                 # punta en el tejido (z = 2 cm) sobre el rayo del pixel
            sim._entry_px = {"derecha": e["entry_px"]}
            ax, L = sim._tool_geom("derecha", p, R, t)
            self.assertEqual(sim.axis_src["derecha"], "imagen")
            u = ax / np.linalg.norm(ax)
            pts = self.project(sim, R, t, [p + u * s for s in np.linspace(0.009, L, 40)])
            pts = [q for q in pts if 0 <= q[0] < W and 0 <= q[1] < H]
            self.assertGreater(len(pts), 10)
            err = max(line_dist(q, tip, entry) for q in pts)
            self.assertLess(err, SHAFT_TOL_PX, (tip, entry, err))
            # 1.3.21 (trocar fijo): el eje proyectado se separa mucho de la pinza real en estos casos
            sim._entry_px = {}
            ax0, _ = sim._tool_geom("derecha", p, R, t)
            u0 = ax0 / np.linalg.norm(ax0)
            q0 = self.project(sim, R, t, [p + u0 * 0.08])[0]
            self.assertGreater(line_dist(q0, tip, entry), 3 * SHAFT_TOL_PX)
            self.assertEqual(sim.axis_src["derecha"], "trocar")

    def test_tool_axis_fallback_is_fixed_trocar(self):
        sim = geom_sim(); p = np.array([0.05, 0.03, 0.02])
        tro = np.asarray(sim.c["virtual_scope"]["trocars_tools"]["izquierda"])
        np.testing.assert_allclose(sim.tool_axis("izquierda", p), tro - p)

    def test_single_port_keeps_fixed_trocars(self):
        sim = geom_sim("uniportal"); R, t = VirtualScope(sim.c).pose()
        self.assertTrue(sim.port)
        sim._entry_px = {"derecha": (1279.0, 300.0)}; p = np.array([0.05, 0.03, 0.02])
        tro = np.asarray(sim.c["virtual_scope"]["trocars_tools"]["derecha"])
        np.testing.assert_allclose(sim.tool_axis("derecha", p, R, t), tro - p)


@unittest.skipUnless(HAVE_ARUCO, "cv2.aruco no disponible")
class PoseGuard(unittest.TestCase):
    """2 marcadores no mueven la pose; 3 o 4 si. aruco.min_markers = 2 recupera el comportamiento anterior."""

    @classmethod
    def setUpClass(cls):
        c = cls.c = app3d.proc_cfg("hemicolectomia_izq"); cls.Wf, cls.Hf = c["field_m"]
        cls.K, cls.dist = intrinsics(W, H, c["camera"]["hfov_deg"])
        cls.R0, cls.t0 = VirtualScope(c).pose()
        with tempfile.TemporaryDirectory() as d:
            cls.sheet = make_sheet(c, os.path.join(d, "s.png"), dpi=100)
        cls.dpm = cls.sheet.shape[1] / 0.297

    def frame(self, shift=(0.0, 0.0), rot_deg=0.0, hide=()):
        Wf, Hf = self.Wf, self.Hf
        A = np.array([[1 / self.dpm, 0, -(0.1485 - Wf / 2)], [0, -1 / self.dpm, 0.105 + Hf / 2], [0, 0, 1]])
        a = np.radians(rot_deg)
        T = np.array([[np.cos(a), -np.sin(a), shift[0]], [np.sin(a), np.cos(a), shift[1]], [0, 0, 1]])
        C = np.array([[1, 0, Wf / 2], [0, 1, Hf / 2], [0, 0, 1]]) @ T @ np.array([[1, 0, -Wf / 2], [0, 1, -Hf / 2], [0, 0, 1]])
        M = self.K @ np.column_stack([self.R0[:, 0], self.R0[:, 1], self.t0]) @ C @ A
        img = np.full((H, W, 3), (60, 70, 105), np.uint8)
        warped = cv2.warpPerspective(cv2.cvtColor(self.sheet, cv2.COLOR_GRAY2BGR), M, (W, H), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full(self.sheet.shape, 255, np.uint8), M, (W, H)) > 0
        img[mask] = warped[mask]
        reg = ArucoRegistrar(self.c, self.K, self.dist)
        for i in hide:                                       # tapar el marcador (pinza encima / fuera de cuadro)
            o = reg.obj[i]; Hw = C
            P = np.array([[x, y, 1.0] for x, y, _ in o]) @ Hw.T
            P = np.column_stack([P[:, 0] / P[:, 2], P[:, 1] / P[:, 2], np.zeros(4)])
            px = (self.K @ (self.R0 @ P.T + self.t0[:, None])).T; px = px[:, :2] / px[:, 2:3]
            cv2.fillConvexPoly(img, cv2.convexHull(px.astype(np.int32)), (60, 70, 105))
            cv2.polylines(img, [cv2.convexHull(px.astype(np.int32))], True, (60, 70, 105), 25)
        return img

    def reg(self, **kw):
        c = dict(self.c); c["aruco"] = {**self.c["aruco"], **kw}
        return ArucoRegistrar(c, self.K, self.dist)

    def test_default_min_markers_is_3(self):
        self.assertEqual(MIN_MARKERS, 3); self.assertEqual(self.reg().min_markers, 3)
        self.assertEqual(shared.data()["sim3d_gpu"]["aruco"]["min_markers"], 3)

    def test_two_markers_keep_previous_pose(self):
        # 1.3.48: el seguimiento con 2 marcadores es nuevo por defecto; aruco.dos_marcadores: retener = congelar como 1.3.47
        r = self.reg(dos_marcadores="retener"); self.assertTrue(r.update(self.frame())); self.assertEqual(r.n_seen, 4)
        R1, t1 = r.pose()
        moved = self.frame(shift=(0.004, -0.003), rot_deg=6.0, hide=(0, 1))
        self.assertTrue(r.update(moved)); self.assertEqual(r.n_seen, 2); self.assertTrue(r.held)
        R2, t2 = r.pose()
        np.testing.assert_allclose(R1, R2); np.testing.assert_allclose(t1, t2)
        self.assertEqual(r.held_frames, 1)
        for _ in range(20):                                   # mas alla de hold_frames: sigue la ultima pose buena
            self.assertTrue(r.update(moved))
        np.testing.assert_allclose(r.pose()[1], t1)

    def test_three_and_four_markers_update(self):
        for hide in ((0,), ()):
            r = self.reg(); r.update(self.frame()); t1 = r.pose()[1].copy()
            moved = self.frame(shift=(0.004, -0.003), rot_deg=6.0, hide=hide)
            self.assertTrue(r.update(moved)); self.assertEqual(r.n_seen, 4 - len(hide)); self.assertFalse(r.held)
            self.assertGreater(np.linalg.norm(r.pose()[1] - t1), 5e-4, hide)

    def test_min_markers_2_restores_old_behaviour(self):
        r = self.reg(min_markers=2); r.update(self.frame()); t1 = r.pose()[1].copy()
        self.assertTrue(r.update(self.frame(shift=(0.004, -0.003), rot_deg=6.0, hide=(0, 1))))
        self.assertEqual(r.n_seen, 2); self.assertFalse(r.held)
        self.assertGreater(np.linalg.norm(r.pose()[1] - t1), 5e-4)

    def test_two_markers_from_start_no_pose(self):
        r = self.reg(); self.assertFalse(r.update(self.frame(hide=(0, 1)))); self.assertEqual(r.n_seen, 2)

    def test_stale_pose_not_revived(self):
        r = self.reg(); r.update(self.frame())
        blank = np.full((H, W, 3), 90, np.uint8)
        for _ in range(r.hold + 1):
            r.update(blank)
        self.assertFalse(r.ok())
        self.assertFalse(r.update(self.frame(hide=(0, 1))))

    def test_hud_label_reports_partial(self):
        sim = app3d.Sim3D.__new__(app3d.Sim3D)
        sim.reg = self.reg(dos_marcadores="retener"); sim.mode = "auto"; sim._mode_prev = "auto"
        sim.pose_frames = {"ar": 0, "virtual": 0, "sin_hoja": 0}
        sim.scope = VirtualScope(self.c)
        sim.pose(self.frame()); self.assertIn("4/4", sim.last_pose_src); self.assertNotIn("retenida", sim.last_pose_src)
        sim.pose(self.frame(hide=(0, 1)))
        self.assertIn("AR ArUco (2/4", sim.last_pose_src); self.assertIn("pose retenida (< 3 marcadores)", sim.last_pose_src)


class JawDiagnostics(unittest.TestCase):
    """Informe: frames con 2 blobs frente a 1 y apertura con 2 blobs. Umbrales sin cambios."""

    def test_thresholds_unchanged(self):
        g = shared.data()["grasp"]
        self.assertEqual((g["close_threshold"], g["open_threshold"]), (0.035, 0.06))
        self.assertEqual((g["close_debounce_s"], g["occlusion_hold_s"]), (0.08, 0.3))
        self.assertEqual((DEBOUNCE_S, OCCLUSION_HOLD_S), (0.08, 0.3))
        self.assertEqual(ColorMarkerTracker().hold, 5)
        self.assertEqual(GraspMonitor(g).thresholds("derecha"), (0.035, 0.06))

    def frame(self, opening_px):
        img = np.full((H, W, 3), (40, 50, 90), np.uint8); tip = (700, 380)
        if opening_px:
            for sg in (-1, 1):
                cv2.circle(img, (tip[0], int(tip[1] + sg * opening_px / 2)), 9, (0, 255, 0), -1)
        else:
            cv2.circle(img, tip, 11, (0, 255, 0), -1)
        return img

    def test_report_fields(self):
        sim = app3d.Sim3D.__new__(app3d.Sim3D)
        sim.h = H; sim._jaw_diag = {}
        sim.tracker = ColorMarkerTracker({"derecha": dict(DEFAULT_MARKERS["derecha"])})
        sim.grasp = GraspMonitor(shared.data()["grasp"])
        hu = H / 2; g = shared.data()["grasp"]
        for k, op in enumerate([60] * 6 + [0] * 4):          # 60 px / 360 = 0.167 (abierta) y luego cerrada
            dets = sim.tracker.update(self.frame(op), g["max_jaw_distance"] * hu, g["second_blob_min_ratio"])
            tips = sim.tracker.tips(dets)
            openings = {kk: sim.tracker.opening_units(sim.tracker.opening.get(kk), hu) for kk in tips}
            sim._jaw_stats(openings)
        r = sim.jaw_report()["derecha"]
        self.assertEqual(r["frames_detectada"], 10); self.assertEqual(r["dos_blobs"], 6); self.assertEqual(r["un_blob"], 4)
        self.assertEqual(r["dos_blobs_pct"], 60.0); self.assertEqual(r["un_blob_motivo"], {"sin_segundo": 4})
        self.assertEqual(r["apertura_dos_blobs"]["n"], 6)
        self.assertAlmostEqual(r["apertura_dos_blobs"]["p50"], 60 / hu, delta=0.01)
        self.assertEqual(r["dos_blobs_sobre_apertura_pct"], 100.0); self.assertEqual(r["dos_blobs_bajo_cierre_pct"], 0.0)

    def test_second_blob_far_reason(self):
        tr = ColorMarkerTracker({"derecha": dict(DEFAULT_MARKERS["derecha"])})
        tr.update(self.frame(400), 0.3 * H / 2, 0.25)        # 400 px > max_jaw_distance: no es la otra mordaza
        self.assertEqual(tr.jaw_blobs["derecha"], 1); self.assertEqual(tr.pair_reason["derecha"], "segundo_lejos")
        tr.update(np.full((H, W, 3), (40, 50, 90), np.uint8))
        self.assertIsNone(tr.jaw_blobs["derecha"])


@unittest.skipUnless(HAVE_TAICHI, "taichi no instalado (solo dependencia ausente)")
class RenderToolsInFront(unittest.TestCase):
    """B: los pixeles del instrumento virtual no quedan tapados por el tejido aunque la punta este bajo la superficie."""

    @classmethod
    def setUpClass(cls):
        cls.sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq")
        R, t = cls.sim.scope.pose()
        for i in range(2):                                   # un paso real: posiciones del tejido en el renderer
            cls.sim.frame(app3d.synthetic_box_frame(cls.sim, R, t, 320, 180), i / 30)

    def render(self, tools, hide_tissue=False):
        sim = self.sim; r = sim.renderer; R, t = sim.scope.pose()
        raw = app3d.synthetic_box_frame(sim, R, t, 320, 180)
        if hide_tissue:
            T = r.t; surf, static = T.surface, r.static
            T.surface = lambda: np.zeros((0, 3), np.int32); r.static = []
            try:
                return r.render(raw, sim.K, R, t, 1.0, tools, 0.97)
            finally:
                T.surface = surf; r.static = static
        return r.render(raw, sim.K, R, t, 1.0, tools, 0.97)

    def buried_tool(self):
        sim = self.sim; R, t = sim.scope.pose()
        o, d = pixel_ray((160, 95), sim.K, R, t)
        p = sim.tissue.surface_point(o, d)
        self.assertIsNotNone(p)
        p = np.asarray(p, float) - np.array([0, 0, 0.006])    # 6 mm bajo la superficie (grasa de 24 mm)
        # vastago casi paralelo a la superficie: todo el instrumento dentro de la grasa (antes, invisible)
        return [{"pos": p, "axis": np.array([1.0, 0.15, 0.0]), "len": 0.12, "jaw": app3d.OPEN, "cautery": False}]

    def coverage(self):
        tools = self.buried_tool()
        only = self.render(tools, hide_tissue=True).astype(int); cam = self.render([], hide_tissue=True).astype(int)
        mask = np.abs(only - cam).sum(2) > 25                   # pixeles del instrumento solo
        mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.assertGreater(mask.sum(), 40)
        full = self.render(tools).astype(int)
        return float((np.abs(full - only).sum(2)[mask] < 25).mean())

    def test_tool_pixels_not_covered_by_tissue(self):
        # 1.3.56: la pinza virtual se ELIMINO: el instrumento no deja ni un pixel (con o sin tejido, delante o no)
        tools = self.buried_tool()
        only = self.render(tools, hide_tissue=True).astype(int); cam = self.render([], hide_tissue=True).astype(int)
        self.assertEqual(int((np.abs(only - cam).sum(2) > 25).sum()), 0)

    def test_old_compositing_hid_the_tool(self):
        rc = self.sim.renderer.rc; rc["tools_in_front"] = False
        try:
            full = self.render(self.buried_tool()).astype(int); base = self.render([]).astype(int)
            self.assertEqual(int(np.abs(full - base).sum()), 0)       # 1.3.56: tampoco con tools_in_front: false
        finally:
            rc.pop("tools_in_front", None)

    def test_live_report_has_new_fields(self):
        sim = self.sim
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None)
        R, t = sim.scope.pose()
        try:
            for i in range(3):
                raw = app3d.synthetic_box_frame(sim, R, t, 320, 180)
                cv2.line(raw, (319, 60), (200, 100), (20, 20, 20), 8)
                for sg in (-1, 1):
                    cv2.circle(raw, (200, 100 + sg * 9), 6, (0, 255, 0), -1)
                sim.frame(raw, 50.0 + i / 30)
            rep = sim.report()["tracking"]
            self.assertIn("mordazas_diag", rep["pinzas"]); self.assertIn("derecha", rep["pinzas"]["mordazas_diag"])
            self.assertIn("eje_vastago", rep); self.assertIn("min_marcadores", rep["hoja_aruco"])
            self.assertIn("fourcc_tras_tamano", {**rep["camara"], "fourcc_tras_tamano": None})
        finally:
            sim.tracker = None; sim.grasp = None


if __name__ == "__main__":
    unittest.main()
