"""1.3.48: sin pinza virtual en AR (la punta rastreada sigue siendo el punto de interaccion), calibracion guiada por mano
con captura automatica, alineacion punta-hoja (4 toques), seguimiento de la hoja con 2 marcadores y limite de separacion de
las mordazas escalado con el tamano de la cinta. Logica pura salvo los bloques de render (taichi + moderngl)."""
import importlib.util
import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from endotrainer.tracking.jaw_calib import (JawCalibrator, fit_alineacion, aplicar_alineacion, alineacion_a_json,
                                            alineacion_de_json)
from endotrainer.tracking.color_marker import (ColorMarkerTracker, DEFAULT_MARKERS, jaw_cfg, JAW_DEFAULTS)
from endotrainer.core.grasp import GraspMonitor
from endotrainer import shared

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("moderngl") is not None
TARGETS = [(0, (0.00, 0.17), "arriba-izquierda"), (1, (0.25, 0.17), "arriba-derecha"),
           (2, (0.25, 0.00), "abajo-derecha"), (3, (0.00, 0.00), "abajo-izquierda")]


def grasp():
    return GraspMonitor({**shared.data()["grasp"]})


def info(o=0.3, nb=2, mp=0.5, tw=None, pose_ok=True):
    return {"opening": o, "blobs": nb, "mode": "dos" if nb == 2 else "fusion", "mask_pct": mp, "tip_world": tw, "pose_ok": pose_ok}


def run(jc, t0, secs, live, dt=1 / 22):
    """Alimenta al calibrador con la misma lectura durante secs; devuelve el tiempo final."""
    t = t0
    while t - t0 < secs:
        jc.feed(t, live); t += dt
    return t


class CalibracionGuiada(unittest.TestCase):
    def mk(self, targets=False, **kw):
        jc = JawCalibrator(grasp(), **kw)
        if targets:
            jc.targets = list(TARGETS)
        return jc

    def test_orden_por_mano_abierta_cerrada_y_captura_sola(self):
        jc = self.mk(); self.assertEqual(jc.start(["izquierda", "derecha"], 0.0, align=False), "1/4")
        self.assertEqual(jc.steps, [("izquierda", "open"), ("izquierda", "closed"), ("derecha", "open"), ("derecha", "closed")])
        t = run(jc, 0.0, 1.0, {"izquierda": info(0.30, 2)})
        self.assertEqual(jc.step, ("izquierda", "open"))                 # aun no: 1,5 s estables
        b = jc.big(); self.assertIn("IZQUIERDA", b[0]); self.assertIn("ABRE", b[1]); self.assertIn("Mantenla quieta", b[2])
        self.assertTrue(0 < b[3] < 100)
        t = run(jc, t, 0.8, {"izquierda": info(0.30, 2)})
        self.assertEqual(jc.step, ("izquierda", "closed")); self.assertAlmostEqual(jc.values[("izquierda", "open")], 0.30, 2)
        t = run(jc, t, 1.7, {"izquierda": info(0.0, 1)})
        self.assertIn("izquierda", jc.grasp.thr); self.assertEqual(jc.step, ("derecha", "open"))     # otra mano: umbrales aplicados ya
        lo, hi = jc.grasp.thr["izquierda"]; self.assertLess(lo, hi); self.assertTrue(0.0 < lo < 0.30)
        t = run(jc, t, 1.7, {"derecha": info(0.2, 2)}); t = run(jc, t, 1.7, {"derecha": info(0.0, 1)})
        self.assertFalse(jc.active); self.assertTrue(jc.result["ok"]); self.assertEqual(sorted(jc.result["umbrales"]), ["derecha", "izquierda"])
        self.assertIn("PINZAS CALIBRADAS", jc.msg); self.assertIn("por_mano", jc.yaml_snippet())

    def test_si_se_mueve_o_no_se_ve_reinicia_la_cuenta(self):
        jc = self.mk(); jc.start(["izquierda"], 0.0, align=False)
        t = run(jc, 0.0, 1.2, {"izquierda": info(0.30, 2)})
        jc.feed(t, {"izquierda": info(0.10, 2)}); self.assertIn("QUIETA", jc.reason)       # salto de apertura
        t = run(jc, t + 0.05, 1.0, {"izquierda": info(0.10, 2)}); self.assertEqual(jc.step, ("izquierda", "open"))
        jc.feed(t, {"izquierda": info(None, None)}); self.assertIn("No veo", jc.reason); self.assertEqual(jc.big()[3], 0)
        jc.feed(t + 0.1, {"izquierda": info(0.10, 1)}); self.assertIn("1 sola cinta", jc.reason)

    def test_comprobacion_de_color(self):
        jc = self.mk(); jc.start(["izquierda"], 0.0, align=False)
        jc.feed(0.0, {"izquierda": info(0.3, 2, mp=12.0)})
        self.assertIn("12.0 %", jc.reason); self.assertFalse(jc.ok_now)
        self.assertIn("REVISA", jc.color_txt("izquierda"))
        jc.feed(0.1, {"izquierda": info(0.3, 2, mp=0.8)})
        self.assertIn("0.8 %", jc.color_txt("izquierda")); self.assertIn("2 cinta(s)", jc.color_txt("izquierda")); self.assertIn("OK", jc.color_txt("izquierda"))

    def test_cerrada_con_dos_cintas_no_se_captura(self):
        jc = self.mk(); jc.start(["derecha"], 0.0, align=False)
        t = run(jc, 0.0, 1.7, {"derecha": info(0.25, 2)})
        jc.feed(t, {"derecha": info(0.20, 2)}); self.assertIn("Veo 2 cintas", jc.reason)

    def test_cerrada_casi_igual_a_abierta_no_se_captura_e_invertida_repite_la_mano(self):
        jc = self.mk(); jc.start(["izquierda", "derecha"], 0.0, align=False)
        t = run(jc, 0.0, 1.7, {"izquierda": info(0.02, 2)})                 # "abierta" casi cerrada
        jc.feed(t, {"izquierda": info(0.01, 1)}); self.assertIn("Casi igual", jc.reason)   # no se acepta una cerrada sin contraste
        self.assertEqual(jc.step, ("izquierda", "closed"))
        jc.values[("izquierda", "closed")] = 0.30; jc.i = 1                 # defensa: si aun asi llegara invertida
        jc._finish_hand("izquierda")
        self.assertEqual(jc.step, ("izquierda", "open")); self.assertIn("repite", jc.msg); self.assertIn("INVERTIDA", jc.failed["izquierda"])
        self.assertNotIn("izquierda", jc.grasp.thr)

    def test_recalibrar_una_sola_mano_y_manual_y_cancelar(self):
        jc = self.mk(); self.assertEqual(jc.start(["derecha"], 0.0, align=False), "1/2")
        self.assertEqual({h for h, _ in jc.steps}, {"derecha"})
        jc.live = {"derecha": info(0.31, 2)}
        self.assertIn("guardada", jc.capture_now(1.0)); self.assertEqual(jc.step, ("derecha", "closed"))
        jc.auto = False; run(jc, 2.0, 3.0, {"derecha": info(0.0, 1)}); self.assertEqual(jc.step, ("derecha", "closed"))   # sin auto no captura sola
        self.assertIn("CANCELADA", jc.cancel()); self.assertFalse(jc.active)
        self.assertEqual(jc.big(), None)

    def test_alineacion_cuatro_toques_ajusta_y_aplica(self):
        jc = self.mk(targets=True); self.assertEqual(jc.start(["izquierda"], 0.0), "1/6")
        self.assertEqual([p for _, p in jc.steps], ["open", "closed", "touch0", "touch1", "touch2", "touch3"])
        off = np.array([0.008, -0.005]); t = 0.0
        t = run(jc, t, 1.7, {"izquierda": info(0.30, 2)}); t = run(jc, t, 1.7, {"izquierda": info(0.0, 1)})
        self.assertEqual(jc.step, ("izquierda", "touch0"))
        b = jc.big(); self.assertIn("ALINEAR", b[0]); self.assertIn("TOCA", b[1]); self.assertIn("marcador 0", b[1])
        for tid, xy, _ in TARGETS:
            tw = tuple(np.array(xy) - off)               # la punta rastreada cae 8 / -5 mm fuera del punto real
            t = run(jc, t, 1.7, {"izquierda": info(0.0, 1, tw=tw)})
        self.assertFalse(jc.active); r = jc.result
        self.assertTrue(r["ok"]); a = r["alineacion"]["izquierda"]
        self.assertLess(a["residual_mm"], 0.5); self.assertGreater(a["residual_antes_mm"], 8.0); self.assertEqual(a["modelo"], "traslacion")
        self.assertIn("alineación OK", jc.msg)
        m = jc.align["izquierda"]
        np.testing.assert_allclose(aplicar_alineacion(m, np.array(TARGETS[1][1]) - off), TARGETS[1][1], atol=1e-6)

    def test_toque_lejos_o_sin_hoja_no_captura_y_sin_quietud_reinicia(self):
        jc = self.mk(targets=True); jc.start(["derecha"], 0.0, jaws=False)
        self.assertEqual(jc.step, ("derecha", "touch0"))
        jc.feed(0.0, {"derecha": info(0.0, 1, tw=(0.12, 0.08))}); self.assertIn("toca el ID 0", jc.reason)   # 1.3.49: mas cerca de otro
        jc.feed(0.05, {"derecha": info(0.0, 1, tw=(-0.11, 0.17))}); self.assertIn("mm del marcador ID 0", jc.reason)   # > 100 mm
        jc.feed(0.1, {"derecha": info(0.0, 1, tw=(0.0, 0.17), pose_ok=False)}); self.assertIn("hoja ArUco", jc.reason)
        jc.feed(0.2, {"derecha": info(0.0, 2, tw=(0.0, 0.17))}); self.assertIn("CIERRA", jc.reason)
        t = run(jc, 0.3, 1.0, {"derecha": info(0.0, 1, tw=(0.0, 0.17))})
        jc.feed(t, {"derecha": info(0.0, 1, tw=(0.012, 0.17))}); self.assertIn("QUIETA", jc.reason)    # 12 mm de salto

    def test_alineacion_mala_repite_los_cuatro_toques(self):
        jc = self.mk(targets=True); jc.start(["izquierda"], 0.0, jaws=False); t = 0.0
        malos = [(0.0, 0.17), (0.25, 0.17), (0.25, 0.0), (0.0, 0.0)]
        for i, xy in enumerate(malos):                   # cada toque con un error distinto de ~12-30 mm: ajuste inconsistente
            ang = i * 1.7; tw = (xy[0] + 0.03 * np.cos(ang), xy[1] + 0.03 * np.sin(ang))
            t = run(jc, t, 1.7, {"izquierda": info(0.0, 1, tw=tw)})
        self.assertTrue(jc.active); self.assertEqual(jc.step, ("izquierda", "touch0")); self.assertIn("repite", jc.msg)

    def test_ajuste_traslacion_similitud_y_robustez(self):
        G = np.array([p for _, p, _ in TARGETS])
        f = fit_alineacion(G + [0.008, -0.005], G)
        self.assertEqual(f["modelo"], "traslacion"); self.assertLess(f["residual_mm"], 1e-6); self.assertAlmostEqual(f["residual_antes_mm"], 9.43, 1)
        th = np.radians(3); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        M = (G - G.mean(0)) @ Rm.T * 1.05 + G.mean(0) + [0.01, 0.0]
        f = fit_alineacion(M, G); self.assertEqual(f["modelo"], "similitud"); self.assertLess(f["residual_mm"], 1e-6)
        self.assertAlmostEqual(np.degrees(f["rot"]), -3.0, 3)
        M2 = (G - G.mean(0)) * 1.4 + G.mean(0)                          # escala fuera de limites: solo traslacion
        self.assertEqual(fit_alineacion(M2, G)["modelo"], "traslacion")
        j = alineacion_a_json(f); self.assertEqual(set(j), {"modelo", "medido_mm", "real_mm", "escala", "giro_deg", "residual_mm"})
        g = alineacion_de_json(json.loads(json.dumps(j)))
        np.testing.assert_allclose(aplicar_alineacion(g, M[0]), aplicar_alineacion(f, M[0]), atol=1e-4)
        self.assertIsNone(alineacion_de_json({"medido_mm": [0, 0], "real_mm": [0, 0], "escala": 9.0}))
        self.assertIsNone(alineacion_de_json({"foo": 1}))


def two_blobs(cx, cy, sep, r, color=(0, 255, 0), size=(720, 1280)):
    img = np.full((*size, 3), 90, np.uint8)
    cv2.circle(img, (cx - sep // 2, cy), r, color, -1); cv2.circle(img, (cx + sep // 2, cy), r, color, -1)
    return img


class SegundaMordaza(unittest.TestCase):
    def tracker(self, **jaw):
        mk = {"derecha": dict(DEFAULT_MARKERS["derecha"])}
        return ColorMarkerTracker(mk, 80, 10, 0.0, 0, jaw=jaw_cfg({("jaw_" + k): v for k, v in jaw.items()}))

    def test_defaults_nuevos(self):
        self.assertGreater(JAW_DEFAULTS["second_far_size_mult"], 0); self.assertTrue(JAW_DEFAULTS["second_ref_base"])
        self.assertEqual(shared.data()["grasp"]["max_jaw_distance"], 0.3)       # el limite base no cambia

    def test_pinza_cerca_de_la_camara_ya_no_es_segundo_lejos(self):
        img = two_blobs(640, 360, 135, 14)                                      # cintas grandes (~600 px), 135 px de separacion
        old = self.tracker(second_far_size_mult=0.0); old.update(img, 108.0, 0.25)
        self.assertEqual(old.pair_reason["derecha"], "segundo_lejos"); self.assertEqual(old.jaw_blobs["derecha"], 1)
        new = self.tracker(); new.update(img, 108.0, 0.25)
        self.assertEqual(new.pair_reason["derecha"], "dos"); self.assertEqual(new.jaw_blobs["derecha"], 2)
        self.assertGreater(new.opening["derecha"], 108.0); self.assertEqual(new.ext_pairs["derecha"], 1)

    def test_el_limite_escalado_tiene_tope_y_filtra_ruido(self):
        far = self.tracker(); far.update(two_blobs(640, 360, 400, 14), 108.0, 0.25)       # > 3 x 108 = 324 px
        self.assertEqual(far.pair_reason["derecha"], "segundo_lejos")
        img = two_blobs(640, 360, 135, 14)
        cv2.circle(img, (640 + 67, 360), 14, (90, 90, 90), -1); cv2.circle(img, (640 + 67, 360), 4, (0, 255, 0), -1)   # 2o blob diminuto
        t = self.tracker(); t.update(img, 108.0, 0.25)
        self.assertNotEqual(t.jaw_blobs["derecha"], 2)

    def test_segundo_pequeno_se_mide_contra_una_cinta(self):
        # cinta principal inflada (fusionada con un reflejo) y 2a cinta normal: 25 % del principal la descartaba
        img = np.full((720, 1280, 3), 90, np.uint8)
        cv2.circle(img, (600, 360), 30, (0, 255, 0), -1); cv2.circle(img, (680, 360), 9, (0, 255, 0), -1)
        old = self.tracker(second_ref_base=False); old.update(img, 108.0, 0.25)
        self.assertEqual(old.pair_reason["derecha"], "segundo_pequeno")
        new = self.tracker(); new.jaw_ref["derecha"] = float(np.pi * 9 * 9)
        new.update(img, 108.0, 0.25); self.assertEqual(new.pair_reason["derecha"], "dos")


class DosMarcadores(unittest.TestCase):
    """Reutiliza el montaje sintetico de PoseGuard (hoja ArUco proyectada)."""
    from tests.test_overlay_v1322 import PoseGuard as _PG
    setUpClass = classmethod(_PG.setUpClass.__func__)
    frame = _PG.frame; reg = _PG.reg

    def test_por_defecto_refina_con_2_marcadores(self):
        r = self.reg(); r.update(self.frame()); t1 = r.pose()[1].copy()
        mov = self.frame(shift=(0.002, -0.001), rot_deg=1.5, hide=(0, 1))
        self.assertTrue(r.update(mov)); self.assertEqual(r.n_seen, 2); self.assertTrue(r.refined); self.assertFalse(r.held)
        self.assertEqual(r.refined_frames, 1); self.assertGreater(np.linalg.norm(r.pose()[1] - t1), 1e-4)
        truth = self.reg(); truth.update(self.frame(shift=(0.002, -0.001), rot_deg=1.5)); tt = truth.pose()[1]
        e0 = np.linalg.norm(t1 - tt)
        for _ in range(15):
            r.update(mov)
        self.assertLess(np.linalg.norm(r.pose()[1] - tt), 0.25 * e0)         # converge a la pose de 4 marcadores, no se congela
        self.assertLess(np.linalg.norm(r.pose()[1] - tt), 0.0015)            # < 1,5 mm

    def test_guardas_rechazan_saltos_y_retienen(self):
        r = self.reg(); r.update(self.frame()); t1 = r.pose()[1].copy()
        self.assertTrue(r.update(self.frame(shift=(0.004, -0.003), rot_deg=6.0, hide=(0, 1))))
        self.assertTrue(r.held); self.assertFalse(r.refined); self.assertEqual(r.refine_rejected, 1)
        np.testing.assert_allclose(r.pose()[1], t1)
        r2 = self.reg(dos_max_giro_deg=0.5); r2.update(self.frame())
        r2.update(self.frame(shift=(0.002, -0.001), rot_deg=1.5, hide=(0, 1))); self.assertTrue(r2.held)

    def test_modo_retener_y_un_marcador(self):
        r = self.reg(dos_marcadores="retener"); r.update(self.frame()); t1 = r.pose()[1].copy()
        r.update(self.frame(shift=(0.002, -0.001), rot_deg=1.5, hide=(0, 1))); self.assertTrue(r.held)
        np.testing.assert_allclose(r.pose()[1], t1)
        r = self.reg(); r.update(self.frame()); t1 = r.pose()[1].copy()
        r.update(self.frame(shift=(0.002, -0.001), rot_deg=1.5, hide=(0, 1, 2))); self.assertEqual(r.n_seen, 1); self.assertTrue(r.held)
        np.testing.assert_allclose(r.pose()[1], t1)

    def test_sin_pose_previa_no_inventa(self):
        r = self.reg(); self.assertFalse(r.update(self.frame(hide=(0, 1))))

    def test_min_markers_3_por_defecto_y_config_documentada(self):
        self.assertEqual(self.reg().min_markers, 3); self.assertEqual(self.reg().dos_modo, "refinar")
        t = open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read()
        for k in ("dos_marcadores", "dos_max_giro_deg", "dos_max_traslacion_mm", "dos_max_reproj_px"):
            self.assertIn(k, t)


@unittest.skipUnless(HAVE_SIM, "requiere taichi + moderngl")
class SinPinzaVirtualEnAR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d
        cls.app3d = app3d
        cls.sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq")
        R, t = cls.sim.scope.pose()
        for i in range(2):
            cls.sim.frame(app3d.synthetic_box_frame(cls.sim, R, t, 320, 180), i / 30)

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def test_render_novis_no_dibuja_la_pinza_pero_conserva_el_oclusor(self):
        sim = self.app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq")
        try:
            R, t = sim.scope.pose()
            for i in range(2):
                sim.frame(self.app3d.synthetic_box_frame(sim, R, t, 320, 180), i / 30)
            self._novis(sim, R, t)
        finally:
            sim.renderer.release()

    def _novis(self, sim, R, t):
        raw = self.app3d.synthetic_box_frame(sim, R, t, 320, 180)
        from endotrainer.sim3d.ar import pixel_ray
        o, d = pixel_ray((160, 95), sim.K, R, t)
        surf = np.asarray(sim.tissue.surface_point(o, d), float); eye = np.asarray(o, float)
        ax = eye - surf; ax = ax / np.linalg.norm(ax) + np.array([0.9, 0.2, 0.0])
        tl = {"pos": surf.copy(), "axis": ax, "len": 0.12, "jaw": "ABIERTA", "cautery": False}
        render = lambda tools: sim.renderer.render(raw, sim.K, R, t, 1.0, tools, 0.97)
        con = render([dict(tl)]); sin = render([dict(tl, novis=True)]); nada = render([])
        dif = lambda a, b: int(np.abs(a.astype(int) - b.astype(int)).sum())
        self.assertGreater(dif(con, nada), 5000)                         # la pinza virtual se ve...
        self.assertEqual(dif(sin, nada), 0)                              # ...con novis no queda ni pinza ni sombra
        sh = render([dict(tl, novis=True, sombra=True)])                 # (render.pinza_sombra_ar: true conserva solo la sombra)
        self.assertGreater(dif(sh, nada), 0); self.assertLess(dif(sh, nada), 0.3 * dif(con, nada))
        self.assertEqual(sim.renderer.occ_last["ocultas"], 1)

    def test_configuracion_por_defecto_y_clave(self):
        self.assertFalse(self.sim.pinza_virtual_ar)
        from endotrainer.sim3d.app3d import Sim3D
        s2 = Sim3D(160, 90, "test", "cpu", verbose=False, procedure="hemicolectomia_izq", local_cfg={"render": {"pinza_virtual_ar": True}})
        try:
            self.assertTrue(s2.pinza_virtual_ar)
        finally:
            s2.renderer.release()

    def _frame_con_pinza(self, sim, pose_ar, ocultar=None):
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS as DM
        sim.setup_tracking({k: dict(v) for k, v in DM.items()}, {}, None)
        R, t = sim.scope.pose(); seen = []
        sim.pose = lambda raw: (setattr(sim, "pose_ar", pose_ar) or (R, np.ravel(t)))
        orig = sim.renderer.render
        sim.renderer.render = lambda raw, K, R_, t_, ts, tools, op: (seen.append([dict(x) for x in tools]) or orig(raw, K, R_, t_, ts, tools, op))
        try:
            for i in range(3):
                raw = self.app3d.synthetic_box_frame(sim, R, t, 320, 180)
                cv2.line(raw, (319, 60), (200, 100), (20, 20, 20), 8)
                for sg in (-1, 1):
                    cv2.circle(raw, (200, 100 + sg * 9), 6, (0, 255, 0), -1)
                sim.frame(raw, 70.0 + i / 30)
        finally:
            sim.renderer.render = orig; del sim.pose; sim.tracker = None; sim.grasp = None
        return seen[-1]

    def test_ar_oculta_la_pinza_virtual_de_manos_reales_y_virtual_la_dibuja(self):
        # 1.3.50: ya NO se dibuja tampoco en el laparoscopio virtual por defecto (render.pinza_virtual: true la devuelve)
        sim = self.sim; sim.mouse["enabled"] = False
        tools = self._frame_con_pinza(sim, True)
        self.assertTrue(tools and all(x.get("novis") for x in tools))              # AR: invisible (la punta sigue en 'pos')
        self.assertTrue(all("pos" in x for x in tools))
        sim.pinza_virtual = True
        try:
            tools = self._frame_con_pinza(sim, False)
            self.assertTrue(tools and not any(x.get("novis") for x in tools))       # laparoscopio virtual con render.pinza_virtual: true
            self.assertFalse(any(x.get("occ") for x in tools))                      # ...y sin oclusor de camara real
        finally:
            sim.pinza_virtual = False
        sim.pinza_virtual_ar = True
        try:
            tools = self._frame_con_pinza(sim, True)
            self.assertFalse(any(x.get("novis") for x in tools))                    # render.pinza_virtual_ar: true = 1.3.47
        finally:
            sim.pinza_virtual_ar = False


@unittest.skipUnless(HAVE_SIM, "requiere taichi + moderngl")
class FlujoEnLaApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS as DM
        cls.app3d = app3d
        cls.sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq")
        cls.sim.setup_tracking({k: dict(v) for k, v in DM.items()}, {}, None)

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def test_teclas_hud_y_guardado(self):
        from unittest import mock
        sim = self.sim; app3d = self.app3d
        with tempfile.TemporaryDirectory() as d:
            sim.cal_path = os.path.join(d, "cal.json")
            for kc, esperado in ((ord("c"), "1/4"), (ord("1"), "1/2"), (ord("2"), "1/2")):
                app3d._handle_key(sim, kc, mock.Mock(value=0.0), {"hand": "izquierda"}, lambda: None, None)
                self.assertEqual(sim.jcal.progress_txt(), esperado); sim.jaw_calibration_cancel()
            sim.pose_ar = True
            app3d._handle_key(sim, ord("a"), mock.Mock(value=0.0), {"hand": "izquierda"}, lambda: None, None)
            self.assertEqual([p for _, p in sim.jcal.steps], ["touch0", "touch1", "touch2", "touch3"] * 2)
            sim.jaw_calibration_cancel()
            app3d._handle_key(sim, ord("3"), mock.Mock(value=0.0), {"hand": "izquierda"}, lambda: None, None)
            self.assertEqual({h for h, _ in sim.jcal.steps}, {"izquierda"}); sim.jaw_calibration_cancel()
            # flujo completo de la mano izquierda, con vision simulada (vis) -> umbrales, alineacion y archivo
            sim.pose_ar = True; sim.reg.n_seen = 4
            sim.jaw_calibration_step("izquierda")
            self.assertEqual(sim.jcal.progress_txt(), "1/6")
            R, t = sim.scope.pose(); t = np.ravel(t); K = sim.K
            tg = {i: xy for i, xy, _ in sim.jcal.targets}
            self.assertEqual(sorted(tg), [0, 1, 2, 3])
            def px_of(xy, off=(0.0, 0.0)):
                P = np.array([xy[0] + off[0], xy[1] + off[1], 0.0]); c = R @ P + t
                return (K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2])
            T = 0.0
            def hold(op, nb, px=None):
                nonlocal T
                for _ in range(40):
                    T += 1 / 22
                    sim.jaw_cal_feed(T, {"izquierda": op}, {"pose_ar": True, "jaw_blobs": {"izquierda": nb}, "jaw_mode": {}},
                                     {"izquierda": px}, R, t)
            hold(0.30, 2); hold(0.0, 1)
            self.assertEqual(sim.jcal.step[1], "touch0"); self.assertIn("izquierda", sim.grasp.thr)
            for i in range(4):
                hold(0.0, 1, px_of(tg[i], (0.006, 0.004)))
            self.assertIsNone(sim.jaw_cal); self.assertTrue(sim.jaw_cal_result["ok"])
            self.assertLess(sim.jaw_cal_result["alineacion"]["izquierda"]["residual_mm"], 0.5)
            self.assertIn("izquierda", sim.align_models)
            q = sim._align_xy("izquierda", np.array([tg[1][0] + 0.006, tg[1][1] + 0.004, 0.01]))
            np.testing.assert_allclose(q, [tg[1][0], tg[1][1], 0.01], atol=2e-4)
            self.assertEqual(sim._align_xy("derecha", np.array([0.1, 0.1, 0.0])).tolist(), [0.1, 0.1, 0.0])
            saved = json.load(open(sim.cal_path, encoding="utf-8"))
            self.assertIn("izquierda", saved["mordazas"]); self.assertIn("izquierda", saved["alineacion"])
            # recarga en una sesion nueva: umbrales + alineacion; config.yaml (por_mano) manda
            sim.align_models.clear(); sim.grasp.thr.clear()
            got = sim.cal_load(sim.cal_path, set())
            self.assertEqual(got["mordazas"], ["izquierda"]); self.assertEqual(got["alineacion"], ["izquierda"])
            sim.grasp.thr.clear(); self.assertEqual(sim.cal_load(sim.cal_path, {"izquierda"}).get("mordazas"), None)
            rep = sim.tracking_report()["calibracion_pinzas"]
            self.assertIn("izquierda", rep["alineacion"]); self.assertTrue(rep["alineacion_aplicada"]); self.assertFalse(rep["pinza_virtual_ar"])
        sim.cal_path = None; sim.align_models.clear(); sim.grasp.thr.clear()

    def test_cartel_grande_se_dibuja(self):
        from endotrainer.sim3d.app3d import HUD
        h = HUD(); img = np.full((360, 640, 3), 80, np.uint8)
        h.big = ("CALIBRAR MORDAZAS · IZQUIERDA · paso 1 de 4", "ABRE la pinza IZQUIERDA del todo", "Mantenla quieta… 0.8 s", 45, True,
                 "Color IZQ: 0.8 % de la imagen · 2 cinta(s) · OK", "Se captura sola")
        ref = img.copy(); h.draw(img, ["x"]); self.assertGreater(int(np.abs(img.astype(int) - ref.astype(int)).sum()), 50000)
        h.big = None; img2 = ref.copy(); h.draw(img2, ["x"])
        self.assertLess(int(np.abs(img2.astype(int) - ref.astype(int)).sum()), int(np.abs(img.astype(int) - ref.astype(int)).sum()))


class VersionYDocs(unittest.TestCase):
    def _read(self, rel):
        return open(os.path.join(ROOT, rel), encoding="utf-8").read()

    def test_version_y_claves_documentadas(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.54")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.54")
        for rel in ("README.md", "FEATURES.md", os.path.join("docs", "GUIA_PRIMER_USO.md")):
            self.assertIn("1.3.48", self._read(rel), rel)
        g = self._read(os.path.join("docs", "GUIA_PRIMER_USO.md"))
        for k in ("pinza_virtual_ar", "calibracion_mordazas", "alineacion", "second_far_size_mult", "dos_marcadores",
                  "calibracion_pinzas.json", "Mantenla quieta"):
            self.assertIn(k, g)
        e = self._read("config.yaml.example")
        for k in ("pinza_virtual_ar", "calibracion_mordazas", "hold_s", "alineacion", "jaw_second_far_size_mult"):
            self.assertIn(k, e)
        r = self._read("README.md")
        self.assertIn("Todos los derechos reservados", r); self.assertIn("All rights reserved", r)

    def test_no_se_toca_web_ni_se_nombra_el_prototipo(self):
        for rel in ("README.md", "FEATURES.md", os.path.join("docs", "GUIA_PRIMER_USO.md"), "config.yaml.example"):
            t = self._read(rel)
            for bad in ("secure_web", "AUTH_PROTOTIPO", "requirements-secure", "secure-prototype"):
                self.assertNotIn(bad, t, rel)
        self.assertIn("calibracion_pinzas.json", self._read(".gitignore"))


if __name__ == "__main__":
    unittest.main()
