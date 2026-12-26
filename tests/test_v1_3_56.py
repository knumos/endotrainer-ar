"""1.3.56: pinza virtual ELIMINADA por completo + oclusor de la pinza real que solo deja ver pixeles de pinza.

Sesion de Oswaldo 12:55-12:57 (13 dic 2026, v1.3.55): "sigo viendo la pinza virtual y deforma el modelo". El informe dice
pinza_virtual_frames_dibujadas = {} (no se dibujo NINGUNA malla de pinza); lo que se veia era el OCLUSOR: una capsula
geometrica que mostraba la camara entera (hoja blanca bajo la almohadilla) -> "tubo blanco" con punta redondeada y borde
de profundidad (punta_dentro_tejido 70-94 %), desplazado de la pinza real. Un proceso a la vez (taichi + moderngl)."""
import importlib.util
import json
import os
import unittest

import cv2
import numpy as np

from endotrainer.sim3d.oclusion import OCC_DEFAULTS, fondo_vref, occ_cfg, occluder_specs, pixel_pinza, post_with_occlusion

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("moderngl") is not None
DIAG = "/workspace/diag_20261213/y"

# pixeles BGR medidos en la captura py3d_20261213_125641_882253.png (12:56:41), vref de la camara ~0,56-0,70
PX_TUBO_BLANCO = (178, 177, 178)        # "pinza virtual" que veia Oswaldo = hoja blanca dentro del oclusor
PX_TUBO_LADO = (150, 149, 145)          # franja clara junto al vastago (oclusor mas ancho y desplazado)
PX_VASTAGO = (7, 5, 7)
PX_FUNDA_AZUL = (156, 132, 72)
PX_MORDAZA = (23, 23, 19)


class CompuertaDelOclusor(unittest.TestCase):
    def test_hoja_blanca_no_pasa_y_la_pinza_si(self):
        for vref in (0.56, 0.65, 0.72):
            self.assertLess(float(pixel_pinza(PX_TUBO_BLANCO, vref)), 0.05, vref)
            self.assertLess(float(pixel_pinza(PX_TUBO_LADO, vref)), 0.05, vref)
            for px in (PX_VASTAGO, PX_FUNDA_AZUL, PX_MORDAZA):
                self.assertGreater(float(pixel_pinza(px, vref)), 0.95, (px, vref))

    def test_funda_verde_y_cian_pasan_por_saturacion(self):
        for px in ((60, 200, 60), (200, 200, 40), (40, 180, 220)):     # verde, cian, amarillo (BGR) aunque sean claros
            self.assertGreater(float(pixel_pinza(px, 0.75)), 0.95, px)

    def test_fondo_vref(self):
        f = np.full((180, 320, 3), 200, np.uint8); f[60:120, 100:220] = 10
        self.assertAlmostEqual(fondo_vref(f), 200 / 255, places=2)
        self.assertEqual(fondo_vref(None), 0.7)

    def test_defaults_y_config(self):
        c = occ_cfg(None)
        self.assertTrue(c["solo_pixeles_pinza"]); self.assertFalse(c["profundidad"]); self.assertEqual(c["dilatacion"], 2.5)
        c = occ_cfg({"solo_pixeles_pinza": "false", "profundidad": "si"})
        self.assertFalse(c["solo_pixeles_pinza"]); self.assertTrue(c["profundidad"])
        self.assertEqual(occ_cfg(True)["dilatacion"], OCC_DEFAULTS["dilatacion"])

    def test_shader_lleva_compuerta_y_profundidad_opcional(self):
        src = post_with_occlusion("in vec2 uv; out vec4 o;\nvoid main(){ vec3 s; float wsum;\n  s /= wsum;\n}")
        for k in ("occ_peso", "occ_vref", "occ_gate", "occ_depth", "if (occ_depth < 0.5) w_ = 1.0;"):
            self.assertIn(k, src)

    def test_capsula_mas_ancha(self):
        tl = {"pos": np.zeros(3), "axis": np.array([0, 0, 1.0]), "len": 0.1, "jaw": "CERRADA", "occ": True}
        sp = occluder_specs([tl], occ_cfg(None))
        self.assertAlmostEqual(sp[1][1], 0.00625)


class DatosDeLaSesion(unittest.TestCase):
    @unittest.skipUnless(os.path.isdir(DIAG), "sin datos de la sesion 12:55")
    def test_no_se_dibujo_pinza_virtual_y_si_el_oclusor(self):
        import glob
        fs = sorted(glob.glob(os.path.join(DIAG, "entreno3d_*.json")))
        self.assertEqual(len(fs), 3)
        for f in fs:
            d = json.load(open(f, encoding="utf-8")); t = d["tracking"]
            self.assertEqual(t["calibracion_pinzas"]["pinza_virtual_frames_dibujadas"], {})
            o = t["oclusion_pinza"]
            self.assertGreater(o["frames_con_oclusor_pct"], 80)
            dentro = sum(o["punta_dentro_tejido"].values()); vistos = sum(o["por_mano"].values())
            self.assertGreater(dentro / vistos, 0.2)


@unittest.skipUnless(HAVE_SIM, "requiere taichi + moderngl")
class SinPinzaVirtual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d
        cls.A = app3d
        cls.sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq",
                              local_cfg={"render": {"pinza_virtual": True, "pinza_virtual_ar": True, "pinza_sombra_ar": True}})
        cls.R, cls.t = cls.sim.scope.pose()
        for i in range(2):
            cls.sim.frame(app3d.synthetic_box_frame(cls.sim, cls.R, cls.t, 320, 180), i / 30)

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def test_a_config_se_lee_y_se_ignora(self):
        s = self.sim
        self.assertFalse(s.pinza_virtual); self.assertFalse(s.pinza_virtual_ar); self.assertFalse(s.pinza_sombra_ar)
        self.assertEqual(s.pinza_virtual_cfg, {"pinza_virtual": True, "pinza_virtual_ar": True, "pinza_sombra_ar": True})

    def _tool(self, px=(160, 95)):
        from endotrainer.sim3d.ar import pixel_ray
        o, d = pixel_ray(px, self.sim.K, self.R, self.t)
        surf = np.asarray(self.sim.tissue.surface_point(o, d), float)
        ax = np.asarray(o, float) - surf; ax = ax / np.linalg.norm(ax) + np.array([0.9, 0.2, 0.0])
        return {"pos": surf.copy(), "axis": ax, "len": 0.12, "jaw": "ABIERTA", "cautery": False}

    def test_b_el_renderer_nunca_dibuja_mallas_de_instrumento(self):
        sim = self.sim; raw = self.A.synthetic_box_frame(sim, self.R, self.t, 320, 180); tl = self._tool()
        render = lambda tools: sim.renderer.render(raw, sim.K, self.R, self.t, 1.0, tools, 0.97)
        nada = render([])
        for extra in ({}, {"sombra": True}, {"novis": False}, {"cautery": True}):
            img = render([dict(tl, **extra)])
            self.assertEqual(int(np.abs(img.astype(int) - nada.astype(int)).sum()), 0, extra)

    def test_c_oclusor_no_deja_ver_la_hoja_blanca_pero_si_la_pinza(self):
        sim = self.sim; tl = dict(self._tool(), occ=True, occ_eje=True)
        raw = self.A.synthetic_box_frame(sim, self.R, self.t, 320, 180)
        render = lambda f, tools: sim.renderer.render(f, sim.K, self.R, self.t, 1.0, tools, 0.97).astype(int)
        blanco = raw.copy(); blanco[:] = 235                                  # camara: hoja blanca en todas partes
        d_blanco = np.abs(render(blanco, [tl]) - render(blanco, [])).sum()
        oscuro = blanco.copy(); oscuro[60:130, 120:200] = 15                  # pinza negra bajo la punta
        d_oscuro = np.abs(render(oscuro, [tl]) - render(oscuro, [])).sum()
        self.assertLess(d_blanco, 0.02 * max(d_oscuro, 1))
        self.assertGreater(d_oscuro, 3000)
        render(oscuro, [tl]); self.assertGreaterEqual(sim.renderer.occ_last["oclusores"], 1)
        sim.renderer.occ_cfg["solo_pixeles_pinza"] = False                    # sin compuerta: el "tubo blanco" de 1.3.55
        try:
            self.assertGreater(np.abs(render(blanco, [tl]) - render(blanco, [])).sum(), 3000)
        finally:
            sim.renderer.occ_cfg["solo_pixeles_pinza"] = True

    def test_d_flujo_oclusor_en_la_punta_real_no_en_la_alineada(self):
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS as DM
        sim = self.sim; sim.mouse["enabled"] = False
        sim.setup_tracking({k: dict(v) for k, v in DM.items()}, {}, None)
        seen = []
        sim.pose = lambda raw: (setattr(sim, "pose_ar", True) or (self.R, np.ravel(self.t)))
        orig = sim.renderer.render
        sim.renderer.render = lambda raw, K, R_, t_, ts, tools, op: (seen.append([dict(x) for x in tools]) or orig(raw, K, R_, t_, ts, tools, op))
        sim.align_models = {"izquierda": {}, "derecha": {}}
        sim._align_xy = lambda hand, p: np.asarray(p, float) + np.array([0.012, 0.0, 0.0])   # alineacion de 12 mm
        try:
            for i in range(4):
                raw = self.A.synthetic_box_frame(sim, self.R, self.t, 320, 180)
                cv2.line(raw, (319, 60), (200, 100), (20, 20, 20), 8)
                for sg in (-1, 1):
                    cv2.circle(raw, (200, 100 + sg * 9), 6, (0, 255, 0), -1)
                sim.frame(raw, 90.0 + i / 30)
        finally:
            sim.renderer.render = orig; del sim.pose; del sim._align_xy; sim.align_models = {}
            sim.tracker = None; sim.grasp = None
        tools = seen[-1]
        self.assertTrue(tools and all(x.get("novis") for x in tools))
        occ = [x for x in tools if x.get("occ")]
        self.assertTrue(occ)
        for x in occ:
            self.assertIn("occ_pos", x)
            self.assertAlmostEqual(float(np.linalg.norm(np.asarray(x["pos"]) - np.asarray(x["occ_pos"]))), 0.012, places=3)
            q = np.asarray(sim.K, float) @ (np.asarray(self.R, float) @ np.asarray(x["occ_pos"], float) + np.ravel(self.t))
            uv = q[:2] / q[2]
            self.assertLess(float(np.hypot(uv[0] - 200, uv[1] - 100)), 30.0)
        self.assertEqual(sim.pinza_virtual_frames, {})

    def test_e_informe(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn('"pinza_virtual_eliminada": True', src)
        self.assertIn("pinza_virtual_config_ignorada", src)


class VersionYDocs(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.78")
        with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["version"], "1.3.78")

    def test_docs(self):
        for name in ("README.md", "FEATURES.md", os.path.join("docs", "GUIA_PRIMER_USO.md"), "config.yaml.example"):
            with open(os.path.join(ROOT, name), encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("1.3.56", txt, name)
        with open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8") as f:
            ex = f.read()
        self.assertIn("solo_pixeles_pinza", ex); self.assertIn("profundidad", ex)


if __name__ == "__main__":
    unittest.main()
