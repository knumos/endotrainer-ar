"""Informe de sesion 3D con diagnostico de tracking (v1.3.20): las sesiones del 9 nov 2026 no permitian saber
resolucion real, HSV, estado de pinzas, hoja ArUco, profundidad ni collar."""
import importlib.util, json, unittest
import numpy as np

SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(SIM, "taichi/cv2 no disponibles")
class TrackingReport(unittest.TestCase):
    def test_report_has_tracking_section(self):
        import cv2
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.sim3d.scoring import summarize
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", {}, procedure="pelvis", verbose=False)
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None); sim.mouse["enabled"] = False
        img = np.full((360, 640, 3), (70, 80, 110), np.uint8)
        cv2.rectangle(img, (300, 200), (315, 230), (230, 200, 0), -1)     # cinta cian (izquierda)
        for i in range(5):
            sim.frame(img, i / 30)
        rep = json.loads(json.dumps(sim.report(), default=float))
        tr = rep["tracking"]
        self.assertEqual(tr["camara"], {"configurada": [640, 360], "real": [640, 360], "coincide": True, "aviso": None})
        self.assertEqual(tr["hsv"]["izquierda"]["lower"], list(DEFAULT_MARKERS["izquierda"]["lower"]))
        self.assertEqual(tr["deteccion_color_pct"]["izquierda"], 100.0)
        self.assertEqual(tr["deteccion_color_pct"]["derecha"], 0.0)
        self.assertIn("agarres_por_mano", tr["pinzas"]); self.assertIn("izquierda", tr["pinzas"]["umbrales"])
        self.assertTrue(tr["profundidad"]["enabled"]); self.assertFalse(tr["collar"]["activado"])   # profundidad ON por defecto (rama oclusion)
        for k in ("reproyeccion_px", "giro_deg", "aviso", "poses_rechazadas"):
            self.assertIn(k, tr["hoja_aruco"])
        summarize(rep)    # el resumen pedagogico no se rompe con la seccion nueva


    def test_camera_size_mismatch_warns_and_rescales(self):
        """La camara entrega otra resolucion que config.yaml: aviso en HUD/informe y frame reescalado a w x h."""
        from endotrainer.sim3d.app3d import Sim3D
        sim = Sim3D(640, 360, "test", "cpu", {}, procedure="pelvis", verbose=False)
        out = sim.frame(np.full((480, 640, 3), 90, np.uint8), 0.0)
        self.assertEqual(out.shape[:2], (360, 640))
        tr = sim.report()["tracking"]["camara"]
        self.assertEqual(tr["real"], [640, 480]); self.assertFalse(tr["coincide"]); self.assertIn("640x480", tr["aviso"])


if __name__ == "__main__":
    unittest.main()
