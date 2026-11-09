"""Modo virtual (tecla v) visible (v1.3.21). Sesion real 1.3.20 del 9 nov 2026: registro 'Laparoscopio virtual 30°',
tracking.modo 'virtual' con 621 poses ArUco aceptadas antes: en virtual la escena 3D sigue al laparoscopio simulado y
NO se alinea con la imagen de la camara (intencionado), lo que se leia como 'la sobreposicion no concuerda'."""
import importlib.util, json, unittest
import numpy as np

SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(SIM, "taichi/cv2 no disponibles")
class VirtualMode(unittest.TestCase):
    def test_virtual_mode_warns_and_detects_visible_sheet(self):
        from endotrainer.sim3d.app3d import Sim3D
        try:
            from tests.test_floor_sheet import FloorSheet
        except ImportError:
            from test_floor_sheet import FloorSheet
        FloorSheet.setUpClass(); img = FloorSheet("test_correct_sheet_no_warning").frame()
        sim = Sim3D(1280, 720, "test", "cpu", {}, procedure="hemicolectomia_izq", verbose=False)
        cap = []; draw = sim.hud.draw
        sim.hud.draw = lambda im, lines, *a, **k: (cap.append(list(lines)), draw(im, lines, *a, **k))[1]
        sim.frame(img.copy(), 0.0)
        self.assertTrue(sim.last_pose_src.startswith("AR ArUco")); self.assertFalse(any("MODO VIRTUAL" in l for l in cap[-1]))
        sim.mode = "virtual"
        for i in range(3):
            sim.frame(img.copy(), 0.1 * (i + 1))
        self.assertIn("tecla v", sim.last_pose_src)
        hud = [l for l in cap[-1] if "MODO VIRTUAL" in l]
        self.assertTrue(hud and "pulsa v para AR" in hud[0])
        tr = json.loads(json.dumps(sim.report(), default=float))["tracking"]
        self.assertEqual(tr["frames_pose"]["ar"], 1); self.assertEqual(tr["frames_pose"]["virtual"], 3)
        self.assertEqual(tr["cambios_modo_v"], 1)
        sim.mode = "auto"; sim.frame(img.copy(), 1.0)
        self.assertFalse(any("MODO VIRTUAL" in l for l in cap[-1]))

    def test_no_sheet_says_so(self):
        from endotrainer.sim3d.app3d import Sim3D
        sim = Sim3D(640, 360, "test", "cpu", {}, procedure="pelvis", verbose=False)
        sim.frame(np.full((360, 640, 3), 90, np.uint8), 0.0)
        self.assertIn("no vista", sim.last_pose_src); self.assertIsNone(sim.mode_hud())


if __name__ == "__main__":
    unittest.main()
