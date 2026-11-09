"""Panel de depuracion del tracking de color (tecla d, v1.3.21): miniatura con la mascara de cada color, cajas y areas
de los blobs, apertura frente a umbrales y estado de la pinza, para capturar (s) y enviar."""
import importlib.util, unittest
import numpy as np

SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(SIM, "taichi/cv2 no disponibles")
class DebugOverlay(unittest.TestCase):
    def test_panel_shows_blobs_opening_and_state(self):
        import cv2
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", {}, procedure="pelvis", verbose=False)
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None); sim.mouse["enabled"] = False
        img = np.full((360, 640, 3), (70, 80, 110), np.uint8)
        cv2.rectangle(img, (200, 200), (208, 220), (230, 200, 0), -1); cv2.rectangle(img, (240, 200), (248, 220), (230, 200, 0), -1)
        base = sim.frame(img.copy(), 0.0)
        sim.debug = True
        out = sim.frame(img.copy(), 0.05)
        lines = sim.debug_lines()
        self.assertIn("izquierda: H 80-100", lines[0]); self.assertIn("blobs 2", lines[0])
        self.assertIn("cierra < 0.035", lines[1]); self.assertIn("ABIERTA", lines[1])
        self.assertIn("blobs 0", lines[2]); self.assertIn("sin pinza", lines[3])
        tr = slice(8, 60), slice(640 - 168, 632)                      # miniatura arriba a la derecha
        self.assertGreater(np.abs(out[tr].astype(int) - base[tr].astype(int)).mean(), 5)


if __name__ == "__main__":
    unittest.main()
