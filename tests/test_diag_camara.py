"""1.3.26: tools/diag_camara.py (herramienta copiada de phys/exp-rendimiento 35ece14). Solo diagnostico: no cambia la
apertura de la camara del simulador. Camara falsa: YUY2 a 1280x720 da 5 fps; MJPG o 640x480 dan 30 (USB 2.0 tipico)."""
import os, stat, tempfile, unittest
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    import importlib.util
    spec = importlib.util.spec_from_file_location("diag_camara", os.path.join(ROOT, "tools", "diag_camara.py"))
    D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
    return D


class TestDiagCamara(unittest.TestCase):
    def test_probe_y_recomendacion(self):
        D = load()
        class FakeCap:
            """YUY2 a 1280x720 da 5 fps; MJPG o 640x480 dan 30 (caso tipico USB 2.0)."""
            def __init__(self, idx, api, params=None):
                self.p = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480, cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"YUY2")}
                for k in range(0, len(params or []), 2):
                    self.p[params[k]] = params[k + 1]
            def isOpened(self): return True
            def set(self, k, v): self.p[k] = v; return True
            def get(self, k): return self.p.get(k, 30.0)
            def read(self):
                w, h = int(self.p[cv2.CAP_PROP_FRAME_WIDTH]), int(self.p[cv2.CAP_PROP_FRAME_HEIGHT])
                mj = D.fourcc_str(self.p[cv2.CAP_PROP_FOURCC]) == "MJPG"
                import time; time.sleep(1 / 30 if (mj or w * h <= 640 * 480) else 1 / 5)
                return True, np.zeros((h, w, 3), np.uint8)
            def release(self): pass
        rows = [D.probe(0, "dshow", f, sz, secs=0.6, warmup=0, capture_cls=FakeCap) for f in ("YUY2", "MJPG") for sz in ("640x480", "1280x720")]
        rp = D.probe(0, "dshow", "MJPG", "1280x720", secs=0.4, warmup=0, capture_cls=FakeCap, method="params")
        self.assertEqual((rp["metodo"], rp["formato_real"], rp["real"]), ("params", "MJPG", "1280x720"))
        slow = [r for r in rows if r["pedido_formato"] == "YUY2" and r["pedido"] == "1280x720"][0]
        self.assertLess(slow["fps_medido"], 8)
        best, cfg = D.recommend(rows)
        self.assertEqual((best["pedido_formato"], best["real"]), ("MJPG", "1280x720"))
        self.assertIn("fourcc: MJPG", cfg); self.assertIn("width: 1280", cfg)
        md = D.to_markdown(rows, best, cfg, {"fecha": "x", "camara": 0, "secs": 0.6})
        self.assertIn("| backend |", md); self.assertIn("config.yaml", md)


    def test_lanzador_y_sin_cambios_en_camara(self):
        b = open(os.path.join(ROOT, "diag_camara_windows.bat"), "rb").read(); b.decode("ascii")
        self.assertIn(b"tools\\diag_camara.py", b)
        from endotrainer.core import camera
        self.assertNotIn("abrir_con_params", open(camera.__file__, encoding="utf-8").read())

    def test_main_escribe_privado(self):
        D = load()
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "informes")
            row = {"backend": "dshow", "metodo": "set", "pedido_formato": "MJPG", "pedido": "640x480", "abre": True, "real": "640x480",
                   "fps_medido": 30.0, "tamano_aplicado": True, "formato_aplicado": True, "formato_real": "MJPG"}
            from unittest.mock import patch
            with patch.object(D, "probe", return_value=row):
                D.main(["--backends", "dshow", "--formats", "MJPG", "--sizes", "640x480", "--metodos", "set", "--out", out, "--secs", "0.1"])
            names = os.listdir(out); self.assertEqual(len(names), 3)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o700)
                for n in names:
                    self.assertEqual(stat.S_IMODE(os.stat(os.path.join(out, n)).st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
