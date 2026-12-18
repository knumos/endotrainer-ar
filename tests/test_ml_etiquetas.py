"""Herramientas de etiquetado ML (tools/ml): autoetiquetado por fundas, collar ArUco y conversion a COCO.

Sin GPU, sin frameworks de ML y sin Taichi. Comprueba tambien que ninguna herramienta de tools/ml importa ultralytics.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import cv2
    OK = hasattr(cv2, "aruco")
except Exception:  # pragma: no cover
    OK = False

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML = os.path.join(RAIZ, "tools", "ml")
sys.path.insert(0, ML)

CFG = {"camera": {"hfov_deg": 70.0},
       "tracking": {"markers": {"izquierda": {"lower": [94, 92, 85], "upper": [110, 255, 255]},
                                "derecha": {"lower": [32, 75, 85], "upper": [48, 255, 255]}}}}
AZUL = (230, 170, 60)     # BGR de la funda izquierda (cian/azul)
VERDE = (90, 210, 150)


def escena(pivot=(640, 400), ang_deg=235.0, largo_funda=150, apertura=0.0, color=AZUL, collar=False):
    """Hoja clara, vastago oscuro desde el borde hasta el pivote y funda(s) de color desde el pivote hacia la punta."""
    img = np.full((720, 1280, 3), 225, np.uint8)
    a = math.radians(ang_deg)                      # direccion pivote -> punta
    u = np.array([math.cos(a), math.sin(a)])
    p = np.array(pivot, float)
    atras = p - u * 900
    cv2.line(img, tuple(p.astype(int)), tuple(atras.astype(int)), (35, 35, 35), 26)
    puntas = []
    for s in (-1, 1) if apertura > 0 else (0,):
        b = a + s * math.radians(apertura)
        ub = np.array([math.cos(b), math.sin(b)])
        q = p + ub * largo_funda
        cv2.line(img, tuple(p.astype(int)), tuple(q.astype(int)), color, 30)
        puntas.append(q)
    if collar:
        dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        mk = cv2.aruco.generateImageMarker(dic, 5, 24)
        c = p - u * 70
        x, y = int(c[0] - 12), int(c[1] - 12)
        img[y:y + 24, x:x + 24] = cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR)
    punta = np.mean(puntas, axis=0)
    return img, p, punta


@unittest.skipUnless(OK, "OpenCV con aruco no disponible")
class Etiquetado(unittest.TestCase):
    def setUp(self):
        import autoetiquetar as A
        self.A = A

    def _fundas(self, img, mano="izquierda"):
        from etiquetas_comun import rangos_hsv
        lo, hi = rangos_hsv(CFG)[mano]
        hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, lo, hi)
        return self.A.etiquetar_fundas(img, m, self.A.gris_trabajo(img))

    def test_cerrada_punta_y_pivote(self):
        img, piv, punta = escena()
        r = self._fundas(img)
        self.assertIsNotNone(r)
        self.assertLess(np.linalg.norm(np.array(r["puntos"][0:2]) - punta), 14)
        self.assertLess(np.linalg.norm(np.array(r["puntos"][2:4]) - piv), 18)
        # el vastago queda detras del pivote, no delante
        v1 = np.array(r["puntos"][8:10])
        self.assertGreater(np.linalg.norm(v1 - punta), np.linalg.norm(piv - punta))

    def test_sentido_no_depende_del_lado(self):
        for ang in (215.0, 300.0, 60.0, 120.0):
            img, piv, punta = escena(pivot=(640, 380), ang_deg=ang)
            r = self._fundas(img)
            self.assertIsNotNone(r, ang)
            self.assertLess(np.linalg.norm(np.array(r["puntos"][0:2]) - punta), 16, ang)

    def test_abierta_dos_mordazas(self):
        img, piv, punta = escena(apertura=22.0)
        r = self._fundas(img)
        self.assertIsNotNone(r)
        self.assertEqual(r["vis"][2], 2)
        self.assertEqual(r["vis"][3], 2)
        self.assertLess(np.linalg.norm(np.array(r["puntos"][2:4]) - np.array(r["puntos"][4:6])), 200)

    def test_collar_detectado_y_pose(self):
        from autoetiquetar import Collar
        from etiquetas_comun import intrinsecos
        img, _, _ = escena(collar=True)
        K, dist = intrinsecos(CFG, 1280, 720)
        cols = Collar(CFG, K, dist).detectar(img)
        self.assertIn("izquierda", cols)
        self.assertEqual(cols["izquierda"]["id"], 5)

    def test_collar_sin_medidas_no_proyecta(self):
        from autoetiquetar import puntos_collar
        from etiquetas_comun import cargar_geometria, intrinsecos
        K, dist = intrinsecos(CFG, 1280, 720)
        g = cargar_geometria()
        col = {"R": np.eye(3), "t": np.array([0.0, 0.0, 0.3])}
        self.assertIsNone(puntos_collar(col, np.array([1.0, 0.0]), g, "pinza_agarre", K, dist))


@unittest.skipUnless(OK, "OpenCV con aruco no disponible")
class FlujoCompleto(unittest.TestCase):
    def test_video_a_coco(self):
        with tempfile.TemporaryDirectory() as d:
            vid = os.path.join(d, "toma.avi")
            w = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
            self.assertTrue(w.isOpened())
            for k in range(12):
                img, _, _ = escena(ang_deg=235.0 + k, apertura=10.0 if k % 2 else 0.0)
                w.write(img)
            w.release()
            cfgp = os.path.join(d, "config.yaml")
            import yaml
            with open(cfgp, "w", encoding="utf-8") as f:
                yaml.safe_dump(CFG, f)
            sal = os.path.join(d, "etiq")
            r = subprocess.run([sys.executable, os.path.join(ML, "autoetiquetar.py"), vid, "--salida", sal, "--config", cfgp,
                                "--paso", "2", "--vistas", "2"], capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            filas = [json.loads(l) for l in open(os.path.join(sal, "toma.etiquetas.jsonl"), encoding="utf-8")]
            self.assertGreater(sum(len(f["instrumentos"]) for f in filas), 0)
            ds = os.path.join(d, "ds")
            r = subprocess.run([sys.executable, os.path.join(ML, "a_coco.py"), sal, vid, "--salida", ds, "--enmascarar", "1.0",
                                "--yolo"], capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            coco = json.load(open(os.path.join(ds, "coco_train.json"), encoding="utf-8"))
            self.assertGreater(len(coco["images"]), 0)
            self.assertGreater(len(coco["annotations"]), 0)
            a = coco["annotations"][0]
            self.assertEqual(len(a["keypoints"]), 18)
            self.assertEqual(len(a["bbox"]), 4)
            self.assertTrue(all(im["file_name"].endswith("_oculto.jpg") for im in coco["images"]))

    def test_sin_ultralytics(self):
        for nombre in os.listdir(ML):
            if nombre.endswith(".py"):
                src = open(os.path.join(ML, nombre), encoding="utf-8").read().lower()
                self.assertNotIn("import ultralytics", src, nombre)
                self.assertNotIn("from ultralytics", src, nombre)
        req = os.path.join(RAIZ, "requirements-ml.txt")
        if os.path.exists(req):
            for linea in open(req, encoding="utf-8"):
                if not linea.strip().startswith("#"):
                    self.assertNotIn("ultralytics", linea.lower())
        self.assertNotIn("ultralytics", open(os.path.join(RAIZ, "requirements.txt"), encoding="utf-8").read().lower())


if __name__ == "__main__":
    unittest.main()
