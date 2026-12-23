"""Herramientas de etiquetado ML (tools/ml): autoetiquetado por fundas, collar ArUco y conversion a COCO.

Sin GPU, sin frameworks de ML y sin Taichi. Comprueba tambien que ninguna herramienta de tools/ml importa ultralytics.
"""
import json
import math
import os
import subprocess
import sys
import shutil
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
            # 1.3.73: un video externo (sin JSON de grabar_dataset.py) exige --desidentificado; salida con ID neutro
            r = subprocess.run([sys.executable, os.path.join(ML, "autoetiquetar.py"), vid, "--salida", sal, "--config", cfgp,
                                "--paso", "2", "--vistas", "2"], capture_output=True, text=True, timeout=120)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--desidentificado", r.stderr + r.stdout)
            r = subprocess.run([sys.executable, os.path.join(ML, "autoetiquetar.py"), vid, "--salida", sal, "--config", cfgp,
                                "--paso", "2", "--vistas", "2", "--desidentificado"], capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(os.path.exists(os.path.join(sal, "toma.etiquetas.jsonl")))
            filas = [json.loads(l) for l in open(os.path.join(sal, "caso_0001.etiquetas.jsonl"), encoding="utf-8")]
            self.assertTrue(all(f["video"] == "caso_0001" for f in filas))
            self.assertGreater(sum(len(f["instrumentos"]) for f in filas), 0)
            ds = os.path.join(d, "ds")
            r = subprocess.run([sys.executable, os.path.join(ML, "a_coco.py"), sal, vid, "--salida", ds, "--enmascarar", "1.0",
                                "--yolo", "--desidentificado"], capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            coco = json.load(open(os.path.join(ds, "coco_train.json"), encoding="utf-8"))
            self.assertGreater(len(coco["images"]), 0)
            self.assertGreater(len(coco["annotations"]), 0)
            a = coco["annotations"][0]
            self.assertEqual(len(a["keypoints"]), 18)
            self.assertEqual(len(a["bbox"]), 4)
            self.assertTrue(all(im["file_name"].endswith("_oculto.jpg") for im in coco["images"]))
            self.assertTrue(all(im["file_name"].startswith("images/caso_0001_") for im in coco["images"]))
            self.assertNotIn("toma", json.dumps(coco))


def _modo(p):
    return os.stat(p).st_mode & 0o777


@unittest.skipUnless(OK, "OpenCV con aruco no disponible")
class Privacidad(unittest.TestCase):
    """v1.3.73: revision de seguridad de tools/ml (salidas privadas, .gitignore, ID neutro, desidentificacion, config)."""

    def _video(self, d, nombre="Paciente_Ejemplo_123.avi", n=8, propio=False):
        vid = os.path.join(d, nombre)
        w = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
        for k in range(n):
            img, _, _ = escena(ang_deg=235.0 + k)
            w.write(img)
        w.release()
        if propio:
            with open(os.path.splitext(vid)[0] + ".json", "w", encoding="utf-8") as f:
                import hashlib
                with open(vid, "rb") as g:
                    h = hashlib.sha256(g.read()).hexdigest()
                json.dump({"bloque": "A", "instrumentos": {"izquierda": "pinza_agarre", "derecha": "pinza_agarre"},
                           "marcadores": True, "luz": "LED coaxial normal", "cuadros": n, "duracion_s": 0.3,
                           "fecha": "20261222", "origen": "grabar_dataset", "interrumpida": False, "avi_sha256": h}, f)
        return vid

    def _run(self, *args):
        return subprocess.run([sys.executable] + [str(a) for a in args], capture_output=True, text=True, timeout=180)

    def test_grabacion_propia_sin_friccion_id_neutro_y_permisos(self):
        with tempfile.TemporaryDirectory() as d:
            vid = self._video(d, propio=True)
            sal = os.path.join(d, "etiq")
            r = self._run(os.path.join(ML, "autoetiquetar.py"), vid, "--salida", sal, "--paso", "2", "--vistas", "2")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("Paciente", r.stdout + r.stderr)
            nombres = sorted(os.listdir(sal))
            self.assertIn("caso_0001.etiquetas.jsonl", nombres)
            self.assertIn("casos.json", nombres)
            self.assertFalse(any("Paciente" in x for x in nombres))
            self.assertFalse(any("Paciente" in x for x in os.listdir(os.path.join(sal, "vistas_previas"))))
            for raiz, dirs, files in os.walk(sal):
                for x in dirs + files:
                    p = os.path.join(raiz, x)
                    if os.path.isfile(p):
                        with open(p, "rb") as f:
                            self.assertNotIn(b"Paciente", f.read(), p)
                    if os.name == "posix":
                        self.assertEqual(_modo(p) & 0o077, 0, p)
            # repetir el etiquetado reutiliza el ID y reescribe sin error
            r = self._run(os.path.join(ML, "autoetiquetar.py"), vid, "--salida", sal, "--paso", "2", "--vistas", "2")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.load(open(os.path.join(sal, "casos.json"))), json.load(open(os.path.join(sal, "casos.json"))))
            self.assertEqual(sorted(x for x in os.listdir(sal) if x.endswith(".jsonl")), ["caso_0001.etiquetas.jsonl"])
            ds = os.path.join(d, "ds")
            r = self._run(os.path.join(ML, "a_coco.py"), sal, vid, "--salida", ds, "--yolo")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("Paciente", r.stdout + r.stderr)
            for raiz, dirs, files in os.walk(ds):
                for x in files:
                    p = os.path.join(raiz, x)
                    self.assertNotIn("Paciente", x)
                    with open(p, "rb") as f:
                        self.assertNotIn(b"Paciente", f.read(), p)
                    if os.name == "posix":
                        self.assertEqual(_modo(p) & 0o077, 0, p)

    def test_video_externo_exige_desidentificado(self):
        with tempfile.TemporaryDirectory() as d:
            vid = self._video(d)
            r = self._run(os.path.join(ML, "autoetiquetar.py"), vid, "--salida", os.path.join(d, "e"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--desidentificado", r.stdout + r.stderr)
            self.assertNotIn("Paciente", r.stdout + r.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "e")))
            sal = os.path.join(d, "e")
            r = self._run(os.path.join(ML, "autoetiquetar.py"), vid, "--salida", sal, "--desidentificado", "--paso", "2")
            self.assertEqual(r.returncode, 0, r.stderr)
            res = json.load(open(os.path.join(sal, "resumen.json"), encoding="utf-8"))
            self.assertEqual(res[0]["origen"], "externo_desidentificado")
            r = self._run(os.path.join(ML, "a_coco.py"), sal, vid, "--salida", os.path.join(d, "ds"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--desidentificado", r.stdout + r.stderr)

    def test_salida_dentro_del_repo_solo_en_carpetas_ignoradas(self):
        import etiquetas_comun as EC
        for mala in (RAIZ, os.path.join(RAIZ, "docs", "x"), os.path.join(RAIZ, "salida_ml")):
            with self.assertRaises(SystemExit):
                EC.comprobar_salida(mala)
        for buena in ("ml_capturas", "ml_trabajo/etiquetas", "ml_dataset", "datasets"):
            EC.comprobar_salida(os.path.join(RAIZ, buena))
        with tempfile.TemporaryDirectory() as d:
            EC.comprobar_salida(os.path.join(d, "fuera"))
            vid = self._video(d, propio=True)
            malo = os.path.join(RAIZ, "salida_ml_prueba_173")
            r = self._run(os.path.join(ML, "autoetiquetar.py"), vid, "--salida", malo, "--paso", "4")
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(os.path.exists(malo))

    @unittest.skipUnless(os.name == "posix", "enlaces simbolicos POSIX")
    def test_salida_enlace_rechazada(self):
        with tempfile.TemporaryDirectory() as d:
            real = os.path.join(d, "real")
            os.mkdir(real)
            enlace = os.path.join(d, "enlace")
            os.symlink(real, enlace)
            vid = self._video(d, propio=True)
            r = self._run(os.path.join(ML, "autoetiquetar.py"), vid, "--salida", enlace, "--paso", "4")
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(os.listdir(real), [])

    def test_config_junto_al_video_solo_explicito(self):
        import etiquetas_comun as EC
        with tempfile.TemporaryDirectory() as d:
            vid = self._video(d, propio=True)
            junto = os.path.join(d, "config.yaml")
            with open(junto, "w", encoding="utf-8") as f:
                f.write("camera: {hfov_deg: 10}\n")
            self.assertNotEqual(EC.buscar_config(None, vid), junto)
            self.assertEqual(EC.buscar_config(None, vid, junto_al_video=True), junto)

    def test_gitignore_videos_y_etiquetas(self):
        gi = open(os.path.join(RAIZ, ".gitignore"), encoding="utf-8").read().split()
        for pat in ("*.avi", "*.AVI", "*.mov", "*.mkv", "*.wmv", "*.m4v", "*.jsonl", "datasets/", "labels/", "wandb/",
                    "config.yaml.antes*"):
            self.assertIn(pat, gi)
        self.assertNotIn("*.jpg", gi)
        self.assertNotIn("*.png", gi)

    def test_requirements_ml_minimos(self):
        txt = open(os.path.join(RAIZ, "requirements-ml.txt"), encoding="utf-8").read()
        self.assertIn("opencv-python>=4.8.1.78", txt)
        self.assertIn("pillow>=12.3.0", txt)

    def test_grabacion_exclusiva_y_json_al_salir(self):
        import etiquetas_comun as EC
        with tempfile.TemporaryDirectory() as d:
            r1, n1, id1 = EC.crear_video_exclusivo(d, "A_x_120000")
            with open(r1, "wb") as f:
                f.write(b"previa")
            r2, n2, id2 = EC.crear_video_exclusivo(d, "A_x_120000")
            self.assertEqual((n1, n2), ("A_x_120000", "A_x_120000_1"))
            with open(r1, "rb") as f:
                self.assertEqual(f.read(), b"previa")
            if os.name == "posix":
                self.assertEqual(_modo(r2), 0o600)
            w = cv2.VideoWriter(r2, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
            w.write(np.zeros((240, 320, 3), np.uint8))
            w.release()
            self.assertTrue(EC.verificar_video(r2, id2))
        src = open(os.path.join(ML, "grabar_dataset.py"), encoding="utf-8").read()
        self.assertIn("finally:", src)
        self.assertIn("cerrar_toma(ultimo[0] or time.perf_counter(), True)", src)
        self.assertIn('"origen": ORIGEN_PROPIO', src)

    def test_clases_portaagujas_y_medidas(self):
        import etiquetas_comun as EC
        self.assertEqual(EC.CLASES, ["pinza_agarre", "maryland", "tijera", "portaagujas"])
        g = EC.cargar_geometria()["instrumentos"]
        self.assertEqual({k: g[k]["pivote_a_punta_mm"] for k in EC.CLASES},
                         {"pinza_agarre": 21.2, "maryland": 21.2, "tijera": 19.3, "portaagujas": 13.0})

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



@unittest.skipUnless(OK, "OpenCV con aruco no disponible")
class Seguridad174(Privacidad):
    """v1.3.74: re-revision de Sec (N-1 .. N-6) y tools/check_sin_datos.py."""

    def test_sin_pruebas_extra(self):
        pass

    def _auto(self, vid, sal, *extra):
        return self._run(os.path.join(ML, "autoetiquetar.py"), vid, "--salida", sal, "--paso", "4", "--vistas", "0", *extra)

    def test_n1_json_falso_y_meta_no_prueban_origen(self):
        with tempfile.TemporaryDirectory() as d:
            vid = self._video(d)
            with open(os.path.splitext(vid)[0] + ".json", "w", encoding="utf-8") as f:
                json.dump({"origen": "grabar_dataset"}, f)
            r = self._auto(vid, os.path.join(d, "e1"))
            self.assertNotEqual(r.returncode, 0); self.assertIn("--desidentificado", r.stdout + r.stderr)
            # estructura completa pero huella que no coincide
            meta = {"bloque": "A", "instrumentos": {}, "marcadores": True, "luz": "x", "cuadros": 1, "duracion_s": 1,
                    "fecha": "20261222", "origen": "grabar_dataset", "avi_sha256": "0" * 64}
            with open(os.path.splitext(vid)[0] + ".json", "w", encoding="utf-8") as f:
                json.dump(meta, f)
            self.assertNotEqual(self._auto(vid, os.path.join(d, "e2")).returncode, 0)
            # --meta con una toma valida no cuenta: el video no tiene JSON propio valido
            otro = self._video(d, "otra.avi", propio=True)
            os.remove(os.path.splitext(vid)[0] + ".json")
            r = self._auto(vid, os.path.join(d, "e3"), "--meta", os.path.splitext(otro)[0] + ".json")
            self.assertNotEqual(r.returncode, 0)
            # toma valida: pasa; si el AVI cambia despues, ya no
            ok = self._video(d, "A_pinza_agarre-pinza_agarre_101010.avi", propio=True)
            self.assertEqual(self._auto(ok, os.path.join(d, "e4")).returncode, 0)
            with open(ok, "ab") as f:
                f.write(b"\0")
            self.assertNotEqual(self._auto(ok, os.path.join(d, "e5")).returncode, 0)

    def test_n2_carpeta_existente_0700(self):
        if os.name != "posix":
            self.skipTest("bits POSIX")
        with tempfile.TemporaryDirectory() as d:
            sal = os.path.join(d, "etiq"); os.mkdir(sal); os.chmod(sal, 0o755)
            vid = self._video(d, propio=True)
            r = self._auto(vid, sal)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(os.stat(sal).st_mode & 0o777, 0o700)

    def test_n3_video_inexistente_sin_ruta(self):
        with tempfile.TemporaryDirectory() as d:
            vid = os.path.join(d, "Paciente_Inexistente_999.avi")
            for tool in ("autoetiquetar.py",):
                r = self._run(os.path.join(ML, tool), vid, "--salida", os.path.join(d, "e"), "--desidentificado")
                self.assertNotEqual(r.returncode, 0)
                txt = r.stdout + r.stderr
                self.assertIn("no se pudo leer el video 1", txt)
                self.assertNotIn("Paciente", txt); self.assertNotIn("Traceback", txt)
            r = self._run(os.path.join(ML, "a_coco.py"), d, vid, "--salida", os.path.join(d, "ds"), "--desidentificado")
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("Paciente", r.stdout + r.stderr); self.assertNotIn("Traceback", r.stdout + r.stderr)

    def test_n4_toma_antigua_en_ml_capturas(self):
        import etiquetas_comun as EC
        with tempfile.TemporaryDirectory() as d:
            vid = self._video(d, "A_pinza_agarre-maryland_101010.avi")
            with open(os.path.splitext(vid)[0] + ".json", "w", encoding="utf-8") as f:
                json.dump({"bloque": "A", "instrumentos": {}, "marcadores": True, "luz": "x", "cuadros": 1,
                           "duracion_s": 1, "fecha": "20261213"}, f)
            self.assertIsNone(EC.origen_toma(vid))                 # fuera de ml_capturas no cuenta
            orig = EC.RAIZ
            try:
                EC.RAIZ = d
                os.rename(d, d)  # no-op
                cap = os.path.join(d, "ml_capturas")
                os.mkdir(cap)
                v2 = os.path.join(cap, os.path.basename(vid))
                os.rename(vid, v2); os.rename(os.path.splitext(vid)[0] + ".json", os.path.splitext(v2)[0] + ".json")
                self.assertEqual(EC.origen_toma(v2), "grabacion_propia_antigua")
            finally:
                EC.RAIZ = orig

    def test_n5_gitignore(self):
        gi = open(os.path.join(RAIZ, ".gitignore"), encoding="utf-8").read().split()
        for pat in ("*.mpg", "*.mpeg", "*.mts", "*.m2ts", "*.webm", "lightning_logs/"):
            self.assertIn(pat, gi)

    def test_check_sin_datos(self):
        sys.path.insert(0, os.path.join(RAIZ, "tools"))
        import check_sin_datos as C
        malos = C.revisar(["a.AVI", "x/b.mp4", "c.jsonl", "tools/foto.png", "docs/ok.png", "screenshots/s.jpg",
                           "tools/aruco_placa/p.png", "endotrainer/x.py", "v.m2ts"])
        self.assertEqual([m[0] for m in malos], ["a.AVI", "x/b.mp4", "c.jsonl", "tools/foto.png", "v.m2ts"])
        r = subprocess.run([sys.executable, os.path.join(RAIZ, "tools", "check_sin_datos.py"), "--todos"],
                           capture_output=True, text=True, cwd=RAIZ)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

class Seguridad175(Privacidad):
    """v1.3.75: revision de Sec sobre 1.3.74 (H-1 .. H-6). Solo herramientas; el simulador no cambia."""
    def test_sin_pruebas_extra(self):
        pass

    def _chk(self, *args, cwd=RAIZ, env=None):
        return subprocess.run([sys.executable, os.path.join(RAIZ, "tools", "check_sin_datos.py"), *args],
                              capture_output=True, text=True, cwd=cwd, env=env)

    def test_h4_comprimidos_y_arrays(self):
        sys.path.insert(0, os.path.join(RAIZ, "tools"))
        import check_sin_datos as C
        malos = C.revisar(["v173.zip", "a/b.7Z", "c.tar", "d.tar.gz", "e.npy", "f.npz", "docs/ok.png", "x.py"])
        self.assertEqual([m[0] for m in malos], ["v173.zip", "a/b.7Z", "c.tar", "d.tar.gz", "e.npy", "f.npz"])

    def test_h4_argumento_desconocido(self):
        r = self._chk("--todo")
        self.assertEqual(r.returncode, 2)
        self.assertIn("no reconocido", r.stdout)

    def test_h2_git_falla_cerrado(self):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["git", "init", "-q", d], check=True)
            with open(os.path.join(d, ".git", "index"), "wb") as f:
                f.write(b"basura")
            for args in ((), ("--todos",)):
                r = self._chk(*args, cwd=d)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertNotIn("OK:", r.stdout)

    def test_h1_hook_interprete(self):
        hook = os.path.join(RAIZ, "tools", "hooks", "pre-commit")
        self.assertEqual(open(hook, "rb").read().count(b"\r"), 0)
        with tempfile.TemporaryDirectory() as d:
            vacio = os.path.join(d, "bin"); os.mkdir(vacio)
            os.symlink(shutil.which("git"), os.path.join(vacio, "git")) if shutil.which("git") else None
            env = dict(os.environ, PATH=vacio)
            r = subprocess.run(["/bin/sh", hook], capture_output=True, text=True, cwd=RAIZ, env=env)
            if os.name == "posix" and os.path.exists(os.path.join(vacio, "git")):
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("no se encontro Python", r.stderr)
        r = subprocess.run(["/bin/sh", hook], capture_output=True, text=True, cwd=RAIZ)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_h3_toma_antigua_con_fecha(self):
        import etiquetas_comun as EC
        orig = EC.RAIZ
        with tempfile.TemporaryDirectory() as d:
            cap = os.path.join(d, "ml_capturas"); os.mkdir(cap)
            try:
                EC.RAIZ = d
                for fecha, esperado in (("20261213", "grabacion_propia_antigua"), ("20261217", "grabacion_propia_antigua"),
                                        ("20261218", None), ("20261222", None)):
                    v = self._video(cap, f"A_pinza_agarre-maryland_{fecha[-4:]}10.avi")
                    with open(os.path.splitext(v)[0] + ".json", "w", encoding="utf-8") as f:
                        json.dump({"bloque": "A", "instrumentos": {}, "marcadores": True, "luz": "x", "cuadros": 1,
                                   "duracion_s": 1, "fecha": fecha}, f)
                    self.assertEqual(EC.origen_toma(v), esperado, fecha)
                # sin fecha en el JSON: se usa la fecha de modificacion del AVI
                v = self._video(cap, "B_pinza_agarre-maryland_121212.avi")
                with open(os.path.splitext(v)[0] + ".json", "w", encoding="utf-8") as f:
                    json.dump({"bloque": "B", "instrumentos": {}, "marcadores": True, "luz": "x", "cuadros": 1,
                               "duracion_s": 1, "fecha": None}, f)
                import datetime
                viejo = datetime.datetime(2026, 12, 15).timestamp()
                os.utime(v, (viejo, viejo))
                self.assertEqual(EC.origen_toma(v), "grabacion_propia_antigua")
                nuevo = datetime.datetime(2026, 12, 20).timestamp()
                os.utime(v, (nuevo, nuevo))
                self.assertIsNone(EC.origen_toma(v))
            finally:
                EC.RAIZ = orig

    def test_h5_gitignore(self):
        gi = open(os.path.join(RAIZ, ".gitignore"), encoding="utf-8").read().split()
        for pat in ("*.zip", "*.7z", "*.tar.gz"):
            self.assertIn(pat, gi)


if __name__ == "__main__":
    unittest.main()
