"""Resumen pedagogico, CSV de progreso y pasos guiados en pantalla."""
import csv, json, os, tempfile, unittest
import numpy as np
from endotrainer import shared
from endotrainer.sim3d import scoring

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(n):
    return json.load(open(os.path.join(ROOT, "docs", n), encoding="utf-8"))


class TestScoring(unittest.TestCase):
    def test_diseccion(self):
        s = scoring.summarize(load("py3d_report.json"))
        self.assertTrue(0 <= s["puntuacion"] <= 100); self.assertEqual(s["desgarros"], 1)
        self.assertTrue(s["consejos"]); self.assertIn("APROXIMADO", s["lineas"][1])

    def test_anastomosis_y_penalizaciones(self):
        r = load("py3d_anast_report.json"); s0 = scoring.summarize(r)
        self.assertEqual(s0["puntos"], 5)
        r2 = json.loads(json.dumps(r)); r2["anastomosis_3d"]["hilo_roto"] = True
        self.assertLess(scoring.summarize(r2)["puntuacion"], s0["puntuacion"])
        self.assertTrue(any("Hilo roto" in t for t in scoring.summarize(r2)["consejos"]))

    def test_tamis_margen(self):
        r = {"procedimiento": "tamis", "diseccion_3d": {"escision": {"anillo_marcado_pct": 100, "espesor_completo_pct": 50,
             "margen_lateral_min_mm": 6.0, "avisos_margen": 2, "margen_profundo_insuficiente": False, "pieza_liberada_s": None}}}
        s = scoring.summarize(r)
        self.assertTrue(any("10 mm" in t for t in s["consejos"])); self.assertEqual(s["margen_min_mm"], 6.0)

    def test_csv_excel_es(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s", "progreso.csv")
            for n in ("py3d_report.json", "py3d_anast_report.json"):
                scoring.append_csv(scoring.summarize(load(n)), p)
            raw = open(p, "rb").read(); self.assertTrue(raw.startswith(b"\xef\xbb\xbf")); self.assertEqual(raw.count(b"\xef\xbb\xbf"), 1)
            rows = list(csv.reader(open(p, encoding="utf-8-sig"), delimiter=";"))
            self.assertEqual(rows[0], scoring.COLUMNS); self.assertEqual(len(rows), 3)

    def test_pantalla_resumen(self):
        img = scoring.render_summary(np.zeros((720, 1280, 3), np.uint8), scoring.summarize(load("py3d_report.json")))
        self.assertEqual(img.shape, (720, 1280, 3)); self.assertGreater(int(img.max()), 100)

    def test_pasos_por_procedimiento(self):
        P = shared.data()["sim3d_gpu"]["procedures"]
        for k in ("pelvis", "anastomosis", "anastomosis_colon", "vats", "tamis", "uniportal", "tamis_cierre", "ivor_abdominal", "ivor_toracica", "ivor_anastomosis", "hemicolectomia_der", "hemicolectomia_izq", "anastomosis_ileocolica", "gastrectomia_distal", "anastomosis_gastroyeyunal", "resection_anterior_baja", "anastomosis_colorrectal", "apendicectomia", "colecistectomia"):
            self.assertGreaterEqual(len(P[k]["hints"]), 4, k)
