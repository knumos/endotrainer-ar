"""feat/apendicectomia (EndoBot): 'Siguiente recomendado' (jerarquia N0-N4, recomienda y no bloquea), etiqueta de nivel
en el HUD y columnas de progreso.csv con % por ganglio, % de movilizacion y umbral."""
import csv
import importlib.util
import os
import tempfile
import unittest

from endotrainer import shared
from endotrainer.sim3d import niveles, scoring

HAVE = bool(importlib.util.find_spec("taichi"))
G = shared.data()["sim3d_gpu"]


def apx(mob=95.0, lig=1):
    return {"procedimiento": "apendicectomia", "diseccion_3d": {"movilizacion_pct": mob, "pediculos_total": 1,
                                                                "vasos_ligados": {"A. apendicular": 1.0} if lig else {}}}


def hemi(expo, mob=95.0):
    return {"procedimiento": "hemicolectomia_der", "diseccion_3d": {"movilizacion_pct": mob, "pediculos_total": 2,
            "vasos_ligados": {"a": 1, "b": 1}, "exposicion_ganglios": expo}}


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f, delimiter=";"))


class Etiqueta(unittest.TestCase):
    def test_level_label(self):
        self.assertEqual(niveles.level_label("apendicectomia"), "Nivel 1 · Procedimientos básicos benignos")
        self.assertTrue(niveles.level_label("hemicolectomia_der").startswith("Nivel 3 · "))
        self.assertEqual(niveles.level_label("no_existe"), "")

    @unittest.skipUnless(HAVE, "taichi no disponible")
    def test_hud_titulo_con_nivel(self):
        from endotrainer.sim3d import app3d
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="apendicectomia")
        try:
            got = []
            sim.hud.draw = lambda out, lines, *a, **k: got.append(list(lines))
            R, tv = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R, tv, 320, 180)
            sim.frame(raw, 1.0)
            self.assertTrue(got and isinstance(got[-1][0], str) and got[-1][0].startswith("Nivel 1 · "), got[-1][:2] if got else None)
            self.assertFalse(any(isinstance(l, str) and "Endotrainer 3D v" in l for l in got[-1]))  # modo entrenamiento: sin telemetría
        finally:
            sim.renderer.release()


class Ruta(unittest.TestCase):
    def test_ruta_completa_y_cadenas(self):
        r = niveles.route()
        con_nivel = [k for k, p in G["procedures"].items() if isinstance(p, dict) and "nivel" in p]
        self.assertEqual(sorted(r), sorted(con_nivel)); self.assertEqual(len(r), len(set(r)))
        self.assertEqual(r[0], "anastomosis")                              # N0
        self.assertEqual(r[1], "apendicectomia")                           # N1
        lv = [niveles.level_of(p) for p in r]
        for pid, p in G["procedures"].items():                             # cada anastomosis justo tras su madre
            nx = (p.get("next_anastomosis") or {}).get("mode") if isinstance(p, dict) else None
            if nx:
                self.assertEqual(r.index(nx), r.index(pid) + 1, pid)
        madres = [i for i, p in enumerate(r) if p not in {(q.get("next_anastomosis") or {}).get("mode")
                                                           for q in G["procedures"].values() if isinstance(q, dict)}]
        self.assertEqual([lv[i] for i in madres], sorted(lv[i] for i in madres))   # niveles no decrecientes


class Umbral(unittest.TestCase):
    def test_apx(self):
        self.assertEqual(scoring.summarize(apx())["cumple_umbral"], "si")
        s = scoring.summarize(apx(mob=80)); self.assertEqual(s["cumple_umbral"], "no"); self.assertIn("movilización 80 %", s["siguiente_recomendado"])
        s = scoring.summarize(apx(lig=0)); self.assertEqual(s["cumple_umbral"], "no"); self.assertIn("pedículos 0/1", s["siguiente_recomendado"])

    def test_ganglios_60(self):
        self.assertEqual(scoring.summarize(hemi({"201": 0.6, "202": 0.9}))["cumple_umbral"], "si")
        s = scoring.summarize(hemi({"201": 0.59, "202": 0.9}))
        self.assertEqual(s["cumple_umbral"], "no"); self.assertIn("1 ganglio(s) < 60 %", s["siguiente_recomendado"])

    def test_sutura_por_progreso(self):
        rep = {"procedimiento": "anastomosis", "anastomosis_3d": {"puntos": 8, "plan": 8, "por_punto": [{"transmural": True, "separacion_mm": 4}] * 8,
                                                                  "nudo": {"throws": [2, 1, 1], "seguro": True}}}
        s = scoring.summarize(rep); self.assertEqual(s["cumple_umbral"], "si")
        rep["anastomosis_3d"]["puntos"] = 2
        self.assertEqual(scoring.summarize(rep)["cumple_umbral"], "no")


class Recomendacion(unittest.TestCase):
    def test_dos_seguidas_y_subida(self):
        s1 = scoring.summarize(apx())
        self.assertIn("repetir apendicectomia (menú A) (1/2", s1["siguiente_recomendado"])
        s2 = scoring.summarize(apx(), [{"procedimiento": "apendicectomia", "cumple_umbral": "si"}])
        self.assertEqual(s2["siguiente_recomendado_id"], "colecistectomia")
        self.assertIn("colecistectomia (menú B) · Nivel 1", s2["siguiente_recomendado"]); self.assertNotIn("sube de nivel", s2["siguiente_recomendado"])   # A -> B (mismo nivel)
        self.assertTrue(any(l.startswith("Siguiente recomendado: colecistectomia") and "no bloquea" in l for l in s2["lineas"]))

    def test_racha_rota(self):
        h = [{"procedimiento": "apendicectomia", "cumple_umbral": "si"}, {"procedimiento": "apendicectomia", "cumple_umbral": "no"}]
        self.assertIn("(1/2", scoring.summarize(apx(), h)["siguiente_recomendado"])
        h = [{"procedimiento": "apendicectomia", "cumple_umbral": "si"}, {"procedimiento": "pelvis", "cumple_umbral": "no"}]
        self.assertEqual(scoring.summarize(apx(), h)["siguiente_recomendado_id"], "colecistectomia")     # otros modos no rompen la racha
        h = [{"procedimiento": "apendicectomia"}]                                                  # fila antigua sin columna
        self.assertIn("(1/2", scoring.summarize(apx(), h)["siguiente_recomendado"])

    def test_madre_lleva_a_su_anastomosis_y_final(self):
        h = [{"procedimiento": "hemicolectomia_der", "cumple_umbral": "si"}]
        self.assertEqual(scoring.summarize(hemi({"201": 0.9}), h)["siguiente_recomendado_id"], "anastomosis_ileocolica")
        last = niveles.route()[-1]
        _, txt = niveles.recommend(last, True, "", [{"procedimiento": last, "cumple_umbral": "si"}])
        self.assertIn("jerarquía completa", txt)

    def test_no_bloquea(self):
        self.assertFalse(G["niveles"]["progresion"]["bloquea"])


class CSV(unittest.TestCase):
    def test_columnas_nuevas(self):
        for c in ("nivel", "movilizacion_pct", "ganglios_pct", "ganglios_min_pct", "cumple_umbral", "siguiente_recomendado"):
            self.assertIn(c, scoring.COLUMNS)
        self.assertEqual(scoring.COLUMNS[:30][-1], "fps")                  # las columnas antiguas no se mueven
        self.assertNotIn("siguiente_anastomosis", scoring.COLUMNS)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "progreso.csv")
            scoring.append_csv(scoring.summarize(hemi({"Ganglio 201": 0.854, "Ganglio 202": 0.6})), p)
            R = rows(p); row = dict(zip(R[0], R[1]))
            self.assertEqual(row["ganglios_pct"], "Ganglio 201=85|Ganglio 202=60"); self.assertEqual(row["ganglios_min_pct"], "60")
            self.assertEqual(row["movilizacion_pct"], "95,0"); self.assertEqual(row["nivel"], "3"); self.assertEqual(row["cumple_umbral"], "si")
            self.assertEqual(row["pediculos_ligados"], "2"); self.assertEqual(row["pediculos_total"], "2")
            self.assertEqual(niveles.read_history(p)[0]["cumple_umbral"], "si")

    def test_actualiza_csv_antiguo(self):
        old = scoring.COLUMNS[:scoring.COLUMNS.index("fps") + 1]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "progreso.csv")
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";"); w.writerow(old); w.writerow(["2026-11-01"] + [""] * (len(old) - 1))
            scoring.append_csv(scoring.summarize(apx()), p)
            with open(p, "rb") as f:
                raw = f.read()
            self.assertTrue(raw.startswith(b"\xef\xbb\xbf")); self.assertEqual(raw.count(b"\xef\xbb\xbf"), 1)
            R = rows(p)
            self.assertEqual(R[0], scoring.COLUMNS); self.assertEqual(len(R), 3); self.assertEqual(R[1][0], "2026-11-01")
            self.assertTrue(all(len(r) == len(scoring.COLUMNS) for r in R))
            if os.name == "posix":
                self.assertEqual(os.stat(p).st_mode & 0o777, 0o600)

    def test_cabecera_ajena_por_nombre(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "progreso.csv")
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f, delimiter=";").writerow(["procedimiento", "fecha", "otra"])
            scoring.append_csv(scoring.summarize(apx()), p)
            R = rows(p); self.assertEqual(R[0], ["procedimiento", "fecha", "otra"]); self.assertEqual(R[1][0], "apendicectomia")

    def test_save_report_usa_historial(self):
        from endotrainer.sim3d import app3d

        class Stub:
            recorder = None
            def report(self):
                r = apx(); r["fecha"] = "2026-11-11"; return r
        with tempfile.TemporaryDirectory() as d:
            s1 = app3d.save_report(Stub(), d); s2 = app3d.save_report(Stub(), d)
            self.assertIn("(1/2", s1["siguiente_recomendado"]); self.assertEqual(s2["siguiente_recomendado_id"], "colecistectomia")
            self.assertEqual(len(rows(os.path.join(d, "progreso.csv"))), 3)


if __name__ == "__main__":
    unittest.main()
