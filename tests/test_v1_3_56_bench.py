"""1.3.56 (2): transferencia bimanual sin un solo pase (Oswaldo, 13 dic 2026 13:04, 64 s, 0 objetivos, 8 caidas) + banco de
regresion (tools/replay_video.py en lote, clips sinteticos con verdad, tools/replay_sim.py con el simulador completo).

Causa (replay_sim sobre la grabacion real): la izquierda tomaba la ficha bien, pero en los 8 cierres de la derecha sobre la
ficha que llevaba la izquierda la punta derecha quedaba a 12-44 mm en XY (radio de agarre 9 mm) y +14..+66 mm de altura
(profundidad monocular de la derecha sesgada: mediana +39 mm sobre la almohadilla). Ningun pase -> al abrir la izquierda,
"caida". Arreglo: pase por cercania en la IMAGEN (rayo de camara, radio_transferencia_mm 25/20/15 por dificultad), soltar con
ABIERTA sostenida (soltar_s 0,12 s), gracia de pase (gracia_pase_s 0,35 s) y XY de los drills sobre la almohadilla."""
import importlib.util
import json
import os
import tempfile
import unittest

import numpy as np

from endotrainer.sim3d import entrenamiento as ent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tests", "fixtures", "bench")
BENCH_DIR = os.environ.get("ENDOTRAINER_BENCH_DIR", "/workspace/diag_20261213/rec")
HAVE_REAL = all(os.path.exists(os.path.join(BENCH_DIR, f)) for f in
                ("20261213_130354_1.avi", "20261213_130316_1.avi", "config.yaml", "calibracion_pinzas.json"))
HAVE_SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("moderngl") is not None
FIELD, Z0 = (0.1, 0.07), 0.024
L, R = "izquierda", "derecha"
O, C = ent.OPEN, ent.CLOSED
CAM = np.array([0.05, -0.15, 0.30])                     # camara oblicua sobre la almohadilla


def tool(xy, jaw, dz=0.0, rayo=True):
    p = np.array([xy[0], xy[1], Z0 + dz])
    t = {"pos": p, "jaw": jaw, "cautery": False}
    if rayo:
        d = p - CAM; d = d / np.linalg.norm(d)
        t["rayo"] = (CAM.copy(), d, p.copy())
    return t


class Clock:
    def __init__(self, d):
        self.d, self.t = d, 0.0

    def step(self, tools, n=1, dt=1 / 60):
        for _ in range(n):
            self.d.update(self.t, tools); self.t += dt


def tomar_con_izquierda(d, c):
    o = d.obj[0]
    c.step({L: tool(o["xy"], O)}, 2); c.step({L: tool(o["xy"], C)}, 2)
    assert o["state"] == "llevada" and o["by"] == L
    return o


class PaseBimanual(unittest.TestCase):
    def setUp(self):
        self.d = ent.make_drill("drill_transferencia", "estudiante", FIELD, Z0); self.c = Clock(self.d)

    def test_parametros_por_dificultad(self):
        for tier, r in (("estudiante", 25), ("residente", 20), ("cirujano", 15)):
            p = ent.params("drill_transferencia", tier)
            self.assertEqual(p["radio_transferencia_mm"], r); self.assertEqual(p["soltar_s"], 0.12); self.assertEqual(p["gracia_pase_s"], 0.35)

    def test_pase_como_el_real_18mm_y_derecha_40mm_mas_alta(self):
        """Intento real de las 12:05/39:69: derecha a ~18 mm en la imagen de la punta izquierda y +36 mm de altura estimada."""
        d, c = self.d, self.c; o = tomar_con_izquierda(d, c); mid = d.xy(0.5, 0.5)
        pl = tool(mid, C, dz=0.008)
        q = pl["pos"] + np.array([0.016, 0.006, 0.0])        # 17 mm al lado en el mismo plano
        dr = q - CAM; dr /= np.linalg.norm(dr); far = CAM + dr * (np.linalg.norm(q - CAM) - 0.05)   # mas cerca de la camara
        rt = {"pos": far, "jaw": O, "cautery": False, "rayo": (CAM.copy(), dr, far.copy())}
        c.step({L: pl, R: rt}, 2)
        c.step({L: pl, R: {**rt, "jaw": C}}, 2)
        self.assertEqual((o["by"], d.transfers), (R, 1))
        g = d.goals[0]
        c.step({L: tool(d.xy(0.3, 0.9), O), R: tool(g, C)}, 2); c.step({R: tool(g, O)}, 10)
        self.assertEqual(o["state"], "en_diana"); self.assertEqual(d.errors, 0)

    def test_lejos_en_la_imagen_no_pasa(self):
        d, c = self.d, self.c; o = tomar_con_izquierda(d, c); mid = d.xy(0.5, 0.5)
        c.step({L: tool(mid, C, 0.01), R: tool(mid + np.array([0.035, 0.0]), O, 0.01)}, 2)
        c.step({L: tool(mid, C, 0.01), R: tool(mid + np.array([0.035, 0.0]), C, 0.01)}, 2)
        self.assertEqual((o["by"], d.transfers), (L, 0))

    def test_sin_rayo_usa_el_plano(self):
        d, c = self.d, self.c; o = tomar_con_izquierda(d, c); mid = d.xy(0.5, 0.5)
        c.step({L: tool(mid, C, 0.01, rayo=False), R: tool(mid + np.array([0.02, 0.0]), O, 0.05, rayo=False)}, 2)
        c.step({L: tool(mid, C, 0.01, rayo=False), R: tool(mid + np.array([0.02, 0.0]), C, 0.05, rayo=False)}, 2)
        self.assertEqual(o["by"], R)

    def test_parpadeo_abierta_no_suelta(self):
        d, c = self.d, self.c; o = tomar_con_izquierda(d, c); p = d.xy(0.4, 0.5)
        c.step({L: tool(p, C, 0.01)}, 5); c.step({L: tool(p, O, 0.01)}, 5); c.step({L: tool(p, C, 0.01)}, 5)   # 0,08 s ABIERTA
        self.assertEqual((o["state"], d.errors), ("llevada", 0))

    def test_gracia_de_pase_soltar_un_poco_antes(self):
        """Real 34,39/34,52 s: la izquierda abre 0,13 s antes de que la derecha cierre a 9 mm."""
        d, c = self.d, self.c; o = tomar_con_izquierda(d, c); mid = d.xy(0.5, 0.5)
        c.step({L: tool(mid, C, 0.01), R: tool(mid + np.array([0.008, 0.0]), O, 0.01)}, 2)
        c.step({L: tool(mid, O, 0.01), R: tool(mid + np.array([0.008, 0.0]), O, 0.01)}, 14)      # suelta (0,23 s)
        self.assertEqual(o["state"], "cayendo"); self.assertEqual(d.errors, 0)
        c.step({L: tool(mid, O, 0.01), R: tool(mid + np.array([0.008, 0.0]), C, 0.01)}, 2)
        self.assertEqual((o["state"], o["by"], d.transfers, d.errors), ("llevada", R, 1, 0))

    def test_gracia_vencida_es_caida(self):
        d, c = self.d, self.c; o = tomar_con_izquierda(d, c); mid = d.xy(0.5, 0.5)
        c.step({L: tool(mid, C, 0.01)}, 2); c.step({L: tool(mid, O, 0.01)}, 40)
        self.assertEqual(o["state"], "libre"); self.assertEqual(d.err_kind.get("caida"), 1)

    def test_sin_rebote_a_la_que_la_entrego(self):
        d, c = self.d, self.c; o = tomar_con_izquierda(d, c); mid = d.xy(0.5, 0.5)
        c.step({L: tool(mid, C, 0.01), R: tool(mid, O, 0.01)}, 2); c.step({L: tool(mid, C, 0.01), R: tool(mid, C, 0.01)}, 2)
        self.assertEqual(o["by"], R)
        c.step({L: tool(mid, O, 0.01), R: tool(mid, C, 0.01)}, 10); c.step({L: tool(mid, C, 0.01), R: tool(mid, C, 0.01)}, 3)
        self.assertEqual((o["by"], d.transfers), (R, 1))


class BancoSintetico(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools import bench_sintetico as B, replay_video as RV
        cls.RV = RV; cls.tmp = tempfile.TemporaryDirectory()
        cls.avis = [B.make(cls.tmp.name, e, seg=5.0) for e in ("base", "oclusion")]
        cls.res = RV.run_batch(cls.avis, {}, None, None, live=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_verdad_y_metricas_por_mano(self):
        r = self.res["sint_base.avi"]
        for h in (L, R):
            m = r["por_mano"][h]
            self.assertGreater(m["acierto_verdad_pct"], 90, h); self.assertEqual(m["cierres_falsos"], 0, h)
            self.assertGreater(m["dos_cintas_pct"], 25, h); self.assertEqual(m["frames_visibles_pct"], 100.0)
            for k in ("frames_agotada", "aperturas_cortas", "perdidas", "cambios_por_min", "apertura_dos_cintas", "acuerdo_jsonl_pct"):
                self.assertIn(k, m)
        self.assertLess(self.res["sint_oclusion.avi"]["por_mano"][L]["frames_visibles_pct"], 100.0)

    def test_regresiones_y_baseline(self):
        r = self.res["sint_base.avi"]
        self.assertEqual(self.RV.regressions(r, r), [])
        peor = json.loads(json.dumps(r)); peor["por_mano"][L]["acierto_verdad_pct"] -= 5; peor["por_mano"][R]["cierres_falsos"] += 3
        reg = self.RV.regressions(r, peor)
        self.assertEqual(len(reg), 2); self.assertTrue(any("acierto_verdad_pct" in x for x in reg))

    def test_cli_lote_y_out(self):
        out = os.path.join(self.tmp.name, "m.json")
        res = self.RV.main([self.tmp.name, "--no-live", "--out", out])
        self.assertEqual(set(res), {"sint_base.avi", "sint_oclusion.avi"})
        res2 = self.RV.main([self.tmp.name, "--no-live", "--out", out, "--baseline", out])    # sobrescribe y compara
        self.assertEqual(self.RV.compare(res, res2), {})


@unittest.skipUnless(HAVE_REAL, "sin las grabaciones reales (ENDOTRAINER_BENCH_DIR)")
class GrabacionesReales(unittest.TestCase):
    def test_tracker_igual_que_en_vivo_y_sin_regresiones(self):
        import yaml
        from tools import replay_video as RV
        cfg = yaml.safe_load(open(os.path.join(BENCH_DIR, "config.yaml"), encoding="utf-8"))
        cal = json.load(open(os.path.join(BENCH_DIR, "calibracion_pinzas.json"), encoding="utf-8"))
        base = json.load(open(os.path.join(FIX, "real_20261213_tracker.json"), encoding="utf-8"))["tracker"]
        avis = [os.path.join(BENCH_DIR, k) for k in sorted(base)]
        res = RV.run_batch(avis, cfg, cal, None, live=True)
        for k, b in base.items():
            self.assertGreaterEqual(res[k]["comparacion_jsonl"]["acuerdo_pct"], 98.5, k)    # reproduce el estado grabado en vivo
            self.assertEqual(RV.regressions(b, res[k]), [], k)

    @unittest.skipUnless(HAVE_SIM, "requiere taichi + moderngl")
    def test_transferencia_real_con_el_simulador(self):
        import yaml
        from tools import replay_sim as RS
        cfg = yaml.safe_load(open(os.path.join(BENCH_DIR, "config.yaml"), encoding="utf-8"))
        ent.set_local(cfg.get("entrenamiento"))
        res = RS.replay(os.path.join(BENCH_DIR, "20261213_130354_1.avi"), "drill_transferencia", cfg,
                        os.path.join(BENCH_DIR, "calibracion_pinzas.json"))
        antes = json.load(open(os.path.join(FIX, "real_20261213_sim.json"), encoding="utf-8"))["sim"]["antes_v1355"]["20261213_130354_1.avi"]
        self.assertEqual(antes["transferencias"], 0)
        self.assertGreaterEqual(res["transferencias"], 3); self.assertGreaterEqual(res["objetivos"], 1)
        self.assertLessEqual(res["errores_detalle"].get("caida", 0), 3)


if __name__ == "__main__":
    unittest.main()
