"""1.3.59: Fase 1 de las ideas de los videos de referencia (LapSim / LAP Mentor), 13 dic 2026:
- Freeze de la pinza asistente: se suelta con otra pulsacion o REAGARRANDO con la pinza real; aviso FREEZE en el HUD y en
  la barra (tambien con la interfaz oculta); solo una marca pequena en el tejido (nunca una pinza virtual).
- Hide UI: los aciertos del drill se ocultan; errores, avisos de seguridad y el borde de alerta se mantienen.
- Drill nuevo "Recorrer intestino" (tecla 7, LapSim Handling Intestines) y "Insercion de cateter" (tecla 8).
- Flags de deteccion de bajo riesgo APAGADOS por defecto: tracking.jaw_eje_suave, tracking.jaw_ref_persist_s.
Logica pura (sin taichi ni GL)."""
import json, os, unittest

import numpy as np

from endotrainer.sim3d import entrenamiento as ent
from endotrainer.sim3d import drills_v1359 as D
from endotrainer.sim3d.instrumentos import InstrumentSelector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L, R = "izquierda", "derecha"
O, C = ent.OPEN, ent.CLOSED
FIELD, Z0 = (0.1, 0.07), 0.008
DT = 1 / 60
IDS = ("drill_recorrer_intestino", "drill_cateter")


def tool(p, jaw=O, dz=0.003, cierre=None):
    t = {"pos": np.array([p[0], p[1], Z0 + dz]), "jaw": jaw, "cautery": False}
    if cierre is not None:
        t["cierre"] = cierre
    return t


class Runner:
    """Para demo(d, run): tools = {mano: (pos, jaw, cauterio)}."""

    def __init__(self, d):
        self.d, self.t, self.n = d, 0.0, 0

    def __call__(self, tools, n=1, tag=None):
        for _ in range(n):
            tt = {h: {"pos": np.asarray(v[0], float), "jaw": v[1], "cautery": v[2]} for h, v in tools.items()}
            self.d.update(self.t, tt); self.d.fisica(self.t); self.t += DT; self.n += 1

    def step(self, tools, n=1):
        for _ in range(n):
            self.d.update(self.t, tools); self.d.fisica(self.t); self.t += DT; self.n += 1


def proj_simple(P):
    P = np.asarray(P, float).reshape(-1, 3)
    return np.c_[100 + P[:, 0] * 8000, 600 - P[:, 1] * 8000], np.full(len(P), 8000.0)


class Registro(unittest.TestCase):
    def test_ids_teclas_y_clases(self):
        ids = ent.drill_ids()
        self.assertEqual(ids[-2:], list(IDS))
        self.assertEqual(ent.meta(IDS[0])["key"], "7"); self.assertEqual(ent.meta(IDS[1])["key"], "8")
        for did in IDS:
            for tier in ent.TIERS:
                d = ent.make_drill(did, tier, FIELD, Z0)
                self.assertIsInstance(d, D.RecorrerIntestinoDrill if did == IDS[0] else D.CateterDrill)
        self.assertIn(("drill_recorrer_intestino", "Intestino"), ent.SKILLS)
        self.assertIn(("drill_cateter", "Catéter"), ent.SKILLS)

    def test_bat_main_pesos_y_desbloqueo(self):
        bat = open(os.path.join(ROOT, "run3d_windows.bat"), "rb").read()
        self.assertEqual(bat.count(b"\n"), bat.count(b"\r\n"))                 # CRLF
        for did in IDS:
            self.assertIn(did.encode(), bat)
        self.assertIn(b"R-Z, D, O, 7, 8", bat)
        main = open(os.path.join(ROOT, "main3d.py"), encoding="utf-8").read()
        for did in IDS:
            self.assertIn(did, main)
        from endotrainer.sim3d import metricas_uniformes as mu
        for did in IDS:
            self.assertIn(did, mu.PESOS_DEFECTO)
        data = json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))
        orden = data["sim3d_gpu"]["entrenamiento"]["orden"]
        self.assertEqual(orden[-2:], list(IDS))                               # se desbloquean tras el Ring Tower

    def test_sin_columnas_csv_nuevas(self):
        self.assertEqual(ent.COLUMNS[ent.COLUMNS.index("grapados") + 1], "sangre_ml")     # 1.3.62: Bloque D detras


class Intestino(unittest.TestCase):
    def test_demo_completa_los_tres_niveles(self):
        for tier in ent.TIERS:
            d = ent.make_drill(IDS[0], tier, FIELD, Z0); D.demo(d, Runner(d))
            rep = d.report()
            self.assertTrue(rep["completado"], tier)
            self.assertEqual(rep["errores_detalle"], {}, tier)
            self.assertGreaterEqual(rep["distancia_real_cm"], rep["distancia_objetivo_cm"])
            self.assertGreater(rep["agarres"], 4)

    def test_largo_configurable(self):
        lg = {t: ent.make_drill(IDS[0], t, FIELD, Z0).report()["distancia_objetivo_cm"] for t in ent.TIERS}
        self.assertAlmostEqual(lg["estudiante"], 25.0, places=1); self.assertAlmostEqual(lg["residente"], 40.0, places=1)

    def test_empieza_en_la_banda_de_inicio(self):
        d = ent.make_drill(IDS[0], "residente", FIELD, Z0); r = Runner(d)
        I = d.intestino; p = I.punto(0.5 * I.L)
        r.step({L: tool(p, O)}); r.step({L: tool(p, C)}, 3)
        self.assertFalse(d.empezado)
        p0 = I.punto(d.s_ini)
        r.step({L: tool(p0, O)}); r.step({L: tool(p0, C)}, 3)
        self.assertTrue(d.empezado)

    def test_salto_largo_es_error(self):
        d = ent.make_drill(IDS[0], "residente", FIELD, Z0); r = Runner(d)
        I = d.intestino; p0 = I.punto(d.s_ini)
        r.step({L: tool(p0, O)}); r.step({L: tool(p0, C)}, 3)
        p1 = I.punto(d.s_ini + 0.15)
        r.step({L: tool(p0, C), R: tool(p1, O)}); r.step({L: tool(p0, C), R: tool(p1, C)}, 3)
        self.assertIn("salto", d.report()["errores_detalle"])

    def test_suelto_cae_con_gravedad_amortiguada(self):
        d = ent.make_drill(IDS[0], "residente", FIELD, Z0); r = Runner(d)
        I = d.intestino; p0 = I.punto(d.s_ini)
        r.step({L: tool(p0, O)}); r.step({L: tool(p0, C)}, 3)
        r.step({L: tool(p0, C, dz=0.02)}, 40)
        zmax = float(I.cur.x[:, 2].max()); self.assertGreater(zmax - Z0, 0.008)
        r.step({L: tool(p0, O, dz=0.02)}, 120)
        self.assertLess(float(I.cur.x[:, 2].max()) - Z0, 0.5 * (zmax - Z0))
        self.assertTrue(np.all(np.isfinite(I.cur.x)))

    def test_dibujo_y_ui_oculta(self):
        d = ent.make_drill(IDS[0], "residente", FIELD, Z0)
        img = np.full((720, 1280, 3), 200, np.uint8); d.draw(img, proj_simple)
        self.assertGreater(int((img != 200).any(axis=2).sum()), 1000)
        d.hide_ui = True; img2 = np.full((720, 1280, 3), 200, np.uint8); d.draw(img2, proj_simple)
        self.assertGreater(int((img2 != 200).any(axis=2).sum()), 1000)        # el intestino se sigue viendo


class Cateter(unittest.TestCase):
    def test_demo_completa_los_tres_niveles(self):
        for tier in ent.TIERS:
            d = ent.make_drill(IDS[1], tier, FIELD, Z0); D.demo(d, Runner(d))
            rep = d.report()
            self.assertTrue(rep["completado"], tier)
            self.assertEqual(rep["errores_detalle"], {}, tier)
            self.assertTrue(rep["cateter_fijado"]); self.assertEqual(rep["fase"], "fin")
            self.assertGreaterEqual(rep["insercion_mm"], rep["insercion_objetivo_mm"])

    def test_incision_fuera_de_zona(self):
        d = ent.make_drill(IDS[1], "residente", FIELD, Z0); r = Runner(d)
        p = d.conducto.punto(0.9)
        r.step({R: tool(p, O, cierre=0.0)}, 3)
        for k in range(12):
            r.step({R: tool(p, C, cierre=min(1.0, 0.1 * (k + 1)))})
        self.assertIn("incision_fuera", d.report()["errores_detalle"])
        self.assertEqual(d.fase, "incision")

    def test_cerrada_sin_abrir_no_corta(self):
        d = ent.make_drill(IDS[1], "residente", FIELD, Z0); r = Runner(d)
        p = d.conducto.punto(d.zona_s)
        r.step({R: tool(p, C, cierre=1.0)}, 20)
        self.assertEqual(d.fase, "incision"); self.assertEqual(d.report()["tijeretazos"], 0)

    def test_lazo_antes_del_cateter_es_error(self):
        d = ent.make_drill(IDS[1], "residente", FIELD, Z0)
        d.lazo["c"] = d.conducto.punto(0.5).copy(); d._soltar_lazo(1.0)
        self.assertIn("lazo_sin_cateter", d.report()["errores_detalle"])

    def test_lazo_fuera_del_tramo(self):
        d = ent.make_drill(IDS[1], "residente", FIELD, Z0)
        d.inc = {"s": d.zona_s, "prog": 1.0}; d.fase = "lazo"; d.dentro = True; d.prof = d.inser
        d.lazo["c"] = d.conducto.punto(0.12).copy(); d._soltar_lazo(1.0)
        self.assertIn("lazo_fuera", d.report()["errores_detalle"]); self.assertEqual(d.fase, "lazo")


class Freeze(unittest.TestCase):
    def setUp(self):
        self.s = InstrumentSelector({})
        self.t = {L: tool((0.05, 0.03), C), R: tool((0.07, 0.03), C)}
        self.s.toggle_freeze(L, self.t)

    def test_reagarre_cerca_suelta(self):
        far = tool((0.02, 0.01), O); out = self.s.apply({L: far, R: self.t[R]})
        np.testing.assert_allclose(out[L]["pos"], self.t[L]["pos"])
        self.s.apply({L: tool((0.02, 0.01), C), R: self.t[R]})            # cerrar LEJOS: sigue congelada
        self.assertIn(L, self.s.frozen)
        near = (0.051, 0.03)
        self.s.apply({L: tool(near, O), R: self.t[R]})
        out = self.s.apply({L: tool(near, C), R: self.t[R]})
        self.assertNotIn(L, self.s.frozen); self.assertEqual(self.s.reagarres, 1)
        np.testing.assert_allclose(out[L]["pos"][:2], near)
        self.assertFalse(out[L].get("frozen", False))

    def test_reagarre_por_rayo(self):
        p = self.t[L]["pos"]; o = p + np.array([0.0, -0.05, 0.10])
        d = (p - o) / np.linalg.norm(p - o)
        lejos = {"pos": p + np.array([0.0, 0.0, 0.03]), "rayo": (o, d, p), "jaw": O, "cautery": False}
        self.s.apply({L: lejos}); self.s.apply({L: {**lejos, "jaw": C}})
        self.assertNotIn(L, self.s.frozen)                                     # el rayo pasa por el punto congelado

    def test_segunda_pulsacion_suelta(self):
        self.s.toggle_freeze(L, self.t); self.assertNotIn(L, self.s.frozen)

    def test_hud_barra_y_marca(self):
        self.assertIn("FREEZE IZQ", self.s.freeze_hud())
        self.s.toggle_hide_ui()
        self.assertEqual([h[:2] for h in self.s.layout(1280, 720)], [("hide_ui", None), ("freeze", L)])
        img = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(self.s.draw_freeze_markers(img, proj_simple), 1)
        ys, xs = np.nonzero(img.any(axis=2))
        self.assertLess(xs.max() - xs.min(), 60); self.assertLess(ys.max() - ys.min(), 60)   # marca pequena, no una pinza

    def test_sin_freeze_layout_oculto_igual(self):
        s = InstrumentSelector({}); s.toggle_hide_ui()
        self.assertEqual([h[0] for h in s.layout(1280, 720)], ["hide_ui"]); self.assertIsNone(s.freeze_hud())

    def test_app3d_hud_y_marca(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn("ins.draw_freeze_markers(img, self.drill_project", src)
        self.assertIn("lines.insert(1, fz_txt)", src)
        self.assertIn('not getattr(T.drill, "msg_err", False)', src)          # Hide UI: aciertos ocultos, errores no


class FlagsDeteccion(unittest.TestCase):
    def test_apagados_por_defecto(self):
        from endotrainer.tracking.color_marker import JAW_DEFAULTS, jaw_cfg
        self.assertFalse(JAW_DEFAULTS["eje_suave"]); self.assertEqual(JAW_DEFAULTS["ref_persist_s"], 0.0)
        j = jaw_cfg({"jaw_eje_suave": "true", "jaw_ref_persist_s": 1.5})
        self.assertTrue(j["eje_suave"]); self.assertEqual(j["ref_persist_s"], 1.5)

    def test_eje_suave_continuo(self):
        from endotrainer.tracking.color_marker import distal_tip
        rng = np.random.default_rng(0)
        pts = np.c_[rng.uniform(0, 30, 400), rng.uniform(0, 12, 400)]
        a, _, sa = distal_tip(pts, (1.0, 0.0)); b, _, sb = distal_tip(pts, (1.0, 0.0), suave=True)
        self.assertEqual(sa, "pca"); self.assertIn(sb, ("pca", "vastago"))
        self.assertLess(np.hypot(a[0] - b[0], a[1] - b[1]), 3.0)
        # alrededor del umbral la punta ya no salta entre pca/vastago
        tips = [distal_tip(np.c_[rng.uniform(0, 25, 300), rng.uniform(0, w, 300)], (1.0, 0.3), suave=True)[0]
                for w in np.linspace(9.0, 11.0, 9)]
        self.assertTrue(all(np.isfinite(t).all() for t in map(np.asarray, tips)))


class VersionYDocs(unittest.TestCase):
    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.77")
        data = json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))
        self.assertEqual(data["version"], "1.3.77")
        readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
        self.assertIn("Novedades de la 1.3.59", readme); self.assertIn("What's new in 1.3.59", readme)
        self.assertIn("drill_recorrer_intestino", readme); self.assertIn("drill_cateter", readme)
        feat = open(os.path.join(ROOT, "FEATURES.md"), encoding="utf-8").read(); self.assertIn("## 1.3.59", feat)
        cfg = open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read()
        for k in ("freeze_reagarre_mm", "jaw_eje_suave", "jaw_ref_persist_s", "drill_recorrer_intestino", "drill_cateter"):
            self.assertIn(k, cfg)

    def test_constantes_protegidas(self):
        app = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn("dt = 1.0 / 60.0", app)
        self.assertIn('dt_["novis"] = True', app)                             # sin pinza virtual
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "drills_v1359.py"), encoding="utf-8").read()
        self.assertNotIn("draw_tool", src)


if __name__ == "__main__":
    unittest.main()
