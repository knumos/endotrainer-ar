"""1.3.44: contacto con los organos de contexto, alertas y puntaje (plan_cavidad_colecisto.md rev. 2, §2.5) e
integracion con Tissue3D / Sim3D / LapRenderer (estas ultimas se omiten sin taichi/moderngl)."""
import copy
import hashlib
import importlib.util
import time
import unittest
from types import SimpleNamespace

import numpy as np

from endotrainer.sim3d import contexto as CX
from endotrainer.sim3d.contexto_contacto import ContactoContexto, contacto_cfg

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))
DT = 1 / 30


def cfg_on():
    from endotrainer.sim3d.app3d import proc_cfg
    return CX.aplicar(proc_cfg("colecistectomia"), "colecistectomia")


def org_idx(cc, prefijo):
    return next(i for i, o in enumerate(cc.organos) if o["nombre"].startswith(prefijo))


def punto_pen(cc, prefijo, pen, base, direc=(0, 0, -1.0)):
    """Punto a lo largo de 'direc' desde 'base' donde la punta (radio incluido) penetra 'pen' m en el organo."""
    k = org_idx(cc, prefijo); d = np.asarray(direc, float); d /= np.linalg.norm(d)
    s = np.linspace(0, 0.06, 6001); P = np.asarray(base, float) + s[:, None] * d
    sd = cc.g.sdf(P)[:, k] - cc.c["radio_punta_m"]
    return P[int(np.argmin(np.abs(sd + pen)))]


class Base(unittest.TestCase):
    def setUp(self):
        self.c = cfg_on(); self.ctx = CX.Contexto(self.c, "test"); self.ev = []
        self.cc = ContactoContexto(self.ctx, self.c, event=lambda k, now, **kw: self.ev.append((k, kw)))
        # duodeno D2 fuera del campo (x > 0,1), colon transverso, higado S4b/S5 (cara inferior)
        self.duo = lambda pen: punto_pen(self.cc, "Duodeno", pen, (0.112, 0.074, 0.05))
        self.colon = lambda pen: punto_pen(self.cc, "Colon", pen, (0.06, 0.135, 0.07))
        self.hig = lambda pen: punto_pen(self.cc, "Hígado: cara inferior", pen, (0.03, -0.03, 0.08))

    def hold(self, p, t0, dur, cautery=False, hand="derecha", sup=None):
        n = int(round(dur / DT))
        for i in range(n):
            self.cc.evaluar(hand, p, cautery, t0 + i * DT, sup)
        return t0 + n * DT

    def pen(self):
        from endotrainer.sim3d.scoring import contexto_penalizacion
        return contexto_penalizacion(self.cc.report())[0]


class Contacto(Base):
    def test_sin_contacto_no_hay_eventos(self):
        self.hold(np.array([0.05, 0.035, 0.06]), 0, 2.0)
        self.assertEqual(self.ev, []); self.assertEqual(self.pen(), 0)

    def test_contacto_suave_no_puntua(self):                       # §2.5 (3)
        self.hold(self.duo(0.0015), 0, 1.0)
        r = self.cc.report()
        self.assertEqual(sum(r["contactos"].values()), 1); self.assertEqual(r["lesiones"], {}); self.assertEqual(self.pen(), 0)
        self.assertEqual([k for k, _ in self.ev], ["contexto_contacto"])

    def test_lesion_duodeno_6(self):                               # §2.5 (4)
        self.hold(self.duo(0.004), 0, 1.0)
        self.assertEqual(self.cc.report()["lesiones_por_clase"], {"hueca": 1}); self.assertEqual(self.pen(), 6)
        kinds = [k for k, _ in self.ev]
        self.assertEqual(kinds, ["contexto_contacto", "contexto_lesion_mecanica"])
        self.assertEqual(self.ev[1][1]["clase"], "hueca")

    def test_energia_colon_12(self):                               # §2.5 (5)
        self.hold(self.colon(0.0005), 0, 0.5, cautery=True)
        self.assertEqual(self.cc.report()["energia_por_clase"], {"hueca": 1}); self.assertEqual(self.pen(), 12)

    def test_energia_cerca_sin_tocar_cuenta(self):                 # a < difusion termica (3 mm) de la superficie
        self.hold(self.colon(-0.002), 0, 0.5, cautery=True)
        self.assertEqual(self.cc.report()["energia_por_clase"], {"hueca": 1})

    def test_energia_maximo_una_por_segundo_por_mano(self):
        self.hold(self.colon(0.0005), 0, 3.05, cautery=True)
        self.assertEqual(sum(self.cc.energia), 3)                  # t = 0,15 / 1,15 / 2,15 s

    def test_lesion_higado_solido_4_y_umbral(self):
        self.hold(self.hig(0.0035), 0, 1.0)                        # solido: umbral 4 mm -> 3,5 mm es contacto
        self.assertEqual(self.pen(), 0)
        self.cc.reset(); self.hold(self.hig(0.0045), 10, 1.0)
        self.assertEqual(self.pen(), 4)

    def test_un_episodio_y_cooldown(self):                          # §2.5 (6)
        t = self.hold(self.duo(0.004), 0, 3.0)                     # presion sostenida 3 s: un solo episodio
        self.assertEqual(sum(self.cc.lesiones), 1)
        t = self.hold(np.array([0.112, 0.074, 0.06]), t, 0.2)       # sale (d > 0)
        t = self.hold(self.duo(0.004), t, 0.5)                     # vuelve: 3,2 s desde la anterior -> nueva
        self.assertEqual(sum(self.cc.lesiones), 2)
        t = self.hold(np.array([0.112, 0.074, 0.06]), t, 0.1)
        self.hold(self.duo(0.004), t, 0.5)                         # ~0,6 s desde la anterior (< 1,5 s): no cuenta
        self.assertEqual(sum(self.cc.lesiones), 2)

    def test_manos_independientes(self):
        self.hold(self.duo(0.004), 0, 0.5, hand="derecha"); self.hold(self.duo(0.004), 0, 0.5, hand="izquierda")
        self.assertEqual(sum(self.cc.lesiones), 2)

    def test_histeresis_filtra_ruido(self):                         # §2.5 (7)
        rng = np.random.default_rng(3); t = 0.0
        for i in range(300):                                       # ruido de tracking +-0,6 mm alrededor de 0,3 mm
            p = self.duo(0.0003 + rng.uniform(-0.0006, 0.0006)); self.cc.evaluar("derecha", p, False, t); t += DT
        for i in range(20):                                        # picos de 3 frames (0,1 s < 0,15 s) a 5 mm
            for j in range(3):
                self.cc.evaluar("derecha", self.duo(0.005), False, t); t += DT
            for j in range(6):
                self.cc.evaluar("derecha", np.array([0.112, 0.074, 0.06]), False, t); t += DT
        self.assertEqual(sum(self.cc.contactos), 0); self.assertEqual(sum(self.cc.lesiones), 0)

    def test_precedencia_critica_suprime(self):                     # §2.5 (8)
        self.hold(self.duo(0.004), 0, 1.0, sup="invasion_zona_critica")
        self.hold(self.colon(0.0005), 5, 0.5, cautery=True, sup="energia_cerca_critica")
        r = self.cc.report()
        self.assertEqual(r["lesiones"], {}); self.assertEqual(r["energia"], {}); self.assertEqual(r["suprimidos"], 2)
        self.assertEqual(self.pen(), 0)
        self.assertTrue(all(kw.get("suprimido_por") for k, kw in self.ev if k != "contexto_contacto"))

    def test_zona_de_exclusion(self):                                # §2.5 (9)
        # continuacion del duodeno dentro de la huella del campo (x 0,034, y 0,067): mandan las reglas de siempre
        p = punto_pen(self.cc, "Duodeno", 0.005, (0.034, 0.067, 0.05))
        self.assertTrue(self.cc.excluida(p))
        self.hold(p, 0, 1.0, cautery=True)
        self.assertEqual(self.ev, []); self.assertEqual(self.pen(), 0)

    def test_pieza_sin_contacto(self):
        k = org_idx(self.cc, "Fondo vesicular"); self.assertEqual(self.cc.clases[k], "pieza")
        p = punto_pen(self.cc, "Fondo vesicular", 0.004, (0.115, -0.003, 0.06))
        self.hold(p, 0, 1.0, cautery=True)
        self.assertFalse(any(kw["organo"].startswith("Fondo") for _, kw in self.ev))

    def test_coste_deteccion(self):                                  # §2.5 (11): mediana <= 0,2 ms por llamada (2 puntas)
        P = [self.duo(0.002), np.array([0.05, 0.03, 0.04])]
        ts = []
        for i in range(1000):
            t = time.perf_counter()
            self.cc.evaluar("derecha", P[0], False, i * DT); self.cc.evaluar("izquierda", P[1], True, i * DT)
            ts.append((time.perf_counter() - t) * 1000)
        self.assertLessEqual(float(np.median(ts)), 0.2)

    def test_sdf_vectorizado_igual_al_de_las_primitivas(self):
        P = np.random.default_rng(0).uniform([-0.1, -0.09, -0.01], [0.2, 0.16, 0.05], (400, 3))
        self.assertLess(np.abs(self.cc.g.sdf(P) - self.ctx.sdf(P)).max(), 1e-12)

    def test_cfg_por_defecto(self):
        c = contacto_cfg({})
        self.assertEqual((c["permanencia_s"], c["radio_punta_m"], c["cooldown_s"]), (0.15, 0.0012, 1.5))


class Puntaje(unittest.TestCase):
    REP = {"procedimiento": "colecistectomia", "duracion_s": 60,
           "diseccion_3d": {"grasa_retirada_pct": 40.0, "invasiones_zona_critica": 1, "exposicion_ganglios": {}}}

    def test_off_identico_y_on_sin_contacto_igual(self):            # §2.5 (1) y (2)
        from endotrainer.sim3d.scoring import summarize
        a = summarize(copy.deepcopy(self.REP))
        rep = copy.deepcopy(self.REP)
        rep["diseccion_3d"]["contexto"] = {"activo": True, "contactos": {"Duodeno D1-D2 (contexto)": 3}, "lesiones": {}, "energia": {},
                                           "lesiones_por_clase": {}, "energia_por_clase": {}, "suprimidos": 1}
        b = summarize(rep)
        for k in ("puntuacion", "seguridad", "progreso"):
            self.assertEqual(a[k], b[k], k)
        self.assertNotIn("contexto_linea", a)

    def test_penalizaciones_suman_en_seguridad(self):
        from endotrainer.sim3d.scoring import summarize, COLUMNS
        a = summarize(copy.deepcopy(self.REP)); rep = copy.deepcopy(self.REP)
        rep["diseccion_3d"]["contexto"] = {"lesiones": {"Duodeno D1-D2 (contexto)": 1, "Hígado: lóbulo derecho lateral": 1},
                                           "energia": {"Colon transverso y flexura hepática": 1},
                                           "lesiones_por_clase": {"hueca": 1, "solido": 1}, "energia_por_clase": {"hueca": 1}}
        b = summarize(rep)
        self.assertEqual(a["seguridad"] - b["seguridad"], 6 + 4 + 12)
        self.assertIn("−22", b["contexto_linea"]); self.assertTrue(any("Energía sobre Colon" in t for t in b["consejos"]))
        self.assertTrue(any(l.startswith("Contexto:") for l in b["lineas"]))
        self.assertEqual(COLUMNS[-1], "alumno")                    # sin columnas nuevas en progreso.csv


class PrecedenciaTissue(unittest.TestCase):
    def _run(self, lvl, dist, termico, cautery):
        from endotrainer.sim3d.tissue import Tissue3D
        got = {}
        fake = SimpleNamespace(alert_levels={"derecha": (lvl, "x", dist)}, cfg={"clear": {"thermal_spread_m": 0.003}},
                               ctx_contacto=SimpleNamespace(evaluar=lambda h, p, c, now, sup: got.update(sup=sup)))
        Tissue3D._contexto(fake, "derecha", np.zeros(3), cautery, 1.0, termico)
        return got["sup"]

    def test_reglas(self):
        self.assertEqual(self._run(2, 0.001, False, False), "invasion_zona_critica")
        self.assertEqual(self._run(0, 0.01, True, True), "energia_cerca_critica")
        self.assertEqual(self._run(1, 0.0025, False, True), "energia_cerca_critica")   # energia a < 3 mm de critica
        self.assertIsNone(self._run(1, 0.004, False, False))
        self.assertIsNone(self._run(0, 0.01, False, True))


def _golden_scene(sim, frames=2, tools=None):
    from endotrainer.sim3d import app3d
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
    W, H = sim.tissue.cfg["field_m"]
    tools = tools or [{"pos": np.array([W * 0.4, H * 0.5, 0.02]), "axis": np.array([-0.3, -0.5, 0.8]), "len": 0.2, "jaw": "ABIERTA", "cautery": False},
                      {"pos": np.array([W * 0.6, H * 0.45, 0.015]), "axis": np.array([0.3, -0.5, 0.8]), "len": 0.2, "jaw": "CERRADA", "cautery": True}]
    return [sim.renderer.render(raw, sim.K, R0, t0, 1.0 + i / 60, tools, 0.96) for i in range(frames)]


@unittest.skipUnless(HAVE, "taichi/moderngl no instalados")
class Integracion(unittest.TestCase):
    def _sim(self, lc, proc="colecistectomia"):
        from endotrainer.sim3d import app3d
        try:
            return app3d.Sim3D(320, 180, "test", "cpu", local_cfg=lc, verbose=False, procedure=proc)
        except Exception as e:  # noqa
            raise unittest.SkipTest(f"sin contexto OpenGL/taichi: {e!r}")

    def test_apagado_como_v1_3_43(self):
        from endotrainer.sim3d.app3d import proc_cfg
        sim = self._sim({"contexto": "off"})
        try:
            self.assertFalse(sim.contexto_on); self.assertIsNone(sim.tissue.ctx_contacto); self.assertIsNone(sim.renderer.ctxgl)
            self.assertIsNone(sim.renderer.tool_cols)
            base = proc_cfg("colecistectomia")
            for k in ("contexto", "contexto_cfg", "caja", "contexto_activo", "contexts_intended"):
                self.assertNotIn(k, sim.c)
            self.assertEqual(sim.c["colors"], base["colors"]); self.assertEqual(sim.c["virtual_scope"], base["virtual_scope"])
            self.assertNotIn("contexto", sim.report()); self.assertNotIn("contexto", sim.tissue.report())
            img = _golden_scene(sim, 3)[-1]
            from tests.test_render_d_off import GOLDEN_GL, GOLDEN_1329
            if sim.renderer.info == GOLDEN_GL[0] and GOLDEN_GL[1] in sim.renderer.gl_version:   # golden solo en el GL del box
                self.assertEqual(hashlib.sha256(img.tobytes()).hexdigest(), GOLDEN_1329["colecistectomia"])
        finally:
            sim.renderer.release()

    def test_encendido_dibuja_puntua_y_libera(self):
        sim = self._sim({"contexto": "on"})
        try:
            self.assertTrue(sim.contexto_on); r = sim.renderer
            self.assertIsNotNone(r.ctxgl); self.assertIsNotNone(sim.tissue.ctx_contacto)
            on = _golden_scene(sim)[-1]
            self.assertGreater(on.std(), 5)
            rep = sim.report()
            self.assertTrue(rep["contexto"]["activo"]); self.assertGreater(rep["contexto"]["triangulos"], 1000)
            self.assertIn("contexto", rep["diseccion_3d"])
            # halo: punta a ~1 mm del coledoco -> nivel 2 y halo dibujado
            ch = next(s for s in sim.tissue.scene.structures if s["name"].startswith("Conducto hepático común"))
            p = np.asarray(ch["pts"][1], float) + np.array([0, 0, ch["radius"] + 0.001])
            for i in range(3):
                sim.tissue.step(DT, {"derecha": {"pos": p, "jaw": "ABIERTA", "cautery": False}})
            _golden_scene(sim, 1, [{"pos": p, "axis": np.array([0.3, -0.6, 0.75]), "len": 0.2, "jaw": "ABIERTA", "cautery": False}])
            self.assertEqual(list(r.ctxgl.halo_last.values()), [2])
            # instrumentos realistas: mismos arrays en los dos caminos
            tl = [{"pos": np.array([0.05, 0.03, 0.02]), "axis": np.array([0, -0.5, 0.8]), "len": 0.2, "jaw": "ABIERTA", "cautery": False}]
            for (V1, N1, C1, F1), (V2, N2, C2, F2) in zip(r._tool_meshes(tl), r._tool_meshes_fast(tl)):
                self.assertTrue(np.array_equal(C1, C2) and np.array_equal(F1, F2))
            self.assertTrue(np.allclose(r._tool_meshes(tl)[0][2][0], r.tool_cols[0]))
        finally:
            sim.renderer.release()
        self.assertIsNone(sim.renderer.ctxgl)
        sim.renderer.release()                                          # idempotente

    def test_lesion_en_tissue_baja_la_seguridad(self):
        from endotrainer.sim3d.scoring import summarize
        sim = self._sim({"contexto": "on"})
        try:
            T = sim.tissue; cc = T.ctx_contacto
            p = punto_pen(cc, "Duodeno", 0.004, (0.112, 0.074, 0.05))
            for i in range(15):
                T.step(DT, {"derecha": {"pos": p, "jaw": "ABIERTA", "cautery": False}})
            rep = sim.report(); d = rep["diseccion_3d"]
            self.assertEqual(d["contexto"]["lesiones_por_clase"], {"hueca": 1})
            self.assertIn("contexto_lesion_mecanica", [e["tipo"] for e in d["eventos"]])
            s_on = summarize(copy.deepcopy(rep)); rep2 = copy.deepcopy(rep); del rep2["diseccion_3d"]["contexto"]
            self.assertEqual(summarize(rep2)["seguridad"] - s_on["seguridad"], 6)
            T.reset(); self.assertEqual(sum(cc.lesiones), 0)
        finally:
            sim.renderer.release()

    def test_otros_procedimientos_sin_cambios(self):                   # §2.5 (12)
        sim = self._sim({"contexto": "on"}, "pelvis")
        try:
            self.assertFalse(sim.contexto_on); self.assertIn("no disponible", sim.contexto_aviso)
            self.assertIsNone(sim.renderer.ctxgl); self.assertNotIn("contexto", sim.report())
        finally:
            sim.renderer.release()


if __name__ == "__main__":
    unittest.main()
