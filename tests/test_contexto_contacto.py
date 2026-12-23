"""1.3.44: contacto con los organos de contexto, alertas y puntaje (plan_cavidad_colecisto.md rev. 2, §2.5) e
integracion con Tissue3D / Sim3D / LapRenderer (estas ultimas se omiten sin taichi/moderngl).
1.3.45 (revision de Anat): D2 medial (x 0,062-0,065, y 0,084-0,106), pesos nuevos, energia en hueca una vez por episodio,
falciforme (lamina) y energia junto al duodeno critico 12."""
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
D2 = (0.063, 0.092, 0.05)                       # 1.3.45: D2 baja por x 0,062-0,065 (Anat)
FUERA_D2 = np.array([0.063, 0.092, 0.07])       # sobre D2, fuera de todo organo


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
        # duodeno D2 fuera del campo (1.3.45: x 0,063, caudal a la huella y > 0,07), colon transverso, higado S4b/S5
        self.duo = lambda pen: punto_pen(self.cc, "Duodeno", pen, D2)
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

    def test_energia_hueca_una_vez_por_episodio(self):             # 1.3.45: antes cada 1 s (3 s = -36)
        t = self.hold(self.colon(0.0005), 0, 3.05, cautery=True)
        self.assertEqual(sum(self.cc.energia), 1); self.assertEqual(self.pen(), 12)
        for i in range(4):                                         # toques de pedal sin salir de la zona termica
            t = self.hold(self.colon(0.0005), t, 0.3, cautery=False); t = self.hold(self.colon(0.0005), t, 0.5, cautery=True)
        self.assertEqual(sum(self.cc.energia), 1)
        t = self.hold(np.array([0.06, 0.135, 0.07]), t, 0.3)       # sale; vuelve antes del cooldown (1,5 s): mismo aviso
        t = self.hold(self.colon(0.0005), t, 0.5, cautery=True)
        self.assertEqual(sum(self.cc.energia), 1)
        t = self.hold(np.array([0.06, 0.135, 0.07]), t, 2.0)       # sale > cooldown y vuelve: episodio nuevo
        self.hold(self.colon(0.0005), t, 0.5, cautery=True)
        self.assertEqual(sum(self.cc.energia), 2); self.assertEqual(self.pen(), 24)
        self.assertEqual([k for k, _ in self.ev].count("contexto_energia"), 2)

    def test_energia_solido_sigue_maximo_una_por_segundo(self):    # las demas clases no cambian
        self.hold(self.hig(0.0005), 0, 3.05, cautery=True)
        self.assertEqual(sum(self.cc.energia), 3)                  # t = 0,15 / 1,15 / 2,15 s
        self.assertEqual(self.pen(), 15)

    def test_energia_hueca_por_segundo_si_se_desactiva(self):      # interruptor del JSON (comportamiento 1.3.44)
        c = copy.deepcopy(self.c); c["contexto_cfg"]["contacto"]["energia_hueca_por_episodio"] = False
        cc = ContactoContexto(self.ctx, c)
        p = self.colon(0.0005)
        for i in range(int(round(3.05 / DT))):
            cc.evaluar("derecha", p, True, i * DT)
        self.assertEqual(sum(cc.energia), 3)

    def test_falciforme_ligamento_1_y_2(self):                      # 1.3.45: lamina nueva
        k = org_idx(self.cc, "Ligamento falciforme"); self.assertEqual(self.cc.clases[k], "ligamento")
        pr = self.cc.organos[k]["primitivas"][0]
        o, u, v = (np.asarray(pr[x], float) for x in ("o", "u", "v"))
        n = np.cross(u, v); n /= np.linalg.norm(n)
        q = o + 0.5 * u + 0.15 * v                                 # dentro de la lamina, lejos del redondo
        p = q + n * (pr["e"] + self.cc.c["radio_punta_m"] - 0.0015)  # la punta entra 1,5 mm
        self.assertLess(self.cc.g.sdf(p[None])[0, k] - self.cc.c["radio_punta_m"], 0)
        self.hold(p, 0, 1.0, cautery=True)
        r = self.cc.report()
        self.assertEqual(r["energia_por_clase"].get("ligamento"), 1)
        self.assertEqual(r["lesiones_por_clase"], {})                # 2,4 mm de espesor: nunca llega al umbral de 4 mm
        self.assertEqual(self.pen(), 2)

    def test_lesion_higado_solido_3_y_umbral(self):
        self.hold(self.hig(0.0035), 0, 1.0)                        # solido: umbral 4 mm -> 3,5 mm es contacto
        self.assertEqual(self.pen(), 0)
        self.cc.reset(); self.hold(self.hig(0.0045), 10, 1.0)
        self.assertEqual(self.pen(), 3)                            # 1.3.45: -3 (antes -4)

    def test_un_episodio_y_cooldown(self):                          # §2.5 (6)
        t = self.hold(self.duo(0.004), 0, 3.0)                     # presion sostenida 3 s: un solo episodio
        self.assertEqual(sum(self.cc.lesiones), 1)
        t = self.hold(FUERA_D2, t, 0.2)       # sale (d > 0)
        t = self.hold(self.duo(0.004), t, 0.5)                     # vuelve: 3,2 s desde la anterior -> nueva
        self.assertEqual(sum(self.cc.lesiones), 2)
        t = self.hold(FUERA_D2, t, 0.1)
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
                self.cc.evaluar("derecha", FUERA_D2, False, t); t += DT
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
        self.assertEqual(a["seguridad"] - b["seguridad"], 6 + 3 + 12)
        self.assertIn("−21", b["contexto_linea"]); self.assertTrue(any("Energía sobre Colon" in t for t in b["consejos"]))
        self.assertTrue(any(l.startswith("Contexto:") for l in b["lineas"]))
        self.assertFalse(any(c.startswith("contexto") for c in COLUMNS))   # el contexto no anade columnas a progreso.csv (1.3.64: las p1_* son de vaso_proc, al final)

    def test_epiplon_mecanico_0_energia_3(self):
        from endotrainer.sim3d.scoring import contexto_penalizacion
        cx = {"lesiones_por_clase": {"grasa": 2, "ligamento": 1, "pared": 1}, "energia_por_clase": {"grasa": 1, "ligamento": 1, "pared": 1}}
        self.assertEqual(contexto_penalizacion(cx)[0], 0 * 2 + 1 + 2 + 3 + 2 + 3)

    def test_energia_junto_al_duodeno_critico_12(self):            # 1.3.45: corrige la incoherencia -6 vs -12
        from endotrainer.sim3d.scoring import summarize
        base = summarize(copy.deepcopy(self.REP))
        def seg(por_tipo, n):
            rep = copy.deepcopy(self.REP); rep["diseccion_3d"]["energia_cerca_critica"] = n
            if por_tipo is not None:
                rep["diseccion_3d"]["energia_cerca_critica_por_tipo"] = por_tipo
            return base["seguridad"] - summarize(rep)["seguridad"]
        self.assertEqual(seg({"intestino": 1}, 1), 12)
        self.assertEqual(seg({"biliar": 1}, 1), 6)
        self.assertEqual(seg({"intestino": 1, "arteria": 1}, 2), 18)
        self.assertEqual(seg(None, 1), 6)                          # informes antiguos sin desglose: 6 como antes
        rep = copy.deepcopy(self.REP); rep["procedimiento"] = "pelvis"
        rep["diseccion_3d"]["energia_cerca_critica"] = 1; rep["diseccion_3d"]["energia_cerca_critica_por_tipo"] = {"intestino": 1}
        a = copy.deepcopy(rep); del a["diseccion_3d"]["energia_cerca_critica_por_tipo"]
        self.assertEqual(summarize(a)["seguridad"], summarize(rep)["seguridad"])   # otros procedimientos: sin pesos por tipo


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

    def test_apagado_como_v1_3_43(self):          # 1.3.45: salvo el recorte del duodeno critico (golden actualizado)
        from endotrainer.sim3d.app3d import proc_cfg
        sim = self._sim({"contexto": "off", "render": {"shader_realista": False},     # 1.3.54: golden sin shader realista
                         "sim3d_gpu": {"amort": {"on": False}, "retorno": {"on": False}, "soporte": {"on": False}}})   # 1.3.64: fisica F1 ON por defecto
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
        # 1.3.74 (Oswaldo): el halo de proximidad solo se dibuja con la capa de ayuda (contexto_ayuda)
        sim = self._sim({"contexto": "on", "contexto_ayuda": "on"})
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
            p = punto_pen(cc, "Duodeno", 0.004, D2)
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

    def test_energia_junto_al_duodeno_critico_en_tissue(self):        # 1.3.45: el informe trae el tipo de critica
        from endotrainer.sim3d.scoring import summarize
        sim = self._sim({"contexto": "off"})
        try:
            T = sim.tissue
            duo = next(s for s in T.scene.structures if s["name"].startswith("Duodeno"))
            self.assertLessEqual(max(p[0] for p in duo["pts"]), 0.059 + 1e-9); self.assertEqual(duo["radius"], 0.006)
            p = np.asarray(duo["pts"][1], float) + np.array([0, -(duo["radius"] + 0.002), 0.002])   # en la grasa, a ~2 mm
            for i in range(20):
                T.step(DT, {"derecha": {"pos": p, "jaw": "CERRADA", "cautery": True}})
            d = sim.report()["diseccion_3d"]
            self.assertGreaterEqual(d["energia_cerca_critica"], 1)
            self.assertEqual(d["energia_cerca_critica_por_tipo"].get("intestino", 0), d["energia_cerca_critica"])
            rep = sim.report(); a = copy.deepcopy(rep); del a["diseccion_3d"]["energia_cerca_critica_por_tipo"]
            self.assertEqual(summarize(a)["seguridad"] - summarize(rep)["seguridad"], 6 * d["energia_cerca_critica"])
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
