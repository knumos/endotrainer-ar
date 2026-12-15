"""v1.3.70: perfil de uso real con el contexto (vaso_proc+clip, slip, proxy de contacto, sombra sobre organos, histeresis de profundidad,
One Euro, jaw_scale_norm, vision_worker, glfw, calibracion automatica de mordazas). Cada pieza se prueba ENCENDIDA y APAGADA;
contexto apagado = golden (1.3.69)."""
import copy
import json
import os
import tempfile
import unittest

import numpy as np

from endotrainer.sim3d import app3d, contexto as CX, sombra as SB, v170 as V

try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import backend
    HAS_TI = True
except Exception:  # pragma: no cover
    HAS_TI = False

OPEN, CLOSED = "ABIERTA", "CERRADA"
DT = 1.0 / 60.0


def cfg_ctx(local=None):
    base = app3d.overrides_sim3d_gpu(app3d.proc_cfg("colecistectomia"), local or {})
    return CX.aplicar(base, "colecistectomia", local or {})


class Configuracion(unittest.TestCase):
    def test_golden_sin_contexto(self):
        c = app3d.proc_cfg("colecistectomia")
        self.assertTrue(c["vaso_proc"]["legacy"]); self.assertFalse(c["vaso_proc"]["on"]); self.assertFalse(c["clip"]["on"]); self.assertFalse(c["grasp"]["slip"])
        self.assertNotIn("proxy", c); self.assertFalse(SB.sombra_cfg(c)["contexto_altura"])
        self.assertFalse(V.DEF_PROXY["on"]); self.assertFalse(V.DEF_DEPTH["snap_histeresis"])
        self.assertIs(V.local_defecto({"a": 1}, False)["a"], 1)
        lc = {"tracking": {"x": 1}}
        self.assertIs(V.local_defecto(lc, False), lc)

    def test_contexto_enciende_el_perfil(self):
        c = cfg_ctx()
        self.assertTrue(c["vaso_proc"]["on"]); self.assertFalse(c["vaso_proc"]["legacy"]); self.assertTrue(c["clip"]["on"])
        self.assertTrue(c["grasp"]["slip"]); self.assertTrue(c["proxy"]["on"]); self.assertTrue(c["sombra"]["contexto_altura"])
        self.assertEqual(SB.sombra_cfg(c)["intensidad"], 0.45)               # la sombra analitica no cambia
        self.assertTrue(c["grasp"]["correa"])                                # las 6 de la 1.3.69 siguen

    def test_clave_explicita_manda_y_no_muta(self):
        loc = {"sim3d_gpu": {"vaso_proc": {"legacy": True}, "clip": {"on": False}, "grasp": {"slip": False}, "proxy": {"on": False},
                             "sombra": {"contexto_altura": False}}}
        base = app3d.overrides_sim3d_gpu(app3d.proc_cfg("colecistectomia"), loc); snap = copy.deepcopy(base)
        c = CX.aplicar(base, "colecistectomia", loc)
        self.assertTrue(c["vaso_proc"]["legacy"]); self.assertTrue(c["vaso_proc"]["on"]); self.assertFalse(c["clip"]["on"])
        self.assertFalse(c["grasp"]["slip"]); self.assertFalse(c["proxy"]["on"]); self.assertFalse(SB.sombra_cfg(c)["contexto_altura"])
        self.assertEqual(base, snap)

    def test_perfil_170_off_apaga_todo(self):
        loc = {"perfil_170": "off"}
        c = cfg_ctx(loc)
        self.assertNotIn("proxy", c); self.assertFalse(c["clip"]["on"]); self.assertFalse(c["grasp"]["slip"])
        self.assertFalse(V.perfil_on(loc, "colecistectomia"))
        self.assertIs(V.local_defecto(loc, V.perfil_on(loc, "colecistectomia")), loc)

    def test_otros_procedimientos_y_contexto_off(self):
        self.assertFalse(V.perfil_on({}, "pelvis")); self.assertFalse(V.perfil_on({"contexto": "off"}, "colecistectomia"))
        self.assertTrue(V.perfil_on({}, "colecistectomia")); self.assertNotIn("proxy", CX.aplicar(app3d.proc_cfg("pelvis"), "pelvis"))

    def test_tracking_defecto(self):
        t = V.tracking_defecto({"hold_frames": 5, "depth": {"enabled": True, "snap_mm": 4}}, True)
        self.assertTrue(t["jaw_scale_norm"]); self.assertTrue(t["vision_worker"]); self.assertEqual(t["one_euro"]["min_cutoff"], 1.0)
        self.assertEqual(t["one_euro"]["beta"], 0.05); self.assertTrue(t["depth"]["snap_histeresis"]); self.assertEqual(t["depth"]["snap_mm"], 4)
        self.assertTrue(t["jaw_auto"]["enabled"]); self.assertEqual(t["hold_frames"], 5)
        t2 = V.tracking_defecto({"jaw_scale_norm": False, "vision_worker": False, "one_euro": {"min_cutoff": 2.0}, "jaw_auto": {"enabled": False}}, True)
        self.assertFalse(t2["jaw_scale_norm"]); self.assertFalse(t2["vision_worker"]); self.assertEqual(t2["one_euro"], {"min_cutoff": 2.0})
        self.assertEqual(t2["jaw_auto"], {"enabled": False})                # una clave explicita manda
        self.assertEqual(V.tracking_defecto({"a": 1}, False), {"a": 1})

    def test_display_worker_y_one_euro_efectivos(self):
        from endotrainer.tracking.vision_worker import vision_worker_on
        lc = V.local_defecto({}, True)
        self.assertEqual(app3d.display_choice(lc), "glfw"); self.assertTrue(vision_worker_on(lc))
        self.assertEqual(app3d.display_choice(lc, "opencv"), "opencv")      # --display manda
        self.assertEqual(app3d.display_choice(V.local_defecto({"display": {"backend": "opencv"}}, True)), "opencv")
        self.assertEqual(app3d.display_choice({}), "opencv"); self.assertFalse(vision_worker_on({}))

    def test_avisos_de_config_fija(self):
        a = V.avisos_config({"display": {"backend": "opencv"}, "tracking": {"vision_worker": False, "jaw_scale_norm": False, "smoothing": 0.5}}, True)
        self.assertEqual(len(a), 4)
        self.assertEqual(V.avisos_config({"display": {"backend": "opencv"}}, False), [])
        self.assertEqual(V.avisos_config({"tracking": {"one_euro": {"min_cutoff": 1.0}, "smoothing": 0.5}}, True), [])

    def test_glfw_cae_a_opencv_si_falla(self):
        from unittest import mock
        with mock.patch("endotrainer.sim3d.window_gl.glfw_available", return_value=False):
            self.assertIsNone(app3d._open_gl_window(V.local_defecto({}, True), None, 320, 180, "cpu", "colecistectomia"))


class OneEuro(unittest.TestCase):
    def test_sin_filtros_de_apertura_es_igual_que_1_3_69(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker
        t = ColorMarkerTracker(one_euro={"min_cutoff": 1.0, "beta": 0.05, "d_cutoff": 1.0})
        self.assertIsNone(t._eu_ap); self.assertEqual(t.one_euro, {"min_cutoff": 1.0, "beta": 0.05, "d_cutoff": 1.0})
        a, b, c = t._filt("izquierda", 10.0, 10.0, 0.5, 0.0), t._filt("izquierda", 10.0, 10.0, 0.5, 0.033), None
        self.assertEqual(a[2], 0.5)

    def test_apertura_con_su_propio_corte(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker
        t = ColorMarkerTracker(one_euro=dict(V.ONE_EURO_170))
        self.assertEqual(t._eu_ap["min_cutoff"], 6.0); self.assertEqual(t.one_euro["min_cutoff"], 1.0)
        self.assertNotIn("min_cutoff_apertura", t.one_euro)
        t._filt("a", 0.0, 0.0, 1.0, 0.0)
        x, y, op = t._filt("a", 10.0, 0.0, 2.0, 0.033)
        self.assertLess(x, 5.0)                                              # la punta se suaviza (1 Hz)
        self.assertGreater(op, 1.3)                                          # la apertura sigue casi sin retardo (6 Hz)

    def test_one_euro_reduce_el_jitter_de_la_punta(self):
        from endotrainer.tracking.filters import OneEuro as OE
        rng = np.random.default_rng(1); f = OE(**{k: V.ONE_EURO_170[k] for k in ("min_cutoff", "beta", "d_cutoff")})
        raw = 100 + rng.normal(0, 1.5, 300); out = [f(v, i / 30.0) for i, v in enumerate(raw)]
        self.assertLess(np.std(out[30:]), 0.5 * np.std(raw[30:]))


class DepthSnapT(unittest.TestCase):
    O = np.array([0.0, 0.0, 0.3]); D = np.array([0.0, 0.0, -1.0]); S = np.array([0.0, 0.0, 0.0])      # superficie a 0.3 m del origen

    def test_entra_y_se_queda_con_histeresis(self):
        ds = DepthSnap = V.DepthSnap({"snap_hold_mm": 9.0, "snap_soltar_frames": 3})
        snap = 0.004
        p, c = ds.punto("d", self.O, self.D, 0.3 - 0.010, self.S, snap)        # 10 mm sobre la superficie: libre
        self.assertFalse(c); np.testing.assert_allclose(p[2], 0.010, atol=1e-9)
        p, c = ds.punto("d", self.O, self.D, 0.3 - 0.003, self.S, snap); self.assertTrue(c); np.testing.assert_allclose(p, self.S)
        for dz in (0.006, 0.008):                                              # 6-8 mm: sin histeresis ya habria soltado; aqui sigue pegada
            p, c = ds.punto("d", self.O, self.D, 0.3 - dz, self.S, snap); self.assertTrue(c)
        for k in range(3):                                                     # 12 mm: suelta tras 3 frames
            p, c = ds.punto("d", self.O, self.D, 0.3 - 0.012, self.S, snap)
            self.assertEqual(c, k < 2)
        self.assertEqual(ds.cambios, 2)

    def test_sin_histeresis_es_depth_point(self):
        for dz in (0.002, 0.003, 0.006, 0.02):
            q = app3d.depth_point(self.O, self.D, 0.3 - dz, self.S, 0.004)
            self.assertEqual(q[2] == 0.0, dz <= 0.004)

    def test_parpadeo_en_el_borde_no_oscila(self):
        ds = V.DepthSnap({}); estados = []
        for dz in (0.0035, 0.0045, 0.0038, 0.0047, 0.0036, 0.0049, 0.0039):        # ruido alrededor del umbral de 4 mm
            estados.append(ds.punto("d", self.O, self.D, 0.3 - dz, self.S, 0.004)[1])
        self.assertTrue(all(estados))
        base = [app3d.depth_point(self.O, self.D, 0.3 - dz, self.S, 0.004)[2] == 0.0 for dz in (0.0035, 0.0045, 0.0038, 0.0047)]
        self.assertFalse(all(base))                                          # sin histeresis si oscila

    def test_dist_none_y_olvidar(self):
        ds = V.DepthSnap({}); p, c = ds.punto("d", self.O, self.D, None, self.S, 0.004); self.assertTrue(c)
        ds.olvidar("d"); self.assertNotIn("d", ds.st)


@unittest.skipUnless(HAS_TI, "taichi")
class Proxy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])
        from endotrainer.sim3d.tissue import Tissue3D
        cls.cfg = cfg_ctx(); cls.t = Tissue3D(cls.cfg, "test"); cls.cc = cls.t.ctx_contacto
        cls.sol = [i for i, c in enumerate(cls.cc.clases) if c in ("solido", "hueca")]
        P = np.array([[x, y, z] for x in np.linspace(0, 0.12, 25) for y in np.linspace(-0.06, 0.15, 25) for z in np.linspace(0.0, 0.1, 21)])
        d = cls.cc.gc.sdf(P)[:, cls.sol].min(1)
        cls.dentro = P[d < -0.004]

    def sdf_min(self, p):
        return float(self.cc.gc.sdf(p[None])[0][self.sol].min())

    def test_construccion_y_off(self):
        self.assertIsNotNone(self.t.proxy)
        from endotrainer.sim3d.tissue import Tissue3D
        t0 = Tissue3D(app3d.proc_cfg("colecistectomia"), "test"); self.assertIsNone(t0.proxy); self.assertNotIn("proxy", t0.report())
        self.assertIn("proxy", self.t.report())

    def test_aire_libre_no_toca(self):
        tl = {"pos": np.array([0.05, 0.05, 0.095]), "jaw": OPEN}
        out = self.t.proxy.aplicar(self.t, {"derecha": tl})
        self.assertIs(out["derecha"], tl); self.assertNotIn("pos_raw", out["derecha"])

    def test_organo_empuja_hacia_afuera_con_penetracion_elastica(self):
        px = V.ProxyContacto({"on": True}); lim = self.cc.c["radio_punta_m"] - 0.0025
        for p0 in self.dentro[:: max(1, len(self.dentro) // 12)]:
            tl = px.aplicar(self.t, {"derecha": {"pos": p0.copy(), "jaw": OPEN}})["derecha"]
            if "pos_raw" not in tl:
                continue
            np.testing.assert_allclose(tl["pos_raw"], p0)
            self.assertGreaterEqual(self.sdf_min(tl["pos"]), lim - 1e-4)       # como mucho 2,5 mm elasticos
        self.assertGreater(px.frames_organos, 0); self.assertLess(px.empuje_max, 0.026)

    def test_desliza_tangencial(self):
        px = V.ProxyContacto({"on": True, "criticas": False}); p0 = self.dentro[len(self.dentro) // 2].copy()
        a = px.aplicar(self.t, {"d": {"pos": p0}})["d"]["pos"]
        v = np.array([0.0005, 0.0, 0.0]); b = px.aplicar(self.t, {"d": {"pos": p0 + v}})["d"]["pos"]
        self.assertLess(np.linalg.norm(b - a), np.linalg.norm(v) * 20)         # se mueve sobre la superficie, no salta
        self.assertGreaterEqual(self.sdf_min(b), self.cc.c["radio_punta_m"] - 0.0025 - 1e-4)

    def test_critica_no_se_atraviesa_y_no_critica_si(self):
        s = next(s for s in self.t.scene.structures if s.get("critical")); q = np.asarray(s["pts"][1], float)
        px = V.ProxyContacto({"on": True, "organos": False})
        tl = px.aplicar(self.t, {"derecha": {"pos": q.copy()}})["derecha"]
        self.assertIn("pos_raw", tl); self.assertGreater(self.t._structure_distances_vec(tl["pos"])[s["name"]], -1e-9)
        self.assertLess(np.linalg.norm(tl["pos"] - q), 0.004)
        nc = next(s for s in self.t.scene.structures if not s.get("critical") and "cístico" in s["name"]); qn = np.asarray(nc["pts"][1], float)
        out = px.aplicar(self.t, {"derecha": {"pos": qn.copy()}})["derecha"]
        self.assertNotIn("pos_raw", out) if self._lejos_de_criticas(qn) else None

    def _lejos_de_criticas(self, p):
        return min(v for k, v in self.t._structure_distances_vec(p).items()
                   if k in {s["name"] for s in self.t.scene.structures if s.get("critical")}) > 0.0035

    def test_mano_agarrando_no_se_altera(self):
        from endotrainer.sim3d.tissue import Tissue3D
        t = Tissue3D(self.cfg, "test"); t.grab["derecha"] = {"anchor": np.zeros(3), "center": np.zeros(3), "t0": 0.0}
        tl = {"pos": self.dentro[0].copy()}; out = t.proxy.aplicar(t, {"derecha": tl})
        self.assertIs(out["derecha"], tl)

    def test_step_usa_p_tool(self):
        from endotrainer.sim3d.tissue import Tissue3D
        t = Tissue3D(self.cfg, "test"); p0 = self.dentro[0].copy()
        t.step(DT, {"derecha": {"pos": p0, "jaw": OPEN, "cautery": False, "role": "maryland"}}, 0.1)
        self.assertGreater(t.proxy.frames_activo, 0); self.assertIn("proxy", t.report())

    def test_puntaje_mide_la_punta_cruda_y_el_agarre_la_del_proxy(self):
        """Penetrar 4 mm el duodeno sigue siendo lesion (punta cruda) aunque p_tool quede a <= 2,5 mm; sin proxy, igual."""
        from endotrainer.sim3d.tissue import Tissue3D
        from .test_contexto_contacto import punto_pen, D2
        res = {}
        for nombre, cfg in (("on", self.cfg), ("off", cfg_ctx({"sim3d_gpu": {"proxy": {"on": False}}}))):
            t = Tissue3D(cfg, "test"); p = punto_pen(t.ctx_contacto, "Duodeno", 0.004, D2)
            for _ in range(15):
                t.step(DT, {"derecha": {"pos": p, "jaw": OPEN, "cautery": False}})
            res[nombre] = (sum(t.ctx_contacto.lesiones), t.proxy is not None and t.proxy.frames_organos > 0)
        self.assertEqual(res["on"][0], res["off"][0]); self.assertGreaterEqual(res["on"][0], 1)
        self.assertTrue(res["on"][1]); self.assertFalse(res["off"][1])

    def test_coste_por_frame(self):
        import time
        px = V.ProxyContacto({"on": True}); tools = {"derecha": {"pos": np.array([0.05, 0.05, 0.095])}, "izquierda": {"pos": np.array([0.03, 0.04, 0.095])}}
        t0 = time.perf_counter()
        for _ in range(100):
            px.aplicar(self.t, tools)
        self.assertLess((time.perf_counter() - t0) / 100 * 1e3, 5.0)


@unittest.skipUnless(HAS_TI, "taichi")
class SombraContexto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])
        from endotrainer.sim3d.tissue import Tissue3D
        cls.t = Tissue3D(cfg_ctx(), "test"); cls.cc = cls.t.ctx_contacto
        P = np.array([[x, y, 0.1] for x in np.linspace(0, 0.12, 40) for y in np.linspace(-0.06, 0.15, 40)])
        d = cls.cc.g.sdf(P).min(1)
        cls.fuera = P[(d > 0.01)][0]

    def test_altura_sobre_organo(self):
        k = int(np.argmin([self.cc.g.sdf(np.array([[x, y, 0.1]])).min() for x, y in [(0.03, -0.03), (0.07, 0.12)]]))
        # busca una columna con organo debajo
        P = np.array([[x, y, 0.1] for x in np.linspace(0, 0.12, 40) for y in np.linspace(-0.06, 0.15, 40)])
        hit = None
        for p in P:
            z = SB.altura_contexto(self.t, p, 0.1)
            if z is not None and z < 0.099:
                hit = (p, z); break
        self.assertIsNotNone(hit)
        p, z = hit; self.assertLess(abs(float(self.cc.g.sdf(np.array([[p[0], p[1], z]])).min())), 5e-4)

    def test_off_identico_y_on_suma_organos(self):
        sc_off = SB.sombra_cfg({"sombra": {}}); sc_on = SB.sombra_cfg({"sombra": {"contexto_altura": True}})
        self.assertFalse(sc_off["contexto_altura"]); self.assertTrue(sc_on["contexto_altura"])
        P = np.array([[x, y, 0.1] for x in np.linspace(0, 0.12, 40) for y in np.linspace(-0.06, 0.15, 40)])
        casos = []
        for p in P:
            z = SB.altura_contexto(self.t, p, 0.1)
            if z is not None and z < 0.095:
                casos.append(np.array([p[0], p[1], z + 0.008]))               # punta a 8 mm sobre el organo
        self.assertTrue(casos)
        fuera = [p for p in casos if SB.surface_height_under(self.t, p) is None]
        for p in (fuera[:1] or casos[:1]):
            tools = [{"pos": p, "axis": (0, 0, 1)}]
            n0, A0, B0, P0 = SB.project_tools(tools, self.t, sc_off); n1, A1, B1, P1 = SB.project_tools(tools, self.t, sc_on)
            self.assertGreaterEqual(float(P1[0][1]), float(P0[0][1]))       # alpha de la mancha: nunca menor
            if fuera:
                self.assertEqual(float(P0[0][1]), 0.0); self.assertGreater(float(P1[0][1]), 0.0)   # sin tejido debajo: antes sin sombra, ahora con
        self.assertEqual(sc_off["intensidad"], sc_on["intensidad"])         # 0,45 intacto

    def test_sin_instrumento_dibujado(self):
        import inspect
        src = inspect.getsource(SB.project_tools)
        self.assertNotIn("pinza_virtual", src)


class JawAutoT(unittest.TestCase):
    def grasp(self):
        from endotrainer.core.grasp import GraspMonitor
        import endotrainer.shared as sh
        from endotrainer.tracking.color_marker import grasp_cfg
        return GraspMonitor(grasp_cfg(sh.data()["grasp"], {"jaw_scale_norm": True}))

    def alimentar(self, ja, g, hand, t0, n, lo=1.15, hi=2.6, dt=1 / 30.0):
        t = t0
        for i in range(n):
            ja.add(hand, hi if (i // 15) % 2 == 0 else lo, t); t += dt
            ja.tick(t, g)
        return t

    def test_no_ajusta_en_el_calentamiento_y_despues_si(self):
        g = self.grasp(); ja = V.JawAuto({"warmup_s": 6.0}, scale_norm=True, close_frac=g.cfg["calib_close_frac"], open_frac=g.cfg["calib_open_frac"],
                                         min_span=g.cfg["calib_min_span"])
        antes = g.thresholds("izquierda"); t = self.alimentar(ja, g, "izquierda", 0.0, 120)       # 4 s
        self.assertEqual(g.thresholds("izquierda"), antes); self.assertEqual(ja.estado["izquierda"], "calentando")
        t = self.alimentar(ja, g, "izquierda", t, 150)                                           # +5 s
        c, o = g.thresholds("izquierda"); self.assertEqual(ja.estado["izquierda"], "ok")
        self.assertAlmostEqual(c, 1.0 + 0.35 * 1.6, delta=0.05); self.assertAlmostEqual(o, 1.0 + 0.65 * 1.6, delta=0.05)   # c = 1,0 (cintas tocandose)
        self.assertEqual(ja.n_ajustes["izquierda"], 1)

    def test_adaptacion_lenta(self):
        g = self.grasp(); ja = V.JawAuto({"warmup_s": 2.0, "adapt": 0.02, "ventana": 150}, scale_norm=True, close_frac=0.35, open_frac=0.65, min_span=0.3)
        t = self.alimentar(ja, g, "derecha", 0.0, 120, 1.1, 2.6); a = g.thresholds("derecha")
        t = self.alimentar(ja, g, "derecha", t, 300, 1.1, 3.4)                                   # ahora abre mas (otra altura)
        b = g.thresholds("derecha"); self.assertGreater(b[1], a[1]); self.assertLess(b[1], 1.0 + 0.65 * 2.4 + 1e-6)   # sube, pero sin saltar

    def test_manual_gana(self):
        g = self.grasp(); ja = V.JawAuto({"warmup_s": 1.0}, scale_norm=True, close_frac=0.35, open_frac=0.65, min_span=0.3)
        ja.marcar_manual("izquierda"); g.thr["izquierda"] = (1.5, 2.1)
        self.alimentar(ja, g, "izquierda", 0.0, 400)
        self.assertEqual(g.thresholds("izquierda"), (1.5, 2.1)); self.assertEqual(ja.estado["izquierda"], "manual")

    def test_sin_rango_no_toca_y_apagado(self):
        g = self.grasp(); ja = V.JawAuto({"warmup_s": 1.0}, scale_norm=True, close_frac=0.35, open_frac=0.65, min_span=0.3)
        antes = g.thresholds("derecha"); self.alimentar(ja, g, "derecha", 0.0, 300, 1.05, 1.1)   # cintas siempre casi tocandose: sin rango
        self.assertEqual(g.thresholds("derecha"), antes)
        ja2 = V.JawAuto({"enabled": False}, scale_norm=True); self.alimentar(ja2, g, "derecha", 0.0, 300)
        self.assertEqual(g.thresholds("derecha"), antes)

    def test_sim3d_cal_load_save_auto_y_manual(self):
        lc = V.local_defecto({}, True)
        s = app3d.Sim3D(160, 90, "test", "cpu", verbose=False, procedure="colecistectomia", local_cfg=lc)
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS as DM
        try:
            s.setup_tracking({k: dict(v) for k, v in DM.items()}, lc["tracking"], None)
            with tempfile.TemporaryDirectory() as d:
                ruta = os.path.join(d, "cal.json")
                json.dump({"mordazas": {"izquierda": [0.2067, 0.3838], "derecha": [1.5, 2.1]}, "escala_norm": {"derecha": True},
                           "auto_mordazas": {"izquierda": {"umbrales": [1.4, 1.9], "escala_norm": True}}}, open(ruta, "w"))
                got = s.cal_load(ruta, set())
                self.assertEqual(got["unidades_distintas"], ["izquierda"]); self.assertEqual(got["mordazas"], ["derecha"])   # la vieja no vale con scale_norm
                self.assertEqual(s.grasp.thr["derecha"], (1.5, 2.1)); self.assertIn("derecha", s.jaw_auto.manual); self.assertNotIn("izquierda", s.jaw_auto.manual)
                self.assertEqual(got["auto"], ["izquierda"]); self.assertEqual(s.grasp.thr["izquierda"], (1.4, 1.9))
                s.cal_path = ruta; s.jaw_auto.thr["izquierda"] = (1.45, 1.95); s.jaw_auto.estado["izquierda"] = "ok"
                self.assertTrue(s.cal_save_auto())
                sv = json.load(open(ruta)); self.assertEqual(sv["auto_mordazas"]["izquierda"]["umbrales"], [1.45, 1.95])
                self.assertEqual(sv["mordazas"]["derecha"], [1.5, 2.1])              # la manual no se toca
                self.assertNotIn("derecha", sv["auto_mordazas"])
            # sin scale_norm: el archivo viejo carga como siempre
            s2 = app3d.Sim3D(160, 90, "test", "cpu", verbose=False, procedure="colecistectomia")
            s2.setup_tracking({k: dict(v) for k, v in DM.items()}, {}, None); self.assertIsNone(s2.jaw_auto)
            with tempfile.TemporaryDirectory() as d:
                ruta = os.path.join(d, "cal.json"); json.dump({"mordazas": {"izquierda": [0.2067, 0.3838]}}, open(ruta, "w"))
                self.assertEqual(s2.cal_load(ruta, set())["mordazas"], ["izquierda"]); s2.renderer.release()
        finally:
            s.renderer.release()

    def test_sim3d_perfil_integrado(self):
        lc = V.local_defecto({}, True)
        s = app3d.Sim3D(160, 90, "test", "cpu", verbose=False, procedure="colecistectomia", local_cfg=lc)
        try:
            self.assertIsNotNone(s.depth_snap); self.assertIsNotNone(s.tissue.proxy); self.assertTrue(s.c["clip"]["on"])
            from endotrainer.tracking.color_marker import DEFAULT_MARKERS as DM
            s.setup_tracking({k: dict(v) for k, v in DM.items()}, lc["tracking"], None)
            self.assertTrue(s.tracker.scale_norm); self.assertEqual(s.tracker.one_euro["beta"], 0.05); self.assertIn("jaw_auto", s.tracking_report()["calibracion_pinzas"])
            s0 = app3d.Sim3D(160, 90, "test", "cpu", verbose=False, procedure="colecistectomia", local_cfg={"contexto": "off"})
            self.assertIsNone(s0.depth_snap); self.assertIsNone(s0.tissue.proxy); self.assertFalse(s0.c["clip"]["on"]); s0.renderer.release()
        finally:
            s.renderer.release()


class Version(unittest.TestCase):
    def test_version(self):
        from endotrainer import __version__
        from endotrainer import shared
        self.assertEqual(__version__, "1.3.70"); self.assertEqual(shared.data()["version"], "1.3.70")


if __name__ == "__main__":
    unittest.main()
