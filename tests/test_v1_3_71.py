"""v1.3.71: correcciones del diagnostico de la sesion del 15 dic 2026 (agarre de grasa, vesicula, oclusion, sombra de la pinza real,
consejo obsoleto). Todas las banderas nuevas viven APAGADAS en el codigo (apagadas = 1.3.70 bit a bit) y solo el perfil opt-in
perfil_171 (config.yaml perfil_171: on) las enciende; contexto apagado = golden. Nunca se dibuja instrumento virtual."""
import copy
import unittest

import numpy as np

from endotrainer.sim3d import app3d, contexto as CX, interaccion as IT, oclusion as OC, sombra as SB, vesicula as VS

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


NUEVAS_GRASP = {"intencion_plano": False, "intencion_estable_frames": 0}
NUEVAS_CLEAR = {"roma_espera_intencion": False, "roma_tras_cierre_s": 0.0, "roma_abre_cooldown_s": 0.0}
NUEVAS_VES = {"agarre_correa_mm": 0.0, "suelta_exceso": False, "agarre_cuerpo": False, "agarre_reintento_s": 0.0,
              "union_traccion_max_pct": 0.0, "plano_agarre": False, "snap": False}


# ----------------------------------------------------------------------------------------------------------------- configuracion
class Configuracion(unittest.TestCase):
    def test_codigo_apagado(self):
        for k, v in NUEVAS_GRASP.items():
            self.assertEqual(IT.DEF_GRASP[k], v, k)
        for k, v in NUEVAS_CLEAR.items():
            self.assertEqual(IT.DEF_CLEAR[k], v, k)
        for k, v in NUEVAS_VES.items():
            self.assertEqual(VS.VESICULA_DEFECTO[k], v, k)
        for k in ("region_sin_contexto", "sin_eje_sin_vastago", "nucleo_oscuro", "aruco_2d"):
            self.assertFalse(OC.OCC_DEFAULTS[k], k)
        self.assertFalse(SB.SOMBRA_DEFAULT["pinza_real"]); self.assertEqual(SB.SOMBRA_DEFAULT["intensidad"], 0.45)
        from endotrainer.sim3d.fisica_perf import FISICA_PERF_DEFAULT
        self.assertEqual(FISICA_PERF_DEFAULT["home_local"], "off")
        self.assertFalse(CX.datos()["contexto_cfg"]["perfil_171_contexto_defecto"])

    def test_defectos_v170_intactos(self):
        """Ningun defecto existente cambia: los 1.3.69/1.3.70 con contexto siguen igual y el perfil 1.3.71 NO se aplica."""
        c = cfg_ctx()
        self.assertTrue(c["grasp"]["intencion"]); self.assertTrue(c["grasp"]["blando_maryland"]); self.assertTrue(c["clear"]["diseccion_roma"])
        self.assertNotIn("intencion_plano", c["grasp"]); self.assertNotIn("roma_abre_cooldown_s", c["clear"])
        self.assertNotIn("suelta_exceso", c["vesicula"]); self.assertNotIn("perfil_171_efectivo", c["contexto_cfg"])
        self.assertEqual(IT.DEF_GRASP["intencion_s"], 0.25); self.assertEqual(IT.DEF_GRASP["intencion_mov_mm"], 4.0)
        self.assertEqual(IT.DEF_GRASP["blando_suelta_stretch"], 1.45); self.assertEqual(IT.DEF_CLEAR["roma_empuje_mm"], 0.5)
        self.assertEqual(VS.VESICULA_DEFECTO["agarre_radio_mm"], 8.0)

    def test_perfil_171_opt_in(self):
        c = cfg_ctx({"perfil_171": "on"})
        self.assertTrue(c["contexto_cfg"]["perfil_171_efectivo"])
        self.assertTrue(c["grasp"]["intencion_plano"]); self.assertEqual(c["grasp"]["intencion_mov_mm"], 10.0)
        self.assertEqual(c["grasp"]["blando_suelta_stretch"], 1.80); self.assertEqual(c["clear"]["roma_abre_cooldown_s"], 0.35)
        self.assertTrue(c["vesicula"]["suelta_exceso"]); self.assertEqual(c["vesicula"]["agarre_radio_mm"], 11.0)
        self.assertTrue(c["sombra"]["pinza_real"]); self.assertEqual(c["fisica_perf"]["home_local"], "on")
        self.assertTrue(c["grasp"]["intencion"])                              # sigue encendida (con la regla nueva)

    def test_clave_explicita_manda_y_no_muta(self):
        loc = {"perfil_171": "on", "sim3d_gpu": {"grasp": {"intencion_mov_mm": 6.0}, "vesicula": {"suelta_exceso": False}}}
        base = app3d.overrides_sim3d_gpu(app3d.proc_cfg("colecistectomia"), loc); snap = copy.deepcopy(base)
        c = CX.aplicar(base, "colecistectomia", loc)
        self.assertEqual(c["grasp"]["intencion_mov_mm"], 6.0); self.assertFalse(c["vesicula"]["suelta_exceso"])
        self.assertEqual(base, snap)

    def test_sin_contexto_y_otros_procedimientos(self):
        g = app3d.proc_cfg("colecistectomia")
        self.assertNotIn("intencion_plano", g["grasp"]); self.assertNotIn("roma_abre_cooldown_s", g["clear"])
        self.assertEqual(CX.aplicar(app3d.proc_cfg("pelvis"), "pelvis", {"perfil_171": "on"}), app3d.proc_cfg("pelvis"))
        self.assertNotIn("perfil_171_efectivo", cfg_ctx({"perfil_171": "off"})["contexto_cfg"])


# ----------------------------------------------------------------------------------------------------------------- intencion (unitaria)
class _T:
    def __init__(self, gc):
        self.cfg = {"grasp": {**IT.DEF_GRASP, "radius": 0.004, "max_particles": 24, **gc}}
        self._intent = {}; self.grab = {}; self.intenciones_canceladas = 0; self.agarro = 0

    def _try_grasp(self, hand, h, p, x, now, blando=False):
        self.agarro += 1; self.grab[hand] = {}


class Intencion(unittest.TestCase):
    def secuencia(self, gc, ps):
        T = _T({"intencion": True, **gc}); T._intent["d"] = {"t0": 0.0, "p": np.asarray(ps[0], float)}
        now = 0.0
        for p in ps:
            now += 0.04
            if IT.intencion_paso(T, "d", 1, np.asarray(p, float), CLOSED, now, None, False):
                break
        return T

    def test_off_salto_z_cancela(self):
        ps = [(0.05, 0.03, 0.010)] + [(0.05, 0.03, 0.022)] * 10       # salto de 12 mm SOLO en profundidad (fusion de marcas)
        T = self.secuencia({}, ps)
        self.assertEqual(T.intenciones_canceladas, 1); self.assertEqual(T.agarro, 0)

    def test_plano_ignora_z(self):
        ps = [(0.05, 0.03, 0.010)] + [(0.05, 0.03, 0.022)] * 10
        T = self.secuencia({"intencion_plano": True}, ps)
        self.assertEqual(T.intenciones_canceladas, 0); self.assertEqual(T.agarro, 1)

    def test_reancla_tras_la_fusion(self):
        ps = [(0.050, 0.03, 0.01), (0.056, 0.03, 0.01)] + [(0.0565, 0.03, 0.01)] * 10    # 6 mm en el 1.er cuadro y luego quieta
        self.assertEqual(self.secuencia({}, ps).intenciones_canceladas, 1)
        T = self.secuencia({"intencion_estable_frames": 2}, ps)
        self.assertEqual(T.intenciones_canceladas, 0); self.assertEqual(T.agarro, 1)

    def test_movimiento_real_sigue_cancelando(self):
        ps = [(0.05 + 0.004 * k, 0.03, 0.01) for k in range(12)]       # 4 mm por cuadro: barrido, no agarre
        T = self.secuencia({"intencion_plano": True, "intencion_estable_frames": 2, "intencion_mov_mm": 10.0}, ps)
        self.assertEqual(T.intenciones_canceladas, 1)


# ----------------------------------------------------------------------------------------------------------------- tejido (taichi)
def tissue(cfg, preset="test"):
    from endotrainer.sim3d.tissue import Tissue3D
    return Tissue3D(cfg, preset)


def cfg_base(grasp=None, clear=None, extra=None):
    cfg = app3d._merge(app3d.proc_cfg("colecistectomia"), extra or {})
    cfg["grasp"] = {**cfg["grasp"], **(grasp or {})}; cfg["clear"] = {**cfg["clear"], **(clear or {})}
    return cfg


@unittest.skipUnless(HAS_TI, "taichi")
class HomeLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def test_mascara_identica(self):
        a = tissue(cfg_base()); b = tissue(cfg_base(extra={"fisica_perf": {"home_local": "on"}}))
        self.assertFalse(a._home_local_on()); self.assertTrue(b._home_local_on())
        if a.solver._home_tau is None:
            self.skipTest("preset sin home")
        rng = np.random.default_rng(7); fat = np.nonzero(a.fat)[0]; cent = a._centroids()
        sels = [rng.choice(fat, k, replace=False) for k in (1, 3, 1, 5, 2)]
        c0 = cent[fat[len(fat) // 2]]                                  # una lamina entera (puede partir componentes)
        sels.append(fat[np.abs(cent[fat, 0] - c0[0]) < 1.2 * a.scene.spacing])
        sels += [rng.choice(fat, 2, replace=False) for _ in range(4)]
        for sel in sels:
            na = a._deactivate(sel); nb = b._deactivate(sel)
            self.assertEqual(na, nb)
            self.assertTrue(np.array_equal(a.solver.home_mask, b.solver.home_mask))
            self.assertEqual(a.solver._hd_prev[1], b.solver._hd_prev[1])
            self.assertTrue(np.array_equal(a.solver.home.to_numpy(), b.solver.home.to_numpy()))
        self.assertGreater(getattr(b.solver, "hd_local", 0), 0); self.assertEqual(getattr(a.solver, "hd_local", 0), 0)

    def test_conexos_detecta_particion(self):
        t = tissue(cfg_base())
        T = t.scene.T; act = np.ones(len(T), bool)
        v0, v1 = int(T[0, 0]), int(T[0, 1])
        self.assertTrue(t.solver._hd_conexos(T, act, np.array([v0, v1])))
        act2 = act.copy(); act2[np.any(np.isin(T, [v1]), axis=1)] = False        # v1 aislado
        self.assertIs(t.solver._hd_conexos(T, act2, np.array([v0, v1])), False)


@unittest.skipUnless(HAS_TI, "taichi")
class Roma(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def _cerrar_y_empujar(self, clear, intent=False):
        from .test_v1_3_69 import punto_grasa, paso
        t = tissue(cfg_base(None, {"diseccion_roma": True, **clear})); t.keep_zones = []; p = punto_grasa(t); now = 0.0
        seq = [(0.0, 0, 0)] * 3 + [(0.001 * i, 0, 0) for i in range(8)]        # cerrada (sin cierre nuevo: no agarra) y empuja 1 mm/cuadro
        for dp in seq:
            now += 0.06
            if intent:
                t._intent["derecha"] = {"t0": now, "p": p + np.asarray(dp, float)}
            paso(t, now, p + np.asarray(dp, float), CLOSED, cierre=1.0)
        return t

    def test_tunel_off_y_espera(self):
        a = self._cerrar_y_empujar({})
        self.assertGreater(a.roma.tuneles, 0)                          # 1.3.70: el ruido de 0,6 mm abre tunel
        self.assertEqual(self._cerrar_y_empujar({"roma_espera_intencion": True}, intent=True).roma.tuneles, 0)
        self.assertEqual(self._cerrar_y_empujar({"roma_tras_cierre_s": 1.0}).roma.tuneles, 0)
        self.assertEqual(self._cerrar_y_empujar({"roma_empuje_mm": 2.5}).roma.tuneles, 0)

    def test_cooldown_apertura(self):
        from .test_v1_3_69 import punto_grasa, paso
        res = {}
        for cd in (0.0, 0.35):
            t = tissue(cfg_base({"intencion": False}, {"diseccion_roma": True, "roma_abre_cooldown_s": cd})); p = punto_grasa(t); now = 0.0
            n0 = [0]; orig = t._surface_verts

            def cuenta(_o=orig, _n=n0):                               # roma_paso solo lee la superficie cuando el gesto actua
                _n[0] += 1; return _o()
            for _ in range(3):
                now += 0.06; paso(t, now, p, CLOSED, cierre=1.0)
            t._surface_verts = cuenta
            for k in range(14):                                        # abre poco a poco (0,84 s)
                now += 0.06; paso(t, now, p, OPEN, cierre=1.0 - 0.05 * (k + 1))
            res[cd] = (n0[0], t.cleared_fat)
        self.assertLess(res[0.35][0], res[0.0][0]); self.assertGreater(res[0.35][1], 0)


@unittest.skipUnless(HAS_TI, "taichi")
class Vesicula(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])
        from endotrainer.sim3d.tissue import Tissue3D
        from .test_v1_3_67 import cfg_colecisto
        cls.cfg = cfg_colecisto(); cls.t = Tissue3D(cls.cfg, "test")

    def nueva(self, **kw):
        return VS.Vesicula(self.t, {**self.cfg, "vesicula": {"on": True, **kw}})

    def test_off_igual(self):
        a = self.nueva(); b = self.nueva(**NUEVAS_VES)
        self.assertEqual(a.estado(), b.estado()); self.assertNotIn("v171", a.estado())

    def test_agarre_cuerpo(self):
        v = self.nueva(); k = int(np.nonzero((v.u > 0.4) & (v.u < 0.55) & ~v.cuello)[0][0]); p = v.x[k].copy()
        self.assertFalse(v.try_grasp("izquierda", p, 0.0))
        v2 = self.nueva(agarre_cuerpo=True); self.assertTrue(v2.try_grasp("izquierda", p, 0.0))
        self.assertFalse(np.any(v2.cuello[v2.grabs["izquierda"]["idx"]]))

    def test_correa(self):
        v = self.nueva(agarre_correa_mm=3.5); k = int(np.argmax(v.u)); p = v.x[k].copy()
        self.assertTrue(v.try_grasp("izquierda", p, 0.0))
        v.update(DT, {"izquierda": {"pos": p + np.array([0.0, 0.0, 0.02])}}, DT)       # 20 mm en un cuadro
        self.assertAlmostEqual(float(np.linalg.norm(v.grabs["izquierda"]["q"] - p)), 0.0035, places=5)

    def test_suelta_por_union_antes_de_romper(self):
        for flag in (False, True):
            v = self.nueva(union_hold_s=0.3, suelta_exceso=flag); i = int(np.nonzero(v.aon)[0][0])
            v.grabs["izquierda"] = {"idx": np.array([i]), "off": np.zeros((1, 3), np.float32), "t0": 0.0}
            now = 1.0
            for _ in range(30):                                        # tira hasta que la pinza suelta; despues el tejido se relaja
                v.x[i] = v.apos[i] + (np.array([0.0, 0.0, 3.0 * float(v.alen[i])]) if v.tiene_agarre("izquierda") or not flag else 0.0)
                now += DT; v._stretch(now)
            if flag:
                self.assertFalse(v.tiene_agarre("izquierda")); self.assertGreater(int(v.aon[i]), 0)
                self.assertEqual(v.estado()["v171"]["sueltas_exceso"], 1)
            else:
                self.assertEqual(int(v.aon[i]), 0)

    def test_tope_de_uniones_por_traccion(self):
        v = self.nueva(union_traccion_max_pct=10.0); act = np.nonzero(v.aon)[0]
        v.x[act] = v.apos[act] + np.array([0.0, 0.0, 1.0]) * (3.0 * v.alen[act])[:, None]
        v._stretch(1.0)
        self.assertLessEqual(int(v.uniones_rotas), int(0.10 * v.n_uniones0)); self.assertGreater(int(v.uniones_rotas), 0)

    def test_ray_hit(self):
        v = self.nueva(); c = v.x.mean(0)
        p = v.ray_hit(c + np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.0, -1.0]))
        self.assertIsNotNone(p); self.assertGreater(p[2], c[2])
        self.assertIsNone(v.ray_hit(c + np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.0, 1.0])))


# ----------------------------------------------------------------------------------------------------------------- oclusion / sombra
class Oclusion(unittest.TestCase):
    def test_shader_off_identico(self):
        from endotrainer.sim3d import render_gl as RG
        fs = RG.FS_POST
        for aq in (False, True):
            a = OC.post_with_occlusion(fs, aruco=aq); b = OC.post_with_occlusion(fs, aruco=aq, nucleo=False)
            self.assertEqual(a, b); self.assertNotIn("occ_n", a)
        c = OC.post_with_occlusion(fs, aruco=True, nucleo=True)
        self.assertIn("occ_peso_n(cc, texture(occ_n, suv).r)", c); self.assertIn("uniform float occ_uo", c); self.assertIn("en_aruco", c)

    def test_sin_eje_sin_vastago(self):
        tl = {"pos": np.array([0.05, 0.03, 0.01]), "axis": np.array([1.0, 0.0, 0.0]), "len": 0.2, "occ": True, "jaw": CLOSED, "occ_eje": False}
        self.assertEqual(len(OC.occluder_specs([tl], OC.occ_cfg(None))), 2)
        on = OC.occluder_specs([tl], OC.occ_cfg({"sin_eje_sin_vastago": True}))
        self.assertEqual(len(on), 1); self.assertTrue(np.allclose(on[0][0][0], OC.occluder_specs([tl], OC.occ_cfg(None))[0][0][0]))
        self.assertEqual(len(OC.occluder_specs([{**tl, "occ_eje": True}], OC.occ_cfg({"sin_eje_sin_vastago": True}))), 2)

    def test_nucleo_estrecho(self):
        cfg = OC.occ_cfg({"nucleo_oscuro": True})
        tl = {"pos": np.array([0.05, 0.03, 0.01]), "axis": np.array([1.0, 0.0, 0.0]), "len": 0.2, "occ": True, "jaw": OPEN}
        ns = OC.nucleo_specs([tl], cfg); occ = OC.occluder_specs([tl], cfg)
        self.assertEqual(len(ns), 2); self.assertAlmostEqual(ns[0][1], 0.00275)
        self.assertLess(ns[0][1], occ[0][1]); self.assertLess(ns[1][1], occ[1][1])

    def test_aruco_2d(self):
        c = np.array([[100.0, 100.0], [140.0, 100.0], [140.0, 140.0], [100.0, 140.0]])   # TL TR BR BL (y hacia abajo)
        q = OC.aruco_quad_2d(c, 1280, 720, 0.25, 0.3)
        self.assertEqual(q.shape, (4, 2))
        lado = 40.0 * 1.25
        self.assertAlmostEqual(float((q[1, 0] - q[0, 0]) * 1280), lado, places=4)
        self.assertAlmostEqual(float(q[0, 1]), 1.0 - (120.0 - 25.0 - 0.3 * lado) / 720.0, places=6)   # alargado hacia el texto (arriba)
        self.assertAlmostEqual(float(q[3, 1]), 1.0 - (120.0 + 25.0) / 720.0, places=6)
        m = OC.aruco_quads_mezcla({0: np.zeros((4, 2)), 1: np.ones((4, 2))}, {1: q})
        self.assertEqual(m.shape, (2, 4, 2)); self.assertTrue(np.allclose(m[1], q)); self.assertTrue(np.allclose(m[0], 0.0))

    def test_region_contexto_mayor_que_la_hoja(self):
        """Comprueba la afirmacion del diagnostico: la caja del contexto es mayor que la hoja de los ArUco."""
        from endotrainer.sim3d import render_gl as RG
        cfg = cfg_ctx()
        cx = CX.Contexto(cfg, "media")
        if cx is None or not hasattr(cx, "bbox"):
            self.skipTest("sin clase de contexto")
        lo, hi = cx.bbox(); sx, sy = np.asarray(cfg["aruco"]["sheet_mm"]) / 1000.0
        self.assertGreater(float(hi[0] - lo[0]), sx); self.assertGreater(float(hi[1] - lo[1]), sy)

        class _S:
            pass
        for flag, mayor in ((False, True), (True, False)):
            r = _S(); r.occ_cfg = OC.occ_cfg({"region_sin_contexto": flag}); r.t = _S(); r.t.scene = _S()
            r.t.scene.X = np.array([[0.0, 0.0, 0.0], [0.1, 0.07, 0.0]]); r.t.contexto = cx
            reg = RG.LapRenderer._occ_region(r)
            self.assertEqual(reg[1] - reg[0] > sx, mayor)


class Sombra(unittest.TestCase):
    def test_sombra_solo_punta(self):
        import inspect
        from endotrainer.sim3d import render_gl as RG
        src = inspect.getsource(RG.LapRenderer._render_scene)
        self.assertIn('sr_.get("pinza_real")', src); self.assertIn("capsulas_instr([])", src)
        self.assertIn("tools_ = []", src); self.assertIn("sh_ = []", src)                   # nunca mallas ni sombra de malla de instrumento
        n, A, B, P = SB.project_tools([], None, SB.sombra_cfg({}))
        self.assertEqual(n, 0)


class Consejo(unittest.TestCase):
    def rep(self, vp):
        d = {"agarres": 0, "desgarros": 0, "grasa_retirada_pct": 0, "movilizacion_pct": 10.0, "pediculos_total": 2, "vasos_ligados": {}}
        if vp is not None:
            d["vasos_proc"] = {"legacy": not vp}
        return {"procedimiento": "colecistectomia", "duracion_s": 10, "frame_ms_medio": 20, "diseccion_3d": d}

    def test_consejo_clips(self):
        from endotrainer.sim3d import scoring as SC
        off = SC.summarize(self.rep(None))["consejos"]; leg = SC.summarize(self.rep(False))["consejos"]
        on = SC.summarize(self.rep(True))["consejos"]
        self.assertEqual(off, leg)
        self.assertTrue(any("No se simulan clips" in c for c in off)); self.assertFalse(any("No se simulan clips" in c for c in on))
        self.assertTrue(any("2 clips proximales" in c for c in on))


class Protegidas(unittest.TestCase):
    def test_constantes(self):
        import inspect
        from endotrainer.sim3d import xpbd
        src = inspect.getsource(xpbd._propagar)
        self.assertIn("np.minimum.at(new, Ta.ravel(), np.repeat(m, 4))", src); self.assertIn("new = new[new]", src)
        self.assertEqual(SB.SOMBRA_DEFAULT["intensidad"], 0.45)


class Habilidades(unittest.TestCase):
    def test_render_skills_no_falla_con_datos_de_ejemplo(self):
        """1.3.71: render_skills lanzaba UnboundLocalError ('snt') si un drill no tenia siguiente nivel."""
        from endotrainer.sim3d import entrenamiento as E, entrenamiento_ui as UI
        data = E.skills_data([], "Ana")
        self.assertTrue(data["drills"])
        data["drills"][0]["siguiente_nivel"] = {}                                         # sin siguiente nivel (antes: crash)
        if len(data["drills"]) > 1:
            data["drills"][1]["siguiente_nivel"] = {"siguiente": "residente", "texto": "2 ses. con 2 estrellas", "bloqueado": True}
        img = np.zeros((900, 1600, 3), np.uint8); hits = []
        UI.render_skills(img, data, None, hits)
        self.assertGreater(int(img.sum()), 0)

    def test_medalla_circuito_con_el_numero_real_de_drills(self):
        from endotrainer.sim3d import entrenamiento as E
        n = len(E.drill_ids()); self.assertEqual(n, 13)
        d = {m[0]: m[2] for m in E.medals([], "Ana")}
        self.assertEqual(d["todos"], f"completa los {n} drills"); self.assertNotIn("5 drills", d["todos"])


class Version(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.71")


if __name__ == "__main__":
    unittest.main()
