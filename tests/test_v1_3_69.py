"""v1.3.69: interaccion con el tejido (agarre con correa, marcador sobre el tejido, intencion + agarre blando, diseccion roma, perforacion por episodio,
oclusion sin ArUco). Cada bandera se prueba ENCENDIDA y APAGADA (apagada = bit a bit la 1.3.68); con el contexto encendido van ON por defecto."""
import copy
import unittest

import numpy as np

from endotrainer.sim3d import app3d, contexto as CX, interaccion as IT, oclusion as OC, vesicula as VS

try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import backend
    HAS_TI = True
except Exception:  # pragma: no cover
    HAS_TI = False

OPEN, CLOSED = "ABIERTA", "CERRADA"
DT = 1.0 / 60.0
FLAGS_GRASP = ("correa", "marcador", "intencion", "blando_maryland")


def cfg_base(grasp=None, clear=None, extra=None):
    """Colecistectomia SIN contexto (golden) + bloques grasp/clear explicitos (las banderas nuevas viven en el codigo APAGADAS)."""
    cfg = app3d._merge(app3d.proc_cfg("colecistectomia"), extra or {})
    cfg["grasp"] = {**cfg["grasp"], **(grasp or {})}; cfg["clear"] = {**cfg["clear"], **(clear or {})}
    return cfg


def tissue(grasp=None, clear=None, preset="test", extra=None):
    from endotrainer.sim3d.tissue import Tissue3D
    return Tissue3D(cfg_base(grasp, clear, extra), preset)


def punto_superficie(t):
    x = t.positions(); vs = t._surface_verts(); c = np.array(t.cfg["field_m"][:2]) / 2
    cand = vs[np.linalg.norm(x[vs][:, :2] - c, axis=1) < 0.012]
    return x[cand[np.argmax(x[cand][:, 2])]].copy()


def punto_grasa(t):
    x = t.positions(); vs = t._surface_verts(); cent = t._centroids(); best = None
    for k in np.nonzero(t.fat & t.active)[0][:400]:
        d = np.linalg.norm(x[vs] - cent[k], axis=1); j = int(np.argmin(d))
        if best is None or d[j] < best[0]:
            best = (d[j], vs[j])
    return x[best[1]].copy()


def paso(t, now, p, jaw, role="maryland", cierre=None, cautery=False):
    tl = {"pos": p, "jaw": jaw, "cautery": cautery, "role": role}
    if cierre is not None:
        tl["cierre"] = cierre
    t.step(DT, {"derecha": tl}, now)


def agarrar_y_tirar(t, dz_mm=20.0, n_cierre=8, frames=30, dtf=0.06, role="maryland"):
    p0 = punto_superficie(t); now = 0.0; ms = []
    for _ in range(2):
        now += dtf; paso(t, now, p0, OPEN, role)
    for _ in range(n_cierre):
        now += dtf; paso(t, now, p0, CLOSED, role)
    for k in range(frames):
        now += dtf; paso(t, now, p0 + np.array([0, 0, dz_mm * 1e-3 * min(1.0, (k + 1) / 3.0)]), CLOSED, role)
        g = t.grab.get("derecha"); ms.append(float(g["m"]) if g and "m" in g else None)
    return ms


def _igual(a, b):
    """Compara listas de specs con arrays numpy."""
    f = lambda L: repr([[np.round(np.asarray(v, float), 9).tolist() if not isinstance(v, (int, float)) else v for v in s] for s in L])
    return f(a) == f(b)


# ----------------------------------------------------------------------------------------------------------------- configuracion
class Configuracion(unittest.TestCase):
    def test_codigo_apagado_y_golden(self):
        for k in FLAGS_GRASP:
            self.assertFalse(IT.DEF_GRASP[k], k)
        self.assertFalse(IT.DEF_CLEAR["diseccion_roma"]); self.assertEqual(IT.DEF_VESICULA["union_hold_s"], 0.0); self.assertFalse(IT.DEF_VESICULA["perf_episodio"])
        self.assertFalse(OC.OCC_DEFAULTS["excluir_aruco"]); self.assertFalse(VS.VESICULA_DEFECTO["perf_episodio"])
        base = app3d.proc_cfg("colecistectomia")                         # contexto apagado = golden: ninguna clave nueva
        for k in FLAGS_GRASP:
            self.assertNotIn(k, base["grasp"])
        self.assertNotIn("diseccion_roma", base["clear"]); self.assertFalse(base["grasp"]["slip"])
        self.assertFalse(IT.flag({}, "correa")); self.assertFalse(IT.flag(None, "marcador"))

    def test_contexto_enciende_las_seis_y_slip_sigue_off(self):
        c = CX.aplicar(app3d.proc_cfg("colecistectomia"), "colecistectomia")
        for k in FLAGS_GRASP:
            self.assertTrue(c["grasp"][k], k)
        self.assertTrue(c["clear"]["diseccion_roma"]); self.assertEqual(c["vesicula"]["union_hold_s"], 0.3); self.assertTrue(c["vesicula"]["perf_episodio"])
        self.assertTrue(c["grasp"]["slip"])                             # 1.3.70: grasp.slip ON con el contexto (aprobado 14 dic 18:21)
        self.assertEqual(c["grasp"]["radius"], app3d.proc_cfg("colecistectomia")["grasp"]["radius"])

    def test_clave_explicita_manda_y_no_muta(self):
        base = app3d.proc_cfg("colecistectomia")
        loc = {"sim3d_gpu": {"grasp": {"correa": False, "intencion_s": 0.3}, "clear": {"diseccion_roma": False}, "vesicula": {"perf_episodio": False}}}
        base = app3d.overrides_sim3d_gpu(base, loc); snap = copy.deepcopy(base)
        c = CX.aplicar(base, "colecistectomia", loc)        # mismo orden que Sim3D.__init__
        self.assertFalse(c["grasp"]["correa"]); self.assertEqual(c["grasp"]["intencion_s"], 0.3)
        self.assertTrue(c["grasp"]["marcador"]); self.assertFalse(c["clear"]["diseccion_roma"]); self.assertFalse(c["vesicula"]["perf_episodio"])
        self.assertEqual(base, snap)

    def test_otros_procedimientos_sin_cambios(self):
        c = CX.aplicar(app3d.proc_cfg("pelvis"), "pelvis")
        self.assertNotIn("contexto_cfg", c); self.assertNotIn("correa", c["grasp"])

    def test_oclusion_cfg(self):
        self.assertTrue(OC.occ_cfg({"excluir_aruco": True})["excluir_aruco"]); self.assertFalse(OC.occ_cfg(None)["excluir_aruco"])
        self.assertEqual(OC.occ_cfg({"aruco_dilat_mm": 2})["aruco_dilat_mm"], 2.0)
        self.assertEqual({k: v for k, v in OC.occ_cfg(None).items() if k not in ("excluir_aruco", "aruco_dilat_mm", "vastago_margen_mm")},
                         {k: v for k, v in OC.OCC_DEFAULTS.items() if k not in ("excluir_aruco", "aruco_dilat_mm", "vastago_margen_mm")})

    def test_correa_unitaria(self):
        g = {"center": np.zeros(3)}; gc = IT.DEF_GRASP
        o = IT.correa(g, np.array([0.02, 0, 0]), gc, 1.0, 1.6)
        self.assertAlmostEqual(float(o[0]), 0.003); self.assertGreater(g["lag_mm"], 16.9)
        o2 = IT.correa(g, np.array([0.02, 0, 0]), gc, 1.6, 1.6)               # tejido tenso: paso mas corto
        self.assertAlmostEqual(float(o2[0] - o[0]), 0.0006)
        o3 = IT.correa(g, np.array([0.0031, 0, 0]), gc, 1.0, 1.6)             # bajo el limite: sin recorte
        self.assertTrue(np.allclose(o3, [0.0031, 0, 0]) or o3[0] <= 0.0031 + 1e-9)

    def test_color_marcador_cian_ambar_rojo(self):
        c0, s0 = IT.color_marcador(1.0, 1.6, 2.0); c1, _ = IT.color_marcador(1.6, 1.6, 2.0); c2, s2 = IT.color_marcador(2.0, 1.6, 2.0)
        self.assertGreater(c0[2], c0[0]); self.assertGreater(c1[0], c1[2]); self.assertGreater(c1[1], 0.5)       # cian -> ambar
        self.assertGreater(c2[0], 0.9); self.assertLess(c2[1], 0.2); self.assertLess(s0, 0.01); self.assertGreater(s2, 0.9)


# ----------------------------------------------------------------------------------------------------------------- agarre
@unittest.skipUnless(HAS_TI, "taichi")
class Agarre(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def test_off_bit_a_bit(self):
        a = tissue(); b = tissue({k: False for k in FLAGS_GRASP}, {"diseccion_roma": False})
        ma = agarrar_y_tirar(a); mb = agarrar_y_tirar(b)
        self.assertEqual(ma, mb); self.assertTrue(np.array_equal(a.positions(), b.positions()))
        self.assertEqual((a.grasps, a.tears, a.max_stretch), (b.grasps, b.tears, b.max_stretch))
        self.assertNotIn("interaccion", a.report()); self.assertNotIn("interaccion", b.report())

    def test_correa_estiramiento_gradual(self):
        off = agarrar_y_tirar(tissue()); on_t = tissue({"correa": True}); on = agarrar_y_tirar(on_t)
        sub_off = max(b - a for a, b in zip(off, off[1:]) if a and b); sub_on = max(b - a for a, b in zip(on, on[1:]) if a and b)
        self.assertGreater(off[1] - 1.0, on[1] - 1.0)                         # el 2.o cuadro: sin correa casi todo el salto; con correa menos
        self.assertLess(on[0], off[0]); self.assertLess(sub_on, sub_off + 1e-9)
        g = on_t.grab["derecha"]; self.assertGreater(g.get("lim", 0), 0)       # el limite actuo
        self.assertLessEqual(on[2] - 1.0, 0.6 + 1e-6)
        self.assertEqual(on_t.interaccion_report()["agarres_correa_limitados"], 1)

    def test_correa_sigue_a_la_punta_sin_perderla(self):
        t = tissue({"correa": True}); agarrar_y_tirar(t, 20.0, frames=60)
        g = t.grab["derecha"]; self.assertLess(g["lag_mm"], 1.0)               # a los 3,6 s el objetivo alcanzo la punta
        self.assertEqual(t.tears, 0)

    def test_marcador_sobre_el_tejido_y_anticipa(self):
        from endotrainer.sim3d.fx_events import FxQueue
        t = tissue({"marcador": True}); t.fx = FxQueue(); agarrar_y_tirar(t, 14.0, frames=12)
        ev = [e for e in t.fx.events if e.kind == "agarre"]
        self.assertGreater(len(ev), 3)
        p_tej = t.positions()[t.grab["derecha"]["idx"]]
        for e in ev:                                                         # sobre el tejido (cerca de las particulas), NUNCA un instrumento
            self.assertLess(float(np.linalg.norm(np.asarray(e.pos, float) - p_tej.mean(0))), 0.05)
        g = t.grab["derecha"]; self.assertGreaterEqual(g["nivel"], g["m"] - 1e-6)           # nivel = max(estiramiento, previsto)
        self.assertGreater(len({tuple(round(c, 2) for c in e.rgba[:3]) for e in ev}), 1)     # el color cambia con la subida
        t2 = tissue(); t2.fx = FxQueue(); agarrar_y_tirar(t2, 14.0, frames=12)
        self.assertEqual([e for e in t2.fx.events if e.kind == "agarre"], [])      # apagado: nada

    def test_marcador_anticipa_por_velocidad(self):
        from endotrainer.sim3d.fx_events import FxQueue
        fx = FxQueue(); gc = {**IT.DEF_GRASP, "marcador": True}; tc = {"warn_stretch": 1.6, "stretch": 2.0}; g = {}
        IT.marcador(fx, g, np.zeros(3), 1.2, 0.0, "R", gc, tc)
        n = IT.marcador(fx, g, np.zeros(3), 1.4, 0.1, "R", gc, tc)           # sube 2/s -> +0,5 en 0,25 s
        self.assertGreater(n, 1.4 + 0.2)

    def test_intencion_retrasa_y_cancela(self):
        t0 = tissue(); t = tissue({"intencion": True}); p0 = punto_superficie(t); now = 0.0
        for tt in (t0, t):
            n = 0.0
            for _ in range(2):
                n += 0.06; paso(tt, n, p0, OPEN)
        n0 = n
        for k in range(8):                                                    # 0,06 .. 0,48 s cerrada
            n0 += 0.06; paso(t0, n0, p0, CLOSED); paso(t, n0, p0, CLOSED)
            if k == 0:
                self.assertEqual(t0.grasps, 1); self.assertEqual(t.grasps, 0)   # sin bandera agarra al instante; con ella espera
            if k == 2:
                self.assertEqual(t.grasps, 0)                                   # 0,18 s < 0,25
            if k == 4:
                self.assertEqual(t.grasps, 0)                                   # 0,24 s
            if k == 5:
                self.assertEqual(t.grasps, 1)                                   # 0,30 s >= 0,25 s
        t2 = tissue({"intencion": True}); n = 0.0                               # cierre fugaz (<0,25 s) y reabre: no agarra
        for _ in range(2):
            n += 0.06; paso(t2, n, p0, OPEN)
        for _ in range(2):
            n += 0.06; paso(t2, n, p0, CLOSED)
        for _ in range(4):
            n += 0.06; paso(t2, n, p0, OPEN)
        self.assertEqual(t2.grasps, 0); self.assertFalse(t2.grab)
        t3 = tissue({"intencion": True}); n = 0.0                               # mueve la punta mas de 4 mm cerrando: cancela
        for _ in range(2):
            n += 0.06; paso(t3, n, p0, OPEN)
        for k in range(8):
            n += 0.06; paso(t3, n, p0 + np.array([0.006 * min(k, 1), 0, 0]), CLOSED)
        self.assertEqual(t3.grasps, 0); self.assertEqual(t3.intenciones_canceladas, 1)

    def test_blando_maryland_suelta_en_vez_de_desgarrar(self):
        t = tissue({"blando_maryland": True}); ms = agarrar_y_tirar(t, 20.0)
        self.assertIsNone(ms[-1]); self.assertEqual(t.tears, 0); self.assertFalse(t.grab)
        self.assertEqual(t.blando_sueltas, 1); self.assertTrue(any(e["tipo"] == "agarre_blando_suelto" for e in t.events))
        t2 = tissue({"blando_maryland": True}); agarrar_y_tirar(t2, 0.0, frames=5)           # sin tirar: agarra con menos particulas
        t3 = tissue(); agarrar_y_tirar(t3, 0.0, frames=5)
        self.assertLessEqual(len(t2.grab["derecha"]["idx"]), len(t3.grab["derecha"]["idx"]))
        t4 = tissue({"blando_maryland": True}); agarrar_y_tirar(t4, 0.0, frames=5, role="grasper")      # otro rol: agarre normal
        self.assertEqual(len(t4.grab["derecha"]["idx"]), len(t3.grab["derecha"]["idx"]))

    def test_slip_sigue_apagado_con_todo_encendido(self):
        t = tissue({k: True for k in FLAGS_GRASP}); self.assertFalse(IT.flag(t.cfg["grasp"], "slip", {"slip": False}))


# ----------------------------------------------------------------------------------------------------------------- diseccion roma
@unittest.skipUnless(HAS_TI, "taichi")
class Roma(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    @staticmethod
    def correr(t, seq):
        p = punto_grasa(t); now = 0.0; out = []
        for jaw, cierre, dp in seq:
            now += 0.06; paso(t, now, p + np.asarray(dp, float), jaw, "maryland", cierre); out.append(t.cleared_fat)
        return out

    def test_abierta_e_inmovil_no_hace_nada(self):
        seq = [(OPEN, 0.0, (0, 0, 0))] * 20
        self.assertGreater(self.correr(tissue(), seq)[-1], 0)                        # legacy: la grasa se retira "sola" con la pinza abierta
        t = tissue(clear={"diseccion_roma": True}); self.assertEqual(self.correr(t, seq)[-1], 0)
        self.assertEqual(t.roma.aperturas, 0)

    def test_cerrada_abre_retira_y_hay_que_recerrar(self):
        t = tissue(clear={"diseccion_roma": True})
        o = self.correr(t, [(CLOSED, 1.0, (0, 0, 0))] * 5 + [(OPEN, 0.5, (0, 0, 0))] * 3)
        self.assertEqual(o[4], 0); self.assertGreater(o[-1], 0); self.assertEqual(t.roma.aperturas, 1)
        ev = [e for e in t.events if e["tipo"] == "diseccion_roma"]; self.assertEqual(len(ev), 1); self.assertAlmostEqual(ev[0]["apertura"], 0.5, places=2)
        # abrir del todo, cerrar a medias (sin cerrar de verdad) y volver a abrir: NO repite
        t2 = tissue(clear={"diseccion_roma": True}); p = punto_grasa(t2); now = 0.0
        for jaw, c in [(CLOSED, 1.0)] * 5 + [(OPEN, 0.0)] * 6:
            now += 0.06; paso(t2, now, p, jaw, "maryland", c)
        n1 = t2.cleared_fat; self.assertGreater(n1, 0)
        for _ in range(2):
            now += 0.06; paso(t2, now, p + np.array([0.012, 0, 0]), OPEN, "maryland", 0.0)   # se mueve sobre otra zona, abierta
        for _ in range(6):
            now += 0.06; paso(t2, now, p + np.array([0.012, 0, 0]), OPEN, "maryland", 0.0)
        self.assertEqual(t2.cleared_fat, n1); self.assertEqual(t2.roma.aperturas, 1)

    def test_lente_proporcional_a_la_apertura(self):
        res = []
        for a in (0.4, 1.0):
            t = tissue(clear={"diseccion_roma": True, "roma_largo_mm": 14.0}, preset="baja")
            self.correr(t, [(CLOSED, 1.0, (0, 0, 0))] * 4 + [(OPEN, 1.0 - a, (0, 0, 0))] * 2); res.append(t.cleared_fat)
        self.assertLess(res[0], res[1])

    def test_empuje_cerrada_abre_tunel_pequeno(self):
        t = tissue(clear={"diseccion_roma": True}); t.keep_zones = []          # el punto de prueba cae en grasa a preservar (el tunel la respeta: test aparte)
        seq = [(CLOSED, 1.0, (0, 0, 0))] * 3 + [(CLOSED, 1.0, (0.001 * i, 0, 0)) for i in range(8)]
        o = self.correr(t, seq)
        self.assertGreater(o[-1], 0); self.assertEqual(t.roma.tuneles, 1)               # como mucho UN tetra de tunel por cierre (roma_tunel_max)
        self.assertLessEqual(o[-1], 1)
        seq2 = [(OPEN, 1.0, (0, 0, 0))] * 2 + [(CLOSED, 1.0, (0.012 + 0.001 * i, 0.01, 0)) for i in range(8)]       # abre y vuelve a cerrar: otra cuota
        t2 = tissue(clear={"diseccion_roma": True, "roma_tunel_max": 2}); t2.keep_zones = []; self.correr(t2, seq + seq2)
        self.assertGreaterEqual(t2.roma.tuneles, 1); self.assertLessEqual(t2.roma.tuneles, 3)
        t3 = tissue(clear={"diseccion_roma": True}); o3 = self.correr(t3, [(CLOSED, 1.0, (0, 0, 0))] * 12)
        self.assertEqual(o3[-1], 0)                                                    # cerrada e inmovil: nada

    def test_tunel_no_toca_la_grasa_a_preservar(self):
        t = tissue(clear={"diseccion_roma": True}); p = punto_grasa(t)
        t.keep_zones = [("zona", np.ones(len(t.active), bool))]; t.__dict__.pop("_keep_union", None)       # toda la grasa es "a preservar"
        self.correr(t, [(CLOSED, 1.0, (0, 0, 0))] * 3 + [(CLOSED, 1.0, (0.001 * i, 0, 0)) for i in range(8)])
        self.assertEqual(t.cleared_fat, 0); self.assertEqual(t.roma.tuneles, 0)

    def test_cauterio_no_cambia(self):
        a = tissue(); b = tissue(clear={"diseccion_roma": True}); pa = punto_grasa(a); pb = punto_grasa(b); now = 0.0
        for _ in range(12):
            now += 0.06; paso(a, now, pa, OPEN, "maryland", None, True); paso(b, now, pb, OPEN, "maryland", None, True)
        self.assertGreater(a.cleared_fat, 0); self.assertEqual(a.cleared_fat, b.cleared_fat)

    def test_mano_agarrando_no_diseca(self):
        t = tissue(clear={"diseccion_roma": True}, grasp={"intencion": False}); p = punto_grasa(t); now = 0.0
        for _ in range(2):
            now += 0.06; paso(t, now, p, OPEN, "maryland", 0.0)
        for _ in range(10):
            now += 0.06; paso(t, now, p, CLOSED, "maryland", 1.0)
        self.assertEqual(t.cleared_fat, 0)


# ----------------------------------------------------------------------------------------------------------------- vesicula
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

    def test_perforacion_episodio_cuenta_una_vez(self):
        for flag, esperado in ((False, 6), (True, 1)):
            v = self.nueva(perf_episodio=flag); now = 0.0
            for k in range(6):                                # 6 aristas nuevas, a 1,2 s una de otra y a 3 cm: legacy cuenta 6
                now += 1.2; v._perforar(np.array([0.03 * k, 0.0, 0.0]), now, "stretch", k)
            self.assertEqual(v.perforaciones, esperado, flag)
        v = self.nueva(perf_episodio=True); now = 0.0
        for k in range(10):
            now += 0.5; v._perforar(np.array([0.0, 0.0, 0.0]), now, "stretch", k)
        self.assertEqual(v.perforaciones, 1)
        now += 3.5; v._perforar(np.array([0.0, 0.0, 0.0]), now, "stretch", 20)             # hueco > 3 s: episodio nuevo
        self.assertEqual(v.perforaciones, 2)

    def test_puntaje_menos_5_por_episodio(self):
        from endotrainer.sim3d import scoring as SC
        v = self.nueva(perf_episodio=True); now = 0.0
        for k in range(40):
            now += 0.1; v._perforar(np.array([0.01 * k, 0.0, 0.0]), now, "stretch", k)
        pts, n = SC.vesicula_penalizacion(int(v.perforaciones), {})
        self.assertEqual(n, 1); self.assertEqual(abs(pts), 5.0)         # -5 por episodio (antes: -5 por arista nueva)
        v2 = self.nueva(perf_episodio=False); now = 0.0
        for k in range(40):
            now += 0.1; v2._perforar(np.array([0.02 * k, 0.0, 0.0]), now, "stretch", k)
        self.assertGreater(v2.perforaciones, 1)

    def test_union_hold(self):
        for hold, rompe_antes in ((0.0, True), (0.3, False)):
            v = self.nueva(union_hold_s=hold); i = int(np.nonzero(v.aon)[0][0]); n0 = int((v.aon > 0).sum())
            for k in range(3):
                v.update((k + 1) * DT, {}, DT)
            x0 = v.x.copy(); v.x[i] = v.apos[i] + np.array([0.0, 0.0, 3.0 * float(v.alen[i])])
            self.assertGreater(float(np.linalg.norm(v.x[i] - v.apos[i]) / v.alen[i]), float(v.p["union_stretch"]))
            now = 1.0; v._stretch(now); self.assertEqual(int(v.aon[i]) == 0, rompe_antes, hold)       # 1.er cuadro por encima del umbral
            if hold > 0:
                for k in range(12):                                   # 0,2 s: aun aguanta
                    now += DT; v._stretch(now)
                self.assertGreater(int(v.aon[i]), 0)
                for k in range(8):                                    # >= 0,3 s: se rompe
                    now += DT; v._stretch(now)
                self.assertEqual(int(v.aon[i]), 0)
        v = self.nueva(union_hold_s=0.3); i = int(np.nonzero(v.aon)[0][0]); x_ok = v.x[i].copy()      # si se relaja a tiempo, el contador se reinicia
        for k in range(3):
            v.update((k + 1) * DT, {}, DT)
        xr = v.x[i].copy(); now = 1.0
        for ciclo in range(4):
            v.x[i] = v.apos[i] + np.array([0.0, 0.0, 3.0 * float(v.alen[i])])
            for k in range(10):
                now += DT; v._stretch(now)
            v.x[i] = v.apos[i]; now += DT; v._stretch(now)
        self.assertGreater(int(v.aon[i]), 0)


# ----------------------------------------------------------------------------------------------------------------- oclusion
class Oclusion(unittest.TestCase):
    def test_off_shader_identico_y_on_con_aruco(self):
        from endotrainer.sim3d import render_gl as RG
        fs = RG.FS_POST if hasattr(RG, "FS_POST") else None
        self.assertIsNotNone(fs)
        a = OC.post_with_occlusion(fs); b = OC.post_with_occlusion(fs, aruco=False)
        self.assertEqual(a, b); self.assertNotIn("en_aruco", a); self.assertNotIn("aq_n", a)
        c = OC.post_with_occlusion(fs, aruco=True)
        self.assertIn("en_aruco", c); self.assertIn("uniform vec2 aq[16]", c); self.assertIn("g_ = 0.0", c)
        self.assertLess(c.index("g_ = 0.0"), c.index("s = mix(s, cc * dim"))              # el peso se anula ANTES de mezclar la camara

    def test_cuadros_aruco_proyectados(self):
        cfg = {"field_m": [0.1, 0.07], "aruco": {"ids": [0, 1, 2, 3], "sheet_mm": [150.0, 100.0], "marker_mm": 20.0}}
        s = 0.5 / 0.2                                    # ortografica: 0.2 m -> ndc 0.5
        PV = np.array([[s, 0, 0, 0], [0, s, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1.0]]) * 1.0
        PV[0, 3] = -s * 0.05; PV[1, 3] = -s * 0.035
        q0 = OC.aruco_quads_suv(cfg, PV, 0.0); q1 = OC.aruco_quads_suv(cfg, PV, 1.5)
        self.assertEqual(q0.shape, (4, 4, 2))
        w0 = q0[0, 1, 0] - q0[0, 0, 0]; w1 = q1[0, 1, 0] - q1[0, 0, 0]
        self.assertAlmostEqual(float(w0), s * 0.02 * 0.5, places=6)                       # lado 20 mm
        self.assertAlmostEqual(float(w1), s * 0.023 * 0.5, places=6)                      # +1,5 mm por lado
        c0 = q0.mean(1); c1 = q1.mean(1); self.assertTrue(np.allclose(c0, c1, atol=1e-9))   # mismo centro
        self.assertAlmostEqual(float(c0[1, 0] - c0[0, 0]), s * 0.15 * 0.5, places=6)       # separacion de la hoja
        PVb = PV.copy(); PVb[3] = [0, 0, 0, -1.0]                                          # detras de la camara: se omiten
        self.assertEqual(OC.aruco_quads_suv(cfg, PVb, 1.5).shape[0], 0)

    def test_vastago_recortado_a_la_region(self):
        tl = {"pos": np.array([0.05, 0.03, 0.01]), "axis": np.array([1.0, 0.0, 0.0]), "len": 0.2, "occ": True, "jaw": CLOSED}
        reg = (0.0, 0.11, 0.0, 0.07)
        off = OC.occluder_specs([tl], OC.occ_cfg(None), reg); on = OC.occluder_specs([tl], OC.occ_cfg({"excluir_aruco": True}), reg)
        self.assertTrue(_igual(off, OC.occluder_specs([tl], OC.occ_cfg(None)))); self.assertAlmostEqual(off[1][0][1][0], 0.25)
        self.assertAlmostEqual(on[1][0][1][0], 0.11, places=6)                              # solo la parte sobre el tejido
        self.assertTrue(_igual([on[0]], [off[0]]))                                                       # las mordazas no cambian
        fuera = {**tl, "pos": np.array([0.3, 0.03, 0.01])}
        self.assertEqual(len(OC.occluder_specs([fuera], OC.occ_cfg({"excluir_aruco": True}), reg)), 2)
        self.assertEqual(OC.recortar_vastago(np.array([0.2, 0.0, 0.0]), np.array([0.3, 0.0, 0.0]), reg), None)

    def test_sin_region_no_recorta(self):
        tl = {"pos": np.array([0.05, 0.03, 0.01]), "axis": np.array([1.0, 0.0, 0.0]), "len": 0.2, "occ": True}
        self.assertTrue(_igual(OC.occluder_specs([tl], OC.occ_cfg({"excluir_aruco": True}), None), OC.occluder_specs([tl], OC.occ_cfg(None))))


class Version(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.74")


if __name__ == "__main__":
    unittest.main()
