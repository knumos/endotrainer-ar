"""v1.3.67: Bloque D F5 (Phys): vesicula deformable (cascaron XPBD), OFF por defecto."""
import unittest

import numpy as np

from endotrainer.sim3d import vesicula as VS

try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import backend
    HAS_TI = True
except Exception:  # pragma: no cover
    HAS_TI = False

DT = 1.0 / 60.0


def cfg_colecisto(extra=None):
    from endotrainer.sim3d import app3d, contexto as CX
    cfg = app3d._merge(app3d.proc_cfg("colecistectomia"), extra or {})
    return CX.aplicar(cfg, "colecistectomia")


class Geometria(unittest.TestCase):
    def test_icosfera_cerrada_642_vertices(self):
        V, F = VS.icosfera(3)
        self.assertEqual((len(V), len(F)), (642, 1280))
        E, H, ef, Hi = VS.aristas_y_bisagras(F)
        self.assertEqual(len(E), 1920); self.assertEqual(len(H), 1920)           # variedad cerrada: cada arista con 2 caras
        self.assertTrue((ef >= 0).all())
        self.assertTrue(np.allclose(np.linalg.norm(V, axis=1), 1.0))

    def test_coloreado_sin_vertices_compartidos(self):
        V, F = VS.icosfera(3); E, H, _, _ = VS.aristas_y_bisagras(F)
        for par in (E, H):
            col, nc = VS.colorear(par, len(V)); self.assertLessEqual(nc, VS.NC_MAX)
            for c in range(nc):
                q = par[col == c].ravel(); self.assertEqual(len(q), len(set(q.tolist())))

    def test_pera_positiva_y_dimensiones(self):
        cfg = cfg_colecisto(); pts, rad = VS.cadena_vesicula(cfg)
        self.assertGreaterEqual(len(pts), 6)
        V, F = VS.icosfera(3); X, u, L = VS.forma_pera(pts, rad, V)
        vol = VS.volumen(X, F)
        if vol < 0:
            vol = -vol
        self.assertTrue(20e-6 < vol < 80e-6, vol)              # 20-80 ml (vesicula humana ~30-50 ml)
        self.assertTrue(0.07 < L < 0.12)

    def test_defecto_off(self):
        self.assertFalse(VS.vesicula_on({})); self.assertFalse(VS.vesicula_on({"vesicula": {"on": False}}))
        self.assertTrue(VS.vesicula_on({"vesicula": {"on": "on"}}))
        p = VS.parametros({}); self.assertFalse(p["on"]); self.assertEqual(p["substeps"], 4)


@unittest.skipUnless(HAS_TI, "taichi")
class Dinamica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])
        from endotrainer.sim3d.tissue import Tissue3D
        cls.cfg = cfg_colecisto(); cls.t = Tissue3D(cls.cfg, "test")

    def nueva(self, **kw):
        return VS.Vesicula(self.t, {**self.cfg, "vesicula": {"on": True, **kw}})

    @staticmethod
    def penetracion(v):
        w = 0.0
        for s in range(v.ns):
            if not v.cm0[s]:
                continue
            a, b = v.ca[s], v.cb[s]; ab = b - a; q = np.clip(((v.x - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
            d = np.linalg.norm(v.x - (a + q[:, None] * ab), axis=1); pn = v.cr[s] - d; pn[v.exentos[:, s] > 0] = -1.0
            w = max(w, float(pn.max()))
        return w

    def test_reposo_estable_y_se_duerme(self):
        v = self.nueva()
        for i in range(300):
            v.update(i * DT, {}, DT)
        self.assertFalse(np.isnan(v.x).any())
        self.assertLess(abs(v.volumen / v.v0 - 1.0), 0.03)
        self.assertLess(float(np.abs(v.x - v.x0).max()), 0.004)      # asienta < 4 mm
        self.assertLess(v.max_stretch, 1.3); self.assertEqual(v.perforaciones, 0)

    def test_fondo_2cm_craneal_sin_interpenetracion_y_volumen_3pc(self):
        v = self.nueva()
        for i in range(60):
            v.update(i * DT, {}, DT)
        i0 = int(np.argmax(v.u)); p0 = v.x[i0].astype(float)
        self.assertTrue(v.try_grasp("R", p0, 1.0)); now = 1.0
        for k in range(190):                                         # 1,67 s de subida (-y = craneal) y 1,5 s de sostener
            now += DT; a = min(1.0, k / 100.0)
            v.update(now, {"R": {"pos": p0 + np.array([0.0, -0.02 * a, 0.0]), "cautery": False}}, DT)
            self.assertLess(self.penetracion(v), 0.0005, k)
            self.assertLess(abs(v.volumen / v.v0 - 1.0), 0.03, k)
        self.assertLess(float(v.x[i0, 1] - p0[1]), -0.018)           # el fondo subio ~2 cm
        self.assertEqual(v.perforaciones, 0); self.assertFalse(np.isnan(v.x).any())
        v.soltar("R")
        for k in range(120):
            now += DT; v.update(now, {}, DT)
        self.assertLess(abs(v.volumen / v.v0 - 1.0), 0.03); self.assertEqual(v.perforaciones, 0)
        self.assertLess(self.penetracion(v), 0.0005)

    def test_union_se_rompe_con_energia_0p2s(self):
        v = self.nueva(); i = int(np.nonzero(v.aon)[0][0]); n0 = int((v.aon > 0).sum()); now = 0.0
        tip = {"R": {"pos": v.apos[i].astype(float), "cautery": True}}
        for k in range(9):                                           # 0,15 s: aun no
            now += DT; v.update(now, tip, DT)
        self.assertGreater(v.aon[i], 0)
        for k in range(6):                                           # >= 0,2 s
            now += DT; v.update(now, tip, DT)
        self.assertEqual(int(v.aon[i]), 0); self.assertLess(int((v.aon > 0).sum()), n0)
        self.assertEqual(v.perforaciones, 0)

    def test_perforacion_por_energia_evento_y_columna(self):
        v = self.nueva(); N = VS.normales(v.x0.astype(float), v.F)
        j = int(np.nonzero((N[:, 2] > 0.8) & (v.u > 0.4) & (v.u < 0.6))[0][0]); now = 0.0
        tip = {"R": {"pos": v.x[j].astype(float) + N[j] * 0.001, "cautery": True}}
        n_ev = len(getattr(self.t, "events", []))
        for k in range(20):                                          # 0,33 s: aun no (perf_energia_s = 0,5)
            now += DT; v.update(now, tip, DT)
        self.assertEqual(v.perforaciones, 0)
        for k in range(20):
            now += DT; v.update(now, tip, DT)
        self.assertEqual(v.perforaciones, 1); self.assertTrue(v.perforada)
        self.assertLess(len(v.F_vis), len(v.F))                      # agujero: caras sin dibujar
        evs = [e for e in getattr(self.t, "events", [])[n_ev:] if e.get("tipo", e.get("type", e.get("nombre"))) == "vesicula_perforada" or "vesicula_perforada" in str(e)]
        self.assertTrue(evs)

    def test_colision_unidireccional_no_mueve_capsulas(self):
        v = self.nueva(); sa0 = self.t.solver.sa.to_numpy().copy()
        for i in range(30):
            v.update(i * DT, {}, DT)
        self.assertTrue(np.array_equal(sa0, self.t.solver.sa.to_numpy()))
        self.assertEqual(int(v.cm[0]), 0)                            # segmento ficticio 0 fuera


@unittest.skipUnless(HAS_TI, "taichi")
class Integracion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def tejido(self, on):
        # 1.3.68 (2): la vesicula esta ENCENDIDA por defecto con el contexto; aqui se fuerza on/off en la cfg DESPUES de aplicar
        from endotrainer.sim3d.tissue import Tissue3D
        cfg = cfg_colecisto(); cfg["vesicula"] = {**(cfg.get("vesicula") or {}), "on": on}
        return Tissue3D(cfg, "test")

    def test_off_no_crea_objeto_y_defecto_json_off(self):
        from endotrainer.sim3d import app3d
        self.assertFalse(app3d.cfg3d()["vesicula"]["on"])
        t = self.tejido(False); self.assertIsNone(t.vesicula)

    def test_off_bit_a_bit_posiciones(self):
        a = self.tejido(False)
        from endotrainer.sim3d.tissue import Tissue3D
        cfg = cfg_colecisto(); cfg["vesicula"] = {**cfg["vesicula"], "on": False}
        b = Tissue3D(cfg, "test")
        for i in range(30):
            a.step(DT, {}, (i + 1) * DT); b.step(DT, {}, (i + 1) * DT)
        self.assertTrue(np.array_equal(a.positions(), b.positions()))

    def test_on_crea_vesicula_y_agarra_el_fondo_con_la_pinza(self):
        t = self.tejido(True); v = t.vesicula
        # 1.3.68 (2): fondo_fijo esta ENCENDIDO por defecto (el fondo no se desplaza); aqui se prueba el agarre libre
        v.fondo = None; v.kin[np.nonzero(v.u > 0.93)[0]] = 0; v._subir_kin()
        self.assertIsNotNone(v)
        i0 = int(np.argmax(v.u)); p0 = v.x[i0].astype(float); now = 0.0
        for k in range(30):
            now += DT; t.step(DT, {"R": {"pos": p0, "jaw": "ABIERTA", "cautery": False}}, now)
        from endotrainer.sim3d.tissue import CLOSED
        for k in range(60):
            now += DT; t.step(DT, {"R": {"pos": p0 + np.array([0, -0.01 * min(1.0, k / 40), 0]), "jaw": CLOSED, "cautery": False}}, now)
        self.assertTrue(v.tiene_agarre("R")); self.assertEqual(len(t.grab), 0)            # agarre de vesicula, no de tejido
        self.assertLess(float(v.x[i0, 1] - p0[1]), -0.008)
        from endotrainer.sim3d.tissue import OPEN
        for k in range(5):
            now += DT; t.step(DT, {"R": {"pos": p0, "jaw": OPEN, "cautery": False}}, now)
        self.assertFalse(v.tiene_agarre("R"))

    def test_contexto_no_dibuja_la_pieza_con_vesicula_on(self):
        from endotrainer.sim3d import contexto as CX
        c0 = cfg_colecisto({"vesicula": {"on": False}}); c0["vesicula"] = {**c0["vesicula"], "on": False}
        c0 = CX.aplicar(c0, "colecistectomia", {"sim3d_gpu": {"vesicula": {"on": False}}})
        c1 = cfg_colecisto({"vesicula": {"on": True}})
        ves0 = [o for o in c0["contexto"] if o.get("material") == "vesicula"]; ves1 = [o for o in c1["contexto"] if o.get("material") == "vesicula"]
        self.assertTrue(ves0 and ves1)
        self.assertTrue(all(o.get("dibujar", True) is not False for o in ves0)); self.assertTrue(all(o.get("dibujar") is False for o in ves1))

    def test_sim3d_on_columna_y_overrides(self):
        from endotrainer.sim3d import app3d
        sim = app3d.Sim3D(320, 180, "test", "cpu", local_cfg={"sim3d_gpu": {"vesicula": {"on": True, "substeps": 3}}}, verbose=False,
                          procedure="colecistectomia")
        try:
            v = sim.tissue.vesicula; self.assertIsNotNone(v); self.assertEqual(v.p["substeps"], 3)
            v.perforaciones = 2; sim._tick_v1353(1.0, {})
            self.assertEqual(sim.metricas.extra.get("vesicula_perforaciones"), 2)
        finally:
            sim.renderer.release()
        sim = app3d.Sim3D(320, 180, "test", "cpu", local_cfg={"sim3d_gpu": {"vesicula": {"on": False}}}, verbose=False, procedure="colecistectomia")
        try:
            self.assertIsNone(sim.tissue.vesicula)
        finally:
            sim.renderer.release()


def _sim_ves(on, w=320, h=180, extra=None):
    from endotrainer.sim3d import app3d
    lc = {"render": {"realista_procs": "todos"}, **(extra or {})}
    lc["sim3d_gpu"] = {"vesicula": {"on": bool(on),
                                   "malla_dibujo_fina": False}}   # 1.3.68 (2): por defecto ON con el contexto; None/False = OFF explicito
    # 1.3.78: malla_dibujo_fina ON por defecto con el contexto; aqui OFF explicito para contar los indices de la malla base
    return app3d.Sim3D(w, h, "test", "cpu", local_cfg=lc, verbose=False, procedure="colecistectomia")


def _shot(sim, now=1.0):
    from endotrainer.sim3d import app3d
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, sim.w, sim.h)
    with sim.renderer.ctx:
        return sim.renderer.render(raw, sim.K, R0, t0, now, [], 0.96)


@unittest.skipUnless(HAS_TI, "taichi")
class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def test_off_imagen_identica_y_sin_objetos_gl(self):
        a = _sim_ves(None); b = _sim_ves(False)
        try:
            self.assertIsNone(a.renderer.vesgl); self.assertIsNone(b.renderer.vesgl)
            self.assertTrue(np.array_equal(_shot(a), _shot(b)))
        finally:
            a.renderer.release(); b.renderer.release()

    def test_on_dibuja_la_vesicula_en_realista_y_en_clasico_y_el_agujero(self):
        for real in (True, False):
            s = _sim_ves(True)
            try:
                r = s.renderer; T = s.tissue; self.assertIsNotNone(r.vesgl); self.assertTrue(r.realista)
                if not real:
                    r.set_realista(False)
                self.assertFalse(r.rd_avisos)
                for i in range(30):
                    T.step(DT, {}, (i + 1) * DT)
                img = _shot(s); self.assertGreater(float(img.mean()), 20.0); self.assertEqual(r.vesgl.draws, 1)
                self.assertEqual(r.vesgl._n_idx, 3 * len(T.vesicula.F))
                T.vesicula._abrir_arista(100)                      # agujero: caras sin dibujar
                _shot(s, 1.1); self.assertEqual(r.vesgl.draws, 2); self.assertLess(r.vesgl._n_idx, 3 * len(T.vesicula.F))
                off = _sim_ves(False)
                try:
                    if not real:
                        off.renderer.set_realista(False)
                    self.assertGreater(float(np.abs(_shot(off).astype(int) - img.astype(int)).mean()), 0.05)    # se ve distinta
                finally:
                    off.renderer.release()
            finally:
                s.renderer.release()


class PuntuacionPerforacion(unittest.TestCase):
    def rep(self, **d):
        base = {"preset": "test", "invasiones_zona_critica": 0, "energia_cerca_critica": 0, "desgarros": 0, "desgarros_junto_a_critica": 0,
                "sangrados": 0, "sangrados_coagulados": 0, "grasa_retirada_pct": 50.0, "ganglios_expuestos": {}, "eventos": []}
        base.update(d)
        return {"procedimiento": "colecistectomia", "duracion_s": 60.0, "diseccion_3d": base}

    def test_sin_vesicula_igual(self):
        from endotrainer.sim3d import scoring as SC
        a = SC.summarize(self.rep()); b = SC.summarize(self.rep(vesicula={"perforaciones": 0}))
        self.assertEqual(a["seguridad"], b["seguridad"]); self.assertEqual(a["puntuacion"], b["puntuacion"])

    def test_perforacion_resta_5_por_perforacion(self):
        from endotrainer.sim3d import scoring as SC
        a = SC.summarize(self.rep())
        b = SC.summarize(self.rep(vesicula={"perforaciones": 1}, eventos=[{"t": 3.0, "tipo": "vesicula_perforada", "bilis": True}]))
        c = SC.summarize(self.rep(vesicula={"perforaciones": 2}, eventos=[{"t": 3.0, "tipo": "vesicula_perforada"}, {"t": 9.0, "tipo": "vesicula_perforada"}]))
        self.assertEqual(a["seguridad"] - b["seguridad"], 5); self.assertEqual(a["seguridad"] - c["seguridad"], 10)
        self.assertEqual(SC.COLUMNS[-2:], ["p1_fugas_biliares", "p1_cortes_cerca_clip"])   # 1.3.68 (2): la nueva al final

    def test_sin_doble_conteo_con_fuga_biliar(self):
        from endotrainer.sim3d import scoring as SC
        d = {"vesicula": {"perforaciones": 1}, "eventos": [{"t": 3.0, "tipo": "vesicula_perforada", "fuga_biliar": True}]}
        self.assertEqual(SC.vesicula_penalizacion(1, d), (0.0, 0))
        d = {"contexto": {}, "vasos_proc": {}, "eventos": [{"t": 3.0, "tipo": "vesicula_perforada"}, {"t": 3.4, "tipo": "vaso_fuga_biliar"}]}
        self.assertEqual(SC.vesicula_penalizacion(1, d), (0.0, 0))
        d = {"contexto": {}, "vasos_proc": {}, "eventos": [{"t": 3.0, "tipo": "vesicula_perforada"}, {"t": 30.0, "tipo": "vaso_fuga_biliar"}]}
        self.assertEqual(SC.vesicula_penalizacion(1, d), (5.0, 1))            # fuga independiente: cada una cuenta


@unittest.skipUnless(HAS_TI, "taichi")
class FusionGPU(unittest.TestCase):
    """1.3.68: kernel fusionado de GPU (CUDA) y subidas minimas; en CPU nada cambia (el kernel serial de siempre)."""
    def test_parametro_defecto(self):
        self.assertTrue(VS.parametros({})["fusion_gpu"]); self.assertFalse(VS.parametros({"vesicula": {"fusion_gpu": False}})["fusion_gpu"] is True)

    def test_cpu_sin_fusion_y_kin_solo_si_cambia(self):
        backend.init(["cpu"])
        from endotrainer.sim3d.tissue import Tissue3D, OPEN, CLOSED
        t = Tissue3D(cfg_colecisto({"vesicula": {"on": True}}), "test"); v = t.vesicula
        self.assertFalse(v._fus); self.assertIsNone(v.K.get("gpu1"))
        pts, rad = VS.cadena_vesicula(t.cfg); p0 = pts[-1].astype(float); now = 0.0
        for i in range(10):
            now += DT; t.step(DT, {}, now)
        ids = []
        for k in range(30):
            now += DT; t.step(DT, {"R": {"pos": p0, "jaw": OPEN if k < 3 else CLOSED, "cautery": False}}, now)
            if v._kin_up is not None and (not ids or ids[-1] != id(v._kin_up)):
                ids.append(id(v._kin_up))                          # una subida de kin = un objeto nuevo
        self.assertTrue(v.tiene_agarre("R"))
        self.assertLessEqual(len(ids), 2)                      # agarre (1) y a lo sumo un ajuste; antes: una por cuadro con agarre
        self.assertTrue(np.array_equal(v._kin_up, v.kin))


if __name__ == "__main__":
    unittest.main()
