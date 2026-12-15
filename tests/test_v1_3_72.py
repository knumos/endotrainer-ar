"""v1.3.72: prueba en vivo del 15 dic 2026 (perfil_171). Acople de la traccion de la vesicula con el conducto cistico y la grasa del
Calot, aviso de tienda del coledoco, fondo semifijo y oclusion con el nucleo oscuro solo en las mordazas. Todo APAGADO en el codigo
(apagado = 1.3.71 bit a bit); solo el perfil opt-in perfil_172 (config.yaml perfil_172: on) lo enciende. Nunca se dibuja instrumento."""
import copy
import unittest

import numpy as np

from endotrainer.sim3d import acople_cistico as AC, app3d, contexto as CX, oclusion as OC, sombra as SB, vesicula as VS

try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import backend
    HAS_TI = True
except Exception:  # pragma: no cover
    HAS_TI = False

DT = 1.0 / 60.0
NUEVAS_VES = {"acople_cistico": False, "calot_arrastre": False, "tienda_coledoco": False, "fondo_semifijo": False}


def cfg_ctx(local=None):
    base = app3d.overrides_sim3d_gpu(app3d.proc_cfg("colecistectomia"), local or {})
    return CX.aplicar(base, "colecistectomia", local or {})


class Configuracion(unittest.TestCase):
    def test_codigo_apagado(self):
        for k, v in NUEVAS_VES.items():
            self.assertEqual(VS.VESICULA_DEFECTO[k], v, k); self.assertEqual(AC.DEFECTO[k], v, k)
        for k in AC.DEFECTO:
            self.assertEqual(VS.VESICULA_DEFECTO[k], AC.DEFECTO[k], k)            # una sola fuente de verdad
        self.assertFalse(OC.OCC_DEFAULTS["nucleo_solo_mordaza"])
        self.assertFalse(CX.datos()["contexto_cfg"]["perfil_172_contexto_defecto"])
        self.assertFalse(CX.datos()["contexto_cfg"]["perfil_171_contexto_defecto"])

    def test_sin_perfil_igual(self):
        a = cfg_ctx(); b = cfg_ctx({"perfil_172": "off"})
        self.assertEqual(a, b); self.assertNotIn("perfil_172_efectivo", a["contexto_cfg"])
        self.assertNotIn("perfil_171_efectivo", a["contexto_cfg"])
        for k in NUEVAS_VES:
            self.assertNotIn(k, a.get("vesicula") or {})

    def test_perfil_172_incluye_171(self):
        c = cfg_ctx({"perfil_172": "on"}); cc = c["contexto_cfg"]
        self.assertTrue(cc["perfil_172_efectivo"]); self.assertTrue(cc["perfil_171_efectivo"])
        for k in NUEVAS_VES:
            self.assertTrue(c["vesicula"][k], k)
        self.assertTrue(c["vesicula"]["suelta_exceso"])                          # de perfil_171
        self.assertEqual(c, cfg_ctx({"perfil_172": "on", "perfil_171": "on"}))
        sin171 = cfg_ctx({"perfil_172": "on", "perfil_171": "off"})                # perfil_171 explicito manda
        self.assertNotIn("perfil_171_efectivo", sin171["contexto_cfg"]); self.assertTrue(sin171["vesicula"]["acople_cistico"])

    def test_clave_explicita_manda(self):
        c = cfg_ctx({"perfil_172": "on", "sim3d_gpu": {"vesicula": {"calot_arrastre": False}}})
        self.assertFalse(c["vesicula"]["calot_arrastre"]); self.assertTrue(c["vesicula"]["acople_cistico"])

    def test_sin_contexto_golden(self):
        """Contexto apagado: contexto.aplicar no corre y el perfil no toca la configuracion (golden intacto)."""
        a = app3d.overrides_sim3d_gpu(copy.deepcopy(app3d.proc_cfg("colecistectomia")), {})
        b = app3d.overrides_sim3d_gpu(copy.deepcopy(app3d.proc_cfg("colecistectomia")), {"perfil_172": "on"})
        self.assertEqual(a, b); self.assertNotIn("acople_cistico", a.get("vesicula") or {})


class Oclusion(unittest.TestCase):
    TL = {"pos": np.array([0.05, 0.03, 0.01]), "axis": np.array([1.0, 0.0, 0.0]), "len": 0.2, "occ": True, "jaw": "ABIERTA"}

    def test_shader_off_identico(self):
        from endotrainer.sim3d import render_gl as RG
        fs = RG.FS_POST
        for aq in (False, True):
            for nu in (False, True):
                self.assertEqual(OC.post_with_occlusion(fs, aruco=aq, nucleo=nu), OC.post_with_occlusion(fs, aruco=aq, nucleo=nu, solo_mordaza=False))
        c = OC.post_with_occlusion(fs, aruco=True, nucleo=True, solo_mordaza=True)
        self.assertIn("occ_peso_nm(cc, texture(occ_n, suv).r)", c); self.assertIn("occ_peso(c)", c)

    def test_nucleo_solo_mordaza(self):
        off = OC.occ_cfg({"nucleo_oscuro": True}); on = OC.occ_cfg({"nucleo_oscuro": True, **OC.OCC_PERFIL_172})
        self.assertEqual(len(OC.nucleo_specs([self.TL], off)), 2)
        ns = OC.nucleo_specs([self.TL], on); self.assertEqual(len(ns), 1)
        self.assertAlmostEqual(ns[0][1], 2.5 * 1.8 / 1000.0)
        vs = OC.nucleo_vastago_specs([self.TL], on); occ = OC.occluder_specs([self.TL], on)
        self.assertEqual(len(vs), 1); self.assertAlmostEqual(vs[0][1], occ[1][1])           # vastago: halo ancho, el mismo del oclusor
        self.assertTrue(np.allclose(vs[0][0][1], occ[1][0][1]))

    def test_vastago_corto_con_eje_de_trocar(self):
        tl = {**self.TL, "occ_eje": False}
        c171 = OC.occ_cfg({"nucleo_oscuro": True, **OC.OCC_PERFIL_171})
        self.assertEqual(len(OC.occluder_specs([tl], c171)), 1)                               # 1.3.71: sin vastago
        c172 = OC.occ_cfg({"nucleo_oscuro": True, **OC.OCC_PERFIL_171, **OC.OCC_PERFIL_172})
        occ = OC.occluder_specs([tl], c172); self.assertEqual(len(occ), 2)
        L = float(np.linalg.norm(np.asarray(occ[1][0][1]) - tl["pos"]))
        self.assertAlmostEqual(L, c172["sin_eje_mm"] / 1000.0)                                # vastago corto (sin_eje_mm)
        self.assertEqual(len(OC.nucleo_vastago_specs([tl], c172)), 1)

    def test_mascara_sin_instrumento(self):
        self.assertIn("uniform float val", OC.FS_OCC_VAL)
        self.assertNotIn("cam", OC.FS_OCC_VAL)                                               # solo una mascara (nunca un dibujo de pinza)


@unittest.skipUnless(HAS_TI, "taichi")
class Fisica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def build(self, local):
        from endotrainer.sim3d.tissue import Tissue3D
        return Tissue3D(cfg_ctx(local), "test")

    def run_traccion(self, t, frames=120, d=(0.0107, 0.0107, 0.0)):
        v = t.vesicula
        k = np.nonzero((v.u > 0.15) & (v.u < 0.3) & ~v.cuello)[0]
        i = k[np.argmin(np.linalg.norm(v.x[k] - v.x[k].mean(0), axis=1))]; p = v.x[i].astype(float).copy()
        self.assertTrue(v.try_grasp("izquierda", p, 0.0))
        now = 0.0; d = np.asarray(d)
        for f in range(frames):
            now += DT
            t.step(DT, {"izquierda": {"pos": p + d * min(1.0, f / 90), "jaw": "CERRADA", "cautery": False, "role": "grasper", "cierre": 1.0}}, now)
        return t

    def test_off_bit_identico(self):
        a = self.run_traccion(self.build({"perfil_171": "on"}), 40)
        b = self.run_traccion(self.build({"perfil_171": "on", "sim3d_gpu": {"vesicula": dict(NUEVAS_VES)}}), 40)
        self.assertIsNone(a.acople); self.assertIsNone(b.acople)
        self.assertTrue(np.array_equal(a.positions(), b.positions())); self.assertTrue(np.array_equal(a.vesicula.x, b.vesicula.x))
        ja = next(j for j, i in enumerate(a.vasos_proc.idx) if a.scene.structures[i]["name"].startswith(AC.PREFIJO_CISTICO))
        self.assertTrue(np.array_equal(a.vasos_proc.curvas[ja].x, b.vasos_proc.curvas[ja].x))
        self.assertNotIn("acople_172", a.report())

    def test_acople_cistico(self):
        t = self.run_traccion(self.build({"perfil_172": "on"}), 60)
        A = t.acople; self.assertIsNotNone(A)
        c = t.vasos_proc.curvas[A.j]; v = t.vesicula
        otro = 0 if A.k == c.n - 1 else c.n - 1
        self.assertTrue(np.allclose(c.x[otro], A.x_rest[otro]))                              # el extremo del coledoco sigue fijo
        dn = v.x[v.cuello].mean(0) - A.c0
        self.assertGreater(float(np.linalg.norm(dn)), 5e-4)
        self.assertTrue(np.allclose(c.anchor[A.k], A.pin0 + dn, atol=2e-3))                 # el cistico sigue al cuello (cuadro anterior)
        self.assertTrue(np.array_equal(t.scene.structures[A.i_struct]["pts"], A._pts_ult))   # distancias con el cistico vivo
        rep = t.report()["acople_172"]; self.assertGreater(rep["cistico_desp_max_mm"], 0.5)
        self.assertGreater(rep["calot_vertices"], 0)

    def test_correa_cuello(self):
        t = self.build({"perfil_172": "on"}); v = t.vesicula; c = np.nonzero(v.cuello)[0]
        v.x = v.x.copy(); v.x[c[0]] = v.x0[c[0]] + np.array([0.003, 0.0, 0.0], np.float32)
        v.x[c[1]] = v.x0[c[1]] + np.array([0.0, 0.02, 0.0], np.float32)
        v._correa_cuello()
        self.assertTrue(np.allclose(v.npos[c[0]], v.x[c[0]], atol=1e-7))                       # dentro de la correa: sin correccion
        self.assertAlmostEqual(float(np.linalg.norm(v.npos[c[1]] - v.x0[c[1]])), 0.007, places=5)
        self.assertEqual(v._a_n(), 300.0)
        t0 = self.build({"perfil_171": "on"}); self.assertEqual(t0.vesicula._a_n(), float(t0.vesicula.p["cuello_alpha"]))

    def test_fondo_semifijo(self):
        t = self.build({"perfil_172": "on"}); v = t.vesicula; self.assertIsNotNone(v.fondo)
        g = {"idx": v.fondo[:3], "off": np.zeros((3, 3), np.float32)}
        base = v.x0[g["idx"]].mean(0)
        v._fondo_semifijo(g, base + np.array([0.01, -0.05, 0.0]))                               # 50 mm a craneal, 10 mm lateral
        self.assertAlmostEqual(float(-v.fondo_off[1]), 0.020, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(v.fondo_off[[0, 2]])), 0.003, places=5)
        v._fondo_semifijo(g, base + np.array([0.0, 0.03, 0.0]))                                 # a caudal: no
        self.assertAlmostEqual(float(v.fondo_off[1]), 0.0, places=6)
        self.assertTrue(np.allclose(v.tgt[v.fondo], v.x0[v.fondo] + v.fondo_off))

    def test_calot_acotado(self):
        t = self.build({"perfil_172": "on"}); A = t.acople; C = A.calot; c = t.vasos_proc.curvas[A.j]
        c.x = c.x + np.array([0.05, 0.0, 0.0]); A._calot(c)
        xh = t.solver.xh.to_numpy().astype(float); d = xh - C["xh0"]
        n = np.linalg.norm(d, axis=1)
        self.assertLessEqual(float(n.max()), A.p["calot_max_mm"] * 1e-3 + 1e-6); self.assertGreater(float(n.max()), 1e-3)
        fuera = np.ones(len(xh), bool); fuera[C["idx"]] = False
        self.assertEqual(float(n[fuera].max()), 0.0)

    def test_tienda_coledoco(self):
        t = self.build({"perfil_172": "on"}); A = t.acople
        if t.p1 is None or not t.p1.fl.get("alerta_traccion"):
            self.skipTest("sin alerta_traccion")
        c = t.vasos_proc.curvas[A.j]; c.x = c.x.copy(); c.x[A.k] = c.x[A.k] + (c.x[A.k] - c.x[0 if A.k else -1]) * 0.6
        now = 1.0
        for _ in range(40):
            now += DT; A.update(now, DT)
        self.assertEqual(A.n_tienda, 1); self.assertIn("traccion_tienda_coledoco", [e["tipo"] for e in t.events])


class RenderNucleo(unittest.TestCase):
    """GL: con nucleo_solo_mordaza el vastago oscuro real se ve al menos igual que con el nucleo estrecho de 1.3.71 (y el render no falla)."""

    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
            from endotrainer.sim3d.ar import pixel_ray
            cls.sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="hemicolectomia_izq")
        except Exception as e:  # pragma: no cover
            raise unittest.SkipTest(f"sin GL: {e}")
        R, t = cls.sim.scope.pose()
        for i in range(2):
            cls.sim.frame(app3d.synthetic_box_frame(cls.sim, R, t, 320, 180), i / 30)
        o, d = pixel_ray((160, 95), cls.sim.K, R, t)
        cls.surf = np.asarray(cls.sim.tissue.surface_point(o, d), float); cls.eye = np.asarray(o, float)

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def diff(self, extra):
        import cv2
        sim = self.sim; R, t = sim.scope.pose(); r = sim.renderer
        ax = self.eye - self.surf; ax = ax / np.linalg.norm(ax) + np.array([0.9, 0.2, 0.0])
        tl = {"pos": self.surf.copy(), "axis": ax, "len": 0.12, "jaw": "CERRADA", "cautery": False, "occ": True, "occ_eje": True}
        raw = app3d.synthetic_box_frame(sim, R, t, 320, 180); a_ = ax / np.linalg.norm(ax)
        pts = np.array([tl["pos"] + a_ * 0.015, tl["pos"] + a_ * 0.06])
        px, _ = cv2.projectPoints(pts, cv2.Rodrigues(np.asarray(R, float))[0], np.asarray(t, float), sim.K, None)
        a, b = [tuple(int(round(v)) for v in p.ravel()) for p in px]
        m = np.zeros(raw.shape[:2], np.uint8); cv2.line(m, a, b, 255, 3)
        cv2.line(raw, a, b, (55, 55, 60), 6)                              # vastago real oscuro (sin saturacion)
        r._release_occ(); r.occ_cfg = OC.occ_cfg({"nucleo_oscuro": True, **OC.OCC_PERFIL_171, "region_sin_contexto": False, **extra})
        out = r.render(raw, sim.K, R, t, 1.0, [tl], 0.97)
        sel = m > 0
        return float(np.abs(out[sel].astype(float) - raw[sel].astype(float)).mean())

    def test_vastago_visible(self):
        d171 = self.diff({}); d172 = self.diff(OC.OCC_PERFIL_172)
        self.assertLess(d172, 0.5 * d171)                                 # 1.3.71 tapaba el vastago (27,7 vs 1,3 en la prueba)
        self.sim.renderer._release_occ(); self.sim.renderer.occ_cfg = OC.occ_cfg(None)


class Protegidas(unittest.TestCase):
    def test_constantes(self):
        import inspect
        from endotrainer.sim3d import xpbd
        src = inspect.getsource(xpbd._propagar)
        self.assertIn("np.minimum.at(new, Ta.ravel(), np.repeat(m, 4))", src); self.assertIn("new = new[new]", src)
        self.assertEqual(SB.SOMBRA_DEFAULT["intensidad"], 0.45)
        app = open(app3d.__file__, encoding="utf-8").read(); self.assertIn("dt = 1.0 / 60.0", app)


class Version(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.72")


if __name__ == "__main__":
    unittest.main()
