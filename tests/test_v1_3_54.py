"""1.3.54: shader realista de tejido humedo (look tipo LAP Mentor) en la colecistectomia.
Activacion por defecto en colecistectomia, desactivacion por config (imagen identica a 1.3.53), compilacion GLSL limpia (anclas
de los demas inyectores intactas), diferenciacion visual real entre materiales (grasa / vesicula / duodeno / conductos /
arterias / vena), render sin NaN ni artefactos, tecla w (real_on) y coste por frame acotado."""
import json
import os
import time
import unittest

import numpy as np

from endotrainer.sim3d import render_gl, shader_realista as SR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    import moderngl  # noqa: F401
    import taichi  # noqa: F401
    from endotrainer.sim3d import app3d, backend
    backend.init(["cpu"], verbose=False)
    HAVE = True
except ImportError:
    HAVE = False

W_, H_ = 480, 270


class Resolver(unittest.TestCase):
    def test_auto_por_procedimiento(self):
        self.assertTrue(SR.resolver({"render": {}}, {}, "colecistectomia"))
        self.assertFalse(SR.resolver({"render": {}}, {}, "pelvis"))
        self.assertFalse(SR.resolver({"render": {}}, None, "anastomosis"))

    def test_config_manda(self):
        self.assertFalse(SR.resolver({"render": {}}, {"render": {"shader_realista": False}}, "colecistectomia"))
        self.assertFalse(SR.resolver({"render": {}}, {"render": {"shader_realista": "off"}}, "colecistectomia"))
        self.assertTrue(SR.resolver({"render": {}}, {"render": {"shader_realista": True}}, "pelvis"))
        self.assertTrue(SR.resolver({"render": {}}, {"render": {"shader_realista": "auto"}}, "colecistectomia"))
        self.assertTrue(SR.resolver({"render": {"shader_realista": True}}, {}, "vats"))      # JSON del procedimiento

    def test_materiales_distintos(self):
        ids = [SR.MAT[k] for k in ("higado", "vesicula", "grasa", "biliar", "arteria", "vena", "intestino")]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(SR.MAT["nogo"], SR.MAT["higado"])           # placa cistica / lecho hepatico = higado


class Inyeccion(unittest.TestCase):
    def test_constantes_sin_tocar_y_anclas(self):
        from endotrainer.sim3d import detalle_normal as DN, sangre_vis as SV, ao_vol as AV, sombra_mapa as SM, sombra
        fs = SR.inject_fs(render_gl.FS_MESH); vs = SR.inject_vs(render_gl.VS_MESH)
        self.assertNotIn("real_on", render_gl.FS_MESH)                 # las constantes de 1.3.29 no cambian
        for a in (DN.A_FS_IN, DN.A_FS_PROC, SV.A_FS_BASE, SV.A_FS_ROUGH, SV.A_FS_SPEC, AV.A_FS_AMB, SM.A_FS_OUT, "void main(){"):
            self.assertEqual(fs.count(a), 1, a)
        for a in (DN.A_VS_IN, DN.A_VS_MAIN):
            self.assertEqual(vs.count(a), 1, a)
        # se compone con los demas inyectores (texto)
        DN.inject_fs(fs, 1.0); SV.inject_fs(fs); AV.inject_fs(fs); SM.inject_fs(sombra.inject(fs)); DN.inject_vs(vs); SV.inject_vs(vs)
        post = SR.inject_post(render_gl.FS_POST)
        from endotrainer.sim3d.oclusion import post_with_occlusion
        render_gl.fs_post_screen(post_with_occlusion(post))
        self.assertIn("aces(", post); self.assertIn("uniform float real_on;", post)

    def test_constantes_protegidas(self):
        from endotrainer.sim3d import sombra
        self.assertEqual(sombra.SOMBRA_DEFAULT["intensidad"], 0.45)
        cfg = open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read()
        self.assertIn("pinza_virtual: false", cfg); self.assertIn("shader_realista: auto", cfg)


@unittest.skipUnless(HAVE, "taichi/moderngl no instalados")
class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sims = {}
        for nombre, lc in (("on", {"contexto": "off"}), ("off", {"contexto": "off", "render": {"shader_realista": False}})):   # 1.3.64: contexto ON por defecto
            try:
                sim = app3d.Sim3D(W_, H_, "test", "cpu", local_cfg=lc, verbose=False, procedure="colecistectomia")
            except Exception as e:  # noqa
                raise unittest.SkipTest(f"sin contexto OpenGL/taichi: {e!r}")
            sim.renderer.rc = dict(sim.renderer.rc, fisheye_k=0.0, dof_strength=0.0)   # para muestrear pixeles proyectados
            cls.sims[nombre] = sim
        sim = cls.sims["on"]
        cls.R0, cls.t0 = sim.scope.pose()
        cls.raw = app3d.synthetic_box_frame(sim, cls.R0, cls.t0, W_, H_)

    @classmethod
    def tearDownClass(cls):
        for s in cls.sims.values():
            s.renderer.release()

    def _img(self, sim, opacity=0.96, n=1):
        with sim.renderer.ctx:                                          # dos contextos standalone vivos: hacer actual el suyo
            for i in range(n):
                img = sim.renderer.render(self.raw, sim.K, self.R0, self.t0, 1.0 + i / 60, [], opacity)
        return img

    def _pix(self, img, sim, s):
        eye = -self.R0.T @ np.ravel(self.t0)
        p = np.asarray(s["pts"], float); c = p[len(p) // 2] if len(p) % 2 else (p[len(p) // 2 - 1] + p[len(p) // 2]) / 2
        q = c + s["radius"] * (eye - c) / np.linalg.norm(eye - c)
        x = sim.K @ (self.R0 @ q + np.ravel(self.t0)); u, v = int(x[0] / x[2]), int(x[1] / x[2])
        b, g, r = np.median(img[v - 1:v + 2, u - 1:u + 2].reshape(-1, 3), axis=0)
        return float(r), float(g), float(b)

    def _st(self, sim, prefijo):
        return next(s for s in sim.tissue.scene.structures if s["name"].startswith(prefijo))

    def test_activo_por_defecto_y_desactivable(self):
        on, off = self.sims["on"].renderer, self.sims["off"].renderer
        self.assertTrue(on.realista); self.assertTrue(on.real_on); self.assertFalse(off.realista)
        for u in ("real_on", "mid", "segA", "nseg"):
            self.assertIn(u, on.p_mesh, u)
        self.assertIn("real_on", on.p_post)
        self.assertNotIn("real_on", off._fs_mesh_src); self.assertNotIn("real_on", off._fs_post())
        self.assertEqual(off._vs_mesh_src, render_gl.VS_MESH)
        self.assertFalse(any("shader_realista" in a for a in on.rd_avisos))     # compilo sin caer al fallback

    def test_compilacion_limpia(self):
        import moderngl
        ctx = self.sims["on"].renderer.ctx
        from endotrainer.sim3d.sombra import inject
        with ctx:
            p = ctx.program(vertex_shader=SR.inject_vs(render_gl.VS_MESH), fragment_shader=inject(SR.inject_fs(render_gl.FS_MESH)))
            q = ctx.program(vertex_shader=render_gl.VS_POST, fragment_shader=SR.inject_post(render_gl.FS_POST))
            self.assertIsInstance(p, moderngl.Program); p.release(); q.release()

    def test_salto_visual_y_sin_nan(self):
        a = self._img(self.sims["on"], n=2); b = self._img(self.sims["off"], n=2)
        self.assertEqual(a.shape, (H_, W_, 3))
        d = np.abs(a.astype(int) - b.astype(int)).mean()
        self.assertGreater(d, 6.0)                                      # salto evidente, no sutil
        with self.sims["on"].renderer.ctx:
            col = np.frombuffer(self.sims["on"].renderer.col_tex.read(), np.float16)
        self.assertTrue(np.isfinite(col).all())                         # sin NaN/Inf en el buffer HDR
        self.assertLess((a.reshape(-1, 3).min(axis=1) >= 250).mean(), 0.01)      # sin brillos quemados en blanco

    def test_materiales_diferenciados(self):
        sim = self.sims["on"]; img = self._img(sim)
        r, g, b = self._pix(img, sim, self._st(sim, "Vesícula: cuerpo"))
        self.assertTrue(g > r and g > b, ("vesicula", r, g, b))         # verde oliva
        r, g, b = self._pix(img, sim, self._st(sim, "Duodeno"))
        self.assertTrue(r > g > b and b > 0.55 * r, ("duodeno", r, g, b))   # rosa salmon
        W, H = sim.tissue.cfg["field_m"]
        x = sim.K @ (self.R0 @ np.array([W * 0.5, H * 0.3, 0.012]) + np.ravel(self.t0)); u, v = int(x[0] / x[2]), int(x[1] / x[2])
        b, g, r = np.median(img[v - 2:v + 3, u - 2:u + 3].reshape(-1, 3), axis=0)
        self.assertTrue(r > g > b and b < 0.5 * r, ("grasa", r, g, b))      # amarillo-dorado
        img0 = self._img(sim, opacity=0.0)                               # grasa transparente: conductos y vasos a la vista
        r, g, b = self._pix(img0, sim, self._st(sim, "A. cística"))
        self.assertTrue(r > 1.8 * g and r > 1.8 * b, ("arteria", r, g, b))  # rojo arterial
        r, g, b = self._pix(img0, sim, self._st(sim, "Conducto cístico"))
        self.assertTrue(g > r and g > 1.3 * b, ("conducto", r, g, b))      # verde-amarillento biliar
        r, g, b = self._pix(img0, sim, self._st(sim, "Vena porta"))
        self.assertTrue(b > g and r > g, ("vena", r, g, b))                # azul-violaceo

    def test_tecla_w_vuelve_al_aspecto_clasico(self):
        on = self.sims["on"]
        try:
            self.assertFalse(on.renderer.set_realista(False))
            a = self._img(on, n=2); b = self._img(self.sims["off"], n=2)
            self.assertLessEqual(int(np.abs(a.astype(int) - b.astype(int)).max()), 2)
        finally:
            self.assertTrue(on.renderer.set_realista(True))
        self.assertFalse(self.sims["off"].renderer.set_realista(True))   # sin compilar no se puede encender en vivo

    def test_coste_por_frame(self):
        def ms(sim):
            self._img(sim)
            with sim.renderer.ctx:
                t = time.perf_counter()
                for i in range(4):
                    sim.renderer.render(self.raw, sim.K, self.R0, self.t0, 2.0 + i / 60, [], 0.96)
                return (time.perf_counter() - t) / 4 * 1000
        m_on, m_off = ms(self.sims["on"]), ms(self.sims["off"])
        # en llvmpipe (CPU) todo el shading es por software; en una GPU dedicada el extra es una fraccion de ms
        self.assertLess(m_on, m_off * 4.0 + 20.0, (m_on, m_off))


@unittest.skipUnless(HAVE, "taichi/moderngl no instalados")
class OtrosProcedimientos(unittest.TestCase):
    def test_pelvis_sin_cambios(self):
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="pelvis")
        try:
            self.assertFalse(sim.renderer.realista); self.assertEqual(sim.renderer._fs_post(), render_gl.FS_POST)
        finally:
            sim.renderer.release()


class VersionYDocs(unittest.TestCase):
    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.73")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.73")
        for rel in ("README.md", "FEATURES.md"):
            txt = open(os.path.join(ROOT, rel), encoding="utf-8").read()
            self.assertIn("1.3.54", txt, rel); self.assertIn("shader_realista", txt, rel)


if __name__ == "__main__":
    unittest.main()
