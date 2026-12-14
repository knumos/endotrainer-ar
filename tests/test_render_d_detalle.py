"""Opcion D, F2 (render_d.detalle, alias detalle_normal; OFF por defecto): detalle de normales de la grasa en espacio de
REPOSO (textura 3D precalculada + surface gradient de Mikkelsen 2010, sin tangentes). Campo numpy, GLSL, flags,
OFF identico (shaders y bytes), ON sin tocar la fisica, anclaje al tejido, sin recursos por frame y fallback."""
import hashlib
import importlib.util
import unittest

import numpy as np

from endotrainer.sim3d import render_d as D
from endotrainer.sim3d import detalle_normal as DN

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))


class Campo(unittest.TestCase):
    def test_determinista_forma_y_rango(self):
        a, ga, ca = DN.campo(); b, gb, cb = DN.campo()
        np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(ca, cb); self.assertEqual(ga, gb)
        self.assertEqual(a.shape, (64, 64, 64, 4)); self.assertEqual(a.dtype, np.uint8); self.assertEqual(ca.dtype, np.float16)
        self.assertGreater(int(a[..., 3].max()) - int(a[..., 3].min()), 120)      # h usa el rango (lobulillos visibles)
        self.assertTrue(0.0 <= float(ca.min()) and float(ca.max()) <= 1.0)
        self.assertAlmostEqual(abs(a[..., :3].astype(float) / 127.5 - 1).max(), 1.0, delta=0.01)   # gmax normaliza

    def test_cache_por_proceso(self):
        self.assertIs(DN.campo_cacheado()[0], DN.campo_cacheado()[0])

    def test_gradiente_analitico_igual_a_diferencias(self):
        rng = np.random.default_rng(3); P = rng.random((200, 3)) * 8
        e = 1e-5
        v, g = DN._value_noise_grad(P, 8, np.random.default_rng(1))
        for k in range(3):
            d = np.zeros(3); d[k] = e
            vp, _ = DN._value_noise_grad(P + d, 8, np.random.default_rng(1)); vm, _ = DN._value_noise_grad(P - d, 8, np.random.default_rng(1))
            np.testing.assert_allclose(g[:, k], (vp - vm) / (2 * e), atol=1e-4)

    def test_tileable(self):
        P = np.random.default_rng(4).random((100, 3)) * 8
        for sh in ([8, 0, 0], [0, 8, 0], [0, 0, 8]):
            a, ga = DN._value_noise_grad(P, 8, np.random.default_rng(2))
            b, gb = DN._value_noise_grad(P + np.array(sh), 8, np.random.default_rng(2))
            np.testing.assert_allclose(a, b, atol=1e-12); np.testing.assert_allclose(ga, gb, atol=1e-12)


class GLSL(unittest.TestCase):
    def test_anclas_en_shaders_de_1329(self):
        from endotrainer.sim3d import render_gl as R
        self.assertEqual(R.FS_MESH.count(DN.A_FS_PROC), 1); self.assertEqual(R.FS_MESH.count(DN.A_FS_IN), 1)
        self.assertEqual(R.VS_MESH.count(DN.A_VS_IN), 1); self.assertEqual(R.VS_MESH.count(DN.A_VS_MAIN), 1)

    def test_inyeccion_sin_fbm_por_fragmento(self):
        from endotrainer.sim3d import render_gl as R
        fs = DN.inject_fs(R.FS_MESH, 1.5); vs = DN.inject_vs(R.VS_MESH)
        main = fs[fs.index("void main()"):]
        self.assertNotIn("fbm(", main); self.assertNotIn("noise(", main)
        self.assertEqual(main.count("texture(det_tex"), 1); self.assertEqual(main.count("texture(det_cap"), 1)
        self.assertIn("gs = g - dot(g, n) * n", main)
        self.assertIn("in vec3 rp;", vs); self.assertIn("vrp = rp;", vs)

    def test_compone_con_sangrado_y_sombra(self):
        from endotrainer.sim3d import render_gl as R, sangre_vis as SV, sombra
        vs = SV.inject_vs(DN.inject_vs(R.VS_MESH)); fs = sombra.inject(SV.inject_fs(DN.inject_fs(R.FS_MESH, 1.5)))
        for s in ("vrp = rp;", "vr = ruv;"):
            self.assertIn(s, vs)
        for s in ("det_tex", "bl_st"):
            self.assertIn(s, fs)
        if HAVE:
            ctx = R.create_context()
            try:
                ctx.program(vertex_shader=vs, fragment_shader=fs).release()
            finally:
                ctx.release()


class Flags(unittest.TestCase):
    def test_implementado_alias_y_defecto_off(self):
        self.assertIn("detalle", D.IMPLEMENTED); self.assertNotIn("detalle", D.RESERVED)
        f, av = D.render_d_cfg({}); self.assertEqual(f["detalle"], "off")
        f, av = D.render_d_cfg({"render_d": {"detalle_normal": "on"}}); self.assertEqual(f["detalle"], "on"); self.assertEqual(av, [])
        f, av = D.render_d_cfg({"render_d": {"detalle_normal": "on", "detalle": "off"}})
        self.assertEqual(f["detalle"], "off"); self.assertTrue(any("detalle_normal" in a for a in av))
        f, av = D.render_d_cfg({"render_d": {"detalle": "quiza"}}); self.assertEqual(f["detalle"], "off"); self.assertTrue(av)

    def test_auto_por_tier_y_presupuesto(self):
        f, _ = D.render_d_cfg({"render_d": {"detalle": "auto"}})
        self.assertFalse(D.resolve_effects(f, "software", "media")[0]["detalle"])
        for tier in ("integrada", "modesta", "normal"):
            self.assertTrue(D.resolve_effects(f, tier, "media")[0]["detalle"], tier)
        med = {"efectos": {"detalle": {"ms": 0.5, "ok": False}}}
        self.assertFalse(D.resolve_effects(f, "modesta", "media", med)[0]["detalle"])
        self.assertEqual(D.effect_budget_ms("detalle", "media", "modesta"), 0.15)
        f, _ = D.render_d_cfg({"render_d": {"modo": "off", "detalle": "on"}})
        self.assertFalse(D.resolve_effects(f, "normal", "media")[0]["detalle"])


def _sim(proc, rd, w=320, h=180):
    from endotrainer.sim3d import app3d
    # 1.3.64: el contexto viene ON por defecto; estas pruebas (golden / bit a bit) lo apagan explicito
    lc = {"contexto": "off", **({"sim3d_gpu": {"render_d": rd}} if rd is not None else {})}
    return app3d, app3d.Sim3D(w, h, "test", "cpu", local_cfg=lc, verbose=False, procedure=proc)


def _guion(app3d, sim, n=30):
    """2 pinzas moviendose (una cierra y tira, otra con energia a ratos): hashes del render y de positions()."""
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, sim.renderer.w, sim.renderer.h)
    t = sim.tissue; hs = []; orig = sim.renderer.render
    def spy(*a, **k):
        img = orig(*a, **k); hs.append(hashlib.sha256(img.tobytes()).hexdigest()); return img
    sim.renderer.render = spy
    for i in range(n):
        sim.frame(raw.copy(), 10.0 + i / 15, {"derecha": (150 + 2 * i, 90), "izquierda": (120, 70 + i)},
                  {"derecha": app3d.OPEN if i % 8 < 4 else app3d.CLOSED, "izquierda": app3d.CLOSED},
                  {"derecha": i % 5 == 0, "izquierda": False})
    pos = hashlib.sha256(np.ascontiguousarray(t.positions()).tobytes()).hexdigest()
    return hs, pos, [dict(e) for e in getattr(t, "events", [])]


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class RenderOffIdentico(unittest.TestCase):
    def test_off_auto_software_y_alias_igual_que_sin_config(self):
        from endotrainer.sim3d import render_gl as R
        res = {}
        for name, rd in (("none", None), ("off", {"detalle": "off"}), ("auto", {"detalle": "auto"}), ("alias", {"detalle_normal": "off"})):
            app3d, sim = _sim("pelvis", rd)
            r = sim.renderer
            if r.tier == "software" or name != "auto":
                self.assertIsNone(r.detalle); self.assertIs(r._vs_mesh_src, R.VS_MESH); self.assertNotIn("det_tex", r._fs_mesh_src)
            res[name] = _guion(app3d, sim); r.release()
        for k in ("off", "alias") + (("auto",) if res and True else ()):
            if k == "auto" and res["auto"] != res["none"]:
                continue                          # GPU real (no software): auto lo activa
            self.assertEqual(res[k], res["none"], k)


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class RenderOn(unittest.TestCase):
    def test_fisica_identica_on_off(self):
        for proc in ("pelvis", "colecistectomia", "anastomosis"):
            # secuencial: un contexto GL standalone vivo a la vez (moderngl no cambia de contexto actual por llamada)
            a3, off = _sim(proc, None); ho, po, eo = _guion(a3, off, 36); off.renderer.release()
            a3, on = _sim(proc, {"detalle": "on"}); hn, pn, en = _guion(a3, on, 36)
            self.assertEqual(po, pn, proc); self.assertEqual(eo, en, proc)
            if proc != "anastomosis":
                self.assertIsNotNone(on.renderer.detalle); self.assertNotEqual(ho[-1], hn[-1])
                self.assertEqual(on.report()["render_d"]["detalle"]["textura"], 64)
            else:                                   # procedural 0 (tubos): efecto off, shader de 1.3.29, imagen igual
                self.assertIsNone(on.renderer.detalle); self.assertEqual(ho, hn)
                self.assertIn("procedural", on.renderer.rd_motivos["detalle"])
            on.renderer.release()

    def test_compone_con_sangrado(self):
        a3, sim = _sim("pelvis", {"detalle": "on", "sangrado": "on"})
        self.assertIsNotNone(sim.renderer.detalle); self.assertIsNotNone(sim.renderer.sangrado)
        _guion(a3, sim, 6); sim.renderer.release()

    def _par_desplazado(self, rd):
        """Render del tejido (sin estructuras estaticas) y el mismo tras trasladar RIGIDAMENTE tejido y camara 5 mm:
        la geometria relativa es identica; solo cambia lo que dependa de la posicion de mundo (la grasa de 1.3.29)."""
        a3, sim = _sim("pelvis", rd, 480, 270); r = sim.renderer; t = sim.tissue
        R0, tv = sim.scope.pose(); fr = np.zeros((270, 480, 3), np.uint8); r.static = []
        x0 = np.asarray(t.positions(), np.float32).copy(); d = np.array([0.005, 0.0, 0.0], np.float32)
        t.positions = lambda: x0
        a = r.render(fr, sim.K, R0, tv, 1.0).astype(float)
        t.positions = lambda: x0 + d
        b = r.render(fr, sim.K, R0, np.ravel(tv) - R0 @ d, 1.0).astype(float)
        dep = np.frombuffer(r.dep_tex.read(), np.float32).reshape(270, 480)[::-1] < 1.0
        r.release()
        import cv2
        hp = lambda im: (im - cv2.GaussianBlur(im, (0, 0), 3)).sum(-1)
        m = cv2.erode(dep.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        ha, hb = hp(a)[m], hp(b)[m]
        return float(np.corrcoef(ha, hb)[0, 1]), int(m.sum())

    def test_anclaje_traslacion_rigida_5mm(self):
        c_on, n = self._par_desplazado({"detalle": "on"}); c_off, _ = self._par_desplazado(None)
        self.assertGreater(n, 2000)
        self.assertGreaterEqual(c_on, 0.9)           # el detalle viaja con el tejido
        self.assertLess(c_off, c_on - 0.2)           # en 1.3.29 (wp) el patron "nada": por eso existe F2

    def test_sin_recursos_por_frame(self):
        a3, sim = _sim("pelvis", {"detalle": "on"}); r = sim.renderer
        _guion(a3, sim, 8)
        n = {"b": 0, "t": 0}; ob, ot, o3 = r.ctx.buffer, r.ctx.texture, r.ctx.texture3d
        r.ctx.buffer = lambda *a, **k: (n.__setitem__("b", n["b"] + 1), ob(*a, **k))[1]
        r.ctx.texture = lambda *a, **k: (n.__setitem__("t", n["t"] + 1), ot(*a, **k))[1]
        r.ctx.texture3d = lambda *a, **k: (n.__setitem__("t", n["t"] + 1), o3(*a, **k))[1]
        try:
            topo0 = sim.tissue.topo
            for i in range(15):
                sim.frame(a3.synthetic_box_frame(sim, *sim.scope.pose(), 320, 180), 20 + i / 15, {}, {}, {})
            topo_changes = sim.tissue.topo != topo0
        finally:
            r.ctx.buffer, r.ctx.texture, r.ctx.texture3d = ob, ot, o3
        self.assertEqual(n["t"], 0)
        if not topo_changes:
            self.assertEqual(n["b"], 0)
        r.release()

    def test_sin_textura_3d_desactiva_sin_excepcion(self):
        from endotrainer.sim3d import render_gl as R
        orig = R.LapRenderer._init_detalle
        def boom(self, *a):
            raise RuntimeError("sin texturas 3D")
        R.LapRenderer._init_detalle = boom
        try:
            a3, sim = _sim("pelvis", {"detalle": "on"})
        finally:
            R.LapRenderer._init_detalle = orig
        r = sim.renderer
        self.assertIsNone(r.detalle); self.assertFalse(r.rd_act["detalle"]); self.assertIs(r._vs_mesh_src, R.VS_MESH)
        self.assertTrue(any("detalle" in a for a in r.rd_avisos))
        got = _guion(a3, sim, 5); r.release()
        a3_, ref = _sim("pelvis", None)
        self.assertEqual(got, _guion(a3_, ref, 5))                          # = 1.3.29 byte a byte
        ref.renderer.release()


if __name__ == "__main__":
    unittest.main()
