"""Opcion D, F4 (render_d.sombra_mapa, OFF por defecto): shadow map ortografico cenital. Matriz de la luz, referencia
CPU, GLSL, flags y modo, OFF identico (shaders y bytes = 1.3.29), fisica identica ON, contraste tras el post en el rango
de Mishra 2004 [0,22; 0,42], la sombra sigue a la punta, sin recursos por frame y fallback. La sombra analitica
(sombra.intensidad 0,45) no cambia."""
import hashlib
import importlib.util
import unittest

import numpy as np

from endotrainer.sim3d import render_d as D
from endotrainer.sim3d import sombra_mapa as SM

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))


class FakeTissue:
    def __init__(self, field=True):
        self.cfg = {"field_m": [0.1, 0.07]} if field else {}
        X = np.array([[0.01, 0.02, 0.0], [0.09, 0.06, 0.01]], float)
        S = [{"name": "A", "kind": "arteria", "radius": 0.004, "pts": [[0.02, 0.035, 0.012], [0.08, 0.035, 0.012]]}]
        self.scene = type("S", (), {"X": X, "structures": S})()


class Matematica(unittest.TestCase):
    def test_caja_y_matriz(self):
        c = SM.caja_luz(FakeTissue())
        self.assertEqual(c[:4], (0.0, 0.0, 0.1, 0.07)); self.assertAlmostEqual(c[4], -0.01); self.assertAlmostEqual(c[5], 0.016 + 0.06)
        M = SM.light_vp(c)
        np.testing.assert_allclose(M @ [0, 0, c[5], 1], [-1, -1, -1, 1], atol=1e-12)        # arriba = cerca de la luz
        np.testing.assert_allclose(M @ [0.1, 0.07, c[4], 1], [1, 1, 1, 1], atol=1e-12)
        c2 = SM.caja_luz(FakeTissue(False))                                                  # sin field_m: AABB + 5 mm
        np.testing.assert_allclose(c2[:4], [0.005, 0.015, 0.09, 0.05], atol=1e-12)
        self.assertEqual((SM.resolucion("media"), SM.resolucion("alta"), SM.resolucion("ultra"), SM.resolucion("test")),
                         (512, 1024, 2048, 512))

    def test_referencia_cpu(self):
        c = SM.caja_luz(FakeTissue()); M = SM.light_vp(c); r = 64
        dep = np.ones((r, r)); zt = c[5]; D_ = zt - c[4]
        z_bloq = 0.02; dep[30:34, 30:34] = (zt - z_bloq) / D_                  # bloqueador a 2 cm en el centro
        texel = 0.1 / r; n = [0, 0, 1.0]
        self.assertEqual(SM.visible_cpu(dep, M, [0.05, 0.035, 0.005], n, texel), 0.0)    # debajo: sombra
        self.assertEqual(SM.visible_cpu(dep, M, [0.02, 0.035, 0.005], n, texel), 1.0)    # al lado: luz
        self.assertEqual(SM.visible_cpu(dep, M, [0.05, 0.035, 0.03], n, texel), 1.0)     # encima: luz
        self.assertEqual(SM.visible_cpu(dep, M, [0.5, 0.035, 0.0], n, texel), 1.0)       # fuera de la caja: luz

    def test_constantes_mishra(self):
        lo, hi = SM.SOMBRA_MAPA["rango_mishra"]
        self.assertEqual((lo, hi), (0.22, 0.42)); self.assertTrue(lo <= SM.SOMBRA_MAPA["contraste_objetivo"] <= hi)
        self.assertLess(SM.SOMBRA_MAPA["k"], hi)


class GLSL(unittest.TestCase):
    def test_anclas_e_inyeccion(self):
        from endotrainer.sim3d import render_gl as R, sombra
        self.assertEqual(R.FS_MESH.count(SM.A_FS_MAIN), 1); self.assertEqual(R.FS_MESH.count(SM.A_FS_OUT), 1)
        fs = SM.inject_fs(R.FS_MESH)
        self.assertIn("sampler2DShadow smTex", fs); self.assertIn("smapa_vis(wp, ng)", fs)
        fs2 = sombra.inject(fs)
        self.assertEqual(fs2.count(SM.A_SOMBRA_RET), 1)
        fs3 = SM.quitar_oscuro_analitico(fs2)
        self.assertNotIn(SM.A_SOMBRA_RET, fs3); self.assertIn("return c + tint;", fs3)

    def test_intensidad_analitica_sin_cambios(self):
        from endotrainer.sim3d import sombra
        import inspect
        self.assertIn("0.45", inspect.getsource(sombra))
        self.assertNotIn("sombra_mapa", inspect.getsource(sombra))

    def test_compone_con_f1_f2_f3a_y_sombra(self):
        from endotrainer.sim3d import render_gl as R, sangre_vis as SV, detalle_normal as DN, ao_vol as AV, sombra
        vs = SV.inject_vs(DN.inject_vs(R.VS_MESH))
        fs = SM.quitar_oscuro_analitico(sombra.inject(SM.inject_fs(AV.inject_fs(SV.inject_fs(DN.inject_fs(R.FS_MESH, 1.5))))))
        for k in ("ao_f(", "det_tex", "bl_st", "sombra(", "smapa_vis("):
            self.assertIn(k, fs)
        if HAVE:
            ctx = R.create_context()
            try:
                ctx.program(vertex_shader=vs, fragment_shader=fs).release()
                ctx.program(vertex_shader=SM.VS_SM, fragment_shader=SM.FS_SM).release()
            finally:
                ctx.release()


class Flags(unittest.TestCase):
    def test_implementado_defecto_off_y_modo(self):
        self.assertIn("sombra_mapa", D.IMPLEMENTED); self.assertNotIn("sombra_mapa", D.RESERVED)
        f, _ = D.render_d_cfg({}); self.assertEqual(f["sombra_mapa"], "off"); self.assertEqual(f["sombra_mapa_modo"], "mapa")
        f, av = D.render_d_cfg({"render_d": {"sombra_mapa_modo": "ambas"}}); self.assertEqual(f["sombra_mapa_modo"], "ambas")
        f, av = D.render_d_cfg({"render_d": {"sombra_mapa_modo": "x"}}); self.assertEqual(f["sombra_mapa_modo"], "mapa"); self.assertTrue(av)
        self.assertEqual(D.PASES[0], "sombra_mapa"); self.assertIn("gl_sombra_mapa", D.D_COSTE)

    def test_auto_matriz_y_presupuesto(self):
        f, _ = D.render_d_cfg({"render_d": {"sombra_mapa": "auto"}})
        act = lambda tier, p: D.resolve_effects(f, tier, p)[0]["sombra_mapa"]
        self.assertFalse(act("software", "media")); self.assertFalse(act("integrada", "media"))
        self.assertFalse(act("modesta", "baja")); self.assertTrue(act("modesta", "media")); self.assertTrue(act("normal", "alta"))
        self.assertEqual(D.effect_budget_ms("sombra_mapa", "media", "modesta"), 0.30)


def _sim(proc, rd, w=320, h=180):
    from endotrainer.sim3d import app3d
    # 1.3.64: el contexto viene ON por defecto; estas pruebas (golden / bit a bit) lo apagan explicito
    lc = {"contexto": "off", **({"sim3d_gpu": {"render_d": rd}} if rd is not None else {})}
    return app3d, app3d.Sim3D(w, h, "test", "cpu", local_cfg=lc, verbose=False, procedure=proc)


def _guion(app3d, sim, n=30):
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


def _contraste(proc, h_mm=5.0, dx=0.0, W=640, H=360):
    """Contraste tras el post bajo la punta: 1 - Y(con el instrumento en el pase de sombra) / Y(sin el), mismo frame."""
    import cv2
    from endotrainer.sim3d import app3d
    sim = app3d.Sim3D(W, H, "test", "cpu", local_cfg={"contexto": "off", "sim3d_gpu": {"render_d": {"sombra_mapa": "on"}}}, verbose=False, procedure=proc)
    R, tv = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R, tv, W, H)
    P = np.asarray(sim.tissue.positions()); fm = sim.tissue.cfg.get("field_m")
    c = (np.array([fm[0] * 0.5, fm[1] * 0.5]) if fm is not None else P[:, :2].mean(0)) + [dx, 0.0]
    near = np.argsort(np.linalg.norm(P[:, :2] - c, axis=1))[:12]      # superficie bajo la punta
    pos = np.array([c[0], c[1], float(P[near, 2].max()) + h_mm / 1000.0])
    ax, L = sim._tool_geom("derecha", pos, R, tv)
    tools = [{"pos": pos, "axis": ax, "len": L, "jaw": app3d.OPEN, "cautery": False}]
    r = sim.renderer
    try:
        a = r.render(raw.copy(), sim.K, R, tv, 1.0, tools, sim.opacity).copy()
        orig = r._pase_sombra
        r._pase_sombra = lambda F, tm, ex: orig(F, [], ex)
        b = r.render(raw.copy(), sim.K, R, tv, 1.0, tools, sim.opacity).copy()
    finally:
        r.release()
    ya = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(float); yb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(float)
    con = 1.0 - ya / np.maximum(yb, 1.0); m = (con > 0.05) & (yb > 20)
    return con, m


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class RenderOffIdentico(unittest.TestCase):
    def test_off_y_auto_software_igual_que_sin_config(self):
        from endotrainer.sim3d import render_gl as R
        res = {}
        for name, rd in (("none", None), ("off", {"sombra_mapa": "off"}), ("off_ambas", {"sombra_mapa": "off", "sombra_mapa_modo": "ambas"}),
                         ("auto", {"sombra_mapa": "auto"})):
            app3d, sim = _sim("pelvis", rd); r = sim.renderer
            if name != "auto" or r.tier in ("software", "integrada"):
                self.assertIsNone(r.smap); self.assertIs(r._vs_mesh_src, R.VS_MESH); self.assertNotIn("smapa_vis", r._fs_mesh_src)
                self.assertFalse(hasattr(r, "sm_fbo"))
            res[name] = _guion(app3d, sim); r.release()          # un contexto GL vivo a la vez
        self.assertEqual(res["off"], res["none"]); self.assertEqual(res["off_ambas"], res["none"])
        if res["auto"] != res["none"]:
            self.skipTest("GPU real: auto activa sombra_mapa")


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class RenderOn(unittest.TestCase):
    def test_fisica_identica_on_off(self):
        for proc in ("pelvis", "colecistectomia", "anastomosis"):
            a3, off = _sim(proc, None); ho, po, eo = _guion(a3, off, 36); off.renderer.release()
            a3, on = _sim(proc, {"sombra_mapa": "on"}); hn, pn, en = _guion(a3, on, 36)
            self.assertEqual(po, pn, proc); self.assertEqual(eo, en, proc)
            st = on.report()["render_d"]["sombra_mapa"]
            self.assertEqual(st["resolucion"], 512); self.assertEqual(st["modo"], "mapa")
            self.assertNotEqual(ho[-1], hn[-1], proc)
            on.renderer.release()

    def test_modo_mapa_quita_oscuro_analitico_y_ambas_lo_deja(self):
        for modo, quitado in (("mapa", True), ("ambas", False)):
            a3, sim = _sim("pelvis", {"sombra_mapa": "on", "sombra_mapa_modo": modo}); r = sim.renderer
            self.assertIn("smapa_vis(", r._fs_mesh_src)
            self.assertEqual(SM.A_SOMBRA_RET not in r._fs_mesh_src, quitado, modo)
            r.release()

    @unittest.skip("1.3.56: pinza virtual eliminada; ya no hay malla de instrumento que proyecte sombra (el mapa sigue para hilo/aguja y estructuras)")
    def test_contraste_bajo_la_punta_en_rango_mishra(self):
        lo, hi = SM.SOMBRA_MAPA["rango_mishra"]
        for proc in ("pelvis", "anastomosis"):
            con, m = _contraste(proc, 5.0)
            self.assertGreater(int(m.sum()), 100, proc)
            umbra = float(np.percentile(con[m], 90))           # nucleo de la sombra (la penumbra del PCF baja la mediana)
            self.assertTrue(lo <= umbra <= hi, (proc, umbra))
            self.assertLess(float(con[m].max()), 0.5, proc)   # nunca cerca del 65 % que Mishra desaconseja

    @unittest.skip("1.3.56: pinza virtual eliminada; ya no hay malla de instrumento que proyecte sombra (el mapa sigue para hilo/aguja y estructuras)")
    def test_la_sombra_sigue_a_la_punta(self):
        con0, m0 = _contraste("pelvis", 5.0, 0.0); con1, m1 = _contraste("pelvis", 5.0, 0.01)
        c0 = np.argwhere(m0).mean(0); c1 = np.argwhere(m1).mean(0)
        self.assertGreater(float(np.linalg.norm(c1 - c0)), 10.0)          # 1 cm -> decenas de pixeles a 640x360

    def test_sin_recursos_por_frame(self):
        a3, sim = _sim("pelvis", {"sombra_mapa": "on"}); r = sim.renderer
        _guion(a3, sim, 8)
        n = {"b": 0, "t": 0, "v": 0}; ob, ot, od, ov = r.ctx.buffer, r.ctx.texture, r.ctx.depth_texture, r.ctx.vertex_array
        r.ctx.buffer = lambda *a, **k: (n.__setitem__("b", n["b"] + 1), ob(*a, **k))[1]
        r.ctx.texture = lambda *a, **k: (n.__setitem__("t", n["t"] + 1), ot(*a, **k))[1]
        r.ctx.depth_texture = lambda *a, **k: (n.__setitem__("t", n["t"] + 1), od(*a, **k))[1]
        r.ctx.vertex_array = lambda *a, **k: (n.__setitem__("v", n["v"] + 1), ov(*a, **k))[1]
        try:
            topo0 = sim.tissue.topo
            for i in range(15):
                sim.frame(a3.synthetic_box_frame(sim, *sim.scope.pose(), 320, 180), 20 + i / 15, {}, {}, {})
            topo_changes = sim.tissue.topo != topo0
        finally:
            r.ctx.buffer, r.ctx.texture, r.ctx.depth_texture, r.ctx.vertex_array = ob, ot, od, ov
        self.assertEqual(n["t"], 0)
        if not topo_changes:
            self.assertEqual(n["b"], 0); self.assertEqual(n["v"], 0)
        r.release()

    def test_compone_con_f1_f2_f3a(self):
        a3, sim = _sim("pelvis", {"sombra_mapa": "on", "ao": "on", "detalle": "on", "sangrado": "on"}); r = sim.renderer
        for k in ("smap", "ao", "detalle", "sangrado"):
            self.assertIsNotNone(getattr(r, k), k)
        _guion(a3, sim, 6); r.release()

    def test_fallo_de_init_desactiva_sin_excepcion(self):
        from endotrainer.sim3d import render_gl as R
        orig = R.LapRenderer._init_smap
        def boom(self, *a):
            raise RuntimeError("sin FBO de profundidad")
        R.LapRenderer._init_smap = boom
        try:
            a3, sim = _sim("pelvis", {"sombra_mapa": "on"})
        finally:
            R.LapRenderer._init_smap = orig
        r = sim.renderer
        self.assertIsNone(r.smap); self.assertFalse(r.rd_act["sombra_mapa"]); self.assertNotIn("smapa_vis", r._fs_mesh_src)
        self.assertTrue(any("sombra_mapa" in a for a in r.rd_avisos))
        h1 = _guion(a3, sim, 5); r.release()
        a3_, ref = _sim("pelvis", None); h0 = _guion(a3_, ref, 5); ref.renderer.release()
        self.assertEqual(h1, h0)                                            # = 1.3.29 byte a byte (analitica 0,45 intacta)


if __name__ == "__main__":
    unittest.main()
