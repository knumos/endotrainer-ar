"""Opcion D, F3a (render_d.ao, OFF por defecto): AO APROXIMADA = volumen 3D horneado de las estructuras estaticas +
capsulas analiticas de los instrumentos. Horneado numpy, capsulas, GLSL, flags, OFF identico, ON sin tocar la fisica,
oscurece sin tocar el fondo, sin recursos por frame y fallback."""
import hashlib
import importlib.util
import time
import unittest

import numpy as np

from endotrainer.sim3d import render_d as D
from endotrainer.sim3d import ao_vol as AV

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))


class FakeTissue:
    """Losa 100 x 70 mm a z = 0..10 mm con un tubo horizontal (r 4 mm) a z = 10 mm, de x 10 a 90 mm en y = 35 mm."""
    def __init__(self, tubos=True):
        self.cfg = {"field_m": [0.1, 0.07]}
        X = np.array([[0, 0, 0], [0.1, 0.07, 0.01]], float)
        S = [{"name": "A", "kind": "arteria", "radius": 0.004, "pts": [[0.01, 0.035, 0.01], [0.05, 0.035, 0.01], [0.09, 0.035, 0.01]]}] if tubos else []
        self.scene = type("S", (), {"X": X, "structures": S})()


def _muestra(hv, p):
    vol, vmin, vsize = hv; nz, ny, nx = vol.shape
    i = np.clip(((np.asarray(p) - vmin) / vsize * [nx, ny, nz]).astype(int), 0, [nx - 1, ny - 1, nz - 1])
    return vol[i[2], i[1], i[0]] / 255.0


class Horneado(unittest.TestCase):
    def test_monotono_con_la_distancia_al_tubo(self):
        hv = AV.hornear(FakeTissue())
        self.assertEqual(hv[0].shape, (16, 48, 64)); self.assertEqual(hv[0].dtype, np.uint8)
        z = 0.004                                   # bajo el tubo (que esta en z 10 mm): ocluido desde arriba
        occ = [_muestra(hv, [0.05, 0.035 + dy, z]) for dy in (0.0, 0.006, 0.012, 0.02, 0.03)]
        self.assertTrue(all(a >= b for a, b in zip(occ, occ[1:])), occ)
        self.assertGreater(occ[0], 0.2); self.assertLess(occ[-1], 0.05)
        self.assertGreater(_muestra(hv, [0.05, 0.035, 0.01]), 0.99)          # dentro del tubo
        self.assertLess(_muestra(hv, [0.05, 0.035, hv[1][2] + hv[2][2] - 1e-4]), 0.05)   # encima: cielo libre

    def test_sin_estructuras_none_y_determinista(self):
        self.assertIsNone(AV.hornear(FakeTissue(False)))
        a, b = AV.hornear(FakeTissue()), AV.hornear(FakeTissue())
        np.testing.assert_array_equal(a[0], b[0])

    def test_coste(self):
        t0 = time.perf_counter(); AV.hornear(FakeTissue()); self.assertLess(time.perf_counter() - t0, 0.5)


class Capsulas(unittest.TestCase):
    def test_formula(self):
        P = np.array([[0, 0, 0.0]] * 4); up = np.tile([0, 0, 1.0], (4, 1))
        caps = [((-0.01, 0, 0.005), (0.01, 0, 0.005), 0.002)]
        o = AV.occ_capsulas(P, up, caps); self.assertAlmostEqual(o[0], (0.002 / 0.005) ** 2, places=6)
        self.assertEqual(AV.occ_capsulas(P[:1], -up[:1], caps)[0], 0.0)     # de espaldas: nada
        far = AV.occ_capsulas(np.array([[0, 0.0, -0.02]]), up[:1], caps)[0]
        self.assertLess(far, o[0])

    def test_instrumentos(self):
        tl = {"pos": [0.05, 0.03, 0.01], "axis": [0, -0.5, 1.0], "jaw": "ABIERTA", "len": 0.2}
        n, A, B, R = AV.capsulas_instr([tl]); self.assertEqual(n, 3)
        np.testing.assert_allclose(R[:3], [0.0025, 0.0009, 0.0009]); self.assertEqual(A.shape, (6, 3))
        n, *_ = AV.capsulas_instr([tl, tl, tl]); self.assertEqual(n, 6)                    # tope
        n, *_ = AV.capsulas_instr([{"pos": [np.nan, 0, 0], "axis": [0, 0, 1]}]); self.assertEqual(n, 0)


class GLSL(unittest.TestCase):
    def test_anclas_y_especular_intacto(self):
        from endotrainer.sim3d import render_gl as R
        self.assertEqual(R.FS_MESH.count(AV.A_FS_AMB), 1); self.assertEqual(R.FS_MESH.count(AV.A_FS_MAIN), 1)
        fs = AV.inject_fs(R.FS_MESH)
        self.assertIn("vec3(spec) * att +", fs); self.assertNotIn("vec3(spec) * att * aof", fs)
        self.assertIn("base * 0.04 * aof", fs); self.assertNotIn(AV.A_FS_AMB, fs)

    def test_compone_con_f1_f2_y_sombra(self):
        from endotrainer.sim3d import render_gl as R, sangre_vis as SV, detalle_normal as DN, sombra
        vs = SV.inject_vs(DN.inject_vs(R.VS_MESH))
        fs = sombra.inject(AV.inject_fs(SV.inject_fs(DN.inject_fs(R.FS_MESH, 1.5))))
        for k in ("ao_f(", "det_tex", "bl_st", "sombra("):
            self.assertIn(k, fs)
        if HAVE:
            ctx = R.create_context()
            try:
                ctx.program(vertex_shader=vs, fragment_shader=fs).release()
            finally:
                ctx.release()


class Flags(unittest.TestCase):
    def test_implementado_y_defecto_off(self):
        self.assertIn("ao", D.IMPLEMENTED); self.assertNotIn("ao", D.RESERVED)
        f, _ = D.render_d_cfg({}); self.assertEqual(f["ao"], "off")
        f, av = D.render_d_cfg({"render_d": {"ao": "si"}}); self.assertEqual(f["ao"], "off"); self.assertTrue(av)
        self.assertIn("cpu_ao", D.CPU_ETAPAS); self.assertIn("cpu_ao", D.D_COSTE)

    def test_auto_matriz_y_presupuesto(self):
        f, _ = D.render_d_cfg({"render_d": {"ao": "auto"}})
        act = lambda tier, p: D.resolve_effects(f, tier, p)[0]["ao"]
        self.assertFalse(act("software", "media")); self.assertFalse(act("integrada", "media"))
        self.assertFalse(act("modesta", "baja")); self.assertTrue(act("modesta", "media")); self.assertTrue(act("normal", "alta"))
        self.assertEqual(D.effect_budget_ms("ao", "media", "modesta"), 0.15)
        self.assertFalse(D.resolve_effects(f, "modesta", "media", {"efectos": {"ao": {"ms": 0.4, "ok": False}}})[0]["ao"])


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


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class RenderOffIdentico(unittest.TestCase):
    def test_off_y_auto_software_igual_que_sin_config(self):
        from endotrainer.sim3d import render_gl as R
        res = {}
        for name, rd in (("none", None), ("off", {"ao": "off"}), ("auto", {"ao": "auto"})):
            app3d, sim = _sim("pelvis", rd); r = sim.renderer
            if name != "auto" or r.tier in ("software", "integrada"):
                self.assertIsNone(r.ao); self.assertIs(r._vs_mesh_src, R.VS_MESH); self.assertNotIn("ao_f", r._fs_mesh_src)
            res[name] = _guion(app3d, sim); r.release()          # un contexto GL vivo a la vez
        self.assertEqual(res["off"], res["none"])
        if res["auto"] != res["none"]:
            self.skipTest("GPU real: auto activa ao")


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class RenderOn(unittest.TestCase):
    def test_fisica_identica_on_off(self):
        for proc in ("pelvis", "colecistectomia", "anastomosis"):
            a3, off = _sim(proc, None); ho, po, eo = _guion(a3, off, 36); off.renderer.release()
            a3, on = _sim(proc, {"ao": "on"}); hn, pn, en = _guion(a3, on, 36)
            self.assertEqual(po, pn, proc); self.assertEqual(eo, en, proc)
            st = on.report()["render_d"]["ao"]
            if proc == "anastomosis":                  # sin estructuras: solo capsulas de instrumentos
                self.assertIsNone(st["volumen"])
            else:
                self.assertEqual(st["volumen"], [64, 48, 16]); self.assertNotEqual(ho[-1], hn[-1])
            on.renderer.release()

    def test_oscurece_pliegues_y_no_toca_el_fondo(self):
        out = {}
        for name, rd in (("off", None), ("on", {"ao": "on"})):
            a3, sim = _sim("colecistectomia", rd, 640, 360); _guion(a3, sim, 20)
            r = sim.renderer
            col = np.frombuffer(r.col_tex.read(), np.float16).reshape(360, 640, 4).astype(float)
            dep = np.frombuffer(r.dep_tex.read(), np.float32).reshape(360, 640)
            out[name] = (col, dep); r.release()
        (c0, d0), (c1, d1) = out["off"], out["on"]
        np.testing.assert_array_equal(d0, d1)
        bg = d0 == 1.0
        np.testing.assert_array_equal(c0[bg], c1[bg])                     # la camara de fondo no cambia
        l0, l1 = c0[..., :3].sum(-1), c1[..., :3].sum(-1)
        m = ~bg & (l0 > 0.05)
        self.assertTrue(np.all(l1[m] <= l0[m] * 1.001 + 1e-3))              # solo oscurece
        self.assertGreater(int((l1[m] <= 0.9 * l0[m]).sum()), 200)          # pliegues >= 10 % mas oscuros

    def test_sin_recursos_por_frame(self):
        a3, sim = _sim("pelvis", {"ao": "on"}); r = sim.renderer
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

    def test_compone_con_f1_y_f2(self):
        a3, sim = _sim("pelvis", {"ao": "on", "detalle": "on", "sangrado": "on"}); r = sim.renderer
        self.assertIsNotNone(r.ao); self.assertIsNotNone(r.detalle); self.assertIsNotNone(r.sangrado)
        _guion(a3, sim, 6); r.release()

    def test_fallo_de_init_desactiva_sin_excepcion(self):
        from endotrainer.sim3d import render_gl as R
        orig = R.LapRenderer._init_ao
        def boom(self, *a):
            raise RuntimeError("sin texturas 3D")
        R.LapRenderer._init_ao = boom
        try:
            a3, sim = _sim("pelvis", {"ao": "on"})
        finally:
            R.LapRenderer._init_ao = orig
        r = sim.renderer
        self.assertIsNone(r.ao); self.assertFalse(r.rd_act["ao"]); self.assertIs(r._vs_mesh_src, R.VS_MESH)
        self.assertNotIn("ao_f", r._fs_mesh_src); self.assertTrue(any("ao" in a for a in r.rd_avisos))
        h1 = _guion(a3, sim, 5); r.release()
        a3_, ref = _sim("pelvis", None); h0 = _guion(a3_, ref, 5); ref.renderer.release()
        self.assertEqual(h1, h0)                                            # = 1.3.29 byte a byte


if __name__ == "__main__":
    unittest.main()
