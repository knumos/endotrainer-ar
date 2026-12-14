"""Opcion D, F1 (render_d.sangrado, OFF por defecto): mancha en espacio de reposo + charco en el heightmap + gotas.
Logica numpy (sin GL), flags, OFF identico (shaders y bytes), ON sin tocar la fisica, sin buffers por frame."""
import hashlib
import importlib.util
import time
import unittest

import numpy as np

from endotrainer.sim3d import render_d as D
from endotrainer.sim3d import sangre_vis as SV

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))
CFG0 = {**SV.SANGRADO_VIS, "lambda_s": 0.0, "retencion_m": 0.0, "pelicula_min_m": 0.0}


class FakeTissue:
    """Losa plana 100 x 70 mm (rejilla de vertices) con un hueco en V en x; heightmap analitico por celda."""
    def __init__(self, n=40):
        self.cfg = {"field_m": [0.1, 0.07], "bleed": {"grow_s": 3.0, "radius_m": 0.007}}
        xs, ys = np.linspace(0, 0.1, n), np.linspace(0, 0.07, n)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.X = np.column_stack([X.ravel(), Y.ravel(), self.z(X.ravel())]).astype(np.float32)
        F = []
        for i in range(n - 1):
            for j in range(n - 1):
                a, b, c, d = i * n + j, (i + 1) * n + j, i * n + j + 1, (i + 1) * n + j + 1
                F += [(a, b, d), (a, d, c)]
        self.F = np.array(F, np.int32)
        self.scene = type("S", (), {"X": self.X, "structures": [{"name": "A. x", "kind": "arteria"}, {"name": "V. y", "kind": "vena"}]})()
        self.bleeds = []; self.critica = "A. x"; self.hc_calls = 0

    @staticmethod
    def z(x):
        return 0.01 + 0.2 * np.abs(np.asarray(x) - 0.05)           # V con minimo en x = 50 mm

    def positions(self):
        return self.X

    def surface(self):
        return self.F

    def nearest_critical(self, p):
        return self.critica, 0.001

    def height_cells(self, ix, iy, g=72):
        self.hc_calls += 1
        ix = np.asarray(ix); return self.z((ix + 0.5) / g * 0.1) + 0 * np.asarray(iy)


def _vis(t=None, cfg=SV.SANGRADO_VIS, n=128, dmax=256):
    t = t or FakeTissue(); return t, SV.SangradoVis(t, n, dmax, cfg)


class Charco(unittest.TestCase):
    def _v(self, cfg=CFG0):
        ch = SV.CharcoMundo(72, (0.1, 0.07), cfg)
        I, J = np.meshgrid(np.arange(72), np.arange(72), indexing="ij")
        ch.fijar_alturas((0, 71, 0, 71), FakeTissue.z((I + 0.5) / 72 * 0.1))
        return ch

    def test_conserva_masa_sin_absorcion(self):
        ch = self._v(); rng = np.random.default_rng(1); vol = 0.0
        for k in range(3000):
            if k < 500:
                v = float(rng.uniform(0, 2e-9)); ch.verter(int(rng.integers(0, 72)), int(rng.integers(0, 72)), v); vol += v
            ch.paso(1 / 15)
            self.assertGreaterEqual(float(ch.a.min()), 0.0)
        self.assertLess(abs(ch.volumen() - vol), 1e-6 * vol)

    def test_acaba_en_el_minimo_de_la_v(self):
        ch = self._v(); ch.verter(5, 35, 50e-9)
        for _ in range(4000):
            ch.paso(1 / 15)
        col = ch.a.sum(1)                              # masa por columna x
        self.assertIn(int(np.argmax(col)), (35, 36))   # minimo de la V: x = 50 mm -> celda 35/36
        self.assertGreater(col[33:39].sum() / col.sum(), 0.95)

    def test_estable_k02_10000_pasos(self):
        ch = self._v(); ch.verter(10, 10, 30e-9); ch.verter(60, 60, 30e-9); prev = None; deltas = []
        for k in range(10000):
            a0 = ch.a.copy(); ch.paso(1 / 15); d = float(np.abs(ch.a - a0).max()); deltas.append(d)
        self.assertTrue(np.isfinite(ch.a).all()); self.assertGreaterEqual(float(ch.a.min()), 0.0)
        self.assertLess(deltas[-1], 1e-9)               # quieto: no oscila
        self.assertLessEqual(max(deltas[-1000:]), max(deltas[:1000]))

    def test_retencion_acota_la_extension(self):
        cfg = {**SV.SANGRADO_VIS, "lambda_s": 0.0}
        ch = SV.CharcoMundo(72, (0.1, 0.07), cfg); ch.fijar_alturas((0, 71, 0, 71), np.full((72, 72), 0.01))   # plano
        ch.verter(36, 36, 100e-9)
        for _ in range(3000):
            ch.paso(1 / 15)
        n = int((ch.a > 0).sum()); area = n * ch.area
        self.assertLess(area, 100e-9 / cfg["retencion_m"] * 1.6)   # ~ volumen / retencion, no todo el campo
        self.assertLess(abs(ch.volumen() - 100e-9), 1e-15)

    def test_paso_en_caja_igual_que_rejilla_entera(self):
        ch = self._v(); ch.verter(20, 20, 5e-9); ch.verter(21, 22, 3e-9)
        ref = SV.CharcoMundo(72, (0.1, 0.07), CFG0); ref.h = ch.h.copy(); ref.a = ch.a.copy()
        for _ in range(50):
            ch.paso(1 / 15)
            # rejilla entera (caja = todo) con el mismo kernel
            a = ref.a; P = np.pad(np.where(np.isfinite(ref.h), ref.h + a, np.inf), 1, constant_values=np.inf)
            with np.errstate(invalid="ignore"):
                ref._paso(a, P, 1 / 15)
            np.testing.assert_array_equal(ch.a, ref.a)

    def test_paredes_sin_altura(self):
        cfg = CFG0; ch = SV.CharcoMundo(72, (0.1, 0.07), cfg)
        ch.fijar_alturas((30, 40, 30, 40), np.zeros((11, 11))); ch.verter(35, 35, 50e-9)
        for _ in range(2000):
            ch.paso(1 / 15)
        out = ch.a.copy(); out[30:41, 30:41] = 0
        self.assertEqual(float(out.sum()), 0.0); self.assertLess(abs(ch.volumen() - 50e-9), 1e-6 * 50e-9)


class Mancha(unittest.TestCase):
    def test_deposito_orientacion_y_sucio(self):
        m = SV.ManchaReposo(128); m.depositar((0.25, 0.75), 2.0, 1.0, 5.0, 1.0)
        iv, iu = np.unravel_index(int(np.argmax(m.data[..., 0])), (128, 128))
        self.assertEqual((int(round(iu / 128 * 4)), int(round(iv / 128 * 4))), (1, 3))   # filas = v, columnas = u
        self.assertGreater(float(m.data[..., 0].max()), 0.9); self.assertLessEqual(float(m.data[..., 0].max()), 1.0)
        self.assertEqual(float(m.data[iv, iu, 1]), 5.0); self.assertEqual(float(m.data[iv, iu, 2]), 1.0)
        x, y, w, h, b = m.tomar_sucio()
        self.assertTrue(x <= iu < x + w and y <= iv < y + h); self.assertEqual(len(b), w * h * 12)
        self.assertIsNone(m.tomar_sucio())

    def test_tope_y_mezcla_arterial(self):
        m = SV.ManchaReposo(64)
        for _ in range(20):
            m.depositar((0.5, 0.5), 3.0, 1.0, 0.0, 0.0)
        self.assertLessEqual(float(m.data[..., 0].max()), 3.0)
        m2 = SV.ManchaReposo(64); m2.depositar((0.5, 0.5), 3.0, 1.0, 0.0, 0.0); m2.depositar((0.5, 0.5), 3.0, 1.0, 0.0, 1.0)
        self.assertAlmostEqual(float(m2.data[32, 32, 2]), 0.5, places=2)

    def test_bordes(self):
        m = SV.ManchaReposo(64)
        for uv in ((0, 0), (1, 1), (1.2, -0.3)):
            m.depositar(uv, 2.0, 1.0, 0.0, 0.0)
        self.assertTrue(np.isfinite(m.data).all())


class Gotas(unittest.TestCase):
    def test_cap_y_determinismo(self):
        def run():
            t, v = _vis(dmax=64); t.bleeds.append({"p": t.X[800].copy(), "t0": 0.0, "coag": None, "critica": True})
            mx = 0
            for i in range(120):
                v.actualizar(t.X, i / 30); mx = max(mx, len(v.gotas.d))
            return v, mx
        a, mxa = run(); b, mxb = run()
        self.assertLessEqual(mxa, 64); self.assertGreater(mxa, 0)
        np.testing.assert_array_equal(a.gotas.d, b.gotas.d); np.testing.assert_array_equal(a.mancha.data, b.mancha.data)
        np.testing.assert_array_equal(a.charco.a, b.charco.a)

    def test_caen_y_suman_al_charco(self):
        g = SV.Gotas(10); g.emitir((0.05, 0.035, 0.02), "arterial", 5, 1e-9, 7)
        tot = 0.0
        for _ in range(200):
            caen, vols = g.paso(1 / 60, lambda P: np.full(len(P), 0.01)); tot += float(vols.sum())
        self.assertEqual(len(g.d), 0); self.assertAlmostEqual(tot, 5e-9, places=15)


class Fuentes(unittest.TestCase):
    def test_tipos_visuales(self):
        t = FakeTissue()
        self.assertEqual(SV.tipo_visual(t, {"critica": False, "p": t.X[0]}), "menor")
        self.assertEqual(SV.tipo_visual(t, {"critica": True, "p": t.X[0]}), "arterial")
        t.critica = "V. y"; self.assertEqual(SV.tipo_visual(t, {"critica": True, "p": t.X[0]}), "venoso")

    def test_tasa_media_y_coagulacion(self):
        cfg = {**SV.SANGRADO_VIS, "lambda_s": 0.0, "gotas_s": {"menor": 0, "venoso": 0, "arterial": 0}}
        t, v = _vis(cfg=cfg); t.bleeds.append({"p": t.X[800].copy(), "t0": 0.0, "coag": None, "critica": True})
        per = 1 / cfg["pulso_hz"]; n = int(round(4 * per * 60))
        for i in range(n + 1):
            v.actualizar(t.X, i / 60)
        nominal = cfg["tasa_mm3_s"]["arterial"] * 1e-9 * (n / 60)
        self.assertLess(abs(v.charco.volumen() - nominal) / nominal, 0.10)       # pulso: media = nominal +-10 %
        r0 = float(v.mancha.data[..., 0].max())
        t.bleeds[0]["coag"] = n / 60; vol0 = v.charco.volumen()
        for i in range(n + 1, n + 120):
            v.actualizar(t.X, i / 60)
        self.assertEqual(float(v.mancha.data[..., 0].max()), r0)                  # coagulada: la mancha no crece
        self.assertAlmostEqual(v.charco.volumen(), vol0, delta=1e-15)            # ni el charco (sin absorcion)
        self.assertEqual(v.estado()["activas"], 0)

    def test_reinicio_si_se_vacian_los_desgarros(self):
        t, v = _vis(); t.bleeds.append({"p": t.X[800].copy(), "t0": 0.0, "coag": None, "critica": False})
        for i in range(30):
            v.actualizar(t.X, i / 30)
        t.bleeds.clear(); v.actualizar(t.X, 1.1)
        self.assertEqual(v.estado()["fuentes"], 0); self.assertEqual(float(v.mancha.data.max()), 0.0)

    def test_coste_numpy(self):
        t, v = _vis(n=256); t.bleeds.append({"p": t.X[800].copy(), "t0": 0.0, "coag": None, "critica": True})
        ts = []
        for i in range(240):
            s = time.perf_counter(); v.actualizar(t.X, i / 30); ts.append(time.perf_counter() - s)
        self.assertLess(float(np.median(ts[60:])) * 1e3, 0.5)                      # box (CPU), referencia del diseno


class GLSL(unittest.TestCase):
    def test_anclas(self):
        from endotrainer.sim3d import render_gl as R
        for a in (SV.A_VS_IN, SV.A_VS_MAIN):
            self.assertEqual(R.VS_MESH.count(a), 1, a)
        for a in (SV.A_FS_IN, SV.A_FS_BASE, SV.A_FS_ROUGH, SV.A_FS_SPEC):
            self.assertEqual(R.FS_MESH.count(a), 1, a)
        self.assertEqual(R.FS_PTS.count(SV.A_PTS_OUT), 1)

    def test_inyeccion(self):
        from endotrainer.sim3d import render_gl as R, sombra
        fs = SV.inject_fs(R.FS_MESH)
        for k in ("bl_st", "bl_pool", "bl_on", "bl_t", "bl_field", "in vec3 vr"):
            self.assertIn(k, fs)
        self.assertIn("sombra(c, wp)", sombra.inject(fs))                          # compone con la sombra
        self.assertIn("vr = ruv;", SV.inject_vs(R.VS_MESH))
        self.assertNotEqual(SV.fs_gotas(R.FS_PTS), R.FS_PTS)
        with self.assertRaises(AssertionError):
            SV.inject_fs(R.FS_MESH.replace(SV.A_FS_BASE, ""))

    def test_ruv_reposo(self):
        t = FakeTissue(); r = SV.ruv_reposo(t.X, t.F, t.cfg["field_m"])
        self.assertEqual(r.shape, (len(t.X), 3)); self.assertTrue((r[:, :2] >= 0).all() and (r[:, :2] <= 1).all())
        self.assertGreater(float(np.median(r[:, 2])), 0.9)                         # losa: caras hacia arriba
        # cara vertical (normal horizontal) -> peso 0
        X = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], float); F = np.array([[0, 1, 2]])
        self.assertEqual(float(SV.ruv_reposo(X, F, (1, 1))[0, 2]), 0.0)


class Flags(unittest.TestCase):
    def test_parseo(self):
        f, av = D.render_d_cfg({}); self.assertEqual(f["sangrado"], "off"); self.assertFalse(D.any_on(f))
        f, av = D.render_d_cfg({"render_d": {"sangrado": "on"}}); self.assertEqual(f["sangrado"], "on"); self.assertTrue(D.any_on(f))
        f, av = D.render_d_cfg({"render_d": {"sangre": "auto"}}); self.assertEqual(f["sangrado"], "auto"); self.assertEqual(av, [])
        f, av = D.render_d_cfg({"render_d": {"sangre": "on", "sangrado": "off"}}); self.assertEqual(f["sangrado"], "off"); self.assertTrue(av)
        f, av = D.render_d_cfg({"render_d": {"sangrado": "rojo"}}); self.assertEqual(f["sangrado"], "off"); self.assertTrue(av)
        self.assertIn("sangrado", D.IMPLEMENTED); self.assertNotIn("sangre", D.EFFECTS)

    def test_auto_por_tier(self):
        f, _ = D.render_d_cfg({"render_d": {"sangrado": "auto"}})
        self.assertFalse(D.resolve_effects(f, "software", "media")[0]["sangrado"])       # por vertice (1.3.29)
        for tier in ("integrada", "modesta", "normal"):
            self.assertTrue(D.resolve_effects(f, tier, "media")[0]["sangrado"], tier)
        med = {"efectos": {"sangrado": {"ms": 0.9, "ok": True}}}                           # medido > presupuesto x1,2
        self.assertFalse(D.resolve_effects(f, "modesta", "media", med)[0]["sangrado"])
        med = {"efectos": {"sangrado": {"ms": 0.3, "ok": True}}}
        self.assertTrue(D.resolve_effects(f, "modesta", "media", med)[0]["sangrado"])
        f, _ = D.render_d_cfg({"render_d": {"modo": "off", "sangrado": "on"}})
        self.assertFalse(D.resolve_effects(f, "normal", "media")[0]["sangrado"])

    def test_resolucion(self):
        self.assertEqual(SV.resolucion("modesta", "media"), (256, 256))
        self.assertEqual(SV.resolucion("modesta", "baja"), (128, 256))
        self.assertEqual(SV.resolucion("integrada", "alta"), (128, 128))
        self.assertEqual(SV.resolucion("normal", "ultra"), (512, 256))

    def test_presupuesto_media(self):
        self.assertLessEqual(D.effect_budget_ms("sangrado", "media", "modesta"), D.budget_ms("media", "modesta"))


def _sim(proc, rd, w=320, h=180):
    from endotrainer.sim3d import app3d
    # 1.3.64: el contexto viene ON por defecto; estas pruebas (golden / bit a bit) lo apagan explicito
    lc = {"contexto": "off", **({"sim3d_gpu": {"render_d": rd}} if rd is not None else {})}
    return app3d, app3d.Sim3D(w, h, "test", "cpu", local_cfg=lc, verbose=False, procedure=proc)


def _guion(app3d, sim, n=30, sangra=True, coag_at=None):
    """Desgarro inyectado (mismo dict que _check_tear) + 2 pinzas moviendose; hashes del render y positions()."""
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, sim.renderer.w, sim.renderer.h)
    t = sim.tissue; hs = []; orig = sim.renderer.render
    def spy(*a, **k):
        img = orig(*a, **k); hs.append(hashlib.sha256(img.tobytes()).hexdigest()); return img
    sim.renderer.render = spy
    for i in range(n):
        if sangra and i == 2 and hasattr(t, "bleeds"):
            x = t.positions(); vi = int(np.argmax(x[:, 2]))
            t.bleeds.append({"p": x[vi].copy(), "t0": i / 15, "coag": None, "critica": True})   # reloj de la sesion (1.3.37): t_start = 10.0 en el primer frame
        if coag_at is not None and i == coag_at and getattr(t, "bleeds", None):
            t.bleeds[-1]["coag"] = i / 15
        sim.frame(raw.copy(), 10.0 + i / 15, {"derecha": (150 + 2 * i, 90), "izquierda": (120, 70 + i)},
                  {"derecha": app3d.OPEN if i % 8 < 4 else app3d.CLOSED, "izquierda": app3d.CLOSED},
                  {"derecha": i % 5 == 0, "izquierda": False})
    pos = hashlib.sha256(np.ascontiguousarray(t.positions()).tobytes()).hexdigest()
    return hs, pos, [dict(e) for e in getattr(t, "events", [])]


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class RenderOffIdentico(unittest.TestCase):
    def test_off_y_auto_en_software_igual_que_sin_config(self):
        from endotrainer.sim3d import render_gl as R
        res = {}
        for name, rd in (("none", None), ("off", {"sangrado": "off"}), ("auto", {"sangrado": "auto"}), ("alias", {"sangre": "off"})):
            app3d, sim = _sim("pelvis", rd)
            self.assertIsNone(sim.renderer.sangrado)
            self.assertIs(sim.renderer._vs_mesh_src, R.VS_MESH)
            self.assertNotIn("bl_st", sim.renderer._fs_mesh_src)
            res[name] = _guion(app3d, sim); sim.renderer.release()
        for k in ("off", "auto", "alias"):
            self.assertEqual(res[k], res["none"], k)


@unittest.skipUnless(HAVE, "requiere taichi + moderngl")
class RenderOn(unittest.TestCase):
    def test_fisica_identica_on_off(self):
        for proc in ("pelvis", "colecistectomia", "anastomosis"):
            # secuencial: un contexto GL standalone vivo a la vez (moderngl no cambia de contexto actual por llamada)
            a3, off = _sim(proc, None); ho, po, eo = _guion(a3, off, 40, coag_at=30); off.renderer.release()
            a3, on = _sim(proc, {"sangrado": "on"}); hn, pn, en = _guion(a3, on, 40, coag_at=30)
            self.assertEqual(po, pn, proc); self.assertEqual(eo, en, proc)
            if proc != "anastomosis":
                self.assertIsNotNone(on.renderer.sangrado); self.assertNotEqual(ho[-1], hn[-1])
                st = on.report()["render_d"]["sangrado"]; self.assertEqual(st["fuentes"], 1); self.assertGreater(st["charco_mm3"], 0)
            else:                                   # tubos sin heightmap ni desgarros: efecto off, shader de 1.3.29
                self.assertIsNone(on.renderer.sangrado); self.assertEqual(ho, hn)
                self.assertIn("heightmap", on.renderer.rd_motivos["sangrado"])
            on.renderer.release()

    def test_roi_mas_roja_y_fondo_intacto(self):
        out = {}
        for name, rd in (("off", None), ("on", {"sangrado": "on"})):
            a3, sim = _sim("pelvis", rd, 640, 360)
            # 1.3.45: la pelvis tiene optica propia (hoja_giro_deg 90); esta prueba de color usa la vista de 1.3.44
            from endotrainer.sim3d.ar import VirtualScope
            from endotrainer import shared
            sim.scope = VirtualScope({"virtual_scope": shared.data()["sim3d_gpu"]["virtual_scope"]}); _guion(a3, sim, 45)
            r = sim.renderer
            col = np.frombuffer(r.col_tex.read(), np.float16).reshape(360, 640, 4).astype(float)
            dep = np.frombuffer(r.dep_tex.read(), np.float32).reshape(360, 640)
            out[name] = (col, dep); r.release()
        (c0, d0), (c1, d1) = out["off"], out["on"]
        np.testing.assert_array_equal(d0 == 1.0, d1 == 1.0)
        bg = d0 == 1.0
        np.testing.assert_array_equal(c0[bg], c1[bg])                               # la camara de fondo no cambia
        diff = np.abs(c1[..., :3] - c0[..., :3]).sum(-1) > 0.02
        self.assertGreater(int(diff.sum()), 20)
        roi = diff & ~bg
        red = lambda c: float((c[roi, 0] / np.maximum(c[roi, 1] + c[roi, 2], 1e-3)).mean())
        self.assertGreater(red(c1), 1.3 * red(c0))

    def test_sin_buffers_por_frame(self):
        a3, sim = _sim("pelvis", {"sangrado": "on"}); r = sim.renderer
        _guion(a3, sim, 12)
        n = {"b": 0, "t": 0}; ob, ot = r.ctx.buffer, r.ctx.texture
        r.ctx.buffer = lambda *a, **k: (n.__setitem__("b", n["b"] + 1), ob(*a, **k))[1]
        r.ctx.texture = lambda *a, **k: (n.__setitem__("t", n["t"] + 1), ot(*a, **k))[1]
        try:
            topo0 = sim.tissue.topo
            for i in range(20):
                sim.frame(a3.synthetic_box_frame(sim, *sim.scope.pose(), 320, 180), 20 + i / 15, {}, {}, {})
            topo_changes = sim.tissue.topo != topo0
        finally:
            r.ctx.buffer, r.ctx.texture = ob, ot
        self.assertEqual(n["t"], 0)
        if not topo_changes:
            self.assertEqual(n["b"], 0)
        self.assertLessEqual(len(r.sangrado.gotas.d), r.sangrado.gotas.cap)
        r.release()

    def test_fallo_de_init_desactiva_sin_excepcion(self):
        from endotrainer.sim3d import render_gl as R
        orig = R.LapRenderer._init_sangrado
        def boom(self, *a):
            raise RuntimeError("sin texturas float")
        R.LapRenderer._init_sangrado = boom
        try:
            a3, sim = _sim("pelvis", {"sangrado": "on"})
        finally:
            R.LapRenderer._init_sangrado = orig
        r = sim.renderer
        self.assertIsNone(r.sangrado); self.assertFalse(r.rd_act["sangrado"]); self.assertIs(r._vs_mesh_src, R.VS_MESH)
        self.assertTrue(any("sangrado" in a for a in r.rd_avisos))
        _guion(a3, sim, 5); r.release()


if __name__ == "__main__":
    unittest.main()
