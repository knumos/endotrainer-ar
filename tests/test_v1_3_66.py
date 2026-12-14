"""v1.3.66: linea de grapas (filas 2x3 escalonadas, rectas y apoyadas) y Bloque D F6 (render realista)."""
import math
import unittest

import numpy as np

from endotrainer.sim3d import grapado_proc as GP

try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import backend
    HAS_TI = True
except Exception:  # pragma: no cover
    HAS_TI = False

DT = 1.0 / 60.0


def desviacion_filas(C, fila, disp):
    """-> {(disp, fila): desviacion maxima (m) de las grapas a la recta 3D ajustada de su fila}."""
    out = {}
    for d in np.unique(disp):
        for f in np.unique(fila[disp == d]):
            Q = C[(disp == d) & (fila == f)]
            c = Q.mean(0); v = np.linalg.svd(Q - c)[2][0]; r = (Q - c) - np.outer((Q - c) @ v, v)
            out[(int(d), int(f))] = float(np.linalg.norm(r, axis=1).max())
    return out


class ApoyoMordaza(unittest.TestCase):
    def test_ajuste_descarta_anclas_de_la_capa_de_abajo(self):
        rng = np.random.default_rng(3); u = np.array([1.0, 0, 0])
        s = np.tile(np.linspace(0, 0.033, 23), 6); l = np.repeat(np.arange(6) * 0.0012, 23)
        z = 0.02 + 0.05 * s + 0.0002 * rng.standard_normal(len(s))
        malo = rng.choice(len(s), 25, replace=False); z2 = z.copy(); z2[malo] -= 0.006   # cayeron a la capa inferior
        C = np.stack([s, l, z2], 1)
        zf = GP._apoyo_mordaza(C, u)
        self.assertLess(float(np.abs(zf - z).max()), 0.0008)


@unittest.skipUnless(HAS_TI, "taichi")
class LineaDeGrapas1366(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def disparo(self, proc="colecistectomia"):
        from endotrainer.sim3d.tissue import Tissue3D
        from endotrainer.sim3d import app3d
        cfg = app3d._merge(app3d.proc_cfg(proc), {"grapado": {"on": True}})
        t = Tissue3D(cfg, "test"); gp = t.grapado
        W, H = t.cfg["field_m"]; a = np.array([0.3 * W, 0.5 * H, 0.0]); b = np.array([0.7 * W, 0.5 * H, 0.0])
        gp.iniciar(a, b, 0.0, "vascular"); now = 0.0
        while now < 10.2:
            now += DT; gp.comprimir(now, 3.0); t.step(DT, {}, now)
        gp.disparar(now)
        for _ in range(40):
            now += DT; t.step(DT, {}, now)
        return t, gp, a, b

    def test_filas_2x3_escalonadas_rectas_y_apoyadas(self):
        t, gp, a, b = self.disparo()
        C, U = gp.grapas_mundo(); p = gp.p
        filas = np.unique(gp.grapas_fila); self.assertEqual(len(filas), 2 * int(p["filas_por_lado"]))
        self.assertEqual(int(p["filas_por_lado"]), 3)
        dv = desviacion_filas(C, gp.grapas_fila, gp.grapas_disp)
        self.assertLessEqual(max(dv.values()), 0.001, dv)                        # desviacion de la recta <= 1 mm
        u = U[0]; self.assertAlmostEqual(float(abs(u @ ((b - a) / np.linalg.norm(b - a)))), 1.0, places=6)   # eje mordaza
        paso = float(p["paso_mm"]) / 1000.0
        for lado in (0, 10):                                                      # escalonado: medio paso entre filas
            s0 = [float(np.min(C[gp.grapas_fila == lado + k] @ u)) for k in range(3)]
            self.assertAlmostEqual(abs(s0[1] - s0[0]), 0.5 * paso, delta=0.0006)
            self.assertAlmostEqual(abs(s0[2] - s0[0]), 0.0, delta=0.0006)
        x = t.positions().astype(float); anc = np.einsum("mk,mkd->md", gp.grapas_wk, x[gp.grapas_v])[:, 2] + 0.0003
        self.assertLessEqual(float(np.median(np.abs(C[:, 2] - anc))), 0.001)      # apoyadas en la cara comprimida


if __name__ == "__main__":
    unittest.main()


try:
    import moderngl  # noqa: F401
    from endotrainer.sim3d import app3d
    HAS_GL = HAS_TI
except Exception:  # pragma: no cover
    HAS_GL = False


class RealistaProcs1366(unittest.TestCase):
    def test_resolver(self):
        from endotrainer.sim3d import shader_realista as SR
        self.assertFalse(SR.resolver({"render": {}}, {}, "pelvis"))                           # defecto: como 1.3.54
        self.assertTrue(SR.resolver({"render": {}}, {}, "colecistectomia"))
        self.assertTrue(SR.resolver({"render": {}}, {"render": {"realista_procs": "todos"}}, "pelvis"))
        self.assertTrue(SR.resolver({"render": {}}, {"render": {"realista_procs": "vats, tamis"}}, "tamis"))
        self.assertFalse(SR.resolver({"render": {}}, {"render": {"realista_procs": ["vats"]}}, "pelvis"))
        self.assertTrue(SR.resolver({"render": {"realista_procs": ["pelvis"]}}, {}, "pelvis"))  # JSON
        self.assertFalse(SR.resolver({"render": {}}, {"render": {"realista_procs": "todos", "shader_realista": False}}, "pelvis"))

    @unittest.skipUnless(HAS_GL, "moderngl/taichi")
    def test_todos_los_procedimientos_compilan_y_cambian(self):
        backend.init(["cpu"])
        for proc in app3d.PROCEDURES:
            sim = app3d.Sim3D(320, 180, "test", "cpu", local_cfg={"contexto": "off", "render": {"realista_procs": "todos"}},
                              verbose=False, procedure=proc)
            try:
                R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180); r = sim.renderer
                self.assertTrue(r.realista, proc)
                self.assertFalse(any("shader_realista" in a for a in r.rd_avisos), proc)    # compilo sin fallback
                with r.ctx:
                    on = r.render(raw, sim.K, R0, t0, 1.0, [], 0.96).astype(int)
                    r.set_realista(False); cl = r.render(raw, sim.K, R0, t0, 1.0, [], 0.96).astype(int)
                self.assertGreater(float(np.abs(on - cl).mean()), 0.5, proc)
            finally:
                sim.renderer.release()


ALL6 = {"pelicula_humeda": True, "sss_espesor": True, "tension_realista": True, "isquemia": True, "humo_soft": True}


def _sim6(f6=None, proc="colecistectomia", over=None, w=320, h=180, extra=None, preset="test"):
    lc = {"contexto": "off", "render": {"realista_procs": "todos", **({"f6": f6} if f6 is not None else {})}, **(extra or {})}
    _pc = app3d.proc_cfg
    if over:
        app3d.proc_cfg = lambda p: app3d._merge(_pc(p), over)
    try:
        return app3d.Sim3D(w, h, preset, "cpu", local_cfg=lc, verbose=False, procedure=proc)
    finally:
        app3d.proc_cfg = _pc


def _render(sim, now=1.0):
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, sim.w, sim.h)
    with sim.renderer.ctx:
        return sim.renderer.render(raw, sim.K, R0, t0, now, [], 0.96)


class F6Config1366(unittest.TestCase):
    def test_defectos_off(self):
        from endotrainer.sim3d import render_f6 as RF
        c = RF.f6_cfg({"render": {}})
        for e in RF.EFECTOS:
            self.assertFalse(c[e], e)
        self.assertEqual(c["rugosidad"], [0.05, 0.08]); self.assertEqual(c["isquemia_color"], [0.35, 0.15, 0.2])
        self.assertEqual(c["isquemia_s"], 60.0); self.assertEqual(c["haze_s"], 4.0)
        act, mot = RF.activos({"render": {"f6": ALL6}}, False)
        self.assertEqual([e for e in RF.EFECTOS if act[e]], ["humo_soft"])            # el resto requiere el realista
        self.assertEqual(set(mot), {"pelicula_humeda", "sss_espesor", "tension_realista", "isquemia"})

    def test_glsl_sin_colores_didacticos(self):
        from endotrainer.sim3d import render_f6 as RF, render_gl, shader_realista as SR
        fs = SR.inject_vaso(SR.inject_fs(render_gl.FS_MESH))
        out = RF.inject_fs(fs, ALL6, RF.f6_cfg({}))
        self.assertIn("0.0500", out); self.assertIn("0.0800", out); self.assertIn("vec3(0.3500, 0.1500, 0.2000)", out)
        self.assertIn("eye + f6_lofs - wp", out)
        f6part = out[out.index("1.3.66 F6"):]
        self.assertNotIn("ambar", f6part.lower())
        for a in (SR.A_FS_BASE, SR.A_FS_AMB, SR.A_AO_EXTRA):
            self.assertEqual(out.count(a), 1, a)                                       # anclas de los demas intactas


@unittest.skipUnless(HAS_GL, "moderngl/taichi")
class F6Render1366(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def test_off_bit_a_bit(self):
        a = _sim6(None); b = _sim6({k: False for k in ALL6})
        try:
            self.assertIsNone(a.renderer.f6); self.assertIsNone(b.renderer.f6)
            self.assertEqual(a.renderer._fs_mesh_src, b.renderer._fs_mesh_src)
            self.assertEqual(a.renderer._vs_mesh_src, b.renderer._vs_mesh_src)
            for s in (a, b):
                T = s.tissue; T._emit_smoke(T.scene.X[len(T.scene.X) // 2] + [0, 0, 0.004], 40)
                for _ in range(10):
                    T._smoke_step(1 / 60)
            self.assertTrue(np.array_equal(a.tissue.smoke, b.tissue.smoke))           # humo: misma fisica
            self.assertTrue(np.array_equal(_render(a), _render(b)))                   # imagen identica byte a byte
        finally:
            a.renderer.release(); b.renderer.release()

    def test_cada_efecto_compila_solo_y_juntos(self):
        for f6 in [{e: True} for e in ALL6] + [ALL6]:
            s = _sim6(f6)
            try:
                r = s.renderer
                self.assertTrue(r.realista); self.assertIsNotNone(r.f6, f6)
                self.assertFalse(r.rd_avisos, (f6, r.rd_avisos)); self.assertEqual(r.f6_motivos, {})
                img = _render(s); self.assertGreater(float(img.mean()), 20.0)
            finally:
                s.renderer.release()

    def test_pelicula_humeda_sube_con_irrigacion_y_se_seca(self):
        s = _sim6({"pelicula_humeda": True})
        try:
            f6 = s.renderer.f6

            class Fl:
                irrigado_ml = 0.0
            bak = s.tissue.fluido; s.tissue.fluido = Fl()
            _render(s, 1.0); self.assertEqual(f6.wet, 0.0)
            Fl.irrigado_ml = 10.0; _render(s, 1.1); self.assertAlmostEqual(f6.wet, 0.5, delta=0.01)
            t = 1.1
            for _ in range(120):
                t += 0.25; _render(s, t)
            self.assertLess(f6.wet, 0.5 * math.exp(-29.0 / 30.0) + 0.01)                 # se seca (~30 s)
            s.tissue.fluido = bak
        finally:
            s.renderer.release()

    def test_tension_realista_y_sss_por_espesor(self):
        s = _sim6({"tension_realista": True, "sss_espesor": True})
        try:
            r = s.renderer; T = s.tissue
            _render(s)
            col0 = np.frombuffer(r.b_col.read(), np.float32).reshape(-1, 3).copy()
            st = np.ones(len(T.scene.T), np.float32); st[: len(st) // 3] = 2.2       # un tercio muy estirado
            T.last_stretch = st
            img_on = _render(s, 1.1)
            col1 = np.frombuffer(r.b_col.read(), np.float32).reshape(-1, 3)
            self.assertTrue(np.array_equal(col0, col1))                               # sin ambar/rojo didactico
            a = np.frombuffer(r.f6.b_f6.read(), np.float32).reshape(-1, 2)
            hot = np.unique(T.scene.T[: len(st) // 3].ravel())
            self.assertGreater(float(a[hot, 0].max()), 0.99); self.assertGreater(float(a[hot, 1].max()), 0.7)
            T.last_stretch = np.ones(len(T.scene.T), np.float32); img_0 = _render(s, 1.2)
            self.assertLess(float(np.frombuffer(r.f6.b_f6.read(), np.float32).max()), 1e-6)
            self.assertGreater(float(np.abs(img_on.astype(int) - img_0.astype(int)).mean()), 0.2)   # el blanqueo se ve
        finally:
            s.renderer.release()

    def test_isquemia_distal_tras_grapas_en_60s(self):
        s = _sim6({"isquemia": True}, over={"grapado": {"on": True}})
        try:
            T = s.tissue; gp = T.grapado; W, H = T.cfg["field_m"]
            a = np.array([0.3 * W, 0.5 * H, 0.0]); b = np.array([0.7 * W, 0.5 * H, 0.0])
            gp.iniciar(a, b, 0.0, "parenquima"); gp.disparar(20.0)
            A, B, C = s.renderer.f6.fuentes_isquemia(T)
            self.assertEqual(len(A), 1); self.assertAlmostEqual(A[0][3], 20.0)
            self.assertAlmostEqual(abs(B[0][1]), 1.0, places=5)                         # normal a la linea (en planta)
            i0 = _render(s, 20.0).astype(int); i30 = _render(s, 50.0).astype(int); i60 = _render(s, 80.0).astype(int)
            d30 = float(np.abs(i30 - i0).mean()); d60 = float(np.abs(i60 - i0).mean())
            self.assertGreater(d60, d30); self.assertGreater(d60, 0.3)                  # progresa durante 60 s
            i90 = _render(s, 110.0).astype(int)
            self.assertLess(float(np.abs(i90 - i60).mean()), 0.05)                      # y se estabiliza
        finally:
            s.renderer.release()

    def test_isquemia_lado_distal_por_vaso(self):
        from endotrainer.sim3d.render_f6 import lado_distal
        C = np.array([[0.0, -0.01, 0.0], [0.0, 0.01, 0.0]]); u = np.array([0.0, 1.0, 0.0])
        st = [{"kind": "arteria", "pts": [[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]]}]
        self.assertGreater(float(lado_distal(C, u, st)[0]), 0.99)                     # hacia donde crece el arco
        st[0]["pts"] = st[0]["pts"][::-1]
        self.assertLess(float(lado_distal(C, u, st)[0]), -0.99)

    def test_humo_flotacion_y_velo_decae_en_4s(self):
        s = _sim6({"humo_soft": True}); o = _sim6(None)
        try:
            for x in (s, o):
                T = x.tissue; T._emit_smoke(T.scene.X[len(T.scene.X) // 2] + [0, 0, 0.004], 200)
                for _ in range(30):
                    T._smoke_step(1 / 60)
            self.assertGreater(float(s.tissue.smoke[:, 2].mean()), float(o.tissue.smoke[:, 2].mean()))   # flota
            f6 = s.renderer.f6; img_h = _render(s, 1.0); h0 = f6.haze
            self.assertGreater(h0, 0.05)
            img_o = _render(o, 1.0)
            self.assertGreater(float(np.abs(img_h.astype(int) - img_o.astype(int)).mean()), 0.5)
            s.tissue.smoke = s.tissue.smoke[:0]
            t = 1.0
            while t < 5.0:
                t += 1 / 30; _render(s, t)
            self.assertLess(f6.haze, 0.06 * h0)                                         # ~4 s
        finally:
            s.renderer.release(); o.renderer.release()

    def test_coste_post_tejido_alta_indicativo(self):
        """Phys: post + tejido <= +1,2 ms en alta. Con GPU real: timers GL (gl_tejido + gl_post). Con llvmpipe (CPU) los
        timers no atribuyen bien las pasadas (rasteriza en diferido): se mide el frame completo y se exige <= 10 %% (INDICATIVO)."""
        import time
        sims = {}
        for k, f6 in (("off", None), ("f6", ALL6)):
            sims[k] = _sim6(f6, w=640, h=360, preset="alta", extra={"sim3d_gpu": {"render_d": {"gl_timers": True}}})
        try:
            soft = "llvmpipe" in sims["off"].renderer.info.lower() or "softpipe" in sims["off"].renderer.info.lower()
            gl = {k: [] for k in sims}; wall = {k: [] for k in sims}
            for rep in range(3):
                for k, s in sims.items():
                    for i in range(16):
                        t_ = time.perf_counter(); _render(s, 1.0 + i / 60); dt = time.perf_counter() - t_
                        if i >= 3:
                            lt = s.renderer.last_timings or {}
                            gl[k].append(float(lt.get("gl_tejido", 0.0)) + float(lt.get("gl_post", 0.0))); wall[k].append(1000 * dt)
            dgl = float(np.median(gl["f6"]) - np.median(gl["off"]))
            dw = float(np.median(wall["f6"]) - np.median(wall["off"])); base = float(np.median(wall["off"]))
            print("F6 %s: post+tejido GL %+.3f ms; frame %+.2f ms de %.1f ms (%+.1f %%)" % (
                sims["off"].renderer.info, dgl, dw, base, 100 * dw / base))
            if soft:
                self.assertLessEqual(dw, 0.10 * base)
            else:
                self.assertLessEqual(dgl, 1.2)
        finally:
            for s in sims.values():
                s.renderer.release()
