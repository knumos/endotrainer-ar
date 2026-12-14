"""v1.3.66: linea de grapas (filas 2x3 escalonadas, rectas y apoyadas) y Bloque D F6 (render realista)."""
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
