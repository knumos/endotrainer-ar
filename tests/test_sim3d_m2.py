"""Hito 2 (v1.0.0): VATS, TAMIS, uniportal, colon, nudo y colision en el puerto. Anatomia sin taichi; el resto con .venv_gpu."""
import gc
import os
import sys
import unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import app3d, backend
    backend.init(["cpu"], verbose=False)
    HAVE = True
except Exception:
    HAVE = False


class TestAnatomia(unittest.TestCase):
    def test_sin_conflictos(self):
        try:
            from check_anatomy3d import conflicts
        except Exception as e:      # numpy u otra dependencia ausente
            self.skipTest(str(e))
        from endotrainer.sim3d.app3d import PROCEDURES, engine_of
        for proc in [p for p in PROCEDURES if engine_of(p) == "tissue"]:
            self.assertEqual(conflicts(proc), [], proc)

    def test_procedimientos_y_json(self):
        try:
            from endotrainer.sim3d.app3d import PROCEDURES, proc_cfg, engine_of
        except Exception as e:
            self.skipTest(str(e))
        for p in PROCEDURES:
            c = proc_cfg(p); self.assertIn(engine_of(p), ("tissue", "anastomosis"))
            self.assertTrue(c.get("title"))
        b = proc_cfg("uniportal")["anastomosis"]
        self.assertEqual(b["segment"], "bronquio"); self.assertFalse(b["mesentery"]["enabled"])


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestTamis(unittest.TestCase):
    def test_margen_y_espesor(self):
        from endotrainer.sim3d.tissue import Tissue3D
        c = app3d.proc_cfg("tamis"); T = Tissue3D(c, "baja"); les = c["nodes"][0]
        self.assertTrue((T.scene.mat == 2).any())                # pared rectal como capa propia
        cx, cy = les["c"][:2]; R = les["r"] + c["excision"]["margin_m"]
        now = 0.0
        for lap in range(10):
            for k in range(48):
                a = 2 * np.pi * (k + 0.5 * (lap % 2)) / 48; xy = np.array([cx + R * np.cos(a), cy + R * np.sin(a)])
                o = np.array([xy[0], xy[1], 0.2]); p = T.surface_point(o, np.array([0, 0, -1.0]))
                if p is not None:
                    now += 1 / 20; T.step(1 / 20, {"izquierda": {"pos": p, "jaw": 0.0, "cautery": True}}, now)
        e = T.excision_report()
        self.assertEqual(e["anillo_marcado_pct"], 100.0)
        self.assertGreaterEqual(e["margen_lateral_min_mm"], 8.0); self.assertEqual(e["avisos_margen"], 0)
        self.assertIsNotNone(e["pieza_liberada_s"])
        # pasada demasiado cerca (4 mm del borde) en tejido intacto -> aviso
        T = Tissue3D(c, "baja")
        p = T.surface_point(np.array([cx + les["r"] + 0.004, cy, 0.2]), np.array([0, 0, -1.0]))
        T.step(1 / 20, {"izquierda": {"pos": p, "jaw": 0.0, "cautery": True}}, now + 2)
        self.assertGreaterEqual(T.excision_report()["avisos_margen"], 1)


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestNudoYPuerto(unittest.TestCase):
    def test_nudo_cirujano(self):
        from endotrainer.sim3d.bowel import Anastomosis3D, OPEN, CLOSED
        A = Anastomosis3D(app3d.cfg3d(), "test")
        self.assertFalse(A.tie_knot(0.0))                         # sin puntos no hay nudo
        for q in "AB":
            p = A.plan[0][q]
            for n, j in ((2, OPEN), (50, CLOSED), (2, OPEN)):
                for _ in range(n):
                    A.step(1 / 60, {"izquierda": {"pos": p, "jaw": j}})
        self.assertTrue(A.tie_knot(A.t, [2, 1, 1]))
        for _ in range(420):
            A.step(1 / 60, {})
        k = A.report(); k = k.get("anastomosis_3d", k)["nudo"]
        self.assertEqual(k["phase"], "bloqueado"); self.assertTrue(k["seguro"])
        self.assertGreater(k["tension_cierre_N"], 0.5)
        # el nudo aproxima los bordes en los puntos (antes ~7.5 mm de separacion)
        self.assertLess(k["separacion_en_puntos_mm"], 0.5 * k["separacion_en_puntos_antes_mm"])
        self.assertTrue(np.isfinite(A.positions()).all())

    def test_choque_ejes(self):
        S = app3d.Sim3D(640, 360, "baja", "cpu", verbose=False, procedure="uniportal")
        vs = S.c["virtual_scope"]
        a = np.array([0.05, 0.035, 0.01]); tools = {"izquierda": {"pos": a + [0.02, 0, 0.01]}, "derecha": {"pos": a + [0.0, 0, 0.0]}}
        S._port_collide(tools, 1 / 60, 1.0)
        self.assertEqual(S.port_hits, 1)
        sh = S._shafts(tools); (p1, q1), (p2, q2) = sh["izquierda"], sh["derecha"]
        u1 = (q1 - p1) / np.linalg.norm(q1 - p1); u2 = (q2 - p2) / np.linalg.norm(q2 - p2); r = S.port["radius_m"]
        self.assertGreaterEqual(app3d.seg_seg_dist(p1 + u1 * r, q1, p2 + u2 * r, q2)[0], 2 * S.port["shaft_r_m"] - 1e-4)

    def test_construyen(self):
        for p in ("vats", "anastomosis_colon"):
            S = app3d.Sim3D(640, 360, "baja", "cpu", verbose=False, procedure=p)
            S.tissue.step(1 / 60, {}, 0.0); self.assertIn(app3d.report_key(p), S.report())




@unittest.skipUnless(HAVE, "taichi no disponible")
class TestSesionYPasos(unittest.TestCase):
    def test_save_report_csv_y_pasos(self):
        import tempfile, os
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="tamis")
        R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
        out = sim.frame(raw, 0.0); sim.step_hint(+1); sim.step_hint(+99)
        self.assertEqual(sim.hint_i, len(sim.hints) - 1)
        with tempfile.TemporaryDirectory() as d:
            s = app3d.save_report(sim, d)
            self.assertIsNotNone(s); self.assertTrue(os.path.exists(os.path.join(d, "progreso.csv")))


class TestRecurrente3D(unittest.TestCase):
    def test_asa_bajo_el_cayado(self):
        """El recurrente izq. pasa caudal al cayado, lo rodea por debajo y asciende por detras (z menor que el cayado)."""
        from endotrainer.sim3d.app3d import proc_cfg
        S = {s["name"]: s for s in proc_cfg("vats")["structures"]}
        R = np.array(S["N. laríngeo recurrente izq."]["pts"]); A = np.array(S["Cayado aórtico"]["pts"])
        y_bajo = A[:, 1].min() - S["Cayado aórtico"]["radius"]
        self.assertLess(R[:, 1].min(), y_bajo)                       # pasa caudal al cayado
        self.assertGreater(R[-1, 1], A[:, 1].max())                  # termina craneal al cayado
        self.assertLess(R[-1, 2], A[:, 2].mean() - S["Cayado aórtico"]["radius"] * 0.9)   # asciende por detras
        self.assertEqual(int(np.argmin(R[:, 1])) not in (0, len(R) - 1), True)
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
        from check_anatomy3d import conflicts
        self.assertEqual(conflicts("vats"), [])


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestMargen30(unittest.TestCase):
    def test_margen_independiente_de_la_optica(self):
        """Mismo corte visto con 0 y 30 grados (rayo oblicuo) -> mismo margen medido sobre el tejido cortado."""
        from endotrainer.sim3d.tissue import Tissue3D
        c = app3d.proc_cfg("tamis"); les = c["nodes"][0]; cx, cy = les["c"][:2]
        x = cx + les["r"] + c["excision"]["margin_m"]; out = []
        zs = Tissue3D(c, "baja").surface_point(np.array([x, cy, 0.2]), np.array([0, 0, -1.0]))[2]   # mucosa
        for d in (np.array([0, 0, -1.0]), np.array([-np.sin(np.pi / 6), 0, -np.cos(np.pi / 6)])):
            T = Tissue3D(c, "baja")
            o = np.array([x, cy, zs]) - 0.2 * d
            p = T.surface_point(o, d)
            T.step(1 / 20, {"izquierda": {"pos": p, "jaw": 0.0, "cautery": True}}, 1.0)
            out.append(T.excision_report()["margen_lateral_min_mm"])
        self.assertIsNotNone(out[0]); self.assertAlmostEqual(out[0], out[1], delta=1.0)
        self.assertGreater(out[0], 8.0)


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestColoresTejido(unittest.TestCase):
    def test_bronquio_distinto_de_intestino(self):
        from endotrainer.sim3d.bowel import Anastomosis3D as BowelSim
        cb = app3d.proc_cfg("uniportal"); ci = app3d.proc_cfg("anastomosis")
        B = BowelSim(cb, "baja"); I = BowelSim(ci, "baja")
        cB = B.vertex_colors(); cI = I.vertex_colors()
        ext = B.scene.k_of_v == B.scene.nr
        cart = np.array(cb["anastomosis"]["colors"]["cartilago"]); memb = np.array(cb["anastomosis"]["colors"]["membranosa"])
        self.assertTrue(np.isclose(cB[ext], cart, atol=1e-3).all(1).any())     # anillos
        self.assertTrue(np.isclose(cB[ext], memb, atol=1e-3).all(1).any())     # pared membranosa
        self.assertFalse(np.isclose(cI, cart, atol=1e-3).all(1).any())         # el intestino no tiene cartilago


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestRectoTubular(unittest.TestCase):
    def test_canal_estable(self):
        from endotrainer.sim3d.tissue import Tissue3D
        T = Tissue3D(app3d.proc_cfg("tamis"), "baja"); X0 = T.scene.X.copy()
        self.assertGreater(np.ptp(X0[:, 2]), 0.025)                       # pared curvada (canal), no losa plana
        for i in range(60):
            T.step(1 / 30, {}, i / 30)
        X = T.positions(); self.assertTrue(np.isfinite(X).all())
        d = np.linalg.norm(X - X0, axis=1); les = np.asarray(app3d.proc_cfg("tamis")["nodes"][0]["c"])
        near = np.linalg.norm(X0[:, :2] - les[:2], axis=1) < 0.02
        self.assertLess(np.percentile(d, 95), 0.01)                        # igual que la losa plana (~7 mm, bordes libres)
        self.assertLess(np.median(d[near]), 0.0025)                        # zona de la lesion: no se aplana ni colapsa



class TestMallaUniones(unittest.TestCase):
    def test_arranque_sin_inversiones_ivor_alta(self):
        """ivor_abdominal alta: un tet atrapado entre aorta, pilar dcho. y v. coronaria se volteaba al arrancar (J -1,9)."""
        try:
            import numpy as np
            from endotrainer.sim3d import backend
            backend.init(["cpu"], verbose=False)
            from endotrainer.sim3d.scene import Scene
            from endotrainer.sim3d.xpbd import XPBDSolver
            from endotrainer.sim3d.app3d import proc_cfg
        except Exception as e:
            self.skipTest(str(e))
        g = proc_cfg("ivor_abdominal"); sc = Scene(g, "alta"); s = XPBDSolver(sc, g); w = 9.0
        for _ in range(12):
            s.step(g["dt"], g["presets"]["alta"]["substeps"]); P = s.positions()[sc.T]
            w = min(w, float((np.linalg.det(np.stack([P[:, k] - P[:, 0] for k in (1, 2, 3)], -1)) / 6 / sc.vol).min()))
        self.assertGreater(w, 0.0)

    def test_tamis_reposo_sin_inversiones(self):
        """TAMIS (canal curvado): la cuerda de 3 puntos de la pared anterior cortaba la grasa doblada y los bordes
        laterales altos quedaban libres -> ~23 tets invertidos permanentes en reposo (J -5,3 en baja)."""
        try:
            import numpy as np
            from endotrainer.sim3d import backend
            backend.init(["cpu"], verbose=False)
            from endotrainer.sim3d.scene import Scene
            from endotrainer.sim3d.xpbd import XPBDSolver
            from endotrainer.sim3d.app3d import proc_cfg
        except Exception as e:
            self.skipTest(str(e))
        g = proc_cfg("tamis"); sc = Scene(g, "baja"); s = XPBDSolver(sc, g)
        for _ in range(20):
            s.step(g["dt"], g["presets"]["baja"]["substeps"])
        P = s.positions()[sc.T]
        J = np.linalg.det(np.stack([P[:, k] - P[:, 0] for k in (1, 2, 3)], -1)) / 6 / sc.vol
        self.assertEqual(int((J <= 0).sum()), 0)


class TestReposoTodos(unittest.TestCase):
    def test_reposo_sin_inversiones_todos(self):
        """Todos los procedimientos con tejido x todos los presets: 0 tets invertidos al construir y tras 10 frames
        en reposo (TAMIS media/alta/ultra tenia ~35, J -0,58; ivor_toracica 'test' 1)."""
        try:
            import numpy as np
            from endotrainer.sim3d import backend
            backend.init(["cpu"], verbose=False)
            from endotrainer.sim3d.scene import Scene
            from endotrainer.sim3d.xpbd import XPBDSolver
            from endotrainer.sim3d.app3d import proc_cfg, PROCEDURES, engine_of
        except Exception as e:
            self.skipTest(str(e))
        for proc in [p for p in PROCEDURES if engine_of(p) == "tissue"]:
            g = proc_cfg(proc)
            for pr in g["presets"]:
                with self.subTest(proc=proc, preset=pr):
                    sc = Scene(g, pr); self.assertTrue((sc.vol > 0).all())
                    s = XPBDSolver(sc, g); bad = 0
                    for _ in range(10):
                        s.step(g["dt"], g["presets"][pr]["substeps"]); P = s.positions()[sc.T]
                        J = np.linalg.det(np.stack([P[:, k] - P[:, 0] for k in (1, 2, 3)], -1)) / 6 / sc.vol
                        bad = max(bad, int((J <= 0).sum()))
                    self.assertEqual(bad, 0)
                    del s, sc
                    gc.collect()


if __name__ == "__main__":
    unittest.main()
