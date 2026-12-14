"""1.3.61 (revision de Phys de F1): retorno guiado tras soltar (parche retorno_guiado de Phys, cfg "retorno"), ancla de
home en el reposo asentado, home_k = 0 en cabos sueltos tras _deactivate y validacion de zonas_rigidez. Todo OFF por
defecto = 1.3.60 bit a bit. Requiere taichi (CPU)."""
import platform, unittest
import numpy as np
try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import app3d, backend
    backend.init(["cpu"], verbose=False)
    HAVE = True
except Exception:
    HAVE = False
if HAVE:
    from tests.test_v1_3_60_f1 import tissue, run, top_vertex, guion, lift_release, REF, ALL_OFF, DT

RET = {"retorno": {"on": True}}


def soltar_y_medir(t, retira=True, n=60):
    """Agarre en el centro, levantar 8 mm (70 frames), soltar y RETIRAR la punta (sin tocar el tejido). Serie z media (mm)."""
    run(t, None, None, 30)
    rest = t.positions().copy(); p0 = top_vertex(t)
    run(t, p0 + np.array([0, 0, 0.03]), "ABIERTA", 2); run(t, p0, "CERRADA", 70)
    ci = t.grab["izquierda"]["idx"]; dz0 = float((t.positions()[ci, 2] - rest[ci, 2]).mean()) * 1000
    zs = []
    for k in range(n):
        if retira and k > 0:
            t.step(DT, {}, t.t + DT)
        else:
            run(t, p0, "ABIERTA", 1)
        zs.append(float((t.positions()[ci, 2] - rest[ci, 2]).mean()) * 1000)
    return t, dz0, np.array(zs), ci, p0


@unittest.skipUnless(HAVE, "taichi no disponible")
class Retorno(unittest.TestCase):
    def test_defecto_off(self):
        c = app3d.cfg3d()["retorno"]
        self.assertEqual((c["on"], c["tau_s"], c["fin_frac"]), (True, 0.12, 0.012))      # 1.3.64: ON por defecto (Oswaldo)
        t = tissue("pelvis", "test"); self.assertTrue(t.solver.rel_on)
        self.assertFalse(tissue("pelvis", "test", {"retorno": {"on": False}}).solver.rel_on)
        a = tissue("pelvis", "test", {"retorno": {"on": True, "tau_s": 9, "fin_frac": 0}}).solver
        self.assertEqual((a.rel_tau, a.rel_fin), (0.4, 0.002))

    def test_off_bit_a_bit(self):
        for proc in ("pelvis", "colecistectomia"):
            a = guion(tissue(proc, "test", {**ALL_OFF, "retorno": {"on": False}}))
            if platform.machine() in ("x86_64", "AMD64"):
                self.assertEqual(a, REF[proc], proc)
            self.assertEqual(a, guion(tissue(proc, "test", {"grasp": {"lift_pausa_aviso": False}, "amort": {"on": False}, "soporte": {"on": False}, "retorno": {"on": False}})), proc)   # 1.3.64: defaults ON (lift_pausa, amort, soporte, retorno)

    def test_undershoot_y_t90(self):
        """Spec Phys: undershoot < 0,3 mm y 90 % de retorno en 0,25-0,6 s (punta retirada). OFF: ~1,2 mm en 1 frame."""
        t, dz0, zs, ci, _ = soltar_y_medir(tissue("pelvis", "media", RET))
        self.assertGreater(dz0, 6.0)
        self.assertLess(max(0.0, -zs.min()), 0.3)
        t90 = (int(np.argmax(zs <= 0.1 * dz0)) + 1) * DT
        self.assertTrue((zs <= 0.1 * dz0).any()); self.assertTrue(0.25 <= t90 <= 0.6, t90)
        self.assertLess(abs(zs[-1]), 0.3); self.assertTrue(np.isfinite(zs).all())
        self.assertEqual(int(t.solver.rpin.to_numpy().max()), 0)       # acabado (fin_frac)

    def test_tienda_local_igual(self):
        """d2r/d4r (con la pinza cerrada) no cambian con retorno ON (solo actua tras soltar)."""
        a = lift_release(tissue("pelvis", "media", {"amort": {"on": True}, "soporte": {"on": True}, "retorno": {"on": False}}))
        b = lift_release(tissue("pelvis", "media", {"amort": {"on": True}, "soporte": {"on": True}, **RET}))
        self.assertAlmostEqual(a[0], b[0], places=6); self.assertAlmostEqual(a[1], b[1], places=6); self.assertAlmostEqual(a[2], b[2], places=6)

    def test_reagarre_cancela(self):
        t, dz0, zs, ci, p0 = soltar_y_medir(tissue("pelvis", "media", RET), retira=False, n=4)
        self.assertGreater(int(t.solver.rpin.to_numpy().sum()), 0)
        x = t.positions(); q = x[ci].mean(0)
        run(t, q, "CERRADA", 1)
        self.assertTrue(t.grab.get("izquierda"))
        sel = t.grab["izquierda"]["idx"]                 # 1.3.63 (Phys): el reagarre suelta solo las del nuevo agarre
        self.assertEqual(int(t.solver.rpin.to_numpy()[sel].max()), 0)

    def test_sin_retorno_tras_desgarro(self):
        t = tissue("pelvis", "media", app3d._merge(RET, {"tear": {"stretch": 1.3, "warn_stretch": 1.2}}))
        run(t, None, None, 30); p0 = top_vertex(t)
        run(t, p0 + np.array([0, 0, 0.03]), "ABIERTA", 2); run(t, p0, "CERRADA", 2)
        for k in range(90):
            run(t, p0 + np.array([0, 0, 0.001 * k]), "CERRADA", 1)
            if t.tears:
                break
        self.assertGreaterEqual(t.tears, 1)
        self.assertEqual(int(t.solver.rpin.to_numpy().max()), 0)
        run(t, p0 + np.array([0, 0, 0.03]), "ABIERTA", 5)
        self.assertEqual(int(t.solver.rpin.to_numpy().max()), 0)

    def test_resbalon_guia_solo_las_soltadas(self):
        t = tissue("pelvis", "media", app3d._merge({**RET, "grasp": {"slip": True}}, {"tear": {"stretch": 9.0, "warn_stretch": 9.0}}))
        run(t, None, None, 30); p0 = top_vertex(t)
        run(t, p0 + np.array([0, 0, 0.03]), "ABIERTA", 2); run(t, p0, "CERRADA", 2)
        for k in range(70):
            run(t, p0 + np.array([0, 0, 0.0006 * k]), "CERRADA", 1)
            ev = [e for e in t.events if e["tipo"] == "resbalon"]
            if ev:
                break
        self.assertTrue(ev)
        rp = t.solver.rpin.to_numpy(); held = t.grab["izquierda"]["idx"]
        self.assertGreater(int((rp > 0).sum()), 0); self.assertLessEqual(int((rp > 0).sum()), ev[0]["soltadas"])
        self.assertEqual(int(rp[held].max()), 0)


@unittest.skipUnless(HAVE, "taichi no disponible")
class HomePhys(unittest.TestCase):
    def test_ancla_reposo_asentado(self):
        """El ancla de home es el reposo asentado (sin home), no x0: en reposo no hay deriva hacia x0."""
        t = tissue("pelvis", "media", {"soporte": {"on": True}, "retorno": {"on": False}, "amort": {"on": False}})   # 1.3.64: aisla soporte
        xh = t.solver.xh.to_numpy(); x0 = t.solver.x0.to_numpy(); free = ~t.scene.pinned
        self.assertLess(float((xh[free, 2] - x0[free, 2]).mean()), 0.0)          # asentado por debajo de x0
        run(t, None, None, 90)
        self.assertLess(float(np.abs(t.positions() - xh)[free].max()), 1e-4)

    def test_off_xh_es_x0(self):
        s = tissue("pelvis", "test", {"soporte": {"on": False}}).solver      # 1.3.64: soporte ON por defecto
        self.assertIs(s.xh, s.x0)

    def test_cabos_sueltos_sin_home(self):
        t = tissue("pelvis", "media", {"soporte": {"on": True}})
        X = t.scene.X; T = t.scene.T; W, H = t.cfg["field_m"]; sp = t.scene.spacing
        cent = X[T].mean(1); c = np.array([W * 0.45, H * 0.5, X[:, 2].max() - 1.5 * sp])
        d = np.linalg.norm(cent - c, axis=1); r1 = 2.0 * sp
        isla = np.unique(T[d < r1].ravel())
        if t.scene.pinned[isla].any():
            self.skipTest("la isla toca vertices fijos")
        t._deactivate(np.nonzero((d >= r1) & (d < r1 + 2.5 * sp))[0])
        m = t.solver.home_mask
        self.assertTrue((m[isla] == 0).all())
        run(t, None, None, 2)
        self.assertTrue((t.solver.home.to_numpy()[isla] == 0).all())
        lejos = np.unique(T[t.active & (d > r1 + 6 * sp)].ravel()); lejos = lejos[~t.scene.pinned[lejos]]
        self.assertTrue((m[lejos] == 1).all())


class ZonasRigidez(unittest.TestCase):
    def test_validacion(self):
        from endotrainer.sim3d.scene import zona_rigidez_valida as v
        self.assertTrue(v({"min": [0, 0], "max": [1, 1], "mult": 3, "mat": "grasa"})[0])
        self.assertTrue(v({"c": [0, 0], "r": 1, "mat": "capa", "mult": 0.1})[0])
        self.assertFalse(v({"min": [0, 0], "max": [1, 1], "mat": "musculo"})[0])
        for m in (0, -1, 0.05, 51, "x"):
            self.assertFalse(v({"min": [0, 0], "max": [1, 1], "mult": m})[0], m)

    @unittest.skipUnless(HAVE, "taichi no disponible")
    def test_zona_invalida_ignorada(self):
        a = tissue("pelvis", "test").scene.mu
        for z in ({"min": [0, 0], "max": [1, 1], "mult": 3.0, "mat": "musculo"}, {"min": [0, 0], "max": [1, 1], "mult": 0.0}):
            np.testing.assert_array_equal(tissue("pelvis", "test", {"zonas_rigidez": [z]}).scene.mu, a)


if __name__ == "__main__":
    unittest.main()
