"""1.3.60 Bloque D F1 (Phys, SPEC_BLOQUE_D.md): tejido amortiguado (amort), soporte local (soporte / home_k), rigidez por
zona (zonas_rigidez) y agarre que resbala (grasp.slip). Todo en OFF por defecto: con todo en OFF el resultado es bit a bit
el de 1.3.58/1.3.59. Requiere taichi (CPU)."""
import hashlib, platform, unittest
import numpy as np
try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import app3d, backend
    backend.init(["cpu"], verbose=False)
    HAVE = True
except Exception:
    HAVE = False

DT = 1 / 60
# sha256[:16] de las posiciones (float32) tras el guion _guion() con el codigo de 1.3.59 (= 1.3.58 en fisica),
# medido en x86_64 / taichi CPU el 13-dic-2026 (diag_20261213/v1360/ref_hash.py con CODE=worktree de 6a84db9)
REF = {"pelvis": "008b0298d50f5091", "colecistectomia": "f2538be87efe4b90"}
PRE_1364 = {"grasp": {"lift_pausa_aviso": False}, "amort": {"on": False}, "soporte": {"on": False}, "retorno": {"on": False}}
ALL_OFF = {"amort": {"on": False}, "soporte": {"on": False}, "zonas_rigidez": [], "grasp": {"slip": False, "lift_pausa_aviso": False},
           "retorno": {"on": False}}   # 1.3.64: amort/soporte/retorno/lift_pausa ON por defecto (Oswaldo); la referencia 1.3.59 los pide OFF


def tissue(proc, preset, over=None):
    from endotrainer.sim3d.tissue import Tissue3D
    return Tissue3D(app3d._merge(app3d.proc_cfg(proc), over or {}), preset)


def run(t, p, jaw, n):
    for _ in range(n):
        t.step(DT, {"izquierda": {"pos": p, "jaw": jaw, "cautery": False}}, t.t + DT)


def top_vertex(t):
    x = t.positions(); vs = t._surface_verts(); W, H = t.cfg["field_m"]
    dd = np.linalg.norm(x[vs, :2] - np.array([W * 0.45, H * 0.5]), axis=1)
    cand = vs[dd < max(0.004, np.sort(dd)[8] + 1e-9)]
    return x[cand[np.argmax(x[cand, 2])]].copy()


def guion(t):
    run(t, None, None, 30)
    p0 = top_vertex(t)
    run(t, p0, "ABIERTA", 3); run(t, p0, "CERRADA", 20); run(t, p0 + np.array([0, 0, 0.01]), "CERRADA", 20)
    run(t, p0, "ABIERTA", 10)
    return hashlib.sha256(np.ascontiguousarray(t.positions(), np.float32).tobytes()).hexdigest()[:16]


def lift_release(t):
    """Agarre en el centro, levantar lift_m (8 mm) y soltar: (desplazamiento a 2r y 4r relativo, serie z del agarre (mm))."""
    run(t, None, None, 30)
    rest = t.positions().copy(); p0 = top_vertex(t)
    run(t, p0 + np.array([0, 0, 0.03]), "ABIERTA", 2); run(t, p0, "CERRADA", 70)
    x = t.positions(); ci = t.grab["izquierda"]["idx"]; vs = t._surface_verts()
    dz0 = float((x[ci, 2] - rest[ci, 2]).mean()); r = float(t.cfg["grasp"]["radius"])
    dh = np.linalg.norm(rest[vs, :2] - rest[ci, :2].mean(0), axis=1); dz = x[vs, 2] - rest[vs, 2]
    d2 = float(dz[np.abs(dh - 2 * r) < 0.0015].mean()) / dz0; d4 = float(dz[np.abs(dh - 4 * r) < 0.0015].mean()) / dz0
    zs = []
    for _ in range(60):
        run(t, p0, "ABIERTA", 1); zs.append(float((t.positions()[ci, 2] - rest[ci, 2]).mean()) * 1000)
    return dz0 * 1000, d2, d4, np.array(zs)


@unittest.skipUnless(HAVE, "taichi no disponible")
class Defectos(unittest.TestCase):
    def test_json_off(self):
        c = app3d.cfg3d()
        self.assertTrue(c["amort"]["on"]); self.assertEqual(c["amort"]["tau_s"], 0.004)      # 1.3.64: ON (Oswaldo)
        self.assertTrue(c["soporte"]["on"])
        self.assertEqual(c["soporte"]["tau_home_s"], {"fascia_hilio": 0.25, "grasa": 1.5, "bordes": 4.0})
        self.assertEqual(c["zonas_rigidez"], [])
        g = c["grasp"]
        self.assertFalse(g["slip"]); self.assertEqual((g["slip_stretch"], g["slip_s"], g["slip_frac"]), (1.65, 0.3, 0.3))
        self.assertEqual(c["tear"]["stretch"], 2.0)                    # el desgarro no cambia

    def test_home_k(self):
        from endotrainer.sim3d.xpbd import home_k
        h = DT / 14
        k = home_k([0.25, 1.5, 4.0, np.inf], h)
        np.testing.assert_allclose(k[:3], 1 - np.exp(-h / np.array([0.25, 1.5, 4.0])), rtol=1e-6)
        self.assertEqual(k[3], 0.0)


@unittest.skipUnless(HAVE, "taichi no disponible")
class OffBitABit(unittest.TestCase):
    def test_todo_off_igual_que_1_3_59(self):
        for proc in ("pelvis", "colecistectomia"):
            # 1.3.64: lift_pausa_aviso pasa a ON por defecto (aprobado por Oswaldo); el guion levanta 10 mm y la pausa actua,
            # asi que la referencia de 1.3.59 se compara con el flag explicito en OFF.
            a = guion(tissue(proc, "test", PRE_1364)); b = guion(tissue(proc, "test", ALL_OFF))
            self.assertEqual(a, b, proc)
            if platform.machine() in ("x86_64", "AMD64"):
                self.assertEqual(a, REF[proc], proc)

    def test_off_sin_home_k_en_escena(self):
        t = tissue("pelvis", "test", ALL_OFF)
        self.assertFalse(hasattr(t.scene, "home_k")); self.assertIsNone(t.solver._home_tau)
        self.assertFalse(t.solver.amort_on)
        t = tissue("pelvis", "test")                       # 1.3.64: por defecto ON
        self.assertTrue(hasattr(t.scene, "home_k")); self.assertTrue(t.solver.amort_on); self.assertTrue(t.solver.rel_on)


@unittest.skipUnless(HAVE, "taichi no disponible")
class Soporte(unittest.TestCase):
    def test_tau_por_zona_y_home_k(self):
        t = tissue("pelvis", "baja", {"soporte": {"on": True}})
        tau = t.scene.tau_home; free = ~t.scene.pinned
        self.assertEqual(set(np.unique(tau[free]).tolist()) - {0.25, 1.5, 4.0}, set())
        self.assertTrue((tau[free] == 1.5).any() and (tau[free] == 0.25).any() and (tau[free] == 4.0).any())
        run(t, None, None, 2)
        h = DT / t.substeps
        np.testing.assert_allclose(t.solver.home.to_numpy()[free], (1 - np.exp(-h / tau[free])).astype(np.float32), rtol=1e-5)

    def test_tienda_local(self):
        """Spec: desplazamiento < 50 % a 2 r_grasp y < 15 % a 4 r_grasp (amort + soporte ON, preset media)."""
        dz0, d2, d4, zs = lift_release(tissue("pelvis", "media", {"amort": {"on": True}, "soporte": {"on": True}}))
        self.assertGreater(dz0, 6.0)
        self.assertLess(d2, 0.5); self.assertLess(d4, 0.15)
        self.assertTrue(np.isfinite(zs).all())


@unittest.skipUnless(HAVE, "taichi no disponible")
class Amortiguamiento(unittest.TestCase):
    def test_menos_rebote_y_estable(self):
        """amort ON reduce el undershoot y el rebote tras soltar un levantamiento de 8 mm (y nada diverge).
        Medido en la caja (preset media, pelvis): OFF undershoot 1,52 mm / rebote 2,13 mm; tau 0,004: 1,30 / 1,69;
        tau 0,01: 0,85 / 1,34. El objetivo de la spec (< 0,3 mm, 90 % de retorno en 0,25-0,6 s) NO se alcanza con
        tau en 0,002-0,01: el retorno es de 1 frame (ver informe para Phys)."""
        # 1.3.64: retorno y soporte vienen ON por defecto; para medir solo amort se apagan (como cuando se escribio la prueba)
        AISLA_AMORT = {"retorno": {"on": False}, "soporte": {"on": False}}
        res = {}
        for name, over in (("off", {**AISLA_AMORT, "amort": {"on": False}}), ("on", {**AISLA_AMORT, "amort": {"on": True}}),
             ("max", {**AISLA_AMORT, "amort": {"on": True, "tau_s": 0.01}})):
            dz0, d2, d4, zs = lift_release(tissue("pelvis", "media", over))
            imin = int(np.argmin(zs)); res[name] = (-zs.min(), zs[imin:].max() - zs[imin])
            self.assertTrue(np.isfinite(zs).all()); self.assertLess(abs(zs[-1]), 0.5)
        self.assertLess(res["on"][0], res["off"][0]); self.assertLess(res["on"][1], res["off"][1])
        self.assertLess(res["max"][0], res["on"][0])

    def test_tau_acotado(self):
        self.assertEqual(tissue("pelvis", "test", {"amort": {"on": True, "tau_s": 1.0}}).solver.amort_tau, 0.01)
        self.assertEqual(tissue("pelvis", "test", {"amort": {"on": True, "tau_s": 0.0}}).solver.amort_tau, 0.002)


@unittest.skipUnless(HAVE, "taichi no disponible")
class RigidezPorZona(unittest.TestCase):
    def test_mult_sobre_mu_lam(self):
        z = {"min": [0.03, 0.02], "max": [0.07, 0.05], "mult": 4.0, "mat": "grasa"}
        a = tissue("pelvis", "test").scene; b = tissue("pelvis", "test", {"zonas_rigidez": [z]}).scene
        from endotrainer.sim3d.scene import zona_mask
        cent = a.X[a.T].mean(1); m = zona_mask(cent, z, a.mat)
        self.assertTrue(m.any() and (~m).any())
        np.testing.assert_allclose(b.mu[m], 4.0 * a.mu[m]); np.testing.assert_allclose(b.lam[m], 4.0 * a.lam[m])
        np.testing.assert_array_equal(b.mu[~m], a.mu[~m])


class _FX:
    def __init__(self):
        self.force_n = 0

    def force(self, *a):
        self.force_n += 1

    def grasp_ok(self, *a):
        pass


@unittest.skipUnless(HAVE, "taichi no disponible")
class Resbalon(unittest.TestCase):
    def _tirar(self, over):
        t = tissue("pelvis", "media", app3d._merge({"tear": {"stretch": 9.0, "warn_stretch": 9.0}}, over)); t.fx = _FX()
        run(t, None, None, 30); p0 = top_vertex(t)
        run(t, p0 + np.array([0, 0, 0.03]), "ABIERTA", 2); run(t, p0, "CERRADA", 2)
        n0 = len(t.grab["izquierda"]["idx"]); ns = []
        for k in range(70):
            run(t, p0 + np.array([0, 0, 0.0006 * k]), "CERRADA", 1); ns.append(len(t.grab.get("izquierda", {}).get("idx", [])))
        return t, n0, ns

    def test_resbala_30_por_ciento(self):
        t, n0, ns = self._tirar({"grasp": {"slip": True}})
        self.assertGreater(n0, 3)
        self.assertGreaterEqual(getattr(t, "slips", 0), 1); self.assertGreaterEqual(t.fx.force_n, 1)
        ev = [e for e in t.events if e["tipo"] == "resbalon"]
        self.assertTrue(ev); self.assertEqual(ev[0]["soltadas"], int(round(0.3 * n0)))
        self.assertIn(n0 - int(round(0.3 * n0)), ns)
        self.assertEqual(t.tears, 0)

    def test_off_no_resbala(self):
        t, n0, ns = self._tirar({})
        self.assertEqual(getattr(t, "slips", 0), 0); self.assertEqual(set(ns), {n0})

    def test_desgarro_tiene_prioridad(self):
        t = tissue("pelvis", "media", {"grasp": {"slip": True}}); run(t, None, None, 30); p0 = top_vertex(t)
        run(t, p0 + np.array([0, 0, 0.03]), "ABIERTA", 2); run(t, p0, "CERRADA", 2)
        for k in range(70):
            run(t, p0 + np.array([0, 0, 0.001 * k]), "CERRADA", 1)
        self.assertGreaterEqual(t.tears + getattr(t, "slips", 0), 1)


if __name__ == "__main__":
    unittest.main()
