"""v1.3.77: tres propuestas P0 opcionales (en 1.3.77 apagadas por defecto; desde 1.3.78 ENCENDIDAS por defecto con el contexto,
ver tests/test_v1_3_78.py. Aqui las comparaciones con el estado apagado usan las tres claves explicitas en false): vesicula.malla_dibujo_fina, render.areolar y
peritoneo.lamina_calot, y el perfil opt-in perfil_177 que las enciende juntas. Apagadas = 1.3.76 bit a bit."""
import hashlib
import os
import unittest

import numpy as np

os.environ.setdefault("ENDOTRAINER_XH_DISCO", "0")
DT = 1.0 / 60.0
HART = np.array([0.060, 0.031, 0.026])
# 1.3.78: las tres apagadas de forma explicita (= estado por defecto de 1.3.77)
OFF3 = {"sim3d_gpu": {"vesicula": {"malla_dibujo_fina": False}}, "render": {"areolar": False},
        "peritoneo": {"lamina_calot": False}}


def _cfg(lc):
    from endotrainer.sim3d import contexto as CX
    from endotrainer.sim3d.app3d import proc_cfg, overrides_sim3d_gpu
    c = overrides_sim3d_gpu(proc_cfg("colecistectomia"), lc)
    if CX.pedido(lc) and CX.disponible("colecistectomia"):
        c = CX.aplicar(c, "colecistectomia", lc)
    lr = lc.get("render") if isinstance(lc.get("render"), dict) else {}
    if "areolar" in lr:
        c["render"] = {**c["render"], "areolar": lr["areolar"]}
    return c


def _sim(lc, preset="baja"):
    from endotrainer.sim3d import app3d
    return app3d.Sim3D(320, 180, preset, "cpu", local_cfg=lc, verbose=False, procedure="colecistectomia")


def _correr(lc, pasos=50, preset="baja", disecar=False):
    sim = _sim(lc, preset)
    T = sim.tissue
    for f in range(pasos):
        tools = {}
        if f >= 8:
            pos = HART + np.array([0.012, 0.005, 0.004]) * min(1, max(0, (f - 16) / 20))
            tools = {"izquierda": {"pos": pos, "jaw": "ABIERTA" if f < 12 else "CERRADA", "cautery": False}}
        T.step(DT, tools, f / 60)
        if disecar and f == 20 and T.lamina is not None:
            c = T._centroids()
            m = (np.abs(c[:, 0] - 0.048) < 0.006) & (np.abs(c[:, 1] - 0.031) < 0.008) & T.fat & T.active
            T._deactivate(np.nonzero(m)[0])
    h = hashlib.sha256(np.ascontiguousarray(T.positions()).tobytes())
    if T.vesicula is not None:
        h.update(np.ascontiguousarray(T.vesicula.x).tobytes())
    R0, t0 = sim.scope.pose()
    raw = __import__("endotrainer.sim3d.app3d", fromlist=["x"]).synthetic_box_frame(sim, R0, t0, 320, 180)
    img = np.asarray(sim.renderer.render(raw, sim.K, R0, t0, 1.0, [], 0.96))
    hi = hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()
    return sim, h.hexdigest(), hi


class BanderasApagadas(unittest.TestCase):
    def test_version(self):
        import json
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.78")

    def test_apagadas_por_defecto(self):
        # 1.3.78: por defecto estan encendidas con el contexto; apagadas explicitamente siguen apagadas, y sin contexto siempre.
        from endotrainer.sim3d import areolar as AR, lamina_calot as LC, malla_fina as MF
        for lc in ({"contexto": "on", **OFF3}, {"contexto": "off"}, {"contexto": "on", "perfil_174": "on", **OFF3}):
            c = _cfg(lc)
            self.assertFalse(MF.malla_fina_on(c), lc)
            self.assertFalse(AR.areolar_on(c), lc)
            self.assertFalse(LC.lamina_on(c), lc)

    def test_perfil_177_solo_con_contexto_y_explicita_manda(self):
        from endotrainer.sim3d import areolar as AR, lamina_calot as LC, malla_fina as MF
        c = _cfg({"contexto": "on", "perfil_177": "on"})
        self.assertTrue(MF.malla_fina_on(c) and AR.areolar_on(c) and LC.lamina_on(c))
        c = _cfg({"contexto": "off", "perfil_177": "on"})
        self.assertFalse(MF.malla_fina_on(c) or AR.areolar_on(c) or LC.lamina_on(c))
        c = _cfg({"contexto": "on", "perfil_177": "on", "sim3d_gpu": {"vesicula": {"malla_dibujo_fina": False}},
                  "render": {"areolar": False}, "peritoneo": {"lamina_calot": False}})
        self.assertFalse(MF.malla_fina_on(c) or AR.areolar_on(c) or LC.lamina_on(c))
        c = _cfg({"contexto": "on", "perfil_174": "on"})
        self.assertFalse(bool((c.get("contexto_cfg") or {}).get("perfil_177_efectivo", False)))

    def test_perfil_177_no_cambia_perfil_174(self):
        a = _cfg({"contexto": "on", "perfil_174": "on"})
        b = _cfg({"contexto": "on", "perfil_174": "on", "perfil_177": "off"})
        self.assertEqual(a.get("vesicula"), b.get("vesicula"))


class MallaDibujoFina(unittest.TestCase):
    def test_subdivision_loop(self):
        from endotrainer.sim3d.malla_fina import MallaFina
        from endotrainer.sim3d.vesicula import icosfera
        V, F = icosfera(3)
        m = MallaFina(F)
        self.assertEqual((len(V), len(F), m.n, len(m.F4)), (642, 1280, 2562, 5120))
        p = m.posiciones(V)
        self.assertLess(np.abs(np.linalg.norm(p, axis=1) - 1.0).max(), 0.02)     # sigue sobre la esfera, mas suave
        fon = np.ones(len(F), bool); fon[:10] = False
        self.assertEqual(len(m.caras(fon)), 4 * (len(F) - 10))

    def test_off_identico_y_on_cambia_solo_el_dibujo(self):
        s0, h0, i0 = _correr({"contexto": "on", **OFF3})
        try:
            self.assertIsNone(s0.renderer.vesgl.fina)
        finally:
            s0.renderer.release()
        s1, h1, i1 = _correr({"contexto": "on", **OFF3})
        s1.renderer.release()
        self.assertEqual((h0, i0), (h1, i1))
        s2, h2, i2 = _correr({"contexto": "on", "sim3d_gpu": {"vesicula": {"malla_dibujo_fina": True}}})
        try:
            self.assertIsNotNone(s2.renderer.vesgl.fina)
            self.assertEqual(s2.tissue.vesicula.n, 642)
            self.assertEqual(h0, h2)            # la fisica no cambia
            self.assertNotEqual(i0, i2)         # el dibujo si
        finally:
            s2.renderer.release()

    def test_determinismo(self):
        a = _correr({"contexto": "on", "sim3d_gpu": {"vesicula": {"malla_dibujo_fina": True}}})
        b = _correr({"contexto": "on", "sim3d_gpu": {"vesicula": {"malla_dibujo_fina": True}}})
        a[0].renderer.release(); b[0].renderer.release()
        self.assertEqual(a[1:], b[1:])


class Areolar(unittest.TestCase):
    def test_shader_off_mismo_texto(self):
        from endotrainer.sim3d import areolar as AR
        fs = "uniform float real_on;\nvoid main(){}\n"
        self.assertIs(AR.inject_fs(fs, {"render": {}}), fs)
        self.assertIs(AR.inject_fs(fs, {"render": {"areolar": False}}), fs)

    def test_off_identico_on_cambia_imagen(self):
        s0, h0, i0 = _correr({"contexto": "on", **OFF3}); s0.renderer.release()
        s1, h1, i1 = _correr({"contexto": "on", **OFF3, "render": {"areolar": False}}); s1.renderer.release()
        self.assertEqual((h0, i0), (h1, i1))
        s2, h2, i2 = _correr({"contexto": "on", "render": {"areolar": True}})
        try:
            self.assertTrue(s2.renderer.areolar_on, s2.renderer.rd_avisos)
            self.assertEqual(h0, h2)
            self.assertNotEqual(i0, i2)
        finally:
            s2.renderer.release()

    def test_determinismo(self):
        a = _correr({"contexto": "on", "render": {"areolar": True}})
        b = _correr({"contexto": "on", "render": {"areolar": True}})
        a[0].renderer.release(); b[0].renderer.release()
        self.assertEqual(a[1:], b[1:])


class LaminaCalot(unittest.TestCase):
    def test_off_sin_objeto_e_identico(self):
        s0, h0, i0 = _correr({"contexto": "on", **OFF3})
        try:
            self.assertIsNone(s0.tissue.lamina)
            self.assertIsNone(getattr(s0.renderer, "lamgl", None))
        finally:
            s0.renderer.release()
        s1, h1, i1 = _correr({"contexto": "on", **OFF3, "peritoneo": {"lamina_calot": False}}); s1.renderer.release()
        self.assertEqual((h0, i0), (h1, i1))

    def test_on_estable_y_no_toca_la_fisica(self):
        s0, h0, i0 = _correr({"contexto": "on", **OFF3}); s0.renderer.release()
        s1, h1, i1 = _correr({"contexto": "on", "peritoneo": {"lamina_calot": True}})
        try:
            L = s1.tissue.lamina
            self.assertIsNotNone(L)
            self.assertTrue(np.isfinite(L.x).all())
            self.assertLess(float(np.abs(L.x - L.X0).max()), 0.012)
            self.assertEqual(h0, h1)            # lamina separada: tejido y vesicula iguales
            self.assertNotEqual(i0, i1)
            self.assertEqual(len(L.caras()), len(L.F))
        finally:
            s1.renderer.release()

    def test_diseccion_abre_ventana(self):
        s, _, _ = _correr({"contexto": "on", "peritoneo": {"lamina_calot": True}}, pasos=45, disecar=True)
        try:
            L = s.tissue.lamina
            self.assertGreater(L.abiertos, 0)
            self.assertLess(len(L.caras()), len(L.F))
            self.assertTrue(np.isfinite(L.x).all())
        finally:
            s.renderer.release()

    def test_determinismo(self):
        a = _correr({"contexto": "on", "perfil_177": "on"}, pasos=45, disecar=True)
        b = _correr({"contexto": "on", "perfil_177": "on"}, pasos=45, disecar=True)
        xa = a[0].tissue.lamina.x.copy(); xb = b[0].tissue.lamina.x.copy()
        a[0].renderer.release(); b[0].renderer.release()
        self.assertEqual(a[1:], b[1:])
        self.assertTrue(np.array_equal(xa, xb))


if __name__ == "__main__":
    unittest.main()
