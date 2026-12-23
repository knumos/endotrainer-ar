"""v1.3.76: perfil_174 determinista en GPU (reduccion en serie del volumen de la vesicula), capsula_viva sin relecturas
innecesarias y P0-1 sin aviso a s = 9 mm en alta. perfil_174 sigue apagado por defecto."""
import os
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = 1.0 / 60.0


def _cfg(lc):
    from endotrainer.sim3d import contexto as CX
    from endotrainer.sim3d.app3d import proc_cfg, overrides_sim3d_gpu
    c = overrides_sim3d_gpu(proc_cfg("colecistectomia"), lc)
    if CX.pedido(lc) and CX.disponible("colecistectomia"):
        c = CX.aplicar(c, "colecistectomia", lc)
    return c


class ReduccionDeterminista(unittest.TestCase):
    def test_apagada_por_defecto(self):
        for lc in ({"contexto": "on"}, {"contexto": "off"}):
            self.assertFalse(bool((_cfg(lc).get("vesicula") or {}).get("reduccion_determinista", False)), lc)

    def test_perfil_174_la_enciende_y_explicita_manda(self):
        c = _cfg({"contexto": "on", "perfil_174": "on"})
        self.assertTrue(c["vesicula"]["reduccion_determinista"])
        c = _cfg({"contexto": "on", "perfil_174": "on", "sim3d_gpu": {"vesicula": {"reduccion_determinista": False}}})
        self.assertFalse(c["vesicula"]["reduccion_determinista"])
        c = _cfg({"contexto": "off", "perfil_174": "on"})
        self.assertFalse(bool((c.get("vesicula") or {}).get("reduccion_determinista", False)))

    def test_perfil_174_repetible_en_cpu(self):
        os.environ.setdefault("ENDOTRAINER_XH_DISCO", "0")
        import hashlib
        from endotrainer.sim3d import app3d
        hs = []
        for _ in range(2):
            sim = app3d.Sim3D(640, 360, "baja", "cpu", local_cfg={"contexto": "on", "perfil_174": "on"}, verbose=False,
                              procedure="colecistectomia")
            T = sim.tissue; hart = np.array([0.060, 0.031, 0.026])
            for f in range(80):
                tools = {}
                if f >= 10:
                    pos = hart + np.array([0.015, 0.006, 0.004]) * min(1, max(0, (f - 25) / 40))
                    tools = {"izquierda": {"pos": pos, "jaw": "ABIERTA" if f < 20 else "CERRADA", "cautery": False}}
                T.step(DT, tools, f / 60)
            h = hashlib.sha256(np.ascontiguousarray(T.positions()).tobytes() + np.ascontiguousarray(T.vesicula.x).tobytes())
            hs.append(h.hexdigest()); sim.renderer.release()
        self.assertEqual(hs[0], hs[1])


class CapsulaVivaCopiaHost(unittest.TestCase):
    def test_capsulas_iguales_a_releer(self):
        """La copia en el host no cambia el resultado: las capsulas del solver coinciden con la vesicula viva."""
        os.environ.setdefault("ENDOTRAINER_XH_DISCO", "0")
        from endotrainer.sim3d import app3d
        sim = app3d.Sim3D(640, 360, "baja", "cpu", local_cfg={"contexto": "on", "perfil_174": "on"}, verbose=False,
                          procedure="colecistectomia")
        try:
            T = sim.tissue; V = T.vesicula; hart = np.array([0.060, 0.031, 0.026])
            usados = 0
            for f in range(70):
                tools = {}
                if f >= 10:
                    pos = hart + np.array([0.015, 0.006, 0.004]) * min(1, max(0, (f - 25) / 40))
                    tools = {"izquierda": {"pos": pos, "jaw": "ABIERTA" if f < 20 else "CERRADA", "cautery": False}}
                T.step(DT, tools, f / 60)
                if getattr(V, "_cv_host_ok", False):
                    usados += 1
                    sa = T.solver.sa.to_numpy()
                    self.assertTrue(np.array_equal(sa, V._cv_host[0]))
            self.assertGreater(usados, 0)
        finally:
            sim.renderer.release()


class P01Alta(unittest.TestCase):
    def _disecar(self, preset):
        os.environ.setdefault("ENDOTRAINER_XH_DISCO", "0")
        from endotrainer.sim3d import app3d
        res = {}
        for smm in (9, 14, 20, 26, 2):
            sim = app3d.Sim3D(640, 360, preset, "cpu", local_cfg={"contexto": "on"}, verbose=False,
                              procedure="colecistectomia")
            try:
                T = sim.tissue
                duct = np.array(next(s for s in T.cfg["structures"] if s["name"].startswith("Conducto cístico"))["pts"], float)
                pts, ss = [duct[0]], [0.0]
                for i in range(len(duct) - 1):
                    for t in np.linspace(0, 1, 400)[1:]:
                        p = duct[i] + (duct[i + 1] - duct[i]) * t
                        ss.append(ss[-1] + np.linalg.norm(p - pts[-1])); pts.append(p)
                pts, ss = np.array(pts), np.array(ss) * 1000
                p = pts[int(np.argmin(np.abs(ss - smm)))]
                h0 = T.keep_fat_hits
                for dz in (0.006, 0.004, 0.003, 0.002, 0.0):
                    T.step(DT, {"izquierda": {"pos": p + [0, 0, dz], "jaw": "ABIERTA", "cautery": True}}, 10.0)
                res[smm] = (T.keep_fat_hits - h0, T.cleared_fat)
            finally:
                sim.renderer.release()
        return res

    def test_alta_sin_aviso_sobre_el_cistico(self):
        res = self._disecar("alta")
        for smm in (9, 14, 20, 26):
            self.assertGreater(res[smm][1], 0, (smm, res))
            self.assertEqual(res[smm][0], 0, (smm, res))
        self.assertGreaterEqual(res[2][0], 1, res)

    def test_zona2_max_x(self):
        from endotrainer.sim3d import contexto as CX
        self.assertEqual(CX.KEEP_FAT_P01_ZONA2_MAX_X, 0.0312)
        self.assertEqual(_cfg({"contexto": "off"}).get("keep_fat")[1]["max"][0], 0.1)


if __name__ == "__main__":
    unittest.main()
