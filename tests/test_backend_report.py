"""v1.3.9: el informe de sesion registra el backend activo y los descartados (p. ej. CUDA con kernel de prueba fallido)."""
import importlib.util
import unittest
from endotrainer.sim3d import app3d, backend


@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado (solo dependencia ausente)")
class TestBackendReport(unittest.TestCase):
    def test_report_backend_y_descartados(self):
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False)
        rep = sim.report()
        self.assertEqual(rep["backend"], backend.active())
        self.assertEqual(rep["backend_descartados"], dict(backend.ERRORS))


if __name__ == "__main__":
    unittest.main()
