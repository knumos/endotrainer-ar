"""EndoAnat R8: el cayado de la ácigos nace donde termina su tramo ascendente (sin volver hacia la columna)."""
import unittest


class TestCayadoAcigos(unittest.TestCase):
    def test_sin_tramo_hacia_atras(self):
        try:
            import numpy as np
            from endotrainer.sim3d.app3d import proc_cfg
        except Exception as e:   # numpy/cv2 ausentes
            self.skipTest(str(e))
        c = proc_cfg("ivor_toracica"); S = {s["name"]: np.asarray(s["pts"], float) for s in c["structures"]}
        v, arco = S["V. ácigos"], S["Cayado de la ácigos (seccionar)"]
        # el tramo ascendente termina en el inicio del cayado (continuidad)
        self.assertLess(float(np.linalg.norm(v[-1] - arco[0])), 1e-6)
        # x = posterior -> anterior: el cayado solo avanza hacia la VCS y no queda por detrás del tramo ascendente
        self.assertTrue(np.all(np.diff(arco[:, 0]) > 0))
        # (antes: el tramo final de la ácigos retrocedía de x 15 a x 0 y el cayado volvía a pasar por x 15)
        self.assertGreaterEqual(v[-1, 0], v[-2, 0] - 1e-9)
        self.assertGreaterEqual(arco[0, 0], v[-2, 0] - 1e-9)


if __name__ == "__main__":
    unittest.main()
