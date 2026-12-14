"""1.3.64: (0, Anat) duodeno/colon de contexto fuera del cono central y vesicula en el encuadre inicial (avance 0,10)."""
import unittest

import numpy as np

from endotrainer.sim3d import contexto as CX
from endotrainer.sim3d.ar import VirtualScope, intrinsics
from tests.test_v1_3_61_anat import on

W_, H_ = 1280, 720


def _vista():
    c = on(); K, _ = intrinsics(W_, H_, c["camera"]["hfov_deg"], None); R, t = VirtualScope(c).pose()
    return c, K, R, np.ravel(t)


def _px(K, R, t, P):
    cam = (R @ np.atleast_2d(P).T).T + t; q = (K @ cam.T).T
    return q[:, 0] / q[:, 2], q[:, 1] / q[:, 2], cam[:, 2]


class EncuadreAnat(unittest.TestCase):
    def test_trocar_y_avance_sin_cambiar(self):
        c = on(); v = c["virtual_scope"]
        self.assertEqual(v["trocar"], [0.05, 0.16, 0.15]); self.assertAlmostEqual(v["avance_m"], 0.10)

    def test_duodeno_y_colon_fuera_del_cono_central(self):
        """Ningun vertice de duodeno/colon de contexto dentro del circulo central (radio 40 % del alto) salvo que quede
        >= 5 mm por detras de la superficie de la grasa del triangulo (z 0,012) a lo largo del rayo."""
        c, K, R, t = _vista(); ctx = CX.Contexto(c, "test"); eye = -R.T @ t
        vistos = 0
        for nombre, off, n in ctx.rangos:
            if not (nombre.startswith("Duodeno") or nombre.startswith("Colon")):
                continue
            S = ctx.V[off:off + n]; u, w, z = _px(K, R, t, S)
            dentro = (np.hypot(u - W_ / 2, w - H_ / 2) < 0.4 * H_) & (z > 0)
            d = S - eye; s = (0.012 - eye[2]) / d[:, 2]; detras = (1 - s) * np.linalg.norm(d, axis=1) >= 0.005
            self.assertEqual(int((dentro & ~detras).sum()), 0, nombre)
            vistos += int(((u > 0) & (u < W_) & (w > 0) & (w < H_) & (z > 0)).sum())
        self.assertGreater(vistos, 0)                                    # D1 sigue en el campo (abajo)

    def test_d1_bajo_y_medial_a_la_vesicula(self):
        c, K, R, t = _vista(); ctx = CX.Contexto(c, "test")
        off, n = next((o, k) for nm, o, k in ctx.rangos if nm.startswith("Duodeno"))
        u, w, z = _px(K, R, t, ctx.V[off:off + n]); vis = (z > 0) & (u > 0) & (u < W_) & (w < H_)
        ui, wi, _ = _px(K, R, t, [0.064, 0.031, 0.021])                  # infundibulo (bolsa de Hartmann)
        mm = (w[vis].min() - wi[0]) / (W_ * 1.0) * 0.10 * 1.0            # px -> m aprox. (campo de 0,10 m ~ ancho)
        self.assertGreater(w[vis].min(), wi[0] + 150)                    # borde craneal de D1 bien por debajo
        self.assertGreater(float(np.median(u[vis])), ui[0])               # medial (a la derecha de la imagen)
        self.assertGreater(mm, 0.010)

    def test_infundibulo_y_cuerpo_en_el_campo(self):
        c, K, R, t = _vista()
        u, w, z = _px(K, R, t, [[0.064, 0.031, 0.021], [0.085, 0.017, 0.02]])
        self.assertTrue(np.all((u > 0) & (u < W_) & (w > 0) & (w < H_ * 0.55) & (z > 0)), (u, w))
