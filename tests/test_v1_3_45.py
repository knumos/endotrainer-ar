"""1.3.45: regresiones de la sesion real de Oswaldo en la LOQ (22 nov 2026, v1.3.44-prueba).
1) Orientacion: con la hoja ArUco CANONICA (ID 0 arriba-izq.) la colecistectomia salia al reves (higado abajo, duodeno y
   colon arriba). La imagen de la hoja aqui se genera en coordenadas de la HOJA (independiente de la config) y la pose la
   calcula el registrador real (cv2.aruco + solvePnP)."""
import math
import os
import unittest

import cv2
import numpy as np

from endotrainer.sim3d import ar as AR
from endotrainer.sim3d import contexto as CX

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W_IMG, H_IMG = 1280, 720


def cfg_proc(proc="colecistectomia"):
    from endotrainer.sim3d.app3d import proc_cfg
    return proc_cfg(proc)


def imagen_hoja(cfg, girada=False, altura=0.24, tmp=None):
    """Camara cenital sobre el centro de la hoja; la hoja impresa se ve con ID 0 arriba-izq. (o girada 180)."""
    import tempfile
    tmp = tmp or tempfile.mkdtemp()
    sheet = AR.make_sheet(cfg, os.path.join(tmp, "hoja.png"), dpi=150)
    dpm = sheet.shape[1] / 0.297
    K, _ = AR.intrinsics(W_IMG, H_IMG)
    A = np.array([[1 / dpm, 0, -0.1485], [0, -1 / dpm, 0.105], [0, 0, 1]])          # pixel de la hoja -> (X der., Y arriba)
    Rs = np.diag([-1.0, -1.0, 1.0]) if girada else np.eye(3)
    M = K @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, altura]]) @ Rs @ A
    img = cv2.warpPerspective(cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR), M, (W_IMG, H_IMG), borderValue=(70, 60, 50))
    return img, K


def pose_desde_hoja(cfg, img, K):
    reg = AR.ArucoRegistrar(cfg, K, np.zeros(5), smoothing=0.0)
    assert reg.update(img), "no se detecto la hoja"
    R, t = reg.pose()
    return reg, R, t


def proyecta(K, R, t, P):
    q = (K @ (R @ np.asarray(P, float).T + t.reshape(3, 1))).T
    return q[:, :2] / q[:, 2:3]


class Orientacion(unittest.TestCase):
    def setUp(self):
        self.c = CX.aplicar(cfg_proc(), "colecistectomia")       # con contexto: higado y duodeno D2 del contexto
        self.img, self.K = imagen_hoja(self.c)
        self.reg, self.R, self.t = pose_desde_hoja(self.c, self.img, self.K)

    def _centro(self, nombre):
        o = next(o for o in self.c["contexto"] if o["nombre"].startswith(nombre))
        pr = o["primitivas"][0]
        return np.asarray(pr["c"], float) if "c" in pr else np.mean(np.asarray(pr["pts"], float), 0)

    def test_hoja_canonica_sin_aviso(self):
        self.assertEqual(self.reg.n_seen, 4)
        self.assertLess(abs(self.reg.rotation_deg), 5); self.assertIsNone(self.reg.warning)

    def test_higado_arriba_y_duodeno_abajo_con_la_hoja_canonica(self):
        hig = proyecta(self.K, self.R, self.t, [self._centro("Hígado: cara inferior")])[0]
        d2 = proyecta(self.K, self.R, self.t, [np.asarray(self.c["contexto"][[o["nombre"] for o in self.c["contexto"]].index("Duodeno D1-D2 (contexto)")]["primitivas"][1]["pts"][-1])])[0]
        colon = proyecta(self.K, self.R, self.t, [[0.15, 0.092, 0.018]])[0]                 # flexura hepatica
        self.assertLess(hig[1], d2[1] - 50, (hig, d2)); self.assertLess(hig[1], colon[1])

    def test_campo_deformable_tambien_craneal_arriba_y_lateral_a_la_izquierda(self):
        st = {s["name"]: np.asarray(s["pts"], float) for s in self.c["structures"]}
        placa = next(v for k, v in st.items() if k.startswith("Placa cística")).mean(0)    # craneal (y ~ 0)
        duo = st["Duodeno (no-go térmico)"].mean(0)                                          # caudal (y ~ 0,066)
        coledoco = next(v for k, v in st.items() if k.startswith("Conducto hepático común")).mean(0)   # medial
        p = proyecta(self.K, self.R, self.t, [placa, duo, coledoco])
        self.assertLess(p[0][1], p[1][1])                    # craneal arriba
        self.assertLess(p[0][0], p[2][0])                    # lateral (lecho, x ~ 0,1) a la izquierda del coledoco

    def test_hoja_girada_avisa(self):
        img, K = imagen_hoja(self.c, girada=True)
        reg, R, t = pose_desde_hoja(self.c, img, K)
        self.assertGreater(abs(reg.rotation_deg), 170); self.assertIn("girada", reg.warning)

    def test_vista_virtual_coincide_con_la_hoja_canonica(self):
        Rv, tv = AR.VirtualScope(self.c).pose()
        Kv, _ = AR.intrinsics(W_IMG, H_IMG)
        p = proyecta(Kv, Rv, tv, [self._centro("Hígado: cara inferior"), [0.064, 0.096, 0.0145], [0.1, 0.035, 0.02], [0.0, 0.035, 0.02]])
        self.assertLess(p[0][1], p[1][1]); self.assertLess(p[2][0], p[3][0])
        off = cfg_proc()                                                                        # sin contexto: misma optica
        self.assertEqual(off["virtual_scope"]["trocar"], self.c["virtual_scope"]["trocar"])

    def test_otros_modos_sin_giro(self):
        for proc in ("pelvis", "hemicolectomia_der", "apendicectomia", "gastrectomia_distal"):
            self.assertEqual(AR.hoja_giro_deg(cfg_proc(proc)), 0.0, proc)
        self.assertEqual(AR.hoja_giro_deg(self.c), 180.0)
        with self.assertRaises(ValueError):
            AR.hoja_giro_deg({"hoja_giro_deg": 90})

    def test_imagen_sintetica_coherente_con_la_hoja(self):
        from endotrainer.sim3d import app3d
        sim = type("S", (), {})(); sim.c = self.c; sim.K = self.K
        sheet = AR.make_sheet(self.c, os.path.join(__import__("tempfile").mkdtemp(), "h.png"), dpi=150)
        raw = app3d.synthetic_box_frame(sim, self.R, self.t.ravel(), W_IMG, H_IMG, sheet)
        reg, R, t = pose_desde_hoja(self.c, raw, self.K)
        self.assertLess(abs(reg.rotation_deg), 5)
        self.assertLess(np.abs(proyecta(self.K, R, t, [[0.05, 0.035, 0]]) - proyecta(self.K, self.R, self.t, [[0.05, 0.035, 0]])).max(), 3)


if __name__ == "__main__":
    unittest.main()
