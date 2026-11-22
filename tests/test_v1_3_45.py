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


# --------------------------------------------------------------------------- 2) escena SIN pinzas (falsos positivos)
def frame_sin_pinzas(w=320, h=180, cian_borde=True, verde_borde=True, cinta=None):
    """Fondo de caja + objeto verde-azulado FIJO que entra por el borde superior (como el de la LOQ) + uno verde por el
    lateral; opcionalmente una cinta cian de verdad (pareja de mordazas) en el centro."""
    img = np.full((h, w, 3), (150, 150, 150), np.uint8)
    cv2.rectangle(img, (40, 30), (w - 40, h - 30), (235, 235, 235), -1)            # hoja
    if cian_borde:                                                                  # plastico verde-azulado, con flecos
        cv2.ellipse(img, (w // 2, 0), (int(w * 0.22), int(h * 0.09)), 0, 0, 180, (150, 150, 20), -1)
        for i in range(6):                                                         # fragmentos sueltos pegados al objeto
            cv2.circle(img, (w // 2 - 50 + 20 * i, int(h * 0.09) + 4), 3, (150, 150, 20), -1)
    if verde_borde:
        cv2.rectangle(img, (w - 12, 70), (w - 1, 110), (40, 170, 40), -1)
    if cinta is not None:
        x, y = cinta
        cv2.rectangle(img, (x - 9, y - 4), (x - 3, y + 4), (190, 170, 0), -1)
        cv2.rectangle(img, (x + 3, y - 4), (x + 9, y + 4), (190, 170, 0), -1)
    return img


class SinPinzas(unittest.TestCase):
    def test_tracker_descarta_objetos_de_borde(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker
        t = ColorMarkerTracker(min_area=40, smoothing=0.0, hold_frames=0)
        for i in range(60):
            dets = t.update(frame_sin_pinzas(), max_jaw_px=60, now=i / 30)
            self.assertEqual(dets, [], i)
        self.assertGreater(t.jaw_counts["izquierda"]["descartado_borde"], 50)
        self.assertGreater(t.jaw_counts["derecha"]["descartado_borde"], 50)
        # control: sin el filtro (1.3.44) el objeto de borde SI se tomaba por la pinza izquierda
        t0 = ColorMarkerTracker(min_area=40, smoothing=0.0, hold_frames=0, jaw={"border_px": 0})
        self.assertTrue(any(d.name == "izquierda" for d in t0.update(frame_sin_pinzas(), max_jaw_px=60, now=0.0)))

    def test_cinta_real_se_sigue_detectando(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker
        t = ColorMarkerTracker(min_area=40, smoothing=0.0, hold_frames=0)
        dets = t.update(frame_sin_pinzas(cinta=(160, 100)), max_jaw_px=60, now=0.0)
        iz = [d for d in dets if d.name == "izquierda"]
        self.assertEqual(len(iz), 1); self.assertLess(abs(iz[0].x - 160) + abs(iz[0].y - 100), 4)
        self.assertEqual(t.jaw_blobs["izquierda"], 2)

    def test_sim_sin_pinzas_no_interactua_ni_puntua(self):
        import importlib.util
        if not (importlib.util.find_spec("taichi") and importlib.util.find_spec("moderngl")):
            raise unittest.SkipTest("taichi/moderngl no instalados")
        from endotrainer.sim3d import app3d
        from endotrainer.sim3d.scoring import summarize
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        try:
            sim = app3d.Sim3D(320, 180, "test", "cpu", local_cfg={"contexto": "on"}, verbose=False, procedure="colecistectomia")
        except Exception as e:  # noqa
            raise unittest.SkipTest(f"sin GL/taichi: {e!r}")
        try:
            sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {"smoothing": 0.0}, None)
            sim.mouse["enabled"] = False
            for i in range(90):
                sim.frame(frame_sin_pinzas(), i / 30)
            rep = sim.report(); d = rep["diseccion_3d"]
            self.assertEqual(sim.tracker.tips(sim.tracker.update(frame_sin_pinzas(), 60, now=4.0)), {"izquierda": None, "derecha": None})
            for k in ("agarres", "desgarros", "invasiones_zona_critica", "contactos_estructura", "energia_cerca_critica"):
                self.assertEqual(d[k], 0, k)
            self.assertEqual(d["grasa_retirada_pct"], 0.0)
            self.assertEqual(d["contexto"]["contactos"], {})
            self.assertFalse(any(sim.grasp.state.get(k) == "CERRADA" for k in ("izquierda", "derecha")))
            self.assertEqual(rep["tracking"]["deteccion_color_pct"], {"izquierda": 0.0, "derecha": 0.0})
            self.assertEqual(summarize(rep)["seguridad"], 100)
            self.assertTrue(any("borde" in w for w in rep["tracking"]["hsv_avisos"]))
        finally:
            sim.renderer.release()
