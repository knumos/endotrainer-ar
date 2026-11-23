"""1.3.44: verificacion del formato real de la camara y reintentos (endotrainer/core/cam_formato.py).
Hallazgo en la LOQ (22 nov 2026, Endoskill/Medclimber, DirectShow): MJPG = 22,4 FPS; YUY2/NV12 = 2,0 FPS (~490 ms por
lectura), intermitente entre sesiones. VideoCapture FALSO con reloj simulado (sin esperas reales)."""
import os, unittest
from unittest.mock import patch
import numpy as np
import cv2

from endotrainer.core import cam_formato as CF
from endotrainer.core.camera import Camera

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MJPG, YUY2 = cv2.VideoWriter_fourcc(*"MJPG"), cv2.VideoWriter_fourcc(*"YUY2")


class Reloj:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Driver:
    """Dispositivo simulado. `acepta(secuencia_observada, n_apertura)` decide si queda MJPG. MJPG lee en 1/22,4 s y
    cualquier otro formato en 0,49 s (2 FPS), como en la LOQ. El driver informa 30 FPS."""
    def __init__(self, reloj, acepta, sin_imagen_mjpg=False):
        self.reloj, self.acepta, self.sin_imagen_mjpg = reloj, acepta, sin_imagen_mjpg
        self.aperturas = []; self.abiertos = 0

    def __call__(self, index, api, params=None):
        return FakeCap(self, params)


class FakeCap:
    def __init__(self, drv, params):
        self.drv = drv; drv.abiertos += 1
        assert drv.abiertos == 1, "DirectShow no abre dos veces el mismo dispositivo"
        self.n = len(drv.aperturas); self.ops = ["params"] if params else []
        self.p = {cv2.CAP_PROP_FOURCC: YUY2, cv2.CAP_PROP_FPS: 30.0}
        if params and drv.acepta("params", self.n):
            self.p[cv2.CAP_PROP_FOURCC] = MJPG
        drv.aperturas.append(self.ops); self.open = True

    def isOpened(self):
        return True

    def set(self, k, v):
        if k == cv2.CAP_PROP_FOURCC:
            self.ops.append("F")
        elif k == cv2.CAP_PROP_FRAME_WIDTH:
            self.ops.append("W")
            self.p[cv2.CAP_PROP_FOURCC] = YUY2               # DirectShow reinicia el formato al cambiar el tamano
        sec = "".join(self.ops)
        if k == cv2.CAP_PROP_FOURCC and self.drv.acepta(sec, self.n):
            self.p[cv2.CAP_PROP_FOURCC] = v
        return True

    def get(self, k):
        return self.p.get(k, 0)

    def read(self):
        mj = self.p[cv2.CAP_PROP_FOURCC] == MJPG
        self.drv.reloj.t += 1 / 22.4 if mj else 0.49
        if mj and self.drv.sin_imagen_mjpg:
            return False, None
        return True, np.zeros((24, 32, 3), np.uint8)

    def release(self):
        if self.open:
            self.open = False; self.drv.abiertos -= 1


def cam(drv, reloj, **kw):
    with patch("endotrainer.core.camera.cv2.VideoCapture", drv):
        return Camera(width=32, height=24, fps=30, backend="any", fourcc="MJPG", clock=reloj, **kw)


class TestCamFormato(unittest.TestCase):
    def test_mjpg_a_la_primera_sin_reintentos(self):
        r = Reloj(); drv = Driver(r, lambda sec, n: True)
        c = cam(drv, r); inf = c.info(); c.release()
        v = inf["verificacion_formato"]
        self.assertEqual(len(v["intentos"]), 1); self.assertEqual(v["secuencia_ok"], "ambos")
        self.assertEqual(inf["formato"], "MJPG"); self.assertGreater(v["fps_medido"], 20); self.assertFalse(v["lenta"])
        self.assertNotIn("aviso_formato", inf); self.assertIsNone(c.aviso_formato)

    def test_yuy2_intermitente_reintenta_y_registra_secuencia(self):
        """1a apertura queda en YUY2 (2 FPS); la 2a (params) entra en MJPG."""
        r = Reloj(); drv = Driver(r, lambda sec, n: n >= 1)
        c = cam(drv, r); inf = c.info(); c.release()
        v = inf["verificacion_formato"]
        self.assertEqual([i["secuencia"] for i in v["intentos"]], ["ambos", "params"])
        self.assertFalse(v["intentos"][0]["ok"]); self.assertIn("YUY2", v["intentos"][0]["motivo"])
        self.assertEqual(v["secuencia_ok"], "params"); self.assertEqual(inf["formato"], "MJPG"); self.assertTrue(inf["open_params"])
        self.assertEqual(drv.abiertos, 0)

    def test_solo_fourcc_despues_del_tamano_funciona(self):
        r = Reloj(); drv = Driver(r, lambda sec, n: sec == "WF")
        c = cam(drv, r); v = c.info()["verificacion_formato"]; c.release()
        self.assertEqual(v["secuencia_ok"], "despues_tamano")
        self.assertEqual([i["secuencia"] for i in v["intentos"]], ["ambos", "params", "antes_tamano", "despues_tamano"])

    def test_sigue_lenta_tras_3_reintentos_aviso(self):
        r = Reloj(); drv = Driver(r, lambda sec, n: False)
        c = cam(drv, r); inf = c.info(); c.release()
        v = inf["verificacion_formato"]
        self.assertEqual(len([i for i in v["intentos"] if not i.get("reapertura_mejor")]), 4)    # 1 + 3 reintentos
        self.assertTrue(v["lenta"]); self.assertIsNone(v["secuencia_ok"])
        self.assertIn("CÁMARA LENTA", c.aviso_formato); self.assertIn("YUY2", c.aviso_formato)
        self.assertEqual(inf["aviso_formato"], c.aviso_formato)
        self.assertLess(v["fps_medido"], 3); self.assertIsNotNone(c.cap)       # sigue funcionando (lenta), no se cierra
        self.assertEqual(drv.abiertos, 0)

    def test_mjpg_pero_lenta_tambien_reintenta(self):
        """Formato correcto pero FPS < 50 % de los del driver: tambien es fallo."""
        f = CF.evaluar("MJPG", "MJPG", 9.0, 30.0, 30)
        self.assertFalse(f[0]); self.assertIn("9.0 FPS", f[1])
        self.assertTrue(CF.evaluar("MJPG", "MJPG", 22.4, 30.0, 30)[0])
        self.assertTrue(CF.evaluar("MJPG", "MJPG", 22.4, None, 30)[0])
        self.assertFalse(CF.evaluar("MJPG", "YUY2", 22.4, 30.0, 30)[0])

    def test_reintentos_configurables_y_off(self):
        r = Reloj(); drv = Driver(r, lambda sec, n: False)
        c = cam(drv, r, reintentos_formato=1); v = c.info()["verificacion_formato"]; c.release()
        self.assertEqual(len([i for i in v["intentos"] if not i.get("reapertura_mejor")]), 2)
        r = Reloj(); drv = Driver(r, lambda sec, n: False)
        c = cam(drv, r, verificar_formato=False); inf = c.info(); c.release()
        self.assertNotIn("verificacion_formato", inf); self.assertEqual(len(drv.aperturas), 1)   # comportamiento 1.3.43

    def test_sin_imagen_con_mjpg_respaldo_sin_formato(self):
        r = Reloj(); drv = Driver(r, lambda sec, n: n == 0, sin_imagen_mjpg=True)
        c = cam(drv, r); inf = c.info(); c.release()
        self.assertTrue(inf["fourcc_tras_tamano"]["sin_imagen_con_formato"]); self.assertEqual(len(drv.aperturas), 2)
        self.assertNotIn("F", drv.aperturas[1])

    def test_sin_fourcc_no_verifica(self):
        r = Reloj(); drv = Driver(r, lambda sec, n: True)
        with patch("endotrainer.core.camera.cv2.VideoCapture", drv):
            c = Camera(width=32, height=24, backend="any", clock=r)
        self.assertIsNone(c.formato_verificacion); c.release()

    def test_diag_camara_metodo_simulador(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("diag_camara", os.path.join(ROOT, "tools", "diag_camara.py"))
        D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
        r = Reloj(); drv = Driver(r, lambda sec, n: n >= 1)
        row = D.probe(1, "dshow", "MJPG", "32x24", secs=0.0, warmup=0, capture_cls=drv, method="simulador", clock=r)
        self.assertEqual((row["metodo"], row["secuencia"], row["intentos"], row["formato_real"]), ("simulador", "params", 2, "MJPG"))
        self.assertIn("secuencia", D.COLS)
        r = Reloj(); drv = Driver(r, lambda sec, n: False)
        row = D.probe(1, "dshow", "MJPG", "32x24", secs=0.0, warmup=0, capture_cls=drv, method="simulador", clock=r)
        self.assertIn("CÁMARA LENTA", row["aviso"]); self.assertEqual(row["formato_real"], "YUY2")

    def test_hud_muestra_aviso(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn('"aviso_formato"', src)


if __name__ == "__main__":
    unittest.main()
