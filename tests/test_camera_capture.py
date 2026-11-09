"""Captura de camara (v1.3.21). Sesion real 1.3.20 del 9 nov 2026: camara_lectura 136 ms de media (p95 145) a
1280x720 -> ~7 fps de camara; frame_3d 84 ms. FOURCC MJPG + captura en hilo con semantica de ultimo frame, sin romper
la guardia fresh/congelada de 1.3.12 (nunca se puntua dos veces el mismo frame)."""
import threading, time, unittest
from unittest.mock import Mock, patch
import numpy as np
from endotrainer.core.camera import Camera, fourcc_str


def fake_capture(n=None, period=0.01, fail_mjpg=False):
    """VideoCapture simulado: frames numerados cada `period` s; con fail_mjpg no entrega imagen si se pidio MJPG."""
    cap = Mock(); cap.isOpened.return_value = True; st = {"i": 0, "mjpg": False, "props": {}}
    def setp(p, v):
        import cv2
        st["props"][p] = v
        if p == cv2.CAP_PROP_FOURCC:
            st["mjpg"] = True
        return True
    def read():
        time.sleep(period)
        if fail_mjpg and st["mjpg"]:
            return False, None
        if n is not None and st["i"] >= n:
            return False, None
        st["i"] += 1
        return True, np.full((24, 32, 3), st["i"] % 255, np.uint8)
    cap.set.side_effect = setp; cap.read.side_effect = read
    cap.get.side_effect = lambda p: st["props"].get(p, 0)
    return cap, st


class CameraCapture(unittest.TestCase):
    def test_threaded_latest_frame_never_repeats_fresh(self):
        cap, st = fake_capture(period=0.005)
        with patch("endotrainer.core.camera.cv2.VideoCapture", return_value=cap):
            cam = Camera(width=32, height=24, backend="any", threaded=True, fourcc="MJPG")
            try:
                seen = []
                for _ in range(5):
                    f = cam.read(); self.assertTrue(cam.fresh); seen.append(int(f[0, 0, 0]))
                    time.sleep(0.03)                               # "render" lento: se descartan frames intermedios
                self.assertEqual(len(set(seen)), len(seen))        # nunca el mismo frame dos veces como fresco
                self.assertTrue(all(b > a for a, b in zip(seen, seen[1:])))
                self.assertGreater(seen[-1] - seen[0], 4)          # se salto a frames recientes
                info = cam.info(); self.assertEqual(info["formato_pedido"], "MJPG"); self.assertTrue(info["hilo"])
                self.assertIsNotNone(info["fps_captura"])
            finally:
                cam.release()

    def test_threaded_stall_returns_frozen_not_fresh(self):
        cap, st = fake_capture(n=2, period=0.002)
        with patch("endotrainer.core.camera.cv2.VideoCapture", return_value=cap):
            cam = Camera(width=32, height=24, backend="any", threaded=True, max_failures=10 ** 6); cam.wait_s = 0.05
            try:
                cam.read(); self.assertTrue(cam.fresh)
                cam.read(); self.assertTrue(cam.fresh)
                f = cam.read(); self.assertFalse(cam.fresh); self.assertEqual(cam.frame_state, "congelada")
                self.assertEqual(int(f[0, 0, 0]), 2)
            finally:
                cam.release()

    def test_mjpg_without_image_falls_back_to_driver_format(self):
        caps = [fake_capture(fail_mjpg=True)[0], fake_capture()[0]]
        with patch("endotrainer.core.camera.cv2.VideoCapture", side_effect=caps):
            cam = Camera(width=32, height=24, backend="any", fourcc="MJPG")
            cam.read(); self.assertTrue(cam.fresh); cam.release()
        import cv2
        self.assertFalse(any(c.args[0] == cv2.CAP_PROP_FOURCC for c in caps[1].set.call_args_list))

    def test_sync_default_unchanged_and_buffersize(self):
        cap, st = fake_capture()
        with patch("endotrainer.core.camera.cv2.VideoCapture", return_value=cap):
            cam = Camera(width=32, height=24, backend="any", buffersize=1)
            self.assertIsNone(cam._thread); cam.read(); self.assertTrue(cam.fresh); cam.release()
        import cv2
        self.assertEqual(st["props"].get(cv2.CAP_PROP_BUFFERSIZE), 1)
        self.assertEqual(fourcc_str(cv2.VideoWriter_fourcc(*"MJPG")), "MJPG"); self.assertIsNone(fourcc_str(0))

    def test_fourcc_set_again_after_size_and_fps(self):
        """1.3.22: DirectShow reinicia el FOURCC al cambiar el tamano (se pedia MJPG y llegaba YUY2 a 4,5 fps)."""
        import cv2
        cap, st = fake_capture()
        with patch("endotrainer.core.camera.cv2.VideoCapture", return_value=cap):
            cam = Camera(width=32, height=24, fps=30, backend="any", fourcc="MJPG"); cam.release()
        props = [c.args[0] for c in cap.set.call_args_list]
        fourcc_at = [i for i, p in enumerate(props) if p == cv2.CAP_PROP_FOURCC]
        self.assertEqual(len(fourcc_at), 2)
        self.assertLess(fourcc_at[0], props.index(cv2.CAP_PROP_FRAME_WIDTH))          # antes del tamano (como 1.3.21)
        for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS):
            self.assertGreater(fourcc_at[1], props.index(p))                          # y otra vez despues
        chk = cam.info()["fourcc_tras_tamano"]
        self.assertEqual(chk["pedido"], "MJPG"); self.assertTrue(chk["aplicado"]); self.assertEqual(chk["tras_tamano"], "MJPG")

    def test_driver_resets_fourcc_on_size_recorded(self):
        """Driver que vuelve a YUY2 al fijar el tamano y luego acepta MJPG: queda aplicado gracias al 2o intento;
        driver que nunca lo acepta: aplicado = False y formato real YUY2 en el informe."""
        import cv2
        yuy2 = cv2.VideoWriter_fourcc(*"YUY2")
        for accept_second, expect in ((True, True), (False, False)):
            cap, st = fake_capture(); st["props"][cv2.CAP_PROP_FOURCC] = yuy2; n = {"fourcc": 0}
            def setp(p, v, st=st, n=n, accept_second=accept_second):
                if p == cv2.CAP_PROP_FOURCC:
                    n["fourcc"] += 1
                    if n["fourcc"] >= 2 and not accept_second:
                        return False
                    st["props"][p] = v
                elif p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
                    st["props"][p] = v; st["props"][cv2.CAP_PROP_FOURCC] = yuy2      # reinicio DirectShow
                else:
                    st["props"][p] = v
                return True
            cap.set.side_effect = setp
            with patch("endotrainer.core.camera.cv2.VideoCapture", return_value=cap):
                cam = Camera(width=32, height=24, fps=30, backend="any", fourcc="MJPG"); cam.release()
            chk = cam.info()["fourcc_tras_tamano"]
            self.assertEqual(chk["aplicado"], expect, chk); self.assertEqual(chk["antes_del_tamano"], "MJPG")
            self.assertEqual(cam.info()["formato"], "MJPG" if expect else "YUY2")

    def test_no_fourcc_requested_no_check(self):
        cap, st = fake_capture()
        with patch("endotrainer.core.camera.cv2.VideoCapture", return_value=cap):
            cam = Camera(width=32, height=24, backend="any"); cam.release()
        self.assertIsNone(cam.info()["fourcc_tras_tamano"])


if __name__ == "__main__":
    unittest.main()
