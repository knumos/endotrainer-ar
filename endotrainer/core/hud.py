"""HUD: modo, FPS y ayuda de teclas."""
import cv2
from endotrainer.core.drawing import *


def draw_hud(img, mode, mode_name, fps, extra=None):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 40), (30, 30, 30), -1)
    label(img, f"Modo {mode}: {mode_name}", (10, 27), C_GUIDE, 0.7, 2)
    label(img, f"FPS {fps:4.1f}", (w - 120, 27), C_SAFE, 0.6)
    if extra:
        label(img, extra, (w // 2 - 100, 27), C_INFO, 0.55)
    label(img, "1-5 modos | 0 sin overlay | t tracking | s captura | q salir", (10, h - 12), C_WHITE, 0.5)
    return img
