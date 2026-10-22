"""HUD. Barra de estado identica al original (abajo-izquierda) + extras discretos (FPS, ayuda, tracking)."""
import cv2

F = cv2.FONT_HERSHEY_SIMPLEX


def draw_hud(img, mode, mode_name, fps, extra=None, status_suffix="Camara USB 30 grados", show_help=True):
    h, w = img.shape[:2]
    cv2.putText(img, f"Modo: {mode_name} | {status_suffix}", (20, h - 20), F, 0.6, (255, 255, 255), 2)
    cv2.putText(img, f"FPS {fps:4.1f}", (w - 110, 30), F, 0.55, (0, 255, 0), 1)
    if extra:
        cv2.putText(img, extra, (w - 260, 55), F, 0.5, (0, 255, 0), 1)
    if show_help:
        cv2.putText(img, "1-5 modos | 0 off | t tracking | s captura | q/ESC salir",
                    (20, h - 50), F, 0.45, (200, 200, 200), 1)
    return img
