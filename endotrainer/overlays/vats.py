"""Overlay vats: geometria, colores y textos fieles a endotrainer_ar_prototype.py (draw_vats_guide).
Unico cambio: textos en ASCII (cv2.putText no dibuja acentos). Dibuja in-place sobre el frame."""
import cv2
import numpy as np


def draw_vats_guide(frame):
    """Guia para VATS (linfadenectomia mediastinica y estructuras hiliares)"""
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2

    # Estaciones mediastinicas tipicas
    stations = [
        ((center_x - 220, center_y - 160), (center_x - 60, center_y - 40), "4R / 4L"),
        ((center_x + 40, center_y - 140), (center_x + 200, center_y - 20), "7 (Subcarinal)"),
        ((center_x - 100, center_y + 20), (center_x + 80, center_y + 140), "10 / 11"),
    ]
    colors = [(255, 120, 80), (80, 180, 255), (80, 255, 160)]

    for (p1, p2, label), color in zip(stations, colors):
        overlay = frame.copy()
        cv2.rectangle(overlay, p1, p2, color, -1)
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
        cv2.rectangle(frame, p1, p2, color, 2)
        cv2.putText(frame, label, (p1[0] + 8, p1[1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Estructuras hiliares criticas
    cv2.circle(frame, (center_x - 30, center_y - 10), 28, (0, 80, 255), 2)
    cv2.putText(frame, "PA / Bronquio", (center_x - 70, center_y - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 80, 255), 1)

    cv2.putText(frame, "VATS - Linfadenectomia mediastinica", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 180, 255), 2)
    cv2.putText(frame, "Estaciones 4 / 7 / 10-11 | Azul: estructuras hiliares",
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


draw_vats = draw_vats_guide
