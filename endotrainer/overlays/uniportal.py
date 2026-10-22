"""Overlay uniportal: geometria, colores y textos fieles a endotrainer_ar_prototype.py (draw_uniportal_vats_guide).
Unico cambio: textos en ASCII (cv2.putText no dibuja acentos). Dibuja in-place sobre el frame."""
import cv2
import numpy as np


def draw_uniportal_vats_guide(frame):
    """Guia para VATS Uniportal (sleeve y conflicto de instrumentos)"""
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2 + 20

    # Zona de trabajo uniportal (mas estrecha)
    cv2.ellipse(frame, (center_x, center_y), (200, 130), 0, 0, 360, (255, 160, 0), 2)
    cv2.putText(frame, "Campo uniportal", (center_x - 70, center_y - 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 1)

    # Linea de anastomosis bronquial / vascular (sleeve)
    pts = []
    for i in range(-120, 121, 8):
        x = center_x + i
        y = center_y + int(25 * np.sin(i * 0.04))
        pts.append((x, y))
    for i in range(len(pts) - 1):
        cv2.line(frame, pts[i], pts[i+1], (0, 255, 180), 2)

    # Puntos de sutura
    for i, pt in enumerate(pts[::6]):
        cv2.circle(frame, pt, 5, (0, 255, 255), -1)

    # Zona de posible conflicto de instrumentos
    cv2.rectangle(frame, (center_x - 60, center_y - 90),
                  (center_x + 60, center_y - 20), (0, 0, 255), 1)
    cv2.putText(frame, "Conflicto instrumentos", (center_x - 85, center_y - 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    cv2.putText(frame, "VATS UNIPORTAL - Sleeve", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 160, 0), 2)
    cv2.putText(frame, "Naranja: campo | Cyan: anastomosis | Rojo: zona de conflicto",
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


draw_uniportal = draw_uniportal_vats_guide
