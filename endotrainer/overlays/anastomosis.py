"""Overlay anastomosis: geometria, colores y textos fieles a endotrainer_ar_prototype.py (draw_anastomosis_guide).
Unico cambio: textos en ASCII (cv2.putText no dibuja acentos). Dibuja in-place sobre el frame."""
import cv2
import numpy as np


def draw_anastomosis_guide(frame):
    """Guia para anastomosis manual intracorporea"""
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2
    
    # Linea de sutura ideal (curva suave)
    points = []
    for i in range(-150, 151, 10):
        x = center_x + i
        y = center_y + int(40 * np.sin(i * 0.03))
        points.append((x, y))
    
    for i in range(len(points) - 1):
        cv2.line(frame, points[i], points[i+1], (0, 255, 0), 2)
    
    # Puntos de entrada/salida de aguja
    for i, pt in enumerate(points[::8]):
        color = (0, 255, 255) if i % 2 == 0 else (255, 255, 0)
        cv2.circle(frame, pt, 6, color, -1)
        cv2.putText(frame, str(i+1), (pt[0]+8, pt[1]-8), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    # Zona de tension recomendada
    cv2.rectangle(frame, (center_x - 180, center_y - 80), 
                  (center_x + 180, center_y + 80), (0, 200, 0), 1)
    
    cv2.putText(frame, "ANASTOMOSIS MANUAL", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "Verde: trayectoria ideal | Amarillo/Cyan: puntos de aguja", 
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


draw_anastomosis = draw_anastomosis_guide
