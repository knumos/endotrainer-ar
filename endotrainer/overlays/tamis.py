"""Overlay tamis: geometria, colores y textos fieles a endotrainer_ar_prototype.py (draw_tamis_guide).
Unico cambio: textos en ASCII (cv2.putText no dibuja acentos). Dibuja in-place sobre el frame."""
import cv2
import numpy as np


def draw_tamis_guide(frame):
    """Guia para TAMIS"""
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2 + 30
    
    # Plataforma / canal anal simulado
    cv2.ellipse(frame, (center_x, center_y), (160, 100), 0, 0, 360, (255, 200, 0), 2)
    
    # Margenes de reseccion
    cv2.ellipse(frame, (center_x, center_y), (90, 55), 0, 0, 360, (0, 255, 255), 2)
    cv2.putText(frame, "Margen", (center_x + 50, center_y - 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    # Linea de sutura de cierre
    suture_pts = []
    for angle in range(0, 360, 15):
        rad = np.radians(angle)
        x = int(center_x + 70 * np.cos(rad))
        y = int(center_y + 40 * np.sin(rad))
        suture_pts.append((x, y))
    
    for i in range(len(suture_pts)):
        cv2.circle(frame, suture_pts[i], 4, (0, 255, 0), -1)
        if i < len(suture_pts) - 1:
            cv2.line(frame, suture_pts[i], suture_pts[i+1], (0, 255, 0), 1)
    
    cv2.putText(frame, "TAMIS", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
    cv2.putText(frame, "Amarillo: plataforma | Cyan: margen | Verde: cierre", 
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


draw_tamis = draw_tamis_guide
