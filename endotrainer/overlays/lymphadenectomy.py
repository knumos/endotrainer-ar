"""Overlay lymphadenectomy: geometria, colores y textos fieles a endotrainer_ar_prototype.py (draw_lymphadenectomy_guide).
Unico cambio: textos en ASCII (cv2.putText no dibuja acentos). Dibuja in-place sobre el frame."""
import cv2
import numpy as np


def draw_lymphadenectomy_guide(frame):
    """Guia para diseccion ganglionar"""
    h, w = frame.shape[:2]
    
    # Zonas de diseccion (ejemplo mediastinica / pelvica)
    zones = [
        ((w//2 - 200, h//2 - 150), (w//2 - 50, h//2 - 30), "Estacion 4R / Iliaca"),
        ((w//2 + 20, h//2 - 120), (w//2 + 180, h//2 + 20), "Estacion 7 / Obturatriz"),
        ((w//2 - 80, h//2 + 40), (w//2 + 100, h//2 + 160), "Estacion 10 / Paraortica"),
    ]
    
    colors = [(255, 100, 100), (100, 100, 255), (100, 255, 100)]
    for (p1, p2, label), color in zip(zones, colors):
        overlay = frame.copy()
        cv2.rectangle(overlay, p1, p2, color, -1)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        cv2.rectangle(frame, p1, p2, color, 2)
        cv2.putText(frame, label, (p1[0]+5, p1[1]+20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    
    # Estructuras criticas a preservar
    cv2.circle(frame, (w//2, h//2 - 40), 25, (0, 0, 255), 2)
    cv2.putText(frame, "Vaso / Nervio", (w//2 - 40, h//2 - 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    cv2.putText(frame, "LINFADENECTOMIA", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 255), 2)
    cv2.putText(frame, "Zonas de diseccion | Rojo: estructura critica", 
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


draw_lymphadenectomy = draw_lymphadenectomy_guide
