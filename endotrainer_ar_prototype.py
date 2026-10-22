"""
Endotrainer AR Overlay Prototype
Versión Windows + Cámara USB
Enfocado en: Anastomosis manuales, Disecciones ganglionares, TAMIS, VATS y VATS Uniportal

Controles:
- Tecla '1': Modo Anastomosis (guía de sutura)
- Tecla '2': Modo Linfadenectomía
- Tecla '3': Modo TAMIS
- Tecla '4': Modo VATS (linfadenectomía mediastínica + estructuras)
- Tecla '5': Modo VATS Uniportal (sleeve / conflicto de instrumentos)
- Tecla '0': Sin overlay (solo vídeo)
- Tecla 'q' o ESC: Salir
- Tecla 's': Guardar captura de pantalla
"""

import cv2
import numpy as np
import time

# Configuración de la cámara
CAMERA_INDEX = 0  # Cambia a 1, 2... si no detecta tu cámara USB
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

def draw_anastomosis_guide(frame):
    """Guía para anastomosis manual intracorpórea"""
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2
    
    # Línea de sutura ideal (curva suave)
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
    
    # Zona de tensión recomendada
    cv2.rectangle(frame, (center_x - 180, center_y - 80), 
                  (center_x + 180, center_y + 80), (0, 200, 0), 1)
    
    cv2.putText(frame, "ANASTOMOSIS MANUAL", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "Verde: trayectoria ideal | Amarillo/Cyan: puntos de aguja", 
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame

def draw_lymphadenectomy_guide(frame):
    """Guía para disección ganglionar"""
    h, w = frame.shape[:2]
    
    # Zonas de disección (ejemplo mediastínica / pélvica)
    zones = [
        ((w//2 - 200, h//2 - 150), (w//2 - 50, h//2 - 30), "Estación 4R / Iliaca"),
        ((w//2 + 20, h//2 - 120), (w//2 + 180, h//2 + 20), "Estación 7 / Obturatriz"),
        ((w//2 - 80, h//2 + 40), (w//2 + 100, h//2 + 160), "Estación 10 / Paraórtica"),
    ]
    
    colors = [(255, 100, 100), (100, 100, 255), (100, 255, 100)]
    for (p1, p2, label), color in zip(zones, colors):
        overlay = frame.copy()
        cv2.rectangle(overlay, p1, p2, color, -1)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        cv2.rectangle(frame, p1, p2, color, 2)
        cv2.putText(frame, label, (p1[0]+5, p1[1]+20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    
    # Estructuras críticas a preservar
    cv2.circle(frame, (w//2, h//2 - 40), 25, (0, 0, 255), 2)
    cv2.putText(frame, "Vaso / Nervio", (w//2 - 40, h//2 - 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    cv2.putText(frame, "LINFADENECTOMIA", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 255), 2)
    cv2.putText(frame, "Zonas de disección | Rojo: estructura crítica", 
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame

def draw_tamis_guide(frame):
    """Guía para TAMIS"""
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2 + 30
    
    # Plataforma / canal anal simulado
    cv2.ellipse(frame, (center_x, center_y), (160, 100), 0, 0, 360, (255, 200, 0), 2)
    
    # Márgenes de resección
    cv2.ellipse(frame, (center_x, center_y), (90, 55), 0, 0, 360, (0, 255, 255), 2)
    cv2.putText(frame, "Margen", (center_x + 50, center_y - 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    # Línea de sutura de cierre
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

def draw_vats_guide(frame):
    """Guía para VATS (linfadenectomía mediastínica y estructuras hiliares)"""
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2

    # Estaciones mediastínicas típicas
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

    # Estructuras hiliares críticas
    cv2.circle(frame, (center_x - 30, center_y - 10), 28, (0, 80, 255), 2)
    cv2.putText(frame, "PA / Bronquio", (center_x - 70, center_y - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 80, 255), 1)

    cv2.putText(frame, "VATS - Linfadenectomía mediastínica", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 180, 255), 2)
    cv2.putText(frame, "Estaciones 4 / 7 / 10-11 | Azul: estructuras hiliares",
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame

def draw_uniportal_vats_guide(frame):
    """Guía para VATS Uniportal (sleeve y conflicto de instrumentos)"""
    h, w = frame.shape[:2]
    center_x, center_y = w // 2, h // 2 + 20

    # Zona de trabajo uniportal (más estrecha)
    cv2.ellipse(frame, (center_x, center_y), (200, 130), 0, 0, 360, (255, 160, 0), 2)
    cv2.putText(frame, "Campo uniportal", (center_x - 70, center_y - 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 1)

    # Línea de anastomosis bronquial / vascular (sleeve)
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

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)  # CAP_DSHOW mejora compatibilidad en Windows
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara USB.")
        print("Prueba cambiando CAMERA_INDEX a 1 o 2.")
        return
    
    mode = 0  # 0=none, 1=anastomosis, 2=LND, 3=TAMIS, 4=VATS, 5=Uniportal
    mode_names = ["Sin overlay", "Anastomosis", "Linfadenectomía", "TAMIS", "VATS", "VATS Uniportal"]
    
    print("=== Endotrainer AR Prototype ===")
    print("Controles: 1=Anastomosis | 2=Linfadenectomía | 3=TAMIS | 4=VATS | 5=Uniportal | 0=Off | s=Screenshot | q=Salir")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error leyendo frame")
            break
        
        # Aplicar overlay según modo
        if mode == 1:
            frame = draw_anastomosis_guide(frame)
        elif mode == 2:
            frame = draw_lymphadenectomy_guide(frame)
        elif mode == 3:
            frame = draw_tamis_guide(frame)
        elif mode == 4:
            frame = draw_vats_guide(frame)
        elif mode == 5:
            frame = draw_uniportal_vats_guide(frame)
        
        # Barra de estado
        status = f"Modo: {mode_names[mode]} | Cámara USB 30°"
        cv2.putText(frame, status, (20, frame.shape[0] - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Endotrainer AR - Anastomosis / LND / TAMIS / VATS", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('1'):
            mode = 1
        elif key == ord('2'):
            mode = 2
        elif key == ord('3'):
            mode = 3
        elif key == ord('4'):
            mode = 4
        elif key == ord('5'):
            mode = 5
        elif key == ord('0'):
            mode = 0
        elif key == ord('s'):
            filename = f"capture_{int(time.time())}.png"
            cv2.imwrite(filename, frame)
            print(f"Captura guardada: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
