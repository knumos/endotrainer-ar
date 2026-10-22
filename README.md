# Endotrainer AR

Prototipo de realidad aumentada para practica en box-trainer laparoscopico/toracoscopico. Superpone guias semitransparentes sobre el video de una camara USB. Uso: entrenamiento personal y, mas adelante, para residentes. **No es para uso clinico.**

## Instalacion
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecutar
- Prototipo original (sin modificar): `python endotrainer_ar_prototype.py` (camara en `CAMERA_INDEX` dentro del archivo; usa CAP_DSHOW, pensado para Windows; sin opciones de linea de comandos)
- Version modular (recomendada): `python main.py --camera 0` (lee `config.yaml`; arranca en modo 0 como el original)
- Sin camara: `python main.py --test` (imagen sintetica). Si la camara no abre, pasa a modo prueba automaticamente.
- Renderizar todos los modos a PNG: `python main.py --render-all out/`

Los overlays de `endotrainer/overlays/` reproducen exactamente la geometria y los colores del original (pixeles fijos, centrados en 1280x720). Unico cambio: textos sin acentos, porque `cv2.putText` los muestra como `??`. `docs/legacy_rebuild_prototype.py` es una reconstruccion previa que se conserva solo como referencia.

## Controles
| Tecla | Accion |
|---|---|
| 1 | Anastomosis manual (trayectoria de sutura) |
| 2 | Linfadenectomia (zonas 4R/Iliaca, 7/Obturatriz, 10/Paraortica + vaso/nervio) |
| 3 | TAMIS (plataforma, margen, sutura de cierre) |
| 4 | VATS (estaciones 4R/4L, 7, 10/11 + estructuras hiliares) |
| 5 | VATS Uniportal (campo, anastomosis sleeve, zona de conflicto) |
| 0 | Sin overlay |
| t | Tracking por marcador de color (solo main.py) |
| s | Captura (original: `capture_<epoch>.png` en la carpeta actual; modular: `screenshots/`) |
| q / ESC | Salir |

## Estructura
- `endotrainer/core/` camara, HUD, dibujo, loop principal
- `endotrainer/overlays/` un modulo por modo
- `endotrainer/tracking/` interfaz de tracker + tracker HSV por marcador de color
- `endotrainer/models3d/`, `endotrainer/assets/` placeholders

## Roadmap
1. Tracking de instrumentos: calibrar HSV, multiples pinzas, luego modelo ML (keypoints de punta).
2. Modelos 3D: calibracion de camara + marcadores ArUco + proyeccion de anatomia.
3. Assets precisos: zonas en JSON/PNG revisadas por cirujanos, en lugar de coordenadas fijas.
4. Metricas para residentes: tiempo, longitud de trayectoria, entradas a zonas de peligro, precision de puntos de sutura, puntuacion y registro de sesiones.

## Pendientes conocidos del original (sin corregir aun)
- Las leyendas no coinciden con algunos colores (OpenCV usa BGR): TAMIS "Amarillo: plataforma" se ve celeste y "Cyan: margen" se ve amarillo; Uniportal "Naranja: campo" se ve azul; VATS "Azul: estructuras hiliares" se ve rojo-naranja.
- Sutura de cierre TAMIS: falta el ultimo segmento (el anillo queda abierto).
- Geometria en pixeles fijos: no escala con otras resoluciones.
