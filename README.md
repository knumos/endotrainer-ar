# Endotrainer AR

Prototipo de realidad aumentada para practica en box-trainer laparoscopico/toracoscopico. Superpone guias semitransparentes sobre el video de una camara USB. Uso: entrenamiento personal y, mas adelante, para residentes. **No es para uso clinico.**

## Instalacion
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecutar
- Script autocontenido: `python endotrainer_ar_prototype.py --camera 0`
- Version modular: `python main.py --camera 0` (lee `config.yaml`)
- Sin camara: `--test` (imagen sintetica). Si la camara no abre, pasa a modo prueba automaticamente.
- Renderizar todos los modos a PNG: `--render-all out/`

## Controles
| Tecla | Accion |
|---|---|
| 1 | Anastomosis manual (trayectoria de sutura) |
| 2 | Linfadenectomia (zona de diseccion, estructuras criticas) |
| 3 | TAMIS (margen de reseccion) |
| 4 | VATS (estaciones mediastinicas 2R, 4R, 7, 10R, 5, 6, 8, 9) |
| 5 | VATS Uniportal (sleeve y zona de conflicto de instrumentos) |
| 0 | Sin overlay |
| t | Tracking por marcador de color (solo main.py) |
| s | Captura en `screenshots/` |
| q | Salir |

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
