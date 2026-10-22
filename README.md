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

La version modular parte de la geometria del original y la mejora (ver Changelog). El original no se modifica. `docs/legacy_rebuild_prototype.py` es una reconstruccion previa que se conserva solo como referencia.

## Controles
| Tecla | Accion |
|---|---|
| 1 | Anastomosis manual (trayectoria de sutura) |
| 2 | Linfadenectomia pelvica/paraortica (iliaca, obturatriz, paraortica + vaso/nervio) |
| 3 | TAMIS (plataforma, margen, sutura de cierre) |
| 4 | VATS (estaciones 4R/4L, 7, 10/11 + estructuras hiliares) |
| 5 | VATS Uniportal (campo, anastomosis sleeve, zona de conflicto) |
| 0 | Sin overlay |
| n / b | Paso siguiente / anterior (puntos de aguja en anastomosis, pasos en los demas modos) |
| h | Mostrar/ocultar leyenda y ayuda |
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

## Codigo de colores (todos los modos)
Verde = trayectoria / zona segura · Amarillo = objetivos (puntos, estaciones, margen) · Rojo = peligro / estructura critica · Azul = referencia (plataforma, campo) · Magenta = paso actual · Gris = completado. Editable en `config.yaml` (`colors_rgb`, en RGB).

## Changelog
### 0.2.0 (version modular)
- Texto con acentos via Pillow (fuente DejaVu incluida en `endotrainer/assets/fonts/`) con contorno negro; si falta Pillow, ASCII con cv2.
- Colores por nombre semantico, conversion BGR centralizada; leyenda por modo que coincide con lo dibujado.
- Anillo de sutura TAMIS cerrado.
- Rellenos translucidos en una sola capa y un solo blend; contornos y textos nitidos encima.
- Geometria escalada al tamano del frame (referencia 1280x720), independiente de resolucion.
- Linfadenectomia = pelvica/paraortica; estaciones toracicas solo en VATS (4R/4L, 7, 10/11).
- Pasos pedagogicos con instruccion en pantalla (n/b); en anastomosis, 8 puntos numerados con el siguiente resaltado en magenta y los completados en gris.
- Leyenda/ayuda conmutable con h.
- Camara multiplataforma (auto: DSHOW/MSMF en Windows, AVFoundation en macOS, V4L2 en Linux) con reintentos y reapertura en lugar de salir.
### 0.1.0
- Prototipo original del usuario (`endotrainer_ar_prototype.py`, sin cambios) + estructura modular.
