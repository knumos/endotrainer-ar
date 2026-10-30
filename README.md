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

## Controles (version modular)
| Tecla / raton | Accion |
|---|---|
| 1-5 | Anastomosis, Linfadenectomia, TAMIS, VATS, VATS Uniportal |
| 6 | Diseccion linfatica interactiva (grasa virtual que se retira con la punta) |
| 0 | Sin overlay |
| n / b | Paso siguiente / anterior |
| [ / ] | Girar el bisel de la optica de 30° (−/+15°) · r = bisel a 0 |
| l | Bloquear horizonte (contra-rota el video; overlay y alertas siguen alineados) |
| + / - | Opacidad del overlay |
| t | Tracking de instrumentos on/off (izq. = marcador cian, der. = verde) |
| k | Calibrar colores: clic izquierdo sobre el marcador izq., clic derecho sobre el der. (los valores HSV se imprimen para copiarlos a config.yaml) |
| arrastrar raton | Simula la punta (mano izquierda por defecto), sin marcadores |
| c | Reiniciar contadores (invasiones, choques, recorrido, diseccion) |
| e | Guardar resumen de sesion (JSON + PNG en `sessions/`); tambien se guarda al salir |
| h | Mostrar/ocultar leyenda y ayuda |
| s | Captura en `screenshots/` |
| q / ESC | Salir |

Prototipo original: teclas 0-5, s, q/ESC (sin cambios).

## Instrumentos y alertas
- Pega cinta de color en la punta: **cian** en la mano izquierda, **verde** en la derecha (rangos HSV en `config.yaml`, calibrables con `k`).
- Cada estructura no-go (halo rojo) tiene una banda de **aviso** (amarillo) y una **critica** (rojo); entrar en la critica cuenta una invasion (con enfriamiento para no contar dos veces el mismo toque).
- En VATS uniportal se cuenta ademas el **choque de instrumentos** (puntas a menos del 6 % del lado corto del frame).
- Distancias en unidades normalizadas (1.0 = media altura del campo), por eso funcionan igual a cualquier resolucion.

## Pruebas
`python -m unittest discover -s tests -t . -v` (hit-test = dibujo bajo cualquier bisel, escala y resolucion; alertas y enfriamiento; mascara de diseccion; tracking de dos manos; original intacto).
`python main.py --test --render-all out/` genera todos los modos y demos (alerta, choque, bisel, diseccion, resumen de sesion).

## Estructura
- `endotrainer/core/` camara, HUD, dibujo, loop principal
- `endotrainer/overlays/` un modulo por modo
- `endotrainer/core/geometry.py`, `anatomy.py`, `alerts.py`, `session.py` transformacion unica, estructuras, alertas, sesiones
- `endotrainer/tracking/` tracker HSV de dos manos
- `tests/` pruebas headless
- `docs/` vistas previas, demos y referencia
- `endotrainer/models3d/`, `endotrainer/assets/` placeholders

## Roadmap
1. Tracking de instrumentos: calibrar HSV, multiples pinzas, luego modelo ML (keypoints de punta).
2. Modelos 3D: calibracion de camara + marcadores ArUco + proyeccion de anatomia.
3. Assets precisos: zonas en JSON/PNG revisadas por cirujanos, en lugar de coordenadas fijas.
4. Metricas para residentes: tiempo, longitud de trayectoria, entradas a zonas de peligro, precision de puntos de sutura, puntuacion y registro de sesiones.

## Codigo de colores (todos los modos)
Verde = trayectoria / zona segura · Amarillo = objetivos (puntos, estaciones, margen) · Rojo = peligro / estructura critica · Azul = referencia (plataforma, campo) · Magenta = paso actual · Gris = completado. Editable en `config.yaml` (`colors_rgb`, en RGB).

## Contenido clinico a revisar
La anatomia es **esquematica y aproximada** (posiciones, trayectos y grosores elegidos para la practica en box-trainer, no anatomia real ni a escala). Revisar: relaciones de ureter / vasos iliacos / nervio obturador en el modo pelvico y el 6; posiciones de AP, bronquio, recurrente y frenico en VATS; arco no-go de pared anterior en TAMIS; textos de los pasos.

## Changelog
### 0.3.0
- Tracking HSV de dos instrumentos (cian/verde) con suavizado, retencion breve, estelas, estado por mano y recorrido por mano; calibracion con clic (`k`).
- Modelo anatomico compartido (`core/anatomy.py`): vasos, nervios, ureter, bronquio, ganglios, margenes y zonas en coordenadas normalizadas; dibujo y hit-test usan la misma transformacion (`core/geometry.py`).
- Alertas de proximidad (aviso/critico), banner, contador de invasiones por estructura con enfriamiento.
- Alerta de choque de instrumentos en uniportal (umbral relativo al frame).
- Optica de 30°: bisel por pasos de 15°, bloqueo de horizonte, dial de reloj en el HUD; video, overlay, alertas y mascara usan una sola transformacion.
- Opacidad con +/-, reinicio de contadores con c.
- Modo 6 de diseccion linfatica interactiva (grasa virtual, metricas: % zona despejada, ganglios expuestos, tiempo, invasiones, recorrido); usable con raton; demo guionizada en `--render-all`.
- Resumen de sesion JSON + PNG en `sessions/` (tecla e y al salir).
- Pruebas unitarias en `tests/`. Referencia: simulador HTML del usuario en `docs/reference/`.
- Se evitaron los fallos del simulador HTML: hit-tests sin el desplazamiento/escala del bisel, video que rota mientras el overlay solo se traslada, umbrales RGB fijos y pixeles fijos.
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
