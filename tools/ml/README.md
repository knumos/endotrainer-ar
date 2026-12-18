# tools/ml — grabación y autoetiquetado para el rastreador de instrumentos (Fase 1)

Herramientas de preparación del dataset del plan [docs/PLAN_YOLO_POSE.md](../../docs/PLAN_YOLO_POSE.md).
**No usan ni incluyen ultralytics ni ningún framework de entrenamiento**: solo OpenCV, NumPy y PyYAML. Las etiquetas se
guardan en un JSONL neutro y se convierten a **COCO-keypoints**, que leen por igual YOLO-pose, RTMPose/MMPose u otra red.
No modifican el simulador, ni `config.yaml`, ni `calibracion_pinzas.json` (solo los leen).

## Archivos

| Archivo | Qué hace |
|---|---|
| `grabar_dataset.py` | Grabación guiada con el protocolo por bloques (A–E) en pantalla. Guarda AVI MJPG crudo + JSON por toma en `ml_capturas/AAAAMMDD/`. Abre la cámara por su cuenta; no usa `session.record_video`. |
| `autoetiquetar.py` | Etiqueta puntos clave por cuadro a partir de las **fundas de color** (HSV de `tracking.markers`) y, si se ve, del **collar ArUco de 3 mm**. Escribe `*.etiquetas.jsonl`, máscaras de fundas, vistas previas de revisión y `resumen.json`. |
| `a_coco.py` | Extrae los cuadros muestreados y escribe `coco_train/val/test.json` (división **por video**). `--enmascarar p` oculta las fundas en una fracción de los cuadros de entrenamiento; `--yolo` añade el formato de texto YOLO-pose. |
| `geometria_instrumentos.json` | Medidas con vernier por instrumento (pendientes: `null`). |
| `etiquetas_comun.py` | Utilidades compartidas y definición de los puntos clave. |

## Puntos clave (orden fijo)

`punta`, `pivote`, `mordaza_A`, `mordaza_B`, `vastago_1`, `vastago_2`. Visibilidad COCO: 0 sin etiquetar, 1 oculto pero inferido, 2 visible.
Con la mordaza abierta, `punta` es el punto medio de las puntas de las dos mordazas. El gancho deja `mordaza_B` sin etiquetar.
`mordaza_A` es la del lado +perpendicular al eje mirando hacia la punta.

## Uso

```
python tools/ml/grabar_dataset.py
python tools/ml/autoetiquetar.py ml_capturas/20261218/*.avi --salida ml_trabajo/etiquetas --paso 3
python tools/ml/a_coco.py ml_trabajo/etiquetas ml_capturas/20261218/*.avi --salida ml_trabajo/dataset --enmascarar 0.5 --yolo
```

Opciones útiles de `autoetiquetar.py`: `--config` (config con los colores calibrados), `--instrumento derecha=maryland`,
`--meta toma.json` (lo escribe la grabación), `--sin-collar`, `--vistas N`.

## Cómo se etiqueta

1. **Fundas**: componentes de color de cada mano → eje del vástago buscando la línea oscura que sale del centroide de la
   funda → sentido (delante de la punta hay fondo claro; detrás del pivote sigue el vástago) → punta, pivote, puntas de
   mordaza y dos puntos del vástago.
2. **Collar** (IDs 4–7 izquierda, 8–11 derecha): pose `solvePnP` IPPE. Solo proyecta puntos 3D si
   `geometria_instrumentos.json` tiene las medidas; mientras falten, el collar no cambia la etiqueta.
3. **Calidad**: `fuerte` = funda y collar de acuerdo; `debil` = solo funda (o propagada en huecos cortos).
   Sentido ambiguo o vástago poco visible → descartado.

## Limitaciones conocidas (piloto del 18 dic 2026)

- Las grabaciones existentes (13 y 14 dic) **no muestran el collar** (ningún ID 4–11 detectado), así que todas sus
  etiquetas son `debil` (solo fundas).
- En cruces de instrumentos y mordazas muy abiertas hay etiquetas desplazadas: revisar las vistas previas y corregir a mano
  el conjunto de prueba, como dice el plan.
- Las vistas previas dibujan los puntos **solo en imágenes de revisión fuera del simulador**; nunca se dibuja un
  instrumento virtual en la aplicación.
- Solo fundas impresas en 3D y collar ArUco impreso; nada de cinta ni termocontraíble.

## English notes

`tools/ml` contains dataset recording and ArUco/sleeve auto-labeling tools for the planned instrument keypoint tracker.
They depend only on OpenCV, NumPy and PyYAML, never import ultralytics, and export framework-neutral COCO keypoints.
They do not change the simulator or any configuration file.
