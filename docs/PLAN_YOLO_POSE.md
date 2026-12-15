# Plan: rastreador de instrumentos con YOLO-pose (ML)

Estado: **PLAN aprobado por Oswaldo el 15 dic 2026; implementación a partir del viernes 18 dic 2026** (tras el reinicio del límite semanal, 1:13 am, hora de Ciudad de México). Este documento no contiene código: solo el diseño, el protocolo de grabación, los criterios de aceptación y los riesgos.

## English summary

Goal: add an optional ML keypoint tracker (YOLO-pose class model) that detects, per instrument, the tip, jaw pivot, both jaw tips and two shaft points, even when the colored sleeve/ArUco collar is hidden, and fuses it with the existing color + ArUco pipeline as a fallback. Target: at least 100 fps of inference throughput on the Lenovo LOQ (RTX 5060 Laptop, 8 GB) through ONNX Runtime/TensorRT (the camera itself is 30 fps; the point is a tiny per-frame cost).

Phases: (0) smoke test and pilot on existing recordings, (1) recording tool with automatic labeling from the ArUco collar and the color sleeves (plus marker-masking augmentation) and a 10–15 min capture protocol, (2) dataset QA and training on the LOQ GPU, (3) integration behind a new flag that defaults OFF and is bit-identical to OFF, validated by replay on the LOQ (in C:\Users\natan\et_bench only) against the current tracker.

Decision needed from Oswaldo: licensing. Ultralytics YOLO is AGPL-3.0, while this repository is "all rights reserved, visible for reference". Alternatives: RTMPose/MMPose (Apache-2.0) or a small own heatmap network. The dataset format is framework-neutral, so the choice can be made after the first prototype, but before publishing any weights.

Hard rules kept: no virtual or drawn instrument in any form (the ML output only feeds tracking and the existing invisible occluder), no tape or heat-shrink markers, protected constants untouched, new CSV columns only at the end, CRLF in .bat files, no C++ rewrite.

---

## 1. Resumen y decisión pendiente

| Fase | Qué se hace | Quién | Esfuerzo estimado |
|---|---|---|---|
| 0 | Prueba de humo (GPU Blackwell, ONNX) y piloto con grabaciones que ya existen | Eneri (LOQ) | 0,5 día |
| 1 | Herramienta de grabación + autoetiquetado; Oswaldo graba 10–15 min | Eneri + Oswaldo | 1 día de código + ~1,5 h de Oswaldo |
| 2 | Dataset, control de calidad, entrenamiento en la GPU de la LOQ | Eneri + Oswaldo (revisar ~150 cuadros) | 1–2 días |
| 3 | Integración con bandera APAGADA, fusión y validación por repetición | Eneri | 2–3 días |

**Decisión que necesita Oswaldo (sección 7.3):** ultralytics es AGPL-3.0 y el repositorio es "todos los derechos reservados, visible como referencia". Recomendación: prototipar con ultralytics (rápido) pero **no publicar pesos ni código de ultralytics en el repositorio** hasta que decida entre (A) quedarse con ultralytics solo para uso personal, (B) licencia comercial de Ultralytics, (C) reentrenar el mismo dataset con RTMPose (Apache-2.0) o (D) una red propia pequeña. Si el repositorio se va a mostrar o compartir con residentes, mi recomendación es **C**.

## 2. Punto de partida (lo que ya existe)

Leído para este plan (sin ejecutar nada pesado):

- **Interfaz**: `endotrainer/tracking/base.py` ya define `InstrumentTracker.update(frame) -> [TipDetection]` y anota "Futuro: ML (YOLO/keypoints)". Hay un lugar natural para un tracker nuevo.
- **Tracker de color**: `tracking/color_marker.py` (`ColorMarkerTracker`): una o dos fundas de color HSV por mano ("izquierda"/"derecha"), punta distal por PCA/vástago, `jaw_mode` (dos | fusion | retenida | agotada), `opening` en px, `hold_frames` (protegido) y filtro One Euro (`tracking/filters.py`). Es la fuente de verdad actual de la punta 2D.
- **ArUco**: la hoja (IDs 0–3) da la pose de la cámara; el **collar** de cada pinza (`sim3d/ar.py`, `CollarTracker`; IDs 4–7 izquierda y 8–11 derecha, marcador de 3 mm sobre vástago de 5 mm, `solvePnP` IPPE) da posición 3D y eje del vástago cuando se ve.
- **Visión en hilo**: `tracking/vision_worker.py` y `Sim3D.vision_stage/_vision` (`sim3d/app3d.py`) hacen reescalado → pose ArUco → color HSV → collar → GraspMonitor → calidad → eje del vástago. Es el sitio donde correría la inferencia ML sin tocar el hilo principal (física Taichi + render).
- **Vástago**: `tracking/shaft.py` (`ShaftEstimator`, `estimate_entry`) estima la entrada del instrumento desde la imagen; hoy es la parte más frágil ("los vástagos casi no se ven").
- **Profundidad**: `_tip_depth` (área del blob y `marker_mm`/`k_fusion` de `calibracion_pinzas.json`) y `DepthSnap` (snap a la superficie con histéresis, 1.3.70).
- **Oclusión de la pinza real**: `sim3d/oclusion.py` (`oclusion_pinza`): un oclusor **invisible** (cápsula de vástago + mordazas) decide dónde se ven los píxeles reales de la cámara sobre el tejido virtual. No dibuja ningún instrumento.
- **Calibración**: `calibracion_pinzas.json` (por mano: `marker_mm`, `k_fusion`, referencia de mordaza, alineación). La escribe y la lee la calibración guiada (tecla `c`); este plan no la modifica.
- **Grabación y repetición**: `core/recorder.py` (AVI MJPG crudo a resolución nativa + JSONL por cuadro con `blobs`, `apertura_px`, `mordazas`, `held`, `pinza`, `aruco`) y `tools/replay_sim.py` (simulador completo sin render, `--set clave=valor`, `--out`, `--trace`) / `tools/replay_video.py`. Es la base de la validación.
- **Dependencias**: `requirements.txt` solo tiene OpenCV, NumPy, PyYAML y Pillow. Nada de ML todavía.

Limitación de fondo (importante para no prometer de más): con **una sola cámara** el modelo entrega 2D. La profundidad seguirá viniendo del pipeline actual (área de funda, collar, DepthSnap). El ML reduce los huecos de detección y el temblor 2D, y mejora el eje del vástago; no inventa profundidad.

## 3. Objetivo y criterios de aceptación

Detectar por instrumento, aunque la funda o el collar estén tapados: **punta**, **pivote de la mordaza**, **punta de cada mordaza** y **dos puntos del vástago**, y fusionarlo con el pipeline de color/ArUco como respaldo.

Criterios (todos medidos por repetición en la LOQ, sección 6):

1. **Rendimiento**: inferencia ≥ 100 fps sostenidos (≤ 10 ms por cuadro; meta ≤ 6 ms p95) con ONNX Runtime CUDA o TensorRT FP16, medido **con la simulación corriendo** (Taichi + render comparten la GPU de 8 GB). La cámara es de 30 fps: el objetivo es que el costo por cuadro sea mínimo, no producir más cuadros. Estimación a confirmar en la Fase 0, no un dato.
2. **Precisión** sobre el conjunto de prueba etiquetado a mano: error mediano de la punta ≤ 4 px y p95 ≤ 12 px a 1280×720; PCK@0,05 (relativo a la diagonal del instrumento) ≥ 90 % en punta y pivote, ≥ 80 % en puntas de mordaza.
3. **Robustez**: en cuadros con funda/collar tapados, disponibilidad de punta ≥ 90 % (hoy esos cuadros pasan a `retenida`/`agotada`).
4. **Sin regresión**: con la bandera encendida, no empeora la tasa de detección, el temblor ni los eventos del ejercicio frente al tracker actual en las mismas grabaciones.
5. **APAGADA = bit a bit idéntica** a la versión anterior (salida, JSONL, CSV, dorado). Sin importar `onnxruntime` ni cargar pesos cuando está apagada.

## 4. Diseño del modelo

- **Un modelo, clase = tipo de instrumento** (`pinza_agarre`, `maryland`, `tijera`, `gancho`). El modelo **no** decide mano izquierda/derecha: la mano la asigna el pipeline actual (continuidad con la punta previa, ID del collar, color) para no depender de la posición.
- **6 puntos clave** (formato COCO con visibilidad: 0 no etiquetado, 1 oculto pero inferido, 2 visible): `punta` (extremo distal con la mordaza cerrada), `pivote`, `mordaza_A` (móvil), `mordaza_B` (fija), `vastago_1` (≈ 30 mm detrás del pivote), `vastago_2` (≈ 60 mm). El gancho solo tiene una mordaza (`mordaza_B` sin etiquetar, v = 0).
- **Resolución**: empezar con `yolo11n-pose`/`yolov8n-pose` a 640 y comparar con 960. Las puntas de mordaza miden pocos píxeles en 1280×720; si 640 no alcanza, el plan B es **dos etapas** (detector + recorte de ~192×192 para los puntos finos), que es justo el esquema de RTMPose.
- **Sin volteo horizontal** al aumentar datos (evita intercambiar mordaza A/B y mantener tablas de simetría).
- El modelo vive detrás de una interfaz mínima (cargar, inferir, devolver puntos + confianza). Ultralytics, ONNX Runtime o RTMPose quedan intercambiables: el dataset es formato COCO-keypoints neutro.

## 5. Fase 0 — prueba de humo y piloto (0,5 día, viernes 18)

Todo en `C:\Users\natan\et_bench` (subcarpeta nueva, p. ej. `ml0`); nunca en su instalación ni en su `config.yaml`.

1. **Humo de GPU**: la RTX 5060 Laptop es Blackwell (sm_120): hace falta PyTorch con CUDA 12.8 o más reciente y TensorRT/ONNX Runtime con soporte sm_120. Comprobar que entrena un paso, exporta a ONNX y que ONNX Runtime CUDA corre. Si algo falla aquí, mejor saberlo antes de que Oswaldo grabe nada.
2. **Piloto gratis**: las grabaciones existentes (AVI crudo + JSONL de sesiones previas, p. ej. 20261213_130354_1) ya traen blobs y apertura por cuadro. Autoetiquetar 1–2 sesiones, entrenar 20 épocas y ver si la idea funciona antes de pedirle tiempo a Oswaldo. Sirve también para afinar la herramienta de la Fase 1.
3. **Línea base de latencia**: medir con `perf_bench` el costo por paso actual en la LOQ (referencia del 15 dic: 19 ms promedio, 26 ms p95) para tener contra qué comparar.
4. Confirmar que la LOQ conectada a corriente y con el **modo de conservación en 80 %** sin cambios (no se toca ningún ajuste de batería); entrenar con el simulador cerrado.

## 6. Fase 1 — grabación con autoetiquetado

### 6.1 Herramientas nuevas (carpeta `tools/ml/`, no tocan el simulador)

- `grabar_dataset.py`: graba AVI MJPG crudo (1280×720, 30 fps, igual que el recorder) con un guion en pantalla (bloques de la sección 6.3) y un `.json` por toma (instrumento por mano, tipo de bloque, iluminación). Abre la cámara por su cuenta y **lee** `config.yaml` y `calibracion_pinzas.json` (solo lectura) para K, distorsión y calibración. No usa `session.record_video`, así que no hay que cambiar su configuración.
- `autoetiquetar.py`: por cada cuadro calcula los puntos clave con **dos fuentes independientes** y los acepta solo si concuerdan:
  1. **Collar ArUco**: pose del marcador (`CollarTracker`) → eje 3D del vástago → proyección de `pivote`, `punta`, `vastago_1/2` con la geometría conocida del instrumento (`geometria_instrumentos.json`).
  2. **Fundas de color**: punta distal y puntas de mordaza desde los blobs del tracker actual (`ColorMarkerTracker`, mismo código que ya usa la repetición).
  - Aceptación: las dos fuentes difieren ≤ 6 px en la punta y el collar tiene reproyección baja y es frontal; si no, el cuadro se descarta o se etiqueta solo con la fuente fiable y se marca como "débil".
  - **Tramos con marcador tapado** ≤ 5 cuadros: se propagan con el eje del vástago y la longitud calibrada y se marcan v = 1; más largos, se descartan (no se etiqueta por adivinar).
- `geometria_instrumentos.json`: por tipo de instrumento, distancia del plano del collar al pivote, longitud pivote→punta y espaciado de los puntos del vástago, en mm. **Oswaldo los mide una vez con vernier** (4 instrumentos × 3 medidas); queda en el repositorio como dato, sin información personal.
- `enmascarar.py` (aumento clave): para que el modelo aprenda **sin** marcadores, en entrenamiento se hace, con probabilidad 0,5 por cuadro: (a) recolorear la funda (máscara HSV dilatada → desaturar y ajustar brillo conservando los brillos especulares) y (b) borrar los cuadros del collar con `cv2.inpaint` sobre el cuadrilátero dilatado. Además se pegan **oclusores** aleatorios (parches de tejido/gasa/grasa del propio pad) sobre la punta y se baja la visibilidad a 1 donde quedan cubiertos (se conoce la posición exacta).

### 6.2 Reglas de marcadores

- Solo **fundas impresas en 3D y el collar ArUco impreso** ya diseñados (`tools/fundas_mordaza`, `docs/imprimir/collar_pinzas_aruco.pdf`). **Sin cinta ni termocontraíble**, ni para etiquetar ni para mejorar la detección.
- No se agrega ningún marcador nuevo ni se dibuja nada sobre el instrumento. El modelo aprende a encontrar el instrumento real; **jamás** se renderiza un instrumento virtual con sus salidas.

### 6.3 Protocolo de captura para Oswaldo (10–15 min en total, ~1,5 h con preparación)

Preparación (una vez, ~15 min): cámara fija en su posición habitual, **foco y exposición manuales** (sin automático), hoja ArUco A4 visible, calibración guiada de las dos manos (tecla `c`) antes de grabar, y medir con vernier la geometría de los 4 instrumentos. Tomas de **≤ 2 min** (archivos pequeños; si falla una, se repite solo esa). Sin rostros ni personas en cuadro y sin pacientes ni material clínico real.

| Bloque | Qué grabar | Min |
|---|---|---|
| A. Limpio, marcadores visibles | Cada instrumento (agarre, Maryland, tijera, gancho) en ambas manos: barrido lento por todo el campo, abrir/cerrar cada ~3 s, giro del vástago ±90°, acercar a ~3 cm del lente y llevar hasta la hoja, inclinaciones extremas, entrar y salir del campo | 4 |
| B. Con tejido que tapa | Mismo repertorio con el pad/tejido, gasa y grasa simulada tapando parcialmente la punta, el collar o la funda; punta detrás y debajo del tejido; sujetar y levantar tejido | 4 |
| C. Dos instrumentos | Ambas manos a la vez, cruzándose y tapándose entre sí; transferencia de una ficha de mano a mano | 2 |
| D. **Sin marcadores** (conjunto de prueba real) | Instrumentos **sin funda ni collar**, movimientos del bloque A y B, para medir la brecha entre el enmascarado artificial y la realidad | 2,5 |
| E. Luz | Repetir ~20 s de A con luz LED coaxial al 50 %, al 100 % (reflejos fuertes) y con luz de cuarto encendida/apagada (se reparte dentro de los bloques) | 1,5 |
| **Total** | | **≈ 14** |

Entrega: carpeta `ml_capturas/AAAAMMDD/` en la LOQ (los videos **no** se suben a git; `.gitignore` lo cubre). Si Oswaldo prefiere, A y B se pueden grabar en dos días distintos.

## 7. Fase 2 — dataset, entrenamiento y licencia

### 7.1 Dataset y control de calidad

- De ~14 min a 30 fps salen ~25 000 cuadros; se toma 1 de cada 3, se filtra por la aceptación de la sección 6.1 y se espera conservar ~3 000–5 000 cuadros etiquetados, más los aumentos.
- **Separar por toma, nunca por cuadro**: entrenamiento / validación / prueba por archivo de video (cuadros vecinos casi idénticos inflarían las métricas).
- **Conjunto de prueba a mano (~150–200 cuadros)**: del bloque D (sin marcadores) y B (tapado). El modelo propone y **Oswaldo corrige** los puntos en una herramienta de etiquetado (CVAT o Label Studio, ambas de código abierto): ~60 min. Es la única métrica que no está sesgada por el autoetiquetado, así que es obligatoria.
- QA automático: histograma de longitudes pivote→punta por instrumento (detecta etiquetas fuera de rango), cuadros descartados por motivo, ejemplos con los puntos dibujados **solo en imágenes de revisión fuera del simulador** (nunca como overlay en la aplicación).

### 7.2 Entrenamiento

- **Dónde**: GPU de la LOQ (RTX 5060 Laptop, 8 GB) con el simulador cerrado, en `C:\Users\natan\et_bench\ml*`. La caja de Eneri no tiene GPU y no se usa para entrenar.
- Modelos candidatos: `yolo11n-pose` y `yolov8n-pose`, ~100 épocas, imgsz 640 y 960, datos con aumento fotométrico (brillo, reflejos, desenfoque de movimiento, JPEG) y de oclusión. Estimado 20–60 min por corrida; se espera una decena de corridas en total.
- Exportar a **ONNX** (FP16) y, si compensa, a **TensorRT**; preferir ONNX Runtime CUDA como camino por defecto (menos dependencias frágiles que TensorRT en Windows/Blackwell).
- Estas dependencias van en `requirements-ml.txt` (solo inferencia: `onnxruntime-gpu`) y las de entrenamiento fuera del repositorio. **Ninguna** entra en `requirements.txt`; Oswaldo instala la de inferencia a mano (una línea de `pip`) cuando quiera probar; nada de esto lo hace `actualizar.bat`.

### 7.3 Licencia (decisión de Oswaldo)

Ultralytics (YOLOv8/YOLO11) se distribuye bajo **AGPL-3.0** (con licencia empresarial de pago). Este repositorio es "Todos los derechos reservados; visible como referencia", que no es compatible con incorporar ni distribuir código AGPL dentro de él, y Ultralytics considera derivados los pesos entrenados con su código. Uso estrictamente personal en la LOQ no obliga a publicar nada, pero **sí importa si el repositorio se muestra, se comparte con residentes o se publican pesos**.

| Opción | Licencia | Pros | Contras |
|---|---|---|---|
| A. Ultralytics solo uso personal | AGPL-3.0 | Más rápido, buen ecosistema; sin costo | Los pesos no se pueden publicar/compartir con confianza; no meter su código en el repo |
| B. Licencia empresarial Ultralytics | Comercial | Sin restricción | De pago; innecesario para un proyecto personal |
| C. **RTMPose / MMPose** (con `rtmlib` para inferir por ONNX sin MMCV) | Apache-2.0 | Limpio para publicar; esquema de dos etapas bueno para puntos finos | Entrenar con MMPose es más pesado de instalar en Windows/Blackwell; más trabajo |
| D. Red propia de mapas de calor (ResNet pequeña/PyTorch + ONNX) | BSD / propia | Control total, licencia sencilla | Más ingeniería y ajuste |

**Recomendación**: prototipo con A (para saber si la idea funciona, Fases 0–2); si el repositorio va a mostrarse o compartirse, reentrenar con **C** el mismo dataset antes de publicar pesos. Mientras no decida, no se confirma ningún modelo en el repositorio. Los pesos finales (~6 MB) también requieren su decisión de si viajan en git (para que `actualizar.bat` los baje) o se entregan aparte.

## 8. Fase 3 — integración (bandera APAGADA)

### 8.1 Bandera y modos

- Nueva clave `tracking.ml_pose` con `enabled: false` por defecto. Cambiar el defecto requiere la aprobación **propia** de Oswaldo (la palabra de un agente no cuenta).
- Modos: `sombra` (corre y solo registra; no influye en el seguimiento: sirve para validar en vivo sin riesgo), `respaldo` (solo actúa cuando el color/collar falla) y `fusion` (combina siempre).
- Código nuevo en `endotrainer/tracking/ml_pose.py` (clase `MLPoseTracker(InstrumentTracker)`); `vision_stage` lo invoca después del tracker de color **solo si la bandera está encendida**. Con la bandera apagada: no se importa `onnxruntime`, no se cargan pesos, no se crean claves nuevas en el JSONL ni columnas en el CSV, y un test compara la salida contra el dorado.
- Corre en el hilo de visión (`VisionWorker`) con su propio contexto de ONNX Runtime; nunca en el hilo principal (que lleva física y render).

### 8.2 Reglas de fusión

1. **Asignación a manos**: cada detección ML se asigna a izquierda/derecha por continuidad con la punta previa, el ID del collar (4–7 / 8–11) y el color, con histéresis; si hay ambigüedad, no se usa.
2. **Color manda si está sano**: con `jaw_mode` en `dos`/`fusion` y de acuerdo con el ML (≤ umbral de px), se conserva el valor del color; el ML solo se registra.
3. **ML rescata**: con `jaw_mode` en `retenida`/`agotada` o sin blob, se usa la punta del ML si su confianza supera el umbral. Esto actúa sobre la **salida** del tracker, sin cambiar la lógica interna de `hold_frames` (constante protegida; su semántica no se toca).
4. **Desacuerdo sostenido** (> N cuadros fuera del umbral): gana el de mayor confianza y se cuenta como evento de calidad en `TrackingQuality`.
5. **Suavizado**: One Euro (`tracking/filters.py`) con parámetros propios; `min_cutoff` más bajo cuando la confianza es baja. Sin saltos al cambiar de fuente (empalme corto).
6. **Apertura**: la distancia mordaza_A–mordaza_B del ML alimenta `opening` solo cuando el color no la tiene (`retenida`), con la misma calibración por mano.
7. **Profundidad**: el ML no da Z. Sin funda visible se mantiene la última profundidad válida, se usa `dist_m` del collar si se ve y `DepthSnap` a la superficie. Extensión opcional (3b): profundidad por longitud aparente pivote→punta, calibrada por instrumento; solo si la validación la justifica.
8. **Vástago y oclusión**: los puntos del vástago del ML alimentan `ShaftEstimator` como candidato y mejoran la cápsula del `oclusion_pinza`. Sigue siendo un **oclusor invisible**: no se dibuja ningún instrumento; el efecto visual solo se aplica sobre tejido y objetos reales; la sombra de contacto sigue permitida solo si no se dibuja malla de instrumento.

### 8.3 Datos nuevos (solo con la bandera encendida)

- JSONL: claves `ml` (puntos, confianza, fuente usada). Columnas **nuevas siempre al final** del CSV de sesión (p. ej. `ml_fuente`, `ml_conf_punta`, `ml_ms`); nunca en medio.
- Etapa `ml_pose` en el desglose de milisegundos de `stages` (solo encendida).

### 8.4 Pruebas

- Tests ligeros con un **backend ficticio** (sin ONNX ni GPU): fusión, asignación a manos, bandera apagada idéntica, ausencia de importación. Se corren de uno en uno (Taichi no en paralelo; nunca `test_sim3d_m2.py` en la caja; no se corre la suite completa).
- Documentación de la función en `FEATURES.md` y `GUIA_PRIMER_USO.md` en español con las notas breves en inglés que exigen los tests de documentación.
- Cualquier `.bat` nuevo o modificado conserva **CRLF** (verificado con `file`); este plan no requiere tocar `actualizar.bat`.

## 9. Validación por repetición en la LOQ

Todo en `C:\Users\natan\et_bench\v18x` (una subcarpeta por versión, como en v171/v172); Oswaldo autorizó el uso de la LOQ para pruebas de rendimiento, repeticiones y renders (15 dic). No se toca su instalación ni su configuración.

1. Repetir las mismas grabaciones con `tools/replay_sim.py --set tracking.ml_pose.enabled=false|sombra|respaldo|fusion` (ampliando `--out`/`--trace` solo si hace falta).
2. Métricas por modo, en una tabla única:
   - **Tasa de detección** de punta y fracción de cuadros en `retenida`/`agotada`.
   - **Temblor**: RMS de la segunda diferencia de la punta en tramos casi quietos y en movimiento.
   - **Precisión** contra el conjunto etiquetado a mano (error mediano/p95, PCK).
   - **Latencia**: ms de la etapa `ml_pose` (media y p95), ms por paso total y fps del hilo de visión; con y sin la simulación en ultra.
   - **Ejercicio**: eventos de `replay_sim` (agarres, transferencias, errores) sin regresión.
3. Un solo guion que ejecute la repetición, compare y muestre la tabla (siguiendo la sugerencia de reducir pasos del 15 dic).
4. Prueba en vivo en modo `sombra` por Oswaldo antes de proponer `respaldo`. Cualquier cambio de defecto lo aprueba él.

## 10. Riesgos

| Riesgo | Efecto | Mitigación |
|---|---|---|
| Blackwell (sm_120) con PyTorch/ONNX/TensorRT | Entrena o infiere mal | Prueba de humo en Fase 0; ONNX Runtime como camino por defecto |
| El modelo aprende el **artefacto del enmascarado** (atajo) | Buenas métricas, mal en la realidad | Conjunto de prueba real sin marcadores (bloque D) etiquetado a mano |
| Autoetiquetas sesgadas hacia lo fácil (marcador visible) | Falla justo donde hace falta | Pegado de oclusores, bloque B de tejido, prueba a mano |
| Collar de 3 mm difícil de detectar | Pocas etiquetas válidas | Doble fuente (color + collar); piloto de Fase 0 mide el rendimiento |
| Puntas de mordaza de pocos píxeles | Error alto en mordazas | 960 px o esquema de dos etapas |
| GPU de 8 GB compartida con física y render | Se pierde fluidez | Medir con el simulador en ultra; modelo nano; hilo de visión |
| Latencia añadida | Retraso del seguimiento | Presupuesto ≤ 6 ms p95 en el hilo de visión; `sombra` primero |
| Licencia AGPL | No poder compartir/publicar | Decisión de la sección 7.3 antes de publicar nada |
| Pocos datos / un solo montaje de cámara | No generaliza a otro laboratorio | Variar luz y posición de cámara en unas tomas; reentrenar fácil |
| Regresión de lo existente | Rompe lo ya logrado | Bandera APAGADA, test dorado, constantes protegidas intactas |

## 11. Esfuerzo, calendario y reparto

Uso de agentes (preocupación de uso del 15 dic): trabajar en **sesiones cortas y acotadas**, con esfuerzo alto solo en la integración/fusión y bajo en documentos y ajustes; leer solo los módulos de rastreo necesarios; no correr la suite completa.

| Fecha propuesta | Qué | Responsable |
|---|---|---|
| Vie 18 dic | Fase 0 (humo + piloto) y empezar las herramientas de la Fase 1 | Eneri |
| Vie 18 – sáb 19 | Herramientas listas; Oswaldo mide geometría y graba (≈ 1,5 h) | Eneri / Oswaldo |
| Lun 21 – mar 22 | Autoetiquetado, QA, entrenamientos; Oswaldo corrige ~150 cuadros (≈ 1 h) | Eneri / Oswaldo |
| Mié 23 – vie 25 | Integración en `sombra`, repetición en la LOQ, informe; decisión de licencia | Eneri / Oswaldo |
| Después | Prueba en vivo y, si la valida, `respaldo` | Oswaldo |

**Automatizado por Eneri**: herramientas de grabación y etiquetado, aumentos, entrenamiento y exportación en la LOQ, integración, pruebas, repeticiones, tabla comparativa y documentación.
**Solo Oswaldo**: decisión de licencia; medir la geometría con vernier; grabar el protocolo (~14 min); corregir ~150 cuadros; instalar `requirements-ml.txt` a mano en su instalación; probar en vivo; aprobar cualquier cambio de defecto.

## 12. Reglas que este plan respeta

- Ningún instrumento virtual ni pinza dibujada, en ninguna forma ni modalidad; la retroalimentación visual va solo sobre tejido y objetos reales.
- Sin cintas ni termocontraíble; solo fundas/collares impresos en 3D.
- Constantes protegidas sin cambios: `dt = 1/60`, `ADAPT_MIN_FRAC >= 0,7`, `hold_frames`, tope de 300 ms, sombra analítica 0,45, `solver.push` (`sim3d/xpbd.py`) y `_propagar`.
- Funciones nuevas apagadas por defecto y bit a bit idénticas a apagado; el contexto apagado sigue igual al dorado.
- Columnas CSV nuevas siempre al final; CRLF en `.bat`; gráficos realistas en GLSL/ModernGL; sin reescritura en C++.
- LOQ: solo `C:\Users\natan\et_bench`; sin tocar su instalación, su `config.yaml` ni la batería (conservación 80 %, carga rápida y nocturna apagadas).
- Videos y pesos de entrenamiento fuera de git hasta decidir la licencia.
