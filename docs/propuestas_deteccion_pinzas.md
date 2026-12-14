================================================================================
ENDOTRAINER AR (v1.3.54)
DIAGNÓSTICO Y PROPUESTAS PARA MEJORAR LA DETECCIÓN DE LAS PINZAS
================================================================================

Fecha de revisión: 2026-12-13
Alcance: Revisión del subsistema de visión y seguimiento sin modificar código.
Archivos revisados:
  - endotrainer/tracking/color_marker.py
  - endotrainer/tracking/shaft.py
  - endotrainer/tracking/jaw_calib.py
  - endotrainer/tracking/filters.py
  - endotrainer/tracking/quality.py
  - endotrainer/tracking/vision_worker.py
  - endotrainer/core/grasp.py
  - endotrainer/core/camera.py
  - endotrainer/setup_wizard.py
  - endotrainer/sim3d/ar.py
  - endotrainer/sim3d/app3d.py
  - endotrainer/sim3d/oclusion.py
  - endotrainer/sim3d/tool_collider.py
  - shared/endotrainer_data.json
  - config.yaml.example
  - tools/replay_video.py
  - generar_fundas.py (diseño paramétrico STL de las fundas/clips por pinza)

--------------------------------------------------------------------------------
0. DIAGNÓSTICO GENERAL: POR QUÉ FALLA LA DETECCIÓN ACTUAL
--------------------------------------------------------------------------------

El proyecto ya cuenta con una base muy sólida para depurar y mitigar fallos
(calibración guiada con FrozenPose, punta distal por PCA/vástago, k_fusion,
telemetría en TrackingQuality y reproducción offline en replay_video.py).

Sin embargo, el diseño actual sufre una dificultad estructural: un único par de
manchas de color HSV por mano debe resolver simultáneamente CUATRO incógnitas
fuertemente acopladas:
  1) Posición 2D de la punta real.
  2) Estado de apertura/cierre (ABIERTA / CERRADA).
  3) Profundidad monocular Z a partir del área en píxeles.
  4) Máscara de oclusión 3D.

Todo esto ocurre bajo luz LED coaxial (brillos especulares sobre cinta y metal),
escorzo axial al inclinar el instrumento y posibles oclusiones entre las dos
mordazas o con el tejido/pad. Cuando una sola de esas variables se degrada (por
ejemplo, se pierde una de las dos cintas en una Maryland fina o cambia el tamaño
aparente al acercarse a la lente), se producen errores en cascada en las demás.

A continuación se detallan los problemas detectados en el código actual y las
propuestas de mejora ordenadas de menor a mayor esfuerzo y mayor impacto.

================================================================================
BLOQUE 1. VICTORIAS RÁPIDAS EN EL CÓDIGO ACTUAL (SOLO SOFTWARE)
================================================================================

1.1. Búsqueda en 2 etapas con histéresis espacial para rescatar la 2.ª mordaza
--------------------------------------------------------------------------------
* Problema en el código actual:
  - En los comentarios de endotrainer/tracking/color_marker.py (líneas 46-48)
    consta el síntoma real en sesión: de 3509 frames con 1 solo blob, la mano
    izquierda tuvo 1145 "segundo_lejos" y 1206 "segundo_pequeno", y la derecha
    1867 "sin_segundo" (2 blobs visibles solo el 9,6 % y 27 % del tiempo).
  - ColorMarkerTracker.update() (color_marker.py:509) aplica un desenfoque
    global cv2.GaussianBlur(frame, (5, 5), 0) antes de convertir a HSV. En
    mordazas finas (p. ej. Maryland con cinta o cantos de 2-4 px de grosor
    vistos de canto), un kernel 5x5 mezcla el color con el fondo metálico/rojizo,
    desplomando su saturación S por debajo del umbral calibrado.
  - Después, ColorMarkerTracker.mask() (color_marker.py:281-290) aplica
    MORPH_OPEN(3x3), que puede terminar de borrar una segunda mordaza parcial en
    sombra o escorzo porque el umbral HSV global debe mantenerse estricto para
    no marcar el fondo en todo el frame 1280x720.

* Propuesta concreta:
  a) Reducir el blur previo a (3, 3) (o aplicar filtro bilateral ligero solo en
     la vecindad de la punta) para no desaturar elementos delgados.
  b) Implementar segmentación en dos pasadas dentro de
     ColorMarkerTracker._detect() (color_marker.py:292-400):
     - Pasada 1 (global): detectar el blob principal `best` con el rango HSV
       estricto y la morfología actual.
     - Pasada 2 (ROI local): si no se encontró segundo blob válido alrededor de
       `best`, recortar una pequeña ROI centrada en `best` de radio `lim_px`
       (ya calculado en _detect) y re-segmentar ÚNICAMENTE esa ventana con:
         * Umbral HSV relajado (p. ej. S_min - 30, V_min - 25 y margen leve en H).
         * Sin MORPH_OPEN (o kernel menor) para no erosionar cantos de 2-3 px.
       Como la ROI es minúscula y ya está anclada en la punta, se rescata la
       mordaza en sombra/escorzo sin introducir falsos positivos del resto del
       box-trainer.
  c) Validar cualquier candidato recuperado en la ROI comprobando que el vector
     entre centroides es aproximadamente perpendicular a shaft_dir() (descarta
     fragmentos residuales alineados a lo largo de la misma mordaza).

1.2. Evitar falsos cierres a los 0,48 s cuando la pinza abierta gira de perfil
--------------------------------------------------------------------------------
* Problema en el código actual:
  - Desde v1.3.38, LIVE_JAW_DEFAULTS (endotrainer/sim3d/app3d.py:2927) fija
    `jaw_robust: False` y `jaw_scale_norm: False`.
  - Con `jaw_robust: False`, cuando una pinza abierta gira axialmente de perfil
    (una mordaza tapa a la otra) y solo se ve 1 blob de área ~1x jaw_ref,
    ColorMarkerTracker._jaw_single() (color_marker.py:420-438) retiene el estado
    solo durante `hold_s = 0.4 s`; al cumplirse ese tiempo devuelve el modo
    "agotada" con `opening = 0.0`.
  - Tras otros `close_debounce_s = 0.08 s`, GraspMonitor.update()
    (endotrainer/core/grasp.py:114-121) interpreta `0.0` como transición
    ABIERTA -> CERRADA. Resultado: si sostienes la pinza abierta girada ~0,5 s,
    cierra o corta sola (y dispara desgarros o agarres fantasma).
  - Además, con `jaw_scale_norm: False`, la apertura se compara en fracción fija
    de la altura de imagen. Si calibras a distancia media y acercas la pinza
    hacia la cámara (muy frecuente en sutura_virtual.py o drill_ring_tower), la
    separación aparente en píxeles crece y la pinza puede no llegar a cerrar o
    permanecer abierta al revés en el fondo.

* Propuesta concreta:
  a) Desacoplar "pérdida de la 2.ª marca" de "cierre": en _jaw_single(), un blob
     único cuyo tamaño sigue siendo ~1x jaw_ref NO debe emitir `opening = 0.0`
     al expirar `hold_s`; debe pasar a `None` (desconocido / retener último
     estado válido o soltar si llevaba demasiado tiempo perdida, según la lógica
     de `jaw_robust`), evitando siempre transiciones falsas ABIERTA -> CERRADA.
  b) Reactivar y validar sobre grabaciones reales la normalización de apertura
     por escala (`jaw_scale_norm` = separación / sqrt(área_de_una_funda)) o por
     distancia 3D estimada de la punta, para que los umbrales de cierre/apertura
     dependan del ángulo físico de las mordazas y no de la distancia a la lente.

1.3. Corregir la deriva de `jaw_ref` con la profundidad y el borrado tras perder
     la marca
--------------------------------------------------------------------------------
* Problema en el código actual:
  - En ColorMarkerTracker.update() (color_marker.py:554-556):
    `one = max(a, self._a2 or 0.0)`
    `self.jaw_ref[name] = one if ref is None else 0.7 * ref + 0.3 * one`
    `jaw_ref` se actualiza en píxeles crudos. Si acercas momentáneamente la
    pinza abierta a la cámara, `jaw_ref` se multiplica; al volver al plano del
    tejido y cerrar, el blob fusionado mide menos de `1.25 * jaw_ref`, por lo
    que `_jaw_single()` no detecta `"fusion"` y tarda 0,4 s en reaccionar.
  - Adicionalmente, en color_marker.py:534, cuando una mano desaparece más de
    `hold_frames` (5 frames, ~166 ms a 30 fps), `self.jaw_ref[name]` se borra a
    `None`. Al reentrar con la pinza ya cerrada, entra en `"sin_referencia"`.

* Propuesta concreta:
  a) Persistir `jaw_ref` (no ponerlo a `None` en micro-oclusiones de pocos
     segundos) e inicializarlo con el área calibrada de una funda obtenida en
     JawCalibrator / `calibracion_pinzas.json` (compensada si se conoce la
     profundidad).
  b) Añadir un rasgo geométrico al criterio de fusión: cuando dos mordazas
     entreabiertas tienen sus fundas próximas y `MORPH_CLOSE(3x3)` las une en
     un solo contorno, forman una silueta ancha en "V" perpendicular a
     `shaft_dir`, mientras que dos mordazas realmente cerradas forman un
     cilindro estrecho paralelo a `shaft_dir`. Medir el **ancho transversal del
     blob respecto a `shaft_dir`** (o la relación ancho_transversal / ancho_1_funda)
     distingue de forma mucho más fiable "cerrada real" de "entreabierta unida
     por morfología" o "1 mordaza tapando a la otra".

1.4. Suavizar la punta distal (`distal_tip`), corregir orden de ejecución y usar
     OneEuro
--------------------------------------------------------------------------------
* Problema en el código actual:
  - En `Sim3D._vision()` (app3d.py:1103-1140), `self.tracker.update(...)` se
    ejecuta ANTES de `self.shaft.update(raw, real)`. Por tanto, `distal_tip()`
    usa `self._shaft_ref` del frame anterior (1 frame desfasado). Si
    `ShaftEstimator` pierde la línea en un frame, `ColorMarkerTracker.shaft_dir()`
    (color_marker.py:401-408) salta bruscamente a la esquina fija inferior
    `(0, h-1)` o `(w-1, h-1)`.
  - En `distal_tip()` (color_marker.py:196-218), la selección de eje usa una
    condición discreta: si `l1/l2 >= 2.5` y el ángulo con el vástago <= 40°
    elige `"pca"`, de lo contrario salta de golpe a `"vastago"`. Cuando la
    pinza se abre bastante, la unión de las dos fundas forma un conjunto más
    ancho que largo (el eje mayor del PCA puede girar transversalmente hacia la
    línea entre mordazas o caer justo bajo el umbral 2.5), causando saltos
    laterales repentinos de varios milímetros al abrir/cerrar.
  - Por defecto se usa EMA con `smoothing: 0.5` (config.yaml.example:60), que
    mete ~30-50 ms de retardo en movimientos rápidos y conserva jitter en
    reposo. El filtro `OneEuro` ya está implementado en
    endotrainer/tracking/filters.py:7-34, pero está desactivado por defecto.

* Propuesta concreta:
  a) Calcular primero una posición bruta (centroide) de las fundas, estimar el
     vástago en el frame ACTUAL (o usar el trocar 3D calibrado, ver Bloque 3) y
     solo después proyectar `distal_tip` en ese mismo frame.
  b) Reemplazar el umbral duro `pca` vs `vastago` en `distal_tip()` por una
     **interpolación continua del eje** en función de `l1/l2` y `|cos(theta)|`
     (blending suave entre el eje PCA y la dirección del vástago).
  c) Activar `OneEuro` por defecto (calibrando `min_cutoff`, `beta` y
     `d_cutoff` en base a FPS reales de la cámara) tanto para `(x, y)` de la
     punta como para la apertura y profundidad Z.

================================================================================
BLOQUE 2. CÁMARA, ILUMINACIÓN Y ESPACIO DE COLOR
================================================================================

2.1. Bloqueo automático de Exposición (AE) y Balance de Blancos (AWB) en --setup
--------------------------------------------------------------------------------
* Problema en el código actual:
  - En `camera_kwargs()` (endotrainer/core/camera.py:116-123) y en
    config.yaml.example (líneas 16-21), `auto_exposure`, `exposure`, `auto_wb`
    y `wb_temperature` vienen comentados (`None`).
  - En un box-trainer cerrado con luz LED constante, dejar AWB y AE en modo
    automático provoca dos fallos graves:
      1) Cuando entra un pad rojo, guantes o un brillo metálico intenso en el
         campo, el AWB de la webcam desplaza los tonos H. En
         shared/endotrainer_data.json (líneas 1302-1331), el cian por defecto
         (`H: 80-100`) y el verde (`H: 45-75`) están separados por solo 5
         unidades de H, de modo que un cambio de temperatura de color mezcla o
         expulsa los marcadores del rango.
      2) La autoexposición alarga el tiempo de obturación (1/15 - 1/30 s) en
         cajas poco iluminadas, introduciendo *motion blur* cada vez que el
         usuario mueve rápido la pinza: la marca se estira, se mezcla con el
         fondo y su saturación cae por debajo de `SAT_MIN = 50`.

* Propuesta concreta:
  - En `Wizard` (endotrainer/setup_wizard.py:120-243), cuando el usuario ya
    tiene la luz del box encendida y la hoja ArUco colocada (antes del paso de
    clics sobre los colores), incluir una rutina automática que:
      1) Lea el balance de blancos estabilizado y fije `auto_wb: 0` (con su
         `wb_temperature`).
      2) Ajuste y congele una exposición fija corta (p. ej. buscando el nivel
         mínimo sin subexponer los marcadores ArUco) y guarde los parámetros en
         `config.yaml` antes de capturar los colores de izquierda, derecha e
         hilo.
      3) Muestre un aviso si la cámara no acepta control manual de exposición/WB.

2.2. Modelo cromático en CIE Lab `(a*, b*)` mediante LUT rápida (o híbrido)
--------------------------------------------------------------------------------
* Problema en el código actual:
  - Los rangos HSV se definen como un paralelepípedo `[H_lo..H_hi, S_lo..255,
    V_lo..255]`. Sobre una funda o cinta cilíndrica bajo LED coaxial, la cresta
    sufre brillo especular (`S` cae, `V -> 255`) y los lados quedan en sombra
    (`V` cae). Esto parte una misma marca en dos fragmentos o reduce su área
    bruscamente al rotar la pinza.

* Propuesta concreta:
  - Convertir el frame (o la ROI) a `CIE Lab` (`cv2.COLOR_BGR2Lab`). Los canales
    cromáticos `(a*, b*)` son mucho más invariantes a la luminancia `L*` y
    separan casi ortogonalmente cian, verde, rojo/tejido y gris/metal.
  - Con los mismos 2-4 clics que ya recoge `setup_wizard.py`, calcular la media
    y covarianza 2x2 en `(a*, b*)` (o elipses en `a*, b*` con umbral simple en
    `L*` solo para excluir negros/quemados extremos) y precalcular una tabla
    lookup (`LUT`) `256 x 256` en memoria: clasificar todo el frame cuesta
    < 0,5 ms (`mask = lut[a, b]`) y tolera mucho mejor los cambios de brillo y
    sombra sobre la funda.

================================================================================
BLOQUE 3. GEOMETRÍA 3D: INTRÍNSECOS, TROCARES REALES Y PROFUNDIDAD
================================================================================

3.1. Calibrar `K` y `dist` con la propia hoja ArUco + corregir `pixel_ray()`
--------------------------------------------------------------------------------
* Problema en el código actual:
  - Si no se pasa `--calib`, `intrinsics()` (endotrainer/sim3d/ar.py:9-13)
    asume por defecto `hfov_deg = 70.0` y `dist = [0, 0, 0, 0, 0]`. Muchas
    webcams y endoscopios USB tienen HFOV real entre 55° y 85° y distorsión
    radial apreciable.
  - Además, `pixel_ray()` (ar.py:371-375) calcula:
    `d_cam = np.linalg.inv(K) @ np.array([px[0], px[1], 1.0])`
    SIN desdistorsionar el píxel con `self.dist` (a diferencia de
    `cv2.solvePnP` y de la mira de calibración, que sí usan `self.dist`).
  - Consecuencia directa: al medir la alineación en los 4 marcadores en
    `z = 0`, cualquier error en `K` o `dist` introduce un paralaje sistemático en
    cuanto la pinza sube a `z = 15-30 mm` sobre el tejido, y hace variar la pose
    cuando las manos tapan 1 o 2 esquinas ArUco.

* Propuesta concreta:
  a) Corregir `pixel_ray()` para aceptar `dist` y llamar a
     `cv2.undistortPoints` antes de multiplicar por `R^T`.
  b) Añadir un paso rápido opcional (~10 s) en `--setup`: mover/inclinar la
     hoja ArUco en 6-10 ángulos distintos para que `cv2.calibrateCamera` estime
     `K` y `dist` reales usando las 16 esquinas métricas ya conocidas de los 4
     marcadores (sin imprimir ningún tablero de ajedrez extra) y guarde el
     archivo de calibración automáticamente.

3.2. Triangular la posición 3D real de los trocares del box-trainer
--------------------------------------------------------------------------------
* Problema en el código actual:
  - En laparoscopía, cada instrumento está restringido físicamente a pasar por
    su puerto/trocar fijo en 3D (`T_izq`, `T_der`).
  - Actualmente `Sim3D._tool_geom()` (app3d.py:1031-1050) recurre a trocares
    virtuales genéricos cuando `ShaftEstimator` (shaft.py) duda en un frame
    (por ejemplo si el vástago cruza sombra oscura o sangre), lo que cambia el
    eje usado en `oclusion.py`, `ToolCollider` y `sutura_virtual.py`.
  - Asimismo, `aplicar_alineacion()` (jaw_calib.py:138-144) aplica una
    corrección fija `(dx, dy)` en el plano de la hoja. Si hay un offset axial
    desde el punto medido hasta la punta real, ese offset depende de hacia
    dónde apunte el vástago en ese instante; un desplazamiento fijo en XY falla
    cuando giras o inclinas la pinza hacia el lado contrario.

* Propuesta concreta:
  Durante los 4 toques de `JawCalibrator` (tecla `C`), el sistema ya conoce:
    - La posición 3D exacta de la punta en cada una de las 4 esquinas (IDs 0-3).
    - El rayo/línea 2D del vástago detectado por `ShaftEstimator` en esas 4
      posiciones.
  Cada par (centro óptico de cámara + línea 2D del vástago en la imagen) define
  un plano 3D que debe pasar por el trocar real `T_mano`. Intersectando esos 4
  planos por mínimos cuadrados se obtiene la coordenada 3D exacta `(Tx, Ty, Tz)`
  de ambos puertos físicos de ese box-trainer.

  Ventajas inmediatas de tener el trocar 3D calibrado en `calibracion_pinzas.json`:
  a) Eje 3D exacto en el 100 % de los frames: `axis = normalize(T_mano - p_tip)`,
     sin depender de que `ShaftEstimator` vea contraste del vástago cada frame.
  b) Offset axial real de la punta: en lugar de compensar con un shift fijo
     `(dx, dy)` en `z = 0`, cualquier corrección axial se aplica a lo largo de
     `-axis` en 3D, manteniendo precisión sin importar el ángulo de entrada ni
     la altura `z`.
  c) Filtro geométrico anti-falsos positivos: cualquier candidato de color cuya
     línea hacia `T_mano` sea incompatible con la orientación del blob o esté
     fuera del cono alcanzable del puerto puede descartarse.
  d) Corrección del escorzo en profundidad (`_tip_depth`, app3d.py:970-1003):
     `depth_from_area()` (app3d.py:2913-2918) supone que el área aparente de la
     funda varía solo con `1 / d^2`, pero al inclinar una funda alargada hacia
     la cámara su área proyectada se encoge por `sin(theta)` (ángulo entre el
     eje del instrumento y el rayo visual). Eso engaña al simulador haciéndole
     creer que la pinza se alejó varios centímetros hacia el fondo. Conociendo
     `axis` 3D (y `ray_dir`) se puede compensar el factor `sin(theta)` o estimar
     la profundidad midiendo el **diámetro transversal en píxeles** del vástago
     (constante = 5 mm, invariante al escorzo axial) combinado con filtro OneEuro
     en Z.

================================================================================
BLOQUE 4. MEJORAS EN EL MARCADO FÍSICO DE LAS PINZAS (BAJO COSTO)
================================================================================

4.1. Anillo de referencia en el vástago + material mate
--------------------------------------------------------------------------------
* Problema físico:
  - Al depender solo de marcadores en las dos mordazas móviles, se pierde la
    referencia estable en cuanto las mordazas se ocultan mutuamente, se entierran
    en una esponja/pad o reflejan luz directa.
  - Las cintas satinadas o los plásticos impresos con filamento PLA brillante
    generan reflejos blancos especulares en las crestas curvas bajo LED coaxial.

* Propuesta física:
  a) Para cintas o recubrimientos en el vástago, usar **tubo termorretráctil
     (heat-shrink) de poliolefina mate** o filamento **PLA Matte** (mate
     mineral) para suprimir reflejos especulares.
  b) Añadir un **anillo de referencia fijo de 8-10 mm justo detrás de la
     bisagra** (sobre el vástago de 5 mm): nunca cambia de forma al abrir o
     cerrar, casi nunca queda enterrado en el tejido y ofrece un diámetro real
     constante de 5 mm ideal para medir profundidad Z y posición/eje base,
     reduciendo la tarea de las marcas de mordaza a decidir ABIERTA vs CERRADA
     en una ventana pequeña delante del anillo.

4.2. Alternativa robusta para giro real (roll / pronación-supinación 6-DoF)
--------------------------------------------------------------------------------
* Observación sobre el collar ArUco actual (ar.py:415-511):
  - El collar actual imprime marcadores de 3 mm pegados directamente sobre un
    cilindro de 5 mm de diámetro; en cámara ocupan ~11-18 px y sufren curvatura
    cilíndrica en los bordes, por lo que queda desactivado o ignorado con
    frecuencia.

* Propuesta física (si se quiere detectar giro axial real sin teclas `l`/`L`):
  - Imprimir en 3D un pequeño **prisma cuadrado o hexagonal ligero** de 12-14 mm
    de cara acoplado en la zona media-alta del vástago (6-8 cm detrás de la
    punta, visible en la mitad superior del campo pero sin estorbar al pad) con
    marcadores planos `ArUco 4x4` o `AprilTag` en sus caras.
  - Con ~50-60 px planos por marcador se obtiene seguimiento 6-DoF directo
    (posición 3D exacta, profundidad Z sin depender del área de cintas y giro
    real de pronación/supinación para sutura).

================================================================================
BLOQUE 5. BANCO DE REGRESIÓN OFFLINE Y SALTO DEFINITIVO CON IA LIGERA
================================================================================

5.1. Ampliar `tools/replay_video.py` como banco de regresión integral
--------------------------------------------------------------------------------
* Situación actual:
  - Ya existe grabación cruda (`SessionRecorder`, AVI + JSONL) y
    tools/replay_video.py, que actualmente reproduce ColorMarkerTracker y
    GraspMonitor. Sin embargo, los ajustes de tracking en vivo requieren probar
    manualmente delante de la caja cada cambio.

* Propuesta:
  - Grabar 5-10 clips cortos representativos de fallos reales (Maryland rápida,
    giro de perfil abierto, cruce de pinzas, sutura cerca del pad, poca luz /
    brillo fuerte) y guardar sus `calibracion_pinzas.json`.
  - Extender `replay_video.py` para evaluar también `ArucoRegistrar`,
    `ShaftEstimator`, `distal_tip()` y `_tip_depth()` midiendo:
      * % de frames con 2 blobs,
      * cierres sospechosos y cierres breves (< 0,3 s),
      * jitter RMS en píxeles cuando la pinza está quieta,
      * saltos mayores a N píxeles por frame,
      * continuidad de `axis` y estabilidad de `Z`.
  - Así cualquier ajuste en Bloque 1-3 o Bloque 6 se valida numéricamente en
    segundos antes de probarlo en vivo.

5.2. Salto definitivo a medio plazo: Detector neuronal de keypoints (YOLO-pose)
--------------------------------------------------------------------------------
* Justificación de hardware y presupuesto de tiempo:
  - El simulador 3D se ejecuta en equipos con GPU NVIDIA (GTX 1050 / RTX 5060).
  - Un modelo ligero de pose (`YOLO11n-pose` o `YOLOv8n-pose`) exportado a
    **ONNX** (`onnxruntime-gpu` o `cv2.dnn`) a resolución `640x384` tarda
    aprox. **1,5-2,5 ms en RTX 5060** y **4-5 ms en GTX 1050** — prácticamente
    el mismo tiempo que consume hoy el pipeline blur + HSV + contornos +
    ShaftEstimator.

* Diseño del detector de 4 keypoints por pinza:
  - Clases: `pinza_izq`, `pinza_der` (o clase única `pinza` asignada por lado
    de entrada del vástago).
  - 4 keypoints por instrumento (con score de visibilidad cada uno):
      1. `vastago_proximal` (un punto 3-4 cm detrás de la bisagra)
      2. `bisagra` (articulación)
      3. `punta_mordaza_1`
      4. `punta_mordaza_2`

* Ventajas frente a segmentación por color:
  - Funciona con la geometría metálica real del instrumento (Maryland, grasper,
    tijera, portaagujas) con o sin fundas/cintas de color.
  - Detecta la punta REAL de la mordaza sin interferir con el agarre de agujas.
  - Mide la apertura directamente por distancia/ángulo entre `bisagra ->
    punta_mordaza_1` y `bisagra -> punta_mordaza_2`, incluso cuando las bases
    se tocan o hay reflejos especulares fuertes, sangre o sombras.
  - Maneja cruces entre mano izquierda y derecha.

* Cómo crear el dataset rápido aprovechando la infraestructura existente:
  1) Grabar 10-15 minutos de práctica variada (distintas pinzas, ángulos,
     iluminación y fondos) con el grabador AVI ya integrado (`record_video: true`).
  2) Auto-etiquetar automáticamente los frames "fáciles" donde el tracker actual
     reporta `jaw_blobs == 2` y el vástago es fiable.
  3) Corregir o etiquetar manualmente solo 300-500 frames difíciles (pinzas de
     perfil, cruces, brillos intensos, mordazas cerradas).
  4) Entrenar y exportar a `.onnx` en menos de 15 minutos en la RTX 5060,
     manteniendo la misma interfaz `InstrumentTracker` (endotrainer/tracking/base.py)
     para que sea un reemplazo intercambiable con `ColorMarkerTracker`.

================================================================================
BLOQUE 6. ANÁLISIS ESPECÍFICO DE LAS FUNDAS IMPRESAS EN 3D (generar_fundas.py)
================================================================================

El diseño paramétrico de `generar_fundas.py` (Grasper 18,6 mm, Portaagujas
11,0 mm, Tijera 16,8 mm y Maryland 17,5 mm, con verificador booleano de cierre
en pivote `simular_cierre()` a 0.0°) está mecánicamente muy bien logrado, pero
explica con exactitud por qué el algoritmo actual de `color_marker.py` (pensado
originalmente para 2 pequeños puntos aislados en la punta) falla en vivo:

6.1. Cara interna abierta (`-Y`) en `funda_maryland_pla` y `funda_tijera_pla`
--------------------------------------------------------------------------------
* Qué ocurre en la cámara:
  - Para que las mandíbulas cierren a 0.0° sin efecto cuña, `funda_maryland_pla`
    abre toda la cara interna `-Y` (`nodos_int_abierto` con `extra_y = 1.5`)
    dejando solo los dos cantos laterales de `ancho_canto = 0.85 mm` y una
    barra en `Z = 3.5 mm`; `funda_tijera_pla` hace un corte equivalente con
    `corte_cizalla`.
  - Cuando la pinza se abre mirando hacia la óptica, una mandíbula exhibe su
    dorso sólido `+Y` (~4,9 x 17,5 mm, 300-450 px²), mientras que la mandíbula
    opuesta enseña hacia la cámara el acero gris desnudo flanqueado solo por
    dos líneas de `0.85 mm` (~2-3 px en 720p).
  - `GaussianBlur(5, 5)` + `MORPH_OPEN(3, 3)` borran esas líneas delgadas de
    `0.85 mm`, y si sobrevive un fragmento la regla `a2 < 0.25 * one`
    (color_marker.py:370) lo rechaza como `"segundo_pequeno"` al compararlo con
    el dorso entero de la otra mandíbula. Eso explica directamente los miles de
    frames con `"segundo_pequeno"` y `"sin_segundo"`.

* Solución sin cambiar las fundas (software):
  - Reducir el blur previo a `(3, 3)` y en la ROI local alrededor del blob
    principal omitir `MORPH_OPEN` y bajar `second_blob_min_ratio` de `0.25` a
    `~0.10` (validando por cercanía y dirección perpendicular a `shaft_dir()`),
    de modo que los cantos de `0.85 mm` de la cara `-Y` sí se reconozcan como la
    segunda mandíbula.

* Solución en CAD (`generar_fundas.py`):
  - En Maryland y Tijera, cerrar un capuchón distal corto en los últimos
    `2,5 mm` de la punta (o ensanchar hacia afuera `ancho_canto` de `0.85` a
    `1.15 mm` en el tercio distal, donde no interfiere con el cierre). En vista
    de cara `-Y`, ese extremo distal ofrecerá una mancha sólida fácil de ver sin
    provocar efecto cuña en la zona proximal (`Z < 6 mm`).

6.2. Unión proximal en forma de «V» en `Z = 0..5 mm`
--------------------------------------------------------------------------------
* Qué ocurre en la cámara:
  - Con `DISTANCIA_PIVOTE_Z = -3.0 mm` y un ancho exterior en la base de
    `6,4 - 6,8 mm` (`w_ext_base`), incluso abriendo la pinza 25°-30°, los
    primeros 4-5 mm proximales de ambas fundas permanecen a < 1,5 mm (< 4 px).
  - `MORPH_CLOSE(3, 3)` y `GaussianBlur(5, 5)` sueldan ambas bases formando
    UN solo contorno en «V» de área `~1,8x` una funda, y `_jaw_single()`
    declara `"fusion"` (`opening = 0.0` -> CERRADA) con la pinza abierta.

* Solución sin cambiar las fundas (software — "cortar la base de la V"):
  - Como `distal_tip()` ya proyecta todos los píxeles `P` del contorno sobre el
    eje del vástago `u`, para medir la apertura se debe **descartar el
    55-60 % proximal** de los píxeles (zona `Z = 0..9 mm` junto a la bisagra) y
    analizar únicamente el **40 % distal**:
      * Desaparece la soldadura del vértice en la bisagra y emergen 2 blobs
        distales limpios mucho antes al abrir.
      * Mientras aún estén rozándose en aperturas pequeñas, el ancho
        transversal de ese 40 % distal crece de forma continua con el ángulo de
        apertura.

* Solución en impresión 3D (elimina la fusión físicamente):
  - Opción 1 — Pausa de filamento (`M600`) a `Z = 6 mm` en las piezas
    verticales: imprimir los primeros `6 mm` de la base en **PLA Negro Mate**
    (invisible frente al fondo/vástago, mantiene toda la sujeción mecánica) y
    solo los `5-12 mm` distales en cian/verde. Ópticamente, las manchas de las
    dos mandíbulas nunca se tocan al abrir.
  - Opción 2 — Un color distinto por cada mandíbula (4 colores mate en total,
    p. ej. izq. = cian + amarillo; der. = verde + magenta/azul). Al segmentar
    cada mandíbula en su propia máscara, es físicamente imposible que se
    fusionen en la bisagra.

6.3. Curvatura de `22°` en Maryland y Tijera vs recta de `distal_tip()`
--------------------------------------------------------------------------------
* Qué ocurre en la cámara:
  - En `_matriz_curva()` (`angulo = 22°`), la punta de la Maryland (17,5 mm) y la
    de la Tijera (16,8 mm) se desvían lateralmente **`~3,2 - 3,3 mm`** respecto
    al eje recto del vástago.
  - Sin embargo, `distal_tip()` (color_marker.py:214-218) calcula la punta
    proyectando sobre una línea recta que pasa por el centroide (`C + off * u`).
    Al girar la Maryland con la mano, la punta real bascula `+-3 mm` a derecha
    o izquierda mientras la punta detectada se queda clavada en el eje recto.
  - (En `funda_recta_pla`, en cambio, el extremo exterior `largo_total + PARED`
    coincide prácticamente al ras con la punta metálica real).

* Solución en software (2 líneas):
  - En `distal_tip()`, en lugar de devolver el punto sobre la recta `C + off * u`,
    tomar la **media 2D de los píxeles del 12 % más distal** sobre el eje `u`:
    `tip = P[s >= np.percentile(s, 88)].mean(0)`.
    Ese promedio sigue automáticamente la curva de `22°` hacia cualquier lado
    que rote la pinza (y el signo de `(tip - C) @ n_perp` indica además hacia
    qué lado apunta la curva).
  - Nota de material: imprimir con **PLA Matte** reduce drásticamente el brillo
    blanco especular en las capas curvas frente al PLA estándar satinado.

================================================================================
BLOQUE 7. COMPARATIVA SI SE DESEA DEJAR LAS MANDÍBULAS 100 % LIBRES
================================================================================

Si en algún momento se decide prescindir de fundas y cintas en las mandíbulas
(por ejemplo, para que cualquier pinza pase libre por un trocar de 5 mm o para
no aumentar el grosor de las mordazas al manipular agujas en sutura):

Criterio                  | A. IA `YOLO-pose` (0 accesorios) | B. Clip 3D ArUco en vástago
--------------------------+----------------------------------+----------------------------
Accesorios en mandíbulas  | Ninguno (acero 100 % limpio)     | Ninguno (clip en vástago)
Pasa por trocar de 5 mm   | Sí, directo                      | No (se abrocha dentro caja)
Posición 2D de la punta   | Muy alta precisión               | Muy alta (incluso oculta)
Apertura ABIERTA/CERRADA  | Directa (ve ambas mordazas)      | Requiere crop metálico punta
                          |                                  | o sensor Hall en mango
Profundidad Z real        | Aproximada (monocular + trocar)  | Exacta (solvePnP métrico)
Giro axial (*roll* 360°)  | Solo aproximado al abrir         | Exacto 360° (sin `l`/`L`)
Esfuerzo inicial          | Grabar/etiquetar ~400 frames     | Imprimir 2 prismas *snap-on*

* Recomendación según prioridad:
  - Máxima practicidad clínica (meter cualquier pinza por el trocar de 5 mm tal
    cual): **Opción A (`YOLO-pose` en ONNX)**.
  - Máxima precisión 3D + sutura intracorpórea con giro axial (*roll*) real sin
    entrenar modelos: **Opción B (prisma *snap-on* con ArUco/AprilTag en el
    vástago + análisis de apertura en el recorte de las mordazas o sensor en
    el mango)**, siempre que la caja permita abrochar el clip por dentro.

================================================================================
RESUMEN DE HOJA DE RUTA RECOMENDADA
================================================================================

Prioridad | Acción                                   | Impacto principal
----------+------------------------------------------+-----------------------------
1 (Ya)    | En `color_marker.py` (fundas actuales):  | Sube el % de 2 blobs en
          | cortar el 55 % proximal de la «V»,       | Maryland/Tijera, sigue la
          | media del 12 % distal en `distal_tip()`, | curva de 22° y elimina
          | Blur 3x3 + ROI relajada (`ratio 0.10`)   | jitter/saltos de la punta.
          | + activar filtro OneEuro                 |
----------+------------------------------------------+-----------------------------
2 (Ya)    | Quitar `agotada -> 0.0` (falso cierre),  | Elimina falsos cierres al
          | retener `jaw_ref` y medir ancho          | girar la pinza abierta de
          | transversal del blob único               | perfil y mejora agarre/suelta.
----------+------------------------------------------+-----------------------------
3 (Corto) | Bloquear AE/AWB en `--setup`, corregir   | Color estable entre sesiones,
          | `dist` en `pixel_ray()` y triangular el  | eje 3D continuo, offset real
          | trocar 3D en los 4 toques de `C`         | y Z sin error de escorzo.
----------+------------------------------------------+-----------------------------
4 (STL/3D)| En `generar_fundas.py`: PLA Matte +      | Cero fusión en bisagra y
          | pausa `M600` base negra a Z=6 mm (o 4    | visibilidad simétrica en la
          | colores) + capuchón/canto distal en `-Y` | cara abierta de Maryland.
----------+------------------------------------------+-----------------------------
5 (Medio) | Banco de regresión en `replay_video.py`  | Independencia total de luces
          | y detector ligero `YOLO-pose` (ONNX)     | y opción de operar con las
          | de 4 keypoints (o prisma en vástago)     | pinzas metálicas desnudas.
================================================================================

================================================================================
ESTADO 1.3.59 (13-dic-2026)
================================================================================
- 1.4b eje continuo PCA <-> vastago: implementado como tracking.jaw_eje_suave (APAGADO por defecto, falta banco).
- 1.3a retener jaw_ref tras perder la pinza: implementado como tracking.jaw_ref_persist_s (0 = apagado; no toca
  hold_frames ni la retencion de la punta).
- Ya hechos antes: 2.1 (1.3.57), filtro OneEuro configurable (tracking.one_euro), bloqueo AE/AWB en --setup (1.3.57),
  capuchon distal en las fundas (1.3.57).
- Sin cambios en esta fase: 1.1/6.1 blur + ROI relajada y 6.2 corte en V (pospuestos), espacio Lab, YOLO-pose, todo lo
  basado en cinta/termorretractil; 1.2a/1.2b (jaw_robust / scale_norm) siguen apagados (empeoran en el banco);
  1.4a (orden de pasos) y 3.1b/3.2 (trocar 3D) necesitan banco con grabaciones nuevas; 3.1a (dist en pixel_ray) no se
  aplica porque el render no usa la distorsion y desalinearia la AR.
