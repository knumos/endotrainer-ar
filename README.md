# Endotrainer AR

Prototipo de realidad aumentada para entrenar cirugía laparoscópica y de mínima invasión en un box-trainer, con instrumentos reales y una cámara USB.

*English: augmented-reality prototype for practicing laparoscopic and minimally invasive surgery in a box trainer with real instruments and a USB camera. The documentation is in Spanish; most English text of earlier versions was removed because it had fallen behind, and only short English summaries of 1.3.59 and 1.3.60 remain near the end.*

**Versión actual: 1.3.70** (`endotrainer.__version__`). Repositorio: [knumos/endotrainer-ar](https://github.com/knumos/endotrainer-ar).

---

## Qué es

Endotrainer AR superpone anatomía esquemática, pasos guiados y alertas sobre el video de una cámara USB apuntada a un box-trainer. El modo recomendado es el **simulador 3D** (`main3d.py`): tejido volumétrico con física XPBD en GPU (Taichi: CUDA, y si no hay CUDA, Vulkan o CPU), render OpenGL y registro con marcadores ArUco. Hay una versión modular 2D (`main.py`) como respaldo si el 3D no arranca.

Está pensado para práctica personal y, más adelante, para residentes. La anatomía es esquemática y aproximada (posiciones y grosores elegidos para el box-trainer, no anatomía real ni a escala). La puntuación es orientativa y **no está validada clínicamente**.

## Características

- **Seguimiento de instrumentos** con cámara: cintas mate cian (mano izquierda) y verde (mano derecha) en las mordazas, para estimar posición y apertura (abierta/cerrada). También se puede practicar con el ratón o con el laparoscopio virtual, sin cámara.
- **Calentamiento tipo FLS** (1.3.46) con las pinzas reales: puntería, agarre y colocación, transferencia bimanual, clips y corte de forma. Puntuación orientativa (**aproximada; no validada contra FLS ni métrica clínica**), progresión adaptativa por alumno (estudiante → residente → cirujano) con **bloqueo obligatorio** desde la 1.3.47 (un drill abre con ≥ 2★ en el anterior; el instructor puede dejar a un alumno «libre») y panel *Mi progreso* (procedimientos, habilidades, instructor). Umbrales de estrellas, bloqueo y qué cuenta como corte son configurables en `config.yaml`.
- **Procedimientos 3D** (el menú gráfico los agrupa en niveles N0–N4; la jerarquía recomienda, no bloquea):

| Procedimiento | Argumento de `run3d_windows.bat` / `run3d.sh` |
| --- | --- |
| Linfadenectomía pélvica y disección | `pelvis` |
| Anastomosis de intestino delgado | `anastomosis` |
| Anastomosis colocólica / ileocólica / gastroyeyunal / colorrectal | `anastomosis_colon`, `anastomosis_ileocolica`, `anastomosis_gastroyeyunal`, `anastomosis_colorrectal` |
| TAMIS (escisión de espesor completo) y cierre del defecto | `tamis`, `tamis_cierre` |
| VATS izquierda (linfadenectomía 4L / 7 / 10L) | `vats` |
| Uniportal (sleeve bronquial) | `uniportal` |
| Ivor Lewis en tres fases (abdominal, torácica, anastomosis esofagogástrica) | `ivor_abdominal`, `ivor_toracica`, `ivor_anastomosis` |
| Hemicolectomía derecha e izquierda (control vascular y D2) | `hemicolectomia_der`, `hemicolectomia_izq` |
| Gastrectomía distal | `gastrectomia_distal` |
| Resección anterior baja | `resection_anterior_baja` |
| Apendicectomía laparoscópica | `apendicectomia` |
| **Colecistectomía laparoscópica** con visión crítica de seguridad (CVS); con el contexto anatómico encendido (por defecto) es la versión **realista** (ver más abajo) | `colecistectomia` |

- Pasos guiados en pantalla, alertas al acercarse a estructuras críticas, resumen de sesión y registro local de progreso.
- Asistente de primer uso (cámara, colores, hoja ArUco) y autodiagnóstico.

La matriz de funciones está en [FEATURES.md](FEATURES.md). La guía paso a paso está en [docs/GUIA_PRIMER_USO.md](docs/GUIA_PRIMER_USO.md). El perfil de uso real de la 1.3.70 está en [docs/PERFIL_1_3_70.md](docs/PERFIL_1_3_70.md).

## Capturas

Las vistas previas del simulador 3D (regeneradas con la 1.3.70) están en `docs/` (la carpeta `screenshots/` del árbol actual solo contiene un `.gitkeep`).

| Procedimiento | Vista previa |
| --- | --- |
| Linfadenectomía pélvica | ![Linfadenectomía pélvica](docs/preview_py3d.png) |
| Anastomosis de intestino delgado | ![Anastomosis](docs/preview_py3d_anastomosis.png) |
| TAMIS | ![TAMIS](docs/preview_py3d_tamis.png) |
| VATS izquierda | ![VATS](docs/preview_py3d_vats.png) |
| Uniportal (sleeve bronquial) | ![Uniportal](docs/preview_py3d_uniportal.png) |

Hay más previews (hemicolectomías, Ivor Lewis, TAMIS cierre, etc.) en [`docs/`](docs/).

#### Calentamiento y «Mi progreso»

Capturas reales del simulador en [`docs/manual/`](docs/manual/), regeneradas con la 1.3.70 y sin cámara con `python tools/capturas_manual.py` (salvo las dos de la pestaña Instructor, que son de la 1.3.47, cuando había 5 drills, y están marcadas). Los paneles usan **alumnos ficticios de ejemplo**; las de los drills salen del guion automático de `--demo` (marcadores sintéticos). Más detalle en la [guía](docs/GUIA_PRIMER_USO.md#calentamiento-antes-de-operar-1346-bloqueo-e-instructor-desde-1347).

| Drill (tecla) | Captura |
| --- | --- |
| R · Puntería | ![Puntería](docs/manual/drill_posicion.png) |
| S · Agarre y colocación | ![Agarre y colocación](docs/manual/drill_agarre.png) |
| T · Transferencia bimanual | ![Transferencia bimanual](docs/manual/drill_transferencia.png) |
| U · Clips | ![Clips](docs/manual/drill_clipaje.png) |
| V · Corte de forma | ![Corte de forma](docs/manual/drill_corte.png) |
| Tarjeta final | ![Tarjeta final del drill](docs/manual/tarjeta_final.png) |

| Pantalla | Captura |
| --- | --- |
| Menú con el grupo Calentamiento y candados | ![Menú con Calentamiento](docs/manual/menu_calentamiento.png) |
| Drill bloqueado (aviso con el motivo) | ![Drill bloqueado](docs/manual/menu_bloqueado.png) |
| Mi progreso · Procedimientos | ![Procedimientos](docs/manual/progreso_procedimientos.png) |
| Mi progreso · Habilidades (indicador del siguiente nivel) | ![Habilidades](docs/manual/progreso_habilidades.png) |
| Mi progreso · Instructor (todos los alumnos; captura de la 1.3.47) | ![Instructor](docs/manual/progreso_instructor.png) |
| Instructor deja «libre» a un alumno (captura de la 1.3.47) | ![Instructor, alumno libre](docs/manual/progreso_instructor_libre.png) |
| Menú de un alumno libre | ![Menú de un alumno libre](docs/manual/menu_libre.png) |


## Hardware

- Un box-trainer laparoscópico y una **cámara USB** (puerto directo, sin hub).
- **Marcadores ArUco de registro** (IDs 0-3, `DICT_4X4_50`, 25 mm de lado, centros en un rectángulo de 150 × 100 mm). Dos opciones equivalentes en geometría:
  - **Placa impresa en 3D, una sola pieza negra** ([tools/aruco_placa/](tools/aruco_placa/README.md)): solo se imprime lo negro (un filamento, PLA negro mate); el blanco es la superficie blanca mate de la caja. Al ser rígida, la posición relativa de los 4 marcadores queda fijada por la impresión, **sin recalibrar nada ni tocar código**. Los STL están en `tools/aruco_placa/stl/`.
  - **Hoja de papel** [docs/imprimir/hoja_aruco_A4.pdf](docs/imprimir/hoja_aruco_A4.pdf), impresa en A4 apaisado al 100 % («tamaño real», no «ajustar a página»), en papel mate. Cada cuadrado negro debe medir 25 mm.
- **Cinta mate cian** en las mordazas del instrumento izquierdo y **cinta mate verde** en las del derecho (una vuelta por mordaza, no las dos mordazas juntas).
- Opcional: collar ArUco de papel para el vástago ([docs/imprimir/collar_pinzas_aruco.pdf](docs/imprimir/collar_pinzas_aruco.pdf)). Va desactivado por defecto desde la 1.3.20.
- **Python 3.10, 3.11 o 3.12** para el motor 3D (Taichi no publica ruedas para 3.13 o superior). En Windows se recomienda una GPU NVIDIA con driver reciente; no hace falta instalar el CUDA Toolkit.
- Se ha trabajado y ajustado el motor en un portátil con **NVIDIA GeForce GTX 1050 de 4 GB** y en un portátil **Lenovo LOQ con NVIDIA GeForce RTX 5060**.

## Instalación y actualización

La guía completa está en [docs/GUIA_PRIMER_USO.md](docs/GUIA_PRIMER_USO.md).

**Windows (recomendado para el 3D):**

1. Instala Python 3.12 (también sirven 3.10 o 3.11; no uses 3.13+) y marca «Add python.exe to PATH».
2. Actualiza el driver NVIDIA.
3. Coloca el repositorio en una carpeta sin acentos ni espacios, por ejemplo `C:\Endotrainer`.
4. Doble clic en `run3d_windows.bat`. La primera vez crea `.venv3d`, instala [requirements-3d.txt](requirements-3d.txt) y abre el asistente.
5. Sin argumentos, el lanzador abre el **menú gráfico**. También puedes pasar un procedimiento o un drill, por ejemplo:
   - `run3d_windows.bat colecistectomia`
   - `run3d_windows.bat drill_agarre`
6. Utilidades: `run3d_windows.bat --setup` (asistente), `--check` (diagnóstico y calidad según FPS), `--selftest` (informe en `informes`), `--2d` (versión 2D, sin GPU). `alta.bat` abre el menú con calidad alta. **`actualizar.bat`** (1.3.49) hace `git pull --ff-only` en tu clon y luego abre el simulador como `run3d_windows.bat` (si hay cambios locales que lo impiden, lo explica, hace pausa y abre la versión que ya tienes).

**Actualizar a la última versión (Windows): doble clic en `actualizar.bat`.** Hace `git pull --ff-only` en tu clon y luego abre el simulador como `run3d_windows.bat` (acepta los mismos argumentos, p. ej. `actualizar.bat colecistectomia`). `config.yaml`, `calibracion_pinzas.json`, `sessions\` e `informes\` no se suben a git y no se tocan. Si git no está en el PATH usa el de GitHub Desktop o Git for Windows; si hay cambios locales que impiden la actualización, lo explica, hace pausa y abre la versión que ya tienes. Después de actualizar, revisa [las claves fijadas en tu `config.yaml`](#contexto-anatómico-y-perfil-de-uso-real-colecistectomía).

**Linux o macOS:**

```bash
./run3d.sh                          # arranca el procedimiento pelvis
./run3d.sh anastomosis
./run3d.sh colecistectomia
# Menú gráfico (run3d.sh sin argumentos no abre el menú; siempre pasa --proc):
#   .venv3d/bin/python main3d.py --menu
# Instalación manual:
#   python3.12 -m venv .venv3d
#   .venv3d/bin/pip install -r requirements-3d.txt
#   .venv3d/bin/python main3d.py --proc pelvis
```

Los drills de calentamiento se lanzan con `python main3d.py --proc drill_agarre` (también `drill_posicion`, `drill_transferencia`, `drill_clipaje`, `drill_corte`, `drill_energia`, `drill_esponja`, `drill_nudo_virtual`, `drill_sutura_continua`, `drill_needle_targeting`, `drill_ring_tower`, `drill_recorrer_intestino`, `drill_cateter`), o en Windows con `run3d_windows.bat drill_agarre`.

**Versión 2D (respaldo, sin el motor GPU):**

```bash
python3 -m venv .venv && source .venv/bin/activate   # en Windows: python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python main.py --camera 0
python main.py --test          # sin cámara, imagen sintética
```

## Calibración de las pinzas (tecla `c`)

Pulsa **`c`** en el simulador 3D para la calibración guiada: se calibra **una mano cada vez** y cada paso se captura solo cuando lo que pide el cartel se ve estable ~1,5 s (abrir del todo, cerrar del todo y, con la pinza cerrada, tocar los marcadores ArUco 0-1-2-3 para la alineación de la punta). `1`/`2` recalibran solo la izquierda/derecha, `a` repite solo la alineación y `z` cancela. Detalle en la [guía](docs/GUIA_PRIMER_USO.md#calibrar-las-pinzas-una-a-una-1348).

- **Hazla a la altura de trabajo** (la misma distancia de la cámara a las pinzas que usarás al operar). Es especialmente importante con `tracking.jaw_scale_norm` (activo por defecto con el contexto desde la 1.3.70), porque los umbrales quedan en unidades adimensionales ligadas a la apertura normalizada.
- Se guarda en `calibracion_pinzas.json` (junto a `config.yaml`; no se sube a git) y se carga sola al abrir. `grasp.por_mano` en `config.yaml` manda sobre el archivo.
- **Calibración automática (1.3.70, `tracking.jaw_auto`):** en los primeros segundos de uso y luego con adaptación lenta, el simulador ajusta los umbrales de cada mano con la apertura observada y los guarda como `auto_mordazas` en `calibracion_pinzas.json`. **La calibración manual con `c` siempre gana** (esa mano deja de ajustarse). Una calibración manual guardada en otras unidades (sin `jaw_scale_norm`) se ignora con un aviso y la automática toma el relevo hasta que recalibres con `c`.

## Contexto anatómico y perfil de uso real (colecistectomía)

El **contexto** de la colecistectomía añade los órganos alrededor del campo (hígado, duodeno, estómago, colon, epiplón, peritoneo), contacto que puntúa (`progreso_contexto.csv`), aspecto realista y halo en las estructuras críticas en alerta. Desde la 1.3.64 está **encendido por defecto**; se apaga con `contexto: off` en `config.yaml` o `--contexto off` en `main3d.py` (apagado = la colecistectomía de siempre). Las mejoras posteriores se encienden **solo con el contexto encendido**, cada una con su clave y respetando cualquier clave explícita de `config.yaml`:

| Versión | Qué se enciende por defecto con el contexto |
| --- | --- |
| 1.3.64 | Contexto anatómico; amortiguamiento, retorno guiado y soporte local del tejido; `grasp.lift_pausa_aviso` y `grasp.slip_stretch` 1,65; penalizaciones de técnica de clips (Anat P1) |
| 1.3.67–1.3.68 | **Vesícula deformable** (`sim3d_gpu.vesicula.on`; perforar la vesícula resta 5 puntos de seguridad por episodio) y los 5 efectos de render realista F6 (`render.f6`) |
| 1.3.69 | Seis mejoras de interacción con el tejido: correa de agarre, marcador sobre el tejido, intención de agarre + agarre blando (Maryland), disección roma, perforación contada una vez por episodio con retardo de rotura de uniones, y oclusión de la pinza real que excluye los cuadros ArUco (`oclusion_pinza.excluir_aruco`) |
| 1.3.70 | **Perfil de uso real** (`perfil_170`), ver abajo |

### Perfil 1.3.70 (`perfil_170`)

Lo activa la bandera `perfil_170_contexto_defecto` en `shared/sim3d_contexto.json` (bloque `contexto_cfg`), así que solo aplica en la colecistectomía **con el contexto encendido**; sin contexto el simulador es idéntico a la 1.3.69. **`perfil_170: off` en `config.yaml` revierte todo el perfil.** Qué incluye:

- `sim3d_gpu.vaso_proc {on: true, legacy: false}` y `sim3d_gpu.clip.on: true` (vasos vivos y clips), `sim3d_gpu.grasp.slip: true` (el tejido resbala de la pinza si se tira demasiado).
- **Proxy de contacto** (`sim3d_gpu.proxy`): la punta no atraviesa estructuras críticas ni hígado/órganos; el agarre, la disección y la energía usan la punta corregida, mientras que alertas, contacto con órganos y puntaje usan la punta cruda de la cámara. No se dibuja ningún instrumento.
- **Sombra de contacto** también sobre los órganos del contexto (`sim3d_gpu.sombra.contexto_altura`; intensidad 0,45 sin cambio).
- **Seguimiento:** filtro One Euro en la punta (`tracking.one_euro`), histéresis del ajuste de profundidad a la superficie (`tracking.depth.snap_histeresis`), `tracking.jaw_scale_norm`, `tracking.vision_worker` (visión fuera del hilo principal) y calibración automática de mordazas (`tracking.jaw_auto`).
- **Salida glfw** (`display.backend: glfw`; requiere `pip install glfw`): si glfw falta o falla, el simulador vuelve solo a la ventana de OpenCV.

La tabla completa de claves y valores por defecto está en [docs/PERFIL_1_3_70.md](docs/PERFIL_1_3_70.md) y comentada en [config.yaml.example](config.yaml.example).

> **Importante: las claves fijadas en tu `config.yaml` ganan a los defectos nuevos.** Una instalación que ya tiene `display.backend: opencv`, `tracking.vision_worker: false` o `tracking.jaw_scale_norm: false` seguirá con esos valores, y `tracking.smoothing` se ignora cuando One Euro está activo. Al arrancar con el perfil, la consola imprime `[aviso perfil 1.3.70]` por cada una de esas líneas. Para usar los defectos nuevos, borra esas líneas de tu `config.yaml` (o ponlas en `glfw`/`true`/`true`) y recalibra las pinzas con `c` una vez a la altura de trabajo. La plantilla `config.yaml.example` ya no fija esas claves.

## Pruebas

Los tests están en `tests/` y se ejecutan con pytest **archivo por archivo**, por ejemplo:

```bash
PYTHONPATH=. python -m pytest tests/test_v1_3_70.py -q -p no:cacheprovider
```

- **No ejecutes pytest con Taichi en paralelo**: un solo proceso a la vez (el estado de Taichi/GL se comparte y una pasada larga con muchos archivos en un mismo proceso puede terminar en segmentation fault).
- `tests/test_sim3d_m2.py` (hito 2: VATS, TAMIS, uniportal, colon, nudo y colisión) usa Taichi y el entorno con GPU; no forma parte de las pasadas rutinarias.
- Hay fallos conocidos y ajenos a la versión: `test_perf_3d.py::HudRegions::test_hud_draws_panel_and_text_with_bounded_cache` y dos de `test_r11_tamis_pared_anterior.py::TestTamisAvisoHUD`; `test_v1_3_66.py::...test_coste_post_tejido_alta_indicativo` es una prueba de tiempos que puede fallar si el equipo está ocupado.

## Estado y aviso importante

Esto es un **prototipo de entrenamiento**. **No es un dispositivo médico**, no está pensado para uso clínico y no sustituye la supervisión docente ni el entrenamiento formal.

La anatomía y las métricas son aproximadas. No se recogen datos de pacientes: la cámara debe apuntar solo a la caja de práctica; las sesiones se guardan en local (métricas y, si se activa, video de la caja).

La carpeta [`web/`](web/) es un **simulador web anterior, congelado**. Ya no se actualiza a la par del motor 3D de escritorio.


### Energía y disección en la colecistectomía

- **Cómo dar energía:** pulsa `I` (mayúscula) para cambiar el instrumento de la mano **derecha** a **Bipolar** o **Monopolar/Hook** (Maryland → Tijera → Bipolar → Monopolar); `i` (minúscula) cambia la izquierda. Después **mantén espacio** (pedal) con la punta sobre la grasa. Con los instrumentos por defecto (izquierda = grasper, derecha = Maryland) el pedal no da energía a la derecha, y la izquierda no da energía mientras agarra.
- **Cómo saber que está activa:** la barra de instrumentos (abajo a la derecha) muestra el instrumento de cada mano; la línea de la mano en el HUD dice **"+ ENERGÍA"**, sale humo y sube el contador "energía X s". `e` alterna el modo Max / Min.
- **La energía es la que diseca:** borra la grasa en ~3 mm alrededor de la punta cada 50 ms (avisa si estás a < 3 mm de una estructura crítica). La **disección roma** (cerrar del todo y abrir, o empujar con la pinza cerrada) solo **afina**: cada gesto retira muy poco tejido.

### Perfiles opcionales 1.3.71 y 1.3.72 (apagados)

`perfil_171: on` y `perfil_172: on` en `config.yaml` encienden las mejoras propuestas tras las pruebas del 15 dic 2026 (solo con el contexto). `perfil_172` incluye `perfil_171`: el **conducto cístico sigue al cuello** de la vesícula al traccionarla, la **grasa del Calot se abre** con la tracción, aviso de **tienda del colédoco**, **fondo semifijo** que admite tracción craneal y **vástagos de las pinzas reales visibles** con la oclusión. Detalle en [docs/PERFIL_1_3_71.md](docs/PERFIL_1_3_71.md) y [docs/PERFIL_1_3_72.md](docs/PERFIL_1_3_72.md).

### Novedades de la 1.3.78
- **Las tres mejoras de la 1.3.77 quedan encendidas por defecto**: `vesicula.malla_dibujo_fina`, `render.areolar` y `peritoneo.lamina_calot` (aprobado por Oswaldo el 26 dic 2026). Solo aplican con el contexto de la colecistectomía; con el contexto apagado nada cambia y el golden sigue igual. `perfil_177: on` sigue funcionando, pero ya es redundante porque es el comportamiento por defecto.
- **Para apagarlas**, una clave explícita en `false` en `config.yaml`: `sim3d_gpu.vesicula.malla_dibujo_fina: false`, `render.areolar: false` o `peritoneo.lamina_calot: false` (ver `config.yaml.example`). Con las tres en `false` el resultado es el de la 1.3.77 con todo apagado, bit a bit.
- **Identidad bit a bit** (CPU, 170 pasos con tracción de Hartmann): con el contexto apagado el resultado es el golden de siempre (tejido `00f075cfbf63fe0c`, imagen `9da988302229fa95`). Con el contexto encendido y las tres claves explícitas en `false`, el resultado es el de la 1.3.77 apagada (imagen `2403f5b8a514f62f`). El comportamiento por defecto con el contexto es el de `perfil_177` en la 1.3.77 (imagen `df207124bede3df5`), y la física del tejido no cambia (tejido `a5eb71863958b963`). Los hashes de GPU de referencia de la LOQ (RTX 5060), medidos en la 1.3.77, son `37fe6376513b3096` con el contexto apagado y `a503498485d6ad41` con el contexto encendido; en la 1.3.78 no se volvieron a medir en GPU.
- **Costo en la RTX 5060** (medido en la 1.3.77 con `perfil_177`, que equivale al nuevo comportamiento por defecto): con las tres encendidas, la física pasa de 15,8 a 17,0 ms por paso (+1,2 ms) y el render de 5,4 a 6,8 ms (+1,4 ms).

### Novedades de la 1.3.77
- **Tres mejoras opcionales de modelo y física**, apagadas por defecto. Con las tres apagadas el resultado es el de la 1.3.76 bit a bit. `perfil_177: on` en `config.yaml` las enciende juntas, solo con el contexto de la colecistectomía; no forman parte de `perfil_174`. Una clave explícita manda sobre el perfil.
- **`vesicula.malla_dibujo_fina`** (`sim3d_gpu.vesicula`): subdivisión de Loop solo para dibujar la vesícula deformable. Pasa de 642 a 2562 vértices y de 1280 a 5120 caras de dibujo, con silueta y brillos más suaves. La física sigue en 642 vértices. Las caras de una perforación siguen ocultas.
- **`render.areolar`** (`render`): material areolar translúcido en GLSL sobre la grasa del triángulo de Calot. Cordones pálidos orientados por el estiramiento local, más translucidez en la silueta y bordes fibrosos donde la grasa vecina ya se disecó. Sin colores didácticos. Necesita el shader realista (activo en la colecistectomía con contexto).
- **`peritoneo.lamina_calot`** (`peritoneo`): lámina peritoneal deformable (tela XPBD propia, separada del solver de tetraedros) sobre el infundíbulo y el triángulo de Calot, unida al borde hepático, a la vesícula y a la grasa. Se abre en ventana cuando la disección que ya hacen la tijera y la maryland (también la disección roma y la energía) quita grasa bajo la lámina; la tracción de la pinza real aumenta esa dosis. Los trozos que quedan sin unión se descartan. No usa gancho ni dibuja instrumentos.
- **Costo**: medido en el box, en CPU (Taichi CPU y render por software llvmpipe), porque la LOQ no estaba conectada. La lámina sola cuesta cerca de 1,1 ms por paso; el paso de física sube unos 2,6 ms con la lámina y unos 2,9 ms con `perfil_177`. Falta medirlo en la RTX 5060, igual que confirmar los hashes GPU apagados.

### Novedades de la 1.3.76
- **perfil_174 determinista en GPU** (sigue apagado por defecto): en la LOQ (RTX 5060) perfil_174 daba posiciones distintas en cada corrida. La causa es la reducción del volumen de la vesícula con `atomic_add` en el kernel fusionado de GPU; se nota en el tejido cuando `capsula_viva` o el acople del cístico hacen que la grasa dependa de la vesícula deformada. Nueva bandera `vesicula.reduccion_determinista` (OFF; perfil_174 la enciende): reducción paralela sin atómicos y en orden fijo. Con perfil_174 el hash se repite en 4 corridas. Con perfil_174 apagado nada cambia (hash GPU igual al de 1.3.73, contexto on y off).
- **Costo de perfil_174**: `capsula_viva` guarda en el host la copia de las cápsulas del solver mientras nadie más las escriba (mismo resultado bit a bit, menos lecturas de GPU). En la LOQ, ms/paso con contexto on: antes 26,96 frente a 44,72 (+66 %); ahora 33,68 frente a 36,88 (+9,5 %, medición ruidosa).
- **P0-1 en alta**: la zona «Por debajo de la línea R4U» pasa de x ≤ 0,0315 a x ≤ 0,0312 (solo con el contexto). Un tet de borde en x 31,25 mm daba aviso a s = 9 mm en alta. Ahora baja, media, alta y ultra no avisan en s = 9, 14, 20 y 26 mm, y sí avisan en s = 2 mm. Con el contexto apagado las zonas no cambian.
- **P0-2 (tracción de Hartmann)**: sin cambios. El cuello se queda en 9,5 mm por el cambio visual de la bolsa de Hartmann (sin él, 12,2 mm) y el ángulo llega a 76,3°, por debajo de 85° en todas las variantes probadas.
- **malla.desinvertir**: sin cambios; sigue apagado porque no corrige los tetraedros invertidos.

### Novedades de la 1.3.75
- **Solo herramientas** (revisión de Sec sobre la 1.3.74); el simulador no cambia. El hook `pre-commit` busca Python en `.venv`, luego `python3`, `python` y `py`, y si no encuentra ninguno avisa y bloquea el commit (H-1). `tools/check_sin_datos.py` termina con código 2 si git falla o si recibe un argumento desconocido, rechaza también comprimidos (`.zip .7z .tar .gz`...) y arrays `.npy .npz`, y revisa cambios de tipo (H-2, H-4). Las tomas antiguas sin `origen` dentro de `ml_capturas/` solo se aceptan si son **anteriores al 18 dic 2026**; si no, piden `--desidentificado` (H-3). `.gitignore` incluye `*.zip`, `*.7z` y `*.tar.gz` (H-5). El README de `tools/ml` avisa de que `core.hooksPath` sustituye a `.git/hooks` (H-6).

### Novedades de la 1.3.74
- **Halo de proximidad solo con la capa de ayuda** (decidido por Oswaldo): el halo amarillo/rojo de las estructuras críticas ya no aparece con el contexto normal; solo se dibuja con `contexto_ayuda: on` (capa de ayuda didáctica, apagada por defecto). `contexto_halo: false` lo sigue apagando aunque haya ayuda. Con el contexto apagado no cambia nada (golden intacto).
- **Zonas de grasa a preservar del cístico** (Anat P0-1, aprobado por Oswaldo, activo con el contexto): la zona «Por debajo de la línea R4U» se limita a x ≤ 0,0315 (colédoco y unión cístico-coledociana) y se añade «Caudal al cístico (hacia duodeno y colédoco)». Disecar sobre el cístico en s = 9, 14, 20 y 26 mm ya no da «GRASA A PRESERVAR»; en s = 2 mm (zona prohibida) sí avisa. Con el contexto apagado las zonas no cambian.
- **`perfil_174`** (propuesto, APAGADO; `perfil_174: on` en config.yaml, solo con el contexto de la colecistectomía):
  - Tracción del infundíbulo (Anat P0-2): acople del cístico y arrastre del Calot; las uniones del infundíbulo (u < 0,3) no disparan la suelta por `union_lecho`. Medido con la prueba de Anat (Hartmann 15 mm lateral): el cuello se desplaza 9,5 mm (criterio ≥ 10), el hueco cuello-cístico pasa de 4,4 a 4,6 mm, el ángulo cístico-hepático común de 67,7° a 76,3° (criterio ≥ 85°) y no hay suelta. Mejora respecto a 1.3.72, pero no llega a los criterios de ángulo ni de cuello.
  - Bolsa de Hartmann más marcada, cubrimiento de grasa de la A. hepática común/propia y de la A. cística, hepático derecho cubierto ≥ 2,5 mm, falda hepática visible, lobulillos del hígado desde detalle 1, peritoneo más oscuro y riñón derecho bajo el peritoneo, grasa con glóbulos más pequeños, vesícula ~30 % menos brillante, porta de 5,5 mm a z 0 y falciforme con tono graso en la base.
  - Phys: `malla.proyeccion_solver` (la grasa se proyecta a los mismos subsegmentos que usa el solver y se quitan astillas; sin tets invertidos en reposo) y `vesicula.capsula_viva` (la grasa choca con la vesícula deformada).
- **Phys, banderas apagadas por defecto:** `malla.desinvertir` (corrección de tets invertidos en `_project`; en las pruebas no logró desinvertir los tets del reposo, por eso no entra en `perfil_174`), `tear.reloj_sim` (desgarro, resbalón y perforación cuentan tiempo de simulación en vez de tiempo de pared) y `tear.medida: lambda_max` (estiramiento principal máximo; umbrales APROXIMADOS, sin recalibrar). Comentario de `asentar_home` corregido (se asienta CON home).
- **Caché de arranque:** la clave de la caché de `asentar_home` solo incluye lo que influye en el asentado (mismo resultado bit a bit, más aciertos).
- **Herramientas ML (revisión de Sec de v1.3.73):** `--meta` ya no prueba el origen de un video: se exige el JSON completo de `grabar_dataset.py` junto al AVI y el SHA-256 del AVI guardado al grabar (es una comprobación declarativa). Una carpeta de salida que ya existía y es tuya pasa a 0700. Un video inexistente termina con «no se pudo leer el video N», sin ruta. Las tomas antiguas dentro de `ml_capturas/` con su JSON antiguo se reconocen. `.gitignore` añade `*.mpg`, `*.mpeg`, `*.mts`, `*.m2ts`, `*.webm` y `lightning_logs/`. Nuevo `tools/check_sin_datos.py` y hook opcional `tools/hooks/pre-commit` (`git config core.hooksPath tools/hooks`) que rechazan videos, `.jsonl` e imágenes fuera de `docs/`, `screenshots/` y `tools/aruco_placa/`.

### Novedades de la 1.3.73
- **Seguridad y privacidad de las herramientas ML** (`tools/ml`, revisión de seguridad; el simulador no cambia): salidas privadas (carpetas 0700 y archivos 0600, sin seguir enlaces), `--salida` dentro del repositorio solo en carpetas ignoradas por git, ID neutro `caso_0001`... en lugar del nombre del video, `--desidentificado` obligatorio para videos externos (las tomas de `grabar_dataset.py` siguen igual), sin leer en silencio un `config.yaml` junto al video, tomas que nunca se sobrescriben y JSON guardado también al salir. `.gitignore` ignora `*.avi`, `*.mov`, `*.mkv`, `*.jsonl`, `datasets/`, `labels/`, `wandb/` y `config.yaml.antes*`. Instrumentos: el portaagujas sustituye al gancho, con las medidas pivote-punta del 18 dic 2026. Detalle en [tools/ml/README.md](tools/ml/README.md).

### Novedades de la 1.3.72
- **`perfil_172`** (opt-in, apagado; incluye `perfil_171`), tras la prueba en vivo del 15 dic 2026 (ver [docs/PERFIL_1_3_72.md](docs/PERFIL_1_3_72.md)): al traccionar la vesícula el conducto cístico se mueve con el cuello (el extremo del colédoco sigue fijo), la grasa del Calot se arrastra y abre el triángulo, aviso de tienda del colédoco, fondo semifijo con tracción craneal y oclusión que vuelve a mostrar los vástagos reales. Sin el perfil, todo igual que la 1.3.71.
- Guía de energía en la colecistectomía: `I` / `i` para poner Bipolar o Monopolar/Hook y mantener espacio (ver «Energía y disección en la colecistectomía»).

### Novedades de la 1.3.71
- Arreglos del diagnóstico de la sesión del 15 dic 2026 (ver [docs/PERFIL_1_3_71.md](docs/PERFIL_1_3_71.md)): intención de agarre más tolerante, disección roma que espera la intención, agarre y liberación por tracción de la vesícula, `home_local` contra los tirones de física, oclusión de la pinza real más limpia y sombra de contacto de las puntas reales. Todo va en `perfil_171: on`, que viene **apagado**; sin él, todo funciona igual que en la 1.3.70.
- Consejo final de control vascular actualizado (con `vaso_proc`), arreglado el cierre inesperado de la pestaña Habilidades y la medalla "Circuito completo" cuenta los drills reales.

### Novedades de la 1.3.70
- **Perfil de uso real** de la colecistectomía con contexto (ver arriba y [docs/PERFIL_1_3_70.md](docs/PERFIL_1_3_70.md)): vaso_proc + clip, `grasp.slip`, proxy de contacto, sombra de contacto sobre los órganos, histéresis de profundidad, One Euro, `jaw_scale_norm`, `vision_worker`, salida glfw con respaldo a OpenCV y calibración automática de mordazas. Sin contexto, todo igual que la 1.3.69; `perfil_170: off` lo revierte.
- Calibración de mordazas: la manual (`c`) siempre gana; recalíbrala una vez a la altura de trabajo.
- La plantilla `config.yaml.example` ya no fija `display.backend`, `tracking.vision_worker`, `tracking.smoothing` ni `tracking.jaw_scale_norm`.

### Novedades de la 1.3.69
- Seis mejoras de interacción con el tejido (correa de agarre, marcador sobre el tejido, intención + agarre blando, disección roma, perforación por episodio, oclusión sin cuadros ArUco), encendidas por defecto solo en la colecistectomía con contexto.

### Novedades de la 1.3.68
- Banderas de práctica de Anat P1/P2 (apagadas) y, aprobado por Oswaldo, vesícula deformable y efectos F6 encendidos por defecto con el contexto; `corte_cerca_clip` −3.

### Novedades de la 1.3.67
- **Vesícula deformable** (caparazón XPBD de 642 vértices, uniones al lecho rompibles, perforación y bilis); perforarla resta 5 puntos de seguridad.

### Novedades de la 1.3.65–1.3.66
- Sin banda AR de la engrapadora (ningún instrumento virtual dibujado) y caché en disco del reposo asentado.
- Render realista F6 (película húmeda, SSS por espesor, tensión realista, isquemia distal, humo suave), apagado por defecto en 1.3.66.

<details>
<summary>Historial de novedades 1.3.47 – 1.3.64</summary>

### Novedades de la 1.3.64
- **Engrapado sobre el tejido, vessel loop y métrica de contratracción (Bloque D, fase F4), apagado por defecto** (`sim3d_gpu.grapado.on`, `sim3d_gpu.vessel_loop.on`): la engrapadora comprime y blanquea el tejido, pide 10 s de espera en vasos y 15 s en parénquima (si disparas antes, rezuma) y deja la línea de grapas con su brecha. El vessel loop eleva un vaso vivo. La contratracción (`contratraccion_pct` en el CSV) se mide siempre, sin cambiar la física. Con el contexto encendido el duodeno ya no tapa la vista y la vesícula entra en el encuadre inicial.
- **Cambio de valores por defecto (aprobado por Oswaldo):** la pausa del auto-levantado con tracción por encima del aviso (`grasp.lift_pausa_aviso`) viene encendida y el umbral de resbalón (`grasp.slip_stretch`) sube a 1,65. Para volver a lo anterior: `sim3d_gpu: {grasp: {lift_pausa_aviso: false, slip_stretch: 1.45}}` en config.yaml.
- **Física del tejido encendida por defecto (aprobado por Oswaldo):** amortiguamiento (`amort`), retorno guiado tras soltar (`retorno`) y soporte local (`soporte`) vienen en ON; para la física de siempre pon `on: false` en cada uno bajo `sim3d_gpu` de config.yaml.
- **Penalizaciones de técnica de clips (Anat P1, aprobadas por Oswaldo; con contexto y `vaso_proc` encendidos):** corte fuera de la zona de corte −4; energía bipolar sobre el conducto cístico = sello prohibido −10 (una vez por sello, sin doble conteo); fuga biliar −5. Pesos en `contexto_cfg.penalizaciones_p1`; columnas `p1_*` al final de progreso.csv.
- **Contexto anatómico de la colecistectomía encendido por defecto (aprobado por Oswaldo):** órganos alrededor, contacto que puntúa (progreso_contexto.csv) y aspecto realista sin tener que pedirlo. Para apagarlo: `contexto: off` en config.yaml o `--contexto off`.

### Novedades de la 1.3.63
- **Revisión de Phys y de Anat, sin cambios de puntuación.** Con el contexto encendido la óptica arranca más cerca (el campo llena ~91 % de la imagen), la grasa del triángulo baja en rampa suave y su borde ya no sale en escalones. Los eventos de los vasos vivos son más correctos: el conducto cortado sin clipar da **fuga biliar** (no sangrado arterial) y los sellos se clasifican por su extensión. Hay un rol **clip** opcional (`sim3d_gpu.clip.on`, apagado) con clip gris en V. Varias mejoras de rendimiento (reset más rápido, vaso sin reconstruir la malla cada frame).

### Novedades de la 1.3.62
- **Sangrado, control, succión e irrigación (Bloque D, fase F3 de Phys), apagado por defecto** (`sim3d_gpu.sangrado_proc.on`, `sim3d_gpu.succion.on`): el caudal sigue Q ∝ r⁴ (1,5 ml/s a 2 mm, tope 3 ml/s), la arteria late a 75 lpm con chorro y la sangre se acumula en un charco realista; la pinza cerrada encima reduce el caudal ×0,1, el venoso coagula a los 20 s y el arterial necesita sello bipolar. Con el rol **Succión/Irrig.** (i/I) la pinza cerrada aspira 8 ml/s y el pedal irriga; no se dibuja ningún instrumento. Columnas nuevas al final del CSV (`sangre_ml`, `sangrado_control_s`, `succion_ml`, …).

### Novedades de la 1.3.61
- **Retorno guiado tras soltar (revisión de Phys), apagado por defecto** (`sim3d_gpu.retorno: {on: false, tau_s: 0.12, fin_frac: 0.012}`): el tejido vuelve a su sitio en ~0,3 s sin rebote (undershoot 0,02 mm frente a 1,2 mm). El soporte local se ancla al reposo asentado y los cabos cortados ya no vuelven a su sitio; `zonas_rigidez` avisa e ignora `mat` desconocido o `mult` fuera de 0,1–50.
- **Vasos vivos (Bloque D, fase F2 de Phys), apagado por defecto** (`sim3d_gpu.vaso_proc.on`): el conducto cístico y la arteria cística son curvas con **pretensión** (`vaso.prestretch` 1,2). La bipolar cerrada con energía los **sella** (se blanquean y aplanan), la tijera los **corta** y los cabos **se retraen**. Cortar entre dos sellos separados ≥ 6 mm es un corte limpio; cortar sin sellar **sangra** (se controla con energía, como siempre). Con el contexto encendido, las zonas de clip/corte de Anat (invisibles) clasifican cada sello y corte. Apagado = 1.3.60 idéntico.
- **Colecistectomía (revisión de Anat, solo con el contexto encendido):** la grasa ya no se ve como un bloque (borde fino en rampa, sin paredes), cara inferior del hígado continua detrás del triángulo, epiplón menor con bordes irregulares y la óptica arranca 3 cm más adentro por el mismo eje (`virtual_scope.avance_m`; `+`/`-` siguen ajustando).

### Novedades de la 1.3.60
- **Colecistectomía más parecida al LAP Mentor** (spec de Anat, solo con `--contexto on`; con el contexto apagado todo queda igual que en la 1.3.59): vesícula en **pera** (cuello fino, bolsa de Hartmann y fondo de ~34 mm sobre el hígado), **grasa del triángulo con huella poligonal y bordes en rampa** (sin el bloque rectangular), **hígado continuo** detrás del triángulo, placa cística bajo la vesícula, colédoco cubierto de grasa y **colores nuevos** (hígado, vesícula gris perla rosada, grasa más naranja junto al cuello, arteria). El color de la vesícula se cambia con `contexto_vesicula_color` en `config.yaml` (queda pendiente tu visto bueno). Las referencias didácticas solo se ven con `contexto_ayuda: on`.
- **Física del tejido (Bloque D, fase F1 de Phys), todo apagado por defecto:** amortiguamiento XPBD (`sim3d_gpu.amort`), soporte local que devuelve la grasa a su sitio (`sim3d_gpu.soporte`), rigidez por zona (`sim3d_gpu.zonas_rigidez`) y agarre que **resbala** si estiras demasiado (`grasp.slip`). Apagado = 1.3.59 idéntico.

### Novedades de la 1.3.59
**Fase 1 de las ideas de los videos de referencia (LapSim / LAP Mentor):**
- **Freeze de la pinza asistente** (`f` = mano asistente, `F` = la otra, o el botón de la barra): congela el agarre y la tracción de esa mano. Se suelta con otra pulsación **o volviendo a agarrar con esa pinza real** (abrir y cerrar cerca del punto sujeto, `instrumentos.freeze_reagarre_mm`, 25 mm). El HUD dice qué mano está congelada y en el tejido solo aparece una **marca pequeña** (anillo con «F»); nunca una pinza virtual.
- **Ocultar interfaz** (`H`): ahora también oculta los mensajes de acierto de los drills; los errores, avisos de seguridad y el borde de alerta siguen. Con la interfaz oculta, la barra muestra «FREEZE IZQ/DER» si hay una mano congelada.
- **Drill 7 · Recorrer intestino** (`drill_recorrer_intestino`, tipo LapSim *Handling Intestines*): intestino blando sobre su mesenterio amarillo, con banda amarilla de **INICIO** y verde de **META**. Se recorre **mano sobre mano** hasta la longitud pedida (25 cm estudiante, 40 cm residente/cirujano; `largo_objetivo_cm`). Errores: saltos largos (`paso_max_mm`), soltar con las dos pinzas (cirujano) y repetir mano (residente/cirujano); hay que empezar en la banda de inicio. Las asas sueltas caen con gravedad amortiguada y estirar el mesenterio avisa. El informe da la distancia real recorrida.
- **Drill 8 · Inserción de catéter** (`drill_cateter`): 1) incisión con **tijeretazo real** (abrir y cerrar) en la zona marcada del conducto, 2) tomar el catéter y meterlo por la incisión siguiendo el conducto hasta `insercion_mm`, 3) fijarlo pasando el **lazo** sobre el tramo con catéter. Errores: incisión fuera de zona, lazo sin catéter o fuera del tramo.
- Detección (opcional, **apagado** por defecto hasta validarlo con grabaciones): `tracking.jaw_eje_suave` (eje de la punta continuo entre PCA y vástago) y `tracking.jaw_ref_persist_s` (conserva la referencia de la funda unos segundos tras perder la pinza).

### Novedades de la 1.3.58
**Objetos blandos en los drills** (pedido tras probar la 1.3.57):
- **Transferencia (y agarre):** la ficha es una **pelota blanda**: se aplasta entre las mordazas según cuánto cierras, sigue a la punta y **rebota** al soltarla. La lógica de agarre/pase/caída no cambia (mismo banco).
- **Clipaje:** el vaso es una **varilla blanda** empotrada en los extremos. La pinza **izquierda** lo sujeta y lo tracciona; una punta **cerrada** lo empuja (abierta lo rodea). Con la **derecha** (aplicador) ves el clip abierto junto al vaso y **se va cerrando** con la mordaza, pellizcando el vaso; queda puesto tras `cierre_s` y **solo donde están las mordazas**.
- **Corte:** el círculo está dibujado en una **gasa** clavada en las esquinas. La izquierda la sujeta y la **tensa**; la tijera (derecha) **solo corta con un tijeretazo real**: abrir con las hojas sobre la línea y cerrar. La incisión crece con el cierre y la gasa se abre. Cerrada y arrastrada **no corta**. La energía (espacio) sigue igual.
- Claves nuevas en `config.yaml` → `entrenamiento: drills: <id>: comun:` (ver `config.yaml.example`): `bola*`, `vaso_blando`, `mano_clip`, `clip_largo_mm`, `vaso_*`, `modo_mordaza` (`tijera` | `barrido` = 1.3.57), `mano_tijera`, `largo_corte_mm`, `tela*`, `exige_traccion`, `rampa_cierre_s`.

### Novedades de la 1.3.57
- Banco de regresión aplicado a `jaw_robust` y `jaw_scale_norm`: siguen **apagados** (empeoran en las grabaciones reales; scale_norm exige recalibrar).
- `tracking.jaw_tip_curva: true` (opcional): punta de la Maryland/tijera curva desde el tramo distal de la funda.
- `tracking.jaw_ref_semilla: true` (opcional): el tamaño de UNA funda medido en la calibración se guarda y sirve de arranque.
- `--setup`: tecla **b** en el resumen fija la exposición y el balance de blancos actuales en config.yaml.
- `tools/fundas_mordaza/fundas_canto_distal.py`: Maryland y tijera con capuchón distal (STL + vistas previas).

### Novedades de la 1.3.56

**Pase bimanual arreglado y banco de replay.** El drill de transferencia marcaba 0 pases porque la punta derecha salía ~4 cm «arriba» (profundidad monocular) y lejos en XY; ahora el pase se mide en la imagen (distancia al rayo), soltar requiere ABIERTA sostenida y una ficha soltada puede recogerse 0.35 s. En la grabación real: 3 pases y 1 objetivo (antes 0).
**Cómo activo el replay:** pon `session.record_video: true` en config.yaml, entrena normal (se guarda AVI + JSONL en `sessions/video`) y luego:
`python tools/replay_video.py sessions/video --config config.yaml --calib calibracion_pinzas.json --out base.json` (después `--baseline base.json` para comparar) y
`python tools/replay_sim.py sessions/video/<archivo>.avi --drill drill_transferencia --config config.yaml --calib calibracion_pinzas.json`.

- **Pinza virtual eliminada:** no se dibuja ningún instrumento virtual en ninguna modalidad (las claves `render.pinza_virtual*` se ignoran). Lo que parecía una pinza virtual blanca que hundía el modelo era el oclusor de la pinza real mostrando la hoja blanca; ahora el oclusor solo deja ver los píxeles de la pinza (oscuros o de la funda), siempre delante del tejido, y va en el rayo de la punta real.

### Novedades de la 1.3.55

- **Sin pinza virtual «fantasma»:** con `render.pinza_virtual: false` no se dibuja ninguna pinza con la cámara activa, aunque el seguimiento pierda una mano (antes, una mano congelada con Freeze y perdida por el tracker se dibujaba como pinza virtual). Solo el cursor del ratón (`u`) se dibuja. Las claves de `config.yaml` con texto (`"false"`) ya no cuentan como verdaderas.
- **Apertura automática de la pinza (`tracking.apertura_auto`):** si el umbral de ABIERTA de la calibración nunca se alcanza (p. ej. calibraste con la pinza muy abierta o cerca de la cámara y trabajas más lejos), se usa uno efectivo y se avisa; recalibra esa mano con la tecla `1` (izquierda) o `2` (derecha) a la distancia de trabajo.

### Novedades de la 1.3.54

- **Shader realista de tejido húmedo (`render.shader_realista`, activo por defecto en la colecistectomía):** look tipo LAP Mentor sin salir de Python/ModernGL. Doble lóbulo especular (película serosa nítida + brillo ancho) con luz coaxial del laparoscopio, *subsurface scattering* aproximado (tejido traslúcido, no plástico), relieve procedural por material en coordenadas de reposo (no se desliza al deformar): **grasa** en glóbulos amarillo-dorados con surcos y capilares, **vesícula** verde oliva traslúcida con red de capilares, **hígado/lecho** rojo-marrón con microlobulillos, **conductos y arterias** con brillo tubular y realce de silueta, **duodeno** con serosa rosada y vasos subserosos. Oclusión por pliegues y por contacto entre estructuras, rebote rojizo de cavidad, viñeta óptica y *tone-mapping* fílmico ACES (los brillos ya no se queman en blanco).
- **Tecla `w`:** alterna el aspecto realista / clásico en vivo (sin recompilar). En `config.yaml`: `render: {shader_realista: true}` lo activa en cualquier procedimiento y `false` lo apaga (imagen idéntica a la 1.3.53).

### Novedades de la 1.3.53

- **Needle Targeting (drill D, `drill_needle_targeting`):** dianas 3D a distintas alturas y orientaciones (4/5/6 según nivel). Se pasa la punta de la aguja curva por el centro de la diana activa (amarilla); el anillo queda **verde** si la aguja entra casi paralela a la normal (≤ 30/25/20° según nivel) y **amarillo** si entra oblicua. Golpear el borde o soltar la aguja penaliza; en residente y cirujano cada diana pide una mano (obliga a **transferir** la aguja). Flechas de pronación/supinación (`l`/`L`), **Reset Needle** con `N` o el botón.
- **Ring Tower Transfer (drill O, `drill_ring_tower`):** varillas flexibles (XPBD, base empotrada) curvas e inclinadas con anillos de color. Se toma el anillo, se **desliza siguiendo la curva** hasta sacarlo por la punta, se transfiere a la otra mano y se ensarta en la torre de su mismo color. Si se fuerza la varilla se pone **ámbar** y luego **roja** con halo rojo, y cuenta como exceso de fuerza.
- **Anatomía AR (`anatomia_ar`, tecla `A`; `D` cambia de preset):** zonas anatómicas pegadas a la superficie 3D (presets pelvis/recto: uréter, vasos ilíacos y mesentéricos; VATS: hilio y arteria pulmonar, frénico; inguinal: vejiga, triángulos *of doom* y *of pain*). Tocar con la **pinza roma** (Grasper) ilumina la zona con un parche verde semitransparente y su nombre; modo pregunta con aciertos y errores.
- **Engrapadora (`engrapadora`):** nuevo rol en el selector rápido (`i`/`I`). Cartucho **35 mm vascular** o **60 mm lineal** (`G`), banda verde AR de alineación (ámbar si el vaso sobresale), compresión con barra en el HUD (**3 s práctica / 10 s realista**, `M`) y disparo con el pedal (espacio): dos líneas de grapas plateadas y corte limpio entre ellas; sin sangrado si el vaso quedó dentro de la zona.
- **Arreglo:** en la ventana OpenCV la **flecha arriba** ya no dispara *Reset Needle* (antes llegaba como la letra `R`); ahora solo `N` o el botón.
- Métricas nuevas al **final** de los CSV: `dianas_limpias`, `anillos_colocados`, `flexion_excesiva_eventos`, `anatomia_aciertos`, `anatomia_errores`, `grapados`.

### Novedades de la 1.3.52

- **Sutura y nudo con hilo virtual (sin hilo físico):** aguja curva 3D (½ círculo, radio 12 mm) que se toma cerrando la mordaza sobre ella y sigue el eje de la pinza; si la otra pinza cierra sobre la aguja hay **transferencia mano a mano sin saltos**. Hilo deformable XPBD (azul con **cola amarilla**, ~15 % final) que choca consigo mismo y con las dos pinzas, de modo que se puede **enrollar alrededor del portaagujas**. **Reset Needle**: tecla `N` o el botón abajo a la izquierda.
- **Paso de aguja guiado:** punto **amarillo** = objetivo activo, se vuelve **verde** al atravesarlo; anillo verde si la aguja entra casi perpendicular (≤ 20° con la normal) y amarillo si no. Cada punto extraído y tensado **aproxima los bordes** de la herida de forma visible.
- **Nudo intracorpóreo:** se cuenta el enrollamiento del hilo alrededor de la otra pinza (1 vuelta = seminudo, 2 = nudo de cirujano); al tomar la cola amarilla y **tensar en escuadra** (direcciones opuestas) con tensión suficiente aparece un **destello verde** y el cierre queda bloqueado. Si falta tensión o la tracción no es opuesta: *«Aprieta más el nudo»* / *«Tensa en escuadra»*.
- **Guías para pinza recta:** flechas verdes curvas de **pronación/supinación** alrededor del vástago cuando el plano de la aguja no es el óptimo (`l` = pronar, `L` = supinar la aguja en el portaagujas, porque la cámara no ve el giro de la pinza) y **micro-guía por paso** abajo a la izquierda (se oculta con `H`).
- **Dos ejercicios nuevos:** **Nudo virtual** (drill Y, `drill_nudo_virtual`) y **Sutura continua** (drill Z, `drill_sutura_continua`: 4 puntos tipo *railroad* + nudo final), con métricas uniformes (economía, choques, tensión excesiva del hilo, salidas de campo).

### Novedades de la 1.3.51

- **Disección con energía (drill W, `drill_energia`):** fascia que se vaporiza con monopolar/hook sobre un plano de vasos; la **bipolar tipo LigaSure** (mordaza cerrada + energía) sella de forma progresiva (`Max` ~1,0 s, `Min` ~1,5 s; tecla `e`), aplana el vaso y lo vira de rojo a blanco y a carbón si te pasas, con indicadores **Seal / Cut** en pantalla. Cortar entre dos sellos separados (6–8 mm según dificultad) da **corte limpio**; cortar un vaso sin sellar dispara un **sangrado arterial pulsátil** que se acumula y se controla al instante coagulando el muñón (queda registrado como complicación).
- **Esponja móvil de sutura (drill X, `drill_esponja`):** la esponja es un cuerpo rígido con fricción *stick-slip*; si empujas la aguja sin sujetarla (contratracción con la otra pinza en el borde) se desliza y gira.
- **Selector rápido de instrumento por mano** (sin cambiar la pinza física): barra abajo a la derecha o teclas `i` (izquierda) / `I` (derecha): Grasper, Maryland, Tijera, Bipolar, Monopolar/Hook, Engrapadora, Succión/Irrigación. **Freeze** de la mano asistente (`f`; `F` la otra) para mantener la tracción sin sostenerla, y **Hide UI** (`H`) para practicar sin paneles. El pedal (espacio) también activa la mano con rol de energía.
- **Feedback visual en lugar de háptica:** mapa de tensión en el tejido (neutro → ámbar → rojo, `render.mapa_tension`) y efectos cortos: anillo cian al pinzar bien, halo rojo por choque de pinzas o tracción excesiva, chispas/humo (monopolar), arco azul (bipolar), chorro de sangrado y destello de coagulación.
- **Métricas uniformes** en todos los ejercicios (economía de movimiento por mano, choques entre pinzas, tiempo con tensión excesiva, salidas de campo), añadidas **al final** de `progreso.csv` y `entrenamiento.csv`. Solo penalizan en los ejercicios nuevos: las puntuaciones anteriores no cambian.
- Base para los Bloques B y C: `ToolCollider` (cápsula por pinza), cola `fx_events` y solver de hilo `curve_xpbd` (NumPy, probado).

### Novedades de la 1.3.50

- **Sin pinza virtual en ninguna modalidad:** tampoco en el laparoscopio virtual (`v`) se dibuja ya la pinza de las manos reales (`render.pinza_virtual: false`; `true` la devuelve). Las puntas rastreadas siguen siendo los puntos de interacción.
- **Profundidad con la pinza cerrada sin frame abierto previo** (p. ej. al entrar a un ejercicio con la pinza ya cerrada): el área de las 2 fundas fusionadas se divide por el `k_fusion` de esa mano (calibrado, guardado en `calibracion_pinzas.json`; 1,5 si falta) antes de usar su `marker_mm`. Antes la punta salía flotando sobre el tejido.
- **Mira de la calibración con distorsión de lente** (`dist`) y **continuidad de borde más estricta** (`tracking.jaw_border_continuity_frac: 0.10`, ~70 px en 720p).

### Novedades de la 1.3.49

- **Punta = extremo distal de la funda** (no su centroide, que quedaba ~9-10 mm atrás con fundas de 11-19 mm). Mismo punto con la pinza abierta (2 cintas) y cerrada. `tracking.jaw_tip_mode: centroide` vuelve a 1.3.48.
- **Calibración guiada más fácil de completar:** el panel de arriba a la izquierda se oculta (tapaba el ID 0); en los toques el cartel va al centro, con una **mira sobre el marcador pedido** y la **punta detectada** en pantalla. La hoja se **congela** durante los 4 toques (aunque la pinza tape esquinas) y avisa si se mueve. El toque vale si el marcador pedido es el más cercano y está a ≤ 100 mm.
- **Profundidad por mano:** los 4 toques miden el tamaño efectivo de la funda de cada pinza (`marker_mm`), corregido por la fusión de las dos cintas al cerrar; se guarda en `calibracion_pinzas.json`.
- **Hoja con 2 marcadores sin deriva acumulada** (guardas también respecto a la última pose con ≥ 3 marcadores). La cinta que toca el borde de la imagen ya no se descarta si es la que se seguía. Calibrar un color ya no exige brillo mínimo alto (V mínimo ≤ 85).

### Novedades de la 1.3.48

- **Sin pinza virtual en AR:** la pinza virtual ya no se dibuja sobre la imagen (nunca coincidía con la real). Las puntas rastreadas y ABIERTA/CERRADA siguen siendo puntos de interacción invisibles y la pinza real sigue tapando el tejido. `render.pinza_virtual_ar: true` vuelve a 1.3.47; el laparoscopio virtual (`v`) sigue dibujando el instrumento.
- **Calibración guiada, una pinza a la vez** (`C`): por mano, abierta → cerrada → 4 toques de alineación sobre los marcadores de la hoja, con cartel grande, **captura automática** a los ~1,5 s estables (cuenta atrás), comprobación de color en vivo y error residual en mm. `1`/`2` = solo una mano, `a` = solo alineación, `Z` = cancelar. Se guarda en `calibracion_pinzas.json` y se carga sola.
- **Hoja ArUco con 2 marcadores:** la pose ya no se congela; se refina con guardas (`aruco.dos_marcadores`).
- **Segunda cinta de la mordaza:** el límite de separación escala con el tamaño de la cinta (`tracking.jaw_second_far_size_mult`).
- Guía con capturas: [guía](docs/GUIA_PRIMER_USO.md), [FEATURES.md](FEATURES.md). Las teclas R–V no cambian.

### Novedades de la 1.3.47

- **Bloqueo obligatorio** de los drills (un drill abre con ≥ 2★ en el anterior; una dificultad forzada no supera la ganada). `entrenamiento.progresion.bloqueo_obligatorio: false` vuelve a solo recomendar. Los procedimientos no se bloquean.
- **Instructor «libre»:** en *Mi progreso → Instructor*, `L` o clic en «Libre» abre todos los drills a un alumno; se guarda en `sessions/entrenamiento_desbloqueos.csv`. Sin cuentas ni contraseña (`progresion.instructor_desbloqueo: false` lo desactiva; `progresion.libres` fija alumnos libres).
- **Umbrales de estrellas** configurables (`entrenamiento.puntuacion.estrellas_2` / `estrellas_3`, por defecto 60 y 85).
- **Corte (drill V):** vale la pinza cerrada, la energía o ambas (`entrenamiento.corte.acepta`, por defecto ambas).
- **Instructor:** lista de todos los alumnos con dificultad actual por drill, drills abiertos y lista desplazable; *Habilidades* muestra el siguiente nivel con candado.
- **Manuales con capturas** ([guía](docs/GUIA_PRIMER_USO.md), [FEATURES.md](FEATURES.md), `docs/manual/`). Las teclas R–V no cambian.
- Los ajustes están en el bloque `entrenamiento:` de [`config.yaml.example`](config.yaml.example).


</details>

## English notes for two earlier releases

The documentation is in Spanish. These two short English summaries are kept for reference; see the Spanish «Novedades» sections above for details. For the current release see «Novedades de la 1.3.73» (security and privacy fixes for the ML tools in `tools/ml`; the simulator is unchanged from 1.3.72, whose opt-in `perfil_172` makes the cystic duct follows gallbladder traction, Calot fat opens, CBD tenting warning, semi-fixed fundus, real instrument shafts visible again; energy: set the right hand to Bipolar/Monopolar with `I`, then hold space).

### What's new in 1.3.59
- **Freeze of the assisting forceps** (hotkey `f` / `F`, or the toolbar button): freezes that hand's grasp and traction; it is released by pressing again or by re-grasping with the real forceps (open and close near the held point, `instrumentos.freeze_reagarre_mm`). Only a small marker is drawn on the tissue, never a virtual forceps.
- **Hide UI** (`H`) now also hides the drills' success messages; errors, safety warnings and the alert border stay visible.
- **Two new drills:** `drill_recorrer_intestino` (hand-over-hand bowel running, LapSim *Handling Intestines* style) and `drill_cateter` (incision with a real scissor cut, catheter insertion along the duct, and a loop to secure it).
- Optional tracking options, **off** by default until validated with recordings: `tracking.jaw_eje_suave` and `tracking.jaw_ref_persist_s`.

### What's new in 1.3.60
- **Cholecystectomy closer to the LAP Mentor reference** (only with the anatomical context on, `--contexto on`; with it off everything is as in 1.3.59): pear-shaped gallbladder, polygonal fat of the triangle with ramped edges, a continuous liver behind the triangle, cystic plate, fat-covered common bile duct and new colors (the gallbladder color is set with `contexto_vesicula_color` in `config.yaml`). Didactic references are shown only with `contexto_ayuda: on`.
- **Tissue physics (Block D, phase F1), all off by default:** XPBD damping, local support that returns fat to its place, per-zone stiffness and a grasp that slips when stretched too far. Off = identical to 1.3.59.

## Versionado

La versión actual del código es **1.3.70** (`endotrainer.__version__`; también `version` en `shared/endotrainer_data.json`). El detalle de cada entrega está en el historial de git (un commit de funciones y uno de versión por entrega).

## Autor

Oswaldo Natanael González Rivera ([knumos](https://github.com/knumos)), médico residente de oncología quirúrgica en México.

## Licencia

© 2026 Oswaldo Natanael González Rivera. Todos los derechos reservados. El código es visible como referencia; no se otorga permiso para copiarlo, modificarlo, distribuirlo ni usarlo, con fines comerciales o de cualquier otro tipo, sin autorización escrita del autor.

© 2026 Oswaldo Natanael González Rivera. All rights reserved. Code is visible for reference; no permission is granted to copy, modify, distribute or use it, commercially or otherwise, without the author's written permission.
