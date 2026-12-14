# Endotrainer AR

Prototipo de realidad aumentada para entrenar cirugía laparoscópica y de mínima invasión en un box-trainer, con instrumentos reales y una cámara USB.

An augmented-reality prototype for practicing laparoscopic and minimally invasive surgery in a box trainer, using real instruments and a USB camera.

**Versión actual / Current version: 1.3.60.** Repositorio: [knumos/endotrainer-ar](https://github.com/knumos/endotrainer-ar).

---

## Español

### Qué es

Endotrainer AR superpone anatomía esquemática, pasos guiados y alertas sobre el video de una cámara USB apuntada a un box-trainer. El modo recomendado es el **simulador 3D** (`main3d.py`): tejido volumétrico con física XPBD en GPU (Taichi: CUDA, y si no hay CUDA, Vulkan o CPU), render OpenGL y registro con una hoja de marcadores ArUco. Hay una versión modular 2D (`main.py`) como respaldo si el 3D no arranca.

Está pensado para práctica personal y, más adelante, para residentes. La anatomía es esquemática y aproximada (posiciones y grosores elegidos para el box-trainer, no anatomía real ni a escala). La puntuación es orientativa y **no está validada clínicamente**.

### Características

- **Seguimiento de instrumentos** con cámara: cintas mate cian (mano izquierda) y verde (mano derecha) en las mordazas, para estimar posición y apertura (abierta/cerrada). También se puede practicar con el ratón o con un laparoscopio virtual, sin cámara.
- **Calentamiento tipo FLS** (v1.3.46), con las pinzas reales, sobre una almohadilla alineada con la hoja ArUco. Cinco drills: puntería, agarre y colocación, transferencia bimanual, clips y corte de forma. Puntuación orientativa estilo FLS (**aproximada; no está validada contra FLS ni es una métrica clínica**), progresión adaptativa por alumno (estudiante → residente → cirujano) con **bloqueo obligatorio** desde la 1.3.47 (un drill abre con ≥ 2★ en el anterior; el instructor puede dejar a un alumno «libre») y panel *Mi progreso* con pestañas de procedimientos, habilidades e instructor (todos los alumnos). Umbrales de estrellas, bloqueo y qué cuenta como corte son configurables en `config.yaml`.
- **Procedimientos 3D** (menú gráfico agrupado en niveles N0–N4; la jerarquía recomienda, no bloquea):
  - Linfadenectomía pélvica y disección
  - Anastomosis: intestino delgado, colon, íleo-cólica, colorrectal, gastroyeyunal y esofagogástrica (Ivor Lewis)
  - TAMIS (escisión de espesor completo y cierre del defecto)
  - VATS izquierda (linfadenectomía 4L / 7 / 10L)
  - Uniportal (sleeve bronquial)
  - Ivor Lewis en tres fases (abdominal, torácica y anastomosis)
  - Hemicolectomía derecha e izquierda (control vascular y disección D2)
  - Gastrectomía distal
  - Resección anterior baja
  - Apendicectomía laparoscópica
  - Colecistectomía laparoscópica con visión crítica de seguridad (CVS)
- Pasos guiados en pantalla, alertas al acercarse a estructuras críticas, resumen de sesión y registro local de progreso.
- Asistente de primer uso (cámara, colores, hoja ArUco) y autodiagnóstico.

La matriz de funciones (incluida la comparación histórica con la versión web) está en [FEATURES.md](FEATURES.md). La guía paso a paso está en [docs/GUIA_PRIMER_USO.md](docs/GUIA_PRIMER_USO.md).

### Capturas

Las vistas previas del simulador 3D están en `docs/` (la carpeta `screenshots/` del árbol actual solo contiene un `.gitkeep`).

| Procedimiento | Vista previa |
| --- | --- |
| Linfadenectomía pélvica | ![Linfadenectomía pélvica](docs/preview_py3d.png) |
| Anastomosis de intestino delgado | ![Anastomosis](docs/preview_py3d_anastomosis.png) |
| TAMIS | ![TAMIS](docs/preview_py3d_tamis.png) |
| VATS izquierda | ![VATS](docs/preview_py3d_vats.png) |
| Uniportal (sleeve bronquial) | ![Uniportal](docs/preview_py3d_uniportal.png) |

Hay más previews (hemicolectomías, Ivor Lewis, TAMIS cierre, etc.) en [`docs/`](docs/).

#### Calentamiento y «Mi progreso» (1.3.47)

Capturas reales del simulador en [`docs/manual/`](docs/manual/), generadas sin cámara con `python tools/capturas_manual.py`. Los paneles usan **alumnos ficticios de ejemplo**; las de los drills salen del guion automático de `--demo` (marcadores sintéticos). Más detalle en la [guía](docs/GUIA_PRIMER_USO.md#calentamiento-antes-de-operar-1346-bloqueo-e-instructor-desde-1347).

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
| Mi progreso · Instructor (todos los alumnos) | ![Instructor](docs/manual/progreso_instructor.png) |
| Instructor deja «libre» a un alumno | ![Instructor, alumno libre](docs/manual/progreso_instructor_libre.png) |
| Menú de un alumno libre | ![Menú de un alumno libre](docs/manual/menu_libre.png) |

### Hardware

- Un box-trainer laparoscópico y una **cámara USB** (puerto directo, sin hub).
- La **hoja ArUco** de [docs/imprimir/hoja_aruco_A4.pdf](docs/imprimir/hoja_aruco_A4.pdf), impresa en A4 apaisado al 100 % («tamaño real», no «ajustar a página»), en papel mate. Cada cuadrado negro debe medir 25 mm.
- **Cinta mate cian** en las mordazas del instrumento izquierdo y **cinta mate verde** en las del derecho (una vuelta por mordaza, no las dos mordazas juntas).
- Opcional: collar ArUco de papel para el vástago ([docs/imprimir/collar_pinzas_aruco.pdf](docs/imprimir/collar_pinzas_aruco.pdf)). Va desactivado por defecto desde la 1.3.20.
- **Python 3.10, 3.11 o 3.12** para el motor 3D (Taichi no publica ruedas para 3.13 o superior). En Windows se recomienda una GPU NVIDIA con driver reciente; no hace falta instalar el CUDA Toolkit.
- Se ha trabajado y ajustado el motor en un portátil con **NVIDIA GeForce GTX 1050 de 4 GB** y en un portátil **Lenovo LOQ con NVIDIA GeForce RTX 5060**.

### Instalación y uso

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

### Estado y aviso importante

Esto es un **prototipo de entrenamiento**. **No es un dispositivo médico**, no está pensado para uso clínico y no sustituye la supervisión docente ni el entrenamiento formal.

La anatomía y las métricas son aproximadas. No se recogen datos de pacientes: la cámara debe apuntar solo a la caja de práctica; las sesiones se guardan en local (métricas y, si se activa, video de la caja).

La carpeta [`web/`](web/) es un **simulador web anterior, congelado**. Ya no se actualiza a la par del motor 3D de escritorio.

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

### Versionado

La versión actual del código es **1.3.60** (`endotrainer.__version__`). El historial local tiene cientos de commits acumulados (el detalle de cada entrega está en el historial de git). La idea de este repositorio es mantener esa evolución ordenada, con etiquetas de versión al publicar.

### Autor

Oswaldo Natanael González Rivera ([knumos](https://github.com/knumos)), médico residente de oncología quirúrgica en México.

### Licencia

© 2026 Oswaldo Natanael González Rivera. Todos los derechos reservados. El código es visible como referencia; no se otorga permiso para copiarlo, modificarlo, distribuirlo ni usarlo, con fines comerciales o de cualquier otro tipo, sin autorización escrita del autor.

---

## English

### What it is

Endotrainer AR overlays schematic anatomy, guided steps and alerts on a USB camera feed pointed at a laparoscopic box trainer. The recommended path is the **3D simulator** (`main3d.py`): volumetric tissue with XPBD physics on the GPU (Taichi: CUDA, falling back to Vulkan or CPU), OpenGL rendering, and registration from a printed ArUco marker sheet. A modular 2D build (`main.py`) remains as a fallback if 3D cannot start.

It is meant for personal practice and, later, for residents. Anatomy is schematic and approximate (layout and thickness chosen for a box trainer, not real-scale anatomy). Scores are indicative and **not clinically validated**.

### Features

- **Instrument tracking** from the camera: matte cyan tape (left hand) and green tape (right hand) on the jaws, used to estimate pose and open/closed state. Practice is also possible with the mouse or a virtual laparoscope, without a camera.
- **FLS-style warm-up drills** (v1.3.46) with real instruments on a pad aligned to the ArUco sheet. Five drills: pointing, grasp-and-place, bimanual transfer, clipping, and shape cutting. FLS-style scoring is **approximate: not validated against FLS and not a clinical metric**. Adaptive progression per trainee (student → resident → surgeon) with a **mandatory lock** since 1.3.47 (a drill opens with ≥ 2★ in the previous one; the instructor can mark a trainee "free"). *My progress* has procedure, skills and instructor tabs (all trainees). Star thresholds, the lock and what counts as cutting are configurable in `config.yaml`.
- **3D procedures** (graphical menu grouped as levels N0–N4; the hierarchy recommends, it does not gate access):
  - Pelvic lymphadenectomy and dissection
  - Anastomosis: small bowel, colon, ileocolic, colorectal, gastrojejunal, and Ivor Lewis esophagogastric
  - TAMIS (full-thickness excision and defect closure)
  - Left VATS (lymphadenectomy of stations 4L / 7 / 10L)
  - Uniportal bronchial sleeve
  - Ivor Lewis in three phases (abdominal, thoracic, anastomosis)
  - Right and left hemicolectomy (vascular control and D2 dissection)
  - Distal gastrectomy
  - Low anterior resection
  - Laparoscopic appendectomy
  - Laparoscopic cholecystectomy with a critical view of safety (CVS)
- On-screen guided steps, alerts near critical structures, a session summary, and a local progress log.
- First-run setup wizard (camera, colors, ArUco sheet) and a self-test.

See [FEATURES.md](FEATURES.md) for the feature matrix and [docs/GUIA_PRIMER_USO.md](docs/GUIA_PRIMER_USO.md) for the first-use guide (currently in Spanish).

### Screenshots

3D previews live under `docs/` (the `screenshots/` folder in this tree only has a `.gitkeep`).

| Procedure | Preview |
| --- | --- |
| Pelvic lymphadenectomy | ![Pelvic lymphadenectomy](docs/preview_py3d.png) |
| Small-bowel anastomosis | ![Anastomosis](docs/preview_py3d_anastomosis.png) |
| TAMIS | ![TAMIS](docs/preview_py3d_tamis.png) |
| Left VATS | ![VATS](docs/preview_py3d_vats.png) |
| Uniportal bronchial sleeve | ![Uniportal](docs/preview_py3d_uniportal.png) |

Additional previews (hemicolectomies, Ivor Lewis, TAMIS closure, and others) are in [`docs/`](docs/).

#### Warm-up drills and "My progress" (1.3.47)

Real simulator screenshots in [`docs/manual/`](docs/manual/), generated without a camera with `python tools/capturas_manual.py`. The panels use **fictional example trainees**; the drill shots come from the scripted `--demo` run (synthetic markers). The in-app texts are in Spanish.

| Drill (key) | Screenshot |
| --- | --- |
| R · Pointing | ![Pointing](docs/manual/drill_posicion.png) |
| S · Grasp and place | ![Grasp and place](docs/manual/drill_agarre.png) |
| T · Bimanual transfer | ![Bimanual transfer](docs/manual/drill_transferencia.png) |
| U · Clipping | ![Clipping](docs/manual/drill_clipaje.png) |
| V · Shape cutting | ![Shape cutting](docs/manual/drill_corte.png) |
| End-of-drill card | ![End-of-drill card](docs/manual/tarjeta_final.png) |

| Screen | Screenshot |
| --- | --- |
| Menu with the warm-up group and locks | ![Menu with warm-up group](docs/manual/menu_calentamiento.png) |
| Locked drill (notice with the reason) | ![Locked drill](docs/manual/menu_bloqueado.png) |
| My progress · Procedures | ![Procedures](docs/manual/progreso_procedimientos.png) |
| My progress · Skills (next-level indicator) | ![Skills](docs/manual/progreso_habilidades.png) |
| My progress · Instructor (all trainees) | ![Instructor](docs/manual/progreso_instructor.png) |
| Instructor marks a trainee "free" | ![Instructor, free trainee](docs/manual/progreso_instructor_libre.png) |
| Menu of a free trainee | ![Menu of a free trainee](docs/manual/menu_libre.png) |

### Hardware

- A laparoscopic box trainer and a **USB webcam** (direct port, no hub).
- The **ArUco sheet** at [docs/imprimir/hoja_aruco_A4.pdf](docs/imprimir/hoja_aruco_A4.pdf), printed landscape A4 at 100% (“actual size”, not “fit to page”), on matte paper. Each black square should measure 25 mm.
- **Matte cyan tape** on the left instrument jaws and **matte green tape** on the right (one wrap per jaw, not both jaws together).
- Optional: a paper ArUco collar for the instrument shaft ([docs/imprimir/collar_pinzas_aruco.pdf](docs/imprimir/collar_pinzas_aruco.pdf)). It has been off by default since 1.3.20.
- **Python 3.10, 3.11 or 3.12** for the 3D engine (Taichi does not publish wheels for 3.13+). On Windows, a recent NVIDIA driver is recommended; the CUDA Toolkit is not required.
- The engine has been developed and tuned on a laptop with an **NVIDIA GeForce GTX 1050 4 GB** and on a **Lenovo LOQ laptop with an NVIDIA GeForce RTX 5060**.

### Install and run

The full walkthrough is in [docs/GUIA_PRIMER_USO.md](docs/GUIA_PRIMER_USO.md).

**Windows (recommended for 3D):**

1. Install Python 3.12 (3.10 or 3.11 are fine; do not use 3.13+) and enable “Add python.exe to PATH”.
2. Update the NVIDIA driver.
3. Unpack the repository in a path without accents or spaces, for example `C:\Endotrainer`.
4. Double-click `run3d_windows.bat`. The first run creates `.venv3d`, installs [requirements-3d.txt](requirements-3d.txt), and opens the setup wizard.
5. With no arguments, the launcher opens the **graphical menu**. You can also pass a procedure or drill, for example:
   - `run3d_windows.bat colecistectomia`
   - `run3d_windows.bat drill_agarre`
6. Utilities: `run3d_windows.bat --setup` (wizard), `--check` (diagnostics and quality from measured FPS), `--selftest` (report under `informes`), `--2d` (2D build, no GPU). `alta.bat` opens the menu at high quality.

**Linux or macOS:**

```bash
./run3d.sh                          # starts the pelvis procedure
./run3d.sh anastomosis
./run3d.sh colecistectomia
# Graphical menu (bare ./run3d.sh does not open the menu; it always passes --proc):
#   .venv3d/bin/python main3d.py --menu
# Manual install:
#   python3.12 -m venv .venv3d
#   .venv3d/bin/pip install -r requirements-3d.txt
#   .venv3d/bin/python main3d.py --proc pelvis
```

Warm-up drills are started with `python main3d.py --proc drill_agarre` (also `drill_posicion`, `drill_transferencia`, `drill_clipaje`, `drill_corte`, `drill_energia`, `drill_esponja`, `drill_nudo_virtual`, `drill_sutura_continua`, `drill_needle_targeting`, `drill_ring_tower`, `drill_recorrer_intestino`, `drill_cateter`), or on Windows with `run3d_windows.bat drill_agarre`.

**2D fallback (no GPU engine):**

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python main.py --camera 0
python main.py --test          # no camera, synthetic image
```

### Status and disclaimer

This is a **training prototype**. It is **not a medical device**, it is not intended for clinical use, and it does not replace faculty supervision or formal surgical training.

Anatomy and scores are approximate. The project does not collect patient data: point the camera only at the practice box; sessions are stored locally (metrics and, if enabled, video of the box).

The [`web/`](web/) folder is a **frozen earlier web simulator**. It is no longer kept in step with the desktop 3D engine.

### What's new in 1.3.64
**Stapling on tissue, vessel loop and a counter-traction metric (Block D, phase F4), off by default** (`sim3d_gpu.grapado.on`, `sim3d_gpu.vessel_loop.on`): the stapler compresses and blanches the tissue, asks for a 10 s wait on vessels and 15 s on parenchyma (firing early oozes) and leaves the staple line with its gap. The vessel loop lifts a live vessel. Counter-traction (`contratraccion_pct` in the CSV) is always measured without changing the physics. With the context on, the duodenum no longer blocks the view and the gallbladder is in the initial frame.
- **Default change (approved by Oswaldo):** the auto-lift pause when traction exceeds the warning (`grasp.lift_pausa_aviso`) is now on, and the slip threshold (`grasp.slip_stretch`) rises to 1.65. To go back: `sim3d_gpu: {grasp: {lift_pausa_aviso: false, slip_stretch: 1.45}}` in config.yaml.
- **Tissue physics on by default (approved by Oswaldo):** damping (`amort`), guided return after release (`retorno`) and local support (`soporte`) are ON; for the old physics set `on: false` on each under `sim3d_gpu` in config.yaml.
- **Clip-technique penalties (Anat P1, approved by Oswaldo; with the context and `vaso_proc` on):** cut outside the cut zone −4; bipolar energy on the cystic duct = forbidden seal −10 (once per seal, no double counting); bile leak −5. Weights in `contexto_cfg.penalizaciones_p1`; `p1_*` columns at the end of progreso.csv.
- **Cholecystectomy anatomical context on by default (approved by Oswaldo):** surrounding organs, scored contact (progreso_contexto.csv) and the realistic look without asking for them. To turn it off: `contexto: off` in config.yaml or `--contexto off`.

### What's new in 1.3.63
**Phys and Anat review fixes, no scoring changes.** With the context on, the scope starts closer (the field fills ~91 % of the image), the triangle fat ramps down smoothly and its thin edge no longer shows steps. Live-vessel events are more correct: cutting the duct without a clip reports a **bile leak** (not arterial bleeding) and seals are classified by their extent. There is an optional **clip** role (`sim3d_gpu.clip.on`, off) with a grey V clip. Several performance fixes (faster reset, the vessel mesh is no longer rebuilt every frame).

### What's new in 1.3.62
**Bleeding, control, suction and irrigation (Block D, phase F3), off by default** (`sim3d_gpu.sangrado_proc.on`, `sim3d_gpu.succion.on`): flow follows Q ∝ r⁴ (1.5 ml/s at 2 mm, capped at 3 ml/s), arteries pulse at 75 bpm with a jet and blood collects in a realistic pool; a closed grasper over the source cuts flow ×0.1, venous bleeding clots in 20 s and arterial bleeding needs a bipolar seal. With the **Suction/Irrig.** role (i/I) the closed grasper aspirates 8 ml/s and the pedal irrigates; no instrument is drawn. New CSV columns at the end (`sangre_ml`, `sangrado_control_s`, `succion_ml`, ...).

### What's new in 1.3.61
**Guided return after release (Phys review), off by default** (`sim3d_gpu.retorno: {on: false, tau_s: 0.12, fin_frac: 0.012}`): released tissue returns in ~0.3 s without rebound (0.02 mm undershoot vs 1.2 mm). Local support is anchored to the settled rest and cut stumps no longer spring back; `zonas_rigidez` warns and ignores an unknown `mat` or `mult` outside 0.1–50.

**Live vessels (Block D, phase F2), off by default** (`sim3d_gpu.vaso_proc.on`): the cystic duct and cystic artery are **prestretched** curves (`vaso.prestretch` 1.2); closed bipolar + energy **seals** them (whitened, flattened), scissors **cut** them and the stumps **retract**. A cut between two seals ≥ 6 mm apart is clean; an unsealed cut **bleeds** (controlled with energy as before). With the context on, Anat's invisible clip/cut zones classify every seal and cut. Off = identical to 1.3.60. **Cholecystectomy (Anat's review, context on only):** the fat no longer reads as a block (thin ramped edge, no walls), continuous inferior liver face behind the triangle, lesser omentum with irregular edges, and the scope starts 3 cm further in along the same entry axis (`virtual_scope.avance_m`).

### What's new in 1.3.60
**Cholecystectomy closer to LAP Mentor** (Anat's spec, only with `--contexto on`; with the context off everything matches 1.3.59): **pear-shaped gallbladder** (thin neck, Hartmann pouch, ~34 mm fundus over the liver), triangle **fat with a polygonal footprint and ramped edges**, a **continuous liver** behind the triangle, cystic plate under the gallbladder, fat-covered common bile duct and **new colours** (`contexto_vesicula_color` changes the gallbladder colour; didactic references only with `contexto_ayuda: on`). **Tissue physics (Block D, phase F1), all off by default:** XPBD damping (`sim3d_gpu.amort`), local support (`sim3d_gpu.soporte`), per-zone stiffness (`sim3d_gpu.zonas_rigidez`) and grasp **slip** on over-stretch (`grasp.slip`).

### What's new in 1.3.59
**Phase 1 of the reference-video ideas (LapSim / LAP Mentor):** assistant **Freeze** (`f` / `F`) now also releases by **re-grasping with the real forceps** near the held point (`instrumentos.freeze_reagarre_mm`), shows which hand is frozen in the HUD and a small marker on the tissue (never a virtual instrument); **Hide UI** (`H`) also hides drill success messages (errors and safety alerts stay). New drills **7 · Bowel running** (`drill_recorrer_intestino`, LapSim *Handling Intestines*: hand over hand from the yellow START band to the green TARGET, configurable length, real distance in the report) and **8 · Catheter insertion** (`drill_cateter`: real scissor snip, insert the catheter, fix it with a loop). Optional detection flags, **off** by default: `tracking.jaw_eje_suave`, `tracking.jaw_ref_persist_s`.

### What's new in 1.3.58
**Soft objects in the drills:** transfer/grasp tokens are soft balls (squash with jaw closure, follow the tip, rebound; same pass/drop logic), the clipping vessel is a soft rod (left grasps/retracts, closed tips push, the clip closes progressively with the right jaw and lands only where the jaws are), and the cutting circle sits on a pinned gauze (left grasps and tensions it; the scissors only cut on a real open→close snip, closed dragging does not cut). New keys under `entrenamiento.drills.<id>.comun` (see `config.yaml.example`).

### What's new in 1.3.57
- Regression bench applied to `jaw_robust` / `jaw_scale_norm`: both stay **off** (worse on real recordings; scale_norm needs recalibration).
- Optional `tracking.jaw_tip_curva` (curved Maryland/scissors tip), `tracking.jaw_ref_semilla` (seed jaw_ref from the calibration file).
- `--setup`: key **b** on the summary locks current exposure / white balance into config.yaml.
- `tools/fundas_mordaza/fundas_canto_distal.py`: Maryland and scissors caps with a distal tip cap (STL + previews).

### What's new in 1.3.56

**Bimanual handoff fixed and replay bench.** The transfer drill counted 0 handoffs because the right tip was estimated ~4 cm too high (monocular depth) and far in XY; the handoff is now measured in the image (distance to the ray), dropping needs a sustained OPEN and a dropped piece can be caught for 0.35 s. On the real recording: 3 handoffs, 1 goal (was 0).
**Replay:** set `session.record_video: true`, train, then run `tools/replay_video.py sessions/video --config config.yaml --calib calibracion_pinzas.json --out base.json` (`--baseline base.json` to compare) and `tools/replay_sim.py <avi> --drill drill_transferencia ...`.

- **Virtual forceps removed:** no virtual instrument is drawn in any mode (`render.pinza_virtual*` keys are ignored). What looked like a white virtual forceps sinking into the model was the real-forceps occluder showing the white sheet; the occluder now reveals only forceps-like pixels (dark or cap-coloured), always in front of the tissue, placed on the real tip ray.

### What's new in 1.3.55

- **No "ghost" virtual forceps:** with `render.pinza_virtual: false` no instrument is drawn while the camera tracking is active, even if the tracker loses a hand (before, a hand frozen with Freeze and then lost by the tracker was drawn as a virtual forceps). Only the mouse cursor (`u`) is drawn. Text values in `config.yaml` (`"false"`) no longer count as true.
- **Automatic jaw-opening threshold (`tracking.apertura_auto`):** if the calibrated OPEN threshold is never reached (e.g. calibrated with the jaws very wide/near the camera, working farther away) an effective one is used and a warning is printed; recalibrate that hand with key `1` (left) or `2` (right) at working distance.

### What's new in 1.3.54

- **Realistic wet-tissue shader (`render.shader_realista`, on by default in cholecystectomy):** LAP Mentor-like look without leaving Python/ModernGL. Two specular lobes (sharp serous film + broad sheen) under the coaxial laparoscope light, approximate subsurface scattering, per-material procedural relief in rest coordinates (does not slide when the mesh deforms): golden lobulated **fat** with grooves and capillaries, translucent olive **gallbladder** with a capillary network, red-brown **liver bed** with micro-lobules, **ducts and arteries** with tubular gloss and Fresnel rim, pink **duodenal serosa** with subserosal vessels. Crease and contact occlusion, reddish cavity bounce, optical vignette and ACES filmic tone mapping (wet highlights no longer clip to flat white).
- **Key `w`:** toggles realistic / classic look live (no recompile). In `config.yaml`: `render: {shader_realista: true}` enables it for any procedure and `false` disables it (image identical to 1.3.53).

### What's new in 1.3.53

- **Needle Targeting (drill D, `drill_needle_targeting`):** 3D targets at different heights and orientations (4/5/6 by level). Pass the curved needle tip through the centre of the active (yellow) target; the ring turns **green** when the needle enters nearly along the normal (≤ 30/25/20° by level) and **yellow** when oblique. Hitting the rim or dropping the needle is penalized; at resident and surgeon levels each target asks for a hand (forcing a needle **transfer**). Pronation/supination arrows (`l`/`L`), **Reset Needle** with `N` or the button.
- **Ring Tower Transfer (drill O, `drill_ring_tower`):** flexible (XPBD, clamped base) curved and tilted rods with coloured rings. Grab the ring, **slide it along the curve** off the tip, transfer it to the other hand and thread it on the tower of the same colour. Forcing the rod turns it **amber** and then **red** with a red halo, counted as excessive force.
- **AR anatomy (`anatomia_ar`, key `A`; `D` switches preset):** anatomical zones glued to the 3D surface (pelvis/rectum: ureter, iliac and mesenteric vessels; VATS: pulmonary hilum and artery, phrenic nerve; inguinal: bladder, triangles of doom and pain). Touching with the **blunt grasper** lights the zone with a semi-transparent green patch and its label; quiz mode with hits and errors.
- **Stapler (`engrapadora`):** new role in the quick selector (`i`/`I`). **35 mm vascular** or **60 mm linear** cartridge (`G`), green AR alignment band (amber when the vessel sticks out), compression with an HUD bar (**3 s practice / 10 s realistic**, `M`) and firing with the pedal (space): two silver staple lines and a clean cut between them; no bleeding when the vessel lay inside the zone.
- **Fix:** in the OpenCV window the **up arrow** no longer triggers *Reset Needle* (it arrived as the letter `R`); only `N` or the button now.
- New metrics appended **at the end** of the CSVs: `dianas_limpias`, `anillos_colocados`, `flexion_excesiva_eventos`, `anatomia_aciertos`, `anatomia_errores`, `grapados`.

### What's new in 1.3.52

- **Suturing and knot tying with a virtual thread (no physical suture):** a 3D curved needle (½ circle, 12 mm radius) is picked up by closing the jaws on it and follows the instrument axis; closing the other instrument on it gives a **jump-free hand-to-hand transfer**. Deformable XPBD thread (blue with a **yellow tail**, last ~15 %) with self-collision and collision with both instruments, so it can be **wrapped around the needle driver**. **Reset Needle**: key `N` or the button at the bottom left.
- **Guided needle passes:** **yellow** dot = active target, turns **green** when passed; green ring when the needle enters nearly perpendicular (≤ 20° from the normal), yellow otherwise. Each stitch pulled through and tensioned **visibly approximates the wound edges**.
- **Intracorporeal knot:** thread winding around the other instrument is counted (1 turn = half knot, 2 = surgeon's knot); grabbing the yellow tail and **pulling square** (opposite directions) with enough tension shows a **green flash** and locks the closure. Missing tension or non-opposite pull: *"Aprieta más el nudo"* / *"Tensa en escuadra"*.
- **Straight-instrument guidance:** curved green **pronation/supination** arrows around the shaft when the needle plane is off (`l` = pronate, `L` = supinate the needle in the driver, since the camera cannot see instrument roll) and a **step micro-guide** at the bottom left (hidden with `H`).
- **Two new exercises:** **Virtual knot** (drill Y, `drill_nudo_virtual`) and **Running suture** (drill Z, `drill_sutura_continua`: 4 railroad stitches + final knot), with uniform metrics (economy, collisions, excessive thread tension, out-of-view).

### What's new in 1.3.51

- **Energy dissection (drill W, `drill_energia`):** fascia that vaporizes with monopolar/hook over a vessel plane; the **LigaSure-style bipolar** (closed jaws + energy) seals progressively (`Max` ~1.0 s, `Min` ~1.5 s; key `e`), flattens the vessel and turns it from red to white and to char if overdone, with on-screen **Seal / Cut** indicators. Cutting between two seals far enough apart (6–8 mm by level) gives a **clean cut**; cutting an unsealed vessel triggers **pulsatile arterial bleeding** that pools and is stopped instantly by coagulating the stump (logged as a complication).
- **Mobile suture sponge (drill X, `drill_esponja`):** the sponge is a rigid body with stick-slip friction; pushing the needle without holding it (counter-traction with the other forceps on its edge) makes it slide and rotate.
- **Quick instrument selector per hand** (same physical forceps): bar at the bottom right or keys `i` (left) / `I` (right): Grasper, Maryland, Scissors, Bipolar, Monopolar/Hook, Stapler, Suction/Irrigation. **Freeze** for the assistant hand (`f`; `F` the other one) keeps traction without holding it, and **Hide UI** (`H`) hides the panels. The pedal (space) also powers the hand with an energy role.
- **Visual feedback instead of haptics:** tension map on the tissue (neutral → amber → red, `render.mapa_tension`) and short effects: cyan ring on a good grasp, red halo for forceps collisions or excessive traction, sparks/smoke (monopolar), blue arc (bipolar), bleeding jet and coagulation flash.
- **Uniform metrics** in every exercise (motion economy per hand, forceps collisions, time under excessive tension, out-of-field events), appended **at the end** of `progreso.csv` and `entrenamiento.csv`. They only penalize the new exercises: earlier scores do not change.
- Groundwork for Blocks B and C: `ToolCollider` (one capsule per forceps), the `fx_events` queue and the `curve_xpbd` thread solver (NumPy, tested).

### What's new in 1.3.50

- **No virtual forceps in any mode:** the tracked hands' forceps are no longer drawn in the virtual laparoscope (`v`) either (`render.pinza_virtual: false`; `true` restores it). Tracked tips remain the interaction points.
- **Depth with closed forceps and no earlier open frame** (e.g. entering an exercise already closed): the merged two-sleeve area is divided by that hand's `k_fusion` (calibrated, saved in `calibracion_pinzas.json`; 1.5 if missing) before applying its `marker_mm`. Previously the tip floated above the tissue.
- **Calibration crosshair uses lens distortion** (`dist`) and **tighter border continuity** (`tracking.jaw_border_continuity_frac: 0.10`, ~70 px at 720p).

### What's new in 1.3.49

- **Tip = distal end of the sleeve** (not its centroid, which sat ~9-10 mm behind with 11-19 mm sleeves). Same point with the forceps open (2 tapes) or closed. `tracking.jaw_tip_mode: centroide` restores 1.3.48.
- **Guided calibration easier to finish:** the top-left panel is hidden (it covered ID 0); during the touches the prompt moves to the centre, with a **crosshair on the requested marker** and the **detected tip** on screen. The sheet pose is **frozen** for the 4 touches (even when the forceps cover corners) and a warning appears if it moves. A touch counts when the requested marker is the nearest one and within 100 mm.
- **Per-hand depth:** the 4 touches measure each forceps' effective sleeve size (`marker_mm`), corrected for the two tapes merging when closed; stored in `calibracion_pinzas.json`.
- **2-marker sheet tracking without accumulated drift** (guards also against the last pose with ≥ 3 markers). A tape touching the image border is no longer dropped if it is the one being tracked. Colour calibration no longer demands a high minimum brightness (V min ≤ 85).

### What's new in 1.3.48

- **No virtual forceps in AR:** the virtual instrument is no longer drawn over the camera image (it never lined up with the real one). Tracked tips and OPEN/CLOSED stay as invisible interaction points and the real forceps still occlude the tissue. `render.pinza_virtual_ar: true` restores 1.3.47; the virtual laparoscope (`v`) still draws the instrument.
- **Guided one-forceps-at-a-time calibration** (`C`): per hand, open → closed → 4 alignment touches on the sheet markers, with a large on-screen prompt, **auto-capture** after ~1.5 s of stability (countdown), a live colour check and the residual error in mm. `1`/`2` = one hand only, `a` = alignment only, `Z` = cancel. Saved to `calibracion_pinzas.json` and loaded automatically.
- **ArUco sheet with 2 markers:** the pose no longer freezes; it is refined with guards (`aruco.dos_marcadores`).
- **Second jaw tape:** the pairing distance limit scales with tape size (`tracking.jaw_second_far_size_mult`).
- Guide with screenshots: [guide, Spanish](docs/GUIA_PRIMER_USO.md), [FEATURES.md](FEATURES.md). The R–V keys do not change.

### What's new in 1.3.47

- **Mandatory lock** on the drills (a drill opens with ≥ 2★ in the previous one; a forced difficulty cannot exceed the one earned). `entrenamiento.progresion.bloqueo_obligatorio: false` goes back to recommending only. Procedures are never locked.
- **Instructor "free" mode:** in *My progress → Instructor*, `L` or a click on "Libre" opens every drill for a trainee; it is stored in `sessions/entrenamiento_desbloqueos.csv`. There are no accounts or passwords (`progresion.instructor_desbloqueo: false` disables it; `progresion.libres` fixes always-free trainees).
- **Configurable star thresholds** (`entrenamiento.puntuacion.estrellas_2` / `estrellas_3`, defaults 60 and 85).
- **Cutting drill (V):** a closed jaw, energy, or both count as cutting (`entrenamiento.corte.acepta`, both by default).
- **Instructor view:** every trainee listed with the current difficulty per drill, open drills and a scrolling list; *Skills* shows the next level with a lock.
- **Manuals with screenshots** ([guide, Spanish](docs/GUIA_PRIMER_USO.md), [FEATURES.md](FEATURES.md), `docs/manual/`). The R–V keys do not change.
- Settings live in the `entrenamiento:` block of [`config.yaml.example`](config.yaml.example).

### Versioning

The current code version is **1.3.60** (`endotrainer.__version__`). Local history contains hundreds of commits; the detail of each release lives in git history. This repository is meant to keep that evolution organized, with version tags when it is published.

### Author

Oswaldo Natanael González Rivera ([knumos](https://github.com/knumos)), surgical oncology resident in Mexico.

### License

© 2026 Oswaldo Natanael González Rivera. All rights reserved. Code is visible for reference; no permission is granted to copy, modify, distribute or use it, commercially or otherwise, without the author's written permission.

