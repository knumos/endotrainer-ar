# Guía de primer uso — Endotrainer 3D (v1.3.70)

Esta guía sirve para dejar el simulador funcionando tú solo, sin ayuda del desarrollador, en Windows con una tarjeta NVIDIA.
Tiempo aproximado: **30-45 min** la primera vez (la mayor parte es la descarga de paquetes).

> **Esta guía está al día con la versión 1.3.70.** Si ya lo tenías instalado, lo esencial es:
> 1. Actualiza con **`actualizar.bat`** (doble clic: hace `git pull --ff-only` y abre el simulador).
> 2. **Recalibra las pinzas con `c` a la altura de trabajo** (ver «Calibrar las pinzas, una a una»). La calibración manual siempre gana a la automática (`jaw_auto`).
> 3. Si tu `config.yaml` fija `display.backend: opencv`, `tracking.vision_worker: false`, `tracking.jaw_scale_norm: false` o `tracking.smoothing`, esas claves **ganan** a los defectos nuevos (ver «Contexto anatómico y perfil de uso real»).

---

## 0. Antes de la primera sesión (en casa, sin el endotrainer)

1. **Instala Python 3.12** desde <https://www.python.org/downloads/windows/> (vale también 3.10 o 3.11; **no** uses 3.13 ni 3.14, porque el motor 3D no funciona con esas versiones).
   En el instalador marca **"Add python.exe to PATH"** y **"py launcher"**.
2. **Actualiza el driver NVIDIA** (GeForce Experience / NVIDIA App o <https://www.nvidia.com/drivers>). No hace falta el *CUDA Toolkit*.
3. **Coloca el simulador** en una carpeta **sin acentos ni espacios**, por ejemplo `C:\Endotrainer`: clona el repositorio con git (así podrás actualizarlo con `actualizar.bat`) o descomprime `endotrainer_ar_v1.x.x.zip` (para actualizar con el zip, descomprime la versión nueva encima: tu `config.yaml` se conserva).
4. Doble clic en **`run3d_windows.bat`**. La primera vez crea el entorno e instala los paquetes, lo que tarda 2-5 min y necesita internet.
   Después abre el **asistente** (ver el paso 3). Sin el endotrainer puedes **cerrarlo con `q`** y repetirlo la primera vez que tengas el endotrainer.
5. Ejecuta **`run3d_windows.bat --selftest`**. Al terminar se abre la carpeta `informes`; el resultado debe decir **TODO CORRECTO** y el backend **CUDA (GPU NVIDIA)**.
   Si dice CPU o hay FALLOS, envía el archivo `informes\autotest_*.txt` al desarrollador **antes de la primera sesión**.
6. Prueba un procedimiento con el ratón, sin cámara: `run3d_windows.bat pelvis --test`.

## 1. Qué imprimir y qué preparar

| Material | Detalle |
|---|---|
| **Placa ArUco impresa en 3D** (recomendada) | Una sola pieza negra (un filamento, PLA negro mate) que se pega sobre la superficie **blanca mate** de la caja: el blanco de los marcadores es la propia caja. STL en `tools\aruco_placa\stl\` y ajustes de laminado en `tools\aruco_placa\README.md`. Al ser rígida, la posición de los 4 marcadores queda fijada por la impresión: **no hay que recalibrar nada**. Misma geometría que la hoja (IDs 0-3, 25 mm, centros a 150 × 100 mm). La validación del repositorio fue simulada: confirma el **4/4 ✓** con tu cámara. |
| **Hoja ArUco de papel** (alternativa a la placa) | `docs\imprimir\hoja_aruco_A4.pdf`. Imprime en **A4 apaisado al 100 % ("tamaño real", NO "ajustar a página")**, en papel **mate**. Comprueba con una regla que cada cuadrado negro mide **25 mm** y que los centros de los marcadores están a **150 × 100 mm**. |
| **Cinta CIAN** | Para el instrumento de la **mano izquierda**. |
| **Cinta VERDE** | Para el instrumento de la **mano derecha**. |
| **Hilo VIOLETA** | Sutura 2-0/3-0 violeta. Como alternativa, naranja, que contrasta peor con el pad rojizo. |
| Pad / tejido | Colócalo dentro del rectángulo central de la placa o de la hoja. |

**Dónde poner la cinta.** Envuelve **cada mordaza por separado** con cinta **mate**: una **vuelta completa** por mordaza, desde cerca de la punta hacia la bisagra (unos 5-10 mm). Las dos mordazas de un mismo instrumento llevan el **mismo color**.
- **Nunca** envuelvas las dos mordazas juntas con un mismo trozo: el programa vería una sola mancha y la pinza parecería siempre cerrada.
- La vuelta completa hace que la cinta se vea aunque gires la pinza. En pinzas finas (Maryland) es lo que más ayuda.
- Pinza **abierta**: se ven 2 manchas separadas.
- Pinza **cerrada**: las 2 manchas se juntan en una más grande.
- Si un momento solo se ve una de las dos manchas (una mordaza tapada) y no es un cierre real, desde 1.3.24 la pinza **no se cierra sola**: se mantiene como estaba durante un máximo de 0,4 s (`jaw_hold_s`; en el HUD verás `apertura retenida`). Si la segunda cinta no vuelve a verse en ese tiempo, la apertura pasa a 0 (como en 1.3.23): procura tapar lo menos posible las mordazas.

Evita usar otros objetos cian, verdes o violetas dentro del campo, incluidos guantes, paños y la aguja.

## 2. Montaje e iluminación

- Coloca la placa (o la hoja) ArUco en el **fondo del endotrainer**, plana y bien sujeta (la placa con cinta doble cara delgada, sobre superficie **blanca mate**; la hoja con cinta), y el pad encima del rectángulo central **sin tapar las 4 esquinas**.
- **Luz:** usa la luz LED del endotrainer a intensidad media-alta, que sea uniforme y sin brillos directos sobre la hoja. Si hay reflejos, inclina un poco la hoja o baja la luz.
- **Cámara:** sigue estos pasos:
  - Conéctala en un puerto USB directo, sin hub.
  - Cierra cualquier otro programa que la use (Zoom, Teams, la app Cámara).
  - Enfoca a la distancia de trabajo.

## 3. Asistente de primer uso (la primera vez, con el endotrainer)

Doble clic en `run3d_windows.bat`. La primera vez se abre solo; después puedes repetirlo con `run3d_windows.bat --setup` o con `python main3d.py --setup`.

1. **Cámara:** si hay varias, verás sus miniaturas. Pulsa el **número** de la cámara del endotrainer.
2. **Colores** (3 pantallas: punta izquierda **cian**, punta derecha **verde**, **hilo**):
   - Pon la cinta o el hilo en el centro de la imagen.
   - Deja la pinza **quieta** y haz **2-4 clics en el centro** de la cinta (nunca en el borde ni en el fondo). Cada clic se mide en el momento.
   - Arriba ves el rango `H a-b S≥c`: para una cinta la ventana H debe ser estrecha (≤ 40). Si un clic cae fuera de la cinta se descarta y se indica.
   - Lo detectado se ve en **magenta**. Debe cubrir la cinta y **nada más**. El mensaje te dice si está *BIEN*, si es *Poco* (añade clics) o si es *Demasiado* (borra con RETROCESO y haz clic solo en la cinta). Si el rango no vale (marca el fondo, ventana H > 40, S < 50 o se solapa con la otra pinza), ENTER no lo acepta y explica por qué.
   - **ENTER** acepta y **ESPACIO** salta ese color (se queda el valor de fábrica).
   - En la pantalla del hilo, **n** cambia entre violeta y naranja.
3. **Placa u hoja ArUco:** debe aparecer **4/4 ✓**. Si no, revisa la luz y los reflejos y que las 4 esquinas estén visibles. Sin ella el simulador funciona igual con el **laparoscopio virtual** (el resumen del asistente dice «no visto (se usará laparoscopio virtual)»).
**Comprobar los colores en el 3D (1.3.21):** pulsa **d**. Arriba a la derecha aparece la imagen de la cámara con cada color detectado teñido y el área de cada blob; debajo, por pinza: rango H, % de la imagen que marca (debe ser < 1 %), número de blobs (2 con la pinza abierta, 1 cerrada), apertura y estado. Abre y cierra cada pinza: la apertura debe pasar de ABIERTA a CERRADA. Con `tracking.jaw_scale_norm` (activo por defecto con el contexto de la colecistectomía desde la 1.3.70) la apertura no depende de la distancia y los umbrales de fábrica son 2,0 (ABIERTA) y 1,4 (CERRADA); sin él son 0,060 (ABIERTA) y 0,035 (CERRADA), en las unidades antiguas. Si sale `AVISO: Color …` en el HUD, repite `--setup`. Pulsa **s** para guardar la captura en `screenshots/` y envíala junto con el JSON de `sessions/`.

4. **Resumen:** pulsa **ENTER** para guardar en `config.yaml`. La configuración anterior queda en `config.yaml.bak`. Desde 1.3.20 el zip trae `config.yaml.example` y nunca `config.yaml`: al actualizar descomprimiendo encima, tu configuración se conserva.

Después se ejecuta solo un **diagnóstico** (`--check`), que mide los FPS y **elige la calidad 3D** (ultra, alta, media o baja) para tu equipo. La calidad elegida se guarda en `preset_medido.json`.

**Actualizar más adelante (Windows):** doble clic en **`actualizar.bat`**. Hace `git pull --ff-only` en tu clon y abre el simulador como `run3d_windows.bat` (acepta los mismos argumentos, p. ej. `actualizar.bat colecistectomia`). `config.yaml`, `calibracion_pinzas.json`, `sessions\` e `informes\` no se suben a git y no se tocan. Si hay cambios locales que impiden la actualización, lo explica, hace pausa y abre la versión que ya tienes. Después de actualizar, recalibra las pinzas con `c` y revisa los avisos de la consola (ver «Contexto anatómico y perfil de uso real»).

## 4. Entrenar

`run3d_windows.bat` (sin argumentos) abre un **menú gráfico** agrupado por nivel N0–N4: cada tarjeta muestra el nombre, la última puntuación y si se cumplió el umbral, y destaca el **siguiente recomendado**. Al arrancar se pide el **nombre o iniciales** (sin cuenta; queda en `progreso.csv`). En el menú: **P** = Mi progreso, **0** = cambiar el nombre, **Enter** = iniciar el destacado, **Esc** = salir. Las teclas de siempre siguen siendo atajos:

| Opción | Procedimiento |
|---|---|
| 1 | Linfadenectomía pélvica y disección |
| 2 | Anastomosis de intestino delgado |
| 3 | Anastomosis colocólica (tras hemicolectomía izquierda) |
| 4 | VATS izquierda (4L / 7 / 10L) |
| 5 | TAMIS (espesor completo, margen de 1 cm) |
| 6 | Uniportal (sleeve bronquial) |
| C | TAMIS: cierre del defecto con sutura y nudo (nuevo en 1.2.0) |
| E | Ivor Lewis 1/3: fase abdominal laparoscópica (nuevo en 1.3.0) |
| F | Ivor Lewis 2/3: fase torácica (VATS derecha) (nuevo en 1.3.0) |
| G | Ivor Lewis 3/3: anastomosis esofagogástrica (nuevo en 1.3.0) |
| H | Hemicolectomía derecha: control vascular + D2 + movilización |
| I | Hemicolectomía izquierda: control vascular + D2 + movilización |
| J | Anastomosis ileocólica (nuevo en 1.3.0) |
| K | Gastrectomía distal: control vascular + D2 JGCA + movilización |
| L | Anastomosis gastroyeyunal: sustituto manual término-terminal (APROXIMADO) |
| M | Resección anterior baja: ligadura alta de AMI + D3 + TME (APROXIMADO) |
| N | Anastomosis colorrectal: sustituto manual (APROXIMADO) |
| A | Apendicectomía laparoscópica: A. apendicular + ventana en la base (APROXIMADO, nivel N1) |
| B | Colecistectomía laparoscópica: visión crítica de seguridad (CVS) antes de ligar cístico y A. cística (APROXIMADO, nivel N1) |

En el menú gráfico las teclas **R-Z, D, O, 7 y 8** son los drills del grupo **Calentamiento** (13 en total; ver «Calentamiento antes de operar»); no hay tarjetas para las herramientas, que se lanzan con argumentos: `run3d_windows.bat --setup` (asistente), `--check` (diagnóstico y calidad según FPS), `--selftest` (autodiagnóstico; informe en `informes\`), `--2d` (versión 2D, no necesita GPU) y `--test` (sin cámara, con el ratón).

También puedes lanzar un procedimiento directamente, por ejemplo `run3d_windows.bat tamis` o `run3d_windows.bat tamis_cierre`.

**Gastrectomía distal 1.3.17 (K, APROXIMADO):** completa cuatro ligaduras (A. gástrica derecha, gastroepiploica derecha, gástrica izquierda y V. gástrica izquierda), D2 JGCA distal (1, 3, 4sb, 4d, 5, 6, 7, 8a, 9, 11p, 12a) y movilización superficial del epiplón mayor / gastrocólico. La energía sostenida 0,3 s vuelve gris el pedículo; interrupciones o pausas >120 ms reinician la ligadura. No equivale a sellado clínico. Protege páncreas (en especial junto a 6), pedículo hepático (12a), celíaco, hepáticas, esplénica y colon/mesocolon. Misma ponderación 35/40/25 y umbrales ≥60% por ganglio / ≥90% movilización que H/I. Al terminar, abre **L / anastomosis_gastroyeyunal** manualmente: dos cabos tubulares como sustituto término-terminal **APROXIMADO**. Billroth II o Y de Roux suelen ser laterolaterales / mecánicas; no hay malla gástrica ni segunda yeyunoyeyunostomía. A diferencia de este modo, Ivor Lewis conserva la gastroepiploica derecha. Sin gastrectomía total, clips, grapadora, sección ni extracción de pieza.

**Resección anterior baja (M, APROXIMADO):** identifica primero aorta, origen de la AMI, uréter izquierdo, gonadales, plexo hipogástrico superior y nervios hipogástricos. Completa dos ligaduras por energía sostenida 0,3 s: AMI en su origen (ligadura alta, a distancia del plexo) y VMI junto a Treitz, lejos del páncreas. Cólica izquierda, sigmoidea y rectal superior van con la pieza; la ligadura baja es una alternativa aceptada que aquí no se evalúa. Expón 253, 252 y 251 (D3 JSCCR del recto) y retira la grasa de la zona caudal de TME por el plano sagrado: posterior, por delante de la fascia presacra / Waldeyer (venas presacras); lateral, protegiendo los nervios hipogástricos y el plexo hipogástrico inferior; anterior, en el plano de Denonvilliers. Misma ponderación 35/40/25 que H/I/K. Al terminar abre **N / anastomosis_colorrectal** manualmente (sustituto manual; en clínica suele ser mecánica). La movilización del ángulo esplénico se practica en I. Sin grapadora, sección, extracción de pieza ni ileostomía.

**Apendicectomía (A, nivel N1, APROXIMADO):** sigue las tenias del ciego hasta su convergencia: ahí está la base del apéndice. Identifica el íleon terminal y, en profundidad (retroperitoneo), el uréter derecho, los vasos gonadales y los ilíacos; no se disecan. Tracciona el apéndice hacia anterior/craneal, liga la A. apendicular en el mesoapéndice con energía sostenida 0,3 s (sin clips) y no toques el tronco ileocólico. Después abre la ventana del mesoapéndice junto a la base con la pinza abierta, sin energía sobre ciego ni íleon. No hay ganglios: el progreso pondera 35/25 renormalizado (≈58 % pedículo, ≈42 % ventana). El cierre del muñón (endoloop/clips), la sección y la extracción no se simulan.

**Colecistectomía (B / `colecistectomia`, nivel N1, APROXIMADO; también `run3d_windows.bat colecistectomia`):** tracciona el fondo a craneal y la bolsa de Hartmann a lateral. Localiza el surco de Rouvière y la base del segmento 4 y diseca siempre por encima (ventral) de esa línea: el colédoco queda por debajo. Logra la **visión crítica de seguridad**: limpia el triángulo hepatocístico (cara anterior y posterior; el ganglio cístico marca la A. cística) y separa el tercio inferior de la vesícula de la placa cística sin entrar en el hígado. El HUD muestra el % de cada zona; hasta que todas pasan del 90 % el simulador **no deja ligar** (cada intento cuenta como error de seguridad: −10; el cístico y la A. cística cuentan por separado, y repetir el mismo pedículo antes de 2 s no vuelve a restar). El tejido que se pierde por **desgarro** también cuenta para el % de la CVS, no solo el disecado. Con la CVS lograda, liga el cístico y la A. cística cerca de la vesícula con energía sostenida 0,3 s (sin clips), lejos del colédoco y de la A. hepática derecha. No diseques la grasa medial e inferior al colédoco ni por debajo de la línea R4U (penaliza). Si en la vida real no se logra la CVS: rescate (colecistectomía subtotal o colangiografía), no simulado. Esta colecistectomía lleva además el contexto anatómico y el perfil de uso real de la 1.3.70 (ver «Contexto anatómico y perfil de uso real»).

**Energía en la colecistectomía (cómo disecar):** la grasa del triángulo se diseca sobre todo con **energía**. Pulsa `I` (mayúscula) para poner la mano **derecha** en **Bipolar** o **Monopolar/Hook** (Maryland → Tijera → Bipolar → Monopolar; `i` minúscula cambia la izquierda) y **mantén espacio** (pedal) con la punta sobre la grasa: borra ~3 mm alrededor de la punta cada 50 ms. Con los instrumentos por defecto (grasper + Maryland) el pedal no da energía a la derecha, y la izquierda no la da mientras agarra. En pantalla: la barra de instrumentos (abajo a la derecha), **"+ ENERGÍA"** en la línea de la mano del HUD, humo y el contador "energía X s"; `e` alterna Max / Min. La **disección roma** (cerrar del todo y abrir, o empujar con la pinza cerrada) solo **afina**: cada gesto retira muy poco. Con `perfil_172: on` (opcional, ver docs/PERFIL_1_3_72.md) la tracción lateral del infundíbulo también mueve el conducto cístico y abre la grasa del Calot.

**Niveles N0-N4 (recomendación, no bloqueo):** el menú gráfico agrupa los modos por nivel: N0 habilidades (2), N1 básicos (A, B), N2 intermedios (1, 4, 5, C), N3 avanzados (H, J, I, 3, E), N4 expertos (K, L, M, N, F, G, 6). Ninguna tecla cambió. Se recomienda subir de nivel tras 2 sesiones consecutivas que cumplan los umbrales actuales (≥60 % de exposición por ganglio y ≥90 % de movilización). La racha se cuenta **por alumno**. Nada se bloquea. `python main3d.py --niveles` imprime la lista. Un procedimiento concreto se lanza igual que antes: `run3d_windows.bat colecistectomia`.

**Hemicolectomías 1.3.16 (APROXIMADO):** en H/I completa control vascular → D2 → movilización lateral. Expón los pedículos y mantén energía 0,3 s sobre cada uno, lejos de estructuras críticas: se vuelven grises al contar como ligados (4 a la derecha, 3 a la izquierda). Una interrupción reinicia la ligadura. No equivale a una técnica clínica de sellado ni usa clips. Retira grasa superficial junto a la línea de Toldt y la flexura, protegiendo uréter/gonadales y el bazo a la izquierda. El HUD avanza de fase al completar pedículos, exponer cada ganglio ≥60% y movilizar ≥90% de la zona. El progreso pondera 35% pedículos, 40% exposición ganglionar media y 25% grasa retirada en la zona lateral. Después abre **J** (ileocólica derecha) o **3** (colocólica izquierda); no cambia automáticamente de modo. Sección intestinal, extracción de pieza y grapadora no se simulan.

**Modos 1.3.0:** haz Ivor Lewis en orden E → F → G. En H e I, el objetivo D2 son los ganglios pericólicos e intermedios: no hace falta llegar a los principales. Si la pinza o la energía se acercan a la VMS, el duodeno, el uréter o el recurrente, el aviso rojo es lo esperado. Anota lo que no se parezca a la realidad para poder corregirlo.

**Novedades de la 1.2.0 que conviene probar en la primera sesión:**
- **Nudo (`k`):** al bloquearse aproxima de verdad los bordes. El HUD muestra «bordes en los puntos X mm». El lazo simple (`K`) cierra menos.
- **TAMIS:** el recto es ahora un canal curvo visto desde la luz. El HUD ya no muestra las líneas de la pelvis. El margen se mide en el punto de contacto 3D, así que da lo mismo con la óptica a 0° o a 30°.
- **TAMIS cierre (opción C):** cierre transversal del defecto con el motor de sutura.
- **VATS:** el recurrente izquierdo rodea el cayado por debajo y asciende por detrás.
- **Uniportal:** el bronquio muestra anillos de cartílago y la pared membranosa posterior.

- **Pasos guiados:** abajo verás «Paso i/n». Pulsa **n** para el siguiente y **b** para el anterior (igual en 3D, 2D y web; `p` sigue funcionando como alias en 3D/2D).
- **HUD de entrenamiento (1.3.33):** por defecto solo muestra procedimiento y nivel, fase/progreso, pinzas y alertas. La telemetría (tets, subpasos, ms, preset, pose) aparece con **d** (diagnóstico) o con `hud: {dev: true}` en `config.yaml`. La lista de atajos sale con **h**.
- **Tarjeta final:** al salir (`q`) verás la puntuación, seguridad y progreso, si cumples el umbral (APROBADO / REPETIR) y los consejos. Pulsa **N** = siguiente recomendado, **R** = repetir o **Q/Esc** = cerrar; las demás teclas no hacen nada.
- **Teclas:**

  | Tecla | Acción |
  |---|---|
  | `v` | AR / virtual |
  | `u` | Cursor (ratón) on/off. Con cámara y pinzas físicas arranca **apagado** para no quitarle una mano al tracker; con `--test` arranca encendido. Solo con el cursor encendido: clic izq. = cerrar, der. = energía, rueda = tracción |
  | `[` `]` | bisel 30° |
  | `,` `.` | horizonte |
  | `+` `-` | avance |
  | `o` | opacidad |
  | `m` | espejo |
  | `k` | nudo 2-1-1 |
  | `K` | lazo simple |
  | `t` | cambia la mano del ratón |
  | `espacio` | pedal (energía ~0,35 s) |
  | `r` | reinicia el intento (lo guarda) |
  | `j` | informe |
  | `s` | captura |
  | `n` / `b` | paso siguiente / anterior (`p` = alias de `n`) |
  | `d` | diagnóstico: colores + telemetría |
  | `c` | **calibrar las pinzas, una mano a la vez, a la altura de trabajo** (1.3.48; con el flujo en marcha, `c` captura ya) |
  | `1` / `2` | recalibrar **solo** la izquierda / la derecha (mordazas + alineación) |
  | `a` | repetir solo la **alineación** de las dos manos; `3` / `4` = solo la izquierda / la derecha |
  | `z` o Retroceso | cancelar la calibración (se conservan los valores anteriores) |
  | `x` | pinza real delante del tejido (oclusión) on/off |
  | `i` / `I` | rol del instrumento real de la mano izquierda / derecha en la barra de instrumentos (grasper, Maryland, tijera, bipolar, monopolar/hook, engrapadora, succión/irrigación y, con el perfil 1.3.70, clip) |
  | `e` | modo de energía Max / Min de los instrumentos de energía |
  | `f` / `F` | congela / descongela la pose de la mano asistente / de la otra |
  | `H` | oculta / muestra la barra de instrumentos |
  | `A` / `D` | anatomía AR on/off / siguiente preset de anatomía (con la anatomía activa) |
  | `G` / `M` | engrapadora: cartucho 35/60 mm / práctica ↔ realista |
  | `N`, `l` / `L` | drills de sutura: Reset Needle; pronar / supinar la aguja |
  | `w` | shader realista on/off (si el render realista está activo) |
  | `g` | panel de pasadas GL (datos con `--gl-timers`) |
  | `h` | ayuda (atajos) |
  | `q` o Esc | salir |

**Profundidad de las pinzas (APROXIMADO, activada por defecto):** `tracking.depth.enabled` vale `true` por defecto (valor de fábrica desde la rama de oclusión; `config_version: 3` en adelante). La punta puede quedar delante o dentro del tejido; a menos de `snap_mm` (4 mm) de la superficie, o detrás de ella, se pega y puede agarrar. El 3D estima la distancia por el tamaño aparente de las dos marcas de color (`tracking.depth.marker_mm` = diámetro equivalente de UNA marca, 10 mm por defecto; la calibración guiada mide uno **por mano** y lo guarda en `calibracion_pinzas.json`); al cerrar la pinza la profundidad se congela en la del último frame abierto. En los drills la posición XY de la punta es el rayo ∩ almohadilla y la profundidad solo da la altura (`xy_superficie_drills`). **1.3.70:** con el contexto de la colecistectomía se enciende `snap_histeresis`: una vez pegada a la superficie, la punta se queda pegada hasta 9 mm (`snap_hold_mm`) durante 6 frames (`snap_soltar_frames`), sin parpadeo en el borde de `snap_mm`. `enabled: false` = punta siempre apoyada en el tejido, como en 1.3.13. No es visión estéreo.

**Collar ArUco 360° (opcional, desactivado desde 1.3.20):** con `tracking.collar.enabled: true` el 3D detecta los IDs 4-7 (izquierda) y 8-11 (derecha) de `docs/imprimir/collar_pinzas_aruco.pdf` y los muestra en el HUD y en el informe como diagnóstico, pero ya no mueve la punta ni fija su profundidad. Si el marcador se ve con menos de 20 px de lado o en menos del 50 % de los frames, el HUD indica `collar ignorado`. Las marcas de color siguen siendo las que detectan posición y apertura/cierre. Para regenerar la tira: `python main3d.py --sheet docs/imprimir`.

**Placa u hoja ArUco del suelo (IDs 0-3):** vista desde la cámara, ID 0 arriba-izquierda, 1 arriba-derecha, 2 abajo-derecha y 3 abajo-izquierda. Si la placa o la hoja está girada, el HUD muestra `AVISO: Hoja ArUco girada ~180°` (la superposición sale del lado contrario); si los IDs están en esquinas equivocadas, `Hoja ArUco mal colocada` y se conserva la última pose buena.

- **Sin marcadores** puedes usar el ratón:
  - clic izquierdo: cerrar la pinza;
  - clic derecho: energía;
  - rueda: tracción;
  - espacio: pedal.
- **Al salir (`q`)** aparece el **RESUMEN** con la puntuación orientativa, la seguridad, el progreso y consejos. Cada intento se añade a **`sessions\progreso.csv`** (ahora con columna `alumno`; un CSV antiguo se actualiza solo), que se abre con Excel (separador «;»). En el menú, **P = Mi progreso** muestra tus sesiones recientes y la tendencia por procedimiento.
  La puntuación es **APROXIMADA y no está validada**; sirve para comparar tus propios intentos.

### Calibrar las pinzas, una a una (1.3.48)
Antes había que cerrar/abrir las dos pinzas a la vez y pulsar `C` dos veces. Ahora se calibra **una mano cada vez y se captura sola**: no hay que teclear con las manos ocupadas. Pulsa **`C`** una vez y sigue el cartel grande de abajo (en los toques, al centro; 1.3.49). Cada paso se captura cuando lo que pide se ve **estable ~1,5 s** (barra y cuenta atrás: «Mantenla quieta… 0,9 s»). Si te mueves o la pinza se pierde, la cuenta vuelve a empezar y el cartel dice por qué.

**Hazla a la altura de trabajo (1.3.70).** Calibra con las pinzas a la **misma distancia de la cámara** a la que vas a operar, abriéndolas solo lo que las abres de verdad y cerrándolas del todo. Es especialmente importante desde la 1.3.70: con el contexto de la colecistectomía `tracking.jaw_scale_norm` viene activo, la apertura se mide sin depender de la distancia y los umbrales quedan en unidades adimensionales (de fábrica 1,4 CERRADA / 2,0 ABIERTA, clave `grasp_norm`). Una calibración manual guardada en las unidades antiguas (sin `jaw_scale_norm`) se ignora con un aviso en consola: recalibra con `c` una vez.

Pasos para **cada mano** (primero la izquierda y luego la derecha; con las dos son 12 pasos):

| Paso | Cartel | Qué hacer |
|---|---|---|
| 1 | «ABRE la pinza IZQUIERDA del todo» | Abierta, frente a la cámara, con **las dos cintas** a la vista, quieta |
| 2 | «CIERRA la pinza IZQUIERDA por completo» | Cerrada del todo (las cintas se juntan), quieta |
| 3-6 | «TOCA con la punta CERRADA el marcador 0 (arriba-izquierda)» → 1 (arriba-derecha) → 2 (abajo-derecha) → 3 (abajo-izquierda) | Con la pinza **cerrada**, apoya la punta en el **centro** de cada marcador ArUco de la placa o la hoja (IDs 0-1-2-3) y mantenla quieta |

  ![Cartel de calibración, pinza abierta](manual/calibracion_abierta.png)

- **Comprobación de color (en el mismo cartel):** «Color IZQ: 0,8 % de la imagen · 2 cinta(s) · OK». Si el color marca más del 5 % de la imagen (fondo o piel del mismo tono) o no ves las cintas, pone **REVISA**, no captura y dice qué corregir. Así compruebas el color antes de capturar.

  ![Aviso de color en el cartel](manual/calibracion_color.png)

- **Alineación (pasos 3-6):** compara dónde ve el sistema la punta con el punto real de la hoja (centros de los marcadores, que son puntos 3D conocidos). Calcula, **por mano**, un desplazamiento y, solo si es robusto, una pequeña escala y giro (≤ ±10 % y ≤ 6°). Se aplica a la **punta de interacción (invisible)**: agarre, contacto y corte caen donde de verdad está la punta. Al terminar la mano, la consola y el informe dan el **error residual en mm** (y el que había antes) y el mensaje final lo repite: «alineación OK: error 1,8 mm (antes 7,4)». Si el error queda por encima de 15 mm, esa mano repite los 4 toques. Necesita la placa o la hoja ArUco a la vista (≥ 2 marcadores).

  ![Paso de alineación](manual/calibracion_alineacion.png)

- **Una sola mano:** `1` = izquierda, `2` = derecha (mordazas + alineación); `a` = solo alineación de las dos; `3` / `4` = solo alineación izquierda / derecha. `Z` o Retroceso cancela y conserva lo anterior. Con el flujo en marcha, `C` captura ya la lectura actual si es válida.
- **Se empieza por la pinza abierta** (no por la cerrada) porque así el tracker aprende primero el tamaño de UNA cinta y reconoce bien la fusión al cerrar. Si la cerrada sale casi igual que la abierta, no se captura («Casi igual que ABIERTA: cierra más»).
- **Dónde se guarda:** al terminar, los umbrales por mano y la alineación se escriben en **`calibracion_pinzas.json`** (junto a `config.yaml`; no se sube a git) y se **cargan solos al abrir**. Los umbrales siguen imprimiéndose para `config.yaml` (`grasp.por_mano`), que **manda** sobre el archivo. `calibracion_mordazas.archivo: ""` desactiva el archivo. La alineación se puede apagar sin borrarla con `calibracion_mordazas.alineacion.aplicar: false`.
- **Ajustes (`config.yaml`, ver `config.yaml.example`):**

```yaml
calibracion_mordazas:
  hold_s: 1.5                  # segundos estables para capturar solo
  auto: true                   # false = solo con la tecla c
  archivo: calibracion_pinzas.json
  alineacion: {activar: true, aplicar: true}   # activar: false = solo mordazas, sin los 4 toques
```

#### Calibración automática de las mordazas (1.3.70, `tracking.jaw_auto`)
Con el contexto de la colecistectomía viene encendida (el perfil pone `jaw_auto: {enabled: true}`; fuera del perfil solo actúa si la fijas tú en `config.yaml`). Durante los primeros segundos de uso (`warmup_s`: 6 s) observa la apertura mínima y máxima de cada mano y después se adapta despacio (`adapt`: 0,02) para proponer los umbrales de CERRADA y ABIERTA; los guarda como `auto_mordazas` en `calibracion_pinzas.json` (cada ~30 s). Si el rango observado es muy estrecho no toca nada.
- **La calibración manual con `c` siempre gana:** esa mano deja de ajustarse. También mandan los `grasp.por_mano` de `config.yaml`.
- No sustituye a `c` la primera vez: calibra a la altura de trabajo y deja que la automática afine.
- Se apaga con `tracking: {jaw_auto: {enabled: false}}`.

#### Cambios de la calibración en 1.3.49
- Mientras calibras, el panel de texto de **arriba a la izquierda se oculta** (tapaba el marcador ID 0).
- En los **4 toques** el cartel va al **centro** y ves una **mira** sobre el marcador que toca (verde = hoja fijada) y un **punto rosa en la punta** que detecta el sistema, unidos por una línea: es el offset real en vivo.
- La hoja se **fija (pose congelada)** al empezar los toques, con los 4 marcadores a la vista unos instantes: así puedes tapar esquinas con la pinza. Si la hoja o la cámara se mueven, el cartel dice «Se movió la hoja o la cámara» y se vuelve a fijar en cuanto ve los 4 marcadores quietos.
- El toque vale si el marcador pedido es **el más cercano** a la punta y está a **≤ 100 mm**; si estás más cerca de otro, el cartel te dice cuál.
- La **punta** es ahora el **extremo de la funda** (no su centro), igual con la pinza abierta o cerrada (`tracking.jaw_tip_mode`).
- Los toques miden además el **tamaño de la funda de cada pinza** (`marker_mm` por mano, para la profundidad) y se guarda en `calibracion_pinzas.json`.
- Calibrar el color ya no pide un brillo mínimo alto (V mínimo ≤ 85): la funda en sombra no se pierde.

#### Opciones nuevas de seguimiento y cámara (1.3.57)
- Si con la Maryland el «+» de la punta queda al costado de la funda: `tracking.jaw_tip_curva: true` en config.yaml.
- Para no esperar a ver las dos mordazas abiertas al empezar: `tracking.jaw_ref_semilla: true` (usa el tamaño de funda de tu última calibración; recalibra si cambias de funda o de distancia de cámara).
- Si la imagen cambia de brillo o color mientras entrenas: `run3d_windows.bat --setup`, en el último paso pulsa **b** y ENTER (fija exposición y balance de blancos). Para volver a automático borra `auto_exposure`/`auto_wb` de `camera` en config.yaml.

#### Pase bimanual y cómo activar el replay (1.3.56)
En la transferencia, el pase cuenta cuando la punta que recibe cierra cerca de la ficha **como se ve en la imagen** (no hace falta que la profundidad coincida). Abre la mano que entrega después de que la otra cerró; si se te cae, la otra mano tiene 0.35 s para recogerla.
Para revisar una sesión: `session.record_video: true` en config.yaml; al terminar, `python tools/replay_video.py sessions/video --config config.yaml --calib calibracion_pinzas.json` (estados por mano) y `python tools/replay_sim.py <avi> --drill drill_transferencia --config config.yaml --calib calibracion_pinzas.json` (repite el ejercicio y lista eventos).

#### Sin pinza virtual, nunca (1.3.56)
La pinza virtual **se eliminó**: no se dibuja ningún instrumento virtual (ni en AR, ni en el laparoscopio virtual `v`, ni con el cursor del ratón `u`, que ahora solo mueve la punta de interacción). `render.pinza_virtual`, `pinza_virtual_ar` y `pinza_sombra_ar` se leen pero se ignoran. Lo que en 1.3.55 parecía una «pinza virtual blanca que hunde el modelo» era el **oclusor** de la pinza real: una cápsula que dejaba ver la cámara completa (la hoja blanca bajo la almohadilla) y que, con la punta estimada «dentro del tejido», dibujaba un borde como de hundimiento. Desde 1.3.56 el oclusor solo muestra los píxeles que parecen pinza (oscuros o del color de la funda), siempre delante del tejido, y se coloca en el rayo de la punta real (no en la punta alineada). Si alguna vez quieres el comportamiento anterior: `oclusion_pinza.solo_pixeles_pinza: false` y `profundidad: true`. La tecla `x` sigue apagando el oclusor.

#### Pinza derecha siempre «CERRADA» (1.3.55)
Si una pinza se ve con las **dos cintas separadas** pero el HUD dice CERRADA y nunca agarra, el umbral de ABIERTA de su calibración es **demasiado alto** para tu distancia de trabajo (calibraste con la pinza muy abierta o muy cerca de la cámara). Desde 1.3.55 el simulador lo detecta (aviso en consola y `apertura_auto` en el informe) y usa un umbral efectivo, pero lo correcto es **recalibrar esa mano**: tecla `2` (derecha) o `1` (izquierda), con la pinza **a la altura y distancia con las que trabajas**, abriéndola solo lo que la abres de verdad (que se vean las dos cintas) y luego cerrándola del todo.

#### Sin pinza virtual en AR (1.3.48)
En AR (hoja ArUco) ya **no se dibuja la pinza virtual** sobre la imagen: nunca coincidía con la real. Lo que se ve es tu pinza real; las puntas rastreadas y el estado ABIERTA/CERRADA siguen siendo los **puntos de interacción invisibles** (agarrar, tocar objetivos, cortar) y la pinza real sigue **tapando el tejido** donde está delante (oclusión, tecla `x`). (Desde 1.3.56 no se dibuja en ninguna modalidad: ver «Sin pinza virtual, nunca».) Desde 1.3.55 tampoco se dibuja una pinza «fantasma» (p. ej. una mano congelada con Freeze que el seguimiento pierde).

#### Seguimiento de la hoja con 2 marcadores y jaw-pairing (1.3.48)
- Si tapas marcadores y quedan **2 visibles**, la pose de la hoja **ya no se congela**: se refina desde la anterior y solo se acepta si pasa tres guardas por frame (reproyección ≤ 4 px, giro ≤ 4°, traslación ≤ 15 mm); si no, se retiene como antes. Con 1 marcador se retiene siempre. El HUD dice «pose seguida con 2 marcadores». En `config.yaml`: `aruco.dos_marcadores: refinar | retener` (y `dos_max_reproj_px`, `dos_max_giro_deg`, `dos_max_traslacion_mm`, `dos_suavizado`).
- La **segunda cinta** de una mordaza se acepta a mayor distancia si la pinza está cerca de la cámara (la cinta crece): separación máxima = `max(límite fijo, 7 × √área de una cinta)` con tope 3× el límite fijo, y a esa distancia la 2.ª cinta debe medir 0,4-2,5 × una cinta. El mínimo de la 2.ª cinta (25 %) se mide contra UNA cinta, no contra un blob principal inflado. Claves: `tracking.jaw_second_far_size_mult` (0 = apagado), `jaw_second_far_cap_mult`, `jaw_second_far_area_min` / `_max`, `jaw_second_ref_base`. El informe cuenta `frames_pareja_separacion_escalada` y `frames_pose_refinada_2_marcadores`.

### Contexto anatómico y perfil de uso real (colecistectomía, 1.3.64-1.3.70)
El **contexto** de la colecistectomía añade los órganos alrededor del campo (hígado, duodeno, estómago, colon, epiplón, peritoneo), contacto que puntúa (`progreso_contexto.csv`), aspecto realista y halo en las estructuras críticas en alerta. Desde la 1.3.64 está **encendido por defecto**; se apaga con `contexto: off` en `config.yaml` o con `--contexto off` (apagado = la colecistectomía de siempre, idéntica a la 1.3.69). Las mejoras posteriores se encienden **solo con el contexto encendido**, cada una con su clave y respetando cualquier clave explícita de `config.yaml`:
- **1.3.67-1.3.68:** vesícula deformable (`sim3d_gpu.vesicula.on`) y efectos de render realista F6 (`render.f6`).
- **1.3.69:** correa de agarre, marcador sobre el tejido, intención de agarre y agarre blando (Maryland), disección roma, perforación contada una vez por episodio y oclusión de la pinza real que excluye los cuadros ArUco.
- **1.3.70, perfil de uso real (`perfil_170`):** lo activa `perfil_170_contexto_defecto` en `shared/sim3d_contexto.json` y `perfil_170: off` en `config.yaml` lo revierte todo. Incluye: vasos vivos y clips (`vaso_proc`, `clip`; con clip aparece el rol «Clip» en la tecla `i`/`I`), `grasp.slip` (el tejido resbala si tiras demasiado), **proxy de contacto** (`sim3d_gpu.proxy`: la punta no atraviesa estructuras críticas ni órganos; alertas y puntaje usan la punta cruda de la cámara), sombra de contacto también sobre los órganos del contexto, filtro One Euro en la punta (`tracking.one_euro`), histéresis de profundidad, `jaw_scale_norm`, `vision_worker` (la visión corre fuera del hilo principal), calibración automática de mordazas (`jaw_auto`) y salida **glfw** (`display.backend: glfw`; requiere `pip install glfw` en el entorno `.venv3d`; si falta o falla, el simulador vuelve solo a la ventana de OpenCV). No se dibuja ningún instrumento virtual.

Tabla completa de claves y defectos: `docs/PERFIL_1_3_70.md` y `config.yaml.example`.

> **Importante: las claves fijadas en tu `config.yaml` ganan a los defectos nuevos.** Una instalación que ya tiene `display.backend: opencv`, `tracking.vision_worker: false` o `tracking.jaw_scale_norm: false` seguirá con esos valores, y `tracking.smoothing` se ignora cuando One Euro está activo. Al arrancar con el perfil, la consola imprime `[aviso perfil 1.3.70]` por cada una de esas líneas. Para usar los defectos nuevos, borra esas líneas de tu `config.yaml` (o ponlas en `glfw` / `true` / `true`) y **recalibra las pinzas con `c` una vez a la altura de trabajo**. La plantilla `config.yaml.example` ya no fija esas claves.

### Calentamiento antes de operar (1.3.46; bloqueo e instructor desde 1.3.47)
Ejercicios cortos, tipo FLS (cinco en la 1.3.46; hoy son 13), con tus pinzas reales sobre la hoja ArUco. No hacen falta sensores: basta con las cintas cian (izquierda) y verde (derecha) y las mordazas calibradas (tecla `C`, ver «Calibrar las pinzas, una a una» más abajo).

> **Sobre las capturas de esta sección.** Son imágenes reales del simulador, generadas sin cámara con `python tools/capturas_manual.py`. Los paneles usan **alumnos ficticios de ejemplo** (AR, BM, CL, DS, EP, FT) con sesiones inventadas solo para llenar las pantallas; no son datos de nadie. Todas se regeneraron con la 1.3.70, salvo las dos de la pestaña Instructor, que son de la 1.3.47 (con 5 drills) y se conservan marcadas como tales. Las capturas de los drills salen del guion automático de `--demo` (marcadores ArUco sintéticos y puntas con trayectoria guionizada): enseñan el aspecto del HUD y de la capa, no miden habilidad.

**1. Abre el menú y elige un drill.** `run3d_windows.bat` sin argumentos abre el menú gráfico; la fila **Calentamiento** está arriba. Si hoy no has calentado, el cursor empieza en el drill recomendado. Las teclas son **R** puntería, **S** agarre y colocación, **T** transferencia bimanual, **U** clips y **V** corte de forma. Los otros ocho siguen la misma cadena de bloqueo: **W** disección con energía (sellar y cortar vasos), **X** esponja móvil de sutura, **Y** nudo virtual, **Z** sutura continua, **D** needle targeting, **O** ring tower, **7** recorrer intestino y **8** inserción de catéter (más abajo se describen los cinco primeros). También se pueden lanzar directo: `run3d_windows.bat drill_agarre` (o `drill_posicion`, `drill_transferencia`, `drill_clipaje`, `drill_corte`, `drill_energia`, `drill_esponja`, `drill_nudo_virtual`, `drill_sutura_continua`, `drill_needle_targeting`, `drill_ring_tower`, `drill_recorrer_intestino`, `drill_cateter`).

![Menú con el grupo Calentamiento: estrellas, dificultad, récord y drills bloqueados con candado](manual/menu_calentamiento.png)

**2. Juega.** El reloj arranca cuando la cámara ve la primera pinza. La línea «Fase:» del HUD dice qué hacer. Para tomar una ficha hay que **cerrar** la pinza sobre ella (venir abierta) y para soltarla, **abrir**. Aciertos en verde, errores en rojo, y el HUD cuenta objetivos, tiempo y errores.

| Drill | Qué se hace | Captura |
|---|---|---|
| **R** Puntería | Tocar objetivos numerados en orden. Desde residente, con la mano que indica el HUD y con distractores. | ![Puntería](manual/drill_posicion.png) |
| **S** Agarre y colocación | Cerrar sobre la ficha, llevarla a una diana amarilla y abrir. | ![Agarre y colocación](manual/drill_agarre.png) |
| **T** Transferencia bimanual | Pasar la ficha de una pinza a la otra y dejarla en la zona verde. | ![Transferencia bimanual](manual/drill_transferencia.png) |
| **U** Clips | Cerrar la pinza dentro de cada zona marcada del vaso y abrir entre clips. | ![Clips en zona marcada](manual/drill_clipaje.png) |
| **V** Corte de forma | Recorrer el círculo dentro de la banda; cada sector recorrido cuenta, cortar fuera de la banda es error. | ![Corte de forma](manual/drill_corte.png) |

**3. Resultado.** Al terminar, pulsa `q`. La tarjeta muestra las estrellas, el récord, si cambia la dificultad, el reto del día y las medallas nuevas. **N** pasa al siguiente drill recomendado, **R** repite y **Q/Esc** cierra.

![Tarjeta final del drill (informe del guion automático: los tiempos son de simulación, no de una persona)](manual/tarjeta_final.png)

**Puntuación y estrellas (APROXIMADO).** La puntuación orientativa sigue la forma de la fórmula FLS, `100·(t_corte − t − penal·errores)/t_corte`, pero **no está validada contra FLS ni es una métrica clínica**. 1★ = completado, 2★ = puntuación ≥ 60, 3★ = puntuación ≥ 85 y sin errores. Los dos umbrales (60 y 85) se pueden cambiar en `config.yaml` (ver más abajo).

**Dificultad adaptativa.** Cada alumno tiene su dificultad en cada drill (estudiante → residente → cirujano). Sube con 2 sesiones seguidas de 2★ o más en su dificultad y baja con 3 sesiones seguidas sin estrellas. Una dificultad forzada (`--dificultad`) no cuenta para subir ni bajar.

#### Bloqueo obligatorio (1.3.47)
Desde 1.3.47 la progresión **bloquea** de verdad (antes solo recomendaba):
- Un drill solo se abre cuando el anterior tiene al menos una sesión con **≥ 2★** (el primero, Puntería, siempre está abierto). Mientras no, su tarjeta muestra un **candado** y «requiere ≥2★ en …». Si pulsas su tecla, Enter o haces doble clic, no arranca y sale un aviso rojo abajo con el motivo. Lanzarlo por línea de comandos (`--proc drill_clipaje`) también se rechaza, con el motivo en la consola.
- Una dificultad forzada (`--dificultad cirujano` o `dificultad_drill:` en `config.yaml`) **no puede superar la que el alumno ya ganó** en ese drill: se usa la ganada y el HUD avisa. Forzar una más fácil siempre vale.
- Los **procedimientos** (N0–N4) siguen sin bloqueo: la jerarquía solo recomienda.

![Aviso de drill bloqueado (U exige ≥2★ en Transferencia)](manual/menu_bloqueado.png)

**Desbloqueo por el instructor («libre»).** Como no hay cuentas, el instructor decide quién queda libre: en **P → 3 Instructor**, elige al alumno con ↑/↓ y pulsa **L** (o haz clic en su casilla «Libre»); una segunda vez lo revoca. Un alumno libre tiene todos los drills abiertos y puede forzar cualquier dificultad. El desbloqueo se guarda como historial en `sessions/entrenamiento_desbloqueos.csv` (fecha, alumno, acción) y la última fila de cada alumno manda. **No hay contraseña**: protege quien controla el equipo; si quieres que esa tecla no exista, pon `progresion.instructor_desbloqueo: false`. También puedes dejar libres a ciertos alumnos fijos en `config.yaml` (`progresion.libres`), o apagar el bloqueo para todos con `progresion.bloqueo_obligatorio: false`.

![El instructor deja libre a CL: casilla Libre en verde, todos los drills abiertos (captura de la 1.3.47, con 5 drills)](manual/progreso_instructor_libre.png)
![Menú de un alumno libre: los drills siguen abiertos aunque no cumpla el criterio](manual/menu_libre.png)

#### Mi progreso (tecla P, pestañas con Tab o 1/2/3)
- **1 Procedimientos:** tus sesiones recientes de `progreso.csv` y la tendencia por procedimiento.
  ![Mi progreso, pestaña Procedimientos](manual/progreso_procedimientos.png)
- **2 Habilidades:** rango de calentamiento, racha, reto del día, medallas y, por habilidad, dificultad actual, estrellas, récord, curva de puntuación y curva de tiempo. Debajo de cada tarjeta está el **indicador del siguiente nivel**: en rojo y con candado cuando sigue bloqueado («Residente: bloqueado · faltan 2 ses. con ≥2★ (0/2)»), y un candado arriba a la derecha si el propio drill está bloqueado.
  ![Mi progreso, pestaña Habilidades, con candados](manual/progreso_habilidades.png)
- **3 Instructor:** una fila por **cada alumno** que aparezca en `sessions/entrenamiento.csv` o `progreso.csv` de este equipo, con rango, estrellas, media de las 5 últimas sesiones por drill seguida de su dificultad actual (E estudiante, R residente, C cirujano), media de procedimientos, nº de sesiones (drills+procedimientos), última fecha, drills abiertos (k/n) y la casilla **Libre**. ↑/↓ elige (la lista se desplaza si hay muchos alumnos), **Enter** o clic abre sus habilidades, **L** alterna Libre. Solo lee datos locales ya registrados; no inventa nada.
  ![Mi progreso, pestaña Instructor (captura de la 1.3.47, con 5 drills)](manual/progreso_instructor.png)

#### Ajustes en `config.yaml` (1.3.47)
Todo es opcional: sin este bloque valen los valores de fábrica. `config.yaml.example` trae el bloque con los defectos; un valor no válido se ignora con un aviso en consola.

```yaml
entrenamiento:
  puntuacion: {estrellas_2: 60, estrellas_3: 85}      # umbrales de 2★ y 3★ (0-100, estrellas_2 < estrellas_3)
  progresion:
    bloqueo_obligatorio: true                         # false = solo recomienda, como en 1.3.46
    instructor_desbloqueo: true                       # false = la tecla L del instructor queda desactivada
    libres: []                                        # alumnos siempre libres, p. ej. [OG, "Dra. Ruiz"]
  corte: {acepta: [mordaza, energia]}                 # qué cuenta como cortar en el drill V
```

- **`puntuacion.estrellas_2` / `estrellas_3`:** cambian solo las estrellas de las sesiones nuevas (las ya guardadas conservan las suyas).
- **`progresion.bloqueo_obligatorio`**, **`instructor_desbloqueo`** y **`libres`:** ver «Bloqueo obligatorio». También existen `subir_sesiones`, `subir_estrellas`, `bajar_sesiones` y `desbloqueo_estrellas` (por defecto 2, 2, 3 y 2).
- **`corte.acepta`** (drill V): `mordaza` = la pinza CERRADA corta; `energia` = corta con energía (espacio/pedal o clic derecho con el ratón); las dos = cualquiera de las dos vale (por defecto). Con solo `energia`, cerrar la pinza no corta; con solo `mordaza`, la energía no corta. La línea «Fase:» del HUD lo dice.

#### Probar con el ratón sin cámara (`--test`)
`run3d_windows.bat --test` (o `python main3d.py --test`) abre el menú con un fondo sintético y sin pinzas reales. En el drill: **mantener el clic izquierdo = pinza CERRADA** (soltar = abrir), **clic derecho = energía**, **rueda = levantar** y **`t`** cambia la mano que maneja el ratón. El ratón maneja una sola mano, así que **T (transferencia bimanual) necesita las dos pinzas de la cámara** y no se puede completar solo con ratón. Para ver el bloqueo, escribe un nombre nuevo con **0** y comprueba que solo R está abierto.

## Privacidad y modo de respaldo
Si el 3D pasa automáticamente al 2D, al salir del 2D se guardan solo métricas/JSON por defecto. Una imagen requiere la tecla `e`/`s` o autorizar `session.save_image_on_exit: true` en `config.yaml` (valor de fábrica: `false`). Sin captura nueva, el 2D/3D pausa la puntuación y avisa; el modo `--test` sigue siendo una simulación deliberada.

**Grabación de video (opcional, apagada por defecto).** Con `session.record_video: true` en `config.yaml` se graba el video crudo de la cámara (sin audio) en `sessions/video/` y en pantalla aparece **● REC**. **Apunta la cámara solo a la caja de entrenamiento: que no salgan caras, pantallas ni papeles.** Se borran solas las grabaciones de más de 14 días o cuando pasan de 5 GB en total (primero las más viejas). En el modo con inicio de sesión la grabación queda desactivada hasta que los resultados se guarden cifrados. Si la carpeta `sessions/video/` es un enlace, es de otro usuario o la pueden escribir otros, no se graba y la consola dice por qué. En Windows deja la carpeta del simulador dentro de tu perfil de usuario (`C:\Users\<tu usuario>\...`), no en `C:` ni en una carpeta compartida: allí los permisos de Windows impiden que otras cuentas vean los videos. Si quieres guardar los resultados en otra carpeta (por ejemplo otro disco), pon en `config.yaml` la línea `sessions_dir:` con la **ruta real** de esa carpeta: si `sessions` es un acceso directo o enlace simbólico, la grabación no arranca.

**Linux/macOS con umask 002** (carpetas compartidas con tu grupo): la grabación exige que `sessions/` y `sessions/video/` no tengan escritura para grupo ni otros. Si la consola dice «la carpeta tiene escritura de grupo u otros», ciérralas una vez con `chmod 700 sessions sessions/video` dentro de la carpeta del simulador, o arranca el simulador con `umask 077` antes del comando (por ejemplo `umask 077 && ./run3d.sh`) para que lo nuevo nazca privado.

No publicar la raíz del proyecto, `.git`, `sessions/`, `screenshots/`, `informes/` ni la configuración local. Para la web en el mismo PC, servir solo `web/` con `python3 -m http.server 8000 --bind 127.0.0.1 --directory web` y abrir `http://localhost:8000/?embedded`. Desde otro dispositivo, usar HTTPS y una distribución mínima, no el repo completo. Ver README para limites y fuentes JSON admitidas.

## 5. Si algo falla

| Síntoma | Qué hacer |
|---|---|
| «No se encontró Python 3.10-3.12» | Instala Python 3.12 (paso 0.1) marcando *py launcher*. |
| Falla la instalación de paquetes | Comprueba internet y ejecuta `run3d_windows.bat --reinstall`. |
| Backend **CPU** o **Vulkan** teniendo NVIDIA | Actualiza el driver NVIDIA y reinicia. En un portátil: Panel de control NVIDIA → Configuración 3D → *Procesador gráfico preferido* = NVIDIA (o en Windows: Configuración → Pantalla → Gráficos → python.exe → Alto rendimiento). |
| OpenGL «llvmpipe» o «Microsoft Basic» | El mismo ajuste de *Alto rendimiento* para `.venv3d\Scripts\python.exe`. |
| Pantalla negra o «sin cámara» | Cierra Zoom, Teams y Cámara, cambia de puerto USB y repite `--setup`. En `config.yaml` prueba `backend: msmf`. |
| Va lento (< 20 FPS) | `run3d_windows.bat --check` vuelve a medir. O fuerza menos calidad: `run3d_windows.bat pelvis --preset baja`. En la colecistectomía con contexto la visión va en un hilo propio y la salida es glfw, salvo que tu `config.yaml` fije `tracking.vision_worker: false` o `display.backend: opencv`. |
| No sigue la pinza | Repite el asistente (paso 3) con la luz definitiva. Evita los objetos del mismo color. |
| Pinza siempre «CERRADA» (o abre/cierra raro tras actualizar) | Recalibra la mano con `1` / `2` a la altura de trabajo (ver «Calibrar las pinzas»). Las dos cintas están demasiado juntas, solo hay una o un mismo trozo envuelve las dos mordazas; pon una vuelta de cinta en cada mordaza, por separado. |
| AR inestable o desplazado | La placa o la hoja no está plana (la hoja, además, debe estar impresa al 100 %). Mide los 25 mm. Pulsa `v` para el modo virtual. |
| El 3D no arranca | Se abre **la versión 2D automáticamente** y se guarda `informes\error_3d_*.txt`. |
| La calibración no captura («Mantén la pinza QUIETA», «Veo 1 sola cinta», «Color … REVISA») | Es lo que el cartel te pide corregir: pinza quieta ~1,5 s, las dos cintas a la vista al abrir, una sola al cerrar, y sin objetos del mismo color en la imagen. `C` captura a mano la lectura actual; `Z` cancela. |
| La punta de interacción cae a unos mm de la real | Repite solo la alineación con `a` (o `3` / `4` por mano), tocando el centro de cada marcador con la pinza cerrada y quieta. |
| Un drill sale con candado o «BLOQUEADO» | Es el bloqueo de 1.3.47: consigue ≥2★ en el drill anterior, o que el instructor te deje «libre» (P → 3 → L). Para quitar el bloqueo a todos: `entrenamiento.progresion.bloqueo_obligatorio: false` en `config.yaml`. |
| El HUD dice «Dificultad … BLOQUEADA» | Forzaste una dificultad mayor que la ganada: se usa la ganada. Se sube jugando, o con un alumno libre. |
| La consola dice «[aviso perfil 1.3.70] …» | Tu `config.yaml` fija una clave vieja que gana al defecto nuevo (`display.backend: opencv`, `tracking.vision_worker: false`, `tracking.jaw_scale_norm: false` o `tracking.smoothing`). Borra esa línea (o ponla en `glfw` / `true` / `true`) y recalibra con `c`. `perfil_170: off` revierte todo el perfil. |
| No abre la ventana glfw | Falta el paquete `glfw` (`pip install glfw` en `.venv3d`) o falló: el simulador vuelve solo a la ventana de OpenCV y sigue funcionando. |

**Qué enviar al desarrollador:** el `informes\autotest_*.txt` más reciente (lo genera `run3d_windows.bat --selftest`), los archivos `informes\error_3d_*.txt` si los hay y una captura (`s`) de lo que se vea raro.

> Uso exclusivo para entrenamiento. No es un dispositivo médico; la anatomía y los valores biomecánicos son **aproximados**.
