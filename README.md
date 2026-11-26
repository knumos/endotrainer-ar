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

## Primer uso (v1.1) — empieza aquí
Guía paso a paso: **[docs/GUIA_PRIMER_USO.md](docs/GUIA_PRIMER_USO.md)** (qué imprimir, cintas, luz, asistente, problemas). Hoja ArUco: `docs/imprimir/hoja_aruco_A4.pdf`.
Cámara lenta o dudas de formato: `diag_camara_windows.bat` (o `python tools/diag_camara.py`) mide fps reales por formato y resolución y recomienda el bloque `camera:` de `config.yaml` (informe en `informes/`).
- `run3d_windows.bat` (sin argumentos) = **menú gráfico** N0–N4 (teclas 1–6, A–N siguen como atajos; P = mi progreso); la primera vez abre el **asistente** (`--setup`: cámara, colores cian/verde/hilo con clics, ArUco 4/4 → `config.yaml`) y el **diagnóstico** (`--check`: backend CUDA/Vulkan/CPU, OpenGL, cámaras y calidad elegida por FPS medido → `preset_medido.json`).
- `--selftest`: prueba los 13 procedimientos y escribe `informes/autotest_*.txt` para enviar. Si el 3D falla, se abre la versión 2D automáticamente (`informes/error_3d_*.txt`).
- Pasos guiados en pantalla (`n`/`b`; `p` alias), HUD con chips de progreso (grasa, ganglios, CVS, pedículos, tensión; APROXIMADO), resumen final con puntuación orientativa (APROXIMADA) y `sessions/progreso.csv` (Excel, columna `alumno`).

## Simulador 3D (v1.0, recomendado) — `main3d.py`
Tejido volumetrico XPBD neo-Hookeano en GPU (Taichi: CUDA → Vulkan → CPU), render OpenGL y registro AR con la hoja ArUco. El 2D (`main.py`, web) sigue como respaldo.
- Windows + NVIDIA: doble clic en `run3d_windows.bat` (crea `.venv3d` con Python 3.10-3.12, comprueba `nvidia-smi`). `run3d_windows.bat --check` diagnostica GPU/OpenGL; `run3d_windows.bat anastomosis` abre la anastomosis. Driver NVIDIA reciente; no hace falta instalar el CUDA Toolkit (Taichi trae su runtime).
- Linux/macOS: `./run3d.sh [pelvis|anastomosis|anastomosis_colon|vats|tamis|uniportal|tamis_cierre|ivor_abdominal|ivor_toracica|ivor_anastomosis|hemicolectomia_der|hemicolectomia_izq|anastomosis_ileocolica]`. Manual: `pip install -r requirements-3d.txt`.
- Procedimientos (`--proc`): `pelvis` = linfadenectomia pelvica + diseccion (lado configurable); `anastomosis` = sutura manual termino-terminal de intestino delgado (pared 2 mm); `anastomosis_colon` = colocólica tras hemicolectomía izquierda (2,5 mm, Ø 4 cm); `vats` = VATS izquierda, linfadenectomia 4L/7/10L (cayado, AP, ligamento arterioso, recurrente, vago, frenico, bronquio); `tamis` = escision de espesor completo con margen de 1 cm (marcado, anillo, margen profundo, pieza liberada); `uniportal` = sleeve bronquial por puerto unico (sutura continua desde la pared membranosa, choque de ejes en el puerto); `tamis_cierre` = cierre transversal del defecto de TAMIS con sutura y nudo (pared rectal 3 mm). **Nuevos en 1.3.0:** `ivor_abdominal` = Ivor Lewis 1/3, fase laparoscópica (gástrica izquierda, gastroepiploica derecha preservada, pilares, ganglios JES 3a/7/8a/9/11p); `ivor_toracica` = Ivor Lewis 2/3, VATS derecha (ácigos, conducto torácico, tráquea/carina, recurrente derecho, vago, aorta; ganglios 107/108/110); `ivor_anastomosis` = 3/3, anastomosis esofagogástrica intratorácica manual (pared esofágica 4 mm); `hemicolectomia_der` / `hemicolectomia_izq` = control vascular + disección D2 + movilización lateral (APROXIMADO), según JSCCR (pericólicos + intermedios: 201/202/212/222-rt dcha.; 231/232/241/242 izq.) con VMS, duodeno, uréter, gonadales, nervios hipogástricos como estructuras críticas; `anastomosis_ileocolica` = sutura manual íleo-cólica. La anastomosis colocólica de la hemicolectomía izquierda usa `anastomosis_colon`. `gastrectomia_distal` / `anastomosis_gastroyeyunal` = gastrectomía distal D2 JGCA y su sustituto manual. **Nuevos en 1.3.23:** `resection_anterior_baja` = resección anterior baja (ligadura alta de AMI + VMI, D3 JSCCR 253/252/251, TME en el plano sagrado; APROXIMADO); `anastomosis_colorrectal` = sutura manual colorrectal sobre el segmento `recto` (en clínica suele ser mecánica). **Nuevo en 1.3.28:** `apendicectomia` (menú **A**) = apendicectomía laparoscópica: ligadura de la A. apendicular (rama del territorio ileocólico, por el mesoapéndice) y ventana del mesoapéndice en la base; ciego/convergencia de tenias e íleon terminal no-go térmicos; tronco ileocólico, uréter derecho, gonadales e ilíacos críticos (retroperitoneo); sin ganglios ni anastomosis; cierre del muñón y extracción no simulados (APROXIMADO). Jerarquía N0-N4: `python main3d.py --niveles` (recomienda, no bloquea). **Nuevo en 1.3.29:** `colecistectomia` (menú **B**) = colecistectomía laparoscópica con visión crítica de seguridad (CVS): primero se limpia el triángulo hepatocístico (cara anterior y posterior) y se separa el tercio inferior de la vesícula de la placa cística; solo entonces se pueden ligar el conducto cístico y la A. cística (ligar antes = error de seguridad y no se ejecuta). Colédoco/hepático común, conducto hepático derecho, A. hepática derecha, A. hepática común/propia, vena porta, duodeno y placa cística/lecho hepático son críticos/no-go; surco de Rouvière y base del S4 como referencias (disecar por encima de la línea R4U). Zonas de grasa a preservar (medial e inferior al colédoco; por debajo de R4U) penalizan. Clips, sección, colangiografía y extracción no simulados (APROXIMADO).
- **Calentamiento tipo FLS (1.3.46):** el menú gráfico tiene arriba 5 drills para hacer con las pinzas reales (teclas **R–V**: puntería, agarre, transferencia bimanual, clips y corte de forma), o `--proc drill_*`. La dificultad (estudiante/residente/cirujano) se adapta sola a cada alumno. Hay estrellas, récords, racha, reto del día y medallas. Los resultados van a `sessions/entrenamiento.csv`. En Mi progreso (P), la pestaña **2** muestra las habilidades y la **3** la vista de instructor. Detalle en el changelog 1.3.46.
- Nudo (anastomosis/colon/uniportal): tecla `k` = nudo de cirujano 2-1-1; `K` = primer lazo simple (desliza). Informe: tension de cierre, seguro/inseguro, aposicion antes/despues.
- Puerto unico (tamis/uniportal): los ejes de instrumentos y optica colisionan en 3D; el HUD muestra choques, tiempo en conflicto y separacion minima.
- Opciones: `--test` (sin camara), `--virtual` (sin ArUco), `--preset test|baja|media|alta|ultra`, `--demo DIR`, `--bench`, `--sheet DIR` (hoja ArUco PNG+PDF).
- Collar ArUco 360° (APROXIMADO): imprime `docs/imprimir/collar_pinzas_aruco.pdf` al 100 % en papel mate: marcadores de 3 mm, tira directamente sobre el vástago de 5 mm cerca de la punta (circunferencia 15,7 mm), sin cilindro aparte. Necesita buena luz y enfoque; sin ID vuelve a color + tamaño. IDs 4-7 izquierda y 8-11 derecha; la hoja del suelo sigue con 0-3. Ver `docs/GUIA_PRIMER_USO.md`.
- Controles: `u` = cursor on/off (con camara y pinzas fisicas arranca SIEMPRE apagado y, si lo enciendes, el HUD avisa `el RATÓN controla la pinza…`; con `--test` encendido; `mouse.enabled` solo cuenta con `--test` o sin tracking); con el cursor encendido: clic izq = cerrar, der = energia, rueda = traccion; `t` = cambia la mano del raton (izquierda/derecha), `m` = espejo, `v` = AR/virtual (en virtual el HUD avisa: la superposición no sigue la cámara), `d` = panel de depuración de colores, `[` `]` optica 30°, `,` `.` horizonte, `+` `-` avance, `o` opacidad, `r` reset, `j` informe, `q` salir.
- Anastomosis: la mano izquierda (porta) clava la aguja en la serosa a 3-5 mm del borde y la mantiene hasta atravesar la pared (cabo A y luego B); la mano derecha toma el hilo y tensa. El HUD muestra tension (N), aposicion, borde mesenterico (zona de riesgo de fuga), profundidad y alertas (punto superficial, pared posterior, tension excesiva/corte, cabo equivocado).
- **Salida por GPU (opcional, 1.3.43):** `pip install glfw` en el entorno 3D y `--display glfw` (o `display: {backend: glfw}` en `config.yaml`). Abre una ventana OpenGL nativa: el render y el HUD se presentan desde la GPU sin leer cada fotograma a la CPU. Por defecto sigue la ventana OpenCV; sin `glfw` instalado (o si la ventana no se puede crear) vuelve sola a OpenCV con un aviso. No hay tecla para cambiar en caliente: se elige al arrancar. Mismas teclas y ratón; `s`, la grabación con overlay y la tarjeta final leen del FBO propio de la ventana.
- Pruebas 3D: `.venv3d/bin/python -m unittest tests.test_sim3d tests.test_sim3d_m2` (se omiten sin taichi). Holguras anatomicas: `python tools/check_anatomy3d.py vats tamis`. Fuentes: `docs/REFERENCES.md`.

## Version web (iPad y escritorio) — `web/index.html`
> **CONGELADA desde 1.3.43 (decisión de Oswaldo):** la versión web queda descartada para las próximas versiones. El código se conserva tal cual (no se borra), pero no se regenera ni se actualiza: `web/index.html` sigue con los datos de 1.3.41. Los tests de paridad web que fallan solo por cambios del escritorio se omiten con ese motivo. Se reconsiderará cuando el simulador de PC esté más sólido.

Una sola pagina autocontenida (sin dependencias ni internet): mismos modos 1-6, pasos, leyenda, alertas, choque, bisel 30°/horizonte, opacidad, tracking de dos manos, diseccion con el dedo y resumen de sesion descargable (JSON + PNG). Se dibuja con la misma geometria que Python (comprobado por tests).

**Importante (camara en iPad):** Safari solo da acceso a la camara (getUserMedia) en paginas servidas por **HTTPS** o desde **localhost**. Si abres `index.html` desde la app Archivos (file://) la pagina funciona, pero lo normal es que la camara quede **bloqueada** y solo veas el modo Demo.

Opciones para usarla con camara:
1. **En el mismo ordenador (local):** desde la raiz del proyecto, `python3 -m http.server 8000 --bind 127.0.0.1 --directory web` y abrir `http://localhost:8000/?embedded`. Se sirve solo `web/`, no la raiz del repositorio; `?embedded` usa el contenido incluido en el HTML.
2. **Desde iPad u otro dispositivo:** publicar por **HTTPS** una carpeta de distribucion minima que contenga `web/index.html` y las licencias necesarias, no el repositorio completo. Usar un despliegue y acceso autorizados; localhost en el iPad no es el PC. GitHub Pages u otro hosting deben desplegar solo esa distribucion, no la raiz del repo.
3. **Nunca publicar** `.git`, `sessions/`, `screenshots/`, `informes/`, configuracion local (`config.yaml`, copias y calibraciones) ni la carpeta completa del proyecto. `.gitignore` no impide que un servidor HTTP lea esas rutas. HTTPS protege el transporte, no selecciona archivos ni sustituye control de acceso.

Uso en iPad (horizontal):
- Selector de camara: **Trasera**, **Frontal** o la camara USB-C/UVC conectada (iPadOS 17+ las lista por nombre tras dar permiso). "Demo" usa una imagen sintetica sin camara.
- Botones grandes a la derecha: modo, ◀ b / n ▶ (pasos), Leyenda, bisel ±15° y Horizonte fijo, Opacidad, Tracking, "Dedo: Izq./Der." (que mano simula el dedo), Calibrar Izq./Der. (pulsa y luego toca el marcador en la imagen; se guarda en el iPad), ↺ Color (valores por defecto), Contadores 0, Sesion ⬇ (descarga JSON + PNG; en iPad van a Descargas de Archivos), ⛶ pantalla completa.
- Arrastrar el dedo sobre la imagen = punta del instrumento (en el modo 6 retira la grasa).
- En escritorio funcionan las mismas teclas que en Python (0-6, n, b, h, [, ], r, l, t, k, c, e, +/-).

Datos compartidos: `shared/endotrainer_data.json` (anatomia, modos, pasos, leyendas, colores, umbrales, diseccion) es la **unica fuente** para Python y web. Tras editarlo: `python tools/build_web.py` (lo embebe en `web/index.html`; un test falla si se olvida). La web valida la copia embebida antes de iniciar. Por http(s), sin `?embedded`, puede leer `../shared/endotrainer_data.json` o `?data=RUTA.json`, exclusivamente del mismo origen, sin credenciales en la URL ni redirecciones. No admite URLs remotas arbitrarias. Se validan esquema compatible, tipos, IDs, rangos y limites de recursos; ante datos alternativos invalidos o no disponibles usa la copia embebida y lo indica. Para distribucion habitual, preferir `?embedded`; no ampliar la raiz publicada para acceder a `shared/`. `config.yaml` queda para ajustes de cada maquina (camara, HSV, interfaz) y puede sobrescribir `alerts:`, `overlays:` o `colors_rgb:`.

Limites de la web (honestos):
- Tracking HSV simple sobre una imagen reducida (320 px de ancho): menos preciso que OpenCV y sensible a la luz; calibrar con buena iluminacion. Sin suavizado morfologico ni desenfoque como en Python.
- Rendimiento depende del iPad: el tracking y el modo 6 son lo mas costoso (probado solo en Chrome headless de escritorio, **no en un iPad real**).
- Los colores y el texto pueden diferir unos pixeles de Python (fuente del sistema en vez de DejaVu; textura de grasa con otro generador aleatorio; mascara de diseccion rasterizada en JS: diferencia < 1.5 % en "zona despejada").
- iPad: un solo stream de camara; al pasar Safari a segundo plano la camara se pausa. No hay grabacion de video.
- No hay modo offline instalable (PWA/service worker); "Añadir a pantalla de inicio" funciona pero necesita conexion para cargar la pagina si esta alojada.

## Pinza abierta/cerrada (v0.5)
![marcas](docs/markers_jaws.png)

```
   ABIERTA            CERRADA
      [■]  <- cinta     
     /                  ═══[■]   (las dos cintas se funden en 1 mancha)
 ═══<
     \
      [■]  <- cinta
```
- Un trozo de cinta **del mismo color que la mano** en cada mordaza (cara exterior, ~1 cm de la punta, ~5 mm).
- Apertura = distancia entre las dos manchas (normalizada); histéresis (cierra < 0.035, abre > 0.06; `grasp` en `shared/endotrainer_data.json`).
- Calibrar: `j` (web: **Calibrar pinza**): cierra ambas → j, abre ambas → j. Ratón/dedo: `g` / **Pinza dedo**.
- Métricas: agarres por mano, tiempo cerrada, «pinza sobre estructura crítica» (evento distinto de la alerta de proximidad). Umbrales aproximados.

## Tejido 2D en el modo 6 (v0.6)
![tejido](docs/preview_tissue.png)
- Malla elástica 2D (PBD, ≤600 nodos, `tissue` en el JSON) sobre la grasa. Idéntica en Python y web (prueba de paridad 1e-9).
- **Pinza CERRADA sobre grasa = agarre + tracción** (la grasa y los ganglios siguen a la punta; aristas estiradas en amarillo→rojo; aviso a partir de 0.17).
- **Abrir = soltar**: el tejido vuelve a su sitio (muelle a reposo con amortiguación).
- **Tracción > 0.25** (unidades normalizadas, aprox.) = **desgarro**: se arranca ese paquete de grasa, mancha de **sangrado menor**, banner y evento en el informe (`diseccion.tejido.eventos_desgarro`, indica si fue junto a un vaso).
- **Despejar (limpiar grasa) = punta ABIERTA** (`dissection.require_jaw = "open"`). Si tu instrumento lleva una sola marca (siempre se ve "CERRADA"), pon `"any"`.
- Vasos y nervios no se mueven; los ganglios se mueven con su paquete de grasa. Simulación didáctica, no biomecánica real.
- Coste medido (headless): simulación 0.5 ms/frame en web y ~0.8 ms en Python; deformación de la grasa ~4 ms en web (solo en la zona deformada, a media resolución).

## Hilo de sutura en el modo 1 (v0.7)
![sutura](docs/preview_suture.png)

**Colocacion:** hilo trenzado/monofilamento **violeta** (por defecto; mejor contraste sobre el pad rojizo) o **naranja** (tecla `o` / boton *Hilo*). Grosor ≥ 2-0/3-0 visible: en camara, al menos ~3 px de ancho. Evita que la pinza o la aguja del mismo color entren en el campo.

**Calibracion:** tecla `v` (o boton *Calibrar hilo*) y clic/toque sobre el hilo; el rango HSV se guarda (web: navegador).

**Como cuenta:** cada punto de aguja planificado se *arma* cuando el hilo no esta en el punto (≥3 fotogramas) y se marca *hecho* cuando aparece hilo (≥6 px a < 0.035) durante 3 fotogramas; el paso avanza solo. Se mide: centrado (desviacion del cruce), espaciado con el punto anterior (OK si ±35 % del plan, CV global) y **tension visual** = flecha del hilo entre dos cruces (p95 de la distancia a la cuerda / longitud, recorriendo el hilo para ignorar la cola): *tensa* < 0.06, *adecuada* < 0.20, *floja*.

**Limites (aproximado):** es una estimacion 2D de la flecha visible, no una fuerza; la flecha medida sobre la imagen tiene ruido (grosor del hilo, oclusion por instrumentos — se toleran huecos cortos). Iluminacion y fondos violetas pueden dar falsos positivos.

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
| e | Guardar explicitamente resumen con imagen (JSON + PNG en `sessions/`); al salir solo JSON por defecto |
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
`python -m unittest discover -s tests -t . -v` (incluye paridad web: build no obsoleto, mismos modos/estructuras, y geometria/hit-tests/alertas/diseccion JS = Python sobre los mismos puntos; necesita `node`, si no se omite. Tests JS solos: `node --test tests/js/*.test.js` (en Node 24 `node --test tests/js` falla). Capturas web headless: `node tools/web_screens.js out/web` con `playwright-core` y Chrome. hit-test = dibujo bajo cualquier bisel, escala y resolucion; alertas y enfriamiento; mascara de diseccion; tracking de dos manos; original intacto).
`python main.py --test --render-all out/` genera todos los modos y demos (alerta, choque, bisel, diseccion, resumen de sesion).

## Estructura
- `endotrainer/core/` camara, HUD, dibujo, loop principal
- `endotrainer/overlays/` un modulo por modo
- `endotrainer/core/geometry.py`, `anatomy.py`, `alerts.py`, `session.py` transformacion unica, estructuras, alertas, sesiones
- `endotrainer/tracking/` tracker HSV de dos manos
- `shared/endotrainer_data.json` contenido compartido Python/web
- `web/src/` fuentes web (core.js logica pura, app.js, style.css, template.html) → `web/index.html` con `tools/build_web.py`
- `FEATURES.md` matriz de funciones Python vs web
- `tests/` pruebas headless (Python y `tests/js/`)
- `docs/` vistas previas, demos y referencia
- `endotrainer/models3d/`, `endotrainer/assets/` placeholders

## Roadmap
1. Tracking de instrumentos: calibrar HSV, multiples pinzas, luego modelo ML (keypoints de punta).
2. Modelos 3D: calibracion de camara + marcadores ArUco + proyeccion de anatomia.
3. Assets precisos: zonas en JSON/PNG revisadas por cirujanos, en lugar de coordenadas fijas.
4. Metricas para residentes: tiempo, longitud de trayectoria, entradas a zonas de peligro, precision de puntos de sutura, puntuacion y registro de sesiones.

## Codigo de colores (todos los modos)
Verde = trayectoria / zona segura · Amarillo = objetivos (puntos, estaciones, margen) · Rojo = peligro / estructura critica · Azul = referencia (plataforma, campo) · Magenta = paso actual · Gris = completado. Editable en `shared/endotrainer_data.json` (`colors_rgb`, en RGB; afecta a Python y web) o por maquina en `config.yaml`.

## Privacidad, captura vigente y herramientas
- En el modo 2D, incluido el fallback desde 3D, salir guarda solo metricas/JSON. `session.save_image_on_exit: true` en `config.yaml` autoriza explicitamente un PNG automatico; por defecto es `false`. Las teclas `e` (sesion con imagen) y `s` (captura) son acciones manuales. La web conserva su descarga manual JSON + PNG.
- Sesiones y capturas en vivo Python nuevas: archivos privados (0600 en POSIX) y directorios de salida nuevos 0700. En Windows se heredan ACL: usar una carpeta privada por usuario. No se modifican recursivamente directorios existentes ni se borran resultados anteriores.
- La camara Python expone `fresh` y `frame_state` (`vigente`, `congelada`, `sin_imagen`, `sintetica`). Sin fotograma nuevo, el 2D/3D pausa actualizaciones de simulacion/puntuacion y muestra el estado; el tiempo de la pausa no se añade al reanudar. `--test` es simulacion sintetica deliberada y sigue puntuando. No detecta una camara que devuelva con exito una imagen repetida.
- **Grabación de sesión (1.3.27, OFF por defecto):** `session.record_video: true` graba el video crudo de la cámara (AVI MJPG, sin audio) y un JSONL por frame con datos técnicos (índice y tiempo de captura, blobs, apertura, estado de la pinza con `held`, ArUco, ms por etapa y eventos) en `sessions/video/` con nombres solo de fecha y hora; `session.record_overlay: true` añade la pantalla a 640 px. HUD `● REC`. El hilo de captura solo encola en una cola acotada (si se llena se descartan frames y se cuentan); un hilo propio escribe. Archivos 0600 y carpetas 0700 con `endotrainer/core/storage.py`: antes de grabar se revisan `sessions/` y `sessions/video/` con `lstat` (no symlink, del usuario, sin escritura de grupo/otros; si falla no se graba y se registra el motivo); cada sesión se graba en una subcarpeta privada `sessions/video/.rec_XXXX` (`tempfile.mkdtemp`, 0700), el AVI se crea vacío y exclusivo con `private_open` y luego lo abre `cv2.VideoWriter`; al cerrar se comprueba que es el mismo archivo (dispositivo e inodo) y 0600 —si no, se descarta— y se mueve a `sessions/video/` sin pisar nunca un archivo existente (`os.link` + `os.unlink` en POSIX, `os.rename` en Windows; si el nombre ya existe, sufijo `_1`, `_2`…). Si el programa se cae, lo grabado queda en `.rec_XXXX` (se borra a los 14 días). **Windows:** no hay permisos POSIX ni uid; siguen el rechazo de symlinks/junctions, la creación exclusiva y la comprobación de identidad, y la protección la da la ACL de la carpeta: deja `sessions/` dentro de tu perfil (`C:\Users\<usuario>\...`). **`sessions_dir` no puede ser un enlace simbólico:** si `sessions/` es un symlink la grabación se niega (sin crear nada en su destino); pon en `config.yaml` `sessions_dir:` con la ruta real de la carpeta. Si el hilo de escritura se atasca al cerrar, esa vez no se hace la poda de retención y su carpeta `.rec_XXXX` la borra la limpieza por edad. Cola con tope de 64 frames y ~380 MiB (`queue_max_mb`). Retención: 5 GB en total o 14 días, primero las más viejas; nunca se borra la sesión recién grabada. **Modo con login:** la grabación se niega (y se detiene si se activa a mitad de sesión) si `ENDOTRAINER_SECURE_MODE` tiene cualquier valor distinto de vacío, `0` o `false`, o si el lanzador llama a `endotrainer.core.recorder.set_secure_mode(True)`, hasta cifrar resultados. Apunta la cámara solo a la caja. `python tools/replay_video.py sessions/video/AAAAMMDD_HHMMSS.avi [--jaw-robust] [--baseline m.json] [--out m.json]` pasa el video por el tracker real y saca las métricas para detectar regresiones.
- Herramientas `tools/web_3d.js` y `tools/web_screens.js`: Chromium mantiene sandbox por defecto. Solo en CI aislado que realmente lo requiera, `ENDOTRAINER_CHROMIUM_NO_SANDBOX=1` lo desactiva; `ENDOTRAINER_ALLOW_UNSAFE_SWIFTSHADER=1` habilita por separado el fallback SwiftShader inseguro. No usar esas excepciones con contenido no confiable ni credenciales.
- Dependencias: el instalador Windows reinstala desde `requirements-3d.txt`, sin una segunda instalacion de OpenCV desde un rango independiente. Aun no hay lock multiplataforma verificado: ver `docs/DEPENDENCIAS.md`. No se impone CSP en este parche porque el bundle usa scripts y estilos inline; falta generar y mantener hashes compatibles antes de exigirla.

## Contenido clinico a revisar
La anatomia es **esquematica y aproximada** (posiciones, trayectos y grosores elegidos para la practica en box-trainer, no anatomia real ni a escala). Revisar (1.3.0): estaciones JES y JSCCR, variabilidad de la cólica derecha, holgura tráquea/recurrente, trayecto del conducto torácico, nivel de ligadura de la VMI, nervios hipogástricos. Revisar: relaciones de ureter / vasos iliacos / nervio obturador en el modo pelvico y el 6; posiciones de AP, bronquio, recurrente y frenico en VATS; arco no-go de pared anterior en TAMIS; textos de los pasos.

## Changelog
### 1.3.46 (calentamiento tipo FLS con las pinzas reales, progresión adaptativa, juego y panel de habilidades; sin sensores)
- **Calentamiento (drills) en 3D/AR.** Grupo nuevo arriba del menú gráfico, con teclas **R–V**:
  - **R** Puntería: tocar objetivos en orden. Desde residente, cada objetivo pide una mano (cian = izquierda, verde = derecha) y hay distractores rojos.
  - **S** Agarre y colocación: cerrar la pinza sobre la ficha (de ABIERTA a CERRADA) y abrirla sobre la diana.
  - **T** Transferencia bimanual: tomar con la izquierda, pasar a la derecha en el aire y dejar en la zona verde.
  - **U** Clips: cerrar la pinza sobre el vaso dentro de cada zona amarilla y mantenerla (0,4–0,6 s); abrir entre clips.
  - **V** Corte de forma: recorrer el círculo con la pinza cerrada o con energía (espacio) sin salirse de la banda.
  - También desde la línea de comandos:
    - `python main3d.py --proc drill_agarre`, o `run3d_windows.bat drill_agarre`;
    - `--dificultad residente` fuerza la dificultad; esa sesión no cuenta para subir o bajar;
    - `--demo DIR --proc drill_corte` hace una demostración con capturas.
- **Fuera, con motivo:**
  - Endoloop: necesita física de lazo.
  - Gancho bajo tensión: ya está con física real en apendicectomía, colecistectomía y pelvis.
  - Nudo intracorpóreo: el seguimiento no ve el hilo; se practica en Anastomosis con k/K.
- **Medido en cada drill:**
  - tiempo, que arranca al ver la primera pinza;
  - errores por tipo;
  - recorrido 3D de cada punta (economía de movimiento);
  - precisión media.
- **Puntuación orientativa** estilo FLS. APROXIMADO: no está validada contra FLS ni es una métrica clínica.
- **Estrellas:** 1★ completado, 2★ ≥ 60, 3★ ≥ 85 sin errores.
- **Progresión adaptativa por alumno y drill:** estudiante → residente → cirujano.
  - Sube con 2 sesiones seguidas de ≥ 2★ y baja con 3 sin estrellas.
  - El orden de los drills se recomienda; no se bloquea.
- **Juego:** récord personal, racha de días, reto del día, medallas y rango.
- **Datos:** `sessions/entrenamiento.csv`. Usa el mismo formato y el mismo guard anti-inyección que `progreso.csv`, que no cambia.
- **Mi progreso (P):** pestañas **1** Procedimientos · **2** Habilidades (curvas por habilidad) · **3** Instructor (comparativa de alumnos). **Tab** cambia de pestaña.
- **Rendimiento:** el drill no ejecuta física; la lógica cuesta ≈ 0,05 ms por frame y la malla es como mucho `baja`. Los procedimientos no cambian.

### 1.3.45 (revisión anatómica del contexto de la colecistectomía, de Anat; puntaje del contacto revisado; orientación de todos los procedimientos (revisión de Anat), pinzas fantasma, cronómetro y HUD compacto tras la prueba en la LOQ)
Revisión de Anat (`hallazgos_ctx1344.md`), aprobada completa por Oswaldo el 22 nov 2026. El contexto sigue **APAGADO por defecto**. Escala 1:1 (metros = mm reales). Posiciones y pesos APROXIMADOS (docentes, no validados clínicamente).
- **Cambio con el contexto APAGADO (aprobado por Oswaldo):** el duodeno crítico del núcleo («Duodeno (no-go térmico)», `shared/endotrainer_data.json`) se recorta a x 0,032–0,059 con r 6 mm. Ese tramo sobrante (x 0,06–0,0995) era un D1 que no existe. **No se sube a 9,5 mm:** chocaría con el colédoco y rompería la tríada portal y la regla de corona. **Por eso cambia la imagen de la colecistectomía con el contexto apagado y se actualiza el golden** (`tests/test_render_d_off.py`, `GOLDEN_1329["colecistectomia"]` = `aeca1ed1…`). Con el duodeno de 1.3.44 la imagen da exactamente el hash anterior, así que el cambio se debe solo a este recorte. Pelvis no cambia. Los 35 tests de `test_colecistectomia` pasan.
- **Duodeno de contexto:** píloro estrecho (anillo de r 7,5 mm) en (−0,004, 0,0805). D1 de ≈ 6 cm hasta la flexura superior en (0,059, 0,070), unos 3 cm lateral al colédoco. D2 baja por x 0,062–0,065 hasta y 0,106 (r 6 → 9,5 mm; antes x 0,118, 4,5 cm demasiado lateral). El colédoco pasa por detrás (holgura 1,4 mm). Antro de r 12 → 22 mm hacia la curvatura mayor. Duodeno de 25–30 cm, solo D1 intraperitoneal: StatPearls, PMID 29494012. El largo de D1 es APROXIMADO.
- **Hígado:** S4b/S5 ajustado (c (0,071, −0,040, 0), r (0,079, 0,044, 0,034)). Termina en la fisura umbilical y su borde libre toca la placa cística (holgura 0,2 mm), así la vesícula sale del hígado (fosa entre S4 y S5: StatPearls, PMID 29083749). **Proceso caudado/S6 nuevo** bajo el surco de Rouvière, que antes flotaba a ≥ 4 cm del hígado (Péré 2020, PMID 32681224; R4U de TG18, PMID 29095575).
- **Colon:** flexura hepática en (0,150, 0,092), fuera del lóbulo derecho (antes estaba 11–16 mm dentro), caudal y lateral al fondo (Polychronidis 2005, PMID 15938598: lesión térmica de la flexura en la colecistectomía).
- **Ligamento redondo corregido** («borde libre del falciforme»). Sale de la fisura umbilical hacia la pared anterior y el ombligo, sin cruzar el triángulo. **Ligamento falciforme nuevo** con una primitiva nueva `lamina` (rectángulo barrido por una esfera, SDF exacto): error malla/SDF ≈ 0 mm (prueba ≤ 1,5 mm). Con un elipsoide aplanado el error era de 3–9 mm.
- **Epiplón mayor** sobre el transverso (z0 0,030, y 0,124–0,158; antes una tira de 16 mm escondida bajo el colon). **Epiplón menor (pars flaccida)** opcional, incluido. **Fondo vesicular** hasta r 10,5 mm (vesícula de 7–10 × 4 cm, PMID 29083749). **VCI** oculta, posterior y algo lateral a la porta.
- APROXIMADO, sin cita: el largo de D1, el ancho de S4b, el trayecto extrahepático del redondo, los epiplones y la posición de la VCI.
- **Puntaje del contacto con el contexto** (`shared/sim3d_contexto.json`):
  - Mecánica / energía por clase: hígado/cápsula −3 / −5 (antes −4 / −5); ligamento −1 / −2 (antes −2 / −3); epiplón 0 / −3 (antes −2 / −3; apartarlo es legítimo); pared −2 / −3; hueca −6 / −12.
  - **Energía sobre víscera hueca: −12 UNA vez por episodio** (antes cada 1 s: una quemadura de 3 s costaba −36). El episodio termina cuando la punta pasa ≥ 1,5 s (`cooldown_s`) fuera de la zona térmica del órgano. Interruptor `energia_hueca_por_episodio`. Las demás clases siguen con máx. 1/s por mano.
- **Energía junto al duodeno crítico: −12** (antes −6), con un peso por tipo de crítica (`energia_cerca_critica_pesos: {"intestino": 12}`, solo en colecistectomía). Corrige la incoherencia de que quemar a 2–3 mm del duodeno crítico costara menos que quemar a unos cm, sobre D1/D2 de contexto. **Esto también cambia el puntaje con el contexto apagado.** El informe 3D de colecistectomía trae `energia_cerca_critica_por_tipo`. Los informes antiguos, sin ese desglose, puntúan como antes (6).
- Literatura de gravedad: lesión intestinal laparoscópica, mortalidad del 3,6 % y coagulador en el 25,6 % (van der Voort 2004, PMID 15376204). Lesión electroquirúrgica inadvertida que aparece a los 3–7 días (Nduka 1994, PMID 8044385). Mecanismo mecánico frente a electrotérmico (Wu 2000, PMID 10737583). El 88 % del sangrado incontrolable sale del lecho vesicular (Ball 2006, PMID 16966035; Rajeeth 2023, PMID 37856971). Colédoco Ø ≈ 5 mm, escala 1:1 (Chau 2024, PMID 38718450).
- **Parte B: resultados reales de Oswaldo en la LOQ (v1.3.44-prueba, 22 nov 2026):**
  - **Bug de orientación (corregido).** Con la hoja canónica (ID 0 arriba a la izquierda), la colecistectomía salía al revés: hígado abajo, duodeno y colon arriba. Solo se veía bien con la hoja girada 180°, y entonces aparecía el aviso de hoja girada.
    - **Causa:** `sheet_object_points` pone el ID 0 en (−W/2, +H/2), así que la +y del mundo queda arriba en la imagen. Los datos de la colecistectomía usan y = craneal → caudal vistos desde el ombligo, así que lo caudal quedaba arriba.
    - Con la misma pose, se invertían tanto el campo deformable como el contexto. El aviso de hoja girada era correcto respecto a la hoja, pero obligaba a girarla para ver bien.
    - **Arreglo:** `hoja_giro_deg` por procedimiento (0 o 180; otro valor da error). Para la colecistectomía es 180: el campo y el contexto se giran media vuelta respecto a la hoja (`ar.girar_campo`; el registrador, la imagen sintética y el aviso usan el mismo giro).
    - Ahora, con la hoja canónica, el hígado queda arriba y no hay aviso. Con la hoja girada aparece el aviso, que sigue teniendo sentido.
    - La óptica virtual de la colecistectomía (`sim3d_gpu.procedures.colecistectomia.virtual_scope`) pasa a ser umbilical, para que la vista sin hoja coincida con la de la hoja canónica. Con el contexto apagado y encendido se usa el mismo trocar.
    - **Golden de colecistectomía actualizado otra vez** (`498117080c5f…`): cambió la óptica virtual. Pelvis no cambia.
    - Los demás modos no se tocan (giro 0). Hemicolectomía derecha, apendicectomía y gastrectomía/Ivor abdominal probablemente también necesitan 180°. Hemicolectomía izquierda y RAB tienen un problema de quiralidad en x que un giro no resuelve. Queda pendiente de decisión.
    - Test: `tests/test_v1_3_45.py::Orientacion`, que usa el registrador ArUco real y la hoja canónica para verificar que el hígado queda por encima de D2 y de la flexura.
  - **Pinzas fantasma (corregido).** Oswaldo no usó pinzas en ninguna de las dos pruebas, así que todo estado de pinza era falso. Con el contexto encendido hubo 87 agarres en la mano izquierda, 175 cambios de estado y 1383 frames de «fusión».
    - **Causa:** un objeto turquesa fijo de la caja entra por el borde superior de la imagen y cae dentro del rango HSV cian de la mano izquierda. La detección se hace sobre la imagen cruda de la cámara: no es realimentación del render ni del contexto.
    - Sus fragmentos alternaban entre 1 y 2 blobs (ABIERTA/CERRADA), lo que generaba agarres, desgarros y puntos perdidos falsos.
    - **Arreglo:** se descartan los blobs que tocan el borde de la imagen (`tracking.jaw_border_px`, 2 px por defecto; 0 vuelve al comportamiento de 1.3.44) y sus fragmentos cercanos (`jaw_border_margin_frac`).
    - Se muestra el aviso «objeto del color de la pinza en el borde». El informe trae `descartado_borde` y `frames_blob_en_borde_descartado`.
    - Test: `SinPinzas`, una escena sin pinzas con el contexto encendido durante 90 frames: sin agarres, daño ni puntaje perdido, y con detección del 0 %.
  - **Cronómetro de sesión:** se muestra en mm:ss (h:mm:ss a partir de una hora) en el HUD compacto y completo, y en la tarjeta de resumen como «tiempo 02:13 (133.6 s)».
    - Usa el mismo reloj que `duracion_s` (`tissue.t`, redondeado a 0,1 s) y cambia una vez por segundo.
    - El HUD muestra además la puntuación orientativa en vivo (la misma de la tarjeta, recalculada una vez por segundo).
  - **HUD lento con la ventana GLFW (corregido).** En la LOQ, `hud.medio` era de 17,5 ms, frente a 3,7 ms en `perf_bench`, porque `perf_bench` mide la salida OpenCV.
    - **Causa:** con `--display glfw`, en cada frame el HUD se dibujaba dos veces sobre lienzos de pantalla completa (`overlay_layer`). Después se comparaba la capa RGBA entera con la anterior y se subía la textura. El panel `g` cambiaba en cada frame (medias móviles), así que la capa nunca se reutilizaba.
    - **Arreglo:** la capa se rehace solo cuando cambia su contenido. La clave incluye las líneas, el banner, el nivel de alerta, el paso, el panel `g` y el tamaño. El texto del panel `g` se refresca una vez por segundo.
    - Medido en la caja (1280×720, panel `g` abierto, CPU): HUD de la salida GPU de 7,6 → 0,7–0,8 ms de media; OpenCV de 2,6 → 1,9 ms. `tools/captura_hud.py` guarda `hud_*.json` y las capturas.
    - **Falta medirlo en la LOQ.**
  - **HUD compacto por defecto** (Oswaldo: tapaba demasiado). Las funciones son las mismas:
    - Bloque compacto con nivel, procedimiento, paso, cronómetro, puntaje y alertas críticas, más la fase.
    - Todas las barras (CVS, grasa, referencias, pedículos…) como chips pequeños en una sola fila envuelta.
    - Avisos y peligros siempre visibles; las pinzas en una línea, más «h = detalle».
    - La tecla `h` muestra el detalle completo, como antes, con la lista de teclas. `d` y la calibración de mordazas también muestran el HUD completo.
    - Letra escalada a la resolución: 13 px en el compacto y 15 px en el completo a 720p (antes 16). La línea inferior del paso se mantiene.
    - Panel `g` más compacto: letra escalada y ancho ajustado al texto.
    - A 1280×720, el panel pasa de ≈ 19 % a ≈ 8 % de la pantalla.
    - Capturas antes/después en `hud_antes_*.png` y `hud_despues_*.png`.
- **Parte C: revisión de orientación de Anat (`orientacion_1345.md`), aprobada por Oswaldo el 22 nov 2026.** Se revisaron todos los procedimientos con la hoja canónica (ID 0 arriba a la izquierda):
  - La hoja no cambia la quiralidad, así que un giro (0/90/180/270) solo corrige datos fieles a la anatomía (det +1).
  - Los datos que eran la imagen especular de la anatomía (det −1) necesitan un espejo **en los datos**, nunca en la imagen: reflejar la imagen reflejaría también la pinza real del alumno.
  - `hoja_giro_deg` admite ahora 0, 90, 180 y 270 (rotación exacta del campo respecto a la hoja: registrador, imagen sintética, aviso de hoja girada y contorno de la hoja imprimible).
  - **Colecistectomía:** 180 (ya estaba).
  - **Hemicolectomía derecha, gastrectomía distal e Ivor abdominal:** 180, cada una con su óptica virtual umbilical: la global girada 180° alrededor del centro del campo, con trocares de trabajo caudales.
  - **Apendicectomía:** 0, sin cambios (la óptica mira a la FID: pelvis arriba, ciego a la derecha).
  - **Hemicolectomía izquierda, RAB y VATS izquierda:** espejo x → W − x en los datos, giro 0.
  - **Ivor torácica:** espejo y → H − y en los datos, giro 0.
  - Los espejos se aplican a todos los datos con coordenadas de esos modos: `structures.pts`, `nodes.c` y la caja `mobilization` (min/max reordenados). También a la superficie procedural de la grasa (`espejo_datos` en `scene.fat_top`), para que los ganglios queden a la misma profundidad bajo la grasa.
    - Los `_mapa` describen los ejes nuevos. Script de registro: `tools/orientacion_1345_datos.py`.
  - **Pelvis:** giro 90 con su óptica virtual (la global girada 90°). Lo caudal queda arriba y la pared lateral a la derecha. El campo de 100 mm cabe en el alto de la hoja sin pisar los marcadores.
  - **TAMIS** y los 8 modos de anastomosis/banco, sin cambios. El `_mapa` de TAMIS declara ahora que x va de derecha a izquierda del paciente en litotomía; en prono/navaja cambia el lado (PMID 36244050).
  - Posiciones de trocares, cirujano y monitor por procedimiento: **APROXIMADO** (práctica clínica habitual, sin guía abierta que la respalde).
  - **Web congelada:** los modos 2D (`modes[]`, `_mapa_2d`) no se tocan. La vista 2D de hemicolectomía izquierda, RAB, VATS e Ivor torácica queda especular respecto a la 3D (ruptura de paridad 2D/3D aceptada). Ningún test compara la geometría 2D con la 3D; el test de la web ya excluía `sim3d_gpu`, así que no hubo que excluir modos.
  - **Goldens:** la pelvis cambia (`f9310e05…` → `46ae805d…`) solo por su óptica nueva: con la óptica global de 1.3.44 da exactamente el hash anterior. La colecistectomía no cambia.
  - Pruebas que fijaban la convención anterior, actualizadas:
    - RAB: el uréter es lateral, ahora a x menor.
    - VATS: frénico a x menor que el vago.
    - Oclusión de la pinza: el vástago de la prueba se refleja con el modo.
    - Sangrado: se fija la óptica de 1.3.44 para la prueba de color.
  - Test nuevo `OrientacionTodos`, integrado de `test_orientacion_propuesta.py`: 10/10 procedimientos con las relaciones de pantalla y la quiralidad (det +1), más la óptica virtual coherente con la hoja y la pelvis con giro 90 vía el registrador ArUco real.
  - **Propuesta, NO aplicada:** que la tecla `m` (espejo de la pelvis para practicar el lado contralateral) refleje los datos en vez de la imagen. Hoy refleja la imagen compuesta, incluida la cámara real, y la pinza del alumno se mueve al revés de su mano (Gill 2011, PMID 21638184; Miura 2019, PMID 31182748). Pendiente de decisión.
- **Web congelada:** `web/index.html` no se regenera. `tests/test_web.py` ahora ignora, además de `version`, la sección `sim3d_gpu` del JSON compartido: es solo de escritorio y ni `web/` ni `tools/build_web.py` la usan.

### 1.3.44 (contexto anatómico de la colecistectomía, APAGADO por defecto; arreglo de cámara a 2 FPS)
Plan: `plan_cavidad_colecisto.md` rev. 2, aprobado por Oswaldo el 22 nov 2026 (pesos, umbrales y halo incluidos). **Con el contexto apagado (defecto) la imagen y el puntaje son idénticos a la 1.3.43** (golden de render intacto; ni un objeto GL nuevo).
- **Contexto anatómico 3D (`--contexto on`, o `contexto: on` en `config.yaml`; solo colecistectomía):** hígado (cara inferior S4b/S5 y borde libre, lóbulo derecho lateral, lóbulo izquierdo), ligamento redondo, fondo vesicular sobre el hígado (pieza), duodeno D1-D2, antro/píloro, colon transverso con flexura hepática y haustras, epiplón mayor y peritoneo parietal posterior. Se generan con primitivas analíticas (elipsoides, cápsulas, placas) en `shared/sim3d_contexto.json` (archivo aparte: el JSON compartido con la web congelada no cambia); de las mismas primitivas salen la malla visible y el SDF de contacto, así que lo que se ve y lo que se detecta coinciden (error malla↔SDF ≤ 1,5 mm, test). Malla por preset (≈5 k triángulos en test, ≈14 k en baja, ≈64 k en ultra). La vena cava queda definida pero no visible; el diafragma no entra (no cabe en la caja ni se ve).
- **Contacto que puntúa:** por punta y paso, SDF vectorizado (sin triángulos). Contacto suave (≥ 1 mm durante 0,15 s): evento sin puntos. **Lesión mecánica** (hueca ≥ 3 mm, sólido/ligamento ≥ 4 mm, grasa/pared ≥ 6 mm): −6 hueca, −4 sólido, −2 ligamento/grasa/pared. **Energía sobre un órgano** (dentro o a < 3 mm de su superficie): −12 hueca, −5 sólido, −3 resto, como máximo 1/s por mano. Un episodio por mano y órgano (sale al quedar fuera; 1,5 s de cooldown), radio de punta 1,2 mm. **Precedencia:** si en ese instante hay invasión crítica (nivel 2) o energía cerca de una crítica, el evento de contexto se registra como suprimido y no puntúa. **Zona de exclusión:** la huella del campo hasta la grasa + 3 mm (ahí mandan las reglas de siempre). Pesos y umbrales APROXIMADOS (docentes, no validados). Con el contexto, el resumen añade la línea «Contexto: …», el JSON de sesión trae `contexto` (escena) y `diseccion_3d.contexto` (contactos, lesiones, energía por órgano y clase, suprimidos, ms), y la fila va a **`sessions/progreso_contexto.csv`** (el puntaje no es comparable con el de siempre; `progreso.csv` no cambia de columnas).
- **Aspecto realista (solo con el contexto):** shader propio de los órganos (hígado con Glisson húmeda de dos lóbulos especulares y lobulillos en alta/ultra; serosa con red de vasos subserosos de un atlas procedural 512²; colon con tenias; epiplón lobulillar con translucidez falsa; peritoneo brillante), atenuación por distancia para esconder los bordes y hundimiento visual (≤ 4 mm) del hígado bajo la punta. Las estructuras del campo pasan a colores realistas (vía biliar canela-verdosa, arterias blanco-rosadas, porta violácea, vesícula verde grisácea) y las pinzas a vástago negro con mordazas de acero (la de energía sigue dorada). Todo generado con código, sin imágenes externas ni assets CC-BY-SA. Sin respiración.
- **Halo de críticas:** como las críticas ya no se distinguen por color, la crítica en alerta se ilumina (amarillo en nivel 1, rojo en nivel 2, pulsante, visible a través de la grasa) solo mientras la punta está cerca. `contexto_halo: false` lo apaga.
- **Óptica virtual propia:** con el contexto, la óptica virtual entra por caudal (umbilical, dentro de la huella de la caja) mirando a craneal; los trocares de trabajo siguen craneales. Test de oclusión: desde esta óptica y desde la global (con avance 0-6 cm) ningún órgano de contexto tapa el triángulo de Calot.
- **Caja Medclimber T3306:** medidas del fabricante **32 × 26 × 37 cm EXTERIORES** (armada; plegada 32 × 26 × 5 cm; ficha de Amazon MX, imagen «Diseño plegable»). No hay medida interior publicada: la huella útil = exterior − 2 × `pared_cm` (0,5 cm, **PROVISIONAL**, configurable en `shared/sim3d_contexto.json` → `caja`). Óptica: endoscopio USB 1080p, 30°, Ø 10 mm × 200 mm. Pinzas Ø 5 mm × 330 mm. El contexto cabe en la caja (test y `tools/check_anatomy3d.py colecistectomia`).
- **Medición:** `tools/perf_bench.py --modos colecisto --ab-contexto off,on --repeticiones 3 --gl-timers` (pares intercalados; Δ render/física/frame, fps, `gl_contexto`, `gl_halo` y `contacto_ms`). Pasadas nuevas `contexto` y `halo` en los timers GL (tecla `g`, CSV). `tools/captura_contexto.py` guarda capturas apagado/encendido/halo/hundimiento. **Sin cifras de la LOQ todavía**: hay que correr el A/B allí.
- **Cámara (arreglo de 2 FPS):** tras abrir se comprueba el FOURCC real y los FPS de ~1 s; si se pidió MJPG y quedó otro formato, o los FPS medidos son menos de la mitad de los del driver, se reintenta hasta 3 veces con otras secuencias (params al abrir, FOURCC antes/después del tamaño, ambos, liberar y reabrir). La secuencia que funcionó va al JSON de sesión (`tracking.camara.verificacion_formato`) y, si sigue lenta, aparece un aviso en pantalla. `tools/diag_camara.py` usa la misma lógica (método `simulador`). `camera.verificar_formato: false` vuelve al comportamiento de la 1.3.43.
- **Versión web:** sigue CONGELADA en 1.3.41.
### 1.3.43 (lo seleccionado de la 1.3.42 de Oswaldo; defaults como en 1.3.41; web congelada)
Base: 1.3.41. De la versión modificada por Oswaldo (que se llamó 1.3.42 y no se publicó) solo entra lo recomendado en la revisión; todo lo nuevo queda **apagado por defecto**.
- **Ventana GPU opcional (GLFW + ModernGL):** el render 3D, el postproceso (mismo shader que la ventana OpenCV, espejo hecho en la GPU) y el HUD se dibujan en la GPU y se presentan sin `glReadPixels` + `imshow` por fotograma. El HUD, el panel `g` y el panel de depuración usan las mismas funciones de dibujo de siempre, convertidas en una capa RGBA que se mezcla en la GPU (misma imagen que OpenCV, ±3 niveles).
  - **Cómo activarla:** `pip install glfw` (en Windows: `.venv3d\Scripts\pip install glfw`) y arrancar con `--display glfw` (p. ej. `run3d_windows.bat pelvis --display glfw`) o poner en `config.yaml` `display: {backend: glfw}`. La opción de la línea de comandos manda sobre `config.yaml`. Opcional: `display: {vsync: true}`. **No hay tecla para cambiarla en caliente.**
  - **Por defecto: OpenCV**, como siempre. Sin `glfw` instalado, o si la ventana no se puede crear, vuelve a OpenCV con un aviso en la consola.
  - **Corregido respecto a la 1.3.42:** las capturas se leían de la pantalla después de `swap_buffers`, cuando el contenido es indefinido. Ahora se dibuja en un FBO propio que se copia a la pantalla antes del swap, y la tecla `s`, la grabación con overlay y la tarjeta final leen de ese FBO. REC y avisos van solo a la pantalla, no a la captura, igual que con OpenCV.
  - El postproceso es el mismo que el de OpenCV: no entra el atajo de la 1.3.42 que saltaba la profundidad de campo y cambiaba la imagen.
  - **Ritmo de la física igual que en 1.3.41:** un paso por cada fotograma nuevo de la cámara, no a 60 Hz fijos. Sin fotograma nuevo no se simula ni se redibuja; la ventana sigue atendiendo teclado y ratón.
  - El informe añade `tracking.salida`: `backend`, `fps_pantalla`, `fps_camara` y `fotogramas_gpu`.
- **`Camera.read_latest()`** (lectura sin bloqueo) y **`VisionWorker.poll()` / `try_submit()`:** se usan en el bucle GPU. `tracking.vision_worker` sigue **OFF** por defecto.
- **Cámara:** opciones `camera.auto_exposure`, `camera.exposure`, `camera.auto_wb`, `camera.wb_temperature` y `camera.open_params` (FOURCC, tamaño y fps al abrir; OpenCV ≥ 4.6). Todas **OFF**: sin la clave, el driver queda como siempre (ver `config.yaml.example`).
- **Profundidad (fix ×1,41):**
  - Con una sola cinta visible y sin fusión (modo de mordaza `retenida`, `agotada` o `sin_referencia`), el área ya no se divide entre 2; antes alejaba la punta ×1,41 (+5-8 cm).
  - En ese caso se congela la última profundidad válida. Si no la hay, se usa el área de una cinta.
- **Ports menores:**
  - Vértices de superficie cacheados por topología (agarre y disección).
  - `_ray_lens` vectorizado en el eje del vástago, con el mismo resultado.
  - Informes de sesión 2D con nombre único (sufijo `_1`, `_2`… si coincide el instante).
  - Umbrales de mordaza por mano en `config.yaml`: `grasp.por_mano: {izquierda: [cierre, apertura], derecha: [...]}`. Si están invertidos se ordenan con aviso. Se descartan junto con los globales cuando son de píxeles y está activo `jaw_scale_norm`.
  - Asistente de colores: parche de 7×7 px al hacer clic (antes 13×13), para cintas finas.
- **Colisión CSR (experimental, OFF):** `sim3d_gpu.fisica_perf.colision_csr: on` hace que cada vértice pruebe solo los segmentos de estructuras cercanos a su posición de reposo. Si el vértice sale de esa zona, se prueban todos. Da posiciones idénticas bit a bit a la fuerza bruta (test incluido). Queda apagado hasta la revisión de EndoPhys.
- **No entra de la 1.3.42:**
  - defaults encendidos ni los tests reescritos;
  - física a 60 Hz;
  - cambios de color (`strong_merge_ratio`, `pre_blur 0`, saltar la búsqueda completa);
  - la ventana angular local del vástago;
  - `save_grasp_calibration` con `safe_dump` (perdía los comentarios);
  - el rastreo sin cintas ni YOLO.
- **Versión web CONGELADA** (decisión de Oswaldo): no se regenera ni se borra. `web/index.html` sigue en 1.3.41. Los tests de paridad web que fallan solo por cambios del escritorio se omiten con ese motivo.
### 1.3.41 (notas de EndoSec sobre la migración de config.yaml)
- **Arranques simultáneos:** antes de reescribir, la versión se comprueba con lo que hay en ese momento en el archivo (no con lo leído al arrancar). Si otro arranque ya lo migró, no se hace otra copia ni se rota nada (aviso «lo migró otro arranque»); si cambió a otra versión, no se toca.
- **Copias:** además de las 3 más nuevas se conserva siempre la más antigua (la de antes de la migración).
- **Ctrl+C justo después de reemplazar el archivo:** la copia recién creada ya no se borra (era la única del archivo anterior).
- Defaults sin cambios: `vision_worker`, `normales_kernel`, `jaw_robust` y `jaw_scale_norm` OFF; profundidad ON.
### 1.3.40 (reescritura de config.yaml más segura; revisión de EndoSec y EndoPhys)
- **Orden seguro al migrar `config.yaml` a `config_version: 4`:** se escribe un temporal en la misma carpeta, se sincroniza a disco (`fsync`), se vuelve a leer y se comprueba; solo entonces se crea la copia `config.yaml.bak-AAAAMMDD-HHMMSS` (en modo exclusivo: nunca pisa ni sigue un archivo o enlace que ya exista) y se reemplaza el archivo; en Linux/macOS también se sincroniza la carpeta. Si el reemplazo falla, la copia recién creada se borra; con Ctrl+C o cualquier error nunca queda un `.tmp` suelto.
- **Copias:** si ya hay una copia idéntica al archivo actual se reutiliza (no se crean `-2`, `-3`…); se conservan solo las 3 copias más nuevas (otros archivos de la carpeta no se tocan).
- **Enlace simbólico:** si `config.yaml` es un enlace, no se reescribe (ni el enlace ni su destino); se avisa y las claves quedan OFF en memoria. Edita el archivo de destino a mano.
- **Codificación:** un `config.yaml` con BOM (Bloc de notas de Windows) ahora sí se migra y conserva el BOM. Uno que no es UTF-8 (p. ej. latin-1) se lee igual (como latin-1), las claves quedan OFF en memoria y el archivo no se toca; el aviso pide guardarlo como UTF-8 (antes no arrancaba).
- **Avisos:** si una clave apagada tenía parámetros (p. ej. `jaw_robust: {far_max_mult: 2.0}`), el aviso dice que esos parámetros siguen en la copia `.bak`. Tras migrar, la configuración cargada dice `config_version: 4` (como el disco).
- Defaults sin cambios: `vision_worker`, `normales_kernel`, `jaw_robust` y `jaw_scale_norm` OFF; profundidad ON.
### 1.3.39 (migración a config_version 4 persistida en disco y afinados de la revisión de 1.3.38)
- **Migración a `config_version: 4`, ahora también en el archivo:** al abrir un `config.yaml` de `config_version: 3` que tenga `tracking.jaw_robust`, `tracking.jaw_scale_norm` o `tracking.vision_worker` encendidos (la plantilla 1.3.37 traía `vision_worker: on`), esas claves quedan en OFF (en memoria, como en 1.3.38) **y se reescribe el archivo**: antes de escribir se guarda una copia `config.yaml.bak-AAAAMMDD-HHMMSS` junto al archivo; solo se cambian esas líneas (`false` / `off`) y `config_version: 4` (los comentarios, el orden y los saltos de línea quedan igual); el resultado se vuelve a leer y se comprueba que equivale a la migración en memoria, y si no cuadra no se escribe nada. Un config de versión 3 sin claves encendidas solo sube a `config_version: 4` (también con copia). Así, subir a mano `config_version` ya no enciende nada que estuviera encendido en el archivo viejo.
  - **Cuándo NO se reescribe (solo avisa en consola, con el nombre del archivo y de las claves):** estilo flow (`tracking: {jaw_robust: true}`), clave repetida o con valor en varias líneas, archivo de solo lectura o fallo al escribir, y esquemas anteriores a 3 (esos también migran la profundidad). En esos casos las claves quedan OFF en memoria igualmente, pero el archivo sigue mostrándolas encendidas: edítalas a mano (`false` / `off`) y pon `config_version: 4`; si solo subes `config_version` a 4 se encenderían.
  - Un archivo ya en `config_version: 4` (o sin `config_version`) nunca se toca. Para volver a encender: pon `config_version: 4` y la clave en `true` / `on`.
- **Informe:** `informes_fallidos` (veces que `save_report` falló al reiniciar con `r`, con `j` o al aplicar teclas pendientes; no se borra con `r`) y `tracking.vision_worker.descartados_reset_pendiente` (resultados de visión descartados por `r` pendiente), junto a `descartados_epoca`.
- **Teclas `r`/`j`:** un fallo al guardar el informe (disco lleno, CSV abierto) ya no termina la sesión: se avisa, se cuenta y el reinicio/tecla sigue.
- **Aviso de «vision_lock ocupado»:** el límite de una línea por segundo es ahora por paso (HUD, registro, `c`, `x`, `r`, `j`): el salto de otro paso en el mismo segundo sí aparece.
### 1.3.38 (defaults conservadores, decisión de EndoPhys revisada por Eneri; afinados de la revisión de 1.3.37)
- **Defaults conservadores (todo apagado hasta validarlo con tus informes):** `tracking.vision_worker` (hilo de visión), `sim3d_gpu.fisica_perf.normales_kernel` (normales en Taichi), `tracking.jaw_robust` y `tracking.jaw_scale_norm` (estos dos eran ON en la sesión 3D en vivo desde 1.3.36). La profundidad sigue ON (como en 1.3.36). El código de todo ello sigue ahí.
  - **Cómo volver a encender cada uno** (en `config.yaml`): `tracking: {vision_worker: on}` · `sim3d_gpu: {fisica_perf: {normales_kernel: on}}` · `tracking: {jaw_robust: true}` · `tracking: {jaw_scale_norm: true}` (con scale_norm recalibra las mordazas con la tecla c; umbrales `grasp` en unidades viejas se ignoran).
  - **Migración `config_version: 4`:** un `config.yaml` anterior a 4 que tenga `jaw_robust` o `jaw_scale_norm` en `true` se pasa a `false` al cargarlo (aviso en consola; el archivo no se reescribe). Para dejarlos ON pon `config_version: 4` y la clave en `true`. Si la clave falta, el defecto ahora es OFF. Un `config.yaml` sin esas claves o con `false` no cambia. La plantilla `config.yaml.example` es config_version 4.
- **Reinicio pendiente (EndoPhys):** mientras `r` está pendiente (el candado de visión estaba ocupado) no se puntúa ni se simula con visión anterior al reinicio (se descarta; métrica `vision_reset_pend_drops`). El aviso del HUD dice «tecla r/j pendiente» (no «omitido»), porque la tecla se aplica en el siguiente frame.
- **Seguridad (EndoSec):** las teclas `c` (calibrar mordazas) y `x` (oclusión) toman `vision_lock` con tiempo máximo (ocupado: aviso, se vuelve a pulsar); el aviso de consola «vision_lock ocupado» se limita a una vez por segundo; el cálculo de normales en CPU valida `F` como el kernel (`0 <= F < n`); `clean_alumno` se importa de `textsafe`; un fallo al guardar el informe del intento anterior ya no impide el reinicio con `r` (se avisa).
### 1.3.37 (revisión de 1.3.36, visión en hilo propio y normales en Taichi)
- **Visión en un hilo dedicado (VisionWorker, `tracking.vision_worker: on`):** ArUco, color, collar, agarre y eje del vástago corren en su propio hilo mientras el hilo principal hace física, render y HUD del frame anterior. Con las correcciones de seguridad H1–H4 de EndoSec (JSONL con la instantánea del mismo frame, `vision_lock` con tiempo máximo, cierre completo de `run_live` y vértices validados). Coste: el overlay va +1 frame respecto a la cámara. Medido en la caja sin GPU: 58,5 → 54,6 ms/frame (−7 %); en el PC con CUDA debería solapar más. Para volver a la visión secuencial: `tracking: {vision_worker: off}`. Informe: `tracking.vision_worker` (enviados, devueltos, timeouts, ms, `descartados_epoca`).
- **Normales del tejido en un kernel Taichi (`fisica_perf.normales_kernel: on`):** idénticas bit a bit a las de CPU en x64, dentro de 1e-5 en GPU; si el kernel falla, avisa una vez y vuelve a la CPU. Preset ultra: 2,0 → 0,24 ms por frame. Para apagarlo: `sim3d_gpu: {fisica_perf: {normales_kernel: off}}`. Pendiente de medir en el PC con NVIDIA (`python -m unittest -v tests.test_normales_kernel`).
- **Tecla r sin agarre fantasma (EndoPhys):** cada reinicio sube una época de visión; los trabajos de visión enviados antes de pulsar r se descartan sin tocar tracker ni agarre (métrica `descartados_epoca`). Si el candado de visión tarda más de 0,25 s, r y j no se pierden: quedan pendientes y se aplican en el siguiente frame. r ahora reinicia también estadísticas de oclusión, tiempos del bucle, poses, áreas, profundidad congelada, últimas puntas y el sangrado visual.
- **Revisión de 1.3.36:** `--bench` y `--demo` sin `--proc` ya no fallan (usan pelvis); el contexto OpenGL se libera al terminar bench, demo y cada sesión (`Sim3D.close()`); el sangrado 3D usa el reloj de la sesión (crece y coagula en la escala de la física); en la anastomosis, una mano que pierde el tracking suelta el hilo y la pasada; el pase `oclusion` se mide en `--timers-csv` y `gl_ms`; el menú gráfico lee y reinicia `progreso.csv` en `sessions_dir`; el texto del menú solo repinta su recuadro (antes ~85 copias de 1280×720 por frame); mordazas con eje vertical ya no colapsan; `_line_side` con línea vertical; caché de sombra en la instancia; modo 2D sin doble `warpAffine`; web: el desgarro retira los tetraedros junto a los nodos agarrados, «Contadores 0» reinicia todos los pasos, sin `new Color` por ganglio y frame; el asistente guarda `.primer_uso_ok` junto a `config.yaml`; archivos de las herramientas con `with`.
- **`alta.bat`:** doble clic para abrir el menú con calidad alta (`run3d_windows.bat --preset alta`).

### 1.3.36 (pinza real delante del tejido y calibración de mordazas)
- **Pinza real delante del modelo 3D:** por cada pinza seguida se dibuja un oclusor invisible (vástago más una cápsula un poco más gruesa) en un paso propio; donde ese oclusor está más cerca que la escena virtual se ven los píxeles de la cámara, o sea la pinza real. La pinza virtual de esas manos no se dibuja (su sombra sí). Si la punta entra en el tejido y la profundidad está encendida, el tejido la tapa (hasta 25 mm). Tecla **x** o `oclusion_pinza.enabled` en `config.yaml`. Sin pinza seguida (pose perdida, ratón, guion) el compuesto es el de 1.3.35. Coste: unos 0,2–0,3 ms por frame. El informe incluye `tracking.oclusion_pinza`.
- **Profundidad encendida por defecto:** si tu `config.yaml` la tenía apagada de fábrica (versión 2), al abrir esta versión se enciende sola y te lo avisa en la consola. Para apagarla de verdad hace falta `config_version: 3` y `tracking.depth.enabled: false`. El tamaño por defecto de la marca es 10 mm (`tracking.depth.marker_mm`); si tus cintas miden otro valor, la punta puede quedar un poco flotando.
- **Calibración de mordazas guiada en el HUD (tecla C):** primero cierra por completo las dos pinzas y pulsa C; luego ábrelas por completo y pulsa C. Mientras tanto el HUD muestra cuántas cintas ve de cada pinza; al final te dice si quedó bien o si salió invertida y qué revisar. Se cancela con Retroceso. Si aún no has calibrado, al inicio te lo recuerda. Una calibración invertida se rechaza.
- **`jaw_robust` y `jaw_scale_norm` encendidos por defecto** en la sesión 3D en vivo: una cinta tapada ya no se lee como «cerrada», y la apertura no depende de qué tan cerca esté la pinza de la cámara.

### 1.3.35 (guardia anti-inyección en el nombre del alumno)
- Integrada en master, sobre el rendimiento de 1.3.34, la **guardia anti-inyección de fórmulas** en el nombre del alumno y en `progreso.csv`, con visto bueno de Sec. La simulación no cambia.

### 1.3.34 (rendimiento puro; la simulación, los umbrales y el tracking no cambian)
- **Instrumentos e hilo sin crear buffers de GPU en cada frame:** pinzas, hilo y aguja usan un único juego de buffers y un VAO reservados al arrancar; por frame solo se reescriben los datos. El hilo/aguja se dibuja en una sola llamada. Imagen idéntica byte a byte a 1.3.33.
- **Punto de la superficie bajo la pinza más barato, mismo resultado:** sigue siendo el mapa de alturas 72×72 con pasos de 0,5 mm de 1.3.33 (mismo punto bit a bit: agarre y profundidad no cambian), pero la marcha solo calcula los pasos que pueden tocar el tejido. Experimental y apagado: `sim3d_gpu: {fisica_perf: {ray_mt: on}}` usa la intersección exacta con la malla (da un punto distinto, ~0,25 mm en malla media y hasta ~2 cm en la baja); queda para que EndoPhys lo valore.
- **HUD más barato:** en el 2D el texto se dibuja solo en su región (antes se convertía el frame completo) y los rellenos se mezclan solo en su caja; en el 3D el layout y los píxeles del panel se cachean. El FPS (2D) y los ms del diagnóstico (3D, tecla **d**) se refrescan cada 4 frames. Mismo aspecto y misma información.
- Medido en el box (CPU, OpenGL por software, 1280×720, preset media, mediana de 3 corridas intercaladas): frame ~56,3 → ~54,9 ms en pelvis y ~35,5 → ~35,0 ms en anastomosis; HUD 2D ~5,2 → ~3,9 ms. Con OpenGL por software crear buffers es casi gratis, así que el ahorro de 1.1 casi no se ve aquí: se espera más en tu PC con GPU NVIDIA (cada creación/liberación de VAO/VBO es una llamada al driver; se quitan ~6 VAO + ~30 buffers por frame con 2 pinzas, más los del hilo y la aguja). Mídelo con `perf_bench_windows.bat`.

### 1.3.33 (mejoras de interfaz; la simulación no cambia)
- **HUD más limpio** en el 3D: en entrenamiento ya no aparecen tets, milisegundos ni pose. Para el diagnóstico, tecla **d** (o `hud: {dev: true}` en `config.yaml`).
- **Pasos:** **n** siguiente, **b** anterior (`p` sigue como alias). Al terminar, una **tarjeta de resumen** a pantalla completa: puntuación, APROBADO/REPETIR, consejos, y teclas **N** (siguiente recomendado), **R** (repetir), **Q/Esc** (cerrar).
- **Barras de progreso en vivo** (verde / ámbar / rojo, APROXIMADO): grasa retirada, exposición de cada ganglio, pedículos, movilización, criterios de la CVS y tensión del hilo. En la web, lo equivalente en disección y sutura.
- **Menú gráfico** al abrir `run3d_windows.bat` (o `main3d.py` sin `--proc`): procedimientos por nivel N0–N4, última nota, si cumpliste el umbral, y el **siguiente recomendado** marcado. Las teclas de siempre (1–6, A–N, …) siguen abriendo el modo. Un procedimiento concreto se lanza igual: `run3d_windows.bat colecistectomia`.
- **Tu nombre o iniciales** al empezar (sin cuenta). Queda en `sessions/progreso.csv` (columna `alumno`; un Excel viejo se actualiza solo). En el menú, **P = Mi progreso**: sesiones recientes, tendencia de puntuación/seguridad y la racha de 2 sesiones para subir de nivel, **por alumno**.
- En la **web**, pestañas **Entrenar** y **Ajustes**, y el lienzo se ve bien también en vertical.
- La física, los umbrales de puntuación y el tracking no cambian.

### 1.3.32 (rendimiento de física y HUD, fisica-perf de EndoPhys)
- **Misma simulación que 1.3.31 (por defecto).** Posiciones, imagen, eventos de invasión, niveles de aviso y puntuación idénticos bit a bit en pelvis, colecistectomía y anastomosis. dt de XPBD, `hold_frames`, clamp de 300 ms, histéresis, debounce, `ADAPT_MIN_FRAC` y sombra 0,45 sin cambios. Mecanismo de EndoPhys.
- **Perfil de física por etapa y por kernel:** `tools/perf_bench.py` guarda los tiempos por etapa de cada frame y el desglose solver/lógica del tejido. Con `--perfil-fisica` añade un caso corto por modo con el profiler de kernels de Taichi (sección **KERNELS DE FÍSICA** del txt/json, fuera del veredicto y del A/B). `perf_render_d_windows.bat` ya lo activa: el informe `informes\rendimiento_*` trae ahora ETAPAS POR FRAME y KERNELS.
- **HUD, puntas y distancias más rápidas, salida idéntica (activas por defecto; interruptores en `sim3d_gpu.fisica_perf`):**
  - `hud_panel: on`: las líneas del panel del HUD se mezclan de una vez y solo sobre los píxeles de texto (en el box, HUD de ~4,3 a ~3,9 ms en colecisto).
  - `puntas_args: on`: las puntas del instrumento se suben al solver en una sola llamada por paso, sin leer y reescribir los campos de Taichi (la ganancia esperada es con CUDA).
  - `dist_vec: on`: la distancia de la punta a las estructuras críticas se calcula con todos los segmentos a la vez (lógica del tejido de ~3,1 a ~2,5 ms en colecisto en el box). Si en tu PC aparecieran diferencias de avisos o invasiones, apágalo con `dist_vec: off`.
- **Experimentales, OFF por defecto (pendientes de medir con la GPU NVIDIA):**
  - `kernel_subpaso: off`: XPBD en un solo kernel por subpaso (predict + 8 colores + colisiones). Idéntico bit a bit en CPU; se activará solo si mejora con CUDA.
  - `solape_gpu: off`: la CPU sigue con la lógica y el render mientras la GPU integra y se sincroniza al leer posiciones; la calidad adaptativa mide del lanzamiento al fin de esa espera.
- Configuración: `sim3d_gpu: {fisica_perf: {hud_panel: on, kernel_subpaso: off, puntas_args: on, dist_vec: on, solape_gpu: off}}` (bloque comentado en `config.yaml.example`). A/B: `tools/perf_bench.py --fisica-perf clave=on|off,...`.
- Pruebas: `tests/test_fisica_perf.py` y casos nuevos en `tests/test_perf_bench.py`.

### 1.3.31 (CPU del render más barata y efectos visuales opcionales, opción D fases F0-d, F1, F2, F3a y F4)
- **Imagen idéntica a 1.3.29/1.3.30 (por defecto).** Comprobado bit a bit (render, física y eventos) en pelvis, colecistectomía y anastomosis con todos los efectos nuevos en OFF. Física, dt de XPBD, `hold_frames`, clamp de 300 ms, histéresis, debounce, `ADAPT_MIN_FRAC` y sombra 0,45 sin cambios. Mecanismo de EndoPhys.
- **El costo de `cpu_sombra` no era la sombra (F0-d, activo por defecto):** era la reconstrucción de la superficie del tejido tras cada desgarro (`np.unique` sobre las caras de ~20 k tetraedros, ~50 ms en el box y ~150–200 ms en un Ryzen 5 2500U). Ahora las caras se precalculan una vez al arrancar y cada reconstrucción tarda ~1 ms: `cpu_sombra` baja en el box de 7,2/18,4 ms de media (pelvis/colecisto) a 0,6/0,9 ms, **sin picos** (máximo ~2,5 ms frente a 55–68 ms). Estimado en tu PC: ~2–3 ms de media y picos < 10 ms (pendiente de medir). Mismo resultado exacto. Interruptor de emergencia: `sim3d_gpu.render_d.superficie_rapida: off`.
- **Volteo del frame más rápido (F0-d, activo por defecto):** lectura RGBA a un buffer fijo y volteo/conversión con OpenCV; `cpu_flip` baja de ~4 a ~0,8 ms en el box (estimado 1–3 ms en tu PC frente a 8–12 ms). Mismos bytes. Interruptor: `sim3d_gpu.render_d.lectura_rapida: off`. La espera de la lectura (`cpu_readback`) se queda igual: quitarla añadiría 1 frame de latencia.
- En el box, fps medio/p1: pelvis 13,9/7,1 → 16,6/11,5; colecisto 11,3/7,0 → 15,1/11,7. Sigue sin llegar a 30 fps en tu PC (la física, 36–49 ms, no cambia). La posible regresión de p1 de AUTO en colecisto queda por confirmar con `perf_render_d_windows.bat`.
- **Sangrado visible (F1, OFF por defecto, APROXIMADO, solo visual):** mancha que viaja con el tejido, charco sobre el mapa de alturas y gotas (arterial con pulso), a partir de los desgarros existentes; no cambia física, eventos ni puntuación. Activar: `sim3d_gpu: {render_d: {sangrado: on}}` (o `auto` = on salvo GPU por software; alias `sangre`). En anastomosis se desactiva con aviso.
- **Detalle de normales de la grasa (F2, OFF por defecto):** la grasa procedural se muestrea en la posición de reposo (textura 3D 64³ + *surface gradient*, Mikkelsen 2010): el relieve se pega al tejido al traccionar y cuesta menos que los 7 fbm por fragmento de 1.3.29. Cambia el aspecto de la grasa (falta tu OK visual). Activar: `sim3d_gpu: {render_d: {detalle: on}}` (o `auto`; alias `detalle_normal`).
- **Oclusión ambiental horneada (F3a, OFF por defecto, APROXIMADO):** volumen 3D 64×48×16 calculado al arrancar con las estructuras (oscurece la grasa junto a vasos y conductos) + cápsulas de las pinzas (oscurece alrededor del instrumento y la punta en contacto). Solo luz ambiente/difusa. Activar: `sim3d_gpu: {render_d: {ao: on}}` (o `auto` = on en GPU modesta/normal con preset media o más).
- **Sombra por shadow map (F4, OFF por defecto):** mapa de sombras ortográfico cenital (luz direccional virtual desde arriba), 512² en preset media, 1024² en alta y 2048² en ultra; proyectan estructuras, tejido, instrumentos e hilo/aguja (los instrumentos no la reciben). Contraste ~0,30 tras el post, dentro del rango 0,22–0,42 de Mishra et al. 2004. Modo `sombra_mapa_modo: mapa` (defecto: sustituye el oscurecimiento analítico y mantiene el anillo de aviso ≤ 3 mm y el brillo de contacto) o `ambas` (deja también la analítica). La intensidad analítica 0,45 no cambia y la física tampoco. Activar: `sim3d_gpu: {render_d: {sombra_mapa: on, sombra_mapa_modo: mapa}}` (o `auto` = on en GPU modesta/normal con preset media o más). A/B de rendimiento: `perf_render_d_windows.bat --ab-render-d off,solo:sombra_mapa`. Falta tu OK visual (analítica frente a mapa).
- Los efectos a la vez: `--render-d on` (fuerza todos, también `instr_cache`) o `--render-d auto` (según la GPU); `--render-d off` gana sobre todo. Ver el bloque comentado en `config.yaml.example`. Con `--gl-timers` el panel **g** y el CSV muestran las etapas nuevas (`cpu_sangrado`, `cpu_ao`, `gl_gotas`, `gl_sombra_mapa`).
- Pruebas: `tests/test_render_d_f0d.py`, `tests/test_render_d_sangrado.py`, `tests/test_render_d_detalle.py`, `tests/test_render_d_ao.py`, `tests/test_render_d_sombra_mapa.py`.

### 1.3.30 (diagnóstico de render y sombra más barata, opción D fases F0–F0-c)
- **Imagen idéntica a 1.3.29 (por defecto).** Comprobado byte a byte (render y física) en pelvis, colecistectomía y anastomosis con hilo y aguja; los shaders no cambian (un test fija su sha256). Física, dt de XPBD, `hold_frames`, clamp de 300 ms, `ADAPT_MIN_FRAC` y sombra 0,45 sin cambios. Mecanismo de EndoPhys.
- **Sombra de la pinza más barata, mismo resultado (F0-c, activa por defecto):** la sombra analítica y el rayo de las puntas calculan solo las celdas del mapa de alturas que leen, en vez de rehacer el mapa 72×72 completo en cada paso. Mismos valores exactos; en el box ahorra ≈ 1,3–1,8 ms de CPU por frame (falta medirlo en la GTX 1050). Interruptor de emergencia: `sim3d_gpu.render_d.sombra_celdas: off` (vuelve al cálculo de 1.3.29).
- **Timers GL y diagnóstico de render** (`--gl-timers`, o `sim3d_gpu.render_d.gl_timers: true`): tiempo de GPU por pasada (fondo, estáticas, tejido, instrumentos, extras, humo, post) y desglose de CPU del render (subida de cámara, uniforms, sombra, sincronía con la física, normales, mallas de instrumento, lectura y volcado). En consola sale el tier de la GPU que dibuja (según `GL_RENDERER`: software, integrada, modesta o normal). Tecla **g**: panel de pasadas (media y p95 de los últimos 120 frames). Se guarda `informes/render_pasadas_AAAAMMDD_HHMMSS.csv` (una fila por frame) y el informe de sesión gana la clave `render_d`. `--check`/`--selftest` añaden la sección `render_d` a `preset_medido.json` sin cambiar el preset elegido.
- **Tiers de GPU actualizados:** las RTX 50 (p. ej. RTX 5050/5060 Laptop) cuentan como tier normal; Radeon 680M/780M como integradas; Intel Arc dedicada como normal.
- **Aviso Optimus:** si hay NVIDIA (nvidia-smi) pero el render va por otra GPU, se avisa siempre en consola (`[AVISO GPU]`), en el informe de sesión (clave `aviso_gpu`) y en el panel **g**. Solución: Configuración de Windows > Pantalla > Gráficos > `python.exe` de `.venv3d` > Alto rendimiento (o Panel de control NVIDIA > procesador NVIDIA de alto rendimiento).
- **Interruptor `--render-d off|auto|on`** (o `sim3d_gpu.render_d.modo`): `off` gana sobre todo. Ver el bloque comentado en `config.yaml.example`.
- **Caché de malla de instrumentos (OFF por defecto)**, `sim3d_gpu.render_d.instr_cache: off|auto|on` (`auto` con `--render-d auto`): reutiliza los buffers de las pinzas en vez de crearlos cada frame; misma imagen byte a byte. En el box bajó la CPU de instrumentos de ~1,5 a ~0,4 ms por frame.
- **Lanzador nuevo `perf_render_d_windows.bat`** (doble clic, usa `.venv3d`; unos 10–12 min, sin tocar el equipo y enchufado): A/B OFF contra AUTO intercalado, preset media, pelvis (1 mano) y colecistectomía (2 manos), 3 repeticiones de 40 s con timers GL. Resultado: `informes\rendimiento_*.txt` y `.json`. `tools/perf_bench.py` acepta `--ab-render-d A,B`, `--repeticiones`, `--gl-timers` y el modo `colecisto`. `perf_bench_windows.bat` no cambia.
- **Sesión con timers en Windows:** `run3d_windows.bat colecistectomia --preset media --gl-timers` (el procedimiento va primero; sin él, el .bat abre pelvis). El CSV queda en `informes\` y el informe de sesión en `sessions\`.
- Pruebas: `tests/test_render_d.py`, `tests/test_render_d_off.py`, `tests/test_render_d_instr_cache.py`, `tests/test_render_d_sombra_celdas.py`.

### 1.3.29 (colecistectomía laparoscópica y alertas por mano)
- **⚠ Puntuaciones no comparables con versiones anteriores.** Desde 1.3.29 las alertas críticas se cuentan **por mano en todos los procedimientos 3D de tejido** (decisión de Oswaldo; mecanismo de EndoPhys): una invasión es **un episodio por mano** mientras la punta siga a < 2 mm de alguna crítica (mismo enfriamiento de 1,5 s), y el aviso térmico sale como máximo **1 vez por segundo y por mano**. El evento nombra todas las críticas implicadas. Antes se contaba por estructura: en cruces estrechos y bifurcaciones una sola posición de la punta contaba como dos invasiones. Por eso las invasiones, los avisos térmicos y la seguridad de 1.3.29 suelen ser iguales o **menores** que en 1.3.28 para la misma práctica; no compares `progreso.csv` entre versiones. La física, el movimiento, la retirada de grasa y la ligadura no cambian. `sim3d_gpu.alertas_por_mano: false` en `config.yaml` vuelve al conteo de 1.3.28. El modo 2D y la web no cambian.
- **Colecistectomía laparoscópica** (menú **B**, `colecistectomia`, nivel N1): modo tissue centrado en la **visión crítica de seguridad (CVS)**. Fases: CVS (cara anterior y posterior del triángulo hepatocístico y tercio inferior de la vesícula separado de la placa, cada zona ≥ 90 %) → referencia (ganglio cístico) → control vascular. Dos pedículos, **conducto cístico y A. cística** (energía sostenida 0,3 s), que **solo se ligan tras lograr la CVS**. Ocho críticas/no-go: hepático común/colédoco, hepático derecho, A. hepática derecha (cruza por detrás del hepático común), A. hepática común/propia, vena porta, duodeno y placa cística/lecho hepático. Referencias: surco de Rouvière, base del S4 (línea R4U) y ganglio cístico.
- **Reglas de la CVS:** un intento de ligar sin CVS no se ejecuta, muestra un aviso y resta 10 de seguridad. El cístico y la A. cística cuentan por separado (dos intentos sobre pedículos distintos = −20); repetir el mismo pedículo antes de 2 s no vuelve a restar. El % de cada zona cuenta todo el tejido perdido de la zona, **también el desgarrado**, no solo el disecado.
- **Grasa a preservar:** por debajo de la línea R4U y medial/inferior al colédoco (ligamento hepatoduodenal); disecarla da un aviso y −5 de seguridad. La línea R4U se **recorta al segmento S4–Rouvière** (más allá del surco sigue horizontal), así que la grasa junto al duodeno también cuenta como zona a preservar.
- **Placa cística 1 mm más profunda** (z 5 → 4 mm), para que el tercio inferior quede a ≥ 3 mm de la placa y el cirujano ideal no reciba avisos falsos.
- Motor (opcional; sin las claves nuevas los demás modos siguen igual): orden de fases por procedimiento, compuerta CVS, movilización como lista de zonas (con línea opcional), grasa a preservar y etiqueta de referencias en el HUD. HUD: «CVS: anterior … · posterior … · tercio inferior … · NO LIGAR todavía» / «CVS: LOGRADA». Resumen: «CVS lograda / NO lograda» con consejos propios.
- Ruta N1: A (apendicectomía) → B (colecistectomía) → pelvis (N2). Menú de Windows: tecla **B** al final (opción 22); ninguna tecla cambió. `./run3d.sh colecistectomia` / `--proc colecistectomia`.
- **Limitaciones:** anatomía aproximada (esquema 2,5D; la «cara posterior» del triángulo es la capa profunda de la losa). Sin clips, sección, colangiografía, extracción del lecho, colecistitis ni variantes anatómicas (A. cística doble o corta, joroba de Moynihan, hepática derecha reemplazada). Las estructuras son fijas: con tracción fuerte la grasa puede acercarse a una crítica. Evita el agarre fuerte con punta gruesa en alta/ultra: puede voltear tetraedros de forma transitoria. Coste estimado en la GTX 1050 con `media`: 5–10 % menos fps que hemicolectomía (sin medir).
- Pruebas: `tests/test_colecistectomia.py` (incluye alertas por mano en otro modo, desgarro y CVS, y penalizaciones por pedículo).

### 1.3.28 (apendicectomía y niveles)
- **Apendicectomía laparoscópica** (menú **A**, `apendicectomia`, nivel N1): modo tissue. El único pedículo es la arteria apendicular (energía sostenida 0,3 s). Hay que abrir la ventana del mesoapéndice en la base. Seis estructuras críticas/no-go: pared cecal / convergencia de tenias e íleon terminal (no-go térmicos); tronco ileocólico (no ligar); uréter derecho, vasos gonadales e ilíaca común/externa derecha (retroperitoneo). Sin ganglios ni anastomosis. Tips propios: el resumen no muestra textos de colon, D2 ni Toldt.
- **Ruta N0–N4** con **«Siguiente recomendado»** en el resumen: recomienda, nunca bloquea. Umbral en todos los niveles: exposición ≥ 60 % en cada ganglio, movilización ≥ 90 % y todos los pedículos ligados. En modos sin ganglios ni movilización (suturas, TAMIS) cuenta progreso ≥ 80. Si no se cumple, propone repetir el modo y dice qué falta. Si se cumple, hacen falta 2 sesiones seguidas de ese modo (leídas de `progreso.csv`); entonces apunta al siguiente de la ruta (cada anastomosis justo después de su resección) y avisa si sube de nivel. `python main3d.py --niveles` / `./run3d.sh niveles` imprime la jerarquía. El menú gráfico agrupa por nivel **sin cambiar ninguna tecla**. Al iniciar se pide el nombre o iniciales (o `alumno:` en `config.yaml` / `--alumno`); la racha de 2 sesiones y «Mi progreso» son por alumno.
- **HUD:** la línea del título empieza por `Nivel N · `.
- **`progreso.csv`:** columnas al final: `nivel`, `pediculos_ligados`, `pediculos_total`, `movilizacion_pct`, `ganglios_pct` (% por ganglio), `ganglios_min_pct`, `cumple_umbral`, `siguiente_recomendado` y `alumno`. Un archivo anterior se actualiza solo (cabecera nueva; las filas antiguas quedan intactas, con las columnas nuevas vacías).
- **Limitaciones:** la anatomía es aproximada (esquema pedagógico, no a escala). No hay variante retrocecal. No se simulan el cierre del muñón, la sección, la extracción, un apéndice inflamado ni las adherencias. Evita traccionar con fuerza el apéndice con una punta gruesa: el agarre fuerte puede voltear tetraedros de forma transitoria.
- Los modos ya existentes no cambian (salvo el campo `nivel`). Pruebas: `tests/test_apendicectomia.py`, `tests/test_niveles_progreso.py`.

### 1.3.27 (sombra de la pinza y grabación de sesión)
- **Sombra de cada pinza sobre el tejido (modo 3D)**, las dos manos y todos los procedimientos 3D. Es una señal de profundidad: la luz del laparoscopio es coaxial y una sombra física quedaría escondida detrás del instrumento. La punta y el vástago se proyectan en vertical sobre el tejido: una mancha suave bajo la punta y una franja bajo el vástago.
- **Aviso de proximidad**: la mancha se hace más pequeña y oscura al acercarse la punta; a ≤ 3 mm aparece un anillo tenue y al tocar, un brillo cálido. No se añade nada al HUD.
- Configuración (`config.yaml`): `sim3d_gpu: {sombra: {activa: true, intensidad: 0.45, radio_mm: 7, aviso_mm: 3}}`. Con `activa: false` se usa el shader de 1.3.26 sin cambios (imagen idéntica bit a bit).
- Solo dibujo: no cambia la física, la puntuación, el tracking ni el agarre. Sin versión web.
- Con `tracking.depth` apagado (por defecto) la punta real se apoya en la superficie, así que la mancha marca casi siempre contacto. La altura cambia con la rueda del ratón, al levantar tejido agarrado o en el plano de trabajo en el aire de las anastomosis. La franja del vástago se ve siempre.
- Coste: `python tools/bench_sombra_render.py` (render ON/OFF intercalado) y `python tools/bench_sombra.py` (bench completo con la pinza sintética).
- La sombra está **encendida** por defecto: cuesta ≤ 1 ms por frame en preset media (medido en el box con render por software; en GPU, menos). Para apagarla: `sim3d_gpu: {sombra: {activa: false}}`.
- **Grabación de sesión opcional (OFF por defecto)**: con `session.record_video: true` se guarda el video crudo de la cámara (AVI MJPG) y un JSONL por frame en `sessions/video/`. Retención: 5 GB o 14 días. Se niega en el modo con login/seguro. `python tools/replay_video.py` vuelve a pasar el video por el tracker para comparar métricas. Detalles en «Privacidad, captura vigente y herramientas». Revisada por EndoSec.
- Con la sombra apagada y la grabación apagada, la simulación y la imagen son las mismas que en 1.3.26.
- Pruebas: `tests/test_sombra_pinza.py`, `tests/test_grabacion_sesion.py` (y casos nuevos en `tests/test_security.py`).

### 1.3.26 (temporizadores en tiempo real y diagnóstico de mordazas)
- **Los tiempos de la simulación ya no dependen de los fps** (`sim3d_gpu.timers.tiempo_real`, **encendido**; parche de EndoPhys). Antes cada frame contaba como 1/60 s, así que con la cámara a 8-12 fps todo iba unas 5 veces más lento. Ahora se usa el tiempo real entre frames, con un tope de 0,15 s por frame:
  - **Ligadura con energía: ~0,3 s** a cualquier fps (antes 1,4 s a 12 fps y nunca a 8 fps). Se reinicia si sueltas la energía, sales del pedículo, se pierde la punta o pasan más de 0,3 s sin frames. Un solo frame largo nunca completa una ligadura. La regla de 3 mm de las estructuras críticas sigue igual.
  - **Conflicto del puerto único: ~1 s** de choque real cuenta como ~1 s.
  - **Aguja: 3 mm/s** a cualquier fps.
  - **Nudo:** con 12 fps o menos el primer lazo **ahora sí se aprieta** (~1,7 s); antes se quedaba en el tiempo límite de 6 s sin tensión.
  - Para volver al comportamiento anterior: en `config.yaml`, `sim3d_gpu: {timers: {tiempo_real: false}}` (idéntico a 1.3.25). El paso del solver XPBD (1/60) no cambia.
- **Detección robusta de mordazas (`tracking.jaw_robust`): EXPERIMENTAL y APAGADA.** Con `false` (por defecto) todo es exactamente igual que en 1.3.24/1.3.25. Para probarla, en `config.yaml` dentro de `tracking:` pon `jaw_robust: true`. Con ella:
  - una cinta perdida ya no cierra la pinza (queda "sin dato");
  - un blob único solo es cierre si se vio a las mordazas acercarse o si es claramente la suma de las dos cintas;
  - si la pinza está muy abierta o muy cerca de la cámara (dos cintas más separadas que el límite, hasta 2 veces el límite y de tamaño parecido), ya no se lee como CERRADA: se mantiene el estado y luego se lee ABIERTA;
  - la tecla `j` (modo 2D) ahora también guarda el área del blob con la pinza cerrada; la consola la imprime para copiarla a `config.yaml` como `tracking.jaw_closed_area_px`. Solo la usa `jaw_robust` y ayuda a detectar un cierre rápido. Los `config.yaml` sin esa línea siguen funcionando.
  - Coste conocido: sin `jaw_closed_area_px`, un cierre muy brusco con las cintas montadas puede no detectarse.
- **Informe con calidad del tracking:** el JSON de sesión (2D en `calidad_tracking`, 3D en `tracking.calidad_tracking`) añade, por mano, el % de frames con la cinta vista, el % con 2, 1 o 0 blobs, los cambios ABIERTA/CERRADA por minuto, los cierres sospechosos (cerrada sin ver dos cintas ni la fusión), los cierres breves (< 0,3 s), las retenciones y oclusiones; en 3D también la media de marcadores ArUco vistos, el % de frames con 3 o más y los ms por etapa. Solo se añaden campos; no cambia nada de la detección ni de la puntuación.
- **Preset automático en la GTX 1050 de 4 GB:** esa tarjeta reporta 4096 MiB y el tope de 1.3.25 (< 4096) no la cubría, así que `auto` elegía `ultra`. Ahora, con CUDA y una GPU de la clase GTX 9xx / GTX 1010-1060 (también Ti), MX o GT, `auto` no pasa de `media` **cuando no hay `preset_medido.json`**. Un `--preset` explícito o el preset medido con `--check` siempre mandan. Solo se tomó este tope por nombre de la rama `phys/exp-rendimiento` (APROXIMADO).
- **Diagnóstico de cámara (herramienta nueva, no cambia el simulador):** con la cámara libre, doble clic en `diag_camara_windows.bat` (o `python tools/diag_camara.py --camera 0`). Mide los fps reales por backend, formato (MJPG/YUY2/NV12) y resolución, y deja en `informes/diag_camara_*.md` la tabla y el bloque `camera:` recomendado para `config.yaml`. Tarda 1-3 minutos.
- Pruebas nuevas: `tests/test_timers_tiempo_real.py`, `tests/test_jaw_robust_proto.py`, `tests/test_v1326_tracking.py`, `tests/test_diag_camara.py` (y casos nuevos en `tests/test_low_vram_preset.py`).
- Sin cambios en: `hold_frames` 5, tope de 300 ms, histéresis 0,035/0,06, antirrebote 80 ms, suelo adaptativo 0,7, dt de XPBD, flags experimentales, profundidad y collar ArUco (apagados), anatomía ni web.
### 1.3.25 (rendimiento GTX 1050)
Integra la rama `phys/fps-gtx1050` de EndoPhys (6 commits sobre 1.3.21, aplicados sobre 1.3.24 sin conflictos). Objetivo: más fps en el portátil con GTX 1050, sin cambiar la física, el tracking ni la puntuación.
- **Mapa de alturas del tejido** (raycast de las puntas): `np.matmul` en lugar de `np.einsum`. Resultado idéntico bit a bit y unas 10 veces más rápido; es la parte de CPU que más crecía con la malla (ultra, CPU del box: pinzas 20,8 → 7,6 ms por frame).
- **Normales de la malla** con `np.bincount` en lugar de `np.add.at` (diferencia < 1e-5; ultra 3,2 → 2,0 ms).
- **Centroides de los tetraedros** calculados una sola vez por paso (antes, una vez por mano en el desgarro y en cada toque de disección; ~10 ms cada vez en ultra).
- **`ti.sync()` al final del paso XPBD:** en CUDA los kernels son asíncronos y `sim_ms` sólo medía el lanzamiento, así que la calidad adaptativa no veía el coste real de la GPU. Ahora sí lo ve y puede bajar subpasos hasta el suelo de siempre (`ADAPT_MIN_FRAC` 0,7, sin cambios).
- **Preset automático con poca VRAM:** con CUDA y una GPU de menos de 4096 MiB según `nvidia-smi`, `auto` no pasa de `media` (también limita un `preset_medido.json` antiguo y el punto de partida de `--check`). APROXIMADO: criterio de rendimiento, no medido en la GTX 1050. `--preset` explícito manda. Nota: una GTX 1050 de 4 GB que reporte 4096 MiB **no** se limita; en ese caso conviene `--preset media`.
- **`--check` / `--selftest`** miden cada preset con una pinza sintética (raycast, agarre, desgarro y disección incluidos), así el preset elegido ya no sale optimista. `bench()` sin pinza sigue igual por defecto.
- Tras actualizar: borrar `preset_medido.json` y repetir `run3d_windows.bat --check`.
- Prueba nueva: `tests/test_low_vram_preset.py`.
- Sin cambios en: tracking de mordazas 1.3.24 (OPEN 3×3 + CLOSE 3×3, `held`, fusión 1,25, retención 0,4 s, blob más cercano), superposición 1.3.22, `hold_frames` 5, retención 300 ms, histéresis 0,035/0,06, antirrebote 80 ms, suelo adaptativo 0,7 y adaptación por `frame_ms`, flags experimentales, profundidad y collar ArUco (apagados), física, anatomía ni puntuación. No se aplicaron: heightmap con 2 muestras, refactor de `cs` ni HSV a media resolución.
### 1.3.24 (tracking de mordazas)
Tras las pruebas del 10 nov 2026: la grasper se detectaba bien y la Maryland (mordazas finas) mal.
- **Una cinta perdida ya no cierra la pinza.** Antes, con un solo blob la apertura valía 0 y la pinza pasaba a CERRADA a los 80 ms aunque solo se hubiera dejado de ver una mordaza. Ahora un blob único es CERRADA solo si es la **fusión de las dos cintas**: área ≥ `jaw_merge_ratio` (1,25) × el área de UNA cinta vista con la pinza abierta (media de los últimos frames con 2 blobs). Si es menor, es una mordaza perdida: se **retienen** el estado y la última apertura, sin dato nuevo para el antirrebote, como mucho `jaw_hold_s` (0,4 s); después vuelve a apertura 0 como en 1.3.23. Sin referencia (aún no se vio la pinza abierta) también como 1.3.23. HUD: `derecha: ABIERTA · apertura retenida (falta 1 cinta)`; panel `d`: `mordazas: 2 cintas | 1 blob = cintas juntas (cerrada) | 1 cinta · apertura retenida (motivo)`.
- **Cintas finas:** la máscara usa OPEN 3×3 + CLOSE 3×3 (`jaw_morph_open` / `jaw_morph_close`) en vez de OPEN 5×5, que borraba una cinta mate de 3-4 px. El 2.º blob necesita ≥ `jaw_second_min_area` (20 px; antes 40) y ≥ 0,25 × el principal; una pareja de cintas finas cuenta para `min_area` sumando las dos.
- **Coherencia espacial:** con varios blobs del color se elige el más cercano a la posición previa (área penalizada por distancia, hasta `jaw_max_jump_frac` = 0,25 × altura); si no hay ninguno cerca se re-engancha al mayor (como en el primer frame). Se ignoran blobs > `jaw_max_area_frac` (5 % de la imagen).
- **Informe:** `tracking.pinzas.mordazas_diag` añade `frames_apertura_retenida`, `apertura_retenida_pct`, `frames_cierre_fusion`, `frames_retencion_agotada`, `frames_sin_referencia`, `reenganches`, `blobs_descartados_grandes` y `area_cinta_ref_px`; `tracking.pinzas.mordazas_cfg` guarda los valores usados. Se conservan `dos_blobs`/`un_blob_motivo` de 1.3.22.
- Todas las claves nuevas en `tracking` de `config.yaml` (ver `config.yaml.example`); sin ellas se usan los valores indicados. `jaw_morph_open: 5`, `jaw_morph_close: 0`, `jaw_second_min_area: 40` reproduce la máscara de 1.3.23.
- Limitación: si una mordaza tapa a la otra de perfil con la pinza abierta, las cintas se ven como un blob grande y cuenta como cierre (igual que antes). Un cierre real visto con poca área (cintas solapadas) se confirma con hasta 0,4 s de retraso.
- Web: sin cambios de lógica (su tracker trabaja sobre una imagen reducida sin esta morfología); sigue con apertura 0 para un blob único.
- Sin cambios en `hold_frames` 5, retención por oclusión 300 ms, histéresis 0,035/0,06, antirrebote 80 ms, `ADAPT_MIN_FRAC`, rangos HSV de fábrica, profundidad y collar (apagados), superposición 1.3.22, física, anatomía ni puntuación. Modo prueba: la pinza cerrada sintética se dibuja con las dos cintas juntas.
### 1.3.23 (resección anterior baja)
- **M / `resection_anterior_baja`:** modo nuevo, distinto de `hemicolectomia_izq`. Caso docente: ligadura **alta** de la AMI en su origen aórtico y VMI junto a Treitz (2 pedículos por energía sostenida 0,3 s); cólica izquierda, sigmoidea y rectal superior se muestran «en la pieza» (no son dianas ni críticas). La ligadura baja (preservando la cólica izquierda) se menciona como alternativa aceptada, no evaluada.
- D3 JSCCR del recto: 253 (principal, raíz de la AMI), 252 (intermedio, tronco) y 251 (perirrectal, rectal superior). Laterales 263/273/283 sólo contexto (modo pelvis).
- Críticas / no-go: aorta, plexo hipogástrico superior, nervios hipogástricos izq./der., uréter izq., gonadales izq., Treitz / borde del páncreas, fascia presacra / Waldeyer y banda anterior Denonvilliers / próstata-vesículas o vagina (APROXIMADO, sin mallas de órganos). Zona de movilización = plano de TME (caudal). Fase ganglionar «D3» en el HUD; consejos de nodos/movilización propios vía `tips_nodos` / `tips_movilizacion` (gástrica y hemis sin cambios).
- **N / `anastomosis_colorrectal`:** sustituto manual término-terminal con el segmento `recto` (pared 3 mm). En clínica suele ser mecánica (doble grapado) o coloanal en casos ultrabajos. Sin clips, grapadora, sección, extracción de pieza, ileostomía ni cambio automático de modo.
### 1.3.22 (superposición de las pinzas virtuales, tras la sesión 1.3.21 del 9 nov 2026)
- **Pinza virtual delante del tejido:** antes el tejido (opacidad 0,97) tapaba el instrumento virtual cuando la punta quedaba en la superficie o por debajo, y la pinza parecía ir "por detrás". Ahora el instrumento virtual se dibuja siempre delante del tejido (sigue ocluyéndose bien a sí mismo y conserva su profundidad para el desenfoque). Si un tejido levantado queda por encima de la pinza, la pinza se sigue viendo delante (aceptado: es raro). `render.tools_in_front: false` en `shared/endotrainer_data.json` vuelve al dibujo anterior.
- **Vástagos que siguen a la pinza real (solo visual):** los vástagos grises apuntaban siempre a dos trocares virtuales fijos (la pinza derecha real entra por el borde derecho y la virtual iba hacia abajo). Ahora se busca en la imagen la línea del vástago real desde la punta hasta el borde del cuadro y el vástago virtual va de la punta a ese borde. Si la línea no es clara, se usan los trocares fijos de 1.3.21. HUD: `derecha: … · eje: imagen (borde der.)` o `eje: trocar fijo (motivo)`. No cambia la punta, los agarres, las alertas ni la física; en puerto único (uniportal) se mantienen los trocares fijos porque sus ejes cuentan para los choques. `tracking.shaft.enabled: false` lo desactiva.
- **Hoja ArUco:** la pose solo se recalcula con 3 o más marcadores; con 1-2 se conserva la última pose buena y el HUD dice `Pose: AR ArUco (2/4, …) · pose retenida (< 3 marcadores)`. En la sesión faltaba el ID 0 y las mordazas tapaban el ID 1. `aruco.min_markers` en `config.yaml` (2 = como antes con 2 marcadores).
- **Cámara MJPG:** el formato se pide antes y otra vez después de fijar el tamaño y los fps (muchos drivers DirectShow lo reinician al cambiar el tamaño: se pedía MJPG y llegaba YUY2 a 4,5 fps). Informe `tracking.camara.fourcc_tras_tamano` con `aplicado: true/false`.
- **Informe de mordazas (solo diagnóstico):** `tracking.pinzas.mordazas_diag` por mano: frames con 2 blobs frente a 1, motivo del blob único (`sin_segundo`, `segundo_pequeno`, `segundo_lejos`), apertura p10/p50/p90 con 2 blobs y qué % queda bajo 0,035, entre umbrales y sobre 0,060. Distingue "no se ve la segunda cinta" de "la apertura no llega a 0,060". También `tracking.eje_vastago` (% de frames con eje fiable) y `hoja_aruco.min_marcadores`/`frames_pose_retenida`.
- No incluido: recortar el tejido a lo largo del vástago real para ver la pinza de la cámara. Con el vástago virtual encima del real ya no aporta y necesita mapear el ojo de pez del postproceso; queda para otra versión si hace falta.
- Sin cambios en anatomía, puntuación, punta (centro de la cinta, sin desplazamiento), `hold_frames` 5, histéresis 0,035/0,06, antirrebote 80 ms, retención 300 ms ni `ADAPT_MIN_FRAC`. La profundidad por tamaño y el collar siguen apagados. Web: sin cambios de lógica (no dibuja vástagos ni compone tejido 3D sobre la cámara).
- **Qué revisar al montar:**
  - HUD: `Pose: AR ArUco (4/4, …)` o `(3/4, …)`; si dice `pose retenida`, deja libres más marcadores de la hoja.
  - HUD por mano: `eje: imagen (borde …)` con el borde por el que entra la pinza real. Si dice `eje: trocar fijo (línea débil …)`, el vástago no contrasta con el fondo: mejor un fondo claro bajo las pinzas.
  - Informe JSON: `camara.fourcc_tras_tamano.aplicado` y `fps_captura`; `pinzas.mordazas_diag` (con la pinza abierta, `dos_blobs_pct` alto y `apertura_dos_blobs.p50` > 0,060).

### 1.3.21 (pinzas: colores, ratón, modo virtual y cámara, tras la sesión 1.3.20 del 9 nov 2026)
- **Colores de las pinzas (causa principal):** el `config.yaml` guardado por el asistente tenía izquierda H 0-91 S≥30 y derecha H 0-91 S≥30: las dos manos detectaban el fondo/piel el 100 % del tiempo, de ahí "no detecta la pinza" y "no detecta apertura/cierre". El asistente medía los clics en el frame del ENTER (no en el del clic) y unía el mínimo/máximo de todos los clics (un clic en el borde de la cinta abría la ventana a H 0-99). Ahora cada clic se mide al hacerlo, se descartan clics sin color o de otro tono, y ENTER rechaza rangos con ventana H > 40, S < 50, solape con la otra pinza o que marcan ≥ 5 % de la imagen. En 2D y 3D un rango imposible se sustituye por el de fábrica de esa mano (sin tocar `config.yaml`) con `AVISO: Color …` en el HUD; también hay aviso si un color marca > 5 % de la imagen.
- **Ratón:** con cámara y pinzas físicas el cursor arranca siempre apagado (la sesión tenía el ratón controlando la pinza IZQUIERDA). Si se enciende con `u`, el HUD lo dice.
- **Modo virtual (`v`):** la sesión terminó en virtual; ahí la escena sigue al laparoscopio simulado y no se alinea con la cámara (intencionado). Ahora el HUD lo avisa y, si la hoja ArUco está a la vista, indica "pulsa v para AR".
- **Cámara:** la lectura tardaba 136 ms por frame (~7 fps a 1280x720). Se pide MJPG (si no da imagen, se vuelve al formato del driver), cola de 1 frame y, en 3D, captura en un hilo con el último frame (sin repetir frames ni puntuar imagen congelada).
- **Tecla `d`:** panel de depuración con la máscara de cada color, áreas de los blobs, apertura frente a umbrales y estado de cada pinza; `s` guarda la captura en `screenshots/`.
- **Informe:** `tracking.hsv_config` (lo que dice `config.yaml`), `hsv` (lo que se usa), `hsv_avisos`, `mascara_pct`, `raton.frames_controlando`, `frames_pose` (AR/virtual/sin hoja), `cambios_modo_v` y en `camara`: backend, formato, fps del driver y fps reales de captura.
- Sin cambios en anatomía, puntuación, `hold_frames`, histéresis 0,035/0,06, antirrebote 80 ms ni retención 300 ms. Web: sin cambios de lógica (calibra con un clic ±margen en el momento; no tenía este fallo).
- **Qué revisar al montar:**
  - Repetir `run3d_windows.bat --setup`: pinza quieta, 2-4 clics en el CENTRO de la cinta; el rango H debe ser estrecho (cian ~80-100, verde ~45-75) y solo la cinta en magenta.
  - En el 3D: sin líneas `AVISO: Color…`; `Cursor: off (u)`; `Pose: AR ArUco (4/4, …)`, nunca `Laparoscopio virtual (tecla v)`.
  - Tecla `d`: cada mano con 2 blobs abierta y 1 cerrada, máscara < 1 %; apertura por encima de 0,060 abierta y por debajo de 0,035 cerrada. Captura con `s` y envía la imagen y el JSON de `sessions/`.

### 1.3.20 (seguimiento de pinzas: correcciones tras la prueba del 9 nov 2026)
- **Hoja ArUco del suelo:** si los IDs 0-3 están en esquinas equivocadas, la pose se descarta (reproyección > 20 px; bien colocada da ~0,5-7 px) y se conserva la última buena; HUD `AVISO: Hoja ArUco mal colocada`. Si la hoja entera está girada, `AVISO: Hoja ArUco girada ~180°` (los instrumentos virtuales salían del lado contrario: la pinza "derecha" seguía a la izquierda).
- **Profundidad por tamaño desactivada por defecto** (`tracking.depth.enabled: false`): la punta vuelve a apoyarse en el tejido como en 1.3.13 y puede agarrar. Antes, al cerrar, las dos cintas se fusionaban, el área se duplicaba y la punta saltaba 2-4 cm hacia la óptica justo al cerrar. Si se activa: área de las dos marcas y profundidad congelada al cerrar.
- **Collar ArUco opcional y desactivado:** ya no sustituye la punta por su posición en el vástago ni fija la profundidad (dejaba la punta delante del tejido). Solo diagnóstico en HUD/informe; `collar ignorado` si el lado < 20 px o detección < 50 %. Corregido el signo del eje del vástago (estaba 5 mm hacia la óptica).
- **XPBD:** cuando una ranura cambia de mano (se pierde una pinza) ya no se interpola desde la punta de la otra; no se barre el tejido entre pinzas (regresión de 1.3.19 [01]).
- **Informe de sesión:** nueva sección `tracking` (resolución real de la cámara, hoja ArUco, pinzas, rangos HSV, % de detección por color, profundidad, collar y tiempos por etapa `tiempos_ms`/`bucle_ms`).
- **Rendimiento 3D** (la sesión del 9 nov iba a ~8 fps, 121 ms/frame): HUD dibujado por regiones con caché de texto (antes convertía el frame entero a PIL), mapa de alturas de la superficie una vez por paso y rayo vectorizado, hoja ArUco detectada a media resolución desde 960 px de ancho (esquinas refinadas a resolución completa; con collar activado sigue a resolución completa). En la caja de pruebas (CPU, 1280x720, baja): 61 → 43 ms/frame sin contar GPU.
- **Configuración:** el zip trae `config.yaml.example` y nunca `config.yaml`; la primera ejecución lo crea. Un `config.yaml` anterior conserva colores, cámara y umbrales, pero su `depth/collar enabled: true` de fábrica se ignora (off). Aviso si la cámara no entrega `camera.width x height` (se reescala).
- Sin cambios en anatomía, puntuación, `hold_frames`, histéresis 0,035/0,06, antirrebote 80 ms ni retención 300 ms. Web sin cambios de lógica (no usa IDs ArUco, profundidad, collar ni ranuras XPBD).
- **Qué revisar al montar:**
  - Hoja del suelo vista desde la cámara: ID 0 arriba-izquierda, 1 arriba-derecha, 2 abajo-derecha, 3 abajo-izquierda; sin avisos en el HUD.
  - Cinta de color en las caras INTERNAS de las mordazas (al cerrar se tocan y forman un solo blob); en las caras externas una pinza cerrada se lee como abierta.
  - Repetir la calibración de colores (`--setup`, o `k` en la versión 2D). Mordazas: en 3D `j` guarda el informe (no calibra); los umbrales de fábrica sirven, compruébalos con `d` (1.3.21).
  - El collar ArUco ya no es necesario; puede quitarse.
  - Si el HUD avisa de resolución distinta, poner en `config.yaml` la que indica.

### 1.3.19 (integración de revisión)
- Corrige reentrada de pinzas y ranuras XPBD, fugas GPU/WebGL, homografía/cámara, reinicios y paridad web; cachea posiciones y optimiza HSV. Añade regresiones sin cambiar anatomía, collar ni fórmulas de puntuación.
### 1.3.18 (collar ArUco directo al vástago)
- Plantilla regenerada: cuatro marcadores DICT_4X4_50 de 3 mm sobre el vástago de 5 mm, sin cilindro de 14 mm. Circunferencia ≈15,7 mm, separación blanca ≈0,93 mm y solapa de 8 mm; IDs 4-7 izquierda / 8-11 derecha, suelo 0-3 sin cambios. Imprimir al 100 % en papel mate y comprobar con regla.
- Pose y profundidad sincronizadas con `tracking.collar` (3/5 mm); APROXIMADO, collar cerca de la punta, sin offset punta-vástago. Los marcadores menores necesitan buena luz y enfoque. Color sigue indicando apertura/cierre y sirve de respaldo por tamaño si no hay ID. `tracking.depth.marker_mm` (cinta de color) sigue en 10 mm.
- Sólo tracking, plantilla y documentación: sin cambios en anatomía, puntuación, gastrectomía ni Ivor Lewis.

### 1.3.17 (gastrectomía distal por cáncer gástrico)
- **K / `gastrectomia_distal`:** nuevo procedimiento independiente del Ivor Lewis: cuatro pedículos (A. gástrica derecha, gastroepiploica derecha, gástrica izquierda y V. gástrica izquierda), D2 distal JGCA (1, 3, 4sb, 4d, 5, 6, 7, 8a, 9, 11p, 12a) y movilización superficial del epiplón mayor / gastrocólico. Energía sostenida 0,3 s, ligadura gris y geometría **APROXIMADAS**; protege páncreas, pedículo hepático, celíaco, hepática común/propia, esplénica y colon/mesocolon.
- Misma progresión 35/40/25 y umbrales 60% por ganglio / 90% movilización que las hemi. HUD y resumen indican manualmente **L / `anastomosis_gastroyeyunal`**, sin cambio automático.
- **L:** ejercicio manual término-terminal con dos cabos tubulares reutilizados (**APROXIMADO**); Billroth II / Y de Roux suelen usar gastroyeyunostomía laterolateral / mecánica. Sin malla gástrica ni yeyunoyeyunostomía.
- Ivor Lewis conserva su arcada gastroepiploica derecha; aquí se liga. Sin gastrectomía total, clips, grapadora, sección ni extracción de pieza. Sin nuevos modos 2D ni cambios experimentales de agarre.

### 1.3.16 (hemicolectomías: control vascular + D2 + movilización)
- Los modos H/I conservan su anatomía y ganglios D2 JSCCR, ahora con tres fases evaluadas: control vascular, exposición D2 y movilización lateral. D3/CME sigue sólo como contexto.
- Ligadura APROXIMADA por energía sostenida durante 0,3 s sobre pedículos señalados (4 derecha / 3 izquierda), con debounce y estilo gris al completar. No cuenta junto a estructuras críticas; se mantienen avisos térmicos e invasiones.
- Zona lateral superficial y línea Toldt/flexura APROXIMADAS; progreso 35% pedículos + 40% exposición media de ganglios + 25% grasa retirada de esa zona. HUD por fases, resumen y pistas hasta reconstrucción.
- Reconstrucción en modos existentes: derecha → ileocólica (J), izquierda → colocólica (3), sin cambio automático. No incorpora clips, grapadora, sección intestinal ni extracción de pieza; gastrectomía fuera de este alcance.
- Demo con ligadura y aviso por energía cerca de crítica; pruebas de continuidad, seguridad, movilización, anatomía, D2 y compatibilidad. Sin cambios en seguridad EndoSec ni flags experimentales.

### 1.3.15 (collar ArUco 360° en las pinzas)
- 3D: collar imprimible (`docs/imprimir/collar_pinzas_aruco.pdf`, `main3d.py --sheet`). Cuatro ArUco DICT_4X4_50 de 8 mm por pinza, enrollados a un tubo de 14 mm (circunferencia 44 mm). Izquierda IDs 4-7, derecha 8-11; la hoja del suelo sigue con 0-3.
- Con un ID del collar visible, la profundidad sale de la pose (solvePnP IPPE) del marcador más frontal (APROXIMADO). El color sigue detectando apertura/cierre de mordazas, y el HUD muestra p. ej. `izq ArUco 5`. Sin collar, el camino de 1.3.14 (color + tamaño aparente).
- Sin estéreo; sin cambios en grasp, hold_frames, 300 ms ni suelo 0.7.

### 1.3.14 (cursor on/off y profundidad APROXIMADA)
- 3D: tecla `u` activa/desactiva el cursor. Sin `mouse.enabled` en `config.yaml`: apagado con cámara + pinzas físicas (el ratón ya no le quita una mano al tracker), encendido con `--test`. Al apagarlo se sueltan clic/energía/tracción.
- 3D: profundidad monocular APROXIMADA por tamaño aparente del marcador (`tracking.depth`: `marker_mm`, `snap_mm`): la pinza puede quedar delante del tejido y solo lo toca/agarra al llegar a la superficie. Sin tamaño fiable o agarrando, igual que 1.3.13. No es estéreo ni ArUco en instrumentos; sin cambios en grasp, hold_frames, 300 ms ni suelo 0.7.

### 1.3.13 (anatomía didáctica R12)
- TAMIS 2D: cierre transversal abierto de ocho marcadores solo en el paso de sutura; margen circular de resección intacto. Evitar estrechar la luz.
- TAMIS 3D: el aviso de pared anterior aclara que próstata/vagina quedan fuera del campo, sin banda roja inexistente.
- VATS 2D: estaciones 4L medial y 5 lateral al ligamento arterioso diferenciadas; 10L hiliar y 11 interlobar no modelada.
- Referencias R12 con PMIDs verificados y cuatro regresiones nuevas; sin cambios geométricos 3D, solver ni flags experimentales.

### 1.3.12 (seguridad)
- Web: botones y selector de cámara sin interpolar HTML (XSS); el JSON se valida (esquema + mismo origen) antes de iniciar; preferir `?embedded` y servir solo `web/` en 127.0.0.1.
- Sesión 2D: al salir solo métricas/JSON (`session.save_image_on_exit: false`); PNG con tecla `e` o si se autoriza en `config.yaml`.
- Sin fotograma nuevo de cámara, la puntuación se pausa en 2D y 3D (el tiempo de la pausa no se suma).
- Chromium de las herramientas mantiene sandbox por defecto; `run3d_windows.bat` reinstala desde `requirements-3d.txt` (sin rango abierto de OpenCV aparte).
- Tests: `tests/test_security.py`, `tests/js/content.test.js`, `tests/js/ui.test.js`. Ver `docs/DEPENDENCIAS.md`.

### 1.3.11 (anatomía R11)
- Ganglios que asomaban sobre la grasa antes de disecar (106recR, 222-rt, 231, 232, 241, 3a) quedan enteros bajo la superficie (≥ 0,5 mm); 231/232 se desplazan a lo largo de la a. cólica izquierda sin invadirla. El ganglio 7 de VATS ya no se trunca por el suelo. APROXIMADO.
- `_mapa` de ejes propio en pelvis, VATS y TAMIS; cita del diámetro del bronquio principal izq. (Hannallah 1995, PMID 7780065) y del frénico anterior a la raíz pulmonar (StatPearls, PMID 30020697), verificadas en PubMed.
- TAMIS 3D: se quita la banda «Pared anterior (próstata / vagina)», que quedaba sobre la pared posterior; el aviso pasa a una línea fija del HUD (el canal no cambia).
- Tests: los que dependen de taichi se omiten en un entorno sin taichi en vez de dar error.

### 1.3.10 (anatomía R10 + prueba de rendimiento)
- Revisión anatómica R10: en VATS izquierda la estación 4L queda medial al ligamento arterioso (pista 4L/5); el cayado de la ácigos en Ivor Lewis nace sin tramo hacia la columna; uniportal: etiqueta de la pared membranosa (centro, inicio de la sutura). Referencias Rusch 2009 (PMID 19357537) y Kim 2015 (PMID 26175770) verificadas en PubMed.
- Nueva prueba de rendimiento sin webcam: `perf_bench_windows.bat` (doble clic, usa `.venv3d`) o `python tools/perf_bench.py`. Mide backend, fps de física y render (media y p1), subpasos y memoria, y da un veredicto del preset recomendado (umbral 30 fps / p1 20 fps: APROXIMADO). Informe en `informes/rendimiento_*.txt`.
- Tests: `test_backend_smoke` y el caso corto de `test_perf_bench` se omiten si taichi no está instalado.

### 1.3.9 (hotfix de arranque 3D)
- Al arrancar, un backend GPU (CUDA/Vulkan) solo se acepta si ejecuta un kernel de prueba; si falla se prueba el siguiente (Vulkan, después CPU) en vez de caer al primer frame y acabar en la versión 2D. Coste ~30 ms una vez.
- El backend activo y el motivo de los descartados quedan en la consola, en el autotest (`--selftest`) y en el informe de sesión (`backend_descartados`).

### 1.3.8 (hotfix de memoria GPU)
- Render 3D: se liberan los buffers de las mallas temporales (instrumentos y extras) en cada frame; antes se perdían ~40 kB/frame (~4 GB/hora a 30 fps). Test de regresión `tests/test_render_buffers.py`.

### 1.3.7 (hotfix de física)
- Agarre 3D: el tejido agarrado ya no salta a la otra pinza cuando entra la segunda mano en el campo (ranura estable por mano).
- Calidad adaptativa: alta/ultra no bajan de ceil(0,7 x subpasos nominales) (antes hasta 10 subpasos, con cientos de tetraedros invertidos).
- Caché offline de Taichi hasta 1 GB (ENDO_TI_CACHE_MB).
- Tests JS: `node --test tests/js/*.test.js` (Node 24).
- Revisión anatómica R7: pericardio recolocado (bronquio dcho./pericardio +1,8 mm) y ganglio 107 a r 3,5 mm; citas Negoi/Cirocchi/Haywood corregidas.

### 1.3.6 (revisión anatómica R6)
- VATS: el recurrente izquierdo rodea el cayado por debajo, donde se inserta el ligamento arterioso (paso 2D y pista 3D).
- Ivor Lewis torácico: bronquio principal derecho Ø14 mm (antes 12). Reposo sin tetraedros invertidos en todos los presets.
- VATS: metadatos `_fuentes` (Hager 2002, Pirinç 2020, Bozlar 2007).

### 1.3.5 (revisión anatómica R5)

- **Modo 2D de linfadenectomía:** el título pasa a "LINFADENECTOMÍA PÉLVICA · LADO DERECHO" y la zona "Paraórtica" pasa a ser "Interilíaca", con el paso 4 reescrito (nivel 1 de Querleu-Morrow 2008). El prototipo `endotrainer_ar_prototype.py` no se toca y sigue diciendo "Estación 10 / Paraórtica".
- **Ivor Lewis abdominal:** el tronco celíaco mide ~12 mm desde la cara anterior de la aorta (antes ~6,5 mm; StatPearls NBK459241).
- **Ivor Lewis torácico:** la VCS pasa a Ø20 mm y llega hasta el pericardio, con el contacto declarado. Se nombra en la pista 1 (Mahlon 2007).
- **Anastomosis:** el aviso de la aguja usa la superficie de cada modo: adventicia en el esófago, pared bronquial y pared rectal de espesor completo; serosa en el resto.

### 1.3.4 (revisión anatómica R4)

- **Ivor Lewis torácico:** el vago derecho pasa por debajo del hilio a la cara posterolateral derecha del esófago (tronco vagal posterior). La aorta descendente pasa de Ø18 a 23 mm (Framingham). Se añade la vena cava superior (Ø16 mm, APROXIMADO), en contacto declarado con el cayado de la ácigos.
- **Ivor Lewis abdominal:** la aorta pasa de Ø12 a 20 mm y el tronco celíaco sigue naciendo de su cara anterior. El ganglio 3 pasa a ser 3a.
- **Hemicolectomía derecha:** se añade el tronco de Henle (Ø4 mm), que llega a la cara anterior derecha de la VMS bajo el páncreas (Negoi 2018). La pista 2 avisa de no desgarrarlo.
- **Anastomosis:** la nota de pared coincide con el modelo (delgado 2 mm, colon 2,5 mm). En la anastomosis ileocólica, una pista explica que la técnica habitual es la latero-lateral mecánica (Cochrane, Choy 2011).
- Referencias R4 en `docs/REFERENCES.md`.

### 1.3.3 (reposo sin tets invertidos)

- **TAMIS:** la pared rectal (10x más rígida que la grasa) con la formulación neo-Hookean antigua arrancaba en transitorio y dejaba ~35 tets invertidos permanentes en media/alta/ultra (J −0,58/−0,41/−0,34). TAMIS usa ahora la forma estable en reposo (`rest_stable`). No era el suelo z=0: los tets invertidos estaban a ≥9 mm del suelo.
- **Malla:** se descartan los tets aplanados sobre una cápsula (vértice proyectado y volumen < 0,3× nominal), que la grasa aplastaba al asentarse (hemicolectomía derecha alta/ultra, junto a la AMS). Pérdida ≤0,34 % de tets.
- **Pruebas:** nuevo test de reposo para todos los procedimientos y todos los presets (0 invertidos al construir y durante 10 frames). ivor_toracica 'test' pasa a 8 subpasos.

### 1.3.2 (estabilidad antes del primer uso)
- **Malla 3D:** se quita la grasa atrapada entre dos o más estructuras casi en contacto (hueco menor de media celda). En ivor_abdominal alta, un tet entre la aorta, el pilar derecho y la v. coronaria se volteaba al arrancar (J −1,9); ahora no se voltea ninguno (J mín. 0,53). Se pierde menos del 4 % de tets en baja y menos del 0,2 % en alta/ultra. Hay prueba.
- **Inversiones con la punta:** las del informe de EndoAnat (J −1,3 en ultra) salían con una punta de 3 mm, 2,5 veces la de la aplicación. Con la punta real de 1,2 mm: J mín. 0,46 (ivor_abdominal ultra) y 0,25 (hemicolectomia_der ultra), sin inversiones.
- **TAMIS:** había tets invertidos permanentes en reposo en todas las calidades (J −5 a −14) que las pruebas no cubrían. Causas: la pared anterior (3 puntos) se doblaba como cuerda y cortaba la grasa del canal, y los bordes laterales altos quedaban libres. Ahora no queda ninguno en baja; en media/alta/ultra el J mínimo pasa a −0,3/−0,6 (unas decenas de tets entre más de 20.000, junto a la pared anterior). Sigue pendiente revisarlo.
- **Pelvis:** se declaran como contactos intencionados la bifurcación ilíaca externa/interna, el origen de los vasos obturadores y el uréter junto al lig. umbilical medial. `check_anatomy3d.py` y su prueba revisan ya todas las escenas de tejido.
- **Previews:** `make_previews.py` regenera también `preview_py3d.png`, `preview_pasos_tamis.png` y `preview_resumen.png`.
- **Referencias:** autores de Negoi 2018 (Sci Rep), Haywood 2017 (Tech Coloproctol) y StatPearls (conducto torácico y uréter) verificados.
### 1.3.1 (referencias verificadas)
- Citas de v1.3.0 comprobadas en línea (DOI, autores, páginas). Estaciones corregidas según la fuente: JES 3 → 3a (11.ª ed.), JSCCR 222 → 222-rt. Sin cambios de motor.
- **Revisión anatómica R3 (EndoAnat), comprobada con las fuentes:** 8a anterosuperior a la a. hepática común; 222-rt y 232 sobre sus arterias; v. gástrica izquierda junto a la AGI; pilar derecho en el margen derecho del hiato; ileocólica por detrás de la VMS (variante más frecuente, 55,1 %) y cólica derecha presente en el 72,6 %; ganglio 106recR y vago derecho; conducto torácico que cruza a la izquierda hacia T4 y tronco de la ácigos; zona no-go de Treitz y del borde inferior del páncreas para la ligadura de la VMI; gonadales que cruzan por delante del uréter.
- **Corrección de fallo:** en v1.3.0 el simulador 3D con tracker real se cerraba en el primer cierre de pinza (`GraspMonitor.update` con `T=None`). Está corregido y hay una prueba de regresión.
- **Pinza:** antirrebote de cierre de 80 ms y retención por oclusión de hasta 0,3 s; pasado ese tiempo el tejido se suelta (APROXIMADO). Python y web usan los mismos valores (`grasp.close_debounce_s` y `grasp.occlusion_hold_s` en el JSON compartido).
- **Tracking opcional, desactivado por defecto:** filtro One-Euro (`tracking.one_euro`, Casiez et al. CHI 2012) y apertura de mordazas independiente de la distancia (`tracking.jaw_scale_norm`, recalibrar con `j`). `roll_proxy` es solo visual.
- **Uniportal:** el choque de ejes mueve siempre la mano derecha, y el recuento de choques tiene histéresis de 0,1 s (APROXIMADO).
### 1.3.0 (Ivor Lewis y hemicolectomías D2)
- **Seis modos nuevos** (menú E–J): Ivor Lewis abdominal, torácico y anastomosis; hemicolectomía derecha e izquierda con disección D2; anastomosis ileocólica. Mismo motor XPBD, tracking, avisos junto a estructuras críticas, pasos guiados, puntuación e informe CSV.
- **D2 = ganglios pericólicos + intermedios (JSCCR).** Los principales (D3/CME) solo aparecen como contexto en los pasos, no como objetivo.
- Anatomía comprobada con `tools/check_anatomy3d.py`: sin conflictos; holgura mínima 1,0 mm. Posiciones y calibres APROXIMADOS (ver `docs/REFERENCES.md`).
- **Pendiente:** tubulización gástrica con grapadora; diferencia de calibre esófago/plastia e íleon/colon; vistas web 3D de los modos nuevos (los datos ya están en el JSON compartido). Órganos no modelados: estómago/curvatura menor, páncreas, AGD y porta (Ivor abdominal); VCI, cabeza del páncreas y tronco gastrocólico de Henle (hemicolectomía derecha); muñón de subclavia derecha (recurrente); plexo preaórtico en la raíz de la AMI; estación 252. No hay conmutador de variantes (ileocólica anterior o posterior a la VMS, cólica derecha ausente). Los elementos invertidos en reposo se corrigen en 1.3.2/1.3.3.
### 1.2.0 (realismo antes del primer uso)
- **Nudo que aproxima:** al bloquearse fija la forma de reposo de ambos cabos hacia la sutura. En la demo, la separación en los puntos pasa de ~7,5 a ~2 mm en delgado y de 9,7 a 1,8 mm en el cierre TAMIS. El informe y el HUD dan la separación antes y después.
- **TAMIS:** recto tubular (canal cóncavo, radio 4 cm APROXIMADO). HUD sin líneas de pelvis. Margen medido en el contacto 3D, comprobado con una prueba con la óptica a 0° y a 30°. Nuevo procedimiento `tamis_cierre`: cierre transversal del defecto con el motor de sutura (opción C del menú).
- **VATS:** el recurrente izquierdo rodea el cayado en 3D (caudal al ligamento arterioso, asciende por detrás). Comprobado con `tools/check_anatomy3d.py`, holguras de 0,8 mm o más.
- **Colores por tejido:** bronquio con anillos de cartílago y pared membranosa posterior; colon con serosa propia.
- **Fuerzas:** desgarro por punto de 4,6 N, VERIFICADO en intestino delgado humano (J Biomech Eng 2023). En colon y recto se reutiliza (APROXIMADO). El bronquio sigue en 8 N APROXIMADO: solo hay datos de anastomosis traqueal completa.
- `tools/make_previews.py` regenera las capturas `docs/preview_py3d_<modo>.png`. Siete procedimientos.
### 1.1.0 (primer uso sin desarrollador)
- Asistente de primer uso, autodiagnóstico con informe, preset por FPS medido, fallback 2D, lanzador Windows robusto (Python 3.10-3.12, venv, dependencias por hash, menú, CRLF), hoja ArUco imprimible, guía `docs/GUIA_PRIMER_USO.md`.
- Pasos guiados por procedimiento, pantalla de resumen con consejos, CSV de progreso. Tipos int32/f32 explícitos (CUDA/Vulkan). Verificado en CPU con Python 3.10 y 3.12 (sin GPU NVIDIA disponible aquí).
### 1.0.0 (hito 2, 3D)
- Nuevos procedimientos 3D en el mismo motor: VATS izquierda, TAMIS, VATS uniportal (sleeve bronquial) y anastomosis de colon.
- Capa de pared rectal (material propio), escision con margen lateral/profundo por sectores; colision 3D de ejes en el puerto unico.
- Nudo de cirujano (modelo de cierre hasta tension objetivo, deslizamiento del lazo simple).
- Diseccion en profundidad: el heightfield de la punta rasteriza los triangulos (los huecos ya no se "tapan" en mallas gruesas); avisos de energia limitados a 1/s por estructura.
- Limites (honestos): recto modelado como placa plana y sin cierre del defecto en TAMIS; el cayado se apoya en el suelo, asi que el recurrente cruza la ventana aortopulmonar por debajo del ligamento sin rodear el cayado en 3D; contacto bronquio-AP ~1,7 mm (intencionado); desgarro bronquial 8 N sin verificar; el nudo es un modelo de cierre (no geometria del nudo) y apenas mejora la aposicion porque los extremos estan fijados; el margen TAMIS se mide desde la punta del cauterio (con la optica oblicua, la pared interna del surco puede dar avisos); preset `baja` (CPU) con malla gruesa.
- Demos por procedimiento (`--demo DIR --proc ...`), pruebas `tests/test_sim3d_m2.py`, `tools/check_anatomy3d.py`, lanzadores con los 6 procedimientos.
### 0.9.0 (hito 1, 3D)
- Simulador 3D GPU: linfadenectomia pelvica + diseccion y anastomosis intestinal 3D (pared por segmento, borde mesenterico, hilo con tension, desgarro 6 N APROX., rotura de hilo 12,3 N USP).
- Revision R2 aplicada (d6aaa39); ganglio obturador 1 separado del nervio, AP separada del bronquio (VATS), filtro de calidad de tetraedros + suelo de masa (0 inversiones finales en alta/media/ultra).
- Lanzadores Windows/Linux, requirements-3d.txt, pruebas 3D.
### 0.7.0
- Seguimiento del hilo de sutura en el modo 1 (Python + Web): puntos hechos, centrado, espaciado, tension visual; paridad de informes.
### 0.6.0
- Tejido 2D deformable en el modo 6 (agarre/traccion/desgarro, ganglios moviles, limpieza con pinza abierta). La animacion demo ahora abre/cierra la pinza.
### 0.5.0
- Pinza abierta/cerrada con dos marcas por mordaza, histeresis y calibracion.
### 0.4.0
- Version web para iPad/escritorio (`web/index.html`, autocontenida): paridad con 0.3 (ver `FEATURES.md`), camara por getUserMedia con selector trasera/frontal/USB-C, controles tactiles grandes, diseno horizontal, modo Demo.
- Fuente unica de contenido `shared/endotrainer_data.json`; Python la carga (renders identicos pixel a pixel a 0.3.0). `config.yaml` solo ajustes de maquina.
- Tests de paridad (build obsoleto, modos/estructuras, geometria/hit-tests/alertas/diseccion JS vs Python) y tests JS en node.
### 0.3.0
- Tracking HSV de dos instrumentos (cian/verde) con suavizado, retencion breve, estelas, estado por mano y recorrido por mano; calibracion con clic (`k`).
- Modelo anatomico compartido (`core/anatomy.py`): vasos, nervios, ureter, bronquio, ganglios, margenes y zonas en coordenadas normalizadas; dibujo y hit-test usan la misma transformacion (`core/geometry.py`).
- Alertas de proximidad (aviso/critico), banner, contador de invasiones por estructura con enfriamiento.
- Alerta de choque de instrumentos en uniportal (umbral relativo al frame).
- Optica de 30°: bisel por pasos de 15°, bloqueo de horizonte, dial de reloj en el HUD; video, overlay, alertas y mascara usan una sola transformacion.
- Opacidad con +/-, reinicio de contadores con c.
- Modo 6 de diseccion linfatica interactiva (grasa virtual, metricas: % zona despejada, ganglios expuestos, tiempo, invasiones, recorrido); usable con raton; demo guionizada en `--render-all`.
- Resumen en `sessions/`: tecla e = JSON + PNG explicito; al salir = solo JSON por defecto (endurecimiento posterior a v1.3.11).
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
