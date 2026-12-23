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
| `geometria_instrumentos.json` | Medidas con vernier por instrumento: pivote-punta medido el 18 dic 2026 (tijera 19,3 mm, portaagujas 13 mm, Maryland 21,2 mm, grasper 21,2 mm); `collar_a_pivote_mm` pendiente (`null`). El portaagujas sustituye al gancho. |
| `etiquetas_comun.py` | Utilidades compartidas y definición de los puntos clave. |

## Puntos clave (orden fijo)

`punta`, `pivote`, `mordaza_A`, `mordaza_B`, `vastago_1`, `vastago_2`. Visibilidad COCO: 0 sin etiquetar, 1 oculto pero inferido, 2 visible.
Con la mordaza abierta, `punta` es el punto medio de las puntas de las dos mordazas. El cuarto instrumento es el portaagujas (sustituye al gancho, que Oswaldo no tiene).
`mordaza_A` es la del lado +perpendicular al eje mirando hacia la punta.

## Uso

```
python tools/ml/grabar_dataset.py
python tools/ml/autoetiquetar.py ml_capturas/20261218/*.avi --salida ml_trabajo/etiquetas --paso 3
python tools/ml/a_coco.py ml_trabajo/etiquetas ml_capturas/20261218/*.avi --salida ml_trabajo/dataset --enmascarar 0.5 --yolo
```

Para videos externos (no grabados con `grabar_dataset.py`) añade `--desidentificado` a los dos últimos comandos, solo
después de desidentificarlos (ver «Videos de pacientes»).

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

## Privacidad y salidas (1.3.73, revisión de seguridad)

- **Salidas privadas.** Las tres herramientas crean sus carpetas con `endotrainer/core/storage.py` (0700 en Linux) y sus
  archivos con creación exclusiva y 0600; no siguen enlaces simbólicos ni junctions. En Windows no hay permisos POSIX:
  deja las salidas **dentro de tu carpeta de usuario** (`C:\Users\<usuario>\...`), cuya ACL solo deja entrar a tu usuario,
  SYSTEM y Administradores.
- **Dónde escribir.** `--salida` puede ser cualquier carpeta fuera del repositorio. Dentro del repositorio solo se acepta
  `ml_capturas/`, `ml_trabajo/`, `ml_dataset/`, `datasets/` o `labels/`, que git ignora. El repositorio es público: no
  copies videos, cuadros ni etiquetas a otras carpetas del proyecto.
- **ID neutro.** Cada video recibe un ID `caso_0001`, `caso_0002`... y solo ese ID aparece en nombres de archivos, JSONL,
  COCO, YOLO, resumen y mensajes. `ml_trabajo/etiquetas/casos.json` guarda la huella SHA-256 de cada video (no su nombre)
  para que `a_coco.py` encuentre sus etiquetas y para que repetir el etiquetado use el mismo ID. `a_coco.py` debe recibir
  los mismos archivos de video que se etiquetaron (si el video se vuelve a codificar, cambia la huella).
- **Videos externos.** Las tomas grabadas con `grabar_dataset.py` llevan `"origen": "grabar_dataset"` en su JSON y se
  procesan igual que antes. Cualquier otro video (por ejemplo, de laparoscopia real) se rechaza salvo que se pase
  `--desidentificado`, que confirma que ya se desidentificó como se explica abajo.
- **Configuración.** `autoetiquetar.py` ya no lee un `config.yaml` que esté en la carpeta del video (una USB, por ejemplo).
  Usa `--config archivo.yaml` o, si de verdad quieres el de al lado del video, `--config-junto-al-video`.
  `resumen.json` anota el nombre y el SHA-256 del config usado.
- **Grabación.** Si el nombre de una toma ya existe se añade `_1`, `_2`... (nunca se sobrescribe). Si la cámara se pierde
  o se pulsa Ctrl+C a mitad de una toma, se guarda su JSON con `"interrumpida": true`.

- **Origen declarativo (1.3.74).** Una toma cuenta como grabación propia solo si el JSON **con el mismo nombre junto al
  AVI** tiene la estructura completa que escribe `grabar_dataset.py` y el `avi_sha256` que esa herramienta guarda al
  terminar coincide con el SHA-256 del AVI. `--meta` ya no sirve como prueba de origen (sigue leyendo los instrumentos).
  Aun así es una comprobación **declarativa**: no impide que alguien fabrique ese JSON, y la responsabilidad de
  desidentificar cualquier video de pacientes es de quien ejecuta las herramientas.
- **Tomas anteriores a 1.3.73** (sin `origen`): se aceptan como propias si están dentro de `ml_capturas/`, su nombre sigue
  el patrón `<bloque>_<izq>-<der>_<HHMMSS>` y su JSON tiene la estructura antigua. Fuera de `ml_capturas/` piden
  `--desidentificado`.
  Desde 1.3.75 (Sec H-3) solo cuentan como antiguas las tomas **anteriores al 18 dic 2026** (fecha `fecha` del
  JSON; si falta, fecha de modificación del AVI). Una toma antigua con fecha posterior, o un video externo colocado en
  `ml_capturas/` con ese nombre y un JSON antiguo copiado, pide `--desidentificado`. Sigue siendo declarativo: la fecha
  del JSON se puede editar.
- **Carpetas existentes.** Si la carpeta de salida ya existía, es tuya y otros usuarios podían listarla, se pone 0700
  (solo esa carpeta); si no se puede, aparece un aviso.
- **Video inexistente.** Si un video no existe o no se puede leer, la herramienta termina con «no se pudo leer el video N»,
  sin mostrar la ruta ni el nombre.

## Comprobar que no se publican datos (opcional)

`tools/check_sin_datos.py` revisa los archivos preparados para commit y rechaza videos (`.avi .mp4 .mov .mkv .wmv .m4v
.mpg .mpeg .mts .m2ts .webm`, y `.dcm`), etiquetas `.jsonl` e imágenes fuera de `docs/`, `screenshots/` y
`tools/aruco_placa/`. `--todos` revisa todos los archivos versionados. Desde 1.3.75 también rechaza comprimidos
(`.zip .7z .tar .gz .tgz .bz2 .xz .rar`) y arrays `.npy .npz`, incluye cambios de tipo (`T`), rechaza argumentos
desconocidos y termina con código 2 si git falla (no da por bueno lo que no pudo revisar).

Para usarlo como hook `pre-commit` local (opcional; los hooks no se versionan en `.git/hooks`):

```
git config core.hooksPath tools/hooks
```

En Linux o macOS, si git no lo ejecuta: `chmod +x tools/hooks/pre-commit`. Para quitarlo: `git config --unset core.hooksPath`.

`core.hooksPath` **sustituye** a `.git/hooks`: si tenías otros hooks locales allí (por ejemplo `commit-msg`), dejarían de
ejecutarse; cópialos a `tools/hooks` solo si quieres versionarlos, o no actives esta opción. El hook busca el intérprete
en `.venv`, luego `python3`, `python` y `py`; si no encuentra ninguno, muestra un aviso y bloquea el commit.

## Videos de pacientes

Las herramientas están pensadas para grabar el **box-trainer** con tu propia cámara. Si algún día se usan videos reales
de laparoscopia:

1. **Permiso antes de usarlos.** Confirma con el IMSS el permiso institucional y, si aplica, el consentimiento del
   paciente o la aprobación del comité de ética/investigación. Usa solo videos cuya cesión lo permita.
2. **Desidentifica fuera del repositorio**, en una carpeta privada:
   - Renombra la copia con un ID neutro.
   - Quita los metadatos del contenedor sin recodificar:
     `ffmpeg -i entrada.mp4 -map 0 -map_metadata -1 -map_chapters -1 -c copy salida.mp4`
   - Quita el audio (las voces pueden identificar): añade `-an`.
   - Revisa la imagen: recorta o tapa las franjas o esquinas donde la torre graba nombre, expediente, fecha u hospital
     (`ffmpeg -vf crop=...` o una máscara negra fija) y revisa a mano una muestra de cuadros.
   - Después ejecuta `autoetiquetar.py` y `a_coco.py` con `--desidentificado`.
3. **Guarda los datos fuera del árbol de git**, en una carpeta privada o cifrada (BitLocker), con respaldos también
   cifrados. Los cuadros, máscaras, vistas previas y etiquetas son datos de pacientes igual que el video.
4. **Nada en la nube:** ni Ultralytics HUB, ni wandb, Comet, Roboflow, Google Drive o Colab. CVAT o Label Studio solo en
   instalación local. Si se entrena con Ultralytics (fuera del repositorio), desactiva antes su telemetría, la
   sincronización y HUB (`yolo settings`).
5. **Pesos del modelo:** no los publiques ni compartas sin revisar la licencia y la privacidad.

## English notes

`tools/ml` contains dataset recording and ArUco/sleeve auto-labeling tools for the planned instrument keypoint tracker.
They depend only on OpenCV, NumPy and PyYAML, never import ultralytics, and export framework-neutral COCO keypoints.
They do not change the simulator or any configuration file.

Since 1.3.73 the ML tools write private outputs, refuse output folders inside the repository that git does not ignore,
name outputs with neutral case IDs, and require `--desidentificado` for videos not recorded with `grabar_dataset.py`.
