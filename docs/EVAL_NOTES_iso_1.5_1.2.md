# Endotrainer — build aislado de evaluación `iso-1.5-1.2-eval`

**No es una versión publicada.** Base: v1.3.33 (`b04d0fa`), no la rama de rendimiento v1.3.34. `__version__`
sigue en 1.3.33 y no hay changelog ni tag de release. El diff contra v1.3.33 contiene solo dos cambios, cada uno
en su commit:

| Commit | Cambio | Para |
|---|---|---|
| `b8fa071` | **1.2**: normales por vértice del tejido calculadas en un kernel Taichi | EndoPhys |
| `be91000` | **1.5**: VisionWorker, la visión corre en un hilo dedicado | EndoSec |
| (tag) | este documento (`EVAL_NOTES.md`) | — |

Para revisar cada uno por separado: `git show b8fa071` y `git show be91000`.

---

## 1.2: normales en el kernel Taichi (`fisica_perf.normales_kernel`)

**Qué cambia**
- `endotrainer/sim3d/xpbd.py`: `XPBDSolver.vertex_normals(F)` y el kernel `_normals_k`. Lee directamente el campo
  `self.x` del solver. Cada hilo calcula un vértice (gather) a partir de un CSR vértice→caras, construido en el
  host **solo cuando cambia la superficie** (`F` se cachea por topología). No hay atómicos ni dos hilos escribiendo
  el mismo vértice. Cada vértice suma sus caras en el mismo orden que `np.bincount` de v1.3.33. La acumulación es
  f64 en CPU/CUDA y f32 en Vulkan/Metal, porque ahí f64 no está garantizado.
- `endotrainer/sim3d/render_gl.py`: `LapRenderer._normales()` usa el kernel si el flag está on y el tejido expone
  `solver.vertex_normals` (Tissue3D y Anastomosis3D). Si no, usa `render_gl.vertex_normals` de v1.3.33. Si el
  kernel lanza una excepción, avisa una vez y vuelve a la CPU.
- `fisica_perf.py`: nuevo kill switch `normales_kernel`, **on en este build**. El default de la línea publicada lo
  decide Phys.
- Física, umbrales, eventos y puntuación: sin cambios. Las normales solo se usan para el render.

**Resultados en la caja (CPU x64 + llvmpipe)**
- Comparado con las normales de CPU de v1.3.33: **idénticas bit a bit**. Se probó pelvis y anastomosis, en reposo,
  con agarre y después de un cambio de topología. Con el flag on/off la imagen renderizada también es idéntica bit
  a bit.
- Con el camino f32 forzado en CPU (equivalente a Vulkan), preset ultra: max|Δn| = 2.5e-6 en pelvis y 1.8e-7 en
  anastomosis. El test exige < 1e-5.
- Tiempo, preset ultra (pelvis 26 654 vértices / 21 132 caras): **2.0 → 0.24 ms** por frame. Anastomosis:
  1.27 → 0.21 ms. Con preset test (malla mínima) es igual o un poco más lento por el overhead de lanzar el kernel.

**Qué debe revisar Phys**
1. **Numérica en GPU (CUDA/Vulkan):** en la caja no hay GPU, así que el camino CUDA f64 y el Vulkan f32 no están
   medidos en hardware real. Corre `python -m unittest -v tests.test_normales_kernel` en el PC con NVIDIA
   (ENDO_BACKEND=cuda y vulkan). En GPU el test exige < 1e-5, no bit a bit.
2. `fast_math` de Taichi (activo por defecto) puede contraer `a*b - c*d` en FMA en GPU. En CPU no cambió nada;
   confirmar en GPU.
3. Vértices interiores o sueltos (sin caras): la normal es (0,0,0), igual que en v1.3.33. La cota de caras es
   4 × n_tets. Si se excede lanza una excepción y se usa la CPU.
4. Ganancia real: la lectura `nrm.to_numpy()` (n×3 f32) sigue pasando por el host porque no hay interop CUDA-GL.
   Medir con `perf_bench_windows.bat` / `tools/perf_bench.py --fisica-perf normales_kernel=on|off`; la etapa de
   CPU es `cpu_normales` con `--gl-timers`.
5. Con `solape_gpu=on`, el kernel lee `self.x` después del paso. Taichi ordena los kernels, pero conviene
   confirmar que no aparecen normales del paso anterior.

---

## 1.5: VisionWorker, visión en un hilo dedicado (`tracking.vision_worker`)

**Qué cambia**
- `endotrainer/tracking/vision_worker.py` (nuevo): `VisionWorker` (hilo `vision`, daemon) y `live_frame_worker`.
  El pipeline tiene profundidad 1: `exchange(job_N)` espera el resultado de `job_{N-1}`, entrega `job_N` al hilo y
  devuelve N-1. El hilo principal hace física (Taichi), render (el contexto GL vive en este hilo) y HUD del frame
  N-1, mientras el hilo de visión procesa el N.
- `endotrainer/sim3d/app3d.py`: `Sim3D.frame()` se divide en `vision_stage()` y `frame_from_vision()`.
  - `vision_stage` incluye reescalado, pose ArUco de la hoja, tracker de color, collar, GraspMonitor, calidad de
    tracking y eje del vástago.
  - `frame()` llama a las dos partes en el mismo hilo (camino secuencial: demos, bench, tests, `vision_worker: off`).
  - Con `vision_worker: on` (default en este build), `run_live` usa el hilo. El bucle pasó a `_run_live_loop` y el
    hilo se detiene en un `finally` antes del informe final. `tracking_report()["vision_worker"]` registra
    enviados, devueltos, timeouts y ms.
- `config.yaml.example`: `tracking.vision_worker: on`.

**Diseño de concurrencia (lo que debe revisar Sec)**
- **Un solo escritor.** El estado vivo de tracker, registrador ArUco, GraspMonitor, TrackingQuality, ShaftEstimator
  y contadores de tracking solo se escribe en `vision_stage`, que toma `sim.vision_lock` (RLock).
- **Lectores en el hilo principal, todos con el mismo lock:** HUD, panel GL, overlay de depuración (`d`), registro
  de la grabación (`frame_record`), teclas `r` (reinicio) y `j` (informe).
- **Datos por frame.** Áreas, collar, entrada del vástago, estado de cierre de la pinza (para la profundidad
  monocular), `raw` reescalado, `now`, R/tv y meta de grabación viajan en un dict NUEVO por frame. El traspaso se
  hace bajo la Condition del worker. `frame_from_vision` no lee el GraspMonitor vivo para la física. El ratón se
  copia en el job.
- **Garantías del worker:** cada job produce exactamente un resultado, que se devuelve una sola vez y en orden
  (`seq`). Una excepción en el hilo se re-lanza en el principal en el siguiente `exchange`. Si un job no termina en
  2 s, `exchange` devuelve None y **no acepta** el job nuevo. `stop()` hace join con timeout y el hilo es daemon.
- **Guardia de cámara y puntuación en pausa (1.3.12):**
  - Sin frame fresco no se envía nada ni se simula; se muestra la imagen congelada con el aviso "PUNTUACIÓN EN PAUSA".
  - El primer frame y los timeouts no se puntúan.
  - `ScoringClock` no cambia: cada frame se simula con el `now` que tenía al capturarse.
- **Riesgos a mirar:**
  1. El HUD del frame N lee el estado del tracker o grasp que puede corresponder ya al N+1. Es coherente (por el
     lock) pero puede ir un frame adelantado. Afecta solo al texto; la física usa los datos del propio frame.
  2. Teclas de cámara virtual (`[ ] , . + - v`): asignaciones simples de atributos que el hilo de visión lee sin
     lock (son atómicas bajo el GIL).
  3. `stage_ms`: las claves de visión se crean desde el hilo. Las iteraciones del principal (grabación, informe)
     van bajo el lock; `_hud` también.
  4. El frame enviado al hilo no se modifica en el principal (render y grabación solo lo leen). Verificar que nadie
     pinte sobre `raw`.
  5. Latencia: el overlay va **+1 frame** respecto a la cámara. Hay que valorarlo en el simulador real.
  6. **GIL:** Taichi en CPU, moderngl y la mayor parte de la lógica Python no liberan el GIL. OpenCV sí (ArUco,
     inRange y morfología). En la caja la ganancia fue modesta: preset baja 1280×720, ArUco por frame más color,
     **58.5 → 54.6 ms/frame (−7 %)**. En el PC con CUDA (kernels asíncronos) debería solaparse más. Hay que
     medirlo allí.
     El `vision_ms` del informe incluye las esperas de lock y GIL.

**Resultados**
- Sim3D real (tracker de color, GraspMonitor y XPBD) con 40 frames sintéticos en los que la pinza baja, cierra,
  arrastra y abre. Con el hilo, la física recibe **las mismas puntas y pinzas, y da posiciones idénticas bit a
  bit** al camino secuencial, desfasadas un frame. Se puntúan exactamente 40 frames, cada uno con su meta.
- Las pruebas del hilo pasan: arranque y parada, orden, excepción, timeout, parada con un job en curso, coherencia
  del buffer bajo el lock en 3000 lecturas concurrentes y guardia de cámara.

---

## Cómo correrlo
```
# 1.2 y 1.5 vienen activados. Para A/B en config.yaml:
sim3d_gpu: {fisica_perf: {normales_kernel: off}}     # 1.2 off -> normales de CPU de v1.3.33
tracking: {vision_worker: off}                       # 1.5 off -> vision secuencial (v1.3.33)
run3d_windows.bat                                    # igual que siempre
python -m unittest -v tests.test_normales_kernel tests.test_vision_worker
```

## Validación
Se validó módulo por módulo (`python -m unittest -v tests.<modulo>`, venv py310, CPU x64 + llvmpipe) sobre un
`git archive` del commit probado (`be91000`, código idéntico al tag) y sobre la base `b04d0fa`. El commit del tag
solo añade este archivo.

| | `b04d0fa` (v1.3.33) | `be91000` (este build) |
|---|---|---|
| Módulos | 64 | 66 (+ `test_normales_kernel`, `test_vision_worker`) |
| Pruebas ejecutadas | 623 | 642 |
| Módulos OK | 61 | 63 |
| Módulos con fallo | 3 | 3 (los mismos) |

En las dos ramas fallan **exactamente las mismas 4 pruebas**. Son fallos que ya existían y vienen del entorno
headless de la caja; no son regresiones:
- `test_firstuse::TestPresetYFallback::test_fallback_2d_si_el_3d_no_importa` (ERROR)
- `test_perf_3d::HudRegions::test_hud_draws_panel_and_text_with_bounded_cache` (FAIL)
- `test_r11_tamis_pared_anterior::TestTamisAvisoHUD::test_aviso_en_hud_tamis` / `test_sin_aviso_en_pelvis` (ERROR)

Los dos módulos nuevos pasan: `test_normales_kernel` 7/7 y `test_vision_worker` 12/12. También pasan las pruebas
de render byte a byte contra los golden (`test_render_d_off` y otras), `test_fisica_perf`, `test_security`
(guardia de cámara) y `test_camera_capture`.
Extras sobre el commit probado: JS `node --test` 33/33, `tools/build_web.py --check` OK (web al día) y
`tools/check_anatomy3d.py` OK.
No se probó en GPU real (en la caja no hay CUDA ni Vulkan): queda pendiente para Phys y Sec en el PC.

---

## Cambios de seguridad aplicados (Sec) — tag `iso-1.5-1.2-eval2`

Sec aprobó `iso-1.5-1.2-eval` **con cambios**. Se aplicaron los cuatro (H4 incluido) en commits nuevos sobre `c11819e`:
`9394a94` (H1–H3) y `26206d5` (H4). Diff incremental: `git diff c11819e iso-1.5-1.2-eval2`. Con
`tracking.vision_worker: off` y `normales_kernel: off` la salida sigue idéntica a v1.3.33. En secuencial el lock nunca
está disputado, no se toma instantánea y el informe/cierre siguen el mismo orden.

| Item | Archivo | Qué cambió |
|---|---|---|
| **H1** (bajo) | `core/recorder.py`, `sim3d/app3d.py`, `tracking/vision_worker.py` | `frame_snapshot()` separa los campos de tracking de `frame_record` (misma salida JSON y mismo orden de claves). Con el hilo y la grabación activa, `live_frame_worker` marca el job con `record`; `_vision` toma la instantánea (blobs, apertura, mordazas, held, pinza, holding, aruco y los ms de visión de ESE frame) y la pasa en `vis`. El registro (`_log_rec_frame`) usa esa instantánea, ya no el tracker/grasp vivo del frame N+1. |
| **H2** (bajo-medio) | `sim3d/app3d.py` | `Sim3D.try_vision_lock()` = `acquire(timeout=VISION_LOCK_TIMEOUT_S)` (0.25 s). Se aplica en HUD/panel GL/overlay `d`, registro de la grabación, tecla `r` (`_key_reset`) y tecla `j` (`_key_report`). Si un job de visión retiene el lock: se omite el paso, se suma en `tracking.vision_worker.lock_omitidos` y aparece un aviso de 2 s en pantalla ("VISION OCUPADA: … omitido"; el HUD omitido pone "HUD OMITIDO: VISION OCUPADA"). Si se omite una línea del JSONL, sus eventos pasan a la siguiente. |
| **H3** (bajo) | `sim3d/app3d.py` | El cierre de `run_live` está en el `finally` (`_live_teardown`): parar el hilo, `cam.on_frame=None` + `rec.stop()`, cerrar el CSV de pasadas, informe final y `cam.release()`, en el orden de v1.3.33. Cada paso corre aunque falle otro. Con una excepción ya en curso (p. ej. `VisionWorkerError`) solo avisa, para no taparla; en la salida normal re-lanza el primer error al terminar. El informe final (`_final_report`) se escribe normal si el hilo terminó; si no, bajo `vision_lock` con timeout de 2 s; y si tampoco se consigue el lock, se escribe `save_report(..., incomplete=motivo)`: un JSON mínimo `*_incompleto.json` con `"incompleto": true`, que no lee tracker/grasp/registrador y no añade fila a `progreso.csv`. |
| **H4** (opcional) | `sim3d/xpbd.py` | `vertex_normals`/`_nrm_topology` validan explícitamente forma (m,3), tipo entero y `0 <= F < n` **antes** de convertir a int32 (un int64 grande no puede envolver). La caché del CSR se invalida por **contenido** de F (`array_equal` contra una copia), no por identidad: una F mutada en sitio reconstruye el CSR; una F nueva con el mismo contenido no. Un error lanza `ValueError` y el render vuelve a la CPU (fallback existente). |

**Pruebas nuevas**
- `tests/test_sec_fixes_iso.py` (14).
  - H1: la instantánea da la misma línea que el estado vivo. El registro usa la instantánea y los ms de visión.
    Sim3D real con el hilo: en 30 frames cada línea JSONL tiene índice, tiempo y datos de tracking del mismo frame
    (comparados con el camino secuencial), y la prueba comprueba que el estado vivo iba un frame por delante.
  - H2: con el lock retenido por otro hilo, HUD, registro y teclas r/j vuelven enseguida, avisan y no se bloquean.
    Sim3D real: `frame_from_vision` no se bloquea con el lock retenido.
  - H3: orden de cierre; cierre completo con excepción (sin taparla, o re-lanzada después en la salida normal);
    `run_live` llama al cierre en el `finally`; hilo sin terminar → informe bajo lock; lock atascado → informe
    incompleto; el informe incompleto no lee el tracking.
- `tests/test_normales_kernel.py` (+2, H4): índices fuera de rango (n, −1, 2³³, float) → `ValueError` y la caché
  queda sana. Caché por contenido (mutación en sitio reconstruye; misma F copiada no).

**Resultados** (módulo por módulo sobre `git archive` de `26206d5`, venv py310): 67 módulos y 658 pruebas. Fallan
exactamente las mismas 4 pruebas preexistentes de arriba. `test_sec_fixes_iso` 14/14, `test_normales_kernel` 9/9,
`test_vision_worker` 12/12, `test_grabacion_sesion` 37/37, `test_security` 11/11 y `test_camera_capture` 7/7, también
en `.venv_gpu`.
Pendiente en el PC con NVIDIA: H4 en CUDA/Vulkan (la validación es en host; el kernel no cambió) y medir el coste de
H2/H1 con el hilo (instantánea solo con grabación activa; `array_equal` de F ≈ decenas de µs por frame).
