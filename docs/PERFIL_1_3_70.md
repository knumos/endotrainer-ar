# v1.3.70 - perfil de uso real (colecistectomia con contexto)

Aprobado por Oswaldo el 14 dic 2026 (18:21 y 18:23). Todo va ENCENDIDO por defecto SOLO en la colecistectomia con el contexto encendido
(`shared/sim3d_contexto.json` -> `contexto_cfg.perfil_170_contexto_defecto`). Contexto apagado = golden 1.3.69. Una clave explicita de
`config.yaml` siempre gana; `perfil_170: off` apaga todo el perfil.

| Pieza | Clave | Defecto con contexto |
|---|---|---|
| Vasos vivos + clip | `sim3d_gpu.vaso_proc {on, legacy}`, `sim3d_gpu.clip.on` | on / legacy false / on |
| Resbalon del tejido | `sim3d_gpu.grasp.slip` | true |
| Proxy de contacto | `sim3d_gpu.proxy {on, elastico_criticas_mm 0.5, elastico_organos_mm 2.5, max_empuje_mm 25}` | on |
| Sombra de contacto sobre organos | `sim3d_gpu.sombra.contexto_altura` | true (intensidad 0.45 igual) |
| Histeresis de profundidad | `tracking.depth.snap_histeresis` (+ `snap_hold_mm` 9, `snap_soltar_frames` 6) | true |
| One Euro en la punta | `tracking.one_euro {min_cutoff 1.0, beta 0.05, d_cutoff 1.0, min_cutoff_apertura 6.0, beta_apertura 0}` | on |
| Apertura de mordazas normalizada | `tracking.jaw_scale_norm` | true |
| Vision en hilo aparte | `tracking.vision_worker` | on |
| Salida GPU | `display.backend` | glfw (cae a OpenCV si glfw falta o falla) |
| Calibracion automatica de mordazas | `tracking.jaw_auto {enabled, warmup_s 6, adapt 0.02}` | on |

## Proxy de contacto
`p_raw` (lo que ve la camara) -> `p_tool`: la punta se empuja fuera de las estructuras criticas (no-go) y de los organos solidos/huecos
del contexto (higado, duodeno...), deslizando tangencial; penetracion elastica limitada. Agarre, diseccion, energia y ligadura usan
`p_tool`; las alertas, el contacto con organos y el puntaje usan `p_raw` (el puntaje no se vuelve mas laxo). Una mano que sujeta tejido
no se toca. No se dibuja ningun instrumento (la pinza virtual no vuelve en ninguna forma). Informe: `proxy` (frames, empuje maximo/medio, ms).

## Calibracion automatica de mordazas
Observa la apertura con dos cintas visibles (normalizada con jaw_scale_norm). Tras `warmup_s` de observacion fija los umbrales
(cierre/apertura = c + frac x (o - c), con las fracciones de `grasp`), y despues se adapta lento. Guarda `auto_mordazas` en
`calibracion_pinzas.json`. La calibracion manual (tecla `c`) manda: esa mano deja de ajustarse. Una calibracion manual guardada en otras
unidades (sin jaw_scale_norm) se ignora con aviso y la automatica toma el relevo.

## Lo que debe hacer Oswaldo
1. En su `config.yaml` borrar (o cambiar) las lineas que fijan el valor viejo: `display.backend: opencv`, `tracking.vision_worker: false`,
   `tracking.jaw_scale_norm: false` (y `tracking.smoothing`, que One Euro ignora). Al arrancar, la consola avisa cuales estan fijadas.
2. Recalibrar las mordazas una vez con `c` a la altura de trabajo.
