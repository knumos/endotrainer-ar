# Perfil 1.3.71 — diagnóstico de la sesión del 15 dic 2026

Sesión analizada: `20261215_113706_1` (colecistectomía, preset ultra, 1.3.70, LOQ).
Este documento revisa, punto por punto, el diagnóstico de Oswaldo contra el código y explica qué se implementó.

**Regla de esta versión:** todo comportamiento nuevo va detrás de una bandera **APAGADA** por defecto. Con las banderas apagadas, el resultado es idéntico bit a bit a la 1.3.70: el golden no cambia y el contexto apagado tampoco.
Las banderas se encienden juntas con `perfil_171: on` en `config.yaml`, y solo aplican con el contexto de la colecistectomía. Una clave explícita de `config.yaml` siempre manda.
**Encender el perfil por defecto lo aprueba Oswaldo.**

Solo dos cosas cambian lo que ya hay por defecto:
- **4.2**, un texto de consejo.
- **El arreglo de `render_skills`**, un bug que antes tumbaba la pantalla.

## Veredicto por punto del diagnóstico

| Punto | Veredicto | Qué se hizo |
|---|---|---|
| 1.1 La intención cancela casi todos los cierres | **Ajustado** | La causa no es solo el salto de la fusión. En la repetición, la mano derecha casi siempre ya estaba en `fusion` antes de cerrar, y la deriva fue gradual (~75 px en 0.3 s): coincide con agarrar y tirar a la vez. Arreglo: `grasp.intencion_plano` mide el desplazamiento solo en XY; `intencion_estable_frames` re-ancla la referencia los primeros N cuadros; `intencion_s` 0.10 y `intencion_mov_mm` 10. |
| 1.2 El agarre blando del Maryland suelta lo único que entró | **Implementado (ajustado)** | El perfil usa `blando_radio_frac` 1.0, `blando_particulas_frac` 0.85 y `blando_suelta_stretch` 1.80. **`blando_suelta_s` se queda en 0.1:** con 0.25 había 6 desgarros, con 0.1 hay 3 (4 sueltas en lugar de desgarros). |
| 1.3 `roma_tunel` borra grasa mientras se espera la intención | **Correcto, implementado** | `clear.roma_espera_intencion`: no hace túnel mientras la mano está en intención. `roma_tras_cierre_s` 0.35 añade una espera tras cerrar. `roma_abre_cooldown_s` 0.35 evita aperturas repetidas. `roma_empuje_mm` 2.5. |
| 1.4 Tirones de 100-270 ms en `tejido_paso` | **Causa equivocada; arreglo distinto** | La superficie ya usaba la ruta rápida (bincount). El costo real está en `XPBDSolver.home_desconectar`: re-etiqueta los componentes conexos completos tras cada baja de tetra (~60 ms en el box, ~90 ms en la LOQ). Nueva bandera `fisica_perf.home_local: on`: si los vértices vivos de los tetras retirados siguen conectados (BFS local con presupuesto), se salta la re-etiquetación y la máscara de home queda igual. `_propagar` no se tocó. |
| 2.1 Cuesta sujetar la vesícula | **Correcto, implementado** | Confirmado en el código: `agarre_max_paso_mm` no se usaba, la zona de agarre excluía u 0.35-0.6, `try_grasp` solo se intentaba en el cuadro del cierre, DepthSnap caía en la grasa y `frame_from_vision` solo miraba `tissue.grab`. Banderas en `vesicula`: `agarre_cuerpo`, `agarre_radio_mm` 11, `agarre_reintento_s` 0.15, `plano_agarre` y `snap` (intersección rayo-caparazón). |
| 2.2 La vesícula se arranca entera del lecho | **Correcto, implementado** | El agarre era cinemático y rígido. Nuevas banderas: `agarre_correa_mm` 3.5; `suelta_exceso`, que suelta la pinza antes de romper una unión o estirar de más, con el aviso "TRACCIÓN EXCESIVA · AGARRE LIBERADO"; y `union_traccion_max_pct` 10, que pone un tope al porcentaje de uniones que se rompen por tracción sin energía. |
| 3.1 `_occ_region` incluye el bbox del contexto | **Correcto (con test)** | `oclusion_pinza.region_sin_contexto` |
| 3.2 Hoja sombreada y viñeteo leídos como pinza oscura | **Plausible, implementado** | `nucleo_oscuro` añade una pasada de núcleo: el oscuro solo cuenta cerca de la punta (`nucleo_frac` 1.1, `umbral_oscuro_nucleo` 0.45). `sin_eje_sin_vastago`: si no hay eje, no se dibuja vástago en el oclusor. |
| 3.3 Los cuadros ArUco 3D se desfasan | **Implementado** | `aruco_2d` usa las esquinas 2D detectadas (`reg.last`) con dilatación y una caché de 3 s. |
| 4.1 La sombra de contacto no recibe las herramientas | **Correcto, implementado** | `sombra.pinza_real` pasa a la sombra la posición y el eje de las puntas reales (máximo 2). **No se dibuja ningún instrumento**: la sombra analítica de la herramienta se apaga (shV = 0) y el AO no usa cápsulas de instrumento. |
| 4.2 Consejo obsoleto en el resumen | **Correcto, implementado (cambia el defecto)** | Con `vaso_proc` activo (no legacy), el consejo pasa a ser "Control vascular … 2 clips proximales" con la nota de `nota_no_simulado_vaso_proc`. Es un cambio de texto **visible por defecto** con el contexto. |

### Arreglos extra (aprobados por Oswaldo)

- **`entrenamiento_ui.render_skills`** fallaba con `UnboundLocalError` (`snt`) cuando un drill no tenía siguiente nivel. El bloque quedó indentado dentro de `if sn.get("siguiente"):`.
- **Medalla "Circuito completo"**: ahora dice "completa los N drills", con N tomado de `drill_ids()` (hoy 13).
  "Pulso firme" (5 drills seguidos sin errores) es una racha de 5 y se dejó igual.

## Repetición de la sesión en la LOQ

Condiciones: ultra, CUDA, 4356 pasos, repetición del JSONL y misma trayectoria de manos.

Columnas:
- **a0**: 1.3.70 sin tocar.
- **a**: 1.3.71 con los valores por defecto.
- **b**: `perfil_171: on` (valores finales).

| Métrica | a0 | a | b | Objetivo |
|---|---|---|---|---|
| Agarres de grasa | 4 | 4 | **8** | ≥ 5 |
| Agarres de vesícula | — | 4 | **11** | — |
| Intenciones canceladas | 11 | 11 | **0** | ≤ 2 |
| Sueltas blandas | 2 | 2 | 4 (en lugar de desgarros) | solo en tirones reales |
| Desgarros | 1 | 1 | 3 | — |
| Estiramiento máx. | 7.89 | 7.89 | 6.01 | — |
| Lecho disecado sin energía | 29.1 % | 29.1 % | **0 %** | ≤ 10 % |
| Perforaciones | 1 | 1 | **0** | — |
| Uniones rotas | 53 | 53 | **0** | — |
| Paso medio / p95 (ms) | 48.6 / 64.9 | 47.6 / 64.4 | 43.9 / 59.0 | p95 < 20 (en vivo) |
| Pasos > 60 ms | 479 | 402 | 205 | — |

- Las métricas de **a** coinciden con **a0**: las banderas apagadas no cambian nada.
- En la repetición, **b** registra además 8 liberaciones de vesícula por exceso de tracción, 41 atajos de `home_local`, 20 aperturas y 13 túneles romos.
- **Desgarros en b:** ocurren con la pinza izquierda (grasper) a t ≈ 19, 91 y 227 s. En la repetición, la mano sigue la trayectoria grabada sin retroalimentación: sigue tirando aunque el agarre ya no sea el mismo que en vivo. Hay que confirmarlo en vivo.
- **El objetivo p95 < 20 ms NO se cumple en la repetición.** En la LOQ, el paso base de la repetición ya cuesta ~44 ms, porque incluye la reconstrucción de la superficie y la sincronización. En vivo, `tejido_paso` promedió 27.7 ms.
  `home_local` reduce los picos (pasos > 60 ms: 479 → 205), pero no basta para un p95 de 20 ms. Hay que medirlo en vivo con `perfil_171: on`.

## Para encender por defecto (requiere aprobación de Oswaldo)

1. Poner `perfil_171` encendido por defecto con el contexto: `perfil_171_contexto_defecto: true` en `shared/sim3d_contexto.json`.
2. También se pueden aprobar los bloques por separado (`grasp`/`clear`, `vesicula`, `oclusion_pinza`, `sombra.pinza_real` y `fisica_perf.home_local`) con claves explícitas.

Antes de encenderlo conviene una sesión en vivo para revisar los desgarros con el grasper y el p95 real de `tejido_paso`.
