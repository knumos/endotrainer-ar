# Perfil 1.3.72 — prueba en vivo del 15 dic 2026 (perfil_171)

Comentarios de Oswaldo tras probar la 1.3.71 con `perfil_171: on`:
1. La oclusión mejoró, pero casi no se ven los vástagos.
2. Le cuesta disecar la grasa y no encontraba cómo dar energía.
3. Al traccionar la vesícula, la vía biliar no se mueve.

**Regla de esta versión:** todo lo nuevo va detrás de banderas **APAGADAS** en el código. Con ellas apagadas, el resultado es idéntico bit a bit a la 1.3.71: el contexto apagado (golden) no cambia y ningún defecto cambia.
Las banderas se encienden juntas con `perfil_172: on` en `config.yaml`, que **incluye `perfil_171`**. Solo aplica con el contexto de la colecistectomía. Una clave explícita de `config.yaml` siempre manda.
Encenderlo por defecto (`perfil_172_contexto_defecto` en `shared/sim3d_contexto.json`, hoy `false`) lo aprueba Oswaldo.

## Banderas (`sim3d_gpu.vesicula`, módulo `acople_cistico.py`)

| Bandera | Qué hace | Claves (valor) |
|---|---|---|
| `acople_cistico` | Cada cuadro, el extremo del conducto cístico del lado de la vesícula (la curva viva de `vaso_proc`) sigue al centroide del cuello o infundíbulo. El extremo del colédoco sigue fijo y la pretensión que ya existe (1.2) mantiene el cístico recto. El cuello se libera en parte: dentro de la correa no hay corrección y fuera de ella es más blando. La estructura del cístico pasa a ser la curva viva (distancias, exposición y contacto). Requiere `vesicula.on` y `vaso_proc.on` (ambos encendidos con el contexto y el perfil 1.3.70). | `cuello_correa_mm` 7, `cuello_alpha_acople` 300, `acople_subpasos` 3, `acople_umbral_mm` 0.05 |
| `calot_arrastre` | Objetivos **suaves y acotados** para la grasa del triángulo hepatocístico. El reposo de home (el soporte que ya existe; no se toca `solver.push`) de los vértices de grasa a menos de `calot_radio_mm` del cístico se desplaza con el nodo más cercano. Sin soporte no hace nada. | `calot_radio_mm` 10, `calot_ganancia` 0.8, `calot_max_mm` 6, `calot_umbral_mm` 0.2 |
| `tienda_coledoco` | Con `anat_p1.alerta_traccion`: si la longitud del cístico pasa de `tienda_stretch` veces la de reposo durante `tienda_s`, aparece el aviso "TRACCIÓN EXCESIVA: TIENDA DEL COLÉDOCO" (evento `traccion_tienda_coledoco`, sin puntos). | `tienda_stretch` 1.30, `tienda_s` 0.5, `tienda_cooldown_s` 6 |
| `fondo_semifijo` | Con `anat_p1.fondo_fijo`: el fondo sigue sujeto (lo sostiene el ayudante, sin pinza dibujada), pero agarrarlo lo lleva hasta `fondo_craneal_mm` a craneal y `fondo_correa_mm` en las demás direcciones. Queda donde se deja. | `fondo_craneal_mm` 20, `fondo_correa_mm` 3, `fondo_dir_craneal` [0, -1, 0] |

## Oclusión (`oclusion_pinza`)

En la 1.3.71, el núcleo estrecho (1.1 × radio, umbral 0.45) dejaba fuera el vástago real con cualquier error de eje. Además, con el eje del trocar no había vástago.
`perfil_172` pone `nucleo_solo_mordaza: true`:
- El núcleo estrecho se aplica solo a las mordazas y la punta, con `nucleo_frac` 1.8 y `umbral_oscuro_nucleo` 0.55.
- El vástago vuelve a la regla normal (umbral 0.70 y halo ancho).
- Con `sin_eje_sin_vastago: false`, cuando el eje viene del trocar se dibuja un vástago corto (`sin_eje_mm`).

**Nunca se dibuja ninguna malla de instrumento:** solo una máscara del postproceso.
En la prueba GL, la diferencia media en el vástago oscuro fue: 1.3.70, 1.1; 1.3.71, 27.7 (vástago tapado); 1.3.72, 1.3 (vástago visible).

## Energía (sin cambio de código; documentado)

- `I` (mayúscula) pone la mano derecha en Bipolar o Monopolar/Hook; `i` cambia la izquierda.
- Mantén **espacio** (pedal) con la punta sobre la grasa. En el HUD aparece "+ ENERGÍA"; `e` alterna Max / Min.
- La disección roma solo afina. Está en README («Energía y disección en la colecistectomía») y en GUIA_PRIMER_USO.

## Repetición en la LOQ (sesión 20261215_113706_1, ultra, CUDA, 4356 pasos)

| Métrica | 1.3.71 + perfil_171 | 1.3.72 + perfil_172 |
|---|---|---|
| Desplazamiento máx. del cuello (mm) | 7.6 | 9.9 |
| Desplazamiento máx. del cístico (mm) | **0.0** (fijo) | **9.9** |
| Desplazamiento medio del cístico (mm) | 0.0 | 2.1 |
| Longitud máx. del cístico / reposo | 1.0 | 1.28 (sin aviso de tienda) |
| Grasa del Calot: desplazamiento medio (mm; máx. del promedio) | 0.07 (0.87) | 0.18 (0.35); objetivo home hasta 0.8 |
| Desgarros | 3 | 3 |
| Estiramiento máx. del tejido | 5.99 | 5.99 |
| Paso medio / p95 (ms) | 17.5 / 25.1 | 19.0 / 26.0 |
| Invasiones de zona crítica | 25 | 30 |

La repetición mueve la mano sin retroalimentación, así que no responde a lo que ve. La apertura del Calot es pequeña porque el soporte de la grasa es lento (tau_home 1.5 s). Hay que confirmarlo en vivo.

## English notes

v1.3.72 adds the opt-in `perfil_172` (off by default; it includes `perfil_171`):
- the cystic duct follows the gallbladder neck under traction, while the CBD end stays pinned;
- Calot fat follows through bounded soft home targets;
- a CBD tenting warning;
- a semi-fixed fundus that allows cranial traction;
- occlusion with the dark core limited to the jaws, so the real shafts are visible again.

With all flags off, the output is bit-identical to 1.3.71. No virtual instrument mesh is ever drawn.
