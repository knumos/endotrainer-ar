# Matriz de funciones: Python (modular) vs Web — al día con la 1.3.70

| Funcion | Python (`main.py`) | Web (`web/index.html`) | Notas |
|---|---|---|---|
| Modos 1-6 + 0 (sin overlay) | ✅ teclas 0-6 | ✅ botones y teclas 0-6 | Mismos datos (`shared/endotrainer_data.json`); test de paridad |
| Pasos n / b | ✅ teclas | ✅ botones ◀ b / n ▶ y teclas | Mismos textos |
| Leyenda | ✅ h | ✅ boton Leyenda / h | En web, `h` oculta leyenda (la ayuda de teclas no se dibuja) |
| Anatomia (estructuras, halos no-go) | ✅ | ✅ | Misma geometria y hit-test (test JS vs Python, tolerancia 1e-3 px) |
| Alertas aviso / critico + contadores por estructura | ✅ | ✅ | Mismos umbrales y enfriamiento |
| Choque de instrumentos (uniportal) | ✅ | ✅ | |
| Bisel 30° ±15° + horizonte fijo | ✅ [ ] r l | ✅ botones / teclas | Contra-rotacion del video identica |
| Dial del bisel (reloj) | ✅ | ✅ | |
| Opacidad | ✅ + / - | ✅ deslizador y + / - | |
| Tracking HSV dos manos | ✅ OpenCV (blur + apertura morfologica, contornos) | ✅ JS sobre imagen reducida a 320 px, componente conexa mayor | Web menos robusto con luz dificil |
| Calibracion de color | ✅ k + clic izq./der.; imprime HSV para config.yaml | ✅ Calibrar Izq./Der. + toque; se guarda en el navegador (localStorage) | |
| Punta simulada | ✅ raton (mano configurable) | ✅ dedo o raton; boton "Dedo: Izq./Der." | |
| Diseccion (modo 6), metricas | ✅ | ✅ | Mascara en espacio del modelo en ambos; "zona despejada" difiere < 1.5 % |
| Recorrido por mano | ✅ | ✅ | Unidades normalizadas |
| Resumen de sesion | ✅ `sessions/`: al salir solo JSON; e = JSON + PNG; PNG automatico opt-in | ✅ descarga (Sesion ⬇ / e) | Mismas claves; web añade `"plataforma": "web"` |
| Captura de pantalla | ✅ s | ➖ (usar captura del iPad o el PNG de sesion) | |
| Camara | ✅ USB por indice, backends por SO, reintento | ✅ getUserMedia: trasera, frontal, USB-C/UVC; requiere HTTPS o localhost | Desde Archivos (file://) la camara suele bloquearse |
| Sin camara | ✅ `--test` imagen sintetica | ✅ modo Demo (mismo marco sintetico) | |
| Render headless de todos los modos | ✅ `--render-all` | ✅ `tools/web_screens.js` (playwright) | |
| Texto con acentos | ✅ PIL + DejaVu | ✅ fuente del sistema | |
| Ajustes por maquina | ✅ `config.yaml` | ➖ (HSV calibrado se guarda en el navegador) | |
| Uso sin conexion | ✅ | ✅ archivo autocontenido (sin camara desde file://); sin PWA | |
| Pinza abierta/cerrada (2 marcas por mordaza, histéresis, calibración, agarres, pinza sobre crítica) | ✅ v0.5.0 | ✅ v0.5.0 | paridad histéresis + regla crítica |
| Tejido 2D modo 6 (malla PBD, tracción con pinza cerrada, retorno, desgarro + sangrado menor, ganglios móviles, limpieza con pinza abierta) | ✅ v0.6.0 | ✅ v0.6.0 | paridad malla 1e-9 + informe |
| Hilo de sutura modo 1 (HSV violeta/naranja, calibración, puntos hechos, centrado, espaciado, tensión visual aproximada) | ✅ v0.7.0 | ✅ v0.7.0 | paridad informe de sutura |

## 3D (v0.9, hito 1)
- Pelvis 3D: grasa volumetrica, agarre, traccion, desgarro, energia/coagulacion, ganglios con exposicion, estructuras criticas (ureter, iliacas, nervio obturador) con alertas.
- Anastomosis 3D: dos cabos tubulares (delgado 2 mm / colon 2,5 mm), plan de 5 puntos desde el borde mesenterico, aguja curva, profundidad transmural, pared posterior, hilo cable con tension (N), desgarro/rotura, mesenterio con vasos rectos, informe por punto.
- AR ArUco o laparoscopio virtual; CUDA/Vulkan/CPU.

## 3D (v1.0, hito 2)
- VATS izquierda: grasa mediastinica 3D sobre cayado, AP, ligamento arterioso, recurrente, vago, frenico y bronquio; ganglios 4L, 7 y 10L.
- TAMIS: pared rectal (2,5 mm) + grasa perirrectal; lesion; marcado del margen de 1 cm, anillo de espesor completo (16 sectores), margen profundo, "pieza liberada".
- Uniportal: sleeve bronquial (Ø 15 mm, pared 1,5 mm), 6 puntos desde la union membranosa-cartilaginosa, choque de ejes en el puerto.
- Colon: anastomosis termino-terminal de colon. Nudo de cirujano en todas las anastomosis.


## 1.3.64 (sobre 1.3.63) — Bloque D F4, parche de Phys y encuadre de Anat

Sin cambios de puntuación. `grapado.on` y `vessel_loop.on` van APAGADOS (con ellos apagados la física es la de la 1.3.63 bit a bit, hashes de F1); `contratraccion.on` viene encendido pero es SOLO métrica (no toca física ni dibujo; su efecto ×1,3/×0,7 es `contratraccion.efecto`, apagado).

**F4 (Phys):** con el rol engrapadora sobre el instrumento real (no se dibuja ningún instrumento), la banda del cartucho comprime el tejido con `solver.push` hacia el plano medio, g(t) = g_c + (g0 − g_c)·e^(−t/τ), τ = compresion_s/3, g_c 1,5 mm, y el tejido palidece ∝ 1 − g/g0. Espera de 10 s si cruza un vaso y 15 s si es parénquima (VATS/uniportal); disparar antes rezuma ∝ (1 − progreso). Al disparar queda una brecha de 2–3 mm y la línea de grapas (2×3 filas escalonadas, 1,2 mm entre filas, paso 1,5 mm) anclada al tejido. Vessel loop de silicona (CurveXPBD de 40 nodos y 15 cm, auto-colisión, fricción 0,4) que se cierra al pasar ≤ 3 mm bajo un vaso vivo y lo eleva sin atravesarlo (T = k(stretch − 1)). Columnas `grapado_espera_s` y `contratraccion_pct` rellenas. **Parche de Phys:** reinicio del sello bipolar tras 0,3 s sin contacto, gotas independientes de los fps, clip que controla el cabo con control estricto, `tipo_proc` solo con sangrado_proc, sin doble conteo de `sangrado_ml`, `sangrado.chorro_pulso` (apagado) y `Tissue3D.calentar()` al crear el tejido.

**Defaults aprobados por Oswaldo (14 dic 2026, 05:42):** `grasp.lift_pausa_aviso` pasa a ENCENDIDO (el auto-levantado se pausa mientras la tracción junto al agarre supera `tear.warn_stretch` 1,6) y `grasp.slip_stretch` sube de 1,45 a 1,65, por encima del aviso, para que el aviso salga antes de que la pinza resbale (`grasp.slip` sigue apagado). Un config.yaml viejo sin la clave toma el nuevo defecto; `sim3d_gpu: {grasp: {lift_pausa_aviso: false}}` lo apaga (ahora `grasp` se lee de config.yaml como amort/retorno/soporte). Las pruebas bit a bit de F1–F4 pasan el flag en OFF explícito.

**Contexto anatómico encendido por defecto (aprobado por Oswaldo, 14 dic 2026, 05:46):** `contexto_cfg.activo` (shared/sim3d_contexto.json) pasa de `off` a `on`: la colecistectomía arranca con hígado, duodeno, estómago, colon, epiplón y peritoneo, el contacto que puntúa (progreso_contexto.csv) y el aspecto realista. Un config.yaml sin la clave `contexto` lo enciende; `contexto: off` o `--contexto off` lo apagan, y apagado la imagen y el puntaje siguen idénticos al golden (no cambia). Los demás procedimientos no tienen contexto (sin aviso si no se pidió a mano). Las pruebas del golden/bit a bit pasan `contexto: off` explícito.

**Física del tejido de F1 encendida por defecto (aprobado por Oswaldo, 14 dic 2026):** `sim3d_gpu.amort.on` (amortiguamiento XPBD, tau 0,004 s), `sim3d_gpu.retorno.on` (retorno guiado tras soltar, tau 0,12 s) y `sim3d_gpu.soporte.on` (`tau_home_s` fascia_hilio 0,25 / grasa 1,5 / bordes 4,0 s) pasan a ENCENDIDOS. Un config.yaml viejo sin esas claves los enciende; `sim3d_gpu: {amort: {on: false}, retorno: {on: false}, soporte: {on: false}}` los apaga y devuelve la física de la 1.3.59 bit a bit (las pruebas de referencia pasan los flags en OFF explícito). `grasp.slip`, `zonas_rigidez`, `vaso_proc`, `sangrado_proc`, `succion` y `grapado` siguen apagados.

**Color de la vesícula aprobado (Oswaldo, 14 dic 2026):** gris perla con 30 % de tinte rosado y pared fina verde-azulada; se quita la marca de provisional de la documentación (los valores no cambian; `contexto_vesicula_color` sigue siendo configurable). La anatomía nueva de Anat (D2/colon/serosa, encuadre) vive solo en `shared/sim3d_contexto.json` y solo con el contexto encendido: con `contexto: off` la imagen y el puntaje son el golden de siempre.

**Penalizaciones P1 de Anat (aprobadas por Oswaldo, 14 dic 2026; solo con el contexto encendido y `vaso_proc.on`, que sigue apagado por defecto):** puntos de seguridad configurables en `contexto_cfg.penalizaciones_p1` (shared/sim3d_contexto.json). **Corte fuera de la zona «corte»: −4. Bipolar sobre el conducto cístico = sello prohibido: −10 una sola vez por sello** (aunque además caiga en la zona prohibida; la arteria acepta bipolar como clip y su zona prohibida cuesta −5; un clip en la prohibida del conducto, −10). Clip/sello de arteria fuera de zonas: −1 c/u hasta −3; corte con < 2 clips proximales válidos: −5 (no se suma si el vaso ya tiene un sello prohibido); conducto cortado sin clipar (fuga biliar): −5. Sin doble conteo con el sangrado de siempre. Columnas nuevas AL FINAL de progreso.csv: `p1_puntos`, `p1_sellos_prohibidos`, `p1_clips_fuera_zona`, `p1_clips_insuficientes`, `p1_cortes_fuera_zona`, `p1_fugas_biliares`. Los valores no listados en el mensaje de Oswaldo (−1/−3, −5, −5) son los de la propuesta de Anat (hallazgos_v1361 §2-3), APROXIMADOS.

**Anat (solo con el contexto encendido):** el duodeno D2 baja y va a caudal, fuera del cono central de la óptica; la óptica (mismo trocar umbilical y avance 0,10) apunta al triángulo, con el infundíbulo y el cuerpo vesicular en el tercio superior; serosa rosa-gris con vasos finos y colon con tenias y apéndices epiploicos.


## 1.3.63 (sobre 1.3.62) — revisión de Phys y de Anat

Sin cambios de puntuación. Lo nuevo va APAGADO (`grasp.lift_pausa_aviso`, `clip.on`); amort, retorno, soporte y slip siguen apagados. Con todo apagado la física es la de la 1.3.62 bit a bit (hashes de F1) y el contexto apagado no cambia.

**Phys:** parche `v1362_phys_fixes` (`grasp.lift_pausa_aviso`: la rampa de levantado solo avanza con m ≤ warn_stretch; `soltar_ramp` re-basa las que ya volvían; el cabo del vaso deja de integrarse tras 10 frames quietos); `soltar_clear` suelta solo las partículas del nuevo agarre; radios del vaso interpolados por longitud de arco; sellos deduplicados por solape de intervalos; `asentar_home` con caché del reposo asentado y `home_desconectar` incremental; `_check_tear` con los tets candidatos (4r + 20 mm) fijados al agarrar; `VesselPoly.locate/update_nodes` vectorizados; VBO del vaso vivo actualizado en su sitio (mapa vértice→nodo fijo; solo se rehace al cortar o clipar); estiramiento del vaso normalizado por λ (reposo = 1,0).

**Anat (solo con el contexto encendido):** óptica `avance_m` 0,10 (campo ≈ 91 % del ancho); grasa `rampa_m` 0,020, `caida_m` 0,016 y cubrimiento del conducto cístico; borde fino suavizado (paso 0,6 mm, contorno hundido) con material `grasa` lobulillado; epiplón menor ancho 0,016 / ruido 0,010; cara inferior del hígado ancho 0,020 / ruido 0,012.

**Eventos (sin puntuar; decide Oswaldo):** sellos y clips clasificados por extensión (si tocan la zona prohibida → prohibida); conducto cortado sin clipar → `fuga_biliar` (sin sangre); rol `clip` (`sim3d_gpu.clip.on` false, `ancho_mm` 2) con clip gris en V de ~9 mm; cada corte registra cuántos clips/sellos proximales había (`proximales`, `proximales_ok`) y el bipolar sobre el conducto registra `sello_energia_conducto`.

## 1.3.62 (sobre 1.3.61) — Bloque D F3: sangrado, control, succión e irrigación

Todo APAGADO por defecto (`sim3d_gpu.sangrado_proc.on` y `sim3d_gpu.succion.on` false): sin ningún objeto nuevo y física bit a bit de la 1.3.61 (mismos hashes de F1).

**Spec de Phys `SPEC_BLOQUE_D.md` §F3, `endotrainer/sim3d/sangrado_proc.py`:**
- Caudal Q ∝ r⁴: `sangrado.q_ref_ml_s` 1,5 a `r_ref_mm` 2 (radio), tope `q_max_ml_s` 3. Fuentes: los vasos vivos de F2 (corte sin sellar: arteria/vena con su radio; el conducto no sangra) y los eventos `tissue.bleeds` (desgarro menor 0,5 mm, venoso 1 mm, arterial = radio de la arteria crítica más cercana).
- Pulso arterial 75 lpm: q = Q·(0,45 + 0,55·max(0, sin 2πft)); chorro de gotas a 0,5–0,9 m/s (`Gotas.emitir`); el venoso va directo al charco.
- Charco: `CharcoMundo` con canal de agua (a_w) y nivel común, nivelado en 12 sub-iteraciones por paso; ml ↔ m³ con `sangrado.escala_vis`; masa conservada (emitida = charco + en vuelo + aspirada + fuera) dentro de ±1 % (exacta en los tests).
- Control: pinza cerrada a ≤ 5 mm → caudal ×0,1 (τ 0,1 s, < 1 s); el venoso/menor coagula solo a los 20 s; el arterial solo para con sello bipolar (bipolar cerrada + energía T_SELLO·SELLADO_OK) o con el sello del vaso vivo (con `sangrado_proc.on` el vaso exige bipolar estricta). No hay rol de clip: la bipolar hace de clip (como en F2).
- Succión/irrigación con el rol **Succión/Irrig.** (teclas i/I para elegirlo en cada mano): pinza real CERRADA = aspira 8 ml/s en r ≤ 6 mm (si la punta está a ≤ 10 mm del nivel) y se lleva el humo a ≤ 15 mm; pedal/clic derecho = irriga 10 ml/s con gotas de agua claras. La cánula no agarra ni da energía. No se dibuja ningún instrumento: solo cambia el fluido.
- Eventos `sangrado_proc` y `sangrado_detenido`; columnas CSV al final (después de `grapados`): `sangre_ml`, `sangrado_control_s`, `sellados_bipolares`, `cortes_sangrantes_proc`, `grapado_espera_s`, `contratraccion_pct`, `succion_ml`, `vesicula_perforaciones` (las de F4/F5 quedan a 0).
- Render realista: charco RGBA con Beer–Lambert sobre la sangre (oscuro donde es profundo, translúcido en el borde, diluido con agua), brillo especular, solo sobre el tejido; gotas sombreadas de sangre y de agua; la irrigación lava la mancha.

## 1.3.61 (sobre 1.3.60) — Bloque D F2 (vasos vivos), revisión de Anat y revisión de Phys de F1

Tres commits: (1) F2, (2) Anat, (3) arreglos de F1 de la revisión de Phys + retorno guiado. El texto «(1/2)»/«(2/2)» de abajo es el de los dos primeros.

**(1/2) Bloque D F2:**

Todo lo nuevo va APAGADO por defecto: con `sim3d_gpu.vaso_proc.on: false` la física es la de la 1.3.60 bit a bit (mismos hashes de posiciones que los tests de F1) y el golden con el contexto apagado no cambia.

**Bloque D, fase F2 (spec de Phys `SPEC_BLOQUE_D.md` `F2), `endotrainer/sim3d/vaso_proc.py`:**
- `sim3d_gpu.vaso_proc` (`on` false, `legacy` true) y `sim3d_gpu.vaso` (`prestretch` 1,2 recortado a 1,1–1,5; `damping` 0,15; `nodos` 10; `compliance` 2,5; `masa_efectiva_kg` 0,03; `sub_seg` 4; `separacion_corte_mm` 6). También desde `config.yaml` (`sim3d_gpu.vaso_proc` / `sim3d_gpu.vaso`).
- Cada estructura ligable (ligate y no crítica: cístico y A. cística en la colecistectomía) es una `CurveXPBD` con los extremos fijos y pretensión L = L0/λ; la estructura se remuestrea a `nodos` puntos y sus nodos se escriben cada frame en `solver.sa/sb/sr` (ns fijo; `xpbd.seg_ini` guarda el primer segmento de cada estructura). Cortar enmascara la arista (radio 1e-5 en el solver) y los cabos se retraen ≈ (1 − 1/λ)·L_cabo: con un corte en la zona media (cabos de 4 aristas) el cabo llega al 90 % en 0,33 s con overshoot 8,9 %. La dinámica depende de la longitud del cabo: 3 aristas 0,23 s / 20 %, 2 aristas 0,15 s / 35 %, 5–6 aristas 0,45–0,62 s sin overshoot (pendiente de Phys: amortiguamiento por cabo).
- Sellado y corte con `VesselEnergyModel.update` (1.3.51) y los roles de `app3d.instr`, con un constructor desde polilínea (`VesselPoly`): bipolar cerrada + energía sella (T_SELLO 1,0/1,5 s, aplanamiento 0,55, SELLADO_OK 0,95), tijera corta. Corte entre sellos separados ≥ 6 mm = `vaso_corte_limpio` (+ `vaso_ligado` si hay CVS; sin CVS cuenta como ligadura antes de CVS: la compuerta sigue intacta); sin sellar = `vaso_sangrado_arterial` y el sangrado entra en `tissue.bleeds` (se coagula como siempre, sincronizado en los dos sentidos). `legacy` mantiene la ligadura aproximada (`_ligate`) hasta validar. Informe: `report()["vasos_proc"]`.
- Zonas de clip/corte de Anat (P1, `spec_col_lapmentor.md` `3d) en `sim3d_contexto.json` → `nucleo.zonas_clip`: invisibles y solo con el contexto encendido; clasifican cada sello (el bipolar hace de clip: no hay rol de clip) y cada corte por mm de arco (`sello_zona_prohibida`).
- Render: el tubo del vaso se reconstruye (trozos entre cortes, radio y color por nodo de `VesselSegment.color()`); en el shader realista `uniform vec4 segS[MAX_SEG]` = (sealed, charred, r/r0, cut), color rojo → blanco → carbón y halo blanqueado ≤ 3 mm (solo se inyecta con `vaso_proc.on`). El aplanamiento se hace en la CPU (radio por nodo), no elíptico en el VS.
- No hecho en F2: columnas CSV (el orden de la spec empieza por `sangre_ml` de F3), normalizar el estiramiento por λ en `_check_tear`/`tension_map` (la pretensión vive en la curva, no en los tets), sombras del vaso vivo (el mapa de sombras usa el tubo de reposo) y `colision_csr` (las listas CSR se construyen con la posición de reposo: con `vaso_proc` y `colision_csr` a la vez la colisión del cabo retraído es aproximada).

**(2/2) Revisión de Anat de la 1.3.60, solo con el contexto encendido** (contexto apagado y golden sin cambios):
- **Grasa:** centro 18,5 mm (aprobado); rampa 8 → 10 mm y caída del cubrimiento del colédoco/hepático 4 → 10 mm (la «pared» de on_optica_global era esa caída de 4 mm, ~70°, más el corte de los tets en el borde del campo). Pieza visual nueva §Grasa del triángulo: borde fino (visual)§ (primitiva §rampa_grasa§, solo dibujo): campo de alturas que sigue §grosor_huella§ donde el filtro de volumen quita los tets planos (borde 1,5 mm → 0) y continúa fuera del campo bajando a 0 en ~12 mm con borde irregular. Sin caras laterales.
- **Hígado:** la falda queda solo como colisión/contacto (§dibujar: false§: SDF sí, malla no). Pieza visual nueva §Hígado: cara inferior (visual, sin contacto)§: placa continua detrás del triángulo hasta y 0,055, albedo del hígado oscurecido (0,44/0,17/0,13), borde irregular que cae bajo el suelo. A z −1,2 mm y no ≤ −4 mm: el suelo peritoneal está a −2 mm y la taparía. El origen de la A. cística sigue visible.
- **Vesícula:** verificado que se aplican los radios (cuello 3,5–4, Hartmann 9, cuerpo 8→13→16, fondo 16→17→15→9 mm) y la longitud (~9 cm; cuerda cuello→fondo 87 mm, también en el tubo que se dibuja). No es escorzo (el eje forma 73° con el de la óptica): con la óptica umbilical de 1.3.45 la vesícula queda vertical en la imagen (cuello abajo, fondo arriba) y su diámetro ocupa el 12 % del ancho (14 % con el avance), frente a ~1/3 en el LAP Mentor, donde va en diagonal; con el avance de 30 mm el fondo sale por arriba del encuadre. Igualar el vídeo pide otra orientación o FOV (decisión de Anat).
- **Óptica:** §virtual_scope.avance_m§ (0 por defecto; 0,03 en el contexto de la colecistectomía): avanza por el mismo eje de entrada (trocar y orientación de 1.3.45 iguales); §+§/§-§ ajustan desde ahí. El campo pasa de ~44 % a ~52 % del ancho; ≥ 90 % no es posible solo avanzando (el campo sale por arriba antes) sin cambiar la orientación o el FOV (K se comparte con la calibración de la cámara real).
- **Epiplón menor (rectángulo beige):** bordes irregulares que caen bajo el hígado visual (§borde§ en la primitiva §placa§, misma fórmula en la malla, el SDF y el contacto vectorizado).
- Contacto: §ContactoContexto§ ya no evalúa las piezas visuales al puntuar (mismo resultado; 0,18 ms por llamada frente a 0,20).

**(3/3) Revisión de Phys de F1 (todo APAGADO por defecto; con todo apagado = 1.3.60 bit a bit, mismos hashes de referencia):**
- **Retorno guiado tras soltar** (parche `retorno_guiado` de Phys): `sim3d_gpu.retorno` (`on` false, `tau_s` 0,12 recortado a 0,05–0,4, `fin_frac` 0,012 recortado a 0,002–0,1). Al soltar, las partículas soltadas siguen x = destino + d·e^(−t/τ) hacia su posición de antes del agarre (rama `ti.static` en `_predict`/`_collide_update` y en los kernels fusionados) hasta que queda < `fin_frac`. Sin retorno tras un desgarro; un reagarre lo cancela; en un resbalón parcial solo se guían las soltadas. Medido (pelvis, levantar 8 mm, soltar y retirar la punta): OFF undershoot 1,17 mm y vuelta en 1 frame; ON undershoot 0,02 mm, t90 0,28 s. La tienda local (d2r/d4r con la pinza cerrada) no cambia con retorno ON.
- **Soporte: ancla en el reposo asentado.** Con `soporte.on` el ancla de home es `xh`: al hacer reset el tejido se asienta 60 frames sin home (gravedad + elasticidad) y esa forma es el ancla (antes x0, ~0,4 mm por encima, que tiraba hacia arriba en reposo). Sin soporte, `xh` es el mismo campo que x0.
- **Soporte: cabos sueltos sin home.** Tras `_deactivate` (cortes, desgarros) home_k = 0 en los vértices sin tets activos o en componentes que ya no tocan ningún vértice fijo (propagación de etiquetas por los tets activos): los cabos cortados en la fascia (τ 0,25 s) ya no vuelven a su sitio original.
- **`zonas_rigidez` validada:** `mat` desconocido (no grasa/ganglio/capa) o `mult` fuera de [0,1, 50] → aviso y la zona se ignora (antes un `mat` desconocido caía en «capa» y `mult` ≤ 0 dividía por cero).
- `amort.tau_s` sigue en 0,002–0,01. `config.yaml` `sim3d_gpu` ahora también aplica `retorno`, `amort` y `soporte` (antes F1 solo se leía del JSON).

## 1.3.60 (sobre 1.3.59) — Bloque D F1 (física) y colecistectomía tipo LAP Mentor (P0 de Anat)

Dos commits. Todo lo nuevo es opcional o va solo con el contexto encendido: con las claves por defecto y `contexto: off` la escena, la física (hash de posiciones) y la imagen (golden) son las de la 1.3.59.

**(1/2) Bloque D, fase F1 (spec de Phys `SPEC_BLOQUE_D.md`), todo APAGADO por defecto:**
- `sim3d_gpu.amort` (`on`, `tau_s` 0,004, recortado a 0,002–0,01): amortiguamiento XPBD de Macklin et al. 2016 (ec. 26) en las restricciones deviatórica e hidrostática (`xpbd._project`, rama `ti.static`).
- `sim3d_gpu.soporte` (`on`, `tau_home_s` {fascia_hilio 0,25, grasa 1,5, bordes 4,0}): soporte local por vértice, `home_k = 1 − exp(−h/τ)` recalculado si cambia h. Los fijos no se tocan.
- `sim3d_gpu.zonas_rigidez` (lista vacía): E × `mult` en los tets de la zona (AABB `min`/`max` o esfera `c`/`r`, `mat` opcional).
- `grasp.slip` (false), `slip_stretch` 1,45 (1,65 desde la 1.3.64), `slip_s` 0,3, `slip_frac` 0,3: si el estiramiento del agarre supera 1,45 durante 0,3 s se suelta el 30 % de las partículas más alejadas (evento `resbalon`, `fx.force`); el desgarro (2,0) tiene prioridad.
- El objetivo de retorno de la spec (rebote < 0,3 mm, 90 % en 0,25–0,6 s, sin segundo pico) NO se alcanza con τ 0,002–0,01: los tests comprueban mejora y estabilidad, y los números quedan en `docs/REFERENCES.md` para Phys.

**(2/2) Colecistectomía, P0 1–6 de Anat (`spec_col_lapmentor.md`), solo con el contexto encendido** (`shared/sim3d_contexto.json` → `procedures.colecistectomia.nucleo`, aplicado en `contexto.aplicar`):
- **Vesícula en pera:** estructuras con radio por punto (`radii`; `radius` = el máximo para el resto de consumidores): cuello r 3,5→8 mm, Hartmann r 9 mm (abombamiento), cuerpo r 8→16 mm; el fondo sigue en el contexto (r 16→17→15→9 mm sobre S4b/S5). `radii` se respeta en el tallado y la proyección de la malla, la colisión XPBD (sub-segmentos con ≤ 1 mm de salto de radio), `tube_mesh`, las sombras, la oclusión de contacto y las holguras.
- **Grasa con huella poligonal** (fila 9) y rampa sin caras verticales (`fat_huella`): 18,5 mm en el centro (no 12–14: el cístico está a z 12 mm y el ganglio cístico llega a 17,5 mm; así quedan 2–4 mm sobre el cístico y la arteria), 1,5 mm en el borde (el filtro de volumen deja ~2–3 mm en «media»). Colédoco/hepático común y hepático derecho **cubiertos** (≥ 2–2,5 mm). Tejido areolar bajo la vesícula hasta la placa: la zona CVS 2 («tercio inferior») pasa a min (0,054, 0,012, 0,006) max (0,076, 0,034, 0,012) (fila 10); las zonas anterior y posterior no cambian (el cístico no se mueve: la fila 2 es P1). La compuerta CVS sigue igual (3 zonas, 90 %).
- **Falda continua del hígado** (fila 11a) detrás del triángulo, clase sólido: c (0,06, 0,010, −0,002), r (0,12, 0,050, 0,0035), con el techo a 1,5 mm (Anat: c z 0, r z 8 mm) para que la disección de la zona CVS posterior no puntúe como contacto hepático, el origen de la A. cística siga visible y la malla coincida con el SDF (≤ 1,5 mm).
- **Placa cística y lecho** (fila 6): la placa crítica sigue la fosa bajo la vesícula nueva; lecho visual de 26 mm, hígado pálido (pieza, no puntúa).
- **Colores (`2):** hígado 0,52/0,20/0,15; serosa de duodeno/estómago y colon 0,74/0,50/0,44; ganglio 0,70/0,48/0,40; arteria 0,62/0,14/0,10. En el shader realista (uniforms; `col_ctx` = 0 sin contexto): vesícula gris perla con tinte rosado y pared fina verde-azulada, grasa dorada vc·(1,00, 0,80, 0,52) y naranja (0,84, 0,50, 0,26) junto al cuello, arteria con `rimK` 0,2, conductos 0,70/0,66/0,50, lecho pálido. **Color de la vesícula configurable** (`contexto_cfg.vesicula_color`; en `config.yaml`, `contexto_vesicula_color`), pendiente del visto bueno de Oswaldo.
- **Capa de ayuda didáctica** (`contexto_cfg.ayuda_didactica` / `config.yaml` `contexto_ayuda`), apagada: con el contexto encendido las referencias R4U/surco de Rouvière no se dibujan.
- No hecho: P0-7 (encuadre de la óptica: los tests 1.3.45 fijan la óptica umbilical y las poses ingenuas de Anat no sirvieron), fila 11b (sombra de contacto bajo el borde libre), P1 y P2.

## 1.3.59 (sobre 1.3.58) — Freeze con reagarre, Hide UI, drills Recorrer intestino e Inserción de catéter

Fase 1 de las ideas de los videos de referencia (LapSim / LAP Mentor), 13-dic. Módulo nuevo `endotrainer/sim3d/drills_v1359.py` (NumPy, sin Taichi; reutiliza `CurveXPBD` y `blandos_drill.VasoBlando`; paso fijo dt = 1/60).
- **Freeze** (`instrumentos.py`): además de `f`/`F`/barra, la mano congelada se suelta **reagarrando** con su pinza real: transición ABIERTA → CERRADA a ≤ `freeze_reagarre_mm` (25 mm; 0 = en cualquier sitio) del punto congelado, medida al rayo de la punta (o en 3D sin rayo). La pinza real retoma el tejido sin soltarlo (el motor ve CERRADA → CERRADA). HUD: línea «FREEZE IZQ/DER: tejido sujeto…»; marca pequeña (anillo + cruz + «F», ≤ 18 px) en el punto sujeto (`draw_freeze_markers`, sin vástago ni mordazas); informe `freeze_soltados_por_reagarre`. Con Hide UI la barra conserva un chip «FREEZE IZQ/DER».
- **Hide UI**: además del panel y la guía se ocultan los mensajes verdes de acierto de los drills; quedan errores, avisos de seguridad y el borde de alerta.
- **`drill_recorrer_intestino` (tecla 7)**: `IntestinoBlando` (asa serpenteante de `largo_objetivo_cm` + `inicio_cm` + margen; CurveXPBD sin nodos fijos, suelo, amortiguación 0,10; mesenterio = muelle de retorno + longitud máxima `mesenterio_mm` desde su raíz). Se dibuja translúcido (`intestino_opacidad` 0,8) porque la capa del drill no tiene oclusor. Lógica: primer agarre en la banda de INICIO; cada agarre nuevo debe quedar a ≤ `paso_max_mm` por delante del punto más avanzado (si no, error `salto`); `alternar_obligatorio` (error `misma_mano`); soltar con las dos pinzas más de `gracia_suelta_s` (error `intestino_suelto` si `suelta_es_error`); estirar el mesenterio avisa y cuenta en tensión. Informe: `distancia_real_cm`, `distancia_objetivo_cm`, `agarres`, `paso_medio_mm`, `saltos`, `misma_mano`, `sueltas`, `traccion_excesiva_eventos`.
- **`drill_cateter` (tecla 8)**: fases incisión → catéter → lazo. Incisión con tijeretazo (ABRIR con `cierre_medido` ≤ 0,35 y cerrar sobre el conducto, como el corte de la 1.3.58) dentro de `ancho_zona_mm`; catéter `Cateter` (CurveXPBD, 60 mm) que la mordaza sujeta en rígido hasta 25 mm hacia la punta y que, dentro del conducto, sigue su luz; fase lazo al llegar a `insercion_mm`; el lazo se suelta rodeando el conducto sobre el tramo con catéter y se cierra. Errores `incision_fuera`, `lazo_sin_cateter`, `lazo_fuera`. Informe: `fase`, `incision_ok`, `tijeretazos`, `insercion_mm`, `insercion_objetivo_mm`, `cateter_fijado`, `tiempos_fase_s`.
- Registro: `shared/endotrainer_data.json` (orden de desbloqueo tras Ring Tower, metadatos y niveles), menú (teclas 7 y 8), `main3d.py --proc`, `run3d_windows.bat`, `SKILLS` (Intestino, Catéter), pesos de métricas uniformes. Sin columnas CSV nuevas.
- Detección (`docs/propuestas_deteccion_pinzas.md`, apagadas por defecto): `tracking.jaw_eje_suave` (1.4b) y `tracking.jaw_ref_persist_s` (1.3a; no toca `hold_frames`). Pospuestas o descartadas en esta fase: desenfoque y ROI relajada, corte en V, Lab, YOLO, todo lo basado en cinta; 1.4a y 3.1b/3.2 necesitan banco.

## 1.3.58 (sobre 1.3.57) — Objetos blandos en transferencia, clipaje y corte

Pedido de Oswaldo tras probar la 1.3.57 (13-dic): en los tres drills «no se siente interacción». Módulo nuevo `endotrainer/sim3d/blandos_drill.py` (NumPy, sin Taichi; paso fijo dt = 1/60 con subpasos internos; los cuerpos «duermen» cuando nada los toca). La lógica de cada drill sigue en `entrenamiento.py`.
- **Cierre continuo de la mordaza.** `app3d` añade a cada pinza real `cierre` (0 abierta … 1 cerrada) a partir de la apertura medida y los umbrales efectivos (calibración + AperturaAuto). Sin dato (ratón, guion, una sola funda visible) se usa ABIERTA/CERRADA con una rampa visual de `rampa_cierre_s` (0,15 s).
- **Transferencia / agarre: pelota blanda** (`BolaBlanda`: icosfera de 162 nodos, shape matching + restricción de volumen XPBD). La llevada va en el **rayo de la punta** (se proyecta sobre la pinza real), se aplasta entre dos planos de mordaza hasta `bola_compresion` × diámetro según el cierre, abomba y rebota al soltarla; libre cae y se apoya en su sitio. Solo visual: agarre, pase, caídas y dianas idénticos (banco bimanual sin cambios). `bola: false` = ficha plana de la 1.3.57.
- **Clipaje: vaso blando** (`VasoBlando` sobre `CurveXPBD`, el solver de varillas de la 1.3.51; extremos empotrados, retorno elástico). `mano_clip` (derecha) aplica; la otra **sujeta** el vaso al cerrarse sobre él (lo levanta/tracciona); una punta **cerrada** lo empuja y abierta lo rodea. El clip abierto aparece en la punta junto al vaso y **se cierra con la mordaza** (pellizca y arrastra el vaso); queda puesto tras `cierre_s` en el punto del vaso deformado bajo las mordazas y después sigue al vaso. Estirar de más (`vaso_estiramiento_max`) avisa y cuenta en las métricas de tensión.
- **Corte: gasa con tijeretazos** (`TelaCorte`: rejilla de ~3,5 mm clavada en las esquinas, translúcida —`tela_opacidad` 0,45— para que se vea la pinza real, restricciones estructurales/cizalla/flexión). La otra pinza la sujeta y la **tensa**. `modo_mordaza: tijera` (defecto): la tijera (`mano_tijera` derecha, o la mano con rol Tijera del selector) solo corta al **ABRIR** con las hojas sobre la gasa y **CERRAR**; la incisión (`largo_corte_mm` por tijeretazo) crece con el cierre y elimina las restricciones que cruzan la línea, así que se abre bajo tensión. Abierta muestra dónde cortarán las hojas; cerrada y arrastrada no corta (aviso). Tijeretazo fuera de banda = desviación. `modo_mordaza: barrido` = comportamiento 1.3.57. La energía no cambia.
- `DrillTissue.report()`: `fisica_blanda_ms_medio/p95` (medido aparte de `logica_ms`). Informe del corte: `modo_mordaza`, `cortes_tijera`. Sin columnas CSV nuevas.
- Pinza virtual: sigue eliminada (todo el feedback está en los objetos y en el clip).

## 1.3.57 (sobre 1.3.56) — Banco: jaw_robust/scale_norm validados, punta curva, semilla jaw_ref, bloqueo AE/AWB, fundas con capuchón

- **jaw_robust / jaw_scale_norm (siguen OFF).** Ya existían detrás de config; se validaron en el banco. Sintético: defecto 95-96 % de acierto por mano, `jaw_robust` 83 % en la izquierda, `jaw_scale_norm` sin recalibrar `50 %. Grabaciones reales del 13-dic con `jaw_robust`: agarres de la derecha 13 → 6 y frames «agotada» 44 → 295. No se activan. `jaw_scale_norm` cambia las unidades de la apertura: si algún día se activa hay que **recalibrar las mordazas** (tecla c; los umbrales viejos < 0,5 se ignoran con aviso).
- **Punta curva (`tracking.jaw_tip_curva`, OFF).** El eje de la punta se toma del tramo distal del blob (`jaw_tip_curva_frac` 0,35), que sigue la curva de la Maryland. Funda curva sintética: error de la punta 7,0 → 2,0 px. En la grabación real de transferencia no mejora (3 → 2 pases, mismo objetivo), por eso queda OFF; actívala si el «+» queda al costado de la punta de la Maryland.
- **Semilla de jaw_ref (`tracking.jaw_ref_semilla`, OFF).** La calibración guiada guarda en `calibracion_pinzas.json` el área de UNA funda abierta por mano (`jaw_ref`); con la opción, el tracker arranca con ese valor (y vuelve a él tras una pérdida) en vez de sin referencia. La EMA sigue actualizándolo. Siempre se lee; solo se usa con la opción.
- **Bloqueo de exposición / balance de blancos en `--setup`.** En el resumen, tecla **b**: al guardar se leen la exposición y la temperatura de color que la cámara usa en ese momento y se escriben en `camera` (`auto_exposure: 0.25`, `exposure`, `auto_wb: 0`, `wb_temperature`). Sin pulsar b, nada cambia.
- **Fundas con capuchón distal** (`tools/fundas_mordaza/fundas_canto_distal.py`, script compañero; `generar_fundas.py` no cambia): Maryland y tijera con un capuchón macizo de 1,2 mm más allá de la punta metálica; STL + vistas previas; cierre en pivote libre. Notas: PLA mate, base oscura.
- `jaw_cfg`: las claves booleanas `jaw_*` escritas como texto («false», «off») ya no cuentan como verdadero.

## 1.3.56 (sobre 1.3.55) — Pinza virtual eliminada + oclusor solo con píxeles de pinza

### Pase bimanual (drill de transferencia) — por qué marcaba 0 maniobras
Diagnóstico con las grabaciones reales del 13-dic (replay offline `tools/replay_sim.py`, reproduce el resultado en vivo: 0 pases, 7-8 caídas + 1 mano equivocada). La izquierda tomaba bien la ficha; la derecha cerraba 12-44 mm lejos en XY (radio de agarre 9 mm) porque su profundidad monocular salía sesgada hacia arriba (mediana +38.6 mm sobre la almohadilla; la izquierda +6 mm). Sin pase, cada apertura de la izquierda contaba como caída.
- Pase medido por **distancia al rayo** de la otra punta (lo que ves en la imagen), `radio_transferencia_mm` 25/20/15 por nivel; sin rayos, plano XY como antes.
- Soltar solo tras ABIERTA sostenida `soltar_s` (0.12 s): un parpadeo de ABIERTA ya no tira la ficha.
- Ficha soltada fuera de objetivo queda «cayendo» `gracia_pase_s` (0.35 s): la otra mano aún puede recogerla (pase); después cuenta como caída.
- Sin rebote: la mano que entregó no recupera la ficha cerrando de nuevo.
- En drills, la XY de la punta sale de la intersección rayo–almohadilla (`depth.xy_superficie_drills: true`); la profundidad solo da la altura.
- Resultado en la misma grabación: 3 pases, 1 ficha en objetivo, 2 caídas + 1 mano equivocada (antes 0 / 0 / 7+1). Agarre: 3/3.

### Banco de regresión
- `tools/replay_video.py`: lote (varios AVI/carpetas), métricas por mano (visible, dos marcas, agotada, cierres falsos, aperturas cortas, pérdidas, acuerdo con el JSONL en vivo, acierto contra verdad), `--out base.json` y `--baseline base.json` (imprime REGRESIONES y sale con 1), `--set clave=valor`, `--jaw-robust`.
- `tools/bench_sintetico.py`: clips sintéticos con verdad de terreno (base, escala, oclusión, brillo, fusión).
- `tools/replay_sim.py`: repite una sesión completa del Sim3D (drill incluido) sin ventana; `--snap t1,t2` guarda capturas.
- Fixtures pequeños en `tests/fixtures/bench/` (los AVI no van a git; `ENDOTRAINER_BENCH_DIR` apunta a la carpeta de grabaciones).

- **Causa (sesión de Oswaldo 12:55-12:57, 13 dic 2026):** el informe registró `pinza_virtual_frames_dibujadas = {}` (ninguna malla de pinza dibujada). La «pinza virtual» que se veía era el **oclusor** de la pinza real (`oclusion_pinza`, 81-92 % de los frames): una cápsula geométrica (radio 2,5 mm × 1,5, punta +5 mm) que dejaba ver la cámara completa; bajo la almohadilla la cámara ve la hoja blanca → «tubo blanco» con punta redondeada pegado a la pinza y desplazado (iba en la punta *alineada* y elevada al agarrar, no en el rayo de la punta real). Con la punta estimada dentro del tejido (`punta_dentro_tejido` 37-94 % de los frames por mano) la banda de profundidad le dibujaba un borde de hundimiento: el drill no tiene física, la «deformación» era solo visual.
- **Pinza virtual eliminada:** el renderer ya no genera mallas de instrumento (ni sombra ni AO de pinza) en ninguna modalidad; `render.pinza_virtual`/`pinza_virtual_ar`/`pinza_sombra_ar` se leen y se ignoran (informe: `pinza_virtual_eliminada`, `pinza_virtual_config_ignorada`). El cursor del ratón (`u`) ya no dibuja pinza. La interacción (agarre, contacto, corte, colisiones de tejido en procedimientos) sigue usando la punta rastreada real.
- **Oclusor:** compuerta por píxel en el post (`solo_pixeles_pinza: true`): solo pasan píxeles oscuros respecto a la hoja (V < 0,70·vref) o saturados (funda de color); `profundidad: false` (pinza real siempre delante); `dilatacion` 2,5; posición en el rayo de la punta real (sin alineación ni elevación).
- Pruebas: `tests/test_v1_3_56.py` (píxeles medidos en la captura 12:56:41, render GL con hoja blanca vs pinza negra, flujo con alineación de 12 mm).

## 1.3.55 (sobre 1.3.54) — Sin pinza virtual fantasma + apertura automática de la pinza
Parche tras el informe de Oswaldo (13 dic 2026): «siguen apareciendo las pinzas virtuales» y la pinza derecha se leía siempre CERRADA.
- **Sin pinza virtual fantasma**: con `render.pinza_virtual: false` (y `_ar`) y el seguimiento de cámara activo, **ninguna** pinza se dibuja, vea o no el tracker su mano en ese frame. Antes solo las manos vistas llevaban `novis`: una mano **congelada** (Freeze `f`/`F` o la barra) que el tracker perdía se dibujaba como pinza virtual (comprobado con `test_v1_3_55`). Solo el cursor del ratón (`u`) se dibuja. Las claves booleanas de `config.yaml` aceptan texto (`"false"`, `no`, `off`: `bool("false")` era `True`). El informe lleva `calibracion_pinzas.pinza_virtual_frames_dibujadas` (debe ser `{}`).
- **`core/grasp.AperturaAuto`** (`tracking.apertura_auto`): si el umbral de ABIERTA calibrado nunca se alcanza (2 cintas separadas con apertura ≤ 0,85 × umbral durante ≥ 45 frames), `GraspMonitor` usa un umbral efectivo (0,9 × p80 de las aperturas con 2 cintas, ≥ 1,1 × umbral de cierre; solo baja el de apertura y se deshace solo). Caso real: derecha calibrada abierta a 0,56 (umbrales 0,196/0,365) pero a la distancia de trabajo 0,21-0,27 → CERRADA 100 s, 0 agarres. Aviso en consola + `calibracion_pinzas.apertura_auto` en el informe. `enabled: false` = 1.3.54.
- Sin cambios: `dt = 1/60`, `ADAPT_MIN_FRAC`, `hold_frames`, clamp de 300 ms, sombra analítica 0,45, `solver.push`, `render.pinza_virtual: false` por defecto.

## 1.3.54 (sobre 1.3.53) — Shader realista (colecistectomía)
Salto visual tipo LAP Mentor sin salir de Python/ModernGL, activo por defecto en `colecistectomia` (`render.shader_realista`).
- **`sim3d/shader_realista.py`**: GLSL **inyectado** sobre `VS_MESH`/`FS_MESH`/`FS_POST` (las constantes de 1.3.29 no cambian; solo inserta líneas, así que las anclas de `sombra`, `render_d.detalle/sangrado/ao/sombra_mapa`, `oclusion` y el espejo de pantalla siguen únicas). `uniform mid` = material por dibujo (`MAT`: hígado/lecho 1, vesícula 2, grasa 3, conducto 4, arteria 5, vena 6, serosa 7, peritoneo 8, didáctico 10), `real_on` (tecla `w`, sin recompilar), `use_rest` + atributo `rp_r` (posición de reposo del tejido: el relieve no se desliza al deformar).
- Iluminación: GGX doble lóbulo (nítido de película serosa + ancho) con Fresnel de Schlick bajo la luz coaxial (1/d²), wrap + SSS aproximado con tinte por material (cálido en grasa, verde-bilis en vesícula/conductos), realce de silueta en vasos/conductos, oclusión por curvatura (derivadas de la normal) y por **contacto analítico** con las cápsulas de las estructuras (hasta 48 segmentos en uniforms; sin pasadas ni texturas nuevas), rebote rojizo de cavidad.
- Relieve: glóbulos adiposos por ruido celular 3D con gradiente **analítico** (sin escalones de `dFdx`), abombamientos de vesícula/hígado/serosa por gradiente de fbm en espacio de objeto, capilares ramificados (crestas de ruido con *domain warping* que aparecen y se pierden).
- Post: ACES fílmico (exposición 0,85) + saturación ligera + viñeta óptica sutil, en los 4 programas de post (OpenCV, oclusor, pantalla GLFW y pantalla con oclusor), así `test_frame_gl_igual_que_opencv_con_hud` sigue igual.
- `app3d`: `shader_realista.resolver` (config.yaml `render.shader_realista` true/false manda; `auto` = JSON del procedimiento o `PROCS_DEFECTO`), tecla `w`. Con `false` la imagen es idéntica byte a byte a 1.3.53 (los golden de 1.3.29 se comprueban así).

## 1.3.53 (sobre 1.3.52) — Bloque C
Dos ejercicios de destreza nuevos (teclas D y O), anatomía AR por contacto, engrapadora 35/60 mm y arreglo de la flecha arriba.
- **`sim3d/drills_v1353.py` · Drill D · Needle Targeting** (`drill_needle_targeting`): `Diana` (centro, normal, radio interior 6/5/4 mm, borde) a distintas alturas y orientaciones (`LAYOUT_DIANAS`, normal inclinada hacia el trocar). Reusa `CurvedNeedle` (agarre, transferencia, `rotate_in_holder`, Reset Needle `N` + botón): el segmento de la punta entre frames cruza el plano de la diana → dentro del radio = paso; ángulo entre `tip_dir` y la normal ≤ tolerancia (30/25/20°) = anillo verde (`fx needle_ok`), si no amarillo (`needle_bad`). Borde (`rim_dist`) = error `borde_diana` + halo rojo; soltar la aguja = `aguja_suelta`. Residente/cirujano: mano requerida alterna D/I (transferencia obligatoria). Flechas de giro con el plano de la aguja conteniendo la normal. Métrica `dianas_limpias`.
- **Drill O · Ring Tower Transfer** (`drill_ring_tower`): `Varilla` = `CurveXPBD` de 14 nodos con `w[0] = w[1] = 0` (empotrada), forma en reposo curva/inclinada (`rod_rest_shape`) y retorno elástico; se duerme en reposo (coste ~0,03 ms/frame). `Anillo` de color que se desliza por la curva (parámetro `s`), sale por la punta, se transfiere y se ensarta en la torre del mismo color; soltado fuera = cae (`anillo_caido`), torre equivocada (`torre_equivocada`), sin transferencia en residente/cirujano (`sin_transferencia`). Flexión (desplazamiento máx./longitud) > umbral ámbar/rojo (0,12/0,25 → 0,08/0,18 por nivel) colorea la varilla; rojo = halo rojo `fx force`, evento de exceso y tensión excesiva hacia las métricas uniformes. Métricas `anillos_colocados`, `flexion_excesiva_eventos`.
- **`sim3d/anatomia_ar.py`** (`anatomia_ar`): zonas (polilínea con radio o triángulo) en coordenadas del campo, proyectadas sobre los triángulos de la superficie de la malla (`T.surface()`, caras que miran a la óptica) y redibujadas con las posiciones actuales del tejido (siguen la deformación); sin malla usa un relieve sintético. Presets `pelvis_recto`, `vats`, `inguinal` (`preset_para(proc)`; si el procedimiento trae estructuras con nombre parecido se usan sus trazos). Contacto: punta de la pinza con rol `grasper` a ≤ 2,5 mm del parche durante 0,2 s → parche verde semitransparente (α 0,45) + etiqueta + acierto/error en modo pregunta. Teclas `A` (on/off) y `D` (preset). Métricas `anatomia_aciertos`, `anatomia_errores`.
- **`sim3d/engrapadora.py`** (`engrapadora`): rol del selector; cartuchos 35 mm (vascular, filas a ±1,2 mm) y 60 mm (lineal, ±1,8 mm) con `G`; línea de grapado desde la punta hacia el trocar; banda AR verde (vaso dentro), ámbar (vaso sobresale) o blanca. Cerrar = compresión con barra en el HUD (`compresion_s` 3,0 práctica / 10,0 realista, `M`); abrir antes cancela; con la compresión completa el pedal dispara: dos filas de grapas plateadas y corte entre ellas. `aplicar_a_vasos`: vaso dentro = sellado + corte limpio sin sangrado; parcial = corte con sangrado. Métrica `grapados`.
- `app3d`: `_tick_v1353` (engrapadora + anatomía en cada frame, dentro de `_metricas_tick`), dibujo en `overlay_v1351` (misma capa en OpenCV y GLFW), `_v1353_key` (`A`, `D`, `G`, `M`), informe con `engrapadora` y `anatomia_ar`. **Arreglo**: `_cv_keycode` descarta los códigos de flechas/teclado numérico de GTK (0xFF50–0xFF58, 0xFF95–0xFF9F) antes de `& 0xFF`, así la flecha arriba ya no llega como `R` (Reset Needle). Menú: R–Z, D y O en una fila de 11 tarjetas (cabe en 720 px). Columnas nuevas al FINAL de los CSV.

## 1.3.52 (sobre 1.3.51) — Bloque B
Sutura y nudo intracorpóreo con hilo VIRTUAL (sin hilo físico), guías para pinza recta y dos ejercicios nuevos (teclas Y y Z).
- **`sim3d/sutura_virtual.py`**: `CurvedNeedle` (arco rígido ½ círculo, radio 10–14 mm; `pose`, `tip_pos`, `eye_pos`, `tip_dir`, `normal`): la mano que CIERRA la mordaza a ≤ 4 mm del cuerpo la agarra y la mueve/orienta con su eje (`frame_from_axis` + roll); la otra mano cerrando sobre ella = transferencia sin saltos; `reset()` = Reset Needle; `rotate_in_holder()` = pronar/supinar (`l`/`L`). `HiloVirtual(CurveXPBD)`: 60–96 nodos, nodo 0 acoplado al ojo de la aguja, auto-colisión por rejilla espacial 3D de celda 2,5·r_hilo (27 celdas, vectorizada, igual a la fuerza bruta), colisión con las cápsulas `ToolCollider` de ambas pinzas, fricción de capstan (los nodos que tocan la pinza contraria se quedan en su vástago al enrollar), cola amarilla (último 15 %); paso vectorizado por slices (aristas por subpaso, flexión una vez por paso) → lógica del drill ~1–1,6 ms/frame.
- **Paso por tejido (`StitchTracker`, `Herida`)**: objetivos amarillo→verde (entrada = la punta cruza la superficie hacia abajo dentro del radio; salida = cruza hacia arriba en el borde opuesto), `fx_events.needle` verde (≤ 20° con la normal) / amarillo; extraer la aguja → el hilo pasa por el tejido (ancla que se desliza 0,4 s); tensar (cuerda ojo-ancla / reposo ≥ `tension_ok`) → los bordes se aproximan (gaussiana, animado 0,5 s). Pasar fuera del punto (a < 4 radios) = error `punto_fuera`.
- **Nudo (`KnotTracker`)**: enrollamiento = máx(winding geométrico de los segmentos del lado de la aguja alrededor del eje de la pinza contraria, ángulo barrido por el hilo alrededor de ese eje mientras está en contacto); ≥ 1 vuelta = seminudo, ≥ 2 = nudo de cirujano. Tomar la cola amarilla con esa pinza y traccionar en direcciones opuestas (≥ 120°) con ambas cuerdas ≥ `tension_ok` durante 0,15 s → destello verde (`fx_events` tipo `knot_ok`), lanzada registrada y cierre bloqueado; si no: micro-guía «Aprieta más el nudo» / «Tensa en escuadra». Tensión excesiva = cuerda > 1,12·reposo → métricas uniformes.
- **Guías**: flechas verdes curvas de pronación/supinación alrededor del vástago cuando la normal de la aguja se aparta > 25° de la tangente de la herida (plano de ataque) y micro-guía textual por paso abajo a la izquierda; botón **Reset Needle** clicable. Todo se oculta con Hide UI (`H`). Se dibuja dentro de la capa del drill (misma ruta en OpenCV y GLFW).
- **Drill Y · Nudo virtual** (`drill_nudo_virtual`): punto ya pasado en una incisión corta; valor requerido 2 (1 nudo de cirujano o 2 seminudos; residente exige el de cirujano; cirujano: valor 3).
- **Drill Z · Sutura continua** (`drill_sutura_continua`): enterotomía de bordes paralelos (6 mm) con 4 puntos guiados, aproximación progresiva y nudo final (estudiante seminudo, resto nudo de cirujano); radio del objetivo 4/3/2,5 mm.
- `app3d`: eje trocar→punta por pinza para estos drills (`_tool_axes_drill`), teclas `N` (1.3.53: ya no `R`, que era la flecha arriba en OpenCV) y `l`/`L` (`_drill_key`, sin chocar con `n` paso, `r` reiniciar ni `i/I/e/f/F/H`), clic en el botón y `hide_ui`/tensión del hilo hacia las métricas. `metricas_uniformes`: pesos por defecto para los dos drills. Menú: R–Z en una fila.

## 1.3.51 (sobre 1.3.50) — Bloque A
Base arquitectónica para los Bloques A/B/C, feedback visual sustituto de háptica, métricas uniformes y dos ejercicios nuevos (teclas W y X).
- **`sim3d/tool_collider.py`**: `ToolCollider` único por pinza (cápsula `p_tip, p_shaft, r_tip, r_shaft, jaw, axis, hand, role`) + distancias punto-segmento y segmento-segmento (Ericson) para pinza-pinza, pinza-vaso, pinza-esponja y luego hilo/anillos.
- **`sim3d/fx_events.py`**: cola unificada de efectos con TTL 0,15–0,35 s (`points()` para GL_POINTS y `draw()` 2D): pinzado correcto (anillo cian 4→8 mm), aguja verde/amarilla según ángulo con la normal, halo rojo (choque/fuerza), chispas+humo monopolar, arco azul bipolar, chorro pulsátil y coagulación. Se dibuja en una capa propia (OpenCV y GLFW, cacheada por clave).
- **`sim3d/curve_xpbd.py`**: solver XPBD 1D separado de `XPBDSolver` (NumPy puro): 8–12 subpasos, 60–120 nodos, distancia + flexión (Gauss-Seidel por colores vectorizado), anclaje `w[i] = 0`, LRA, suelo y auto-colisión con hash espacial 3D de celda 2,5·r_hilo (igual que la fuerza bruta en las pruebas).
- **`sim3d/tension_map.py`**: `solver.stretch[t]` → estiramiento por vértice → rampa suave neutro→ámbar (`tear.warn_stretch`)→rojo (`tear.stretch`) sobre `vcol`; `Tissue3D` guarda `last_stretch` y el render sube `b_col` solo si cambia (`render.mapa_tension`, true). Tracción excesiva y pinzado correcto empujan `fx_events`.
- **`sim3d/metricas_uniformes.py`**: economía de movimiento (cm por mano, `lost == 0` y 0,5 mm < paso < 40 mm), colisiones pinza-pinza con histéresis (< 2·r_tool, rearme > 2·r_tool + 4 mm), tensión excesiva (eventos y s), salidas de campo (eventos y s), dt acotado a 300 ms. Penalización por pesos (`sim3d_gpu.metricas_uniformes.pesos`): **0 en los ejercicios legacy**. Columnas nuevas al FINAL de `progreso.csv` y `entrenamiento.csv` (cabeceras antiguas se actualizan sin descolocar filas).
- **Drill W · Disección con energía** (`drill_energia`, `vessel_energy.py`): fascia vaporizable sobre vasos `VesselSegment(p0, p1, r0, r_curr, temp, sealed, charred, cut)`; monopolar/hook vaporiza (humo+chispas) y lesiona vasos sin sellar; bipolar CERRADA + energía sella (`Max` ~1,0 s / `Min` ~1,5 s), `r_curr = r0·(1 − 0,55·sealed)`, rojo→blanco→carbón, arco azul, `Seal`/`Cut` en la barra; 0,3 s más de energía acciona la cuchilla. Corte limpio entre 2 sellos separados ≥ 6/7/8 mm (o sobre tramo sellado); sin sellar = sangrado arterial pulsátil con charco y complicación, controlado al instante coagulando el muñón.
- **Drill X · Esponja móvil** (`drill_esponja`, `mobile_sponge.py`): cuerpo rígido plano 3 GDL (`pos_xy, yaw, vel_xy, omega`), 4 subpasos, Coulomb stick-slip (`μ_k = 0,75·μ_s`); nodos base `w = 0` que siguen `(pos_xy, yaw)`; una pinza CERRADA en el borde la sujeta (contratracción); moverla de más = error.
- **Selector rápido de instrumento** (`instrumentos.py`): barra compacta + teclas `i`/`I` (Grasper, Maryland, Tijera, Bipolar, Monopolar/Hook, Engrapadora, Succión/Irrigación), `e` Min/Max, **Freeze** (`f` mano asistente, `F` la otra) y **Hide UI** (`H`); clic en la barra no cierra la pinza del ratón. Las pinzas llevan `role`/`modo_energia`; los motores legacy los ignoran. El pedal también activa la mano con rol de energía.
- `render.pinza_virtual: false` se mantiene; `solver.push`, `dt = 1/60`, `ADAPT_MIN_FRAC`, `hold_frames`, clamp de 300 ms y sombra analítica sin cambios. Progresión: los drills nuevos siguen el bloqueo obligatorio (`entrenamiento.progresion.sin_bloqueo` los abre).

## 1.3.50 (sobre 1.3.49)
Pinza virtual fuera en todas las modalidades y profundidad con la pinza cerrada. Las teclas R–V no cambian.
- **Sin pinza virtual en ninguna modalidad** (`render.pinza_virtual`, por defecto `false`): además de AR (`render.pinza_virtual_ar`, 1.3.48), el laparoscopio virtual (`v`) o sin hoja ya no dibuja la pinza de las manos reales (la punta rastreada sigue siendo el punto de interacción). `true` = como 1.3.48/1.3.49.
- **`_tip_depth` con la pinza cerrada sin referencia abierta** (`app3d.py`, `jaw_calib.py`): sin frame abierto previo (nada congelado) y con 1 blob, el área (2 fundas fusionadas) se divide por `k_fusion_de(mano)` (`k_fusion` calibrado, acotado a [1, 2], guardado en `calibracion_pinzas.json`; archivos viejos sin la clave usan `K_FUSION_DEFECTO` = 1,5) y luego se usa el `marker_mm` de UNA funda. Con la pinza abierta y 1 funda ocluida NO se divide (fix 1.3.43); con profundidad congelada se conserva. Informe: `calibracion_pinzas.k_fusion_por_mano`.
- **Mira de calibración con `dist`** (Phys): `jaw_cal_overlay_data` proyecta con `cv2.projectPoints(..., K, dist)`.
- **Continuidad de borde más estricta** (Phys, `tracking.jaw_border_continuity_frac`, 0,10 × altura ≈ 70 px en 720p; antes 0,25): evita que un objeto fijo del borde robe el seguimiento.

## 1.3.49 (sobre 1.3.48)
Ajustes de la calibración guiada y de la punta tras las pruebas con las fundas reales (grasper 18,6 mm, Maryland 17,5 mm, tijera 16,8 mm y portaagujas 11 mm de largo interior), revisados con Phys. Las teclas R–V no cambian.
- **UI de la calibración:** mientras dura, el panel del HUD de arriba a la izquierda no se dibuja (tapaba el ID 0). En los 4 toques el cartel grande va al **centro** (en abierta/cerrada sigue abajo) y se dibuja una **mira** sobre el marcador pedido (proyectada con la pose congelada; verde = congelada, naranja = en vivo, roja = hoja movida) y un **punto en la punta detectada**, con la línea del offset.
- **Pose congelada en los toques** (`ar.FrozenPose`, `calibracion_mordazas.pose_congelada`): 8 frames estables con los 4 marcadores (rotación: media por SVD; traslación: mediana) y se usa en los toques aunque se vean < 2 marcadores. **Guarda anti-movimiento:** con ≥ 2 marcadores visibles, si su reproyección contra la pose congelada supera 13 px durante 6 frames seguidos, avisa («Se movió la hoja o la cámara») y re-congela al volver a ver los 4.
- **Ancla de la pose con 2 marcadores** (`aruco.dos_max_giro_ancla_deg` / `dos_max_traslacion_ancla_mm`, 4° / 15 mm): además de la guarda por frame, el refinado se compara con la última pose resuelta con ≥ `min_markers`; corta la deriva acumulada tipo bisagra. Informe: `refinados_rechazados_ancla`.
- **Punta = extremo distal robusto de la funda** (`tracking.jaw_tip_mode: distal`; `centroide` = 1.3.48): eje PCA del blob si l1/l2 ≥ 2,5 y está a ≤ 40° del vástago (entrada del vástago de `ShaftEstimator`; sin ella, la esquina inferior de la mano); si no, la dirección del vástago. Percentil 95 sobre el eje, acotado a 1,5 × √área desde el centroide. Con 2 cintas, la **unión** de las dos (mismo punto abierta y cerrada); la apertura sigue entre centroides (umbrales intactos). Informe: `calidad_tracking.punta`.
- **`marker_mm` por mano** (profundidad): en cada toque, distancia real cámara → marcador **a lo largo del rayo** (pose congelada, `o = -Rᵀt`) y área del blob cerrado; corregida por `k_fusion = A_cerrada / A_una cinta` (pasos 1-2, acotado a [1, 2]; 1,5 si falta). Mediana de los 4 toques acotada a 5-35 mm. Se guarda en `calibracion_pinzas.json` (`marker_mm`; archivos viejos sin la clave usan `tracking.depth.marker_mm`) y `_tip_depth` la usa para esa mano.
- **Filtro de borde por continuidad** (`tracking.jaw_border_continuity`): un blob que toca el borde se conserva si está a ≤ `jaw_max_jump_frac` de la posición previa de esa mano; sin posición previa o lejos, se descarta como en 1.3.45. `hold_frames` sin cambios.
- **Calibración: frames retenidos fuera.** Con `jaw_robust: false`, un frame con la cinta perdida (`lost > 0`, posición retenida) ya no cuenta como «pinza quieta».
- **V mínimo con techo:** al calibrar colores (asistente y clic), `lower V = min(85, max(30, V - dv))`; `hsv_problems` avisa (sin anular el rango) si `lower V > 120`.
- **Toques:** valen si el marcador pedido es el más cercano de los 4 y está a ≤ 100 mm (`alineacion.max_lejos_mm`, antes 60); sigue el rechazo por error residual > 15 mm.

## 1.3.48 (sobre 1.3.47)
Sin pinza virtual en AR y calibración guiada por mano. Las teclas R–V no cambian. Capturas en `docs/manual/calibracion_*.png`.
- **Sin pinza virtual en AR** (`render.pinza_virtual_ar`, por defecto `false`): la pinza/punta virtual no se dibuja sobre la cámara (ni su sombra ni su oclusión ambiental); la punta rastreada y ABIERTA/CERRADA siguen siendo los puntos de interacción invisibles y la pinza real sigue ocluyendo el tejido. En el laparoscopio virtual (`v`) o sin hoja se dibuja como siempre (y sin oclusor de cámara). `true` = 1.3.47; `render.pinza_sombra_ar` conserva la sombra.
- **Calibración guiada, una mano a la vez** (tecla `c`; `z` cancela; `1`/`2` = una mano): por mano pinza ABIERTA → CERRADA → 4 toques de alineación, con cartel grande, **captura automática** tras ~1,5 s estable con cuenta atrás, comprobación de color en vivo (% de imagen y nº de cintas) y repetición automática de una mano que sale invertida o con error > 15 mm. Mismos umbrales por mano (`grasp.por_mano`), ahora también guardados/cargados en `calibracion_pinzas.json`. Clave `calibracion_mordazas` (`hold_s`, `auto`, `archivo`, `alineacion`). Lógica en `endotrainer/tracking/jaw_calib.py`.
- **Alineación punta-hoja** por mano: toca con la punta cerrada los centros de los marcadores 0-1-2-3 (puntos 3D conocidos, z = 0); desplazamiento + escala/giro solo si es robusto (escala 0,90-1,10, giro ≤ 6°, mejora ≥ 1 mm). Se aplica (x, y) a la punta de interacción de las pinzas reales; el error residual en mm sale en el cartel final, la consola y `tracking.calibracion_pinzas` del informe. `a` / `3` / `4` repiten solo la alineación.
- **Hoja con 2 marcadores:** pose refinada desde la anterior con guardas (`aruco.dos_marcadores`, `dos_max_reproj_px`, `dos_max_giro_deg`, `dos_max_traslacion_mm`, `dos_suavizado`); `retener` = congelar como 1.3.47. Informe: `frames_pose_refinada_2_marcadores`, `refinados_rechazados`.
- **Segunda mordaza:** límite de separación escalado con el tamaño de la cinta (`tracking.jaw_second_far_*`) y mínimo de la 2.ª cinta medido contra UNA cinta (`jaw_second_ref_base`). Informe: `frames_pareja_separacion_escalada`.
- El 2D (`main.py`, teclas `j`/`k`) conserva su calibración de 2 pasos; la guiada es del 3D.

## 1.3.47 (sobre 1.3.46)
Ajustes del calentamiento tras las respuestas de Oswaldo. Las teclas R–V no cambian. Capturas reales en `docs/manual/` (se regeneran con `python tools/capturas_manual.py`; los paneles usan alumnos ficticios de ejemplo).
- **Bloqueo obligatorio de drills** (`entrenamiento.progresion.bloqueo_obligatorio`, por defecto `true`):
  - un drill abre con ≥ 2★ en el anterior; si no, la tarjeta lleva candado, la tecla/Enter/doble clic muestran el motivo y `--proc drill_*` se rechaza antes de abrir cámara o ventana;
  - una dificultad forzada (`--dificultad`, `dificultad_drill`) no supera la ganada (el HUD avisa);
  - los procedimientos N0–N4 siguen sin bloqueo;
  - `false` vuelve al comportamiento de 1.3.46 (solo recomienda).
  ![Menú con candados](docs/manual/menu_calentamiento.png)
  ![Aviso de bloqueo](docs/manual/menu_bloqueado.png)
- **Desbloqueo del instructor («libre»):** en Mi progreso → Instructor, `L` o clic en «Libre» alterna al alumno elegido. Se guarda como historial en `sessions/entrenamiento_desbloqueos.csv` (última fila manda, con el mismo guard anti-fórmula). También `progresion.libres: [alumnos]` en `config.yaml`; `progresion.instructor_desbloqueo: false` desactiva la tecla. Sin cuentas ni contraseña: lo protege el control del equipo.
  ![Instructor: alumno libre](docs/manual/progreso_instructor_libre.png)
- **Umbrales de estrellas configurables** (`entrenamiento.puntuacion.estrellas_2` / `estrellas_3`, por defecto 60 y 85, con `estrellas_2 < estrellas_3`; valores no válidos se ignoran con aviso).
- **Corte (drill V) configurable** (`entrenamiento.corte.acepta: [mordaza, energia]`): la pinza CERRADA, la energía o cualquiera de las dos (por defecto las dos, como en 1.3.46).
- **Vista de instructor ampliada:** todos los alumnos de `entrenamiento.csv` y `progreso.csv` con dificultad actual por drill (E/R/C), drills abiertos (k/5), casilla Libre y lista desplazable.
  ![Instructor](docs/manual/progreso_instructor.png)
- **Habilidades:** indicador del siguiente nivel por drill («Residente: bloqueado · faltan 2 ses. con ≥2★ (0/2)») y candado en los drills bloqueados.
  ![Habilidades](docs/manual/progreso_habilidades.png)
- **Manuales:** [docs/GUIA_PRIMER_USO.md](docs/GUIA_PRIMER_USO.md) (sección «Calentamiento antes de operar») y este archivo, con capturas de los cinco drills, la tarjeta final y las pestañas de Mi progreso.
  ![Puntería](docs/manual/drill_posicion.png)
  ![Agarre](docs/manual/drill_agarre.png)
  ![Transferencia](docs/manual/drill_transferencia.png)
  ![Clips](docs/manual/drill_clipaje.png)
  ![Corte](docs/manual/drill_corte.png)
  ![Tarjeta final](docs/manual/tarjeta_final.png)
  ![Procedimientos](docs/manual/progreso_procedimientos.png)
  ![Menú de un alumno libre](docs/manual/menu_libre.png)
- Sin cambios en `web/`, en el motor de física ni en los procedimientos.

## 1.3.46 (sobre 1.3.45)
Calentamiento tipo FLS con las pinzas reales, progresión adaptativa, mecánicas de juego y panel de habilidades. Inspirado en el entrenamiento por etapas de Laptitude. **Sin sensores** (excluidos por ahora). No incluye el plan del perfil LOQ.
- **Drills en 3D/AR** (`sim3d/entrenamiento.py`, motor `drill` en `sim3d/drill_engine.py`):
  - Se juegan sobre una almohadilla plana alineada con la hoja ArUco y con las pinzas seguidas por cámara (cintas cian/verde y mordaza ABIERTA/CERRADA). También funcionan con el ratón.
  - Teclas del menú gráfico:
    - **R** puntería (tocar objetivos; desde residente, mano alterna y distractores);
    - **S** agarre y colocación;
    - **T** transferencia bimanual (peg transfer adaptado);
    - **U** clips en zona marcada;
    - **V** corte de forma (círculo, con mordaza cerrada o energía).
  - CLI: `--proc drill_posicion|drill_agarre|drill_transferencia|drill_clipaje|drill_corte`, `--dificultad estudiante|residente|cirujano` y `--demo`.
- **Fuera, con motivo** (en el JSON, `entrenamiento.fuera`):
  - endoloop: sin física de lazo ni detección del lazo;
  - gancho bajo tensión: ya existe con física real en apendicectomía, colecistectomía y pelvis;
  - nudo intracorpóreo: el seguimiento no ve el hilo; el nudo se practica en Anastomosis con k/K.
- **Medición:**
  - Tiempo: el reloj arranca al ver la primera pinza.
  - Errores detectados por tipo.
  - Economía de movimiento: recorrido 3D de cada punta, con filtro de temblor < 0,5 mm y de saltos > 30 mm.
  - Precisión media en mm.
- **Puntuación orientativa** estilo FLS: `100·(t_corte − t − penal·errores)/t_corte`. **APROXIMADO, no validada; no es métrica clínica.**
- **Estrellas:** 1★ completado, 2★ ≥ 60, 3★ ≥ 85 y sin errores.
- **Progresión adaptativa por alumno y drill** (estudiante → residente → cirujano):
  - Sube con 2 sesiones seguidas de ≥ 2★.
  - Baja con 3 sesiones seguidas sin estrellas.
  - Una dificultad forzada no cuenta.
  - El siguiente drill se «desbloquea» con 2★ en el anterior. En 1.3.46 solo recomendaba; desde 1.3.47 bloquea (`progresion.bloqueo_obligatorio`, ver arriba).
- **Juego:**
  - Récord personal (puntuación y tiempo).
  - Racha de días.
  - Reto del día, determinista por fecha y alumno.
  - 8 medallas.
  - Rango global: la dificultad mínima alcanzada en los 5 drills.
- **CSV aparte:** `sessions/entrenamiento.csv`. Usa `;`, BOM, coma decimal, `clean_alumno` y el mismo guard anti-fórmula `_fmt`. `progreso.csv` no se toca.
- **Menú gráfico:**
  - Grupo «Calentamiento» arriba, con estrellas, dificultad, récord, desbloqueo y reto.
  - Si hoy aún no hubo calentamiento, el cursor empieza en el drill recomendado.
- **Mi progreso (P), con pestañas** (Tab o 1/2/3):
  - **1 Procedimientos:** la de siempre.
  - **2 Habilidades:** curvas de puntuación y tiempo por habilidad, dificultad, k/N para subir, récord, racha, reto, medallas y curva de procedimientos.
  - **3 Instructor:** comparativa de todos los alumnos de este equipo, con la media de las 5 últimas sesiones por drill y por procedimientos. Enter o clic abre las habilidades de ese alumno.
- **Tarjeta final del drill:**
  - Estrellas, récord, cambio de dificultad, reto cumplido y medallas nuevas.
  - Consejos sacados solo de lo medido.
  - N = siguiente, R = repetir.
- **Rendimiento:**
  - El drill no llama al solver XPBD; la lógica cuesta ≈ 0,05 ms por frame. Malla como mucho `baja`.
  - Capa del drill:
    - OpenCV: se dibuja antes del HUD.
    - GLFW: va sobre la capa del HUD y solo se rehace si cambia algo visible.
  - Los procedimientos no cambian.

## 1.3.45 (sobre 1.3.44)
- Revisión anatómica de Anat del contexto de la colecistectomía, aprobada por Oswaldo:
  - Duodeno con píloro, D1 de ≈ 6 cm y D2 medial (x 0,062–0,065). StatPearls, PMID 29494012.
  - Caudado/S6 bajo el surco de Rouvière. Péré 2020, PMID 32681224.
  - S4b/S5 en contacto con la placa cística. PMID 29083749.
  - Flexura hepática fuera del hígado. Polychronidis 2005, PMID 15938598.
  - Redondo hacia la pared anterior, más el falciforme como primitiva `lamina` con SDF exacto.
  - Epiplón mayor sobre el transverso y epiplón menor.
  - Fondo de r 10,5 mm y VCI oculta reubicada.
- Duodeno crítico del núcleo recortado a x 0,032–0,059 (r 6 mm). **Cambia la vista sin contexto:** golden de colecistectomía actualizado.
- Puntaje del contexto:
  - Hígado −3/−5, ligamento −1/−2, epiplón 0/−3, pared −2/−3.
  - Energía en hueca −12 una vez por episodio.
  - Energía junto al duodeno crítico −12 (peso por tipo de crítica; también con el contexto apagado).
  - Literatura: PMID 15376204, 8044385, 10737583, 16966035, 37856971.
- Tras la prueba en la LOQ (v1.3.44-prueba):
  - Orientación corregida: con la hoja canónica (ID 0 arriba a la izquierda), el hígado queda arriba (`hoja_giro_deg` 180 en colecistectomía; óptica virtual umbilical; golden actualizado).
  - Pinzas fantasma corregidas: se descartan los objetos del color de la cinta que tocan el borde de la imagen, con un aviso.
  - Cronómetro de sesión mm:ss en el HUD y en la tarjeta de resumen (= `duracion_s`), con puntaje orientativo en vivo.
  - HUD compacto por defecto (chips, alertas, `h` = detalle completo), letra escalada a la resolución y panel `g` compacto.
  - Capa del HUD de la ventana GLFW cacheada por contenido: en la caja, de 7,6 a 0,8 ms.
- Revisión de orientación de Anat con la hoja canónica:
  - Giro de la hoja 180 en colecistectomía, hemicolectomía derecha, gastrectomía distal e Ivor abdominal (óptica virtual umbilical propia).
  - Pelvis con giro 90 (`hoja_giro_deg` 0/90/180/270).
  - Espejo en los datos para hemicolectomía izquierda, RAB y VATS (x → W − x) y para Ivor torácica (y → H − y).
  - Apendicectomía, TAMIS (x de derecha a izquierda del paciente en litotomía) y anastomosis sin cambios.
  - Vista 2D de la web congelada sin reflejar (paridad 2D/3D rota en esos 4 modos, aceptado).
  - Trocares APROXIMADOS.
  - Literatura:
    - Gill 2011 (PMID 21638184): manipular la imagen en box cambia el rendimiento; no se refleja la imagen.
    - Miura 2019 (PMID 31182748): la imagen especular es de lo más difícil en cirugía colorrectal laparoscópica.
    - Watanaskul 2023 (PMID 36244050): la posición en TAMIS varía con la localización de la lesión.
  - Propuesta no aplicada: tecla `m` como espejo de datos.
- Web congelada; `sim3d_gpu` se trata como solo escritorio en el test de la web.

## 1.3.44 (sobre 1.3.43)
- Contexto anatómico de la colecistectomía (`--contexto on`, APAGADO por defecto): hígado, ligamento redondo, duodeno, antro, colon, epiplón y peritoneo procedurales en la caja Medclimber (32 × 26 × 37 cm exteriores); el contacto con ellos genera alertas que cuentan en el puntaje (lesión mecánica / energía por clase de órgano, precedencia de las críticas, zona de exclusión), aspecto realista con shader propio, halo de las críticas en alerta y óptica virtual umbilical con test de oclusión. `perf_bench --ab-contexto off,on`. Apagado: imagen y puntaje idénticos a 1.3.43. Cámara: verificación del FOURCC/FPS real con reintentos y aviso de cámara lenta. Web congelada.

## 1.3.43 (sobre 1.3.41)
- Ventana GPU opcional (`--display glfw`, `pip install glfw`; defecto OpenCV) con lectura bajo demanda desde un FBO propio; `Camera.read_latest`, `VisionWorker.poll/try_submit`; fix de profundidad ×1,41 con una cinta; opciones de exposición/balance de blancos (OFF); colisión CSR tras `fisica_perf.colision_csr` (OFF); ports menores de la 1.3.42 de Oswaldo. Versión web congelada (sin actualizar).

## 1.3.41 (sobre 1.3.40)
- Migración de `config.yaml`: versión comprobada en el texto releído (arranques simultáneos), la copia `.bak` más antigua nunca se rota, y un Ctrl+C justo tras el reemplazo no borra la copia.

## 1.3.40 (sobre 1.3.39)
- Migración de `config.yaml` endurecida: copia `.bak` solo tras verificar el temporal (exclusiva, reutilizada si es idéntica, máximo 3), `fsync`, sin `.tmp` huérfanos, enlaces simbólicos y archivos no UTF-8 no se reescriben (aviso), BOM conservado, aviso de parámetros que quedan en la copia.

## 1.3.39 (sobre 1.3.38)
- Migración a `config_version: 4` persistida en `config.yaml` (copia con fecha, solo las líneas afectadas, comentarios intactos; si no se puede editar con seguridad solo avisa) y `vision_worker` incluido.
- `informes_fallidos` y `descartados_reset_pendiente` en el informe; `j` y las teclas pendientes toleran un fallo de `save_report`; aviso de `vision_lock` limitado por paso.

## 1.3.38 (defaults conservadores, sobre 1.3.37)
- `vision_worker`, `normales_kernel`, `jaw_robust` y `jaw_scale_norm` apagados por defecto (se encienden en `config.yaml`; ver changelog del README). `config_version: 4` pasa a `false` esos jaw en configs viejas.
- `r`/`j` pendientes no puntúan con visión previa; aviso «pendiente»; `c` y `x` bajo `vision_lock`; aviso de consola limitado a 1/s; validación de `F` también en CPU.

## 1.3.37 (revisión de 1.3.36 + build de rendimiento 1.5/1.2)
- **VisionWorker:** la visión corre en un hilo propio (`tracking.vision_worker`, on por defecto; off = secuencial). Época de reinicio: la tecla r descarta los resultados de visión anteriores (sin agarre fantasma); r/j no se pierden si el candado tarda.
- **Normales Taichi:** `fisica_perf.normales_kernel` (on; off = CPU).
- **Correcciones:** `--bench/--demo` sin `--proc`, fuga de contextos GL, reloj del sangrado, bowel con mano perdida, pase `oclusion` en los timers, menú con `sessions_dir`, `_put` por ROI, y otras de severidad media/baja (ver changelog del README).
- **`alta.bat`:** abre el menú con calidad alta.

## 1.3.36 (oclusión de la pinza real, sobre 1.3.35)
- **Pinza real delante del tejido (oclusión):** antes la cámara era solo el fondo y el tejido virtual tapaba siempre a la
  pinza real. Ahora, por cada pinza real seguida, un oclusor invisible (vástago hacia la entrada real + cápsula de
  mordazas, dilatado) se dibuja en un FBO propio; en el postproceso, donde el oclusor está delante de la escena se ven
  los píxeles de la cámara (la pinza real), con borde y contacto suaves. Con tracking.depth y la punta estimada DENTRO del
  tejido, el tejido la tapa. La pinza virtual de esas manos no se dibuja (su sombra sí). Tecla **x** / `oclusion_pinza`.
  Sin pinza seguida (pose perdida, ratón, guion): compuesto de 1.3.35. Informe: `tracking.oclusion_pinza`.
- **Mordazas:** calibración cerrada/abierta en el 3D (tecla **C**, dos pasos guiados en el HUD); aviso si la apertura "cerrada" sale mayor
  que la "abierta" (cintas mal colocadas o pasos invertidos); umbrales `grasp` al revés en config.yaml se ordenan con aviso.
  `jaw_robust` y `jaw_scale_norm` ON por defecto en la sesión 3D en vivo.
- **Profundidad ON por defecto** (migración a `config_version` 3).

## UI (menús, sin cambio de versión)
- **Menú de procedimientos:** lista legible agrupada por categoría: «Calentamiento» (11 drills) en una columna a la izquierda y los procedimientos N0–N4 en 2 columnas a la derecha; títulos completos en 1–2 líneas con ancho medido (antes: rejilla de 5 columnas de 240 px con títulos cortados y los 11 drills en una sola fila), letra adaptada al tamaño de lienzo, flechas según la geometría real. «Mi progreso»: Habilidades en 4 columnas compactas (antes la 4.ª fila y las medallas se salían de 720 px), Instructor con columnas de ancho medido (antes quedaban fuera Anillos, Proced., Ses., Última, Abiertos y Libre), tendencia por procedimiento en varias columnas (antes se cortaba desde el 7.º). Test: tests/test_ui_menus.py.
