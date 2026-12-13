# Placa ArUco negra de una sola pieza (impresión 3D, un solo filamento)

Reemplazo duradero de la hoja de papel `docs/imprimir/hoja_aruco_A4.pdf` del Endotrainer AR. **Solo se imprime lo negro**; el blanco
(celdas blancas de los marcadores y zona de silencio) es la **superficie blanca mate de la caja**, que se ve a través de los huecos.
Una sola pieza rígida: la posición relativa de los 4 marcadores queda fijada por la impresión, así que **no hay que recalibrar
nada** ni tocar código.

## Geometría (idéntica a la hoja de papel)
Fuente: `endotrainer/sim3d/ar.py` (`make_sheet` L386-412, `sheet_object_points` L48-58) y bloque `aruco` de `shared/endotrainer_data.json` (L2181-2195). El generador lee esos valores.

| Dato | Valor |
|---|---|
| Diccionario | `DICT_4X4_50` (rejilla 6×6 con borde de 1 celda) |
| IDs | 0 arriba‑izq., 1 arriba‑der., 2 abajo‑der., 3 abajo‑izq. (vistos desde la cámara, desde arriba) |
| Lado del marcador | **25 mm** (borde negro incluido; celda = 4,1667 mm) |
| Centros | rectángulo de **150 × 100 mm** (distancia entre centros) |
| Placa completa | **207 × 157 mm**, alto máx. 2,0 mm (cabe en la K1C de 220 × 220; no hay que partirla) |
| Hueco interior libre | 193 × 143 mm (la almohadilla/pad va dentro, como con el papel) |

## Qué contiene la pieza
- **Marcadores** (altura 1,2 mm): borde + bits negros; las celdas blancas son huecos pasantes. Los bits negros que solo se tocaban en
  diagonal se unen con un parche de 1 mm en la esquina común (ID 0: 3 parches; ID 1: 1; ID 2: 2; ID 3: 1). **No hubo islas
  aisladas** en ninguno de los 4 IDs, así que no se necesitaron puentes dentro de los marcadores.
- **Puentes** (8, altura 0,8 mm) del centro de cada lado de cada marcador al marco, cruzando la zona de silencio. Junto al marcador
  tienen un **cuello de 0,4 mm** (una sola línea de extrusión, 2 mm de largo) y luego 1,0 mm de ancho.
- **Marco** rígido (7 mm de ancho, 2,0 mm de alto) a 9 mm del borde de los marcadores, con 6 agujeros de Ø3,4 mm (4 esquinas + 2 al medio)
  para tornillos o cinta.
- Cara de abajo plana (z = 0) para pegar sobre la caja.

## Archivos
- `stl/placa_aruco_negra.stl` — **recomendado**: puentes con cuello fino (cortables).
- `stl/placa_aruco_negra_puentes_finos.stl` — alternativa: puentes de 0,4 mm en todo su largo (pensados para dejarlos sin cortar).
- `generar_placa.py` genera los STL (mallas estancas, verificadas); `validar_placa.py` valida la detección; `vista_previa.py` hace el PNG.
- `resultados_validacion.txt` — salida de la validación.

Regenerar: `pip install numpy trimesh manifold3d shapely mapbox_earcut scipy networkx opencv-python-headless matplotlib` y
`python tools/aruco_placa/generar_placa.py` (usa un venv aparte; no hace falta Taichi ni el venv del simulador).

## Rebanado en Creality Print (K1C, PLA negro MATE)
1. Importa `placa_aruco_negra.stl` (ya está plano sobre la cama, no gires ni escales: **escala 100 %**).
2. Perfil 0.20 mm Standard, boquilla 0,4 mm. Altura de capa **0,2 mm** y primera capa 0,2 mm.
3. Paredes: **activa «Detectar paredes delgadas» (Detect thin walls)** — imprescindible para el cuello de 0,4 mm y los puentes. Paredes 2–3.
4. **Relleno 100 %**, capas superior/inferior 3 (la pieza mide 1,2 mm en los marcadores). Sin soportes.
5. **Sin plancha (Ironing) en la capa superior**, sin «fuzzy skin». Superficie mate: filamento PLA mate; así no hay brillo.
6. **Sin balsa y sin brim.** Usa barra de pegamento en la placa si hace falta. Costura (seam) alineada/atrás.
7. Boquilla ~215 °C, cama 60 °C, primera capa lenta (~30 mm/s). Tiempo estimado: ~30–45 min, ~15 g (estimación, no medido en el laminador).
8. **Revisa la vista previa de capas**: en la capa 1 deben aparecer los 8 puentes y los 4 marcadores completos. Si el laminador omite
   los cuellos, baja el ancho mínimo de pared o usa la variante `_puentes_finos`.

## Montaje
- **La superficie de la caja debe ser blanca MATE** en toda el área de la placa (incluidas las zonas de silencio alrededor de cada
  marcador). Si es brillante o no es blanca, pega debajo una hoja de **papel o vinil blanco mate** más grande que la placa.
- Pega con **cinta doble cara delgada** (p. ej. 3M 9080/VHB fina) bajo los 4 marcadores y el marco, o con adhesivo en barra/spray
  removible; limpia con alcohol isopropílico. Evita capas gruesas (la placa debe quedar plana). Opcional: tornillos pequeños por los agujeros.
- Orientación: ID 0 arriba‑izquierda, 1 arriba‑derecha, 2 abajo‑derecha, 3 abajo‑izquierda **vistos desde la cámara**. Si queda girada, el HUD
  avisa «Hoja ArUco girada» (ver docs/GUIA_PRIMER_USO.md).
- Evita luz directa sobre la placa (brillos). Con `python main3d.py --check` / el asistente debe aparecer **4/4 ✓**.

## Puentes: ¿dejarlos o cortarlos?
Para el detector de OpenCV, un puente de más de ~0,5 mm que une un marcador con otra cosa negra hace que el borde del marcador
deje de ser un cuadrado limpio. Por eso los puentes tienen un cuello de 0,4 mm junto al marcador (a la resolución de una cámara
real el cuello se difumina y el marcador se detecta). Pero esa tolerancia es **estrecha** (ver validación: con 0,5 mm ya falla a veces).
**Procedimiento recomendado:** pega la placa, comprueba 4/4 ✓ y el error de reproyección en el HUD (con el papel eran ~0,5–7 px). Si hay
fallos intermitentes o el error es mayor que con el papel, **corta los 8 puentes con una cuchilla** junto al marcador (el cuello se corta
fácil) y quita o deja el marco: como la placa ya está pegada, los marcadores no se mueven. El resto del cuello (≤ 0,6 mm) no afecta
la detección (validado).

## Validación (simulada, OpenCV 5.1, `DICT_4X4_50` + `CORNER_REFINE_SUBPIX` como `ar.py`)
Se renderiza la geometría del STL (corte horizontal) sobre fondo blanco y se simula la cámara: 640/1280/1920/2560 px de ancho
(~1,8–7,3 px/mm a 250 mm), inclinación 0/30/45°, giro en el plano 0/20°, desenfoque σ 0,5/0,8/1,5 px y ruido σ 3 (72 condiciones por variante).

| Variante | 4/4 IDs | Error de esquina | Error de pose (traslación / giro) |
|---|---|---|---|
| Papel ideal (referencia) | 100 % | 0,43 px (0,14 mm) | 0,135 mm / 0,018° |
| Placa con puentes **cortados** (restos de 0,6 mm) | 100 % | 0,43 px (0,14 mm) | 0,136 mm / 0,019° |
| Placa con puentes SIN cortar (cuello 0,4 mm) | 100 % | 1,63 px (0,33 mm) | 0,24 mm / 0,07° |
| Puentes finos 0,4 mm SIN cortar | 100 % | 1,85 px (0,36 mm) | 0,26 mm / 0,09° |

Sensibilidad (puente sin cortar): si el cuello se imprime a 0,45–0,5 mm, 4/4 baja a ~88–92 %; a 0,6 mm ~82 %. Con puente de 1,0 mm
sin cuello solo ~33 %. **Cortados, la placa es indistinguible del papel.** Es una simulación: no sustituye a una prueba con la cámara real.
