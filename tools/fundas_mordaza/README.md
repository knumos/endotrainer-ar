# Fundas de mordaza (impresión 3D)

Generador de fundas/marcadores impresos para las mordazas de las pinzas (PLA, boquilla 0.4 mm). Aportado por Oswaldo el 13-dic-2026 como referencia para futuras actualizaciones del tracking (se prefieren marcadores impresos en 3D en lugar de cintas).

Uso: `python generar_fundas.py` (requiere `trimesh`, `numpy`). Los STL se escriben en `stl_fundas/` junto al script.

## Capuchón / canto distal (Maryland y tijera) — `fundas_canto_distal.py`

Script compañero (1.3.57): **no cambia** `generar_fundas.py` ni sus STL; importa sus funciones y añade a la Maryland y a la tijera un capuchón macizo que sobresale ~1.2 mm de la punta metálica (`--capuchon MM`). Así la punta curva, que es lo que más pierde el tracker, tiene su propia mancha de color. El cierre en pivote sigue libre (se simula al generar).

    python fundas_canto_distal.py                # STL + vistas previas en stl_fundas_canto/
    python fundas_canto_distal.py --capuchon 1.5 --out otra_carpeta --sin-preview

Salida: `funda_maryland_canto(_espejo).stl`, `funda_tijera_canto(_espejo).stl`, `cama_4_fundas_canto.stl`, `preview_*.png` (requiere trimesh, numpy, scipy, manifold3d; matplotlib para las vistas).

Notas de impresión:
- **PLA mate** del color de la funda: el brillo especular parte la mancha HSV en dos.
- **Base oscura**: vástago y parte proximal negros mate; no pintes el capuchón.
- Con capuchón la tijera no corta en su último ~1 mm (pensado para fichas/tejido sintético).
- Recalibra la mano (4 toques) después de cambiar de funda: el tamaño de la mancha cambia.
