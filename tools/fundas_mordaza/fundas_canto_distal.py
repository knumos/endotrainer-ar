"""Fundas con capuchón/canto distal (Maryland y tijera) — script COMPAÑERO.

No modifica ni reemplaza generar_fundas.py: importa sus funciones, genera las
mismas fundas y les añade un capuchón distal macizo que sobresale de la punta
metálica (por defecto 1.2 mm). Para el tracking, la punta queda marcada por
una mancha de color propia (en Maryland la punta curva es la parte que más se
pierde; en tijera la hoja es muy delgada). Los STL originales no cambian.

Uso:
    python fundas_canto_distal.py                 # escribe en stl_fundas_canto/
    python fundas_canto_distal.py --out DIR --capuchon 1.5 --sin-preview

Requiere trimesh, numpy, manifold3d (booleanas) y, para las vistas previas,
matplotlib.

Notas de impresión (también en README.md):
- PLA MATE del color de la funda (sin brillo especular: el brillo rompe el
  umbral HSV y parte la mancha en dos).
- Base oscura: el vástago y la parte proximal deben verse oscuros (negro mate);
  si la funda es clara y la mordaza metálica brilla, el tracker confunde el
  reflejo con la marca. No pintes el capuchón.
- El capuchón hace que la tijera no corte en su último ~1 mm: es para
  entrenamiento con fichas/tejido sintético, no para cortar fino.
"""
import argparse
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generar_fundas as gf  # noqa: E402

CARPETA_SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl_fundas_canto")

# Medidas idénticas a generar_fundas.main()
MARYLAND = dict(largo=17.5, ancho_base=4.9, ancho_punta=1.9, grosor=1.1, angulo=22)
TIJERA = dict(largo=16.8, ancho_base=3.9, ancho_punta=2.1, grosor=0.7, ang_x=22, ang_y=0)


def capuchon(matriz_t, largo_total, w_punta, h_ext, y_ext, extra=1.2, reduccion=0.55):
    """Sólido redondeado que continúa la curva más allá de t=1 (extra en mm)."""
    t1 = 1.0
    t2 = 1.0 + 0.6 * extra / largo_total
    t3 = 1.0 + extra / largo_total
    nodos = []
    for t, k in ((t1 - 0.02, 1.0), (t2, 0.9), (t3, reduccion)):
        w = max(0.6, w_punta * k)
        h = max(0.5, h_ext * k)
        pts = gf.perfil_plano_vertices(w, h, min(w, h) / 2.0 - 0.06, thickness=0.2)
        nodos.append(gf.transformar_pts(pts, matriz_t(t, y_ext)))
    return trimesh.Trimesh(vertices=np.vstack(nodos)).convex_hull


def maryland_con_canto(extra=1.2, **kw):
    p = dict(MARYLAND, **kw)
    _final, cruda = gf.funda_maryland_pla(
        largo=p["largo"], ancho_base=p["ancho_base"], ancho_punta=p["ancho_punta"],
        grosor=p["grosor"], angulo=p["angulo"], con_ranura=True,
        altura_canto=0.45, ancho_canto=0.85, barra_z=3.5, barra_largo=2.2, barra_grosor=0.45,
    )
    largo_total = p["largo"] - 0.5
    h_ext = p["grosor"] + gf.HOLGURA + gf.PARED
    y_ext = (p["grosor"] + gf.HOLGURA + gf.PARED) / 2.0
    w_punta = p["ancho_punta"] + gf.HOLGURA + gf.PARED * 2
    cap = capuchon(lambda t, y: gf._matriz_curva(t, largo_total, y, p["angulo"]),
                   largo_total, w_punta, h_ext, y_ext, extra)
    cruda2 = gf.unir([cruda, cap])
    return gf.acostar_sobre_dorso(cruda2), cruda2


def tijera_con_canto(extra=1.2, **kw):
    p = dict(TIJERA, **kw)
    final, cruda = gf.funda_tijera_pla(p["largo"], p["ancho_base"], p["ancho_punta"],
                                       p["grosor"], ang_x=p["ang_x"], ang_y=p["ang_y"])
    largo_total = p["largo"] - 0.5
    h_int = p["grosor"] + 0.12
    h_ext = h_int + gf.PARED
    y_ext = (h_int + gf.PARED) / 2.0
    w_punta = p["ancho_punta"] + 0.12 + gf.PARED * 2
    cap = capuchon(lambda t, y: gf._matriz_doble_curva(t, largo_total, y, p["ang_x"], p["ang_y"]),
                   largo_total, w_punta, h_ext, y_ext, extra)
    return gf.unir([final, cap]), gf.unir([cruda, cap])


def vista_previa(mesh, ruta, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(8, 4), dpi=110)
    for k, (elev, azim) in enumerate(((25, -60), (90, -90))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        tri = mesh.vertices[mesh.faces]
        n = mesh.face_normals
        luz = np.clip(n @ np.array([0.3, -0.4, 0.85]), 0.15, 1.0)
        col = np.c_[0.15 + 0.1 * luz, 0.35 + 0.5 * luz, 0.75 * luz + 0.2, np.ones_like(luz)]
        ax.add_collection3d(Poly3DCollection(tri, facecolors=np.clip(col, 0, 1), linewidths=0))
        lo, hi = mesh.bounds
        c = (lo + hi) / 2.0
        r = (hi - lo).max() / 2.0
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.view_init(elev, azim)
        ax.set_title(titulo if k == 0 else "vista superior", fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def generar(out=CARPETA_SALIDA, extra=1.2, preview=True, simular=True):
    os.makedirs(out, exist_ok=True)
    mar, mar_cruda = maryland_con_canto(extra)
    tij, tij_cruda = tijera_con_canto(extra)
    modelos = {
        "funda_maryland_canto.stl": mar,
        "funda_maryland_canto_espejo.stl": gf.espejar_en_x(mar),
        "funda_tijera_canto.stl": tij,
        "funda_tijera_canto_espejo.stl": gf.espejar_en_y(tij),
    }
    modelos["cama_4_fundas_canto.stl"] = gf.crear_cama_completa(list(modelos.values()), cols=4)
    info = {}
    for nombre, m in modelos.items():
        ruta = os.path.join(out, nombre)
        m.export(ruta)
        info[nombre] = dict(cerrada=bool(m.is_watertight), mm=[round(float(v), 2) for v in m.extents])
        print(f"Exportado: {ruta} | {'OK (cerrada)' if m.is_watertight else 'Revisar malla'} | {info[nombre]['mm']} mm")
    if simular:
        print(gf.simular_cierre("Maryland+canto", mar_cruda, MARYLAND["largo"]))
        print(gf.simular_cierre("Tijera+canto", tij_cruda, TIJERA["largo"]))
    if preview:
        vista_previa(mar, os.path.join(out, "preview_maryland_canto.png"), "Maryland + capuchón distal")
        vista_previa(tij, os.path.join(out, "preview_tijera_canto.png"), "Tijera + capuchón distal")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=CARPETA_SALIDA)
    ap.add_argument("--capuchon", type=float, default=1.2, help="mm que sobresale de la punta metálica")
    ap.add_argument("--sin-preview", action="store_true")
    ap.add_argument("--sin-simulacion", action="store_true")
    a = ap.parse_args(argv)
    generar(a.out, a.capuchon, not a.sin_preview, not a.sin_simulacion)


if __name__ == "__main__":
    main()
