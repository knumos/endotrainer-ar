#!/usr/bin/env python3
"""Vista previa PNG de la placa (vista superior sobre fondo blanco + vista oblicua sombreada). Uso: python vista_previa.py [--out PNG]"""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generar_placa as G, validar_placa as V


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="vista_previa_placa_aruco.png"); a = ap.parse_args()
    d = G.build_2d(); W, H = d["W"], d["H"]; mesh = G.build_meshes(d, "cortable")
    top = V.raster_mesh(mesh, W, H, px=8.0)
    fig = plt.figure(figsize=(16, 7.2), dpi=130)
    ax = fig.add_subplot(1, 2, 1)
    ax.imshow(top, cmap="gray", vmin=0, vmax=255, extent=[0, W, 0, H]); ax.set_title("Vista superior (negro = plástico; blanco = caja blanca visible)", fontsize=10)
    for i, (cx, cy) in d["centers"].items():
        ax.text(cx, cy + G.MARKER_MM / 2 + 1.5, f"ID {i}", ha="center", va="bottom", fontsize=9, color="#c0392b", weight="bold")
    ax.annotate("", xy=(W, -6), xytext=(0, -6), arrowprops=dict(arrowstyle="<->")); ax.text(W / 2, -11, f"{W:.0f} mm", ha="center", fontsize=9)
    ax.annotate("", xy=(-6, H), xytext=(-6, 0), arrowprops=dict(arrowstyle="<->")); ax.text(-8, H / 2, f"{H:.0f} mm", rotation=90, va="center", ha="right", fontsize=9)
    cx0, cy0 = d["centers"][0]; cx1, cy1 = d["centers"][1]; cx3, cy3 = d["centers"][3]
    ax.annotate("", xy=(cx1, cy1 + 23), xytext=(cx0, cy0 + 23), arrowprops=dict(arrowstyle="<->", color="#2980b9")); ax.text((cx0 + cx1) / 2, cy0 + 24, f"{G.SHEET_MM[0]:.0f} mm entre centros", color="#2980b9", ha="center", fontsize=8)
    ax.annotate("", xy=(cx0 - 19, cy0), xytext=(cx3 - 19, cy3), arrowprops=dict(arrowstyle="<->", color="#2980b9")); ax.text(cx0 - 20.5, (cy0 + cy3) / 2, f"{G.SHEET_MM[1]:.0f} mm", color="#2980b9", rotation=90, va="center", ha="right", fontsize=8)
    ax.set_xlim(-14, W + 3); ax.set_ylim(-16, H + 3); ax.set_aspect("equal"); ax.axis("off")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    v = mesh.vertices; f = mesh.faces; tri = v[f]
    n = mesh.face_normals; light = np.array([-0.4, -0.5, 0.8]); light /= np.linalg.norm(light)
    sh = 0.25 + 0.75 * np.clip(n @ light, 0, 1)
    cols = np.column_stack([sh * 0.30, sh * 0.30, sh * 0.32, np.ones(len(sh))])
    pc = Poly3DCollection(tri, facecolors=cols, edgecolors="none"); ax2.add_collection3d(pc)
    ax2.set_xlim(0, W); ax2.set_ylim(0, H); ax2.set_zlim(0, 2); ax2.set_box_aspect((W, H, 14)); ax2.view_init(elev=45, azim=-62); ax2.axis("off")
    ax2.set_title("Vista oblicua (altura exagerada 7×: puentes 0,8 · marcadores 1,2 · marco 2,0 mm)", fontsize=10)
    fig.suptitle("Placa ArUco negra de una sola pieza · DICT_4X4_50, IDs 0-3, 25 mm, centros 150×100 mm · PLA negro mate", fontsize=12)
    fig.tight_layout(); fig.savefig(a.out); print("ok", a.out)


if __name__ == "__main__":
    main()
