#!/usr/bin/env python3
"""Genera la PLACA ArUco NEGRA de una sola pieza (un solo filamento) para el Endotrainer AR.

Reproduce la hoja de papel de endotrainer/sim3d/ar.py (make_sheet): DICT_4X4_50, IDs 0-3, lado 25 mm (borde negro
incluido, rejilla 6x6 celdas), centros en las esquinas de un rectangulo de 150 x 100 mm (ID 0 arriba-izq., 1 arriba-der.,
2 abajo-der., 3 abajo-izq. vistos desde arriba). Los valores se leen de shared/endotrainer_data.json (bloque "aruco").

Solo se imprime lo NEGRO: las celdas blancas y la zona de silencio son huecos por donde se ve la superficie blanca mate de
la caja. Piezas:
  - marcadores (borde + bits negros), grosor MARC_H; las celdas negras que solo se tocan en diagonal se unen con un
    parche y las "islas" se unen con un puente fino dentro del marcador;
  - 8 puentes (struts) de la caja de cada marcador al marco, ancho STRUT_W, grosor STRUT_H, CORTABLES con cuchilla
    despues de pegar (cruzan la zona de silencio; con ellos puestos el detector de OpenCV ve una sola mancha);
  - marco exterior rigido FRAME_W x FRAME_H, fuera de la zona de silencio, con agujeros de montaje.
Salida: STL en mm, esquina inferior-izquierda del marco en (0,0), cara de abajo plana en z=0.
Uso: python generar_placa.py [--out DIR]
"""
import argparse, json, os
import numpy as np
import cv2, trimesh
from scipy import ndimage
from shapely.geometry import box, Point
from shapely.ops import unary_union

# ---- geometria de la hoja (se sobreescribe con shared/endotrainer_data.json) ---------------------------------------
DICT = "DICT_4X4_50"; IDS = [0, 1, 2, 3]; MARKER_MM = 25.0; SHEET_MM = (150.0, 100.0); BITS = 6
# ---- parametros de la placa ----------------------------------------------------------------------------------------
QUIET_MM = 9.0        # distancia del borde del marcador al marco (>= 2 celdas de 4.17 mm); zona de silencio libre
FRAME_W = 7.0         # ancho del marco
MARC_H = 1.2          # grosor de marcadores (6 capas de 0.2)
STRUT_W = 1.0         # ancho del cuerpo de los puentes marcador-marco (modo cortable)
NECK_W = 0.4          # ancho del cuello junto al marcador (una sola linea de extrusion); es todo el puente en modo 'fino'
NECK_LEN = 2.0        # largo del cuello (se corta aqui, a ras del marcador)
STUB_LEN = 0.6        # resto del cuello que queda pegado al marcador tras cortar (simulacion 'cortado')
STRUT_H = 0.8         # grosor de los puentes (4 capas)
FRAME_H = 2.0         # grosor del marco (10 capas)
BIT_BRIDGE_W = 0.8    # ancho de los puentes internos (celdas negras aisladas)
DIAG_PATCH = 1.0      # lado del parche en contactos diagonales
HOLE_D = 3.4          # agujeros del marco (tornillo M3 / tornillo para madera)
CORNER_R = 4.0


def load_cfg():
    global DICT, IDS, MARKER_MM, SHEET_MM
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "..", "..", "shared", "endotrainer_data.json"),):
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            def find(o):
                if isinstance(o, dict):
                    if "aruco" in o and isinstance(o["aruco"], dict) and "sheet_mm" in o["aruco"]:
                        return o["aruco"]
                    for v in o.values():
                        r = find(v)
                        if r: return r
                return None
            a = find(d)
            if a:
                DICT, IDS, MARKER_MM, SHEET_MM = a["dict"], list(a["ids"]), float(a["marker_mm"]), tuple(float(x) for x in a["sheet_mm"])


def marker_grid(i):
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    m = cv2.aruco.generateImageMarker(dic, int(i), BITS * 10, borderBits=1)
    return (m[5::10, 5::10] < 128)         # [fila(0=arriba), col] True = negro


def connect_cells(g, cell):
    """Devuelve (rects, info). rects en coordenadas locales del marcador (x der., y ARRIBA, origen esquina inf-izq)."""
    n = g.shape[0]
    cx = lambda c: (c + 0.5) * cell
    cy = lambda r: (n - r - 0.5) * cell
    rects = []
    for r in range(n):
        for c in range(n):
            if g[r, c]:
                rects.append(box(c * cell, (n - r - 1) * cell, (c + 1) * cell, (n - r) * cell))
    info = {"diag": [], "puentes": []}
    # contactos diagonales (las dos celdas vecinas blancas): parche centrado en la esquina comun
    for r in range(n - 1):
        for c in range(n - 1):
            for (a, b, p, q) in (((r, c), (r + 1, c + 1), (r, c + 1), (r + 1, c)), ((r, c + 1), (r + 1, c), (r, c), (r + 1, c + 1))):
                if g[a] and g[b] and not g[p] and not g[q]:
                    x, y = (c + 1) * cell, (n - r - 1) * cell
                    rects.append(box(x - DIAG_PATCH / 2, y - DIAG_PATCH / 2, x + DIAG_PATCH / 2, y + DIAG_PATCH / 2))
                    info["diag"].append((a, b))
    # componentes conexas (4-conectividad de celdas + parches diagonales)
    def comps():
        poly = unary_union(rects)
        geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        return geoms
    guard = 0
    while len(comps()) > 1 and guard < 20:
        guard += 1
        # etiquetas de celda por componente
        geoms = comps()
        lab = {}
        for r in range(n):
            for c in range(n):
                if g[r, c]:
                    pt = Point(cx(c), cy(r))
                    for k, G in enumerate(geoms):
                        if G.buffer(1e-6).contains(pt):
                            lab[(r, c)] = k; break
        main = max(range(len(geoms)), key=lambda k: geoms[k].area)
        best = None
        for a, ka in lab.items():
            if ka == main: continue
            for b, kb in lab.items():
                if kb != main: continue
                if a[0] == b[0] or a[1] == b[1]:          # en linea recta: mas corto y menos invasivo
                    d = abs(a[0] - b[0]) + abs(a[1] - b[1])
                    # solo si todas las celdas intermedias son blancas
                    cells = [(a[0] + (b[0] - a[0]) * t // d if a[0] != b[0] else a[0], a[1] + (b[1] - a[1]) * t // d if a[1] != b[1] else a[1]) for t in range(1, d)]
                    if any(g[x] for x in cells): continue
                    if best is None or d < best[0]: best = (d, a, b)
        if best is None:
            raise RuntimeError("isla sin ruta recta; revisar")
        _, a, b = best
        x0, x1 = sorted((cx(a[1]), cx(b[1]))); y0, y1 = sorted((cy(a[0]), cy(b[0])))
        h = BIT_BRIDGE_W / 2
        rects.append(box(x0 - h, y0 - h, x1 + h, y1 + h))
        info["puentes"].append((a, b))
    return rects, info


def build_2d():
    load_cfg()
    sx, sy = SHEET_MM; m = MARKER_MM; cell = m / BITS
    W = sx + m + 2 * (QUIET_MM + FRAME_W); H = sy + m + 2 * (QUIET_MM + FRAME_W)
    ox, oy = W / 2, H / 2
    pos = {IDS[0]: (-sx / 2, sy / 2), IDS[1]: (sx / 2, sy / 2), IDS[2]: (sx / 2, -sy / 2), IDS[3]: (-sx / 2, -sy / 2)}
    markers, specs, infos, centers = {}, [], {}, {}
    fin_x0, fin_x1 = FRAME_W, W - FRAME_W; fin_y0, fin_y1 = FRAME_W, H - FRAME_W      # borde interior del marco
    for i, (dx, dy) in pos.items():
        cxm, cym = ox + dx, oy + dy; centers[i] = (cxm, cym)
        rects, info = connect_cells(marker_grid(i), cell)
        infos[i] = info
        markers[i] = unary_union([box(r.bounds[0] + cxm - m / 2, r.bounds[1] + cym - m / 2, r.bounds[2] + cxm - m / 2, r.bounds[3] + cym - m / 2) for r in rects])
        sxd = -1 if dx < 0 else 1; syd = 1 if dy > 0 else -1
        # puente horizontal (al lado del marco) y vertical (arriba/abajo), a la mitad de cada lado del marcador
        specs.append(dict(id=i, axis="x", dir=sxd, start=cxm + sxd * m / 2, end=fin_x0 if sxd < 0 else fin_x1, fixed=cym))
        specs.append(dict(id=i, axis="y", dir=syd, start=cym + syd * m / 2, end=fin_y1 if syd > 0 else fin_y0, fixed=cxm))
    outer = box(0, 0, W, H).buffer(-CORNER_R).buffer(CORNER_R)
    inner = box(FRAME_W, FRAME_W, W - FRAME_W, H - FRAME_W)
    frame = outer.difference(inner)
    holes = []
    hx = [FRAME_W / 2, W - FRAME_W / 2]; hy = [FRAME_W / 2, H - FRAME_W / 2]
    pts = [(x, y) for x in hx for y in hy] + [(W / 2, FRAME_W / 2), (W / 2, H - FRAME_W / 2)]
    for (x, y) in pts: holes.append(Point(x, y).buffer(HOLE_D / 2, 32))
    frame = frame.difference(unary_union(holes))
    return dict(W=W, H=H, markers=markers, specs=specs, frame=frame, infos=infos, centers=centers, holes=pts)


def _ring(g):
    return np.asarray(g.coords)[:-1]


def extrude(poly, z0, z1):
    """Devuelve un manifold3d.Manifold del poligono shapely extruido de z0 a z1."""
    import manifold3d as m3
    geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
    rings = []
    for g in geoms:
        if g.is_empty or g.area < 1e-6: continue
        g = shapely_orient(g)
        rings.append(_ring(g.exterior))
        rings += [_ring(h) for h in g.interiors]
    cs = m3.CrossSection(rings)
    return m3.Manifold.extrude(cs, z1 - z0).translate((0, 0, z0))


def shapely_orient(g):
    from shapely.geometry.polygon import orient
    return orient(g, 1.0)


def union(parts):
    import manifold3d as m3
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    mm = out.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mm.vert_properties)[:, :3], faces=np.asarray(mm.tri_verts), process=True)


def make_struts(specs, modo):
    """modo: 'cortable' (cuello 0.4 mm + cuerpo STRUT_W), 'fino' (todo 0.4 mm), 'cortado' (solo el resto del cuello, simula
    el puente cortado a ras con cuchilla), 'ninguno'."""
    ov = 0.3; out = []
    for sp in specs:
        d_, a0, a1, f = sp["dir"], sp["start"], sp["end"], sp["fixed"]
        def seg(t0, t1, w):                      # tramo entre t0 y t1 medidos desde el borde del marcador hacia el marco
            p0, p1 = a0 + d_ * t0, a0 + d_ * t1
            lo, hi = min(p0, p1), max(p0, p1)
            return box(lo, f - w / 2, hi, f + w / 2) if sp["axis"] == "x" else box(f - w / 2, lo, f + w / 2, hi)
        L = abs(a1 - a0)
        if modo == "cortable":
            out += [seg(-ov, NECK_LEN, NECK_W), seg(NECK_LEN - 0.01, L + ov, STRUT_W)]
        elif modo == "fino":
            out += [seg(-ov, L + ov, NECK_W)]
        elif modo == "cortado":
            out += [seg(-ov, STUB_LEN, NECK_W)]
    return unary_union(out) if out else None


def build_meshes(d=None, modo="cortable"):
    d = d or build_2d()
    mk = unary_union(list(d["markers"].values()))
    st = make_struts(d["specs"], modo)
    layers = []
    base = unary_union([mk, d["frame"]] + ([st] if st is not None else []))
    layers.append(extrude(base, 0, STRUT_H))                                   # capa 0 - 0.8: todo
    layers.append(extrude(unary_union([mk, d["frame"]]), STRUT_H, MARC_H))    # 0.8 - 1.2: marcadores + marco
    layers.append(extrude(d["frame"], MARC_H, FRAME_H))                       # 1.2 - 2.0: solo marco
    return union(layers)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = build_2d()
    nombres = {"cortable": "placa_aruco_negra.stl", "fino": "placa_aruco_negra_puentes_finos.stl", "cortado": "diagnostico_simulacion_puentes_cortados.stl"}
    for modo, nm in nombres.items():
        mm = build_meshes(d, modo); mm.export(os.path.join(a.out, nm))
        print(f"{nm:55s} watertight={mm.is_watertight} volumen={mm.is_volume} cuerpos={len(mm.split(only_watertight=False))} bounds={mm.bounds.round(2).tolist()} vol={mm.volume:.0f} mm3")
    for i, inf in d["infos"].items():
        print("ID", i, "parches diagonales:", inf["diag"], "puentes internos:", inf["puentes"])
    print("placa %.1f x %.1f mm" % (d["W"], d["H"]))
    return d


if __name__ == "__main__":
    main()
