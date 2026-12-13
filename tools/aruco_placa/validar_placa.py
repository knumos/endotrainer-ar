#!/usr/bin/env python3
"""Valida la placa ArUco negra: renderiza la geometria del STL (corte horizontal) sobre fondo blanco, simula la camara
(perspectiva, desenfoque, ruido) y detecta con cv2.aruco (DICT_4X4_50, CORNER_REFINE_SUBPIX, como endotrainer/sim3d/ar.py).
Compara contra la hoja de papel ideal (cv2.aruco.generateImageMarker) en las mismas condiciones.
Uso: python validar_placa.py [--out DIR] [--rapido]"""
import argparse, itertools, os, sys
import numpy as np, cv2, trimesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generar_placa as G

PX = 16.0     # px/mm de la textura


def raster_mesh(mesh, W, H, z=0.4, px=PX):
    """Corte horizontal a la altura z -> imagen (blanco=hueco/caja blanca, negro=plastico) en px/mm."""
    sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    solid = np.zeros((int(round(H * px)), int(round(W * px))), np.uint8)
    sh = 4
    for loop in sec.discrete:                      # bucles cerrados; relleno par-impar (XOR) => huecos correctos
        pts = np.round(np.column_stack([loop[:, 0] * px, (H - loop[:, 1]) * px]) * (1 << sh)).astype(np.int32)
        x0, y0 = np.floor(pts.min(0) / (1 << sh)).astype(int) - 1; x1, y1 = np.ceil(pts.max(0) / (1 << sh)).astype(int) + 2
        sub = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(sub, [pts - np.array([x0, y0]) * (1 << sh)], 1, cv2.LINE_8, sh)
        Hh, Ww = solid.shape; ya, xa = max(y0, 0), max(x0, 0); yb, xb = min(y1, Hh), min(x1, Ww)
        solid[ya:yb, xa:xb] ^= sub[ya - y0:yb - y0, xa - x0:xb - x0]
    return np.where(solid > 0, 0, 255).astype(np.uint8)


def raster_paper(centers, W, H, px=PX, marker_mm=25.0):
    """Hoja ideal: celdas negras exactas (subpixel) de generateImageMarker en las mismas posiciones, sin marco ni puentes."""
    img = np.full((int(round(H * px)), int(round(W * px))), 255, np.uint8); sh = 4; cell = marker_mm / G.BITS
    for i, (cx, cy) in centers.items():
        g = G.marker_grid(i)
        for r in range(G.BITS):
            for c in range(G.BITS):
                if g[r, c]:
                    xa = (cx - marker_mm / 2 + c * cell) * px; xb = xa + cell * px; ya = (H - cy - marker_mm / 2 + 0) * px
                    ya = (H - (cy + marker_mm / 2) + r * cell) * px; yb = ya + cell * px
                    p = np.round(np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]]) * (1 << sh)).astype(np.int32)
                    cv2.fillPoly(img, [p], 0, cv2.LINE_8, sh)
    return img


def camera(tex, W, H, width, tilt, inplane, D=250.0, hfov=70.0, blur=1.0, noise=3.0, seed=0):
    ht = int(round(width * 9 / 16)); f = (width / 2) / np.tan(np.radians(hfov / 2))
    K = np.array([[f, 0, width / 2], [0, f, ht / 2], [0, 0, 1.0]])
    R0 = np.diag([1.0, -1.0, -1.0])
    Rz = cv2.Rodrigues(np.array([0, 0, np.radians(inplane)]))[0]; Rx = cv2.Rodrigues(np.array([np.radians(tilt), 0, 0]))[0]
    R = Rx @ R0 @ Rz.T; t = np.array([0, 0, D])           # origen del mundo (centro de la placa) sobre el eje optico
    # mundo (mm, y arriba, origen en el centro) -> textura (px)
    A = np.array([[PX, 0, W / 2 * PX], [0, -PX, H / 2 * PX], [0, 0, 1.0]])
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t])          # mundo(x,y,1) -> imagen
    M = Hm @ np.linalg.inv(A)                                # textura -> imagen
    scale = (f / D) / PX
    if scale < 1:                                            # prefiltro de area antes de submuestrear (como un sensor)
        s = max(1, int(1 / scale))
        tex = cv2.resize(tex, (tex.shape[1] // s, tex.shape[0] // s), interpolation=cv2.INTER_AREA)
        S = np.diag([s, s, 1.0]); M = M @ S
    img = cv2.warpPerspective(tex, M, (width, ht), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    img = img.astype(np.float32)
    if blur > 0: img = cv2.GaussianBlur(img, (0, 0), blur)
    rng = np.random.default_rng(seed)
    if noise > 0: img += rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8), K, R, t


def obj_corners(centers, m=25.0):
    out = {}
    for i, (cx, cy) in centers.items():
        out[i] = np.array([[cx - m / 2, cy + m / 2, 0], [cx + m / 2, cy + m / 2, 0], [cx + m / 2, cy - m / 2, 0], [cx - m / 2, cy - m / 2, 0]])
    return out


def detector():
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, G.DICT))
    p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dic, p)


def evaluate(img, K, R, t, oc, det):
    corners, ids, _ = det.detectMarkers(img)
    ids = [] if ids is None else [int(x) for x in ids.ravel()]
    res = {"ids": sorted(ids), "ok4": sorted(ids) == sorted(oc), "err_px": None, "err_mm": None, "dt": None, "drot": None}
    if not ids: return res
    rv = cv2.Rodrigues(R)[0]; errs = []; obj = []; im = []
    for c, i in zip(corners, ids):
        if i not in oc: continue
        proj = cv2.projectPoints(oc[i], rv, t, K, None)[0].reshape(-1, 2)
        errs += list(np.linalg.norm(c.reshape(-1, 2) - proj, axis=1)); obj.append(oc[i]); im.append(c.reshape(-1, 2))
    if not errs: return res
    res["err_px"] = float(np.mean(errs)); mm_px = (K[0, 0] / t[2])
    res["err_mm"] = res["err_px"] / mm_px
    if res["ok4"]:
        ok, rv2, tv2 = cv2.solvePnP(np.vstack(obj).astype(np.float32), np.vstack(im).astype(np.float32), K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        R2 = cv2.Rodrigues(rv2)[0]
        res["dt"] = float(np.linalg.norm(tv2.ravel() - t)); res["drot"] = float(np.degrees(np.arccos(np.clip((np.trace(R2 @ R.T) - 1) / 2, -1, 1))))
    return res


def sweep(texs, W, H, oc, widths=(640, 1280, 1920), tilts=(0, 30, 45), inplanes=(0, 20), blurs=(0.8, 1.5), noise=3.0, verbose=False):
    det = detector(); rows = {k: [] for k in texs}
    for (w, tl, ip, bl) in itertools.product(widths, tilts, inplanes, blurs):
        for k, tex in texs.items():
            img, K, R, t = camera(tex, W, H, w, tl, ip, blur=bl, noise=noise, seed=int(w + tl * 7 + ip))
            r = evaluate(img, K, R, t, oc, det); r.update(w=w, tilt=tl, ip=ip, blur=bl); rows[k].append(r)
    return rows


def summarize(rows, by=None):
    out = {}
    for k, rs in rows.items():
        if by: rs = [r for r in rs if by(r)]
        if not rs: continue
        okr = np.mean([r["ok4"] for r in rs]); fnd = np.mean([len(r["ids"]) for r in rs])
        e = [r["err_px"] for r in rs if r["err_px"] is not None]; em = [r["err_mm"] for r in rs if r["err_mm"] is not None]
        dt = [r["dt"] for r in rs if r["dt"] is not None]; dr = [r["drot"] for r in rs if r["drot"] is not None]
        out[k] = dict(n=len(rs), todos4=okr, ids_medios=fnd, err_px=np.mean(e) if e else np.nan, err_mm=np.mean(em) if em else np.nan,
                      dt_mm=np.mean(dt) if dt else np.nan, drot_deg=np.mean(dr) if dr else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("--rapido", action="store_true"); ap.add_argument("--amplio", action="store_true", help="mas resoluciones/desenfoques y sensibilidad al ancho del cuello")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = G.build_2d(); W, H = d["W"], d["H"]
    centers = {i: (cx - W / 2, cy - H / 2) for i, (cx, cy) in d["centers"].items()}     # relativo al centro, y arriba
    oc = obj_corners(centers, G.MARKER_MM)
    full = G.build_meshes(d, "cortable"); nos = G.build_meshes(d, "cortado"); fin = G.build_meshes(d, "fino")
    texs = {"papel_ideal": raster_paper({i: (c[0] + W / 2, c[1] + H / 2) for i, c in centers.items()}, W, H),
            "placa_cortada_(resto0.6mm)": raster_mesh(nos, W, H), "placa_puentes_finos_0.4": raster_mesh(fin, W, H), "placa_puentes_cortables_SIN_cortar": raster_mesh(full, W, H)}
    cv2.imwrite(os.path.join(a.out, "validacion_textura_placa.png"), cv2.resize(texs["placa_puentes_cortables_SIN_cortar"], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    # ejemplo de imagen simulada
    img, *_ = camera(texs["placa_puentes_cortables_SIN_cortar"], W, H, 1280, 30, 20, blur=1.0)
    cv2.imwrite(os.path.join(a.out, "validacion_ejemplo_camara.png"), img)
    kw = dict(widths=(1280,), tilts=(0, 30), inplanes=(0,), blurs=(1.0,)) if a.rapido else {}
    if a.amplio:
        kw = dict(widths=(640, 1280, 1920, 2560), tilts=(0, 30, 45), inplanes=(0, 20), blurs=(0.5, 0.8, 1.5))
    rows = sweep(texs, W, H, oc, **kw)
    def show(title, by=None):
        print("\n== " + title)
        for k, s in summarize(rows, by).items():
            print(f"{k:36s} n={s['n']:3d} 4/4={s['todos4']*100:5.1f}%  ids={s['ids_medios']:.2f}  err={s['err_px']:.3f}px ({s['err_mm']:.3f}mm)  dt={s['dt_mm']:.3f}mm  drot={s['drot_deg']:.3f}°")
    show("TODAS las condiciones")
    for w in (640, 1280, 1920): show(f"ancho {w}px (~{(w/2)/np.tan(np.radians(35))/250:.1f} px/mm)", lambda r, w=w: r["w"] == w)
    for tl in (0, 30, 45): show(f"inclinacion {tl}°", lambda r, tl=tl: r["tilt"] == tl)
    if a.amplio:
        print("\n== SENSIBILIDAD: ancho real impreso del cuello/puente fino (puente SIN cortar)")
        old = G.NECK_W
        for nw in (0.4, 0.45, 0.5, 0.6):
            G.NECK_W = nw; dd = G.build_2d()
            t = {"fino": raster_mesh(G.build_meshes(dd, "fino"), W, H), "cortable": raster_mesh(G.build_meshes(dd, "cortable"), W, H)}
            for k, s in summarize(sweep(t, W, H, oc, **kw)).items():
                print(f"ancho {nw:.2f} mm  {k:9s} 4/4={s['todos4']*100:5.1f}%  ids={s['ids_medios']:.2f}  err={s['err_px']:.3f}px ({s['err_mm']:.3f}mm)  dt={s['dt_mm']:.3f}mm")
        G.NECK_W = old
    return rows


if __name__ == "__main__":
    main()
