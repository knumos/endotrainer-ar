"""1.3.45: una captura por procedimiento con la hoja ArUco CANONICA (ID 0 arriba-izq.) tras la revision de orientacion de
Anat: imagen sintetica de la caja con la hoja, pose del registrador real (cv2.aruco) y etiquetas de estructuras de
referencia + brujula anatomica (craneal / derecha del paciente) en pantalla.

Uso: python tools/captura_orientacion.py --out DIR [procs...]"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

REF = {"hemicolectomia_der": ["Tronco de Henle", "A. ileocólica", "Uréter dcho.", "V. mesentérica superior"],
       "gastrectomia_distal": ["Ganglio 1", "Páncreas", "A. esplénica", "A. hepática común"],
       "ivor_abdominal": ["Pilar diafragmático derecho", "Arcada gastroepiploica", "A. esplénica", "A. hepática común"],
       "hemicolectomia_izq": ["A. sigmoidea", "A. cólica izquierda", "Aorta", "Uréter izq."],
       "resection_anterior_baja": ["Fascia presacra", "A. mesentérica inferior", "Aorta", "Uréter izq."],
       "vats": ["Cayado aórtico", "Bronquio principal izq.", "N. frénico", "N. vago izq."],
       "ivor_toracica": ["Cayado de la ácigos", "Pericardio", "Tráquea", "Aorta descendente"],
       "pelvis": ["A. iliaca externa", "V. iliaca externa", "N. obturador", "Ureter"],
       "colecistectomia": ["Base del segmento 4", "Duodeno", "Vesícula: cuerpo", "A. hepática común"],
       "apendicectomia": ["A. ilíaca común/externa der.", "Pared cecal", "A. ileocólica"]}
# direccion anatomica (en coordenadas de datos) de craneal y de la derecha del paciente, por los ejes del _mapa
CRANEAL_DER = {"hemicolectomia_der": ((0, -1, 0), (1, 0, 0)), "gastrectomia_distal": ((0, -1, 0), (1, 0, 0)),
               "ivor_abdominal": ((0, -1, 0), (1, 0, 0)), "colecistectomia": ((0, -1, 0), (1, 0, 0)),
               "apendicectomia": ((0, -1, 0), (1, 0, 0)), "hemicolectomia_izq": ((0, -1, 0), (1, 0, 0)),
               "resection_anterior_baja": ((0, -1, 0), (1, 0, 0)), "vats": ((0, 1, 0), (-1, 0, 0)),
               "ivor_toracica": ((0, 1, 0), (1, 0, 0)), "pelvis": ((-1, 0, 0), (0, -1, 0))}
TORAX = ("vats", "ivor_toracica")     # en el torax lateral la segunda flecha es ANTERIOR (la derecha va hacia la camara)


def main(argv=None):
    import cv2
    from endotrainer.sim3d import app3d
    from endotrainer.sim3d.ar import make_sheet, hoja_giro_deg
    from endotrainer.core.drawing import _font
    from PIL import Image, ImageDraw
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="capturas_orientacion"); ap.add_argument("--preset", default="baja")
    ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=720)
    ap.add_argument("procs", nargs="*", default=list(REF))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True); info = {}
    for proc in a.procs:
        sim = app3d.Sim3D(a.w, a.h, a.preset, "cpu", verbose=False, procedure=proc)
        try:
            c = sim.c
            sheet = make_sheet(c, os.path.join(a.out, "_hoja.png"), dpi=100)
            R0, t0 = sim.scope.pose()
            raw = app3d.synthetic_box_frame(sim, R0, t0, a.w, a.h, sheet)
            img = None
            for i in range(4):
                img = sim.frame(raw, i / 30)
            ok = sim.reg is not None and sim.reg.update(raw)
            R, t = sim.reg.pose() if ok else (R0, t0)
            K = sim.K; tv = np.ravel(t)
            pr = lambda p: (K @ (R @ np.asarray(p, float) + tv))[:2] / (K @ (R @ np.asarray(p, float) + tv))[2]
            im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im); F = _font(18, True)
            pos = {}
            for nm in REF[proc]:
                s = next((s for s in c.get("structures", []) if s["name"].startswith(nm)), None)
                p = (np.asarray(s["pts"], float).mean(0) if s is not None else
                     np.asarray(next(n for n in c.get("nodes", []) if n["name"].startswith(nm))["c"], float))
                q = pr(p); pos[nm] = [round(float(q[0]), 1), round(float(q[1]), 1)]
                d.ellipse([q[0] - 5, q[1] - 5, q[0] + 5, q[1] + 5], fill=(255, 255, 0), outline=(0, 0, 0))
                d.text((q[0] + 8, q[1] - 10), nm, font=F, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
            W, H = c["field_m"]; o = np.array([W / 2, H / 2, 0.0]); cx, cy = a.w - 130, 150
            d.ellipse([cx - 95, cy - 95, cx + 95, cy + 95], fill=(20, 20, 20))
            cr, de = CRANEAL_DER[proc]
            for vec, lab, col in ((cr, "craneal", (255, 120, 120)), (de, "anterior" if proc in TORAX else "der. paciente", (120, 200, 255))):
                v = pr(o + 0.015 * np.asarray(vec, float)) - pr(o); n = np.linalg.norm(v)
                if n < 3:
                    d.text((cx - 60, cy + (30 if lab == "craneal" else 55)), f"{lab}: hacia la cámara", font=F, fill=col)
                    continue
                v = v / n * 55
                d.line([cx, cy, cx + v[0], cy + v[1]], fill=col, width=5)
                d.ellipse([cx + v[0] - 6, cy + v[1] - 6, cx + v[0] + 6, cy + v[1] + 6], fill=col)
                tw = d.textlength(lab, font=F)
                d.text((cx + v[0] * 1.3 - tw / 2, cy + v[1] * 1.3 - 10), lab, font=F, fill=col, stroke_width=2, stroke_fill=(0, 0, 0))
            d.text((20, a.h - 60), f"{proc} · hoja canónica (ID 0 arriba-izq.) · hoja_giro_deg {hoja_giro_deg(c):.0f} · pose ArUco {'sí' if ok else 'NO'}",
                   font=F, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            out = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(a.out, f"{proc}.png"), out)
            info[proc] = {"hoja_giro_deg": hoja_giro_deg(c), "pose_aruco": bool(ok), "aviso_hoja": getattr(sim.reg, "warning", None),
                          "pantalla_px": pos}
            print(proc, info[proc])
        finally:
            sim.renderer.release()
    try:
        os.remove(os.path.join(a.out, "_hoja.png"))
    except OSError:
        pass
    with open(os.path.join(a.out, "orientacion.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
