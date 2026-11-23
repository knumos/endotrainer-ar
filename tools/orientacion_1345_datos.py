"""1.3.45: aplica la revision de orientacion de Anat (orientacion_1345.md) a shared/endotrainer_data.json.
Idempotente NO: se ejecuto una vez (queda como registro de lo que se cambio). Espejos en los DATOS (nunca en la imagen):
structures.pts, nodes.c y cajas mobilization/keep_fat (min/max reordenados) y su linea; giros de la hoja por
procedimiento con su optica virtual umbilical (la optica global girada alrededor del centro del campo)."""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
F = os.path.join(ROOT, "shared", "endotrainer_data.json")


def main():
    from endotrainer.sim3d.ar import VirtualScope, giro_hoja_a_campo
    raw = open(F, encoding="utf-8").read()
    d = json.loads(raw); g = d["sim3d_gpu"]; P = g["procedures"]
    W, H = g["field_m"]
    assert "_orientacion_1345" not in json.dumps(P), "ya aplicado"

    def tf(p, ax):
        p = list(p)
        if ax == "x":
            p[0] = round(W - p[0], 6)
        else:
            p[1] = round(H - p[1], 6)
        return p

    def espejo(proc, ax, mapa):
        c = P[proc]
        for s in c.get("structures", []):
            s["pts"] = [tf(q, ax) for q in s["pts"]]
        for n in c.get("nodes", []):
            n["c"] = tf(n["c"], ax)
        for key in ("mobilization", "keep_fat"):
            zs = c.get(key); zs = zs if isinstance(zs, list) else ([zs] if isinstance(zs, dict) else [])
            for z in zs:
                if "min" in z:
                    a, b = tf(z["min"], ax), tf(z["max"], ax)
                    z["min"] = [min(u, v) for u, v in zip(a, b)]; z["max"] = [max(u, v) for u, v in zip(a, b)]
                if isinstance(z.get("linea"), dict):
                    for k in ("a", "b"):
                        if k in z["linea"]:
                            n = len(z["linea"][k]); z["linea"][k] = tf(list(z["linea"][k]) + [0] * (3 - n), ax)[:n]
        assert "virtual_scope" not in c and "tips" not in c, proc     # nada mas con coordenadas en estos modos
        c["_mapa"] = mapa
        c["espejo_datos"] = ax      # scene.fat_top refleja tambien la superficie procedural de la grasa
        c["_orientacion_1345"] = (f"Revisión de orientación de Anat (1.3.45): los datos eran la imagen ESPECULAR de la anatomía "
                                  f"(det −1; ningún giro de la hoja lo corrige). Espejo {ax} -> {'W' if ax == 'x' else 'H'} − {ax} "
                                  "aplicado a los DATOS (puntos, ganglios, cajas), nunca a la imagen (la pinza real se vería al revés). "
                                  "Giro de la hoja 0. Rompe la paridad con el modo 2D de la web congelada (aceptado).")

    espejo("hemicolectomia_izq", "x", "x = lateral (colon descendente, izquierda del paciente) -> medial (aorta/AMI); y = craneal (ángulo esplénico) -> caudal (sigma); z hacia la óptica (anterior). Umbilical mirando a caudal y a la izquierda: caudal arriba, colon izquierdo a la izquierda, aorta a la derecha. 1.3.45: espejo x -> W − x (revisión de Anat). APROXIMADO.")
    espejo("resection_anterior_baja", "x", "Mapa propio (no heredado): x = lateral izquierdo (mesocolon/sigma) -> medial (aorta/AMI, x≈0,088 línea media), y = craneal (origen de la AMI, VMI, Treitz; y=0) -> caudal (promontorio y≈0,04, mesorrecto distal y≈0,07), z hacia la óptica (z alto = anterior). Umbilical mirando a la pelvis (TME): caudal arriba, lado izquierdo a la izquierda. 1.3.45: espejo x -> W − x (revisión de Anat). field_m por defecto [0,1, 0,07]. Esquema 2,5D APROXIMADO: la pelvis curva y el sacro no se modelan.")
    espejo("vats", "x", "x = anterior (frénico) -> posterior (vago, columna), y = caudal (bronquio principal izq.) -> craneal (cayado aórtico), z hacia la óptica = lateral (hemitórax izq.); más profundo = medial (tráquea, esófago). Puerto lateral izquierdo con craneal arriba: anterior a la IZQUIERDA. 1.3.45: espejo x -> W − x (revisión de Anat). El frénico pasa por delante de la raíz del pulmón y el vago por detrás (StatPearls 'Anatomy, Thorax, Phrenic Nerves', PMID 30020697). El modo 2D de la web (_mapa_2d) NO se reflejó (web congelada). APROXIMADO.")
    espejo("ivor_toracica", "y", "y = caudal (pericardio) -> craneal (y=H opérculo), x = posterior (columna) -> anterior (tráquea/pericardio), z hacia la óptica (lateral derecho). Puerto lateral derecho con craneal arriba: anterior a la DERECHA. 1.3.45: espejo y -> H − y (revisión de Anat). APROXIMADO.")

    # giros de la hoja y optica virtual propia (la global girada alrededor del centro del campo, eje z)
    vs0 = g["virtual_scope"]; c0 = np.array([W / 2, H / 2])
    base = {"field_m": [W, H], "virtual_scope": vs0}
    R0, t0 = VirtualScope(base).pose()

    def rot_pt(p, gdeg):
        q = np.asarray(p, float).copy(); q[:2] = giro_hoja_a_campo(gdeg) @ (q[:2] - c0) + c0
        return [round(float(v), 4) for v in q]

    def scope_girada(gdeg, nota):
        vs = {"trocar": rot_pt(vs0["trocar"], gdeg), "aim": rot_pt(vs0["aim"], gdeg), "optic_deg": vs0["optic_deg"],
              "phi_deg": vs0["phi_deg"], "roll_deg": vs0["roll_deg"],
              "trocars_tools": {k: rot_pt(v, gdeg) for k, v in vs0["trocars_tools"].items()}}
        # pose objetivo: la camara global vista en el marco de la hoja (mundo -> hoja = giro +g)
        Rg = np.eye(3); Rg[:2, :2] = np.linalg.inv(giro_hoja_a_campo(gdeg))
        Rt = R0 @ Rg
        best = min(range(0, 360), key=lambda ph: np.abs(VirtualScope({"virtual_scope": dict(vs, phi_deg=ph)}).pose()[0] - Rt).sum())
        vs["phi_deg"] = best
        err = np.abs(VirtualScope({"virtual_scope": vs}).pose()[0] - Rt).max()
        assert err < 0.02, (gdeg, err)
        vs["_nota"] = nota
        return vs

    for proc in ("hemicolectomia_der", "gastrectomia_distal", "ivor_abdominal"):
        c = P[proc]
        items = list(c.items()); i = [k for k, _ in items].index("side") + 1
        add = [("hoja_giro_deg", 180),
               ("_hoja_giro_deg", "1.3.45 (revisión de Anat): y = craneal -> caudal visto desde el ombligo; con la hoja canónica (ID 0 arriba-izq.) el giro 180 deja lo craneal ARRIBA y la derecha del paciente a la IZQUIERDA, como en quirófano."),
               ("virtual_scope", scope_girada(180, "1.3.45: óptica virtual umbilical (caudal) mirando a craneal = la global girada 180° alrededor del centro del campo; coherente con hoja_giro_deg 180 (sin hoja se ve igual que con la hoja canónica). Trocares de trabajo caudales. Posiciones de trocares APROXIMADAS."))]
        P[proc] = dict(items[:i] + add + items[i:])
        P[proc]["_orientacion_1345"] = "Revisión de orientación de Anat (1.3.45): giro 180 de la hoja (det +1, sin espejo)."
    c = P["pelvis"]; items = list(c.items()); i = [k for k, _ in items].index("side") + 1
    add = [("hoja_giro_deg", 90),
           ("_hoja_giro_deg", "1.3.45 (revisión de Anat): óptica umbilical mirando a la pared pélvica derecha; con la hoja canónica el giro 90 deja lo caudal ARRIBA (vasos ilíacos de abajo = craneal hacia arriba = caudal) y la pared lateral a la DERECHA, lo medial a la izquierda. El campo de 100 mm cabe en el alto de la hoja sin pisar los marcadores."),
           ("virtual_scope", scope_girada(90, "1.3.45: óptica virtual = la global girada 90° alrededor del centro del campo (coherente con hoja_giro_deg 90). Posiciones de trocares APROXIMADAS."))]
    P["pelvis"] = dict(items[:i] + add + items[i:])
    P["pelvis"]["_orientacion_1345"] = "Revisión de orientación de Anat (1.3.45): giro 90 de la hoja (det +1, sin espejo)."
    t = P["tamis"]
    t["_mapa"] = t["_mapa"].replace("x = circunferencial (izquierda <-> derecha del paciente;",
                                    "x = circunferencial, de DERECHA a IZQUIERDA del paciente en litotomía (1.3.45, revisión de Anat; en prono/navaja cambia el lado, PMID 36244050;")
    assert "litotomía" in t["_mapa"]
    P["apendicectomia"]["_orientacion_1345"] = "Revisión de orientación de Anat (1.3.45): giro 0 correcto (óptica umbilical mirando a la FID: pelvis arriba, ciego a la derecha)."
    json.dump(d, open(F, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(F, "a", encoding="utf-8").write("\n") if raw.endswith("\n") else None
    print("ok")


if __name__ == "__main__":
    main()
