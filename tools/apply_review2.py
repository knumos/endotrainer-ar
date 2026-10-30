"""Aplica los puntos pendientes de la revision anatomica (lateralidad, estructuras 2D, kind nogo, VATS). Idempotente."""
import json, os
P = os.path.join(os.path.dirname(__file__), "..", "shared", "endotrainer_data.json")
d = json.load(open(P, encoding="utf-8"))
S = lambda name, kind, pts, w, crit, lt=0.5, lo=(0.06, 0): {"name": name, "kind": kind, "pts": pts, "width": w, "critical": crit,
    "target": False, "closed": False, "label_t": lt, "label_off": list(lo)}
def upsert(lst, s):
    for i, x in enumerate(lst):
        if x["name"] == s["name"]:
            lst[i] = s; return
    lst.append(s)
pel = d["anatomy_sets"]["pelvic"]
upsert(pel, S("A. ilíaca interna", "arteria", [[-0.56, 0.66], [-0.1, 0.8], [0.45, 0.86]], 0.06, True, 0.6, (0.0, 0.08)))
upsert(pel, S("Lig. umbilical medial", "ligamento", [[0.45, 0.84], [0.74, 0.25], [0.84, -0.4], [0.8, -0.85]], 0.03, False, 0.6, (0.06, 0)))
upsert(pel, S("N. genitofemoral", "nervio", [[-1.17, 0.62], [-1.13, 0.0], [-1.16, -0.62]], 0.02, True, 0.3, (-0.42, 0)))
upsert(pel, S("Vasos obturadores", "vena", [[0.54, 0.55], [0.42, 0.05], [0.2, -0.5]], 0.025, True, 0.15, (0.06, 0)))
upsert(pel, S("V. circunfleja ilíaca prof.", "vena", [[-1.12, -0.5], [-0.82, -0.58], [-0.5, -0.68]], 0.03, True, 0.1, (-0.1, -0.06)))
d["anatomy_sets"]["pelvic_side"] = "derecha"
d["anatomy_sets"]["_nota"] = ("pelvic = pared pelvica DERECHA vista desde el puerto umbilical: arriba = caudal (vejiga/pubis), abajo = craneal "
                              "(bifurcacion iliaca), izquierda de pantalla = lateral, derecha = medial. Misma lateralidad que sim3d_gpu.")
for m in d["modes"]:
    if m["id"] in (2, 6) and "DERECHA" not in m["title"]:
        m["title"] = m["title"] + " · LADO DERECHO"
    if m["id"] == 3:
        for a in m["anatomy"]:
            if a["name"].startswith("Pared anterior"):
                a["kind"] = "nogo"; a.pop("color", None)
    if m["id"] == 4:
        an = m["anatomy"]
        upsert(an, S("Cayado aórtico", "arteria", [[-0.98, -0.4], [-0.62, -0.6], [-0.2, -0.6], [0.15, -0.5]], 0.1, True, 0.55, (0.0, -0.1)))
        upsert(an, S("Lig. arterioso", "ligamento", [[-0.56, -0.5], [-0.52, -0.08]], 0.018, False, 0.5, (0.05, 0)))
        upsert(an, S("N. vago izq.", "nervio", [[-0.92, -0.75], [-0.85, -0.42], [-0.8, 0.0], [-0.74, 0.5]], 0.025, True, 0.85, (-0.3, 0)))
        leg = m["legend"]
        if not any(k == "ligamento" for k, _ in leg):
            leg.insert(-1, ["arteria", "Aorta / A. pulmonar"]); leg.insert(-1, ["ligamento", "Ligamento arterioso"])
            leg[:] = [x for x in leg if x != ["arteria", "Arteria pulmonar"]]
c = d["colors_rgb"]
c.setdefault("ligamento", [205, 200, 185]); c.setdefault("nogo", [255, 120, 140])
s3 = d["sim3d_gpu"]
s3["side"] = "derecha"
s3["_nota"] = s3["_nota"].replace("pared pelvica izquierda", "pared pelvica DERECHA (sistema dextrogiro: x craneal->caudal, y lateral->medial, z anterior equivale al lado derecho; tecla m = espejo para practicar el izquierdo)")
for st in s3["structures"]:
    if st["name"] == "Ureter":   # lado derecho: cruza la A. iliaca externa en la bifurcacion y queda MEDIAL a la interna (Luschka)
        st["pts"] = [[0.0, 0.01, 0.019], [0.008, 0.026, 0.0205], [0.02, 0.052, 0.0135], [0.04, 0.066, 0.009], [0.07, 0.068, 0.008]]
    if st["name"] == "A. iliaca interna":   # desciende posterior (profunda) desde la bifurcacion
        st["pts"] = [[0.0, 0.014, 0.0095], [0.008, 0.026, 0.0085], [0.02, 0.044, 0.005], [0.045, 0.058, 0.0025]]
with open(P, "w", encoding="utf-8") as f:
    json.dump(d, f, indent=1, ensure_ascii=False); f.write("\n")
print("ok")
