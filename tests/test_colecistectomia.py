"""Colecistectomía laparoscópica (B, nivel N1): visión crítica de seguridad (CVS) antes de ligar cístico y A. cística;
huecos G4 (orden de fases), G5 (compuerta CVS), G6 (zonas etiquetadas), G7 (grasa a preservar), G11 (etiqueta del HUD).
Mecanismos y geometría APROXIMADOS (esquema docente 2,5D)."""
import os
import sys
import unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import backend, app3d
    backend.init(["cpu"], verbose=False)
    from endotrainer.sim3d.tissue import Tissue3D, OPEN
    HAVE = True
except ImportError:
    HAVE = False

PROC = "colecistectomia"
CBD = "Conducto hepático común / colédoco (no-go)"
RHD = "Conducto hepático derecho (no-go)"
CYD = "Conducto cístico (ligar tras CVS)"
CYA = "A. cística (ligar tras CVS)"
RHA = "A. hepática derecha (no-go; cruza por detrás del hepático común)"
PHA = "A. hepática común/propia (no-go)"
PV = "Vena porta (no-go, profunda)"
DUO = "Duodeno (no-go térmico)"
PLA = "Placa cística / lecho hepático (no-go: sangra si se profundiza)"
GBN = "Vesícula: cuello (pieza)"
GBH = "Vesícula: bolsa de Hartmann (pieza)"
GBB = "Vesícula: cuerpo y fondo (pieza, tracción a craneal)"
ROU = "Surco de Rouvière (referencia R4U)"
S4 = "Base del segmento 4 (referencia R4U)"
CRIT = {CBD, RHD, RHA, PHA, PV, DUO, PLA}
CRIT |= set()
GB = (GBN, GBH, GBB)
FORBIDDEN = ("Toldt", "D2", "D3", "JSCCR", "JGCA", "colon", "gastrocólico", "epiplón", "anastomosis", "Reconstrucción", "mesoapéndice")
ROOT = os.path.join(os.path.dirname(__file__), "..")
OLD_KEYS = "123456789CEFGHIJKLMNA"


def _raw():
    from endotrainer import shared
    return shared.data()["sim3d_gpu"]["procedures"][PROC]


def _cfg():
    from endotrainer import shared
    from endotrainer.sim3d.app3d import _merge
    base = shared.data()["sim3d_gpu"]
    return _merge(base, base["procedures"][PROC])


def _st(c=None):
    return {s["name"]: s for s in (c or _cfg())["structures"]}


def _gap(a, b):
    from check_anatomy3d import clearances
    return {tuple(sorted((x, y))): v for x, y, v, ok in clearances(PROC)}[tuple(sorted((a, b)))]


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as fh:
        return fh.read()


def _yline(x):
    (ax, ay), (bx, by) = _raw()["mobilization"][0]["linea"]["a"], _raw()["mobilization"][0]["linea"]["b"]
    return ay + (np.asarray(x) - ax) * (by - ay) / (bx - ax)


def _safe_point(t, s):
    pts = np.asarray(s["pts"])
    cand = [(a * (1 - f) + b * f) + [0, 0, s["radius"]] for a, b in zip(pts[:-1], pts[1:]) for f in np.linspace(.15, .85, 8)]
    return max(cand, key=lambda p: t.nearest_critical(p)[1])


def _summary(rep, proc=PROC):
    from endotrainer.sim3d.scoring import summarize
    return summarize({"procedimiento": proc, "diseccion_3d": rep})


def _hold(t, q, n=10):
    for i in range(n):
        t._ligate("izquierda", q, True, t.t + (i + 1) / 30, 1 / 30)
    t.t += n / 30 + 0.2


def _achieve_cvs(t):
    for _, m, cvs, _ in t.mob_zones:
        if cvs:
            t._deactivate(np.nonzero(m)[0])


class TestColAnatomia(unittest.TestCase):
    """Sin taichi: relaciones anatómicas del esquema."""

    def test_roles(self):
        st = _st(); r = _raw()
        self.assertEqual({n for n, s in st.items() if s["critical"]}, CRIT | {RHD})
        self.assertGreaterEqual(len(CRIT), 7)
        self.assertEqual({n for n, s in st.items() if s.get("ligate")}, {CYD, CYA})     # sólo cístico y A. cística
        for n, s in st.items():
            if s["critical"]:
                self.assertFalse(s.get("ligate", False), n)                           # ninguna crítica es ligable
        for n in GB + (ROU, S4):
            self.assertFalse(st[n]["critical"], n); self.assertFalse(st[n].get("ligate", False), n)
        self.assertEqual([nd["name"].split(" (")[0] for nd in r["nodes"]], ["Ganglio cístico"])
        self.assertIsNone(r.get("next_anastomosis")); self.assertEqual(r["nivel"], 1)

    def test_calibers(self):
        st = _st()
        self.assertAlmostEqual(st[CBD]["radius"] * 2000, 5.0, delta=0.3)              # Ø 4,97 mm (Chau 2024)
        self.assertTrue(0.0018 <= st[CYD]["radius"] <= 0.0022)                          # Ø 4,21 mm (Plutecki 2026)
        self.assertLess(st[CYA]["radius"], st[RHA]["radius"])

    def test_cystic_duct_joins_cbd_laterally_mid_level(self):
        st = _st(); cbd = np.asarray(st[CBD]["pts"]); cyd = np.asarray(st[CYD]["pts"])
        self.assertLess(_gap(CBD, CYD), 0); self.assertLess(_gap(CYD, GBN), 0)        # contactos declarados
        y0 = cyd[0, 1]; xc = np.interp(y0, cbd[:, 1], cbd[:, 0])
        self.assertGreater(cyd[0, 0], xc)                                               # cara lateral (derecha) del hepático común
        self.assertTrue(cbd[0, 1] + (cbd[-1, 1] - cbd[0, 1]) / 3 <= y0 <= cbd[0, 1] + 2 * (cbd[-1, 1] - cbd[0, 1]) / 3)   # nivel medio
        self.assertTrue(np.all(np.diff(cyd[:, 0]) > 0))                                 # de medial (colédoco) a lateral (cuello)

    def test_cystic_artery_from_rha_inside_triangle_cranial_to_duct(self):
        st = _st(); a = np.asarray(st[CYA]["pts"]); cyd = np.asarray(st[CYD]["pts"]); cbd = np.asarray(st[CBD]["pts"])
        self.assertTrue(any(np.allclose(a[0], p) for p in st[RHA]["pts"]))             # nace de la A. hepática derecha (79 %, Andall)
        self.assertLess(_gap(RHA, CYA), 0)
        self.assertTrue(np.all(a[:, 0] > cbd[:, 0].max()))                              # lateral al hepático común (dentro del triángulo)
        self.assertTrue(np.all(a[:, 1] < np.interp(a[:, 0], cyd[:, 0], cyd[:, 1])))    # craneal al cístico
        self.assertTrue(np.all(np.diff(a[:, 2]) > 0))                                   # asciende desde la hepática derecha a la vesícula
        self.assertLess(min(_gap(CYA, g) for g in GB), 0.003)                            # llega a la vesícula
        self.assertLess(_gap(CYA, "Ganglio cístico (Mascagni/Lund; referencia de la A. cística)"), 0.002)   # el ganglio la marca

    def test_rha_from_proper_hepatic_and_posterior_to_chd(self):
        from check_anatomy3d import _pts
        st = _st(); self.assertLess(_gap(PHA, RHA), 0)
        C = _pts(st[CBD]["pts"]); A = _pts(st[RHA]["pts"])
        dxy = np.linalg.norm(A[:, None, :2] - C[None, :, :2], axis=2)
        cross = dxy.min(1) < st[CBD]["radius"]
        self.assertTrue(cross.any())
        zc = C[np.argmin(dxy, axis=1), 2]
        self.assertTrue(np.all(A[cross, 2] + st[RHA]["radius"] < zc[cross] - st[CBD]["radius"]))   # por detrás (71,6 %, Dandekar)
        self.assertGreater(_gap(CBD, RHA), 0)

    def test_portal_triad(self):
        st = _st(); P = lambda n: np.asarray(st[n]["pts"])
        y = 0.055
        x = {n: np.interp(y, P(n)[:, 1], P(n)[:, 0]) for n in (PHA, PV, CBD)}
        z = {n: np.interp(y, P(n)[:, 1], P(n)[:, 2]) for n in (PHA, PV, CBD)}
        self.assertLess(x[PHA], x[PV]); self.assertLess(x[PV], x[CBD])                # A. hepática medial, colédoco lateral
        self.assertLess(z[PV], z[PHA]); self.assertLess(z[PV], z[CBD])                # porta posterior (APROXIMADO)
        top_duo = min(np.asarray(st[DUO]["pts"])[:, 2]) - st[DUO]["radius"]
        self.assertLess(P(CBD)[-1, 2] + st[CBD]["radius"], top_duo)                     # colédoco por detrás del duodeno

    def test_r4u_line_and_dissection_side(self):
        st = _st(); r = _raw()
        ln = r["mobilization"][0]["linea"]
        self.assertTrue(np.allclose(ln["a"], np.asarray(st[S4]["pts"])[-1][:2]))       # base del S4
        self.assertTrue(np.allclose(ln["b"], np.asarray(st[ROU]["pts"])[0][:2]))       # techo del surco de Rouvière
        for z in r["mobilization"][:2]:
            self.assertEqual(z["linea"], ln); self.assertEqual(z["linea"]["lado"], "craneal")
        a = np.asarray(st[CYA]["pts"]); self.assertTrue(np.all(a[:, 1] < _yline(a[:, 0])))     # A. cística por encima de R4U
        cyd = np.asarray(st[CYD]["pts"]); self.assertLess(cyd[-1, 1], _yline(cyd[-1, 0]))      # lado vesicular del cístico, encima
        cbd = np.asarray(st[CBD]["pts"]); self.assertGreater(cyd[0, 1], _yline(np.interp(cyd[0, 1], cbd[:, 1], cbd[:, 0])))  # unión debajo
        nd = np.asarray(r["nodes"][0]["c"]); self.assertLess(nd[1], _yline(nd[0]))
        caud = r["keep_fat"][1]["linea"]
        self.assertEqual(caud["lado"], "caudal"); self.assertGreaterEqual(caud["margen_m"], 0.004)
        self.assertEqual([caud["a"], caud["b"]], [ln["a"], ln["b"]])
        self.assertIn("Rouvière", ROU); self.assertLess(np.asarray(st[ROU]["pts"])[:, 2].max(), np.asarray(st[GBN]["pts"])[:, 2].min())

    def test_cvs_zones_g6(self):
        r = _raw(); st = _st(); zs = r["mobilization"]
        self.assertIsInstance(zs, list); self.assertEqual(len(zs), 3)
        self.assertEqual(len({z["label"] for z in zs}), 3)
        self.assertTrue(all(z["cvs"] for z in zs))
        self.assertEqual([z["hud"] for z in zs], ["anterior", "posterior", "tercio inferior"])
        # web/src/content.js compara cada elemento de una lista con el primero: claves homogéneas
        for lst in (zs, r["keep_fat"]):
            self.assertTrue(all(set(lst[0]) <= set(z) for z in lst))
        for z in zs:
            self.assertIn("APROXIMADO", z["label"]); self.assertIn("CVS", z["label"])
        self.assertAlmostEqual(zs[0]["min"][2], zs[1]["max"][2])                         # cara anterior + posterior contiguas
        cbd = np.asarray(st[CBD]["pts"]); xc = np.interp([zs[0]["min"][1], zs[0]["max"][1]], cbd[:, 1], cbd[:, 0]).max()
        self.assertGreater(zs[0]["min"][0], xc + st[CBD]["radius"] + 0.003)                # lejos de la pared del colédoco
        rha_top = max(p[2] for p in st[RHA]["pts"] if p[0] >= zs[1]["min"][0] - 0.003) + st[RHA]["radius"]   # tramo bajo el triángulo
        self.assertGreaterEqual(zs[1]["min"][2] - rha_top, 0.0025)                       # cara posterior por encima de la A. hepática dcha.
        lo = zs[2]; pla_top = max(p[2] for p in st[PLA]["pts"]) + st[PLA]["radius"]
        self.assertGreaterEqual(lo["min"][2] - pla_top, 0.003 - 1e-9)                   # sin entrar en el lecho hepático ni en su difusión térmica (EndoPhys)
        from endotrainer.sim3d.scene import fat_top
        c = _cfg(); h = np.asarray(st[GBH]["pts"])
        self.assertLess(lo["max"][2], float(fat_top(h[:, 0], h[:, 1], c).min()) - st[GBH]["radius"] + 0.0015)
        self.assertEqual(r["cvs_gate"]["min_pct"], 90)                                    # umbral actual (Oswaldo)

    @unittest.skipUnless(HAVE, "taichi no disponible")                                    # importa tissue (taichi)
    def test_r4u_line_clipped_beyond_rouviere(self):
        """EndoPhys 11/11: la línea R4U termina en el surco de Rouvière; prolongada como recta infinita dejaba la grasa
        lateral junto al duodeno (x > 0,075, y 0,054-0,073) del lado 'craneal' (sin aviso de grasa a preservar)."""
        from endotrainer.sim3d.tissue import _line_side
        r = _raw(); q = np.array([[0.095, 0.060, 0.01], [0.040, 0.020, 0.01]])
        for z in r["mobilization"] + [k for k in r["keep_fat"] if k.get("linea")]:
            self.assertTrue(z["linea"].get("recortar"), z["label"])
        ln = r["keep_fat"][1]["linea"]
        self.assertEqual(_line_side(q, ln).tolist(), [True, False])                      # junto al duodeno: caudal (a preservar)
        self.assertEqual(_line_side(q, dict(ln, recortar=False)).tolist(), [False, False])   # antes: no

    def test_keep_fat_g7(self):
        r = _raw(); st = _st(); k = r["keep_fat"]
        self.assertEqual(len(k), 2)
        med = k[0]; cbd = np.asarray(st[CBD]["pts"]); cyd = np.asarray(st[CYD]["pts"])
        self.assertLess(med["max"][0], cbd[:, 0].min() - st[CBD]["radius"])              # a la izquierda (medial) del colédoco
        self.assertGreaterEqual(med["min"][1], cyd[0, 1])                                 # por debajo de la unión cístico-coledociana
        self.assertIn("colédoco", med["label"])
        self.assertGreater(r["keep_fat_penalty"], 0)

    def test_tubes_crossing_fat_surface_no_crown(self):
        """Regla EndoPhys (apx 11/11): eje a ±1,5 mm del techo de grasa o enterrado >= 2 mm."""
        from check_anatomy3d import _pts
        from endotrainer.sim3d.scene import fat_top
        c = _cfg()
        for n, s in _st(c).items():
            P = _pts(s["pts"]); h = fat_top(P[:, 0], P[:, 1], c) - P[:, 2]
            buried = P[:, 2] + s["radius"] <= fat_top(P[:, 0], P[:, 1], c) - 0.002
            self.assertTrue(np.all((np.abs(h) <= 0.0015) | buried), (n, float(h.min()), float(h.max())))
        for n in (GBH, GBB, DUO):                                                         # vesícula y duodeno: visibles
            P = _pts(_st(c)[n]["pts"]); self.assertTrue(np.all(np.abs(fat_top(P[:, 0], P[:, 1], c) - P[:, 2]) <= 0.0015), n)

    def test_ligable_corridor(self):
        """Holgura ligable / crítica >= 2,5 mm (salvo el origen declarado) y >= 60 % de la longitud ligable con la punta en
        cualquier cara a >= 3 mm de toda crítica (regla térmica)."""
        from check_anatomy3d import _pts
        from endotrainer.sim3d.scene import poly_dist
        c = _cfg(); st = _st(c); crit = [s for s in c["structures"] if s.get("critical")]
        origin = {(CYD, CBD), (CYA, RHA)}
        for lig in (CYD, CYA):
            for s in crit:
                if (lig, s["name"]) not in origin:
                    self.assertGreaterEqual(_gap(lig, s["name"]), 0.0025, (lig, s["name"]))
            a = st[lig]; A = _pts(a["pts"]); ang = np.linspace(0, 2 * np.pi, 12, endpoint=False); ok = []
            for i in range(len(A)):
                t = A[min(i + 1, len(A) - 1)] - A[max(i - 1, 0)]; t = t / np.linalg.norm(t)
                u = np.cross(t, [0, 0, 1.0]); u /= np.linalg.norm(u); w = np.cross(t, u)
                P = A[i] + (a["radius"] + 0.0005) * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w)
                ok.append(bool((np.min([poly_dist(P, s["pts"]) - s["radius"] for s in crit], 0) >= c["clear"]["thermal_spread_m"]).all()))
            self.assertGreaterEqual(np.mean(ok), 0.6, lig)

    def test_anatomy_clean(self):
        from check_anatomy3d import conflicts
        self.assertEqual(conflicts(PROC), [])
        nd = _raw()["nodes"][0]; from endotrainer.sim3d.scene import fat_top
        self.assertGreaterEqual(float(fat_top(nd["c"][0], nd["c"][1], _cfg())) - (nd["c"][2] + nd["r"]), 0.0005)


class TestColDatos(unittest.TestCase):
    def test_texts(self):
        r = _raw()
        txt = " ".join([r["title"], r["tips_movilizacion"], r["tips_nodos"], r["tips_cvs"], r["tips_keep_fat"], r["nota_no_simulado"],
                        r["fase_ganglios"]] + [z["label"] for z in r["mobilization"]] + r["hints"])
        for w in FORBIDDEN:
            self.assertNotIn(w, txt, w)
        self.assertGreaterEqual(len(r["hints"]), 5)
        self.assertIn("APROXIMADO", r["title"]); self.assertIn("CVS", r["title"])
        self.assertIn("Rouvière", " ".join(r["hints"])); self.assertIn("subtotal", r["tips_cvs"])
        self.assertEqual(r["phase_order"], ["movilizacion", "ganglios", "control_vascular"])

    def test_sources(self):
        r = _raw(); self.assertIn("_mapa", r)
        pmids = ("29095575", "32399938", "30828991", "8000648", "20610259", "37629781", "33491141", "32681224", "34542789",
                 "9313706", "26788371", "36932210", "26698600", "38718450", "42190897", "32119375")
        for w in pmids + ("APROXIMADO", "solo metadatos"):
            self.assertIn(w, r["_fuentes"], w)
        refs = _read("docs/REFERENCES.md")
        sec = refs[refs.index("## Colecistectomía laparoscópica"):]
        for w in pmids:
            self.assertIn("PMID " + w, sec, w)
        for w in ("PMC10456257", "PMC4695647", "Solo metadatos", "NO VERIFICADO"):
            self.assertIn(w, sec, w)

    def test_summary_scoring_g5_g7(self):
        base = {"movilizacion_pct": 0, "pediculos_total": 2, "vasos_ligados": {}, "exposicion_ganglios": {"g": 0.0},
                "cvs": {"lograda": False, "t": None}, "ligaduras_antes_de_cvs": 0, "grasa_preservar_avisos": 0}
        s0 = _summary(base)
        self.assertEqual(s0["seguridad"], 100); self.assertIn("CVS NO lograda", " ".join(s0["lineas"]))
        s1 = _summary({**base, "ligaduras_antes_de_cvs": 2})
        self.assertEqual(s1["seguridad"], 80)                                             # 10 por intento bloqueado
        self.assertTrue(s1["consejos"][0].startswith("2 intento(s) de ligar sin CVS"))
        s2 = _summary({**base, "grasa_preservar_avisos": 3})
        self.assertEqual(s2["seguridad"], 85)                                             # 5 por aviso
        self.assertIn("grasa a preservar", s2["consejos"][0])
        full = {**base, "movilizacion_pct": 100.0, "vasos_ligados": {CYD: 5.0, CYA: 6.0}, "exposicion_ganglios": {"g": 1.0},
                "cvs": {"lograda": True, "t": 4.0}}
        s3 = _summary(full)
        self.assertEqual(s3["progreso"], 100); self.assertIn("CVS lograda (4 s)", " ".join(s3["lineas"]))
        txt = " ".join(s3["lineas"] + s3["consejos"])
        for w in FORBIDDEN + ("Siguiente:",):
            self.assertNotIn(w, txt, w)

    def test_other_modes_scoring_unchanged(self):
        rep = {"movilizacion_pct": 100.0, "pediculos_total": 4, "vasos_ligados": {str(i): 1 for i in range(4)},
               "exposicion_ganglios": {"Ganglio": 1.0}}
        s = _summary(rep, "hemicolectomia_der")
        self.assertEqual((s["progreso"], s["seguridad"]), (100, 100))
        self.assertIn("Siguiente: anastomosis_ileocolica (menú J)", " ".join(s["lineas"]))
        self.assertNotIn("CVS", " ".join(s["lineas"]))
        s = _summary({"movilizacion_pct": 100.0, "pediculos_total": 1, "vasos_ligados": {"x": 1.0}, "exposicion_ganglios": {}}, "apendicectomia")
        self.assertEqual(s["progreso"], 100); self.assertNotIn("CVS", " ".join(s["lineas"]))

    def test_menu_and_wiring(self):
        bat = _read("run3d_windows.bat")
        self.assertIn("choice /c " + OLD_KEYS + "B ", bat)
        self.assertIn('if "%OPT%"=="22" set "PROC=colecistectomia"', bat)
        self.assertIn('if "%OPT%"=="21" set "PROC=apendicectomia"', bat)
        old = ["pelvis", "anastomosis", "anastomosis_colon", "vats", "tamis", "uniportal", "__2d"]
        for i, p in enumerate(old, 1):
            self.assertIn(f'if "%OPT%"=="{i}" set "PROC={p}"', bat)
        for i, p in enumerate(["tamis_cierre", "ivor_abdominal", "ivor_toracica", "ivor_anastomosis", "hemicolectomia_der",
                               "hemicolectomia_izq", "anastomosis_ileocolica", "gastrectomia_distal", "anastomosis_gastroyeyunal",
                               "resection_anterior_baja", "anastomosis_colorrectal", "apendicectomia"], 10):
            self.assertIn(f'if "%OPT%"=="{i}" set "PROC={p}"', bat)
        for key in OLD_KEYS + "B":
            self.assertRegex(bat, rf"(?m)^echo\s+{key} ", key)
        with open(os.path.join(ROOT, "run3d_windows.bat"), "rb") as fh:
            raw = fh.read()
        self.assertTrue(all(b < 128 for b in raw))                                        # .bat en ASCII
        for p in ("run3d.sh", "main3d.py", "tools/make_previews.py", "README.md", "docs/GUIA_PRIMER_USO.md"):
            self.assertIn(PROC, _read(p), p)
        from endotrainer.sim3d.app3d import PROCEDURES, engine_of
        self.assertEqual(PROCEDURES[-1], PROC); self.assertEqual(engine_of(PROC), "tissue")

    def test_levels_and_route(self):
        from endotrainer import shared
        from endotrainer.sim3d import niveles
        meta = shared.data()["sim3d_gpu"]["niveles"]
        self.assertEqual(niveles.level_of(PROC), 1); self.assertEqual(meta["menu"][PROC], "B")
        self.assertEqual(len(set(meta["menu"].values())), len(meta["menu"]))             # teclas únicas
        r = niveles.route(); i = r.index("apendicectomia")
        self.assertEqual(r[i + 1], PROC); self.assertEqual(niveles.level_of(r[r.index(PROC) + 1]), 2)
        nxt, txt = niveles.recommend(PROC, True, "", [{"procedimiento": PROC, "cumple_umbral": "si"}])
        self.assertEqual(nxt, "pelvis"); self.assertIn("sube de nivel", txt)
        self.assertTrue(any("B  colecistectomia" in ln for ln in niveles.format_levels()))
        self.assertEqual(meta["progresion"]["umbral_movilizacion_pct"], _raw()["cvs_gate"]["min_pct"])


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestColMotor(unittest.TestCase):
    def _t(self, preset="baja"):
        return Tissue3D(app3d.proc_cfg(PROC), preset)

    def test_no_critical_ligates(self):
        t = self._t(); self.assertEqual(t.report()["pediculos_total"], 2)
        _achieve_cvs(t)                                     # incluso con la CVS lograda
        for s in t.scene.structures:                        # sobre una crítica: nunca se liga nada (regla térmica de 3 mm)
            if s.get("critical"):
                for p in np.asarray(s["pts"]):
                    _hold(t, p + [0, 0, s["radius"]], 12)
        self.assertEqual(t.vasos_ligados, {})
        for s in t.scene.structures:                        # pieza/referencias: sólo puede ligarse un pedículo vecino (cístico junto al cuello)
            if not s.get("critical") and not s.get("ligate"):
                for p in np.asarray(s["pts"]):
                    _hold(t, p + [0, 0, s["radius"]], 12)
        self.assertLessEqual(set(t.vasos_ligados), {CYD, CYA})

    def test_cvs_gate_blocks_then_allows_g5(self):
        t = self._t(); st = {s["name"]: s for s in t.scene.structures}
        self.assertFalse(t.cvs_ok())
        for n in (CYD, CYA):
            q = _safe_point(t, st[n]); self.assertGreaterEqual(t.nearest_critical(q)[1], t.cfg["clear"]["thermal_spread_m"])
            _hold(t, q)
            self.assertNotIn(n, t.vasos_ligados)                                         # no se ejecuta
            self.assertIn("SIN VISIÓN CRÍTICA", t.banner)
        self.assertEqual(t.cvs_blocked, 2)
        ev = [e for e in t.events if e["tipo"] == "ligadura_antes_de_CVS"]
        self.assertEqual({e["estructura"] for e in ev}, {CYD, CYA}); self.assertEqual(len(ev[0]["zonas_pct"]), 3)
        q = _safe_point(t, st[CYD]); t.t -= 1.0; _hold(t, q)                               # enfriamiento de 2 s: no duplica
        self.assertEqual(t.cvs_blocked, 2)
        rep = t.report(); self.assertEqual(rep["ligaduras_antes_de_cvs"], 2); self.assertFalse(rep["cvs"]["lograda"])
        self.assertLess(_summary(rep)["seguridad"], 100)
        _achieve_cvs(t); t.step(1 / 60, {})
        self.assertTrue(t.cvs_ok()); self.assertTrue(any(e["tipo"] == "cvs_lograda" for e in t.events))
        for n in (CYD, CYA):
            _hold(t, _safe_point(t, st[n]))
        self.assertEqual(set(t.vasos_ligados), {CYD, CYA}); self.assertEqual(t.cvs_blocked, 2)

    def test_partial_cvs_still_blocks(self):
        t = self._t(); st = {s["name"]: s for s in t.scene.structures}
        lab, m, _, _ = t.mob_zones[0]; t._deactivate(np.nonzero(m)[0])                   # sólo la cara anterior
        lab, m, _, _ = t.mob_zones[1]; idx = np.nonzero(m)[0]; t._deactivate(idx[: int(0.8 * len(idx))])   # posterior al 80 %
        _hold(t, _safe_point(t, st[CYA]))
        self.assertEqual(t.vasos_ligados, {}); self.assertEqual(t.cvs_blocked, 1)

    def test_phase_order_g4_and_progress(self):
        t = self._t(); st = {s["name"]: s for s in t.scene.structures}
        h = t.hemi_status()
        self.assertEqual(h["fase"], "visión crítica de seguridad (CVS)"); self.assertIsNone(h["siguiente"])
        self.assertEqual(set(h["zonas"]), {z["label"] for z in _raw()["mobilization"]}); self.assertFalse(h["cvs"]["lograda"])
        _achieve_cvs(t)
        for c in t.node_cols:
            t._deactivate(c)
        self.assertEqual(t.hemi_status()["fase"], "cístico y A. cística (tras CVS)")
        self.assertEqual(_summary(t.report())["progreso"], 65)                           # 40 + 25 (sin pedículos)
        for n in (CYD, CYA):
            _hold(t, _safe_point(t, st[n]))
        h = t.hemi_status(); self.assertTrue(h["completo"]); self.assertEqual(h["fase"], "completo (sección y extracción no simuladas)")
        s = _summary(t.report()); self.assertEqual(s["progreso"], 100); self.assertEqual(s["seguridad"], 100)
        txt = " ".join(s["lineas"] + s["consejos"])
        for w in FORBIDDEN + ("Siguiente:",):
            self.assertNotIn(w, txt, w)

    def test_zones_report_g6(self):
        t = self._t(); rep = t.report()
        self.assertEqual(len(rep["movilizacion_zonas"]), 3)
        lab, m, _, _ = t.mob_zones[2]; t._deactivate(np.nonzero(m)[0])
        z = t.zone_pcts(); self.assertEqual(z[lab], 100.0)
        self.assertAlmostEqual(t.mobilization_pct(), min(z.values()))                    # la zona más atrasada
        for pr in ("test", "media"):                                                       # todas las zonas con tets en todos los presets
            tt = self._t(pr)
            self.assertTrue(all(m.sum() >= 3 for _, m, _, _ in tt.mob_zones), pr)
            self.assertTrue(all(m.sum() >= 3 for _, m in tt.keep_zones), pr)

    def test_keep_fat_penalty_g7(self):
        t = self._t()
        for k, (lab, m) in enumerate(t.keep_zones):
            i = np.nonzero(m & t.active)[0]; i = i[np.argmax(t.cent0[i, 2])]
            t.t += 2.0; t._clear_and_energy("izquierda", t.cent0[i], OPEN, False, t.t, 1 / 60)
            self.assertEqual(t.keep_fat_hits, k + 1, lab)
            self.assertTrue(any(e["tipo"] == "grasa_preservar_disecada" and e["zona"] == lab for e in t.events))
        rep = t.report(); self.assertEqual(rep["grasa_preservar_avisos"], 2)
        self.assertEqual(_summary(rep)["seguridad"], 90)
        # disecar sólo dentro de las zonas CVS (cirujano ideal, de arriba abajo) no toca la grasa a preservar
        t = self._t(); z = t.mobilization_tets
        for _ in range(6):
            for i in np.nonzero(z & t.active)[0][np.argsort(-t.cent0[np.nonzero(z & t.active)[0], 2])]:
                if t.active[i]:
                    t.t += 0.06; t._clear_and_energy("izquierda", t.cent0[i], OPEN, False, t.t, 0.06); t._alerts("izquierda", t.cent0[i], t.t)
        self.assertTrue(t.cvs_ok()); self.assertEqual(t.keep_fat_hits, 0); self.assertEqual(t.invasions, 0)

    def test_invasion_all_criticals(self):
        t = self._t()
        for i, s in enumerate([x for x in t.scene.structures if x["critical"]]):
            b = t.invasions
            t._alerts("izquierda", np.array([0.05, 0.035, 0.05]), 1 + 3 * i)        # sale de la zona crítica entre una y otra (alertas_por_mano: episodio)
            t._alerts("izquierda", np.asarray(s["pts"][1 if len(s["pts"]) > 2 else 0]), 2 + 3 * i)
            self.assertGreater(t.invasions, b, s["name"])

    def test_hud_cvs_line_and_labels(self):
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure=PROC)
        try:
            got = []
            sim.hud.draw = lambda out, lines, *a, **k: got.append(list(lines))
            R, tv = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R, tv, 320, 180)
            sim.frame(raw, 1.0)
            L = got[-1]
            self.assertTrue(any(isinstance(l, str) and l.startswith("Nivel 1 · ") for l in L), L)
            self.assertTrue(any(isinstance(l, str) and l.startswith("Fase: visión crítica de seguridad (CVS)") for l in L), L)
            cvs_txt = [l for l in L if isinstance(l, str) and l.startswith("CVS: ")]
            self.assertTrue(any("NO LIGAR" in l for l in cvs_txt), L)
            cvs_bars = [l for l in L if isinstance(l, tuple) and l[0] == "bars" and str(l[1]).startswith("CVS")]
            names = " ".join(ch[0] for b in cvs_bars for ch in b[2])
            self.assertTrue(cvs_bars and "anterior" in names and "tercio inferior" in names, L)
            self.assertTrue(any((isinstance(l, str) and l.startswith("Referencias:")) or
                                (isinstance(l, tuple) and l[0] == "bars" and str(l[1]).startswith("Referencias")) for l in L), L)
            self.assertFalse(any((isinstance(l, str) and l.startswith("Ganglios:")) or
                                 (isinstance(l, tuple) and l[0] == "bars" and str(l[1]).startswith("Ganglios")) for l in L), L)
            self.assertFalse(any(isinstance(l, str) and l.startswith("Siguiente:") for l in L))
            _achieve_cvs(sim.tissue); sim.frame(raw, 2.0)
            self.assertTrue(any(isinstance(l, str) and l.startswith("CVS: LOGRADA") for l in got[-1]), got[-1])
        finally:
            sim.renderer.release()

    def test_retrocompat_other_modes(self):
        from endotrainer.sim3d.scene import Scene  # noqa: F401
        for proc in ("hemicolectomia_der", "apendicectomia", "resection_anterior_baja"):
            c = app3d.proc_cfg(proc); t = Tissue3D(c, "baja")
            lo, hi = np.asarray(c["mobilization"]["min"]), np.asarray(c["mobilization"]["max"])
            legacy = t.fat & np.all((t.cent0 >= lo) & (t.cent0 <= hi), axis=1)
            self.assertTrue(np.array_equal(t.mobilization_tets, legacy), proc)
            self.assertEqual(len(t.mob_zones), 1); self.assertEqual(t.keep_zones, [])
            h = t.hemi_status(); rep = t.report()
            self.assertEqual(h["fase"], "control vascular", proc)
            for k in ("cvs", "zonas", "zonas_hud"):
                self.assertNotIn(k, h, proc)
            for k in ("cvs", "ligaduras_antes_de_cvs", "movilizacion_zonas", "grasa_preservar_avisos"):
                self.assertNotIn(k, rep, proc)
            self.assertTrue(t.cvs_ok())                                                    # sin compuerta: siempre abierta

    def test_demo_shows_gate(self):
        from types import SimpleNamespace
        c = app3d.proc_cfg(PROC); t = Tissue3D(c, "baja"); now = 0.0; calls = []

        def run(n, hand_px, jaw, caut=False, tag=None, move=None, hand="izquierda", world=None):
            nonlocal now
            calls.append(tag)
            if world is None:
                return
            for i in range(n):
                now += 1 / 60
                t.step(1 / 60, {hand: {"pos": world, "jaw": jaw, "cautery": caut}}, now)
        app3d._demo_generic(SimpleNamespace(c=c, tissue=t), run, lambda q: q[:2])
        self.assertIn("4b_ligadura", calls)
        self.assertEqual(t.vasos_ligados, {}); self.assertGreaterEqual(t.cvs_blocked, 1)   # la demo choca con la compuerta CVS
        self.assertTrue(np.isfinite(t.positions()).all())

    def test_alertas_por_mano_cruce_estrecho(self):
        """EndoPhys 11/11: en el cruce colédoco/A. hepática dcha. (+0,9 mm) una punta quieta con ruido de tracking de 0,3 mm
        alterna la crítica más cercana; sin `alertas_por_mano` contaba 2 invasiones y 2 avisos térmicos/s."""
        import copy
        q = np.array([0.0206, 0.01632, 0.00425])                                            # equidistante (p1_cruce.py)
        for per_hand, n_inv, n_th in ((True, 1, 3), (False, 2, 6)):
            c = copy.deepcopy(app3d.proc_cfg(PROC)); c["alertas_por_mano"] = per_hand
            t = Tissue3D(c, "test"); nv = len(t.scene.X); t.surface = lambda: np.arange(nv)[:, None]
            d = t.structure_distances(q); self.assertLess(d[CBD], 0.002); self.assertLess(d[RHA], 0.002)
            rng = np.random.default_rng(3); now = 0.0
            for _ in range(90):                                                            # 3 s a 30 fps
                now += 1 / 30; p = q + rng.normal(0, 0.0003, 3); t._last_clear.clear()
                t._clear_and_energy("izquierda", p, OPEN, True, now, 1 / 30); t._alerts("izquierda", p, now)
            self.assertEqual(t.invasions, n_inv, per_hand); self.assertEqual(t.thermal, n_th, per_hand)
            if per_hand:
                ev = [e for e in t.events if e["tipo"] == "invasion_zona_critica"][0]
                self.assertEqual(set(ev["estructuras"]), {CBD, RHA})
        for proc in app3d.PROCEDURES:                                                       # 1.3.29 (Oswaldo): por mano en TODOS los modos
            self.assertIs(app3d.proc_cfg(proc).get("alertas_por_mano"), True, proc)
        self.assertNotIn("alertas_por_mano", _raw())                                         # viene de sim3d_gpu, no del modo
        c = copy.deepcopy(app3d.proc_cfg(PROC)); c.pop("alertas_por_mano")                  # sin la clave: por mano (defecto 1.3.29)
        self.assertTrue(bool(c.get("alertas_por_mano", True)))

    def test_alertas_por_mano_por_defecto_en_otro_modo(self):
        """1.3.29: el conteo por mano también rige fuera de colecistectomía (hemicolectomía derecha): una punta quieta con
        ruido junto a dos críticas cuenta 1 invasión y como máximo 1 aviso térmico/s; con false, el conteo de 1.3.28."""
        import copy
        g = app3d.proc_cfg("hemicolectomia_der"); t0 = Tissue3D(g, "test")
        crit = [s for s in t0.scene.structures if s.get("critical")]
        best = None                                                                          # punto con dos críticas a < 2 mm (rejilla)
        for i, a in enumerate(crit):
            for b in crit[i + 1:]:
                for pa in np.asarray(a["pts"]):
                    for pb in np.asarray(b["pts"]):
                        q = (pa + pb) / 2; d = t0.structure_distances(q)
                        if d[a["name"]] < 0.0015 and d[b["name"]] < 0.0015:
                            best = q; break
                    if best is not None: break
                if best is not None: break
            if best is not None: break
        if best is None:                                                                     # sin cruce: una sola crítica basta para el episodio
            s = crit[0]; best = np.asarray(s["pts"])[0] + [0, 0, s["radius"] * 0.5]
        res = {}
        for per_hand in (True, False):
            c = copy.deepcopy(g); c["alertas_por_mano"] = per_hand; t = Tissue3D(c, "test")
            rng = np.random.default_rng(5); now = 0.0
            for _ in range(90):
                now += 1 / 30; p = best + rng.normal(0, 0.0003, 3)
                t._alerts("izquierda", p, now); t._alerts("derecha", p, now)
            res[per_hand] = t.invasions
        self.assertEqual(res[True], 2)                                                      # 1 episodio por mano
        self.assertGreaterEqual(res[False], res[True])

    def test_desgarro_cuenta_para_cvs(self):
        """1.3.29 (Oswaldo): los tets perdidos por DESGARRO cuentan para el % de cada zona CVS, igual que la disección."""
        t = self._t("baja"); lab, m, cvs, _ = t.mob_zones[0]; self.assertTrue(cvs)
        before = t.cvs_zone_pcts()[lab]
        zi = np.nonzero(m & t.active)[0]; k = zi[len(zi) // 2]
        idx = np.unique(t.scene.T[k]); t.grab["izquierda"] = {"idx": idx}
        grab = t.solver.grab.to_numpy(); grab[idx] = 1; t.solver.grab.from_numpy(grab)
        n = len(t.active); hi = np.ones(n); hi[zi] = 5.0                                    # estiramiento forzado en la zona
        real = t.solver.stretch

        class _S:
            def to_numpy(self):
                return hi.copy()
        t.solver.stretch = _S()
        try:
            t._check_tear(1.0); t._check_tear(1.0 + t.cfg["tear"].get("hold_s", 0.15) + 0.01)
        finally:
            t.solver.stretch = real
        self.assertEqual(t.tears, 1); self.assertNotIn("izquierda", t.grab)
        after = t.cvs_zone_pcts()[lab]
        self.assertGreater(after, before)                                                   # el desgarro sube el % CVS
        self.assertAlmostEqual(after, t.hemi_status()["cvs"]["zonas"][lab], places=1)

    def test_cvs_penaliza_por_estructura_dos_intentos(self):
        """1.3.29 (Oswaldo): intentar ligar sin CVS el cístico y luego la A. cística = 2 penalizaciones (−10 cada una);
        el mismo pedículo dentro de los 2 s de enfriamiento = 1; pasado el enfriamiento vuelve a contar."""
        from endotrainer.sim3d.scoring import summarize
        st = {s["name"]: s for s in self._t().scene.structures}

        def seg(t):
            return summarize({"procedimiento": PROC, "diseccion_3d": t.report()})["seguridad"]
        t = self._t(); s0 = seg(t)
        _hold(t, _safe_point(t, st[CYD])); _hold(t, _safe_point(t, st[CYA]))               # dos estructuras distintas
        self.assertEqual(t.cvs_blocked, 2); self.assertEqual(s0 - seg(t), 20)
        t = self._t(); q = _safe_point(t, st[CYD])
        _hold(t, q); t.t -= 1.0; _hold(t, q)                                               # mismo pedículo, < 2 s
        self.assertEqual(t.cvs_blocked, 1); self.assertEqual(s0 - seg(t), 10)
        t.t += 2.5; _hold(t, q)                                                            # pasado el enfriamiento
        self.assertEqual(t.cvs_blocked, 2)

    def test_cvs_zones_safe_all_presets(self):
        """EndoPhys 11/11: ningún tet de zona CVS (incluido el respaldo de mallas gruesas) a < 3 mm de una crítica, y el
        cirujano ideal llega a la CVS con energía sin invasiones ni avisos térmicos también en el preset test."""
        from endotrainer.sim3d.scene import poly_dist
        for pr in ("test", "baja"):
            t = self._t(pr); crit = [s for s in t.scene.structures if s["critical"]]
            for lab, m, _, _ in t.mob_zones:
                d = np.min([poly_dist(t.cent0[m], s["pts"]) - s["radius"] for s in crit], 0)
                self.assertGreaterEqual(float(d.min()), t.cfg["clear"]["thermal_spread_m"], (pr, lab))
            z = t.mobilization_tets
            for _ in range(6):
                idx = np.nonzero(z & t.active)[0]
                for i in idx[np.argsort(-t.cent0[idx, 2])]:
                    if t.active[i]:
                        t.t += 0.06; t._clear_and_energy("izquierda", t.cent0[i], OPEN, True, t.t, 0.06); t._alerts("izquierda", t.cent0[i], t.t)
            self.assertTrue(t.cvs_ok(), pr); self.assertEqual((t.invasions, t.thermal, t.keep_fat_hits), (0, 0, 0), pr)

    def test_stable_presets(self):
        from endotrainer.sim3d.scene import Scene
        from endotrainer.sim3d.xpbd import XPBDSolver
        g = app3d.proc_cfg(PROC)
        for pr in ("test", "baja"):
            sc = Scene(g, pr); s = XPBDSolver(sc, g)
            for _ in range(10):
                s.step(g["dt"], g["presets"][pr]["substeps"])
            P = s.positions()[sc.T]
            J = np.linalg.det(np.stack([P[:, k] - P[:, 0] for k in (1, 2, 3)], -1)) / 6 / sc.vol
            self.assertEqual(int((J <= 0).sum()), 0, pr); self.assertTrue(np.isfinite(P).all(), pr)


if __name__ == "__main__":
    unittest.main()
