"""Apendicectomía laparoscópica (A, nivel N1): A. apendicular + ventana del mesoapéndice en la base; huecos G1/G2/G3/G14.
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

PROC = "apendicectomia"
APX = "Apéndice (pieza)"
CEC = "Pared cecal / convergencia de tenias (no-go térmico)"
ILE = "Íleon terminal (no-go térmico)"
ICA = "A. ileocólica (tronco, no ligar)"
AAP = "A. apendicular (ligar)"
URE = "Uréter der. (retroperitoneo)"
GON = "Vasos gonadales der. (retroperitoneo)"
ILI = "A. ilíaca común/externa der. (estrecho superior)"
CRIT = {CEC, ILE, ICA, URE, GON, ILI}
DEEP = (URE, GON, ILI)
FORBIDDEN = ("Toldt", "D2", "D3", "JSCCR", "JGCA", "colon", "gastrocólico", "epiplón", "anastomosis", "Reconstrucción")
ROOT = os.path.join(os.path.dirname(__file__), "..")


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


def _safe_point(t, s):
    pts = np.asarray(s["pts"])
    cand = [(a * (1 - f) + b * f) + [0, 0, s["radius"]] for a, b in zip(pts[:-1], pts[1:]) for f in np.linspace(.15, .85, 8)]
    return max(cand, key=lambda p: t.nearest_critical(p)[1])


def _summary(rep):
    from endotrainer.sim3d.scoring import summarize
    return summarize({"procedimiento": PROC, "diseccion_3d": rep})


class TestApxAnatomia(unittest.TestCase):
    """Sin taichi: relaciones anatómicas del esquema."""

    def test_roles(self):
        st = _st()
        self.assertEqual({n for n, s in st.items() if s["critical"]}, CRIT)
        self.assertEqual([n for n, s in st.items() if s.get("ligate")], [AAP])       # sólo la A. apendicular se liga
        self.assertFalse(st[AAP]["critical"])
        self.assertFalse(st[APX]["critical"]); self.assertFalse(st[APX].get("ligate", False))
        self.assertFalse(st[ICA].get("ligate", False))                              # pedículo ileocólico: no-go
        for n in DEEP:
            self.assertFalse(st[n].get("ligate", False), n)
        self.assertEqual(_cfg()["nodes"], [])
        self.assertIsNone(_raw().get("next_anastomosis"))

    def test_appendicular_artery_from_ileocolic_through_mesoappendix(self):
        st = _st(); a = np.asarray(st[AAP]["pts"]); ic = np.asarray(st[ICA]["pts"])
        self.assertTrue(np.allclose(a[0], ic[-1]))                 # nace del extremo del territorio ileocólico
        self.assertLess(_gap(ICA, AAP), 0)                         # contacto declarado (origen)
        self.assertGreater(ic[:, 0].max(), 0); self.assertLess(ic[:, 0].max(), np.asarray(st[APX]["pts"])[:, 0].min())  # ileocólica medial
        self.assertTrue(np.all(np.diff(a[:, 0]) > 0))              # de medial a lateral, hacia el apéndice
        self.assertTrue(np.all(np.diff(a[:, 2]) > 0))              # asciende desde la raíz del mesenterio hacia el apéndice
        g = _gap(AAP, APX)
        self.assertGreater(g, 0); self.assertLess(g, 0.003)       # discurre por el mesoapéndice a <3 mm de la pieza
        # el mesoapéndice (zona de movilización) queda entre la arteria y la base
        mob = _cfg()["mobilization"]; base = np.asarray(st[APX]["pts"][0])
        self.assertTrue(all(mob["min"][k] <= base[k] <= mob["max"][k] for k in (0, 2)))

    def test_base_on_cecum_at_taenia_convergence(self):
        st = _st(); apx = np.asarray(st[APX]["pts"])
        self.assertLess(_gap(APX, CEC), 0)                         # base unida al ciego (contacto declarado)
        from endotrainer.sim3d.scene import poly_dist
        d = poly_dist(apx, np.asarray(st[CEC]["pts"])) - st[CEC]["radius"] - st[APX]["radius"]
        self.assertEqual(int(np.argmin(d)), 0)                     # el punto en contacto es la base, no la punta
        self.assertLess(d[0], 0); self.assertGreater(d[-1], 0.03)
        self.assertIn("tenias", CEC)
        self.assertTrue(0.0016 <= st[APX]["radius"] <= 0.005)      # Ø 3,2-10 mm (Sakellariadis 2024)

    def test_ileum_and_cecum(self):
        self.assertLess(_gap(ILE, CEC), 0)                         # unión ileocecal (contacto declarado)
        self.assertGreater(_gap(ILE, APX), 0)
        self.assertGreater(_gap(ILE, AAP), 0.001)

    def test_retroperitoneum_posterior(self):
        st = _st()
        top_deep = max(float(np.asarray(st[n]["pts"])[:, 2].max()) + st[n]["radius"] for n in DEEP)
        for n in (APX, CEC):
            s = st[n]; self.assertGreater(float(np.asarray(s["pts"])[:, 2].min()) - s["radius"], top_deep, n)
        # uréter y gonadales cruzan la ilíaca en el estrecho superior (Selçuk 2018), el uréter medial a los gonadales
        self.assertLess(_gap(URE, ILI), 0.0005); self.assertLess(_gap(GON, ILI), 0.0005)
        self.assertLess(np.asarray(st[URE]["pts"])[:2, 0].max(), np.asarray(st[GON]["pts"])[:2, 0].min())
        # el uréter pasa por debajo (posterior) del íleon terminal donde se cruzan en planta (Selçuk 2018)
        from check_anatomy3d import _pts
        ile = np.asarray(st[ILE]["pts"]); U = _pts(st[URE]["pts"]); I = _pts(ile)
        dxy = np.linalg.norm(U[:, None, :2] - I[None, :, :2], axis=2)
        cross = dxy.min(1) < st[ILE]["radius"]
        self.assertTrue(cross.any())
        zi = I[np.argmin(dxy, axis=1), 2]
        self.assertTrue(np.all(U[cross, 2] + st[URE]["radius"] < zi[cross] - st[ILE]["radius"]))
        for n in DEEP:
            self.assertGreater(_gap(n, APX), 0.003, n); self.assertGreater(_gap(n, AAP), 0.001, n)

    def test_tubes_crossing_fat_surface_no_crown(self):
        """EndoPhys 11/11: un tubo cuyo eje queda 3-5 mm bajo el techo de grasa solo asoma la corona; la anchura de la
        interseccion (2*sqrt(r^2-h^2)) oscila de 0 a ~9 mm y los huecos de la malla la dejan dentada (íleon en 1.3.25+A).
        Regla: eje a +-1,5 mm del techo (sale ~media sección, anchura ~2r estable) o enterrado >= 2 mm."""
        from check_anatomy3d import _pts
        from endotrainer.sim3d.scene import fat_top
        c = _cfg()
        for n in (APX, CEC, ILE):
            s = _st(c)[n]; P = _pts(s["pts"]); h = fat_top(P[:, 0], P[:, 1], c) - P[:, 2]
            buried = P[:, 2] + s["radius"] <= fat_top(P[:, 0], P[:, 1], c) - 0.002
            self.assertTrue(np.all((np.abs(h) <= 0.0015) | buried), (n, float(h.min()), float(h.max())))

    def test_appendicular_corridor(self):
        """EndoPhys 11/11: holgura A. apendicular / críticas >= 2,5 mm (alerta 2 mm + punta 1,2 mm - 0,7 mm de pared
        tocada) y >= 60 % de la longitud ligable con la punta en cualquier cara (d_crit >= 3 mm, regla térmica)."""
        from check_anatomy3d import _pts
        from endotrainer.sim3d.scene import poly_dist
        c = _cfg(); st = _st(c)
        for n in (ILE, URE, GON, ILI):
            self.assertGreaterEqual(_gap(n, AAP), 0.0025, n)
        a = st[AAP]; A = _pts(a["pts"]); crit = [s for s in c["structures"] if s.get("critical")]
        ang = np.linspace(0, 2 * np.pi, 12, endpoint=False); ok = []
        for i in range(len(A)):
            t = A[min(i + 1, len(A) - 1)] - A[max(i - 1, 0)]; t = t / np.linalg.norm(t)
            u = np.cross(t, [0, 0, 1.0]); u /= np.linalg.norm(u); w = np.cross(t, u)
            P = A[i] + (a["radius"] + 0.0005) * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w)
            ok.append(bool((np.min([poly_dist(P, s["pts"]) - s["radius"] for s in crit], 0) >= c["clear"]["thermal_spread_m"]).all()))
        self.assertGreaterEqual(np.mean(ok), 0.6)

    def test_anatomy_clean(self):
        from check_anatomy3d import conflicts
        self.assertEqual(conflicts(PROC), [])
        self.assertGreaterEqual(len(CRIT), 4)


class TestApxDatos(unittest.TestCase):
    def test_text_no_colon_d2(self):
        r = _raw()
        txt = " ".join([r["title"], r["tips_movilizacion"], r["tips_nodos"], r["nota_no_simulado"], r["fase_ganglios"],
                        r["mobilization"]["label"]] + r["hints"])
        for w in FORBIDDEN:
            self.assertNotIn(w, txt, w)
        self.assertGreaterEqual(len(r["hints"]), 4)
        self.assertIn("APROXIMADO", r["title"]); self.assertIn("APROXIMADO", r["mobilization"]["label"])

    def test_sources(self):
        r = _raw()
        self.assertIn("_mapa", r)
        for w in ("32295644", "40159672", "38251790", "37807985", "30693143", "39720866", "41769549", "42756301", "APROXIMADO"):
            self.assertIn(w, r["_fuentes"], w)
        self.assertIn("no verificado", r["_fuentes"])
        refs = _read("docs/REFERENCES.md")
        for w in ("PMC11831545", "PMC12936451", "PMC13582520", "PMID 32295644", "PMID 40159672", "NO VERIFICADO"):
            self.assertIn(w, refs, w)

    def test_summary_without_nodes_g3_g14(self):
        s = _summary({"movilizacion_pct": 0, "pediculos_total": 1, "vasos_ligados": {}, "exposicion_ganglios": {}})
        txt = " ".join(s["lineas"] + s["consejos"])
        for w in FORBIDDEN + ("Siguiente:", "ganglios expuestos"):
            self.assertNotIn(w, txt, w)
        self.assertIn("muñón", txt); self.assertIn("mesoapéndice", txt)
        self.assertEqual(s["progreso"], 0)
        s = _summary({"movilizacion_pct": 0, "pediculos_total": 1, "vasos_ligados": {AAP: 1.0}, "exposicion_ganglios": {}})
        self.assertEqual(s["progreso"], 58)                       # 35/60
        s = _summary({"movilizacion_pct": 100.0, "pediculos_total": 1, "vasos_ligados": {AAP: 1.0}, "exposicion_ganglios": {}})
        self.assertEqual(s["progreso"], 100)                      # G3: llega a 100 sin ganglios
        self.assertNotIn("Siguiente:", " ".join(s["lineas"]))

    def test_other_modes_scoring_unchanged(self):
        from endotrainer.sim3d.scoring import summarize
        rep = {"movilizacion_pct": 100.0, "pediculos_total": 4, "vasos_ligados": {str(i): 1 for i in range(4)},
               "exposicion_ganglios": {"Ganglio": 1.0}}
        s = summarize({"procedimiento": "hemicolectomia_der", "diseccion_3d": rep})
        self.assertEqual(s["progreso"], 100)
        self.assertIn("Siguiente: anastomosis_ileocolica (menú J)", " ".join(s["lineas"]))
        rep["exposicion_ganglios"] = {"Ganglio": 0.0}
        self.assertEqual(summarize({"procedimiento": "hemicolectomia_der", "diseccion_3d": rep})["progreso"], 60)

    def test_menu_and_wiring(self):
        bat = _read("run3d_windows.bat")
        self.assertIn("choice /c 123456789CEFGHIJKLMNAB ", bat)   # B (colecistectomía) después de A
        self.assertIn('if "%OPT%"=="21" set "PROC=apendicectomia"', bat)
        old = ["pelvis", "anastomosis", "anastomosis_colon", "vats", "tamis", "uniportal", "__2d"]
        for i, p in enumerate(old, 1):
            self.assertIn(f'if "%OPT%"=="{i}" set "PROC={p}"', bat)
        for i, p in enumerate(["tamis_cierre", "ivor_abdominal", "ivor_toracica", "ivor_anastomosis", "hemicolectomia_der",
                               "hemicolectomia_izq", "anastomosis_ileocolica", "gastrectomia_distal", "anastomosis_gastroyeyunal",
                               "resection_anterior_baja", "anastomosis_colorrectal"], 10):
            self.assertIn(f'if "%OPT%"=="{i}" set "PROC={p}"', bat)
        for key in "123456789CEFGHIJKLMNA":
            self.assertRegex(bat, rf"(?m)^echo\s+{key} ", key)        # todas las teclas siguen en el menú visible
        for p in ("run3d.sh", "main3d.py"):
            self.assertIn(PROC, _read(p))
        from endotrainer.sim3d.app3d import PROCEDURES, engine_of
        self.assertIn(PROC, PROCEDURES); self.assertEqual(PROCEDURES[PROCEDURES.index("anastomosis_colorrectal") + 1], PROC)   # A tras los modos previos
        self.assertEqual(engine_of(PROC), "tissue")

    def test_levels_metadata(self):
        from endotrainer import shared
        from endotrainer.sim3d.app3d import PROCEDURES
        from endotrainer.sim3d.niveles import levels, level_of, format_levels
        g = shared.data()["sim3d_gpu"]; meta = g["niveles"]
        for p in PROCEDURES:
            self.assertIn(g["procedures"][p]["nivel"], range(5), p)
            self.assertIn(p, meta["menu"], p)
        self.assertEqual(level_of(PROC), 1); self.assertEqual(meta["menu"][PROC], "A")
        self.assertEqual(level_of("anastomosis"), 0); self.assertEqual(level_of("resection_anterior_baja"), 4)
        self.assertFalse(meta["progresion"]["bloquea"])
        self.assertEqual(meta["progresion"]["umbral_exposicion_ganglio"], 0.6)
        self.assertEqual(meta["progresion"]["umbral_movilizacion_pct"], 90)
        self.assertEqual([n for n, _, _ in levels()], [0, 1, 2, 3, 4])
        bat = _read("run3d_windows.bat")
        for p, k in meta["menu"].items():                          # tecla del JSON = tecla del menú .bat
            self.assertRegex(bat, rf"(?m)^echo\s+{k} ", p)
        self.assertTrue(any("A  apendicectomia" in ln for ln in format_levels()))


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestApxMotor(unittest.TestCase):
    def test_only_appendicular_ligates(self):
        t = Tissue3D(app3d.proc_cfg(PROC), "baja")
        self.assertEqual(t.report()["pediculos_total"], 1)
        for s in t.scene.structures:                      # críticas / pieza: nunca se ligan
            if s.get("critical") or not s.get("ligate"):
                for p in np.asarray(s["pts"]):
                    for i in range(12):
                        t._ligate("izquierda", p + [0, 0, s["radius"]], True, t.t + (i + 1) / 30, 1 / 30)
                    t.t += 1
        self.assertEqual(t.vasos_ligados, {})
        s = next(x for x in t.scene.structures if x["name"] == AAP)
        q = _safe_point(t, s)
        self.assertGreaterEqual(t.nearest_critical(q)[1], t.cfg["clear"]["thermal_spread_m"])
        t._ligate("izquierda", q, True, t.t + 5, 5)        # un frame largo no basta
        self.assertNotIn(AAP, t.vasos_ligados)
        for i in range(10):
            t._ligate("izquierda", q, True, t.t + (i + 1) / 30, 1 / 30)
        self.assertEqual(set(t.vasos_ligados), {AAP})

    def test_invasion_all_criticals(self):
        t = Tissue3D(app3d.proc_cfg(PROC), "baja")
        for i, s in enumerate([x for x in t.scene.structures if x["critical"]]):
            b = t.invasions
            t._alerts("izquierda", np.array([0.05, 0.035, 0.05]), 1 + 3 * i)        # 1.3.29 (alertas_por_mano en todos los modos): sale de la zona crítica entre una y otra
            t._alerts("izquierda", np.asarray(s["pts"][1 if len(s["pts"]) > 2 else 0]), 2 + 3 * i)
            self.assertGreater(t.invasions, b, s["name"])

    def test_phases_report_and_progress_g1_g3(self):
        t = Tissue3D(app3d.proc_cfg(PROC), "baja")
        self.assertGreater(int(t.mobilization_tets.sum()), 0)
        rep = t.report()                                   # G1: sin next_anastomosis no lanza KeyError
        self.assertIsNone(rep["fases_hemicolectomia"]["siguiente"])
        self.assertEqual(t.hemi_status()["fase"], "control vascular")
        s = next(x for x in t.scene.structures if x["name"] == AAP); q = _safe_point(t, s)
        for i in range(10):
            t._ligate("izquierda", q, True, t.t + (i + 1) / 30, 1 / 30)
        self.assertEqual(t.hemi_status()["fase"], "movilización")       # sin fase ganglionar
        self.assertEqual(_summary(t.report())["progreso"], 58)
        t._deactivate(np.nonzero(t.mobilization_tets)[0])
        h = t.hemi_status()
        self.assertTrue(h["completo"]); self.assertEqual(h["fase"], "completo")
        s = _summary(t.report())
        self.assertEqual(s["progreso"], 100)
        txt = " ".join(s["lineas"] + s["consejos"])
        for w in FORBIDDEN + ("Siguiente:",):
            self.assertNotIn(w, txt, w)

    def test_demo_without_nodes_g2(self):
        from types import SimpleNamespace
        c = app3d.proc_cfg(PROC); t = Tissue3D(c, "baja"); now = 0.0
        calls = []

        def run(n, hand_px, jaw, caut=False, tag=None, move=None, hand="izquierda", world=None):
            nonlocal now
            calls.append(tag)
            if world is None:
                return
            for i in range(n):
                now += 1 / 60
                t.step(1 / 60, {hand: {"pos": world, "jaw": jaw, "cautery": caut}}, now)
        app3d._demo_generic(SimpleNamespace(c=c, tissue=t), run, lambda q: q[:2])   # sin IndexError
        self.assertIn("3_diseccion", calls); self.assertIn("4_diseccion", calls)
        self.assertEqual(set(t.vasos_ligados), {AAP})
        self.assertGreater(t.thermal, 0)
        self.assertTrue(np.isfinite(t.positions()).all())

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
