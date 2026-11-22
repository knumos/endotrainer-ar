"""Resección anterior baja (RAB): ligadura alta de AMI + VMI, D3 JSCCR (253/252/251), TME. Mecanismos APROXIMADOS."""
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

PROC = "resection_anterior_baja"
IMA = "A. mesentérica inferior (origen, ligadura alta)"
IMV = "V. mesentérica inferior (junto a Treitz, ligar)"


def _cfg(p=PROC):
    from endotrainer import shared
    from endotrainer.sim3d.app3d import _merge
    base = shared.data()["sim3d_gpu"]
    return _merge(base, base["procedures"][p])


def _safe_point(t, s):
    pts = np.asarray(s["pts"])
    cand = [(a * (1 - f) + b * f) + [0, 0, s["radius"]] for a, b in zip(pts[:-1], pts[1:]) for f in np.linspace(.15, .85, 8)]
    return max(cand, key=lambda p: t.nearest_critical(p)[1])


class TestRABData(unittest.TestCase):
    """Sin taichi: datos y cableado."""

    def test_two_pedicles_high_ligation(self):
        c = _cfg()
        lig = [s["name"] for s in c["structures"] if s.get("ligate")]
        self.assertEqual(sorted(lig), sorted([IMA, IMV]))
        for s in c["structures"]:
            if s.get("ligate"):
                self.assertFalse(s["critical"], s["name"])
        for n in ("A. cólica izquierda (en la pieza)", "A. sigmoidea (en la pieza)", "A. rectal superior (en la pieza)"):
            s = next(x for x in c["structures"] if x["name"] == n)
            self.assertFalse(s.get("ligate", False), n)
            self.assertFalse(s["critical"], n)

    def test_sra_is_not_the_preserved_vessel_of_left_hemi(self):
        hemi = {s["name"]: s for s in _cfg("hemicolectomia_izq")["structures"]}
        self.assertTrue(hemi["A. rectal superior (preservar)"]["critical"])
        names = {s["name"] for s in _cfg()["structures"]}
        self.assertNotIn("A. rectal superior (preservar)", names)
        self.assertNotIn("A. mesentérica inferior (tronco)", names)
        self.assertFalse(any("Toldt" in n or "Bazo" in n for n in names))

    def test_ima_originates_from_aorta_and_sra_continues_caudally(self):
        from check_anatomy3d import clearances
        c = _cfg()
        st = {s["name"]: np.asarray(s["pts"]) for s in c["structures"]}
        g = {tuple(sorted((a, b))): v for a, b, v, ok in clearances(PROC)}
        self.assertLess(g[tuple(sorted((IMA, "Aorta")))], 0)
        sra = st["A. rectal superior (en la pieza)"]
        self.assertTrue(np.allclose(sra[0], st[IMA][-1]))
        self.assertGreater(sra[-1][1], 0.055)                      # llega al mesorrecto (caudal)
        mob = c["mobilization"]
        self.assertGreaterEqual(sra[-1][1], mob["min"][1])

    def test_critical_structures_present(self):
        c = _cfg()
        crit = {s["name"] for s in c["structures"] if s["critical"]}
        for key in ("Aorta", "Plexo hipogástrico superior", "Nervio hipogástrico izq.", "Nervio hipogástrico der.", "Uréter izq.",
                    "Vasos gonadales izq.", "Treitz", "Waldeyer", "Denonvilliers"):
            self.assertTrue(any(key in n for n in crit), key)
        for n in crit:
            if "Waldeyer" in n or "Denonvilliers" in n:
                self.assertIn("APROXIMADO", n)

    def test_topology(self):
        c = _cfg()
        st = {s["name"]: np.asarray(s["pts"]) for s in c["structures"]}
        ima, ao = st[IMA], st["Aorta"]
        shp = st["Plexo hipogástrico superior (promontorio)"]
        # uréter lateral al pedículo de la AMI en todo su recorrido por el campo
        # 1.3.45 (revision de orientacion de Anat): datos reflejados x -> W - x, lateral izquierdo = x MENOR
        self.assertLess(st["Uréter izq."][:, 0].max(), ima[:, 0].min() - 0.015)
        # plexo hipogástrico superior caudal al origen de la AMI, hasta la bifurcación aórtica / promontorio
        self.assertGreater(shp[0][1], ima[0][1])
        self.assertGreaterEqual(shp[-1][1], ao[-1][1])
        # VMI craneal (Treitz) y separada del no-go pancreático
        from check_anatomy3d import clearances
        g = {tuple(sorted((a, b))): v for a, b, v, ok in clearances(PROC)}
        tre = next(n for n in st if "páncreas" in n)
        self.assertGreater(g[tuple(sorted((IMV, tre)))], 0.003)
        self.assertLess(st[IMV][:, 1].min(), 0.005)

    def test_anatomy_clean_and_nodes(self):
        from check_anatomy3d import conflicts
        self.assertEqual(conflicts(PROC), [])
        c = _cfg()
        self.assertEqual({n["name"].split()[1] for n in c["nodes"]}, {"253", "252", "251"})
        from endotrainer.sim3d.scene import fat_top
        for n in c["nodes"]:
            self.assertLessEqual(n["c"][2] + n["r"], float(fat_top(*n["c"][:2], c)) - .0005, n["name"])
            self.assertTrue(0.003 <= n["r"] <= 0.004)
        self.assertIn("APROXIMADO", c["mobilization"]["label"])
        self.assertIn("TME", c["mobilization"]["label"])
        self.assertIn("_mapa", _cfg_raw())

    def test_next_anastomosis_and_menu(self):
        c = _cfg()
        self.assertEqual(c["next_anastomosis"], {"mode": "anastomosis_colorrectal", "menu": "N"})
        root = os.path.join(os.path.dirname(__file__), "..")
        def read(name):
            with open(os.path.join(root, name), encoding="utf-8") as fh:
                return fh.read()
        bat = read("run3d_windows.bat")
        self.assertIn("choice /c 123456789CEFGHIJKLMNAB ", bat)   # A (apendicectomía) y B (colecistectomía) añadidas al final
        self.assertIn('if "%OPT%"=="19" set "PROC=resection_anterior_baja"', bat)
        self.assertIn('if "%OPT%"=="20" set "PROC=anastomosis_colorrectal"', bat)
        for p in (PROC, "anastomosis_colorrectal"):
            self.assertIn(p, read("run3d.sh"))
            self.assertIn(p, read("main3d.py"))

    def test_hints_and_sources(self):
        c = _cfg()
        h = " ".join(c["hints"])
        for w in ("Heald", "Waldeyer", "Denonvilliers", "hipogástric", "253", "252", "251", "menú N", "ligadura baja", "0,3 s"):
            self.assertIn(w, h)
        f = c["_fuentes"]
        for w in ("PMC6845287", "6751457", "3184105", "33635008", "32243350", "39228201", "APROXIMADO"):
            self.assertIn(w, f)

    def test_scoring_tips_mention_tme_not_toldt(self):
        from endotrainer.sim3d.scoring import summarize
        s = summarize({"procedimiento": PROC, "diseccion_3d": {
            "movilizacion_pct": 0, "pediculos_total": 2, "vasos_ligados": {},
            "exposicion_ganglios": {"Ganglio 253": 0}}})
        text = " ".join(s["lineas"] + s["consejos"])
        for w in ("TME", "D3", "253", "anastomosis_colorrectal (menú N)"):
            self.assertIn(w, text)
        for w in ("Toldt", "D3/CME no se evalúa", "JGCA", "gastrocólico"):
            self.assertNotIn(w, text)

    def test_other_tips_unchanged(self):
        from endotrainer.sim3d.scoring import summarize
        rep = {"movilizacion_pct": 0, "pediculos_total": 4, "vasos_ligados": {}, "exposicion_ganglios": {"Ganglio": 0}}
        t = " ".join(summarize({"procedimiento": "hemicolectomia_izq", "diseccion_3d": rep})["consejos"])
        self.assertIn("Toldt", t); self.assertIn("D3/CME no se evalúa", t)
        t = " ".join(summarize({"procedimiento": "gastrectomia_distal", "diseccion_3d": rep})["consejos"])
        self.assertIn("JGCA", t)

    def test_colorrectal_is_manual_surrogate_on_recto(self):
        from endotrainer.sim3d.app3d import proc_cfg, engine_of
        self.assertEqual(engine_of("anastomosis_colorrectal"), "anastomosis")
        c = proc_cfg("anastomosis_colorrectal")
        self.assertEqual(c["anastomosis"]["segment"], "recto")
        seg = c["anastomosis"]["segments"]["recto"]
        self.assertAlmostEqual(seg["wall"], 0.003); self.assertAlmostEqual(seg["r_out"], 0.02)
        text = " ".join(c["hints"])
        for w in ("mecánica", "doble grapado", "coloanal", "término-terminal", "APROXIMADO", "ileostomía"):
            self.assertIn(w, text)


def _cfg_raw():
    from endotrainer import shared
    return shared.data()["sim3d_gpu"]["procedures"][PROC]


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestRABEngine(unittest.TestCase):
    def test_both_pedicles_ligate_with_sustained_energy(self):
        t = Tissue3D(app3d.proc_cfg(PROC), "baja")
        self.assertEqual(t.report()["pediculos_total"], 2)
        for s in t.scene.structures:
            if s.get("ligate"):
                q = _safe_point(t, s)
                self.assertGreaterEqual(t.nearest_critical(q)[1], t.cfg["clear"]["thermal_spread_m"], s["name"])
                t._ligate("izquierda", q, True, t.t + 5, 5)        # un frame largo no basta
                self.assertNotIn(s["name"], t.vasos_ligados)
                for i in range(10):
                    t._ligate("izquierda", q, True, t.t + (i + 1) / 30, 1 / 30)
                t.t += 1
                self.assertIn(s["name"], t.vasos_ligados)
        self.assertEqual(set(t.vasos_ligados), {IMA, IMV})

    def test_critical_and_specimen_vessels_never_ligate(self):
        t = Tissue3D(app3d.proc_cfg(PROC), "baja")
        for s in t.scene.structures:
            if s.get("critical") or not s.get("ligate"):
                for p in np.asarray(s["pts"]):
                    for i in range(12):
                        t._ligate("izquierda", p + [0, 0, s["radius"]], True, i / 30, 1 / 30)
                    t.t += 1
        self.assertNotIn("A. rectal superior (en la pieza)", t.vasos_ligados)
        self.assertNotIn("A. cólica izquierda (en la pieza)", t.vasos_ligados)
        self.assertNotIn("A. sigmoidea (en la pieza)", t.vasos_ligados)
        for s in t.scene.structures:
            if s.get("critical"):
                self.assertNotIn(s["name"], t.vasos_ligados)

    def test_mobilization_zone_and_phases(self):
        from endotrainer.sim3d.scoring import summarize
        t = Tissue3D(app3d.proc_cfg(PROC), "baja")
        zone = np.nonzero(t.mobilization_tets)[0]
        self.assertGreater(len(zone), 0)
        self.assertEqual(t.mobilization_pct(), 0)
        q = t.cent0[zone[np.argmax(t.cent0[zone, 2])]]
        t._clear_and_energy("izquierda", q, OPEN, False, 1, 1 / 30)
        self.assertGreater(t.report()["movilizacion_pct"], 0)
        t = Tissue3D(app3d.proc_cfg(PROC), "baja")
        self.assertEqual(len({int(n) for n in t.scene.node_of_tet if n >= 0}), 3)
        self.assertEqual(t.hemi_status()["fase"], "control vascular")
        for s in t.scene.structures:
            if s.get("ligate"):
                q = _safe_point(t, s)
                for i in range(10):
                    t._ligate("izquierda", q, True, t.t + (i + 1) / 30, 1 / 30)
                t.t += 1
        summ = lambda: summarize({"procedimiento": PROC, "diseccion_3d": t.report()})
        self.assertEqual(summ()["progreso"], 35)
        self.assertEqual(t.hemi_status()["fase"], "D3")
        for col in t.node_cols:
            t._deactivate(col)
        self.assertEqual(t.hemi_status()["fase"], "movilización")
        t._deactivate(np.nonzero(t.mobilization_tets)[0])
        self.assertEqual(summ()["progreso"], 100)
        self.assertTrue(t.hemi_status()["completo"])
        self.assertIn("anastomosis_colorrectal (menú N)", " ".join(summ()["lineas"]))

    def test_shp_and_ureter_invasion(self):
        t = Tissue3D(app3d.proc_cfg(PROC), "baja")
        for i, n in enumerate(("Plexo hipogástrico superior (promontorio)", "Uréter izq.")):
            u = next(s for s in t.scene.structures if s["name"] == n)
            before = t.invasions
            t._alerts("izquierda", np.array([0.05, 0.035, 0.05]), 1 + 3 * i)        # 1.3.29 (alertas_por_mano en todos los modos): sale de la zona crítica entre una y otra
            t._alerts("izquierda", np.asarray(u["pts"][1]), 2 + 3 * i)
            self.assertGreater(t.invasions, before, n)

    def test_demo_ligates_and_warns(self):
        from types import SimpleNamespace
        c = app3d.proc_cfg(PROC); t = Tissue3D(c, "baja"); now = 0.0

        def run(n, hand_px, jaw, caut=False, tag=None, move=None, hand="izquierda", world=None):
            nonlocal now
            if world is None:
                return
            for i in range(n):
                now += 1 / 60
                t.step(1 / 60, {hand: {"pos": world, "jaw": jaw, "cautery": caut}}, now)
        app3d._demo_generic(SimpleNamespace(c=c, tissue=t), run, lambda q: q[:2])
        self.assertGreaterEqual(len(t.vasos_ligados), 1)
        self.assertGreater(t.thermal, 0)

    def test_colorrectal_engine(self):
        from endotrainer.sim3d.bowel import Anastomosis3D
        c = app3d.proc_cfg("anastomosis_colorrectal"); A = Anastomosis3D(c, "baja")
        self.assertEqual(A.scene.segment, "recto")
        self.assertTrue(np.isfinite(A.positions()).all())

    def test_tubes_renderable(self):
        from endotrainer.sim3d.render_gl import tube_mesh
        for st in app3d.proc_cfg(PROC)["structures"]:
            v, n, f = tube_mesh(st["pts"], st["radius"])
            self.assertTrue(np.isfinite(v).all() and np.isfinite(n).all(), st["name"])


if __name__ == "__main__":
    unittest.main()
