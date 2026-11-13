"""Gastrectomía distal por fases: mecanismos APROXIMADOS, sin resección ni clips."""
import unittest
import numpy as np
try:
    import taichi
    from endotrainer.sim3d import backend, app3d
    backend.init(["cpu"], verbose=False)
    from endotrainer.sim3d.tissue import Tissue3D, OPEN
    HAVE = True
except ImportError:
    HAVE = False

HEMIS = ("gastrectomia_distal",)


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestLigation(unittest.TestCase):
    def setUp(self):
        self.t = Tissue3D(app3d.proc_cfg(HEMIS[0]), "baja")
        self.v = next(s for s in self.t.scene.structures if s.get("ligate"))
        self.p = np.asarray(self.v["pts"][-1]) + [0, 0, self.v["radius"]]

    def energy(self, n=10):
        for i in range(n):
            self.t._ligate("izquierda", self.p, True, (i + 1) / 30, 1 / 30)

    def test_sustained_energy_and_report(self):
        self.energy(1)
        self.assertEqual(self.t.vasos_ligados, {})
        self.energy(10)
        self.assertIn(self.v["name"], self.t.report()["vasos_ligados"])
        self.assertEqual(self.t.report()["pediculos_total"], 4)
        self.t.reset()
        self.assertEqual(self.t.vasos_ligados, {})

    def test_single_long_frame_not_enough(self):
        self.t._ligate("izquierda", self.p, True, 5, 5)
        self.assertFalse(self.t.vasos_ligados)

    def test_interruption_resets(self):
        self.energy(5)
        self.t._ligate("izquierda", self.p, False, .2, 1 / 30)
        self.energy(5)
        self.assertFalse(self.t.vasos_ligados)
        self.t._ligate("izquierda", self.p, True, 2, 1 / 30)
        self.assertLess(self.t._ligation_hold["izquierda"][1], .1)

    def test_critical_energy_warning_and_invasion(self):
        # Surface-contact point in the existing critical thermal zone.
        v = self.t.scene.structures[0]
        x = self.t.positions()[np.unique(self.t.surface())]
        from endotrainer.sim3d.scene import poly_dist
        q = x[np.argmin(np.abs(poly_dist(x, v["pts"]) - v["radius"]))]
        for i in range(12):
            self.t._ligate("izquierda", q, True, i / 30, 1 / 30)
            self.t._clear_and_energy("izquierda", q, OPEN, True, i / 30, 1 / 30)
            self.t._alerts("izquierda", q, i / 30)
        self.assertFalse(self.t.vasos_ligados)
        self.assertGreater(self.t.thermal, 0)
        self.assertGreater(self.t.invasions, 0)

    def test_preserved_vessels_never_ligate(self):
        for proc in HEMIS:
            t = Tissue3D(app3d.proc_cfg(proc), "baja")
            for s in t.scene.structures:
                if s.get("critical"):
                    for i in range(12):
                        t._ligate("izquierda", np.asarray(s["pts"][0]), True, i / 30, 1 / 30)
            self.assertFalse(t.vasos_ligados)


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestGastricPhases(unittest.TestCase):
    def test_zones_clear_and_pancreas_invasion(self):
        for proc in HEMIS:
            t = Tissue3D(app3d.proc_cfg(proc), "baja")
            zone = np.nonzero(t.mobilization_tets)[0]
            self.assertGreater(len(zone), 0)
            self.assertEqual(t.mobilization_pct(), 0)
            # Actual clearing interaction, not an artificial counter increment.
            q = t.cent0[zone[np.argmax(t.cent0[zone, 2])]]
            t._clear_and_energy("izquierda", q, OPEN, False, 1, 1 / 30)
            self.assertGreater(t.report()["movilizacion_pct"], 0)
            u = next(s for s in t.scene.structures if s["name"] == "Páncreas (APROXIMADO)")
            t._alerts("izquierda", np.asarray(u["pts"][0]), 2)
            self.assertGreater(t.invasions, 0)

    def test_weighted_progress_and_phases(self):
        from endotrainer.sim3d.scoring import summarize
        for proc in HEMIS:
            t = Tissue3D(app3d.proc_cfg(proc), "baja")
            def summary():
                return summarize({"procedimiento": proc, "diseccion_3d": t.report()})
            self.assertEqual(summary()["progreso"], 0)
            self.assertEqual(t.hemi_status()["fase"], "control vascular")
            # All pedicles via sustained energy, using safe sampled surface points.
            for s in t.scene.structures:
                if not s.get("ligate"):
                    continue
                pts = np.asarray(s["pts"])
                candidates = [(a * (1-f) + b*f) + [0, 0, s["radius"]] for a,b in zip(pts[:-1],pts[1:]) for f in np.linspace(.15,.85,8)]
                q = max(candidates, key=lambda p: t.nearest_critical(p)[1])
                for i in range(10):
                    t._ligate("izquierda", q, True, t.t + (i+1)/30, 1/30)
                t.t += 1
            self.assertEqual(len(t.vasos_ligados), t.report()["pediculos_total"])
            self.assertEqual(summary()["progreso"], 35)
            self.assertEqual(t.hemi_status()["fase"], "D2")
            for col in t.node_cols:
                t._deactivate(col)
            self.assertEqual(t.hemi_status()["fase"], "movilización")
            t._deactivate(np.nonzero(t.mobilization_tets)[0])
            self.assertEqual(summary()["progreso"], 100)
            self.assertTrue(t.hemi_status()["completo"])
            self.assertIn(t.cfg["next_anastomosis"]["mode"], " ".join(summary()["lineas"]))

    def test_anatomy_and_unchanged_nodes(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from check_anatomy3d import conflicts
        expected = ({"1", "3", "4sb", "4d", "5", "6", "7", "8a", "9", "11p", "12a"},)
        for proc, nodes in zip(HEMIS, expected):
            self.assertEqual(conflicts(proc), [])
            c = app3d.proc_cfg(proc)
            self.assertEqual({n["name"].split()[1] for n in c["nodes"]}, nodes)
            self.assertIn("APROXIMADO", c["mobilization"]["label"])

    def test_other_procedures_unchanged(self):
        from endotrainer.sim3d.scoring import summarize
        for proc in ("pelvis", "ivor_abdominal"):
            t = Tissue3D(app3d.proc_cfg(proc), "baja")
            self.assertIsNone(t.hemi_status())
            for i in range(12):
                t._ligate("izquierda", np.asarray(t.cfg["nodes"][0]["c"]), True, i/30, 1/30)
            r = t.report()
            self.assertFalse(r["vasos_ligados"])
            self.assertNotIn("movilizacion_pct", r)
            t._deactivate(t.node_cols[0])
            r = t.report()
            s = summarize({"procedimiento":proc, "diseccion_3d":r})
            self.assertEqual(s["progreso"], round(100*np.mean(list(r["exposicion_ganglios"].values()))))
            self.assertNotIn("pediculos_ligados", s)


@unittest.skipUnless(HAVE, "taichi no disponible")
class TestGastricDemo(unittest.TestCase):
    def test_demo_ligates_and_warns(self):
        from types import SimpleNamespace
        for proc in HEMIS:
            c = app3d.proc_cfg(proc)
            t = Tissue3D(c, "baja")
            now = 0.0
            def run(n, hand_px, jaw, caut=False, tag=None, move=None, hand="izquierda", world=None):
                nonlocal now
                # Exercise the depth-scripted segments through the real tissue engine.
                if world is None:
                    return
                for i in range(n):
                    now += 1/60
                    t.step(1/60, {hand: {"pos": world, "jaw": jaw, "cautery": caut}}, now)
            app3d._demo_generic(SimpleNamespace(c=c, tissue=t), run, lambda q: q[:2])
            self.assertGreaterEqual(len(t.vasos_ligados), 1, proc)
            self.assertGreater(t.thermal, 0, proc)

class TestGastricData(unittest.TestCase):
    def test_gj_is_manual_surrogate(self):
        from endotrainer.sim3d.app3d import proc_cfg, engine_of
        c = proc_cfg("anastomosis_gastroyeyunal")
        self.assertEqual(engine_of("anastomosis_gastroyeyunal"), "anastomosis")
        text = " ".join(c["hints"])
        for word in ("Billroth II", "Roux", "laterolateral", "mecánica", "término-terminal", "APROXIMADO"):
            self.assertIn(word, text)
        self.assertEqual(c["anastomosis"]["segment"], "delgado")

    def test_gastric_tips_and_manual_handoff(self):
        from endotrainer.sim3d.scoring import summarize, COLUMNS
        s = summarize({"procedimiento":"gastrectomia_distal", "diseccion_3d":{
            "movilizacion_pct":0, "pediculos_total":4, "vasos_ligados":{},
            "exposicion_ganglios":{"Ganglio 1":0}}})
        text = " ".join(s["lineas"])
        for word in ("JGCA", "gastrocólico", "páncreas", "pedículo hepático", "anastomosis_gastroyeyunal (menú L)"):
            self.assertIn(word, text)
        self.assertNotIn("Toldt", text)
        self.assertNotIn("JSCCR", text)
        self.assertNotIn("siguiente_anastomosis", COLUMNS)

    def test_nodes_buried_and_four_pedicles(self):
        from endotrainer.sim3d.app3d import proc_cfg
        c = proc_cfg("gastrectomia_distal")
        self.assertEqual(sum(bool(s.get("ligate")) for s in c["structures"]), 4)
        for n in c["nodes"]:
            from endotrainer.sim3d.scene import fat_top
            self.assertLessEqual(n["c"][2] + n["r"], float(fat_top(*n["c"][:2], c)) - .0005)

    def test_critical_tubes_are_renderable(self):
        from endotrainer.sim3d.app3d import proc_cfg
        from endotrainer.sim3d.render_gl import tube_mesh
        for st in proc_cfg("gastrectomia_distal")["structures"]:
            with self.subTest(structure=st["name"]):
                v, n, f = tube_mesh(st["pts"], st["radius"])
                self.assertTrue(np.isfinite(v).all())
                self.assertTrue(np.isfinite(n).all())

    def test_all_stations_visible_in_wrapped_hud(self):
        from types import SimpleNamespace
        from endotrainer.sim3d import app3d
        c = app3d.proc_cfg("gastrectomia_distal")
        stub = SimpleNamespace(c=c, tissue=SimpleNamespace(node_exposure=lambda i:0))
        lines = app3d.Sim3D._node_hud_lines(stub)
        self.assertEqual(len(lines), 4)
        for nd in c["nodes"]:
            self.assertIn(nd["name"].replace("Ganglio ", ""), " ".join(lines))
        for proc in ("hemicolectomia_der", "hemicolectomia_izq", "ivor_abdominal", "ivor_toracica"):   # 1.3.33: wrap de 3 por línea
            stub.c = app3d.proc_cfg(proc)
            n = len(stub.c["nodes"])
            self.assertEqual(len(app3d.Sim3D._node_hud_lines(stub)), (n + 2) // 3, proc)
