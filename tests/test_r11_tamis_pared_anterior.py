"""R11.4: en TAMIS 3D la banda no-go 'Pared anterior' estaba sobre la pared posterior (28 mm de la lesion).
Se quita de la malla 3D y el aviso queda fijo en el HUD. El canal NO se amplia a 360 grados."""
import importlib.util, json, os, sys, unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


def _tamis_json():
    with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
        return json.load(f)["sim3d_gpu"]["procedures"]["tamis"]


class TestTamisParedAnteriorDatos(unittest.TestCase):
    def test_sin_banda_3d_y_con_aviso(self):
        t = _tamis_json()
        self.assertFalse(any(s["name"].startswith("Pared anterior") for s in t.get("structures", [])))
        self.assertIn("Pared anterior", t["aviso_hud"])
        self.assertTrue(any("Pared anterior" in h for h in t["hints"]))

    def test_canal_no_ampliado(self):
        self.assertEqual(_tamis_json()["tubular"]["lumen_r_m"], 0.04)

    def test_proc_cfg_no_hereda_banda(self):
        try:
            from endotrainer.sim3d.app3d import proc_cfg
        except Exception as e:
            self.skipTest(str(e))
        c = proc_cfg("tamis")
        self.assertFalse(any(s["name"].startswith("Pared anterior") for s in c.get("structures", [])))


@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado")
class TestTamisAvisoHUD(unittest.TestCase):
    def _lines(self, procedure):
        from endotrainer.sim3d import app3d
        sim = app3d.Sim3D(320, 180, "test", "cpu", verbose=False, procedure=procedure)
        got = []
        orig = sim.hud.draw
        sim.hud.draw = lambda out, lines, *a, **k: (got.append(list(lines)), orig(out, lines, *a, **k))[1]
        R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
        sim.frame(raw, 0.0)
        return got[-1]

    def test_aviso_en_hud_tamis(self):
        self.assertTrue(any(l.startswith("Pared anterior") for l in self._lines("tamis")))

    def test_sin_aviso_en_pelvis(self):
        self.assertFalse(any(l.startswith("Pared anterior") for l in self._lines("pelvis")))


if __name__ == "__main__":
    unittest.main()
