"""config.yaml local (v1.3.20): el zip trae config.yaml.example; la primera ejecucion crea config.yaml; un config de
1.3.19 o anterior no reactiva profundidad/collar (eran valor de fabrica, no eleccion del usuario)."""
import os, shutil, tempfile, unittest
from pathlib import Path
import yaml
from endotrainer.localcfg import ensure_config, load_config, migrate

ROOT = Path(__file__).resolve().parents[1]


class LocalConfig(unittest.TestCase):
    def test_repo_ships_example_not_config(self):
        import subprocess
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
        if not files:
            self.skipTest("sin git (zip)")
        self.assertIn("config.yaml.example", files); self.assertNotIn("config.yaml", files)

    def test_created_from_example_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(ROOT / "config.yaml.example", os.path.join(d, "config.yaml.example"))
            p = os.path.join(d, "config.yaml")
            self.assertTrue(ensure_config(p))
            cfg = load_config(p, verbose=False)
            self.assertEqual(cfg["config_version"], 4); self.assertTrue(cfg["tracking"]["depth"]["enabled"])
            Path(p).write_text("camera: {index: 2}\n", encoding="utf-8")
            self.assertFalse(ensure_config(p))
            self.assertEqual(yaml.safe_load(Path(p).read_text(encoding="utf-8")), {"camera": {"index": 2}})

    def test_old_config_depth_collar_ignored(self):
        old = {"tracking": {"depth": {"enabled": True, "marker_mm": 10}, "collar": {"enabled": True, "marker_mm": 3},
                            "markers": {"izquierda": {"lower": [82, 100, 70]}}}}
        cfg, notes = migrate(old)
        self.assertNotIn("enabled", cfg["tracking"]["depth"]); self.assertNotIn("enabled", cfg["tracking"]["collar"])
        self.assertEqual(cfg["tracking"]["depth"]["marker_mm"], 10)
        self.assertEqual(cfg["tracking"]["markers"], old["tracking"]["markers"])      # colores calibrados intactos
        self.assertEqual(len(notes), 2)
        self.assertTrue(old["tracking"]["depth"]["enabled"])                          # no muta el original

    def test_new_config_respected(self):
        cfg, notes = migrate({"config_version": 2, "tracking": {"depth": {"enabled": True}}})
        self.assertTrue(cfg["tracking"]["depth"]["enabled"]); self.assertEqual(notes, [])
        cfg, notes = migrate({"config_version": 3, "tracking": {"depth": {"enabled": False}}})
        self.assertFalse(cfg["tracking"]["depth"]["enabled"]); self.assertEqual(notes, [])

    def test_v2_factory_depth_off_becomes_default_on(self):
        old = {"config_version": 2, "tracking": {"depth": {"enabled": False, "marker_mm": 9}, "collar": {"enabled": False}}}
        cfg, notes = migrate(old)
        self.assertNotIn("enabled", cfg["tracking"]["depth"]); self.assertEqual(cfg["tracking"]["depth"]["marker_mm"], 9)
        self.assertEqual(cfg["tracking"]["collar"], {"enabled": False}); self.assertEqual(len(notes), 1)
        self.assertFalse(old["tracking"]["depth"]["enabled"])


if __name__ == "__main__":
    unittest.main()
