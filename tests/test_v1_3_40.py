"""v1.3.40: migracion a config_version 4 en disco endurecida (Sec H-1..H-7) + BOM y config_version en el dict (Phys)."""
import codecs
import glob
import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

import yaml

from endotrainer import localcfg as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

V3 = """# mi configuracion
config_version: 3      # 3 = oclusion
camera:
  index: 1              # mi camara USB
tracking:
  enabled: true
  vision_worker: on
  jaw_scale_norm: true # lo active yo
  jaw_robust: {far_max_mult: 2.0}
  depth:
    enabled: true
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.d, True)
        self.p = os.path.join(self.d, "config.yaml")

    def _wb(self, data):
        with open(self.p, "wb") as f:
            f.write(data)

    def _rb(self, p=None):
        with open(p or self.p, "rb") as f:
            return f.read()

    def _baks(self):
        return sorted(glob.glob(self.p + ".bak-*"))

    def _tmps(self):
        return glob.glob(os.path.join(self.d, ".config-*"))

    def _load(self):
        with mock.patch("builtins.print") as pr:
            cfg = L.load_config(self.p, create=False, verbose=True)
        return cfg, "\n".join(" ".join(map(str, c.args)) for c in pr.call_args_list)

    def _off(self, cfg):
        t = cfg["tracking"]; self.assertEqual((t["jaw_robust"], t["jaw_scale_norm"], t["vision_worker"]), (False, False, False))


class TestPhys(Base):
    def test_bom_se_lee_se_migra_y_se_conserva(self):
        self._wb(codecs.BOM_UTF8 + V3.encode("utf-8"))
        cfg, out = self._load(); self._off(cfg)
        data = self._rb(); self.assertTrue(data.startswith(codecs.BOM_UTF8)); self.assertFalse(data[3:].startswith(codecs.BOM_UTF8))
        disk = yaml.safe_load(data.decode("utf-8-sig")); self.assertEqual(disk["config_version"], 4)
        self.assertFalse(disk["tracking"]["jaw_robust"]); self.assertIn("# mi camara USB", data.decode("utf-8-sig"))
        self.assertEqual(self._rb(self._baks()[0]), codecs.BOM_UTF8 + V3.encode("utf-8"))
        self.assertNotIn("AVISO: " + self.p + " sigue", out)

    def test_config_version_4_en_el_dict_tras_migrar(self):
        self._wb(V3.encode()); cfg, _ = self._load(); self.assertEqual(cfg["config_version"], 4)
        cfg, _ = self._load(); self.assertEqual(cfg["config_version"], 4)       # disco ya en 4

    def test_si_no_se_escribe_el_dict_sigue_en_3(self):
        self._wb(b"config_version: 3\ntracking: {jaw_robust: true}\n"); cfg, _ = self._load()
        self.assertEqual(cfg["config_version"], 3); self.assertFalse(cfg["tracking"]["jaw_robust"])


class TestSec(Base):
    def test_h7_latin1_aborta_seguro_y_off_en_memoria(self):
        data = V3.replace("# mi camara USB", "# cámara de la sesión").encode("latin-1")
        self._wb(data); cfg, out = self._load()
        self._off(cfg); self.assertEqual(self._rb(), data); self.assertEqual(self._baks(), []); self.assertEqual(self._tmps(), [])
        self.assertIn("no es UTF-8", out); self.assertIn("AVISO", out); self.assertEqual(cfg["camera"]["index"], 1)

    @unittest.skipIf(os.name != "posix", "enlaces simbolicos POSIX")
    def test_h2_enlace_simbolico_no_se_reescribe(self):
        real = os.path.join(self.d, "real.yaml")
        with open(real, "w", encoding="utf-8") as f:
            f.write(V3)
        os.symlink(real, self.p)
        cfg, out = self._load(); self._off(cfg)
        self.assertTrue(os.path.islink(self.p)); self.assertEqual(open(real, encoding="utf-8").read(), V3)
        self.assertEqual(self._baks(), []); self.assertIn("enlace simbolico", out); self.assertIn("AVISO", out)

    def test_h1_copia_identica_se_reutiliza(self):
        self._wb(V3.encode()); old = self.p + ".bak-20260101-000000"
        with open(old, "wb") as f:
            f.write(V3.encode())
        cfg, out = self._load()
        self.assertEqual(self._baks(), [old]); self.assertIn(old, out)
        self.assertEqual(yaml.safe_load(self._rb())["config_version"], 4)

    def test_h1_rotacion_deja_las_3_mas_nuevas(self):
        for i in range(5):
            with open(f"{self.p}.bak-2026010{i + 1}-000000", "wb") as f:
                f.write(b"vieja %d\n" % i)
        open(self.p + ".bak-notas.txt", "w").close()                 # no es una copia nuestra: no se toca
        self._wb(V3.encode()); cfg, out = self._load()
        baks = self._baks(); self.assertIn(self.p + ".bak-notas.txt", baks); baks.remove(self.p + ".bak-notas.txt")
        self.assertEqual(len(baks), L.BAK_KEEP + 1)                  # 1.3.41: las 3 mas nuevas + la mas antigua (pre-migracion)
        nueva = [b for b in baks if not b.endswith("-000000")]; self.assertEqual(len(nueva), 1)
        self.assertEqual(self._rb(nueva[0]), V3.encode())
        self.assertIn(f"{self.p}.bak-20260105-000000", baks); self.assertIn(f"{self.p}.bak-20260101-000000", baks)
        self.assertNotIn(f"{self.p}.bak-20260102-000000", baks)

    def test_h1_copia_solo_despues_de_verificar_el_temporal(self):
        self._wb(V3.encode())
        with mock.patch.object(L.yaml, "safe_load", side_effect=[yaml.safe_load(V3), yaml.safe_load(V3), {"x": 1}]):
            cfg, out = self._load()
        self.assertEqual(self._rb(), V3.encode()); self.assertEqual(self._baks(), []); self.assertEqual(self._tmps(), [])
        self.assertIn("no equivale", out)

    def test_h1_si_falla_os_replace_se_borra_la_copia(self):
        self._wb(V3.encode())
        with mock.patch("os.replace", side_effect=PermissionError("solo lectura")):
            cfg, out = self._load()
        self._off(cfg); self.assertEqual(self._rb(), V3.encode()); self.assertEqual(self._baks(), []); self.assertEqual(self._tmps(), [])
        self.assertIn("PermissionError", out)

    def test_h4_ctrl_c_no_deja_tmp_ni_copia(self):
        self._wb(V3.encode())
        with mock.patch("os.replace", side_effect=KeyboardInterrupt), mock.patch("builtins.print"):
            with self.assertRaises(KeyboardInterrupt):
                L.load_config(self.p, create=False)
        self.assertEqual(self._rb(), V3.encode()); self.assertEqual(self._tmps(), []); self.assertEqual(self._baks(), [])

    def test_h4_interrumpido_al_escribir_el_temporal(self):
        self._wb(V3.encode()); real = os.fsync; n = {"k": 0}
        def boom(fd):
            n["k"] += 1; raise KeyboardInterrupt
        with mock.patch("os.fsync", side_effect=boom), mock.patch("builtins.print"):
            with self.assertRaises(KeyboardInterrupt):
                L.load_config(self.p, create=False)
        self.assertEqual(n["k"], 1); self.assertEqual(self._rb(), V3.encode()); self.assertEqual(self._tmps(), []); self.assertEqual(self._baks(), [])

    def test_h3_fsync_del_temporal_antes_de_replace_y_de_la_carpeta(self):
        self._wb(V3.encode()); calls = []
        real_fsync, real_replace = os.fsync, os.replace
        def fs(fd):
            calls.append(("fsync", fd)); return real_fsync(fd)
        def rp(a, b):
            calls.append(("replace",)); return real_replace(a, b)
        with mock.patch("os.fsync", side_effect=fs), mock.patch("os.replace", side_effect=rp):
            self._load()
        kinds = [c[0] for c in calls]; i = kinds.index("replace")
        self.assertGreaterEqual(kinds[:i].count("fsync"), 2)          # temporal y copia, antes de replace
        if os.name == "posix":
            self.assertIn("fsync", kinds[i + 1:])                     # carpeta, despues

    def test_h5_copia_exclusiva_no_pisa_ni_sigue_enlaces(self):
        self._wb(V3.encode()); stamp = time.strftime("%Y%m%d-%H%M%S")
        ajeno = os.path.join(self.d, "ajeno.txt")
        with open(ajeno, "w") as f:
            f.write("no tocar")
        fixed = mock.Mock(); fixed.now.return_value.strftime.return_value = stamp
        if os.name == "posix":
            os.symlink(ajeno, f"{self.p}.bak-{stamp}")                # nombre ya ocupado por un enlace
        else:
            open(f"{self.p}.bak-{stamp}", "w").close()
        with mock.patch.object(L, "datetime", fixed):
            cfg, out = self._load()
        self.assertEqual(open(ajeno).read(), "no tocar")
        self.assertTrue(os.path.exists(f"{self.p}.bak-{stamp}-2")); self.assertEqual(self._rb(f"{self.p}.bak-{stamp}-2"), V3.encode())
        with self.assertRaises(FileExistsError):                       # y el modo es exclusivo
            open(f"{self.p}.bak-{stamp}-2", "xb")

    def test_h6_aviso_de_parametros_en_la_copia(self):
        self._wb(V3.encode()); cfg, out = self._load(); bak = self._baks()[0]
        self.assertIn("parametros de tracking.jaw_robust", out); self.assertIn(bak, out)
        self.assertIn("far_max_mult: 2.0", self._rb(bak).decode()); self.assertNotIn("far_max_mult", self._rb().decode())

    def test_defaults_sin_cambios(self):
        from endotrainer.sim3d.app3d import LIVE_JAW_DEFAULTS
        from endotrainer.sim3d.fisica_perf import FISICA_PERF_DEFAULT
        from endotrainer.tracking.vision_worker import vision_worker_on
        self.assertEqual(LIVE_JAW_DEFAULTS, {"jaw_robust": False, "jaw_scale_norm": False})
        self.assertEqual(FISICA_PERF_DEFAULT["normales_kernel"], "off"); self.assertFalse(vision_worker_on({}))
        t = yaml.safe_load(open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8"))["tracking"]
        self.assertTrue(t["depth"].get("enabled", True))

    def test_version(self):
        import json, endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.47")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.47")


if __name__ == "__main__":
    unittest.main()
