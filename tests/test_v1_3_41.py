"""v1.3.41: notas de EndoSec sobre la migracion en disco de 1.3.40 (localcfg.persist_v4)."""
import glob
import os
import shutil
import tempfile
import unittest
from unittest import mock

import yaml

from endotrainer import localcfg as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V3 = """# mi configuracion
config_version: 3
tracking:
  vision_worker: on
  jaw_robust: true   # yo
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.d, True)
        self.p = os.path.join(self.d, "config.yaml")

    def _w(self, text):
        with open(self.p, "wb") as f:
            f.write(text.encode())

    def _r(self, p=None):
        with open(p or self.p, "rb") as f:
            return f.read().decode()

    def _baks(self):
        return sorted(glob.glob(self.p + ".bak-*"))

    def _tmps(self):
        return glob.glob(os.path.join(self.d, ".config-*"))


class TestArranquesSimultaneos(Base):
    def test_persist_con_raw_v3_pero_disco_ya_en_4_no_copia(self):
        self._w(V3); raw = yaml.safe_load(V3)
        with mock.patch("builtins.print"):
            L.load_config(self.p, create=False)                    # el "otro" arranque migra
        migrado = self._r(); baks = self._baks(); self.assertEqual(len(baks), 1)
        for _ in range(5):                                           # 5 arranques que leyeron v3 antes de la migracion
            self.assertEqual(L.persist_v4(self.p, raw), (True, L.ALREADY, None))
        self.assertEqual(self._r(), migrado); self.assertEqual(self._baks(), baks)   # la copia v3 sigue, sin copias nuevas
        self.assertEqual(self._r(baks[0]), V3); self.assertEqual(self._tmps(), [])

    def test_load_config_ve_el_disco_migrado_entre_lectura_y_reescritura(self):
        self._w(V3); real = L._read_config_bytes; n = {"k": 0}
        migrado = V3.replace("config_version: 3", "config_version: 4").replace("vision_worker: on", "vision_worker: off").replace("jaw_robust: true", "jaw_robust: false")
        def lectura(path):
            r = real(path); n["k"] += 1
            if n["k"] == 1:                                          # tras la 1a lectura otro proceso termina la migracion
                with open(self.p, "wb") as f:
                    f.write(migrado.encode())
            return r
        with mock.patch.object(L, "_read_config_bytes", side_effect=lectura), mock.patch("builtins.print") as pr:
            cfg = L.load_config(self.p, create=False)
        out = " ".join(str(c) for c in pr.call_args_list)
        self.assertEqual(self._r(), migrado); self.assertEqual(self._baks(), [])   # no copia un archivo ya migrado
        self.assertEqual(cfg["config_version"], 4); self.assertFalse(cfg["tracking"]["jaw_robust"])
        self.assertIn("lo migro otro arranque", out); self.assertNotIn("AVISO", out)

    def test_disco_cambiado_a_otra_version_no_se_reescribe(self):
        self._w(V3); raw = yaml.safe_load(V3); self._w(V3.replace("config_version: 3", "config_version: 2"))
        ok, why, bak = L.persist_v4(self.p, raw)
        self.assertFalse(ok); self.assertIn("config_version 2", why); self.assertEqual(self._baks(), [])


class TestRotacion(Base):
    def test_nunca_borra_la_copia_mas_antigua(self):
        names = [f"{self.p}.bak-2026010{i}-000000" for i in range(1, 8)]
        for i, n in enumerate(names):
            with open(n, "wb") as f:
                f.write(b"copia %d\n" % i)
        self._w(V3)
        with mock.patch("builtins.print"):
            L.load_config(self.p, create=False)
        baks = self._baks()
        self.assertIn(names[0], baks)                                # la mas antigua (pre-migracion)
        nueva = [b for b in baks if b not in names]; self.assertEqual(len(nueva), 1)
        self.assertEqual(set(baks), {names[0], names[-1], names[-2], nueva[0]})   # + las 3 mas nuevas
        self.assertEqual(len(baks), L.BAK_KEEP + 1)

    def test_con_pocas_copias_no_se_borra_nada(self):
        a = f"{self.p}.bak-20260101-000000"
        with open(a, "wb") as f:
            f.write(b"x\n")
        self._w(V3)
        with mock.patch("builtins.print"):
            L.load_config(self.p, create=False)
        self.assertEqual(len(self._baks()), 2); self.assertIn(a, self._baks())


class TestCtrlCTrasReplace(Base):
    def test_ctrl_c_justo_despues_del_replace_conserva_la_copia(self):
        self._w(V3); real = os.replace
        def replace_y_ctrl_c(a, b):
            real(a, b); raise KeyboardInterrupt
        with mock.patch("os.replace", side_effect=replace_y_ctrl_c), mock.patch("builtins.print"):
            with self.assertRaises(KeyboardInterrupt):
                L.load_config(self.p, create=False)
        self.assertEqual(yaml.safe_load(self._r())["config_version"], 4)          # el replace ocurrio
        baks = self._baks(); self.assertEqual(len(baks), 1); self.assertEqual(self._r(baks[0]), V3)   # y la copia sigue
        self.assertEqual(self._tmps(), [])

    def test_replaced_en_sentencia_propia(self):
        import inspect
        src = inspect.getsource(L.persist_v4)
        self.assertRegex(src, r"\n[ ]+os\.replace\(tmp, path\)\n[ ]+replaced = True")

    def test_docstring_read_config_bytes(self):
        self.assertIn("bytes_originales", L._read_config_bytes.__doc__)
        self.assertEqual(len(L._read_config_bytes(os.path.join(ROOT, "config.yaml.example"))), 4)


class TestVersionYDefaults(unittest.TestCase):
    def test_version_y_defaults(self):
        import json, endotrainer
        from endotrainer.sim3d.app3d import LIVE_JAW_DEFAULTS
        from endotrainer.sim3d.fisica_perf import FISICA_PERF_DEFAULT
        from endotrainer.tracking.vision_worker import vision_worker_on
        self.assertEqual(endotrainer.__version__, "1.3.41")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.41")
        self.assertEqual(LIVE_JAW_DEFAULTS, {"jaw_robust": False, "jaw_scale_norm": False})
        self.assertEqual(FISICA_PERF_DEFAULT["normales_kernel"], "off"); self.assertFalse(vision_worker_on({}))


if __name__ == "__main__":
    unittest.main()
