"""v1.3.39: aviso de vision_lock por paso, informes_fallidos, save_report seguro en r/j/pendientes, descartados_reset_pendiente
en el informe (Sec 1-4) y migracion a config_version 4 con vision_worker y persistida en disco con copia (Phys 5-6)."""
import glob
import importlib.util
import os
import re
import shutil
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_SIM = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))

V3 = """# mi configuracion
config_version: 3      # 3 = oclusion
camera:
  index: 1              # mi camara USB
tracking:
  enabled: true         # tecla 't'
  # hilo de vision
  vision_worker: on
  min_area: 80
  jaw_scale_norm: true # lo active yo
  jaw_robust: {far_max_mult: 2.0}
  depth:
    enabled: true
grasp:
  close_threshold: 0.4
"""


class TestMigracionMemoria(unittest.TestCase):
    def test_vision_worker_en_configs_menores_a_4(self):
        from endotrainer.localcfg import migrate
        for v in ("on", True, "ON", "true"):
            cfg, notes = migrate({"config_version": 3, "tracking": {"vision_worker": v}})
            self.assertIs(cfg["tracking"]["vision_worker"], False); self.assertEqual(len(notes), 1)
            self.assertIn("vision_worker", notes[0])
        cfg, notes = migrate({"config_version": 3, "tracking": {"vision_worker": "off"}})
        self.assertEqual((cfg["tracking"]["vision_worker"], notes), ("off", []))
        c = {"config_version": 4, "tracking": {"vision_worker": "on"}}
        self.assertEqual(migrate(c), (c, []))                      # v4: eleccion del usuario
        cfg, notes = migrate({"tracking": {"vision_worker": "on"}})  # sin version
        self.assertIs(cfg["tracking"]["vision_worker"], False)

    def test_cadenas_off_no_cuentan_como_encendido(self):
        from endotrainer.localcfg import migrate
        c = {"config_version": 3, "tracking": {"jaw_robust": "false", "jaw_scale_norm": "off"}}
        self.assertEqual(migrate(c)[1], [])


class TestMigracionDisco(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.addCleanup(shutil.rmtree, self.d, True)
        self.p = os.path.join(self.d, "config.yaml")

    def _w(self, text, newline=None):
        with open(self.p, "w", encoding="utf-8", newline=newline) as f:
            f.write(text)

    def _r(self):
        with open(self.p, encoding="utf-8", newline="") as f:
            return f.read()

    def _baks(self):
        return sorted(glob.glob(self.p + ".bak-*"))

    def _load(self):
        from endotrainer.localcfg import load_config
        with mock.patch("builtins.print") as pr:
            cfg = load_config(self.p, create=False, verbose=True)
        return cfg, "\n".join(" ".join(map(str, c.args)) for c in pr.call_args_list)

    def test_v3_se_reescribe_con_copia_y_conserva_comentarios(self):
        self._w(V3)
        cfg, out = self._load()
        t = cfg["tracking"]
        self.assertEqual((t["vision_worker"], t["jaw_robust"], t["jaw_scale_norm"]), (False, False, False))   # en memoria
        new = self._r(); disk = yaml.safe_load(new)
        self.assertEqual(disk["config_version"], 4)
        self.assertEqual((disk["tracking"]["vision_worker"], disk["tracking"]["jaw_robust"], disk["tracking"]["jaw_scale_norm"]), (False, False, False))
        # solo cambian las 4 lineas esperadas; comentarios, orden y el resto intactos
        a, b = V3.splitlines(), new.splitlines(); self.assertEqual(len(a), len(b))
        cambiadas = [(x, y) for x, y in zip(a, b) if x != y]; self.assertEqual(len(cambiadas), 4)
        for needle in ("# mi configuracion", "# mi camara USB", "# tecla 't'", "# hilo de vision", "# 3 = oclusion", "# lo active yo"):
            self.assertIn(needle, new)
        self.assertIn("close_threshold: 0.4", new); self.assertEqual(disk["tracking"]["depth"], {"enabled": True})   # profundidad ON
        baks = self._baks(); self.assertEqual(len(baks), 1)
        self.assertRegex(os.path.basename(baks[0]), r"^config\.yaml\.bak-\d{8}-\d{6}$")
        self.assertEqual(open(baks[0], encoding="utf-8", newline="").read(), V3)        # la copia es el original
        self.assertIn("actualizado a config_version 4", out); self.assertIn(baks[0], out)
        self.assertEqual(glob.glob(os.path.join(self.d, ".config-*")), [])             # sin temporales

    def test_idempotente_y_subir_la_version_a_mano_ya_no_enciende(self):
        self._w(V3); self._load(); n = len(self._baks()); txt = self._r()
        cfg, out = self._load()
        self.assertEqual(self._r(), txt); self.assertEqual(len(self._baks()), n); self.assertNotIn("config_version", out)
        self.assertFalse(cfg["tracking"]["jaw_robust"])
        # el que "solo sube config_version" sobre el archivo viejo: ya estaba reescrito, nada se enciende
        self._w(V3.replace("config_version: 3", "config_version: 4"))        # v4 con las claves del usuario: se respeta
        cfg, out = self._load()
        self.assertTrue(cfg["tracking"]["jaw_scale_norm"]); self.assertEqual(self._baks()[-1:] and len(self._baks()), n)

    def test_v3_sin_claves_encendidas_solo_sube_la_version(self):
        t = "config_version: 3\ntracking:\n  jaw_robust: false  # no\n  vision_worker: off\ncamera: {index: 0}\n"
        self._w(t); cfg, out = self._load()
        self.assertEqual(self._r(), t.replace("config_version: 3", "config_version: 4")); self.assertEqual(len(self._baks()), 1)
        self.assertNotIn("AVISO", out)

    def test_estilo_flow_no_se_edita_y_avisa_con_clave_y_archivo(self):
        t = "config_version: 3\ntracking: {jaw_robust: true, vision_worker: on}\n"
        self._w(t); cfg, out = self._load()
        self.assertEqual(self._r(), t); self.assertEqual(self._baks(), [])             # intacto y sin copia
        self.assertFalse(cfg["tracking"]["jaw_robust"]); self.assertIs(cfg["tracking"]["vision_worker"], False)
        self.assertIn("AVISO", out); self.assertIn(self.p, out)
        self.assertIn("tracking.jaw_robust", out); self.assertIn("tracking.vision_worker", out)
        self.assertIn("se encenderian", out)

    def test_clave_repetida_o_multilinea_no_se_edita(self):
        for t in ("config_version: 3\ntracking:\n  jaw_robust: true\n  jaw_robust: true\n",
                  "config_version: 3\ntracking:\n  jaw_robust:\n    far_max_mult: 2.0\n"):
            self._w(t); cfg, out = self._load()
            self.assertEqual(self._r(), t); self.assertIn("AVISO", out)

    def test_esquema_viejo_solo_avisa(self):
        t = "config_version: 2\ntracking:\n  jaw_robust: true\n  depth: {enabled: false}\n"
        self._w(t); cfg, out = self._load()
        self.assertEqual(self._r(), t); self.assertEqual(self._baks(), []); self.assertIn("AVISO", out)
        self.assertFalse(cfg["tracking"]["jaw_robust"]); self.assertNotIn("enabled", cfg["tracking"]["depth"])   # depth: v2 -> ON

    def test_v4_y_sin_version_no_se_tocan(self):
        for t in ("config_version: 4\ntracking:\n  jaw_robust: true\n", "camera: {index: 2}\n"):
            self._w(t); self._load(); self.assertEqual(self._r(), t); self.assertEqual(self._baks(), [])

    def test_fallo_al_escribir_deja_el_original_y_avisa(self):
        self._w(V3)
        with mock.patch("os.replace", side_effect=PermissionError("solo lectura")):
            cfg, out = self._load()
        self.assertEqual(self._r(), V3); self.assertFalse(cfg["tracking"]["jaw_robust"]); self.assertIs(cfg["tracking"]["vision_worker"], False)
        self.assertIn("AVISO", out); self.assertIn("PermissionError", out)
        self.assertEqual(glob.glob(os.path.join(self.d, ".config-*")), [])

    def test_saltos_de_linea_crlf_se_conservan(self):
        self._w(V3.replace("\n", "\r\n"), newline="")
        self._load(); new = self._r()
        self.assertEqual(new.count("\r\n"), V3.count("\n")); self.assertNotIn("\n\n", new.replace("\r\n", ""))
        self.assertEqual(yaml.safe_load(new)["config_version"], 4)

    def test_sin_config_version_en_v3_inexistente_y_plantilla_actual_intacta(self):
        shutil.copy(os.path.join(ROOT, "config.yaml.example"), self.p); txt = self._r()
        self._load(); self.assertEqual(self._r(), txt); self.assertEqual(self._baks(), [])


class TestAvisoYReportes(unittest.TestCase):
    def _ns(self, **kw):
        from endotrainer.sim3d import app3d
        base = dict(vision_lock=threading.RLock(), lock_skips={}, _notice=None, _reset_pendiente=False, _reporte_pendiente=False)
        base.update(kw); s = types.SimpleNamespace(**base)
        s.try_vision_lock = types.MethodType(app3d.Sim3D.try_vision_lock, s)
        return s

    def _ocupar(self, sim):
        go, done = threading.Event(), threading.Event()
        def hold():
            with sim.vision_lock:
                go.set(); done.wait(10)
        th = threading.Thread(target=hold, daemon=True); th.start(); go.wait(2)
        self.addCleanup(lambda: (done.set(), th.join(2)))

    def test_limite_de_aviso_por_paso(self):
        from endotrainer.sim3d import app3d
        sim = self._ns(); self._ocupar(sim)
        with mock.patch.object(app3d, "VISION_LOCK_TIMEOUT_S", 0.0), mock.patch("builtins.print") as pr:
            for _ in range(3):
                sim.try_vision_lock("HUD")
            self.assertEqual(pr.call_count, 1)
            sim.try_vision_lock("tecla x")                          # otro paso, mismo segundo: SI se imprime
            self.assertEqual(pr.call_count, 2); self.assertIn("tecla x", str(pr.call_args))
            sim.try_vision_lock("tecla x"); sim.try_vision_lock("HUD"); self.assertEqual(pr.call_count, 2)
            sim._lock_print_t["HUD"] -= 1.5                         # solo HUD cumple el segundo
            sim.try_vision_lock("HUD"); sim.try_vision_lock("tecla x"); self.assertEqual(pr.call_count, 3)
        self.assertEqual(sim.lock_skips, {"HUD": 5, "tecla x": 3})

    def test_key_report_y_pendientes_no_terminan_la_sesion(self):
        from endotrainer.sim3d import app3d
        sim = self._ns()
        with mock.patch.object(app3d, "save_report", side_effect=OSError("disco lleno")), mock.patch("builtins.print") as pr:
            self.assertIsNone(app3d._key_report(sim))               # no propaga
            self.assertEqual(sim.informes_fallidos, 1)
            sim._reporte_pendiente = True
            self.assertFalse(app3d._apply_pending_keys(sim))        # tampoco el pendiente
            self.assertEqual(sim.informes_fallidos, 2); self.assertFalse(sim._reporte_pendiente)
        self.assertTrue(any("disco lleno" in str(c) for c in pr.call_args_list))
        self.assertTrue(sim.vision_lock.acquire(blocking=False)); sim.vision_lock.release()    # lock liberado
        with mock.patch.object(app3d, "save_report", return_value={"ok": 1}) as sr:
            self.assertEqual(app3d._key_report(sim), {"ok": 1}); sr.assert_called_once_with(sim)
        self.assertEqual(sim.informes_fallidos, 2)

    def test_pendiente_con_reset_el_informe_fallido_no_impide_el_reinicio(self):
        from endotrainer.sim3d import app3d
        sim = self._ns(_reset_pendiente=True, _reporte_pendiente=True)
        order = []
        with mock.patch.object(app3d, "save_report", side_effect=OSError("x")), \
                mock.patch.object(app3d, "_reset_locked", side_effect=lambda s: order.append("reset")), mock.patch("builtins.print"):
            self.assertTrue(app3d._apply_pending_keys(sim))
        self.assertEqual(order, ["reset"]); self.assertEqual(sim.informes_fallidos, 1)


@unittest.skipUnless(HAVE_SIM, "requiere taichi + moderngl")
class TestInformeSim(unittest.TestCase):
    def _sim(self):
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", verbose=False); sim.mode = "virtual"
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {"smoothing": 0.0, "hold_frames": 0}, None)
        self.addCleanup(sim.close); return sim

    def test_informes_fallidos_en_el_informe_y_sobrevive_al_reinicio(self):
        from endotrainer.sim3d import app3d
        sim = self._sim(); self.assertEqual(sim.report()["informes_fallidos"], 0)
        sim.tissue.t = 20.0
        with mock.patch.object(app3d, "save_report", side_effect=OSError("disco lleno")), mock.patch("builtins.print"):
            self.assertTrue(app3d._key_reset(sim))
        self.assertIsNone(sim.t_start)                              # el reinicio se aplico
        self.assertEqual(sim.informes_fallidos, 1); self.assertEqual(sim.report()["informes_fallidos"], 1)   # no se borra con r

    def test_descartados_reset_pendiente_junto_a_descartados_epoca(self):
        sim = self._sim()
        sim.vision_worker = mock.Mock(); sim.vision_worker.info.return_value = {"hilo": True}
        sim.vision_reset_pend_drops = 3; sim.vision_epoch_drops = 1; sim.vision_epoch_drops_main = 1
        w = sim.report()["tracking"]["vision_worker"]
        self.assertEqual((w["descartados_epoca"], w["descartados_reset_pendiente"]), (2, 3))


class TestVersion(unittest.TestCase):
    def test_version(self):
        import json, endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.40")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.40")


if __name__ == "__main__":
    unittest.main()
