"""1.3.55: (1) sin pinza virtual "fantasma" (mano congelada con Freeze y perdida por el seguimiento) y claves booleanas de
config.yaml tolerantes; (2) AperturaAuto: umbral de ABIERTA inalcanzable (pinza derecha de Oswaldo, 13 dic 2026: calibrada con
umbrales 0,196/0,365 pero con 2 cintas separadas solo 0,21-0,27 -> CERRADA 100 s, 0 agarres) -> umbral efectivo.
Logica pura salvo la clase de render/app (taichi + moderngl; un proceso a la vez)."""
import importlib.util
import json
import os
import unittest

import cv2
import numpy as np

from endotrainer.core.grasp import AperturaAuto, GraspMonitor, OPEN, CLOSED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_SIM = importlib.util.find_spec("taichi") is not None and importlib.util.find_spec("moderngl") is not None

# umbrales de calibracion_pinzas.json de Oswaldo (12 dic 2026, v1.3.49): mordazas {izquierda, derecha} = (cierre, apertura)
THR_DER = (0.1964, 0.3647)
THR_IZQ = (0.1499, 0.2784)
GRASP_CFG = {"close_threshold": 0.06, "open_threshold": 0.12, "calib_min_span": 0.02, "calib_close_frac": 0.35,
             "calib_open_frac": 0.65, "critical_distance": 20, "banner_s": 2.0}


def monitor(thr):
    g = GraspMonitor(dict(GRASP_CFG))
    g.thr.update({h: tuple(v) for h, v in thr.items()})
    return g


def sesion_derecha(seed=1, n=900):
    """Aperturas por frame como en la sesion de las 12:18: ~42 % de los frames con 2 cintas (p10 0,21 / p50 0,24 / p90 0,27) y el
    resto cinta fusionada (apertura 0 = cerrada). Devuelve [(apertura, dos_cintas)]."""
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        for _ in range(int(rng.integers(30, 70))):                       # tramo abierta (como la usa en los drills)
            out.append((float(np.clip(rng.normal(0.24, 0.025), 0.17, 0.29)), True))
        for _ in range(int(rng.integers(30, 70))):                       # tramo cerrada: una sola cinta
            out.append((0.0, False))
    return out[:n]


def reproducir(thr, serie, auto, t0=0.0):
    """Alimenta GraspMonitor (y AperturaAuto si auto) con la serie a 22 fps; devuelve (monitor, estados por frame)."""
    g = monitor({"derecha": thr}); estados = []
    for i, (o, dos) in enumerate(serie):
        if auto is not None:
            if dos:
                auto.add("derecha", o)
            eff = auto.efectivo("derecha", *g.thresholds("derecha"))
            if eff is None:
                g.open_eff.pop("derecha", None)
            else:
                g.open_eff["derecha"] = eff
        g.update({"derecha": o}, {"derecha": (0, 0)}, [], None, t0 + i / 22.0)
        estados.append(g.state.get("derecha"))
    return g, estados


class ConfigBooleana(unittest.TestCase):
    def test_cfg_bool_texto_y_valores(self):
        from endotrainer.sim3d.app3d import cfg_bool
        for v in ("false", "False", "no", "off", "0", " NO ", "", False, 0, None):
            self.assertFalse(cfg_bool(v, False), repr(v))
        for v in ("true", "yes", "si", "sí", "on", "1", True, 1):
            self.assertTrue(cfg_bool(v, False), repr(v))
        self.assertTrue(cfg_bool(None, True)); self.assertFalse(cfg_bool("raro", False))

    def test_defecto_false_en_clase_y_ejemplo(self):
        from endotrainer.sim3d import app3d as A
        self.assertFalse(A.Sim3D.pinza_virtual); self.assertFalse(A.Sim3D.pinza_virtual_ar)
        ex = open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read()
        self.assertIn("pinza_virtual: false", ex); self.assertIn("pinza_virtual_ar: false", ex)
        self.assertIn("apertura_auto", ex)

    def test_config_de_oswaldo_no_activa_la_pinza_virtual(self):
        """config.yaml de la LOQ (13 dic 2026): solo render.pinza_virtual_ar: false, sin pinza_virtual."""
        import yaml
        cfg = yaml.safe_load("render:\n  pinza_virtual_ar: false\n")
        from endotrainer.sim3d.app3d import cfg_bool
        self.assertFalse(cfg_bool(cfg["render"].get("pinza_virtual"), False)); self.assertFalse(cfg_bool(cfg["render"].get("pinza_virtual_ar"), False))


class AperturaAutoPura(unittest.TestCase):
    def test_sin_fallback_la_derecha_queda_cerrada_siempre(self):
        """Reproduce 1.3.54: con 2 cintas abiertas a 0,24 (< 0,365) la mano nunca pasa a ABIERTA."""
        g, est = reproducir(THR_DER, sesion_derecha(), None)
        self.assertNotIn(OPEN, est); self.assertEqual(g.grasps.get("derecha", 0), 0)
        self.assertGreater(g.closed_time["derecha"], 30.0)

    def test_con_apertura_auto_abre_y_agarra(self):
        auto = AperturaAuto()
        g, est = reproducir(THR_DER, sesion_derecha(), auto)
        self.assertIn(OPEN, est); self.assertIn(CLOSED, est)
        self.assertGreaterEqual(g.grasps.get("derecha", 0), 3)               # cierres reales tras abrir
        eff = auto.activo["derecha"]; lo, hi = THR_DER
        self.assertTrue(lo * 1.1 <= eff < hi, eff)
        self.assertEqual(g.thresholds("derecha"), THR_DER)                    # el calibrado no se toca (informe/JSON)
        self.assertEqual(g.thr["derecha"], THR_DER)
        # la mayor parte de los frames con 2 cintas ya leen ABIERTA (en 1.3.54 eran 0 %)
        serie = sesion_derecha(); dos = [e for e, (_, d) in zip(est, serie) if d]
        self.assertGreater(sum(1 for e in dos if e == OPEN) / len(dos), 0.8)

    def test_primeras_muestras_no_activan(self):
        a = AperturaAuto()
        for _ in range(a.min_muestras - 1):
            a.add("derecha", 0.24)
        self.assertIsNone(a.efectivo("derecha", *THR_DER))
        a.add("derecha", 0.24); self.assertIsNotNone(a.efectivo("derecha", *THR_DER))

    def test_mano_bien_calibrada_no_cambia(self):
        """Izquierda del mismo registro (p10 0,27 / p50 0,30 / p90 0,31 con umbral 0,278): intacta."""
        a = AperturaAuto(); rng = np.random.default_rng(3)
        for o in rng.normal(0.30, 0.02, 300):
            a.add("izquierda", float(o))
        self.assertIsNone(a.efectivo("izquierda", *THR_IZQ)); self.assertEqual(a.report()["efectivo_actual"], {})
        b = AperturaAuto()
        for o in rng.normal(0.36, 0.03, 300):                                 # derecha bien calibrada: abre mas que 0,365 a menudo
            b.add("derecha", float(o))
        self.assertIsNone(b.efectivo("derecha", *THR_DER))

    def test_se_deshace_solo_si_vuelve_a_abrir_mas(self):
        a = AperturaAuto()
        for _ in range(100):
            a.add("derecha", 0.24)
        self.assertIsNotNone(a.efectivo("derecha", *THR_DER))
        for _ in range(a.ventana):
            a.add("derecha", 0.40)                                            # ahora si alcanza el calibrado
        self.assertIsNone(a.efectivo("derecha", *THR_DER)); self.assertNotIn("derecha", a.activo)

    def test_nunca_sube_umbrales_ni_baja_el_de_cierre(self):
        a = AperturaAuto()
        for _ in range(100):
            a.add("derecha", 0.05)                                            # apertura < cierre: no es "abierta": nada
        self.assertIsNone(a.efectivo("derecha", *THR_DER))
        g = monitor({"derecha": THR_DER}); g.open_eff["derecha"] = 0.99       # un efectivo MAYOR que el calibrado se ignora
        self.assertEqual(g.thresholds_eff("derecha"), THR_DER)
        g.open_eff["derecha"] = 0.05                                          # menor que el cierre: se ignora
        self.assertEqual(g.thresholds_eff("derecha"), THR_DER)
        g.open_eff["derecha"] = 0.23; self.assertEqual(g.thresholds_eff("derecha"), (THR_DER[0], 0.23))

    def test_apagado_es_1_3_54(self):
        auto = AperturaAuto({"enabled": False})
        g, est = reproducir(THR_DER, sesion_derecha(), auto)
        self.assertNotIn(OPEN, est)
        self.assertFalse(AperturaAuto({"enabled": "false"}).enabled); self.assertTrue(AperturaAuto({"enabled": True}).enabled)

    def test_reset_limpia_open_eff_y_sin_efectivo_no_cambia_nada(self):
        g = monitor({"derecha": THR_DER}); g.open_eff["derecha"] = 0.23; g.reset(); self.assertEqual(g.open_eff, {})
        g2, est = reproducir(THR_IZQ, [(0.30, True)] * 20 + [(0.0, False)] * 20, None)
        self.assertEqual(est[0], OPEN); self.assertEqual(est[-1], CLOSED)


class DatosDeLaSesion(unittest.TestCase):
    """Contra los JSON reales (si el zip de diagnostico esta en la maquina; si no, se omite)."""
    DIR = "/workspace/diag_20261213/x"

    def test_diagnostico_derecha(self):
        f = os.path.join(self.DIR, "entreno3d_20261213_121809_938793.json")
        if not os.path.exists(f):
            self.skipTest("sin el zip de diagnostico")
        d = json.load(open(f, encoding="utf-8")); p = d["tracking"]["pinzas"]
        der = p["mordazas_diag"]["derecha"]; lo, hi = p["umbrales_calibrados"]["derecha"]
        self.assertEqual(p["tiempo_cerrada_s"]["derecha"] > 0.95 * d["duracion_s"], True)       # CERRADA todo el rato
        self.assertNotIn("derecha", p["agarres_por_mano"])
        self.assertEqual(der["dos_blobs_sobre_apertura_pct"], 0.0)                                 # ni un frame sobre el umbral
        self.assertLess(der["apertura_dos_blobs"]["p90"], 0.8 * hi)                                # AperturaAuto lo detecta
        self.assertGreater(der["apertura_dos_blobs"]["p50"], lo)


@unittest.skipUnless(HAVE_SIM, "requiere taichi + moderngl")
class SinPinzaFantasma(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d as A
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS as DM
        cls.A = A
        cls.sim = sim = A.Sim3D(320, 180, "test", "cpu", verbose=False, procedure="drill_agarre")
        sim.mouse["enabled"] = False
        sim.setup_tracking({k: dict(v) for k, v in DM.items()}, {}, None)
        cls.R, cls.t = sim.scope.pose(); cls.seen = []
        sim.pose = lambda raw: (setattr(sim, "pose_ar", cls.ar) or (cls.R, np.ravel(cls.t)))
        orig = sim.renderer.render
        sim.renderer.render = lambda raw, K, R_, t_, ts, tools, op: (cls.seen.append([dict(x) for x in tools]) or orig(raw, K, R_, t_, ts, tools, op))
        cls._orig = orig; cls.ar = True; cls.clock = 70.0

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def run_frames(self, n, markers=True):
        for _ in range(n):
            raw = self.A.synthetic_box_frame(self.sim, self.R, self.t, 320, 180)
            if markers:
                cv2.line(raw, (319, 60), (200, 100), (20, 20, 20), 8)
                for sg in (-1, 1):
                    cv2.circle(raw, (200, 100 + sg * 9), 6, (0, 255, 0), -1)
            self.sim.frame(raw, type(self).clock); type(self).clock += 1 / 30
        return self.seen[-1]

    def test_a_ninguna_pinza_dibujada_con_freeze_y_mano_perdida(self):
        sim = self.sim
        self.assertFalse(sim.pinza_virtual); self.assertFalse(sim.pinza_virtual_ar)
        for ar in (True, False):                                   # AR y laparoscopio virtual (v)
            type(self).ar = ar
            tools = self.run_frames(4)
            self.assertTrue(tools and all(x.get("novis") for x in tools), f"vista, ar={ar}")
            sim.instr.frozen.clear()
            for h in ("derecha", "izquierda"):
                sim.instr.toggle_freeze(h, sim._last_tools)
            self.assertTrue(sim.instr.frozen)
            tools = self.run_frames(3)
            self.assertTrue(tools and all(x.get("novis") for x in tools), f"vista+congelada, ar={ar}")
            tools = self.run_frames(14, markers=False)             # el seguimiento pierde la mano (hold_frames agotado)
            self.assertTrue(tools, "la mano congelada sigue siendo el punto de interaccion")
            self.assertTrue(all(x.get("novis") for x in tools), f"FANTASMA dibujado con la mano congelada perdida, ar={ar}")
            self.assertTrue(all(x.get("occ") is None for x in tools))   # ...y sin oclusor (no hay pinza real)
            self.assertTrue(all("pos" in x for x in tools))
            sim.instr.frozen.clear()
        self.assertEqual(sim.pinza_virtual_frames, {})                 # informe: ni un frame con pinza virtual dibujada
        self.assertEqual(sim.pinza_virtual_frames, dict(getattr(sim, "pinza_virtual_frames")))

    def test_b_el_cursor_del_raton_si_se_dibuja_y_se_cuenta(self):
        sim = self.sim; type(self).ar = True
        sim.mouse["enabled"] = True; sim.mouse["px"] = (160, 100)
        try:
            tools = self.run_frames(2, markers=False)
            self.assertTrue(tools and all(x.get("novis") for x in tools))          # 1.3.56: el cursor del raton ya no es una pinza
            self.assertEqual(sim.pinza_virtual_frames, {})
        finally:
            sim.mouse["enabled"] = False; sim.mouse["px"] = None; sim.pinza_virtual_frames.clear()

    def test_c_pinza_virtual_true_explicito_sigue_dibujando_en_virtual(self):
        sim = self.sim; type(self).ar = False
        sim.pinza_virtual = True
        try:
            tools = self.run_frames(4)
            self.assertTrue(tools and all(x.get("novis") for x in tools))          # 1.3.56: eliminada aunque se active
        finally:
            sim.pinza_virtual = False; sim.pinza_virtual_frames.clear()

    def test_d_informe_incluye_los_nuevos_campos(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        for k in ('"pinza_virtual_frames_dibujadas"', '"apertura_auto"', "_apertura_auto_tick"):
            self.assertIn(k, src)

    def test_e_config_texto_false_no_enciende(self):
        s2 = self.A.Sim3D(160, 90, "test", "cpu", verbose=False, procedure="hemicolectomia_izq",
                          local_cfg={"render": {"pinza_virtual": "false", "pinza_virtual_ar": "no"}, "tracking": {"apertura_auto": {"enabled": False}}})
        try:
            self.assertFalse(s2.pinza_virtual); self.assertFalse(s2.pinza_virtual_ar); self.assertFalse(s2.apertura_auto.enabled)
        finally:
            s2.renderer.release()


class VersionYDocs(unittest.TestCase):
    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.56")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.56")
        for rel in ("README.md", "FEATURES.md"):
            txt = open(os.path.join(ROOT, rel), encoding="utf-8").read()
            self.assertIn("1.3.55", txt, rel); self.assertIn("apertura_auto", txt, rel)
        self.assertIn("1.3.55", open(os.path.join(ROOT, "docs", "GUIA_PRIMER_USO.md"), encoding="utf-8").read())


if __name__ == "__main__":
    unittest.main()
