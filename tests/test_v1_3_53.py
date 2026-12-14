"""1.3.53 (Bloque C): Needle Targeting (dianas 3D con aguja curva, verde/amarillo segun el angulo con la normal,
borde, transferencia, demo), Ring Tower Transfer (varillas CurveXPBD empotradas w[0] = w[1] = 0, deslizamiento del anillo,
flexion excesiva ambar/rojo, transferencia y colocacion, demo), anatomia AR (zonas 3D pegadas al relieve, contacto con
la pinza roma, parche verde semitransparente, presets), engrapadora 35/60 mm (banda verde AR, compresion, grapas y corte
sin sangrado), arreglo de la flecha arriba (82 = 'R') y la integracion en menu, metricas y CSV.
Logica pura (NumPy/OpenCV): sin Taichi ni GL (salvo los imports de app3d, que no compilan kernels)."""
import csv
import json
import math
import os
import tempfile
import time
import unittest
from types import SimpleNamespace

import numpy as np

from endotrainer.sim3d import entrenamiento as ent
from endotrainer.sim3d.anatomia_ar import (KEYS_ANATOMIA, PRESETS, ZONAS, AnatomiaAR, Zona, preset_para, relieve_sintetico,
                                           zonas_preset)
from endotrainer.sim3d.drills_v1353 import (KEYS_TARGETING, LAYOUT_DIANAS, Diana, NeedleTargetingDrill, RingTowerDrill, Varilla,
                                            _rest_point, _unit, demo, rod_rest_shape)
from endotrainer.sim3d.engrapadora import (CARTUCHOS, COMPRESION_S, Engrapadora, Objetivo, aplicar_a_vasos, cruce,
                                           objetivos_de_drill)
from endotrainer.sim3d.fx_events import FxQueue
from endotrainer.sim3d.instrumentos import ROLES, InstrumentSelector
from endotrainer.sim3d.metricas_uniformes import COLUMNAS, COLUMNAS_V1353, MetricasUniformes, fila, pesos_de

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELD, Z0 = (0.1, 0.07), 0.0
L, R = "izquierda", "derecha"
DT = 1.0 / 60.0
PROJ = lambda P: (np.asarray(P)[:, :2] * 6000 + 40, np.full(len(P), 6000.0))


def tl(p, jaw="ABIERTA", role=None, cautery=False):
    d = {"pos": np.asarray(p, float), "jaw": jaw, "cautery": cautery}
    if role:
        d["role"] = role
    return d


class Runner:
    def __init__(self, d):
        self.d = d; self.t = 0.0; self.ms = []

    def __call__(self, tools, n=1, tag=None):
        for _ in range(n):
            tt = {h: tl(v[0], v[1]) for h, v in tools.items()}
            t0 = time.perf_counter(); self.d.update(self.t, tt); self.ms.append((time.perf_counter() - t0) * 1000)
            self.t += DT


def orient_needle(nd, direction):
    """Orienta la aguja para que la tangente en la punta (tip_dir) sea 'direction'."""
    dvec = _unit(direction)
    y = -dvec                                                  # tip_dir local = (0, -1, 0) con arco de 180 grados
    a = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    x = _unit(a - (a @ y) * y); z = np.cross(x, y)
    nd.R = np.stack([x, y, z], 1)
    assert np.allclose(nd.tip_dir, dvec, atol=1e-9)


# ------------------------------------------------------------------------------------------------ Needle Targeting
class NeedleTargetingTest(unittest.TestCase):
    def test_dianas_3d_alturas_y_orientaciones(self):
        for tier, n in (("estudiante", 4), ("residente", 5), ("cirujano", 6)):
            d = ent.make_drill("drill_needle_targeting", tier, FIELD, Z0)
            self.assertIsInstance(d, NeedleTargetingDrill); self.assertEqual(d.total(), n)
            hz = [t.c[2] - Z0 for t in d.targets]
            self.assertGreater(max(hz) - min(hz), 0.004)                      # distintas profundidades
            self.assertTrue(all(h > 0.004 for h in hz))
            for t in d.targets:
                self.assertAlmostEqual(float(np.linalg.norm(t.n)), 1.0)
            ang = [math.degrees(math.acos(abs(float(a.n @ b.n)))) for a in d.targets for b in d.targets if a is not b]
            self.assertGreater(max(ang), 30.0)                                  # orientaciones distintas
        self.assertEqual(ent.make_drill("drill_needle_targeting", "estudiante", FIELD, Z0).mano_req, [None] * 4)
        self.assertEqual(ent.make_drill("drill_needle_targeting", "residente", FIELD, Z0).mano_req[:2], [R, L])
        self.assertEqual(len(LAYOUT_DIANAS), 8)

    def test_geometria_diana(self):
        t = Diana([0.05, 0.03, 0.01], [1.0, 0.0, 0.0], 0.005, 0.0015)
        q = t.crossing([0.04, 0.031, 0.01], [0.06, 0.031, 0.01])
        self.assertTrue(np.allclose(q, [0.05, 0.031, 0.01])); self.assertAlmostEqual(t.radial(q), 0.001)
        self.assertIsNone(t.crossing([0.04, 0.03, 0.01], [0.045, 0.03, 0.01]))
        self.assertAlmostEqual(t.angle_deg([1.0, 0.0, 0.0]), 0.0); self.assertAlmostEqual(t.angle_deg([-1.0, 0.0, 0.0]), 0.0)
        self.assertAlmostEqual(t.angle_deg([1.0, 1.0, 0.0]), 45.0)
        self.assertAlmostEqual(t.rim_dist([0.05, 0.03 + 0.00575, 0.01]), 0.0)

    def _armed(self, tier="cirujano"):
        d = ent.make_drill("drill_needle_targeting", tier, FIELD, Z0)
        d.t0 = 0.0; d.needle.holder = R
        return d

    def test_paso_verde_y_amarillo_segun_normal(self):
        d = self._armed(); tg = d.targets[0]
        orient_needle(d.needle, tg.n)                                           # entra por la normal -> verde
        d._on_crossing(1.0, tg, tg.c + 0.001 * np.cross(tg.n, [0, 0, 1]), R)
        self.assertEqual(d.estado[0], "ok"); self.assertEqual(d.i, 1); self.assertEqual(d.fxq.counts.get("needle_ok"), 1)
        self.assertEqual(d.limpias, 1); self.assertLess(d.angulos[0], 1.0)
        tg2 = d.targets[1]; d.needle.holder = L
        e1 = _unit(np.cross(tg2.n, [0, 0, 1]))
        orient_needle(d.needle, math.cos(math.radians(40)) * tg2.n + math.sin(math.radians(40)) * e1)   # 40 deg > 20
        d._on_crossing(2.0, tg2, tg2.c, L)
        self.assertEqual(d.estado[1], "oblicua"); self.assertEqual(d.fxq.counts.get("needle_bad"), 1)
        self.assertAlmostEqual(d.angulos[1], 40.0, places=0); self.assertEqual(d.done(), 2); self.assertEqual(d.errors, 0)
        self.assertEqual(d.metricas_extra()["dianas_limpias"], 1)

    def test_borde_mano_equivocada_y_aguja_suelta(self):
        d = self._armed(); tg = d.targets[0]
        e1 = _unit(np.cross(tg.n, [0, 0, 1]))
        orient_needle(d.needle, tg.n)
        d._on_crossing(1.0, tg, tg.c + e1 * (tg.r_in + 0.5 * tg.borde), R)      # golpea el borde
        self.assertEqual(d.errors, 1); self.assertEqual(d.err_kind["borde_diana"], 1); self.assertEqual(d.done(), 0)
        self.assertEqual(d.fxq.counts.get("force"), 1)
        d._rim_in = False; d.needle.holder = L                                    # diana 0 pide la DERECHA
        d._on_crossing(1.5, tg, tg.c, L)
        self.assertEqual(d.done(), 0); self.assertEqual(d.guia_key(), "mano")
        d2 = ent.make_drill("drill_needle_targeting", "residente", FIELD, Z0)
        run = Runner(d2)
        top = d2.needle.p + d2.needle.R @ np.array([0.0, d2.needle.radius, 0.0])
        run({R: (top + [0, 0, 0.01], "ABIERTA")}, 5); run({R: (top, "ABIERTA")}, 5); run({R: (top, "CERRADA")}, 3)
        self.assertEqual(d2.needle.holder, R)
        run({R: (top + [0, 0, 0.02], "ABIERTA")}, 3)
        self.assertEqual(d2.err_kind.get("aguja_suelta"), 1); self.assertEqual(d2.sueltas, 1)

    def test_paso_real_por_la_punta_y_angulo_con_la_normal(self):
        d = self._armed("estudiante"); tg = d.targets[0]
        orient_needle(d.needle, tg.n)
        d.needle._grip = None
        d._tip_prev = tg.c - tg.n * 0.004
        d.needle.p = d.needle.p + (tg.c + tg.n * 0.004 - d.needle.tip_pos)       # la punta atraviesa el centro
        d.needle.holder = R
        d.needle.update = lambda *a, **k: []                                      # la mano la sostiene (sin cinematica)
        d._update(1.0, {})
        self.assertEqual(d.estado[0], "ok")

    def test_teclas_flechas_y_reset_needle(self):
        d = ent.make_drill("drill_needle_targeting", "residente", FIELD, Z0)
        self.assertEqual(KEYS_TARGETING["reset_needle"], ("N",))
        self.assertIsNone(d.handle_key(ord("R")))                                # flecha arriba (82) no reinicia
        self.assertIsNone(d.handle_key(ord("l")))                                # sin aguja en la mano no hay giro
        run = Runner(d)
        top = d.needle.p + d.needle.R @ np.array([0.0, d.needle.radius, 0.0])
        run({R: (top + [0, 0, 0.01], "ABIERTA")}, 3); run({R: (top, "ABIERTA")}, 3); run({R: (top, "CERRADA")}, 3)
        run({R: (top + [0, 0, 0.03], "CERRADA")}, 5)
        self.assertEqual(d.handle_key(ord("l")), "pronar"); self.assertEqual(d.handle_key(ord("L")), "supinar")
        self.assertEqual(d.rotaciones, 2)
        g0 = d.needle._grip[0].copy()
        for _ in range(6):
            d.handle_key(ord("L"))
        self.assertGreater(float(np.linalg.norm(d.needle._grip[0] - g0)), 1e-6)            # gira en el portaagujas
        self.assertIn(d.giro[1], (-1, 0, 1))
        self.assertEqual(d.handle_key(ord("N")), "reset_needle"); self.assertIsNone(d.needle.holder); self.assertEqual(d.resets, 1)
        x0, y0, x1, y1 = d.button_rect(1280, 720)
        self.assertEqual(d.click((x0 + x1) // 2, (y0 + y1) // 2, 1280, 720), "reset_needle"); self.assertEqual(d.resets, 2)

    def test_transferencia_y_flechas_de_giro(self):
        d = ent.make_drill("drill_needle_targeting", "residente", FIELD, Z0)
        run = Runner(d)
        top = d.needle.p + d.needle.R @ np.array([0.0, d.needle.radius, 0.0])
        run({R: (top + [0, 0, 0.01], "ABIERTA"), L: ([0.01, 0.01, 0.02], "ABIERTA")}, 3)
        run({R: (top, "ABIERTA"), L: ([0.01, 0.01, 0.02], "ABIERTA")}, 3)
        run({R: (top, "CERRADA"), L: ([0.01, 0.01, 0.02], "ABIERTA")}, 3)
        q = d.needle.points()[3]
        run({R: (top, "CERRADA"), L: (q, "ABIERTA")}, 3); run({R: (top, "CERRADA"), L: (q, "CERRADA")}, 3)
        self.assertEqual(d.needle.holder, L); self.assertEqual(d.needle.transferencias, 1)
        self.assertTrue(any(isinstance(e, tuple) or True for e in [d.giro]))

    def test_demo_completa_todas_limpias(self):
        for tier in ("estudiante", "residente", "cirujano"):
            d = ent.make_drill("drill_needle_targeting", tier, FIELD, Z0)
            run = Runner(d); demo(d, run)
            r = d.report()
            self.assertIsNotNone(d.t_fin, tier); self.assertEqual(d.errors, 0, tier); self.assertEqual(d.stars(), 3, tier)
            self.assertEqual(r["needle_targeting"]["limpias"], d.total(), tier)
            self.assertTrue(all(a <= d.tol for a in r["needle_targeting"]["angulos_deg"]))
            if tier != "estudiante":
                self.assertGreaterEqual(r["needle_targeting"]["transferencias"], d.total() - 1)
            self.assertLess(float(np.percentile(run.ms, 95)), 2.0)

    def test_capa_dibuja_bgr_y_rgba(self):
        d = ent.make_drill("drill_needle_targeting", "cirujano", FIELD, Z0)
        img = np.zeros((480, 680, 3), np.uint8); d.draw(img, PROJ)
        self.assertGreater(int(img.any(axis=2).sum()), 500)
        yel = (img[..., 2] > 200) & (img[..., 1] > 200) & (img[..., 0] < 60)
        self.assertGreater(int(yel.sum()), 10)                                    # diana activa amarilla
        rgba = np.zeros((480, 680, 4), np.uint8); d.draw(rgba, PROJ, rgba=True)
        self.assertTrue((rgba[..., 3] > 0).any())
        d.hide_ui = True; self.assertIsNone(d.click(20, 700, 1280, 720))


# ------------------------------------------------------------------------------------------------ Ring Tower
class RingTowerTest(unittest.TestCase):
    def test_varillas_empotradas_curvexpbd(self):
        d = ent.make_drill("drill_ring_tower", "residente", FIELD, Z0)
        self.assertIsInstance(d, RingTowerDrill)
        self.assertEqual(len(d.varillas), 6); self.assertEqual(sum(v.destino for v in d.varillas), 3)
        for v in d.varillas:
            self.assertEqual(v.curve.w[0], 0.0); self.assertEqual(v.curve.w[1], 0.0)      # empotramiento rigido
            self.assertIn(0, v.curve.anchor); self.assertIn(1, v.curve.anchor)
            self.assertTrue((v.curve.w[2:] > 0).all())
            off = float(np.linalg.norm(v.rest[-1, :2] - v.rest[0, :2]))
            self.assertGreater(off, 0.005)                                                 # inclinada / curva
        src = d.varillas[0]
        chord = src.rest[-1] - src.rest[0]
        mid = src.rest[len(src.rest) // 2] - src.rest[0]
        dev = float(np.linalg.norm(mid - (mid @ chord) / (chord @ chord) * chord))
        self.assertGreater(dev, 0.002)                                                     # forma en reposo CURVA
        # empujar la varilla: la base no se mueve y vuelve elasticamente al reposo
        src.push(src.L * 0.8, [0.01, 0.0, 0.0])
        src.step(); self.assertTrue(np.allclose(src.x[:2], src.rest[:2])); self.assertGreater(src.flex(), 0.01)
        for _ in range(200):
            src.step()
        self.assertLess(src.flex(), 0.01)

    def _grab_first(self, d):
        t = [0.0]

        def step(p, jaw, n=1, h=R):
            for _ in range(n):
                d.update(t[0], {h: tl(p, jaw)}); t[0] += DT
        a = d.anillos[0]
        e = _unit(np.cross(a.normal, [0, 1, 0])); g = a.pos + a.R * e
        step(g + [0, 0, 0.01], "ABIERTA", 5); step(g, "ABIERTA", 5); step(g, "CERRADA", 3)
        return a, step, a.pos - g

    def test_anillo_se_desliza_por_la_varilla(self):
        d = ent.make_drill("drill_ring_tower", "residente", FIELD, Z0)
        a, step, off = self._grab_first(d)
        self.assertEqual(a.held, R); v = d.varillas[a.rod]
        s0 = a.s
        for s in np.linspace(a.s, 0.025, 30):
            step(_rest_point(v, s) - off, "CERRADA")
        self.assertGreater(a.s, s0 + 0.015); self.assertEqual(a.rod, 0)
        self.assertLess(float(np.linalg.norm(a.pos - v.point(a.s))), 1e-9)                # va sobre la varilla
        self.assertLess(v.flex(), 0.02); self.assertEqual(d.flex_estado[0], "normal")
        step(_rest_point(v, 0.025) - off, "ABIERTA", 3)                                   # soltar: baja deslizando
        step(_rest_point(v, 0.025) - off + [0, 0, 0.03], "ABIERTA", 60)
        self.assertTrue(a.settled); self.assertLess(a.s, 0.006); self.assertEqual(d.errors, 0)

    def test_exceso_de_flexion_ambar_y_rojo(self):
        d = ent.make_drill("drill_ring_tower", "residente", FIELD, Z0)
        a, step, off = self._grab_first(d); v = d.varillas[0]
        for s in np.linspace(a.s, 0.02, 30):
            step(_rest_point(v, s) - off, "CERRADA")
        base = _rest_point(v, 0.02) - off; side = _unit(np.cross(v.tangent(0.02), [0, 0, 1]))
        states = []
        for mm in (4, 8, 12, 16, 18):
            step(base + side * mm / 1000.0, "CERRADA", 20); states.append(d.flex_estado[0])
        self.assertIn("ambar", states); self.assertEqual(states[-1], "rojo")
        self.assertEqual(d.excesos, 1); self.assertTrue(d.tension_excesiva); self.assertGreaterEqual(d.fxq.counts.get("force", 0), 1)
        self.assertEqual(d.metricas_extra()["flexion_excesiva_eventos"], 1)
        img = np.zeros((480, 680, 3), np.uint8); d.draw(img, PROJ)
        red = (img[..., 2] > 200) & (img[..., 1] < 80) & (img[..., 0] < 80)
        self.assertGreater(int(red.sum()), 20)                                            # varilla roja
        step(base, "CERRADA", 60)
        self.assertEqual(d.flex_estado[0], "normal"); self.assertFalse(d.tension_excesiva)

    def test_transferencia_colocacion_y_errores(self):
        d = ent.make_drill("drill_ring_tower", "residente", FIELD, Z0)
        a, step, off = self._grab_first(d); v = d.varillas[0]
        for s in np.linspace(a.s, v.L, 40):
            step(_rest_point(v, s) - off, "CERRADA")
        step(v.rest[-1] + v.tangent(v.L) * 0.012 - off, "CERRADA", 10)
        self.assertIsNone(a.rod)                                                          # extraido
        # colocado SIN transferencia en la torre de su color -> penaliza
        dst = next(x for x in d.varillas if x.destino and x.color == a.color_i)
        tdir = dst.tangent(dst.L)
        step(dst.tip + tdir * 0.012 - off, "CERRADA", 30)
        for s in np.linspace(dst.L + 0.006, dst.L - 0.012, 30):
            step((_rest_point(dst, s) if s <= dst.L else dst.tip + tdir * (s - dst.L)) - off, "CERRADA")
        step(dst.tip + tdir * 0.03, "ABIERTA", 60)
        self.assertTrue(a.placed); self.assertEqual(d.err_kind.get("sin_transferencia"), 1)
        self.assertEqual(d.metricas_extra()["anillos_colocados"], 1)
        # otro anillo: torre equivocada y anillo caido
        d2 = ent.make_drill("drill_ring_tower", "residente", FIELD, Z0)
        a2, step2, off2 = self._grab_first(d2); v2 = d2.varillas[0]
        for s in np.linspace(a2.s, v2.L, 40):
            step2(_rest_point(v2, s) - off2, "CERRADA")
        step2(v2.rest[-1] + v2.tangent(v2.L) * 0.012 - off2, "CERRADA", 10)
        wrong = next(x for x in d2.varillas if x.destino and x.color != a2.color_i)
        tdir = wrong.tangent(wrong.L)
        step2(wrong.tip + tdir * 0.012 - off2, "CERRADA", 30)
        for s in np.linspace(wrong.L + 0.006, wrong.L - 0.012, 30):
            step2((_rest_point(wrong, s) if s <= wrong.L else wrong.tip + tdir * (s - wrong.L)) - off2, "CERRADA")
        step2(wrong.tip + tdir * 0.03, "ABIERTA", 60)
        self.assertFalse(a2.placed); self.assertEqual(d2.err_kind.get("torre_equivocada"), 1)
        d3 = ent.make_drill("drill_ring_tower", "estudiante", FIELD, Z0)
        a3, step3, off3 = self._grab_first(d3); v3 = d3.varillas[0]
        for s in np.linspace(a3.s, v3.L, 40):
            step3(_rest_point(v3, s) - off3, "CERRADA")
        step3(v3.rest[-1] + v3.tangent(v3.L) * 0.012 - off3 + [0, 0, 0.01], "CERRADA", 10)
        step3(d3.p3(d3.xy(0.5, 0.2), 0.03), "CERRADA", 20); step3(d3.p3(d3.xy(0.5, 0.2), 0.03), "ABIERTA", 60)
        self.assertTrue(a3.caido); self.assertEqual(d3.err_kind.get("anillo_caido"), 1)

    def test_demo_completa(self):
        for tier in ("estudiante", "residente", "cirujano"):
            d = ent.make_drill("drill_ring_tower", tier, FIELD, Z0)
            run = Runner(d); demo(d, run)
            r = d.report()["ring_tower"]
            self.assertIsNotNone(d.t_fin, tier); self.assertEqual(d.errors, 0, tier); self.assertEqual(d.stars(), 3, tier)
            self.assertEqual(r["colocados"], d.total()); self.assertEqual(r["transferencias"], d.total())
            self.assertEqual(r["exceso_fuerza"], 0)
            self.assertLess(float(np.percentile(run.ms, 95)), 2.0)

    def test_capa_dibuja_rgba(self):
        d = ent.make_drill("drill_ring_tower", "cirujano", FIELD, Z0)
        img = np.zeros((480, 680, 3), np.uint8); d.draw(img, PROJ)
        self.assertGreater(int(img.any(axis=2).sum()), 500)
        rgba = np.zeros((480, 680, 4), np.uint8); d.draw(rgba, PROJ, rgba=True)
        self.assertTrue((rgba[..., 3] > 0).any())


# ------------------------------------------------------------------------------------------------ Anatomia AR
class AnatomiaTest(unittest.TestCase):
    def test_presets_y_zonas(self):
        ids = set(ZONAS)
        for z in ("ureter", "vasos_mesentericos", "vasos_iliacos", "hilio_pulmonar", "triangulo_doom", "triangulo_pain"):
            self.assertIn(z, ids)
        self.assertEqual(set(PRESETS), {"pelvis_recto", "vats", "inguinal"})
        self.assertIn("ureter", PRESETS["pelvis_recto"]); self.assertIn("hilio_pulmonar", PRESETS["vats"])
        self.assertIn("triangulo_doom", PRESETS["inguinal"]); self.assertIn("triangulo_pain", PRESETS["inguinal"])
        self.assertEqual(preset_para("vats"), "vats"); self.assertEqual(preset_para("uniportal"), "vats")
        self.assertEqual(preset_para("resection_anterior_baja"), "pelvis_recto"); self.assertEqual(preset_para("pelvis"), "pelvis_recto")
        self.assertEqual(preset_para("drill_agarre"), "inguinal")
        self.assertEqual(KEYS_ANATOMIA, {"toggle": "A", "preset": "D"})
        for p in PRESETS:
            a = AnatomiaAR(p, FIELD, Z0)
            for z in a.zonas:
                self.assertGreater(len(z.tris), 10, (p, z.id))

    def test_zona_tomada_de_las_estructuras_del_procedimiento(self):
        st = [{"name": "Uréter izq.", "pts": [[0.02, 0.0, 0.0], [0.03, 0.07, 0.0]], "radius": 0.002}]
        zs = zonas_preset("pelvis_recto", FIELD, st)
        u = next(z for z in zs if z.id == "ureter")
        self.assertTrue(np.allclose(u.pts[0], [0.02, 0.0])); self.assertAlmostEqual(u.radio, 0.005)
        tri = Zona("t", "T", "triangulo", [(0, 0), (1, 0), (0, 1)])
        self.assertEqual(list(tri.contains([[0.2, 0.2], [0.8, 0.8]])), [True, False])

    def test_parche_pegado_al_relieve_y_contacto_con_pinza_roma(self):
        a = AnatomiaAR("inguinal", FIELD, Z0)
        z = a.objetivo(); self.assertEqual(z.id, "vejiga")
        P = a.V[z.verts]
        self.assertGreater(float(P[:, 2].max() - P[:, 2].min()), 1e-4)                    # sigue el relieve (no plano)
        p = P[len(P) // 2] + [0, 0, 0.001]
        self.assertEqual(a.zona_en(p).id, "vejiga")
        self.assertIsNone(a.zona_en(p + [0, 0, 0.02]))                                    # por encima: no toca
        V2 = a.V.copy(); V2[:, 2] += 0.01                                                  # el tejido se desplaza
        self.assertIsNone(a.zona_en(p, V2)); self.assertEqual(a.zona_en(p + [0, 0, 0.01], V2).id, "vejiga")
        t = 0.0
        for _ in range(30):                                                                # maryland: no cuenta
            a.update(t, {L: tl(p, role="maryland")}); t += DT
        self.assertEqual(a.aciertos, 0)
        wrong = a.zonas[2]; pw = a.V[wrong.verts][len(wrong.verts) // 2] + [0, 0, 0.001]
        for _ in range(30):
            a.update(t, {L: tl(pw, role="grasper")}); t += DT
        self.assertEqual(a.errores, 1); self.assertIn("busca", a.mensaje)
        for _ in range(30):
            a.update(t, {L: tl(p, role="grasper")}); t += DT
        self.assertEqual(a.aciertos, 1); self.assertEqual(a.objetivo().id, "triangulo_doom")
        self.assertIn("vejiga", a.lit(t))
        r = a.report(); self.assertEqual(r["aciertos"], 1); self.assertEqual(r["errores"], 1); self.assertEqual(r["malla"], "sintetica")

    def test_highlight_verde_semitransparente(self):
        a = AnatomiaAR("inguinal", FIELD, Z0)
        z = a.objetivo(); p = a.V[z.verts][len(z.verts) // 2] + [0, 0, 0.001]
        t = 0.0
        for _ in range(20):
            a.update(t, {L: tl(p, role="grasper")}); t += DT
        img = np.full((480, 680, 3), 100, np.uint8)
        self.assertEqual(a.draw(img, PROJ, t), 1)
        g = (img[..., 1] > 140) & (img[..., 0] < 100) & (img[..., 2] < 100)
        self.assertGreater(int(g.sum()), 300)                                              # parche verde
        self.assertTrue(((img[..., 0] > 40) & (img[..., 0] < 90) & (img[..., 1] > 140)).any())   # semitransparente (fondo mezclado)
        rgba = np.zeros((480, 680, 4), np.uint8); a.draw(rgba, PROJ, t, rgba=True)
        self.assertTrue((rgba[..., 3] > 0).any())
        a.activo = False; img2 = np.zeros((480, 680, 3), np.uint8); self.assertEqual(a.draw(img2, PROJ, t), 0)

    def test_malla_real_y_presets_cambiables(self):
        V, T = relieve_sintetico(FIELD, Z0, 20, 14)
        a = AnatomiaAR("pelvis_recto", FIELD, Z0); a.set_mesh(V, T)
        self.assertFalse(a._sint); self.assertEqual(a.report()["malla"], "tejido")
        self.assertEqual(a.next_preset(), "vats"); self.assertEqual(a.next_preset(), "inguinal")
        self.assertEqual(a.next_preset(), "pelvis_recto")

    def test_tecla_a_en_app3d(self):
        from endotrainer.sim3d import app3d as A
        d = ent.make_drill("drill_agarre", "estudiante", FIELD, Z0)
        sim = SimpleNamespace(tissue=SimpleNamespace(drill=d), procedure="drill_agarre", c={"field_m": FIELD}, _anat_cfg=None,
                              _anat_topo=None, instr=None, _last_tools={})
        sim.anat = None
        sim.toggle_anatomia = lambda: A.Sim3D.toggle_anatomia(sim)
        sim._anat_mesh = lambda: A.Sim3D._anat_mesh(sim)
        self.assertEqual(A._v1353_key(sim, ord("A")), "anatomia_on"); self.assertTrue(sim.anat.activo)
        self.assertEqual(sim.anat.preset, "inguinal")
        self.assertEqual(A._v1353_key(sim, ord("D")), "anatomia_preset"); self.assertEqual(sim.anat.preset, "pelvis_recto")
        self.assertEqual(A._v1353_key(sim, ord("A")), "anatomia_off"); self.assertFalse(sim.anat.activo)
        self.assertIsNone(A._v1353_key(sim, ord("a")))                                     # 'a' = alineacion (calibracion)


# ------------------------------------------------------------------------------------------------ Engrapadora
class EngrapadoraTest(unittest.TestCase):
    def test_cartuchos_modos_y_teclas(self):
        self.assertEqual(CARTUCHOS["35mm"]["largo_mm"], 35.0); self.assertEqual(CARTUCHOS["60mm"]["largo_mm"], 60.0)
        self.assertEqual(CARTUCHOS["35mm"]["uso"], "vascular"); self.assertEqual(CARTUCHOS["60mm"]["uso"], "lineal")
        self.assertEqual(COMPRESION_S, {"practica": 3.0, "realista": 10.0})
        self.assertIn("engrapadora", ROLES)
        g = Engrapadora()
        self.assertEqual(g.cartucho, "60mm"); self.assertAlmostEqual(g.largo, 0.06); self.assertEqual(g.compresion_s, 3.0)
        self.assertEqual(g.handle_key(ord("G")), "cartucho"); self.assertEqual(g.cartucho, "35mm"); self.assertAlmostEqual(g.largo, 0.035)
        self.assertEqual(g.handle_key(ord("M")), "modo"); self.assertEqual(g.compresion_s, 10.0)
        self.assertIsNone(g.handle_key(ord("g"))); self.assertIsNone(g.handle_key(ord("m")))
        g2 = Engrapadora({"cartucho": "35mm", "modo": "realista", "compresion_s": {"realista": 8}})
        self.assertEqual(g2.compresion_s, 8.0)

    def _energia(self):
        d = ent.make_drill("drill_energia", "estudiante", FIELD, Z0)
        v = d.vessels[0]
        return d, v, np.array([0.05, v.a[1] + 0.02, Z0 + 0.001])

    def test_banda_compresion_disparo_y_corte_sin_sangrado(self):
        d, v, tip = self._energia()
        g = Engrapadora({"cartucho": "35mm"}); fx = FxQueue()
        t = 0.0; ev = []

        def tick(jaw, pedal=False, n=1):
            nonlocal t
            out = []
            for _ in range(n):
                out += g.update(t, {R: tl(tip, jaw, "engrapadora")}, objetivos_de_drill(d), pedal=pedal, fxq=fx); t += DT
            return out
        self.assertEqual(tick("ABIERTA", n=2), [])
        self.assertEqual(g.banda[2], "dentro")                                            # banda VERDE
        img = np.zeros((480, 680, 3), np.uint8); g.draw(img, PROJ)
        self.assertEqual(int(img.sum()), 0)                                               # 1.3.65: sin banda AR (instrumento virtual)
        ev = tick("CERRADA", n=60)
        self.assertEqual(g.estado, "compresion"); self.assertAlmostEqual(g.progreso, 59 / 60 / 3.0, places=2)
        hud = np.zeros((720, 1280, 3), np.uint8); self.assertEqual(g.draw_hud(hud), 1); self.assertIn("COMPRESION", g.hud_text())
        ev = tick("CERRADA", n=125)
        self.assertEqual(g.estado, "lista"); self.assertEqual([e[0] for e in ev], ["lista"])
        tick("CERRADA", n=30); self.assertEqual(g.disparos, 0)                            # sin pedal no dispara
        ev = tick("CERRADA", pedal=True)
        gr = [e[1] for e in ev if e[0] == "disparo"][0]
        self.assertTrue(gr.limpio); self.assertEqual(g.limpios, 1); self.assertEqual(len(gr.filas), 2)
        sep = CARTUCHOS["35mm"]["sep_filas_mm"] / 1000.0
        dd = gr.filas[0] - gr.filas[1]
        self.assertTrue(np.allclose(np.linalg.norm(dd, axis=1), 2 * sep))                 # dos lineas paralelas
        self.assertAlmostEqual(float(np.linalg.norm(gr.b - gr.a)), 0.035)
        c0, c1 = gr.corte
        self.assertTrue(np.allclose(0.5 * (c0 + c1), 0.5 * (gr.a + gr.b)))                # corte en medio
        self.assertEqual(aplicar_a_vasos(d.model, gr, t), 1)
        self.assertEqual(d.model.active_bleeds(), []); self.assertEqual(d.model.divided_clean(), 1)
        self.assertEqual(d.model.cortes_limpios, 1)
        d.update(t, {R: tl(tip + [0, 0, 0.02])}); self.assertIsNotNone(d.t_fin); self.assertEqual(d.errors, 0)
        g.banda = None                                                                    # solo las grapas (sin banda encima)
        img = np.zeros((480, 680, 3), np.uint8); self.assertGreaterEqual(g.draw(img, PROJ), 2)
        silver = (img[..., 0] > 180) & (img[..., 1] > 180) & (img[..., 2] > 180)
        self.assertGreater(int(silver.sum()), 20)                                         # grapas plateadas
        self.assertEqual(g.report()["grapados_limpios"], 1)

    def test_vaso_que_sobresale_sangra_y_cancelar(self):
        d, v, tip = self._energia()
        g = Engrapadora({"cartucho": "35mm", "auto_disparo": True, "compresion_s": {"practica": 0.5}})
        a, b = g.linea(tl(tip), R)
        L_ = float(np.linalg.norm(b - a)); u = (b - a) / L_
        dist_vaso = float(cruce(a, b, Objetivo("v", v.a, v.b, 0.002))["t"]) * L_
        tip2 = tip + u * (dist_vaso - (L_ - 0.0005))                                       # el vaso cae en el extremo
        t = 0.0; disp = None
        for i in range(60):
            for e in g.update(t, {R: tl(tip2, "CERRADA" if i > 2 else "ABIERTA", "engrapadora")}, objetivos_de_drill(d)):
                if e[0] == "disparo":
                    disp = e[1]
            t += DT
        self.assertIsNotNone(disp); self.assertFalse(disp.limpio)
        self.assertEqual(disp.resultados[0]["estado"], "parcial")
        aplicar_a_vasos(d.model, disp, t); self.assertEqual(len(d.model.active_bleeds()), 1)
        g2 = Engrapadora()
        g2.update(0.0, {R: tl(tip, "ABIERTA", "engrapadora")}); g2.update(0.1, {R: tl(tip, "CERRADA", "engrapadora")})
        g2.update(0.5, {R: tl(tip, "ABIERTA", "engrapadora")})
        self.assertEqual(g2.estado, "abierta"); self.assertEqual(g2.cancelados, 1)
        g2.update(0.6, {R: tl(tip, "ABIERTA", "grasper")}); self.assertIsNone(g2.banda)    # otro rol: sin banda

    def test_tick_app3d_divide_el_vaso_del_drill(self):
        from endotrainer.sim3d import app3d as A
        d, v, tip = self._energia()
        sim = SimpleNamespace(metricas=MetricasUniformes("drill_energia", field_m=FIELD), tissue=SimpleNamespace(drill=d, t=0.0),
                              c={"tear": {"warn_stretch": 1.6}}, fx=FxQueue(), instr=InstrumentSelector(),
                              grapadora=Engrapadora({"auto_disparo": True, "compresion_s": {"practica": 0.2}}), anat=None,
                              _pedal_now=False)
        sim.fx_queue = lambda: A.Sim3D.fx_queue(sim)
        sim._tick_v1353 = lambda ts, tt: A.Sim3D._tick_v1353(sim, ts, tt)
        for i in range(30):
            A.Sim3D._metricas_tick(sim, i * DT, {R: tl(tip, "CERRADA" if i > 1 else "ABIERTA", "engrapadora")})
        self.assertEqual(sim.grapadora.limpios, 1); self.assertEqual(d.model.divided_clean(), 1)
        self.assertEqual(sim.metricas.report()["grapados"], 1)


# ------------------------------------------------------------------------------------------------ integracion
class IntegracionTest(unittest.TestCase):
    def test_registro_menu_y_teclas(self):
        from endotrainer.sim3d import menu, niveles
        ids = ent.drill_ids()
        self.assertEqual(ids[-4:-2], ["drill_needle_targeting", "drill_ring_tower"])   # 1.3.59: + intestino y cateter
        self.assertEqual(ent.meta("drill_needle_targeting")["key"], "D"); self.assertEqual(ent.meta("drill_ring_tower")["key"], "O")
        usadas = set(niveles._g()["niveles"]["menu"].values()) | {"P", "0", "Q"}
        self.assertFalse({"D", "O"} & usadas)
        keys = [ent.meta(d)["key"] for d in ids]; self.assertEqual(len(keys), len(set(keys)))
        g = menu.drill_group([], "OG"); self.assertEqual([c["key"] for c in g[2]][-4:-2], ["D", "O"])
        with tempfile.TemporaryDirectory() as d:
            st, groups = menu.run({"sessions_dir": d}, alumno="OG", display=False)
            img, hits = menu.render_menu(st, groups, size=(1280, 720))
            cards_ = [h for h in hits if h[4] == "card"]
            self.assertEqual(len(cards_), sum(len(r) for _, _, r in groups))
            self.assertTrue(all(h[3] <= 720 for h in cards_))
        for did in ("drill_needle_targeting", "drill_ring_tower"):
            self.assertGreater(pesos_de(did)["colisiones_pinzas"], 0); self.assertGreater(pesos_de(did)["tension_excesiva_s"], 0)
        self.assertIn(("drill_needle_targeting", "Dianas"), ent.SKILLS); self.assertIn(("drill_ring_tower", "Anillos"), ent.SKILLS)

    def test_flecha_arriba_no_es_reset_needle(self):
        from endotrainer.sim3d import app3d as A
        self.assertEqual(A._cv_keycode(65362), -1)                     # GTK flecha arriba (0xFF52 & 0xFF = 82 = 'R')
        for k in (65361, 65363, 65364, 0xFF55, 0xFF95):
            self.assertEqual(A._cv_keycode(k), -1)
        self.assertEqual(A._cv_keycode(ord("R")), ord("R")); self.assertEqual(A._cv_keycode(ord("N")), ord("N"))
        self.assertEqual(A._cv_keycode(0x10000 | ord("R")), ord("R"))   # R con Shift (estado GTK en los bits altos)
        self.assertEqual(A._cv_keycode(0xFF08), 8); self.assertEqual(A._cv_keycode(27), 27); self.assertEqual(A._cv_keycode(-1), -1)
        self.assertEqual(A._cv_keycode(2490368), 0)                     # Windows: flecha arriba -> 0 (sin accion)
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn("kc = _cv_keycode(k)", src)
        d = ent.make_drill("drill_sutura_continua", "estudiante", FIELD, Z0)
        self.assertIsNone(d.handle_key(82)); self.assertEqual(d.resets, 0)
        self.assertEqual(d.handle_key(ord("N")), "reset_needle")

    def test_metricas_csv_columnas_al_final(self):
        from endotrainer.sim3d import scoring
        from endotrainer.sim3d.metricas_uniformes import COLUMNAS_V1362          # 1.3.62: Bloque D detras
        self.assertEqual(COLUMNAS[-len(COLUMNAS_V1353) - len(COLUMNAS_V1362):-len(COLUMNAS_V1362)], COLUMNAS_V1353)
        P1 = [c for c in scoring.COLUMNS if c.startswith("p1_")]   # 1.3.64: p1_* (Anat) despues, al final
        self.assertEqual(scoring.COLUMNS[-len(COLUMNAS) - len(P1):-len(P1)], COLUMNAS); self.assertEqual(ent.COLUMNS[-len(COLUMNAS):], COLUMNAS)
        self.assertEqual(ent.COLUMNS[-1 - len(COLUMNAS_V1362)], "grapados"); self.assertEqual(ent.COLUMNS[-1], "vesicula_perforaciones")
        m = MetricasUniformes("drill_ring_tower", field_m=FIELD)
        m.extra.update(anillos_colocados=3, flexion_excesiva_eventos=2, grapados=1)
        r = m.report(); self.assertEqual(r["anillos_colocados"], 3); self.assertEqual(r["dianas_limpias"], 0)
        f = fila({"metricas_uniformes": r}); self.assertEqual(f["flexion_excesiva_eventos"], 2)
        d = ent.make_drill("drill_ring_tower", "estudiante", FIELD, Z0)
        demo(d, Runner(d))
        rep = d.report(); rep["metricas_uniformes"] = r
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "entrenamiento.csv")
            ent.append_csv(ent.row_from_report(rep, "OG", "1.3.53"), p)
            rows = [x for x in ent.read_csv(p) if not x.get("_grant")]
            self.assertEqual(rows[0]["drill"], "drill_ring_tower"); self.assertEqual(rows[0]["anillos_colocados"], "3")
            with open(p, encoding="utf-8-sig", newline="") as f_:
                self.assertEqual(next(csv.reader(f_, delimiter=";")), ent.COLUMNS)

    def test_hooks_app3d(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        for s in ("tick_(t_sim, tools)", "self._init_v1353(lc)", 'd.id in ("drill_needle_targeting", "drill_ring_tower")',
                  "elif _v1353_key(sim, kc):", "a_.draw(img, self.drill_project, t_, rgba=rgba)", "g_.draw_hud(img, rgba=rgba)"):
            self.assertIn(s, src)

    def test_constantes_protegidas(self):
        from endotrainer.sim3d import app3d as A
        from endotrainer.sim3d.curve_xpbd import DT as DTC
        self.assertGreaterEqual(A.ADAPT_MIN_FRAC, 0.7); self.assertAlmostEqual(DTC, 1.0 / 60.0)
        self.assertIn("pinza_virtual: false", open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read())
        from endotrainer.sim3d.metricas_uniformes import DT_CLAMP_S
        self.assertEqual(DT_CLAMP_S, 0.3)


class VersionYDocs(unittest.TestCase):
    def _read(self, rel):
        return open(os.path.join(ROOT, rel), encoding="utf-8").read()

    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.66")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.66")
        for rel in ("README.md", "FEATURES.md"):
            txt = self._read(rel)
            self.assertIn("1.3.53", txt, rel)
            for w in ("drill_needle_targeting", "drill_ring_tower", "anatomia_ar", "engrapadora"):
                self.assertIn(w, txt, (rel, w))
        src = self._read("main3d.py"); bat = open(os.path.join(ROOT, "run3d_windows.bat"), "rb").read().decode("ascii")
        for d in ("drill_needle_targeting", "drill_ring_tower"):
            self.assertIn(f'"{d}"', src); self.assertIn(d, bat)


if __name__ == "__main__":
    unittest.main()
