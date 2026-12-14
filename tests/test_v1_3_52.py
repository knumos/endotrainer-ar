"""1.3.52 (Bloque B): motor de sutura y nudo virtual sin hilo fisico (CurvedNeedle, HiloVirtual sobre CurveXPBD con
cola amarilla y colision con ToolCollider, paso por objetivos amarillo -> verde con angulo de entrada, winding 1/2
vueltas, cierre de nudo con destello verde y avisos de tension), aproximacion de bordes, flechas de pronacion/
supinacion, micro-guia, drills drill_nudo_virtual (Y) y drill_sutura_continua (Z), metricas uniformes y CSV.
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
from endotrainer.sim3d.curve_xpbd import straight_curve
from endotrainer.sim3d.drills_v1352 import (KEYS_SUTURA, NudoVirtualDrill, SuturaContinuaDrill, demo, loop_path,
                                            needle_pose_arch)
from endotrainer.sim3d.fx_events import STYLE, FxQueue
from endotrainer.sim3d.instrumentos import InstrumentSelector
from endotrainer.sim3d.metricas_uniformes import COLUMNAS, MetricasUniformes, pesos_de
from endotrainer.sim3d.sutura_virtual import (COL_COLA, COL_HILO, COLA_FRAC, GUIA, TENSION_OK, CurvedNeedle, Herida,
                                              HiloVirtual, KnotTracker, StitchTracker, arrow_points, frame_from_axis,
                                              giro_needed, rodrigues, winding)
from endotrainer.sim3d.tool_collider import ToolCollider

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELD, Z0 = (0.1, 0.07), 0.0
L, R = "izquierda", "derecha"
DT = 1.0 / 60.0
PROJ = lambda P: (np.asarray(P)[:, :2] * 6000 + 40, np.full(len(P), 6000.0))


def tl(p, jaw="ABIERTA", axis=None):
    d = {"pos": np.asarray(p, float), "jaw": jaw, "cautery": False}
    if axis is not None:
        d["axis"] = np.asarray(axis, float)
    return d


class Runner:
    """run_multi equivalente al de app3d.run_demo, sobre el drill directamente."""

    def __init__(self, d):
        self.d = d; self.t = 0.0; self.ms = []

    def __call__(self, tools, n=1, tag=None):
        for _ in range(n):
            tt = {h: tl(v[0], v[1]) for h, v in tools.items()}
            t0 = time.perf_counter(); self.d.update(self.t, tt); self.ms.append((time.perf_counter() - t0) * 1000)
            self.t += DT


def arch_needle(center=(0.05, 0.035, 0.001)):
    c, Rm = needle_pose_arch(center, (1.0, 0.0))
    return CurvedNeedle(c, Rm, radius=0.012, z_suelo=0.0)


# ------------------------------------------------------------------------------------------------ 1. aguja curva
class CurvedNeedleTest(unittest.TestCase):
    def test_geometria(self):
        n = arch_needle()
        self.assertAlmostEqual(n.radius, 0.012)
        self.assertAlmostEqual(np.linalg.norm(n.tip_pos - n.eye_pos), 0.024, places=6)       # 1/2 circulo
        self.assertEqual(CurvedNeedle((0, 0, 0), radius=0.03).radius, 0.014)                    # radio acotado 10-14 mm
        self.assertEqual(CurvedNeedle((0, 0, 0), radius=0.002).radius, 0.010)
        self.assertGreater(-n.tip_dir[2], 0.99)                                                 # en puente: punta hacia abajo
        self.assertAlmostEqual(abs(n.normal[0]), 1.0)                                           # plano perpendicular a x
        p, Rm = n.pose
        self.assertTrue(np.allclose(Rm.T @ Rm, np.eye(3)))
        self.assertLess(n.dist_to(n.p + Rm @ np.array([0.0, 0.012, 0.0])), 1e-9)              # cima del arco

    def test_agarre_movimiento_solidario(self):
        n = arch_needle(); top = n.p + n.R @ np.array([0.0, n.radius, 0.0])
        self.assertEqual(n.update({R: tl(top + [0, 0, 0.02], "CERRADA")}), [])                  # cerrada lejos: nada
        self.assertEqual(n.update({R: tl(top, "ABIERTA")}), [])
        self.assertEqual(n.update({R: tl(top, "CERRADA")}), [("agarre", R)])                    # flanco de cierre cerca
        d0 = n.tip_pos - n.eye_pos; off0 = n.p - top
        n.update({R: tl(top + [0.01, 0.005, 0.02], "CERRADA")})
        self.assertAlmostEqual(np.linalg.norm(n.tip_pos - n.eye_pos), np.linalg.norm(d0), places=9)   # rigida
        self.assertEqual(n.holder, R)
        # misma orientacion de la pinza -> mismo desfase; otro eje -> la aguja gira con el (solidaria)
        ax = np.array([0.3, -0.2, 0.93]); F0 = frame_from_axis(ax)
        n2 = arch_needle(); n2.update({L: tl(top, "ABIERTA", ax)}); n2.update({L: tl(top, "CERRADA", ax)})
        ax2 = rodrigues([0, 0, 1], 0.5) @ ax
        n2.update({L: tl(top, "CERRADA", ax2)})
        Rt = frame_from_axis(ax2) @ F0.T
        self.assertTrue(np.allclose(n2.p - top, Rt @ off0, atol=1e-9))
        self.assertEqual(n2.update({L: tl(top, "ABIERTA", ax2)}), [("suelta", L)]); self.assertIsNone(n2.holder)

    def test_transferencia_sin_saltos_y_reset(self):
        n = arch_needle(); top = n.p + n.R @ np.array([0.0, n.radius, 0.0])
        n.update({R: tl(top, "ABIERTA")}); n.update({R: tl(top, "CERRADA")})
        q = n.eye_pos + (n.tip_pos - n.eye_pos) * 0.3 + np.array([0.0, 0.0, 0.0])
        q = n.points()[4]
        n.update({R: tl(top, "CERRADA"), L: tl(q, "ABIERTA")})
        p0, R0 = n.pose
        ev = n.update({R: tl(top, "CERRADA"), L: tl(q, "CERRADA")})                             # ambas cerradas
        self.assertEqual(ev, [("transferencia", R, L)]); self.assertEqual(n.holder, L); self.assertEqual(n.transferencias, 1)
        p1, R1 = n.pose
        self.assertTrue(np.allclose(p0, p1, atol=1e-12) and np.allclose(R0, R1, atol=1e-12))  # sin salto
        n.update({R: tl(top, "ABIERTA"), L: tl(q, "CERRADA")})                                  # abrir la otra: no la suelta
        self.assertEqual(n.holder, L)
        n.update({L: tl(q + [0.01, 0, 0.01], "CERRADA")}); self.assertGreater(np.linalg.norm(n.p - n.home[0]), 0.005)
        self.assertTrue(n.rotate_in_holder(15))
        n.reset()
        self.assertIsNone(n.holder); self.assertEqual(n.resets, 1)
        self.assertTrue(np.allclose(n.p, n.home[0]) and np.allclose(n.R, n.home[1]))
        self.assertFalse(n.rotate_in_holder(15))                                                # suelta: no gira

    def test_cae_al_tejido_si_se_suelta(self):
        n = arch_needle((0.05, 0.035, 0.02))
        for _ in range(40):
            n.update({}, 0.0)
        self.assertAlmostEqual(float(n.points()[:, 2].min()), 0.0, places=4)


# ------------------------------------------------------------------------------------------------ 2. hilo
class HiloVirtualTest(unittest.TestCase):
    def test_nodos_cola_amarilla_y_colores(self):
        with self.assertRaises(ValueError):
            HiloVirtual(straight_curve([0, 0, 0], [0.05, 0, 0], 50))
        h = HiloVirtual(straight_curve([0, 0, 0], [0.08, 0, 0], 80))
        m = h.cola_mask()
        self.assertAlmostEqual(m.mean(), COLA_FRAC, delta=0.02); self.assertTrue(m[-1] and not m[0])
        c = h.colores()
        self.assertEqual(tuple(c[0]), COL_HILO); self.assertEqual(tuple(c[-1]), COL_COLA)
        self.assertEqual(COL_HILO[0] > COL_HILO[2], True)                                       # azul (BGR)
        self.assertEqual(COL_COLA, (0, 240, 255))                                               # amarillo brillante

    def test_rejilla_igual_a_fuerza_bruta(self):
        rng = np.random.default_rng(3)
        h = HiloVirtual(straight_curve([0, 0, 0], [0.08, 0, 0], 72))
        for _ in range(5):
            X = rng.normal(scale=0.0008, size=(72, 3))
            self.assertEqual(sorted(h.collision_pairs(X)), sorted(h.collision_pairs_brute(X)))

    def test_colision_con_toolcollider_y_enrollado(self):
        h = HiloVirtual(straight_curve([0.0, 0.0, 0.01], [0.08, 0.0, 0.01], 72), z_suelo=0.0)
        h.pin(0); h.pin(71)
        c = ToolCollider(np.array([0.04, 0.0, 0.003]), np.array([0.04, 0.0, 0.06]), hand=L)       # vastago vertical
        h.colliders = [c]
        for _ in range(60):
            h.step()
        free = h.w > 0
        d = np.array([c.dist_point(p) for p in h.x[free]])
        self.assertGreater(float(d.min()), -0.0004)                                             # nadie dentro de la capsula
        self.assertGreater(h.contactos_pinza, 0)
        F = frame_from_axis(c.axis)
        k = h.capture(c, F, L, h.n - 2)
        self.assertGreater(k, 0); self.assertTrue(all(i in h.anchor for i in h.sticky))
        c2 = ToolCollider(c.p_tip + [0, 0.01, 0], c.p_shaft + [0, 0.01, 0], hand=L)
        h.update_sticky({L: c2.p_tip}, {L: F})                                                  # los nodos pegados siguen a la pinza
        i0 = next(iter(h.sticky))
        self.assertTrue(np.allclose(h.anchor[i0], c2.p_tip + F @ h.sticky[i0][1]))
        h.release_sticky(); self.assertEqual(h.sticky, {}); self.assertGreater(h.w[i0], 0)

    def test_paso_estable_y_cuerda(self):
        h = HiloVirtual(straight_curve([0.0, 0.0, 0.0], [0.07, 0.0, 0.0], 70), z_suelo=0.0)
        h.pin(0); h.pin(59)
        for _ in range(60):
            h.step()
        self.assertLess(h.stretch_between(0, 59), 1.05)
        self.assertAlmostEqual(h.chord_ratio(0, 59), 1.0, delta=0.05)
        self.assertAlmostEqual(h.arc_rest(0, 59), 0.07 * 59 / 69, places=6)


# ------------------------------------------------------------------------------------------------ 3. winding
class WindingTest(unittest.TestCase):
    def _helix(self, turns, r=0.004, n=60):
        th = np.linspace(0, 2 * np.pi * turns, n)
        return np.stack([r * np.cos(th), r * np.sin(th), np.linspace(0.002, 0.02, n)], 1)

    def test_una_y_dos_vueltas(self):
        a, b = np.zeros(3), np.array([0.0, 0.0, 0.06])
        self.assertAlmostEqual(abs(winding(self._helix(1.0), a, b, 0.006)), 1.0, places=2)
        self.assertAlmostEqual(abs(winding(self._helix(2.0), a, b, 0.006)), 2.0, places=2)
        self.assertAlmostEqual(winding(self._helix(-2.0), a, b, 0.006), -2.0, places=2)        # con signo
        self.assertAlmostEqual(winding(self._helix(2.0, r=0.02), a, b, 0.006), 0.0)            # lejos del eje
        line = straight_curve([-0.02, 0.003, 0.01], [0.02, 0.003, 0.01], 40)
        self.assertLess(abs(winding(line, a, b, 0.006)), 0.5)                                   # pasar al lado no es vuelta


# ------------------------------------------------------------------------------------------------ 4. paso por objetivos
class FakeNeedle:
    def __init__(self, tip, tip_dir=(0.0, 0.0, -1.0)):
        self.tip_pos = np.asarray(tip, float); self.tip_dir = np.asarray(tip_dir, float); self.pts_z = 0.01
        self.holder = R

    def in_tissue(self, z0, tol=0.0005):
        return self.pts_z < z0 - tol


class StitchTest(unittest.TestCase):
    def setUp(self):
        self.h = Herida([0.02, 0.035], [0.08, 0.035], 0.0, gap_mm=6, puntos=4, mordida_mm=3)
        self.st = StitchTracker(self.h, r_obj_mm=3)
        self.fx = FxQueue(min_gap_s=0.0)

    def _cross(self, xy, down=True, tip_dir=(0.0, 0.0, -1.0), t=0.0):
        z = (0.002, -0.002) if down else (-0.002, 0.002)
        nd = FakeNeedle([xy[0], xy[1], z[0]], tip_dir)
        self.st.update(t, nd, fxq=self.fx)
        nd.tip_pos = np.array([xy[0], xy[1], z[1]])
        return self.st.update(t + DT, nd, fxq=self.fx), nd

    def test_amarillo_a_verde_y_angulo(self):
        st = self.st
        self.assertEqual(st.active_target(), (0, 0))
        e1 = self.h.target_xy(0, 0); e2 = self.h.target_xy(0, 1)
        self.assertGreater(e1[1], e2[1])                                                        # entrada y salida en bordes opuestos
        self.assertAlmostEqual(e1[1] - e2[1], 0.006 + 2 * 0.003, places=9)
        ev, _ = self._cross(e1)
        self.assertEqual(ev[0][0], "entrada"); self.assertTrue(ev[0][3]); self.assertLess(ev[0][2], 1.0)
        self.assertTrue(st.ok[0][0]); self.assertEqual(st.active_target(), (0, 1))
        self.assertEqual(self.fx.counts.get("needle_ok"), 1)
        ev, nd = self._cross(e2, down=False, t=0.1)
        self.assertEqual(ev[0][0], "salida"); self.assertEqual(st.fase, "extraer")
        nd.pts_z = -0.003; self.assertEqual(st.update(0.2, nd), [])                             # aguja aun en el tejido
        nd.pts_z = 0.01; ev = st.update(0.25, nd)
        self.assertEqual(ev[0][0], "extraida"); self.assertEqual(st.fase, "tensar")

    def test_angulo_suboptimo_amarillo_y_fuera_del_punto(self):
        e1 = self.h.target_xy(0, 0)
        ev, _ = self._cross(e1 + np.array([0.006, 0.0]))                                         # 6 mm al lado: fuera
        self.assertEqual(ev, [("fuera", 0)]); self.assertFalse(self.st.ok[0][0])
        d45 = (0.0, -math.sin(math.radians(45)), -math.cos(math.radians(45)))
        ev, _ = self._cross(e1, tip_dir=d45, t=0.5)
        self.assertEqual(ev[0][0], "entrada"); self.assertFalse(ev[0][3]); self.assertAlmostEqual(ev[0][2], 45.0, places=4)
        self.assertEqual(self.fx.counts.get("needle_bad"), 1); self.assertEqual(self.st.malos, 1)
        self.assertEqual(STYLE["needle_bad"][0][:3], (1.00, 0.85, 0.10))                         # anillo amarillo

    def test_aproximacion_progresiva_de_bordes(self):
        h = self.h; g0 = h.gap_at(h.s_pts[0])
        h.aproximar(0, 0.75, now=0.0, dur=0.5)
        gs = []
        for k in range(1, 40):
            h.update(k * DT); gs.append(h.gap_at(h.s_pts[0]))
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(gs, gs[1:])))                        # progresiva y monotona
        self.assertGreater(gs[5], gs[-1])
        self.assertAlmostEqual(gs[-1], g0 * 0.25, delta=0.0002)
        self.assertGreater(h.gap_at(h.s_pts[-1]), 0.9 * g0)                                     # local: el ultimo punto casi igual
        for i in range(1, 4):
            h.aproximar(i, 0.75)
        self.assertLess(h.gap_puntos(), 0.3 * g0); self.assertGreater(h.closed_frac(), 0.7)


# ------------------------------------------------------------------------------------------------ 5. nudo
class KnotTest(unittest.TestCase):
    def _setup(self, turns):
        n = 72; ki = int(round(0.85 * (n - 1)))
        knot = np.array([0.05, 0.035, 0.0]); seg = 0.075 / (n - 1)
        pts = np.concatenate([straight_curve(knot + [ki * seg, 0, 0], knot, ki + 1), knot[None] - np.arange(1, n - ki)[:, None] * [seg, 0, 0]])
        h = HiloVirtual(pts, z_suelo=0.0); h.pin(ki, knot)
        cB = ToolCollider(knot + [0.0, 0.0, 0.01], knot + [0.0, 0.0, 0.07], hand=L)              # pinza contraria vertical
        th = np.linspace(0, 2 * np.pi * turns, 30)                                               # lado de la aguja enrollado
        h.x[5:35] = cB.p_tip + np.stack([0.003 * np.cos(th), 0.003 * np.sin(th), np.linspace(0.002, 0.02, 30)], 1)
        needle = SimpleNamespace(holder=R)
        return h, ki, knot, cB, needle

    def _pull(self, k, h, ki, knot, cB, needle, a_xy, b_xy, t0, fx, n=20):
        node = h.held[L]; ev = []
        for i in range(n):
            h.x[0] = knot + np.r_[a_xy, 0.02]; h.x[node] = knot + np.r_[b_xy, 0.0]
            ev += k.update(t0 + i * DT, h, needle, {}, {L: cB}, ki, knot, fx)
        return ev

    def test_winding_dos_vueltas_nudo_de_cirujano_con_destello(self):
        h, ki, knot, cB, needle = self._setup(2.0)
        k = KnotTracker(); fx = FxQueue()
        self.assertEqual(k.update(0.0, h, needle, {}, {L: cB}, ki, knot, fx), [])
        self.assertAlmostEqual(k.vueltas, 2.0, delta=0.1)
        h.held[L] = h.n - 2
        ev = k.update(DT, h, needle, {}, {L: cB}, ki, knot, fx)
        self.assertEqual(ev, [("lazo", 2)]); self.assertEqual(k.estado, "traccion")
        LA = h.arc_rest(0, ki); LB = h.arc_rest(ki, h.n - 2)
        ev = self._pull(k, h, ki, knot, cB, needle, np.array([0.9 * LA, 0.0]), np.array([-0.95 * LB, 0.0]), 0.1, fx)
        self.assertIn(("nudo", "cirujano"), ev)
        self.assertEqual(fx.counts.get("knot_ok"), 1); self.assertTrue(k.bloqueado); self.assertEqual(k.estado, "soltar")
        self.assertEqual(STYLE["knot_ok"][0][:3], (0.25, 1.00, 0.35))                           # destello verde
        self.assertEqual(k.valor(), 2); self.assertEqual(k.n_cirujano(), 1)
        h.held.pop(L); k.update(1.0, h, needle, {}, {L: cB}, ki, knot, fx); self.assertEqual(k.estado, "envolver")

    def test_una_vuelta_seminudo(self):
        h, ki, knot, cB, needle = self._setup(1.0)
        k = KnotTracker(); fx = FxQueue()
        k.update(0.0, h, needle, {}, {L: cB}, ki, knot, fx)
        self.assertAlmostEqual(k.vueltas, 1.0, delta=0.1)
        h.held[L] = h.n - 2; self.assertEqual(k.update(DT, h, needle, {}, {L: cB}, ki, knot, fx), [("lazo", 1)])
        LA = h.arc_rest(0, ki); LB = h.arc_rest(ki, h.n - 2)
        ev = self._pull(k, h, ki, knot, cB, needle, np.array([0.9 * LA, 0.0]), np.array([-0.95 * LB, 0.0]), 0.1, fx)
        self.assertIn(("nudo", "seminudo"), ev); self.assertEqual(k.valor(), 1)

    def test_sin_vueltas_no_hay_lazo(self):
        h, ki, knot, cB, needle = self._setup(0.0)
        h.x[:ki + 1] = straight_curve(knot + [0.06, 0.02, 0.0], knot, ki + 1)
        k = KnotTracker()
        k.update(0.0, h, needle, {}, {L: cB}, ki, knot, None)
        h.held[L] = h.n - 2
        self.assertEqual(k.update(DT, h, needle, {}, {L: cB}, ki, knot, None), [])
        self.assertEqual(k.estado, "envolver"); self.assertEqual(k.aviso, "sin_vueltas")

    def test_avisos_tension_insuficiente_y_no_en_escuadra(self):
        h, ki, knot, cB, needle = self._setup(2.0)
        k = KnotTracker(); fx = FxQueue()
        k.update(0.0, h, needle, {}, {L: cB}, ki, knot, fx); h.held[L] = h.n - 2; k.update(DT, h, needle, {}, {L: cB}, ki, knot, fx)
        LA = h.arc_rest(0, ki); LB = h.arc_rest(ki, h.n - 2)
        ev = self._pull(k, h, ki, knot, cB, needle, np.array([0.62 * LA, 0.0]), np.array([-0.62 * LB, 0.0]), 0.1, fx)
        self.assertEqual(ev, []); self.assertEqual(k.aviso, "aprieta"); self.assertEqual(GUIA["aprieta"], "Aprieta más el nudo")
        ev = self._pull(k, h, ki, knot, cB, needle, np.array([0.9 * LA, 0.0]), np.array([0.0, 0.95 * LB]), 1.0, fx)
        self.assertEqual(ev, []); self.assertEqual(k.aviso, "escuadra"); self.assertEqual(GUIA["escuadra"], "Tensa en escuadra")
        self.assertEqual(fx.counts.get("knot_ok"), None)
        self.assertGreaterEqual(k.avisos["aprieta"], 1); self.assertGreaterEqual(k.avisos["escuadra"], 1)


# ------------------------------------------------------------------------------------------------ 6. guias
class GuiasTest(unittest.TestCase):
    def test_flechas_pronacion_supinacion(self):
        n = arch_needle(); t = np.array([1.0, 0.0, 0.0]); ax = np.array([0.0, 0.0, 1.0])
        dev, s = giro_needed(n, t, ax)
        self.assertLess(dev, 1.0); self.assertEqual(s, 0)                                       # plano optimo: sin flechas
        top = n.p + n.R @ np.array([0.0, n.radius, 0.0])
        n.update({R: tl(top, "ABIERTA", ax)}); n.update({R: tl(top, "CERRADA", ax)})
        self.assertTrue(n.rotate_in_holder(60.0))
        n.update({R: tl(top, "CERRADA", ax)})
        dev, s = giro_needed(n, t, ax)
        self.assertAlmostEqual(dev, 60.0, delta=0.5); self.assertIn(s, (-1, 1))
        n.rotate_in_holder(15.0 * s)                                                              # girar en el sentido indicado
        n.update({R: tl(top, "CERRADA", ax)})
        self.assertLess(giro_needed(n, t, ax)[0], dev)
        P, head = arrow_points(top, ax, s)
        self.assertEqual(P.shape, (24, 3)); self.assertEqual(head.shape, (3, 3))
        r = np.linalg.norm((P - (top + ax * 0.015))[:, :2], axis=1)
        self.assertTrue(np.allclose(r, 0.006))                                                   # alrededor del vastago

    def test_micro_guia_y_hide_ui_en_drill(self):
        d = ent.make_drill("drill_sutura_continua", "estudiante", FIELD, Z0)
        self.assertEqual(d.guia_key(), "agarra")
        run = Runner(d); top = d.needle.p + d.needle.R @ np.array([0.0, d.needle.radius, 0.0])
        run({R: (top + [0, 0, 0.01], "ABIERTA", False)}, 2); run({R: (top, "ABIERTA", False)}, 2)
        run({R: (top, "CERRADA", False)}, 2)
        self.assertEqual(d.needle.holder, R); self.assertEqual(d.guia_key(), "pasa")
        self.assertIn("Pasa la aguja por el punto amarillo", d.instruction())
        for _ in range(4):
            d.rotate(GUIA and 15.0)
        run({R: (top, "CERRADA", False)}, 1)
        self.assertNotEqual(d.giro[1], 0)                                                         # aguja fuera de plano -> flechas
        img = np.zeros((720, 1280, 3), np.uint8); d.draw(img, PROJ)
        green = (img[..., 1] > 200) & (img[..., 0] < 90) & (img[..., 2] < 90)
        self.assertGreater(int(green.sum()), 30)
        self.assertTrue(img[600:, :400].any())                                                    # micro-guia + boton abajo a la izq.
        k0 = d.draw_key(); d.hide_ui = True; self.assertNotEqual(d.draw_key(), k0)
        img2 = np.zeros((720, 1280, 3), np.uint8); d.draw(img2, PROJ)
        self.assertFalse(img2[660:, :200].any())                                                  # Hide UI: sin texto ni boton
        self.assertLess(int(((img2[..., 1] > 200) & (img2[..., 0] < 90) & (img2[..., 2] < 90)).sum()), int(green.sum()))


# ------------------------------------------------------------------------------------------------ 7. drills
class DrillsTest(unittest.TestCase):
    def test_registro_teclas_y_parametros(self):
        ids = ent.drill_ids()
        self.assertEqual(ids[ids.index("drill_nudo_virtual"):][:2], ["drill_nudo_virtual", "drill_sutura_continua"])
        self.assertEqual(ent.meta("drill_nudo_virtual")["key"], "Y"); self.assertEqual(ent.meta("drill_sutura_continua")["key"], "Z")
        for d in ("drill_nudo_virtual", "drill_sutura_continua"):
            for t in ent.TIERS:
                p = ent.params(d, t)
                self.assertIn("t_corte_s", p); self.assertIn("penal_error_s", p)
                self.assertTrue(60 <= p["nodos"] <= 96); self.assertTrue(10 <= p["radio_aguja_mm"] <= 14)
        self.assertEqual(ent.params("drill_sutura_continua", "residente")["puntos"], 4)
        self.assertIsInstance(ent.make_drill("drill_nudo_virtual", "residente", FIELD, Z0), NudoVirtualDrill)
        self.assertIsInstance(ent.make_drill("drill_sutura_continua", "residente", FIELD, Z0), SuturaContinuaDrill)
        self.assertIn(("drill_nudo_virtual", "Nudo"), ent.SKILLS); self.assertIn(("drill_sutura_continua", "Sutura"), ent.SKILLS)

    def test_hilo_acoplado_al_ojo_y_cola(self):
        d = ent.make_drill("drill_nudo_virtual", "estudiante", FIELD, Z0)
        self.assertTrue(60 <= d.hilo.n <= 96)
        self.assertLess(np.linalg.norm(d.hilo.x[0] - d.needle.eye_pos), 1e-9)
        self.assertEqual(d.ki, d.hilo.cola_i0); self.assertIn(d.ki, d.hilo.anchor)
        run = Runner(d); top = d.needle.p + d.needle.R @ np.array([0.0, d.needle.radius, 0.0])
        run({R: (top, "ABIERTA", False)}, 2); run({R: (top, "CERRADA", False)}, 2)
        run({R: (top + [0.0, -0.01, 0.015], "CERRADA", False)}, 10)
        self.assertLess(np.linalg.norm(d.hilo.x[0] - d.needle.eye_pos), 1e-9)                   # nodo 0 = ojo (rigido)

    def test_nudo_virtual_completo(self):
        d = ent.make_drill("drill_nudo_virtual", "estudiante", FIELD, Z0)
        run = Runner(d); demo(d, run)
        r = d.report()
        self.assertTrue(r["completado"]); self.assertEqual(r["errores"], 0); self.assertEqual(r["estrellas"], 3)
        s = r["sutura"]
        self.assertEqual(s["nudos_cirujano"], 1); self.assertGreaterEqual(s["vueltas_max"], 1.9)
        self.assertEqual(d.fxq.counts.get("knot_ok"), 1); self.assertTrue(d.herida.bloqueada)
        self.assertLess(s["gap_final_mm"], 1.0)
        self.assertEqual(d.done(), d.total())
        self.assertLess(float(np.percentile(run.ms, 95)), 4.0)                                    # ~1-1,5 ms (margen para CI)
        d3 = ent.make_drill("drill_nudo_virtual", "cirujano", FIELD, Z0)                         # cirujano: valor 3 -> falta otra lanzada
        demo(d3, Runner(d3))
        self.assertFalse(d3.completed()); self.assertEqual(d3.done(), 2); self.assertEqual(d3.total(), 3)

    def test_sutura_continua_completa(self):
        d = ent.make_drill("drill_sutura_continua", "residente", FIELD, Z0)
        g0 = d.herida.gap_puntos(); gaps = []
        run = Runner(d)
        orig = d._update_sutura

        def spy(now, tools):
            orig(now, tools); gaps.append(d.herida.gap_puntos())
        d._update_sutura = spy
        demo(d, run)
        r = d.report()
        self.assertTrue(r["completado"]); self.assertEqual(r["errores"], 0); self.assertEqual(r["estrellas"], 3)
        s = r["sutura"]
        self.assertEqual(s["puntos_hechos"], 4); self.assertEqual(len(s["angulos_entrada_deg"]), 4)
        self.assertTrue(all(a <= 20 for a in s["angulos_entrada_deg"]))
        self.assertEqual(d.fxq.counts.get("needle_ok", 0) >= 4, True)
        self.assertTrue(all(all(o) for o in d.st.ok))                                            # todos los objetivos en verde
        self.assertLess(gaps[-1], 0.25 * g0)                                                      # bordes aproximados
        drops = sum(1 for a, b in zip(gaps, gaps[1:]) if b < a - 1e-7)
        self.assertGreater(drops, 8)                                                              # de forma progresiva
        self.assertEqual(len(d.cruces), 4); self.assertTrue(d.herida.bloqueada)
        self.assertEqual(s["nudos_cirujano"], 1)

    def test_reset_needle_teclas_y_boton(self):
        d = ent.make_drill("drill_sutura_continua", "estudiante", FIELD, Z0)
        run = Runner(d); top = d.needle.p + d.needle.R @ np.array([0.0, d.needle.radius, 0.0])
        run({R: (top, "ABIERTA", False)}, 2); run({R: (top, "CERRADA", False)}, 2)
        run({R: (top + [0.02, -0.02, 0.02], "CERRADA", False)}, 10)
        self.assertEqual(KEYS_SUTURA["reset_needle"], ("N",))         # 1.3.53: sin R (flecha arriba en OpenCV/GTK)
        self.assertEqual(d.handle_key(ord("l")), "pronar"); self.assertEqual(d.handle_key(ord("L")), "supinar")
        self.assertEqual(d.rotaciones, 2)
        self.assertEqual(d.handle_key(ord("N")), "reset_needle")
        self.assertIsNone(d.needle.holder); self.assertTrue(np.allclose(d.needle.p, d.needle.home[0]))
        self.assertLess(np.linalg.norm(d.hilo.x[0] - d.needle.eye_pos), 1e-9)
        self.assertIsNone(d.handle_key(ord("l")))                                                 # suelta: no hay que girar
        self.assertIsNone(d.handle_key(ord("q"))); self.assertIsNone(d.handle_key(ord("n")))     # n = paso (app3d), libre
        x0, y0, x1, y1 = d.button_rect(1280, 720)
        self.assertEqual(d.click((x0 + x1) // 2, (y0 + y1) // 2, 1280, 720), "reset_needle")
        self.assertIsNone(d.click(640, 360, 1280, 720)); self.assertEqual(d.resets, 2)
        d.hide_ui = True; self.assertIsNone(d.click((x0 + x1) // 2, (y0 + y1) // 2, 1280, 720))
        self.assertIsNone(d.handle_key(ord("R")))                                                 # 1.3.53: R ya no reinicia
        self.assertEqual(d.handle_key(ord("N")), "reset_needle"); self.assertEqual(d.report()["sutura"]["reset_needle"], 3)

    def test_capa_dibuja_rgba(self):
        for did in ("drill_nudo_virtual", "drill_sutura_continua"):
            d = ent.make_drill(did, "cirujano", FIELD, Z0)
            img = np.zeros((480, 680, 3), np.uint8); d.draw(img, PROJ)
            self.assertGreater(int(img.any(axis=2).sum()), 500, did)
            yel = (img[..., 2] > 200) & (img[..., 1] > 200) & (img[..., 0] < 60)
            self.assertGreater(int(yel.sum()), 10, did)                                           # cola / objetivo amarillos
            rgba = np.zeros((480, 680, 4), np.uint8); d.draw(rgba, PROJ, rgba=True)
            self.assertTrue((rgba[..., 3] > 0).any())


# ------------------------------------------------------------------------------------------------ 8. metricas + CSV + app3d
class IntegracionTest(unittest.TestCase):
    def test_pesos_y_metricas_tick(self):
        from endotrainer.sim3d import app3d as A
        for did in ("drill_nudo_virtual", "drill_sutura_continua"):
            self.assertGreater(pesos_de(did)["colisiones_pinzas"], 0)
            self.assertGreater(pesos_de(did)["tension_excesiva_s"], 0)
        d = ent.make_drill("drill_nudo_virtual", "estudiante", FIELD, Z0)
        ins = InstrumentSelector()
        sim = SimpleNamespace(metricas=MetricasUniformes("drill_nudo_virtual", field_m=FIELD), tissue=SimpleNamespace(drill=d, t=0.0),
                              c={"tear": {"warn_stretch": 1.6}}, fx=FxQueue(), instr=ins)
        sim.fx_queue = lambda: A.Sim3D.fx_queue(sim)
        d.tension_excesiva = True
        for i in range(6):
            A.Sim3D._metricas_tick(sim, i * 0.1, {L: tl([0.02, 0.03, 0]), R: tl([0.08, 0.03, 0])})
        self.assertEqual(sim.metricas.tension_eventos, 1); self.assertAlmostEqual(sim.metricas.tension_s, 0.5, places=6)
        self.assertAlmostEqual(d.penal_uniforme, 0.5)
        ins.toggle_hide_ui(); A.Sim3D._metricas_tick(sim, 1.0, {}); self.assertTrue(d.hide_ui)

    def test_eje_de_pinza_y_teclas_app3d(self):
        from endotrainer.sim3d import app3d as A
        d = ent.make_drill("drill_sutura_continua", "estudiante", FIELD, Z0)
        sim = SimpleNamespace(tissue=SimpleNamespace(drill=d), _entry_px={}, axis_src={}, port=None,
                              c={"virtual_scope": {"trocars_tools": {L: [0.0, -0.06, 0.11], R: [0.1, -0.06, 0.11]}}})
        sim._tool_geom = lambda h, p, R_=None, t_=None: A.Sim3D._tool_geom(sim, h, p, R_, t_)
        tools = {R: tl([0.05, 0.03, 0.0])}
        A.Sim3D._tool_axes_drill(sim, tools)
        exp = np.array([0.1, -0.06, 0.11]) - [0.05, 0.03, 0.0]
        self.assertTrue(np.allclose(tools[R]["axis"], exp / np.linalg.norm(exp)))
        sim2 = SimpleNamespace(tissue=SimpleNamespace(drill=d), instr=None, _last_tools={})
        self.assertIsNone(A._handle_key(sim2, ord("N"), None, {}, lambda: None, None)); self.assertEqual(d.resets, 1)
        self.assertIsNone(A._handle_key(sim2, ord("R"), None, {}, lambda: None, None)); self.assertEqual(d.resets, 1)   # 1.3.53
        self.assertIsNone(A._handle_key(sim2, ord("N"), None, {}, lambda: None, None)); self.assertEqual(d.resets, 2)
        legacy = SimpleNamespace(tissue=SimpleNamespace(drill=ent.make_drill("drill_corte", "estudiante", FIELD, Z0)), instr=None)
        self.assertIsNone(A._drill_key(legacy, ord("N")))                                         # los demas drills no cambian
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn("d_.click(x, y, sim.w, sim.h)", src); self.assertIn("self._tool_axes_drill(tools)", src)
        self.assertIn('d.id in ("drill_nudo_virtual", "drill_sutura_continua")', src)

    def test_csv_columnas_al_final(self):
        self.assertEqual(ent.COLUMNS[-len(COLUMNAS):], COLUMNAS)
        d = ent.make_drill("drill_sutura_continua", "estudiante", FIELD, Z0)
        demo(d, Runner(d))
        rep = d.report(); m = MetricasUniformes("drill_sutura_continua", field_m=FIELD); m.colisiones = 1
        rep["metricas_uniformes"] = m.report()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "entrenamiento.csv")
            ent.append_csv(ent.row_from_report(rep, "OG", "1.3.52"), p)
            rows = [r for r in ent.read_csv(p) if not r.get("_grant")]
            self.assertEqual(rows[0]["drill"], "drill_sutura_continua"); self.assertEqual(rows[0]["colisiones_pinzas"], "1")
            self.assertEqual(rows[0]["objetivos"], "5"); self.assertEqual(rows[0]["objetivos_total"], "5")
            with open(p, encoding="utf-8-sig", newline="") as f:
                self.assertEqual(next(csv.reader(f, delimiter=";")), ent.COLUMNS)

    def test_menu_una_fila_r_z(self):
        from endotrainer.sim3d import menu
        g = menu.drill_group([], "OG")
        keys = [c["key"] for c in g[2]]
        self.assertEqual(keys[:9], list("RSTUVWXYZ"))                # 1.3.53: + D y O al final (misma fila)
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "menu.py"), encoding="utf-8").read()
        self.assertIn("R–Z, D, O, 7, 8 = calentamiento", src)   # 1.3.59: + 7, 8; self.assertIn("<= 11", src)

    def test_constantes_protegidas(self):
        from endotrainer.sim3d import app3d as A
        from endotrainer.sim3d.curve_xpbd import DT as DTC
        self.assertEqual(A.ADAPT_MIN_FRAC, 0.7); self.assertAlmostEqual(DTC, 1.0 / 60.0)
        self.assertIn("pinza_virtual: false", open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read())
        self.assertEqual(TENSION_OK, 0.80)


class VersionYDocs(unittest.TestCase):
    def _read(self, rel):
        return open(os.path.join(ROOT, rel), encoding="utf-8").read()

    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.65")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.65")
        for rel in ("README.md", "FEATURES.md"):
            self.assertIn("1.3.52", self._read(rel), rel)
        src = self._read("main3d.py"); bat = open(os.path.join(ROOT, "run3d_windows.bat"), "rb").read().decode("ascii")
        for d in ("drill_nudo_virtual", "drill_sutura_continua"):
            self.assertIn(f'"{d}"', src); self.assertIn(d, bat)
        self.assertIn("teclas R-Z", bat)


if __name__ == "__main__":
    unittest.main()
