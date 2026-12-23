"""1.3.51 (Bloque A): ToolCollider, fx_events, curve_xpbd, mapa de tension (vcol), metricas uniformes + CSV compatible,
Disseccion con energia (sellado, corte limpio, sangrado + coagulacion), Esponja movil (stick-slip 3 GDL) y selector
rapido de instrumento + Freeze + Hide UI. Logica pura (NumPy/OpenCV): sin Taichi ni GL (salvo los imports de app3d,
que no compilan kernels)."""
import csv
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from endotrainer.sim3d import entrenamiento as ent
from endotrainer.sim3d import scoring
from endotrainer.sim3d.curve_xpbd import CELDA_HASH_K, CurveXPBD, straight_curve
from endotrainer.sim3d.fx_events import TTL_MAX, TTL_MIN, FxQueue, clamp_ttl
from endotrainer.sim3d.instrumentos import ROLES, InstrumentSelector
from endotrainer.sim3d.metricas_uniformes import COLUMNAS, MetricasUniformes, pesos_de
from endotrainer.sim3d.mobile_sponge import MobileSponge
from endotrainer.sim3d.tension_map import AMBAR, ROJO, TensionMap, tension_vcol, vertex_stretch
from endotrainer.sim3d.tool_collider import (ToolCollider, colliders_from_tools, point_segment_dist, segment_segment,
                                             segment_segment_dist)
from endotrainer.sim3d.vessel_energy import APLANAMIENTO, SELLADO_OK, Vessel, VesselEnergyModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELD, Z0 = (0.1, 0.07), 0.0
L, R = "izquierda", "derecha"
DT = 1.0 / 60.0


def tl(p, jaw="ABIERTA", caut=False, role=None):
    d = {"pos": np.asarray(p, float), "jaw": jaw, "cautery": caut}
    if role:
        d["role"] = role
    return d


# ------------------------------------------------------------------------------------------------ 1. ToolCollider
class ToolColliderTest(unittest.TestCase):
    def test_punto_segmento(self):
        self.assertAlmostEqual(point_segment_dist([0, 1, 0], [-1, 0, 0], [1, 0, 0]), 1.0)
        self.assertAlmostEqual(point_segment_dist([3, 0, 0], [-1, 0, 0], [1, 0, 0]), 2.0)      # mas alla del extremo
        self.assertAlmostEqual(point_segment_dist([0, 0, 2], [0, 0, 0], [0, 0, 0]), 2.0)       # degenerado

    def test_segmento_segmento_contra_fuerza_bruta(self):
        rng = np.random.default_rng(7)
        for _ in range(200):
            p1, q1, p2, q2 = rng.normal(size=(4, 3))
            d = segment_segment_dist(p1, q1, p2, q2)
            s = np.linspace(0, 1, 121)
            A = p1[None] + s[:, None] * (q1 - p1); B = p2[None] + s[:, None] * (q2 - p2)
            brute = np.min(np.linalg.norm(A[:, None] - B[None], axis=2))
            self.assertLessEqual(d, brute + 1e-9); self.assertGreater(d, brute - 0.02)
        d, s_, t_, c1, c2 = segment_segment([0, 0, 0], [1, 0, 0], [0.5, -1, 1], [0.5, 1, 1])     # cruzados
        self.assertAlmostEqual(d, 1.0); self.assertAlmostEqual(s_, 0.5); self.assertAlmostEqual(t_, 0.5)
        self.assertAlmostEqual(segment_segment_dist([0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]), 1.0)   # paralelos

    def test_capsula_por_pinza(self):
        a = ToolCollider.from_tool(L, tl([0, 0, 0], "CERRADA", role="bipolar"), axis=[0, 0, 1])
        b = ToolCollider.from_tool(R, tl([0.004, 0, 0]), axis=[0, 0, 1])
        self.assertEqual((a.hand, a.role, a.jaw), (L, "bipolar", "CERRADA")); self.assertTrue(a.closed())
        self.assertAlmostEqual(np.linalg.norm(a.p_shaft - a.p_tip), 0.06)
        self.assertAlmostEqual(a.dist_tool(b), 0.004 - 0.005, places=9)                           # se tocan (2 r = 5 mm)
        self.assertAlmostEqual(a.dist_point([0.01, 0, 0.03]), 0.01 - 0.0025, places=9)
        self.assertAlmostEqual(a.dist_segment([-1, 0.005, 0], [1, 0.005, 0], r=0.002), 0.005 - 0.0025 - 0.002, places=9)
        self.assertAlmostEqual(a.tip_dist(b), 0.004)
        cs = colliders_from_tools({L: tl([0, 0, 0]), R: {"pos": None}})
        self.assertEqual(list(cs), [L])
        self.assertIsNone(ToolCollider.from_tool(R, {"pos": None}))


# ------------------------------------------------------------------------------------------------ 2. fx_events
class FxEventsTest(unittest.TestCase):
    def test_ttl_acotado_y_caducidad(self):
        self.assertEqual(clamp_ttl(0.01), TTL_MIN); self.assertEqual(clamp_ttl(5), TTL_MAX)
        q = FxQueue()
        e = q.grasp_ok([0, 0, 0], 1.0)
        self.assertTrue(TTL_MIN <= e.ttl <= TTL_MAX)
        self.assertAlmostEqual(e.radius(1.0), 0.004); self.assertAlmostEqual(e.radius(1.0 + e.ttl - 1e-9), 0.008, places=5)  # 4 -> 8 mm
        self.assertEqual(len(q.active(1.1)), 1); self.assertEqual(q.pump(1.0 + TTL_MAX + 0.01), 0)
        self.assertIsNone(q.draw_key(5.0))

    def test_tipos_colores_y_puntos(self):
        q = FxQueue(min_gap_s=0.0)
        self.assertEqual(q.needle([0, 0, 0], 0.0, 10).kind, "needle_ok")
        self.assertEqual(q.needle([0, 0, 0], 0.0, 40).kind, "needle_bad")
        col = q.collision([0, 0, 0], 0.0).rgba; self.assertGreater(col[0], 0.9); self.assertLess(col[1], 0.3)   # halo rojo
        gr = q.grasp_ok([0, 0, 0], 0.0).rgba; self.assertGreater(gr[2], 0.9); self.assertGreater(gr[1], 0.5)     # cian-azul
        for k in ("mono", "bipolar", "coag"):
            q.energy(k, [0, 0, 0], 0.0)
        q.bleed([0, 0, 0], 0.0); q.force([0, 0, 0], 0.0)
        P, C, S = q.points(0.05)
        self.assertEqual(P.shape[1], 3); self.assertEqual(C.shape[1], 4); self.assertEqual(len(P), len(S)); self.assertGreater(len(P), 50)
        self.assertEqual(P.dtype, np.float32)

    def test_limita_frecuencia_y_dibuja(self):
        q = FxQueue(min_gap_s=0.08)
        self.assertIsNotNone(q.collision([0, 0, 0], 0.0)); self.assertIsNone(q.collision([0, 0, 0], 0.02))
        self.assertIsNotNone(q.collision([0, 0, 0], 0.1))
        proj = lambda P: (np.asarray(P)[:, :2] * 4000 + 200, np.full(len(P), 4000.0))
        img = np.zeros((400, 400, 3), np.uint8)
        q.bleed([0, 0, 0], 0.1)
        self.assertGreaterEqual(q.draw(img, proj, 0.12), 2); self.assertTrue(img.any())
        rgba = np.zeros((400, 400, 4), np.uint8); q.draw(rgba, proj, 0.12, rgba=True); self.assertTrue((rgba[..., 3] > 0).any())


# ------------------------------------------------------------------------------------------------ 3. curve_xpbd
class CurveXPBDTest(unittest.TestCase):
    def test_limites_y_varilla_empotrada(self):
        c = CurveXPBD(straight_curve([0, 0, 0], [0.06, 0, 0], 80), substeps=50, compliance_bend=1e-9, self_collision=False)
        self.assertEqual(c.substeps, 12)                                    # 8-12 subpasos
        self.assertEqual(CurveXPBD(straight_curve([0, 0, 0], [1, 0, 0], 60), substeps=2).substeps, 8)
        for i in range(3):
            c.pin(i)                                                        # empotrada: w = 0
        self.assertTrue(np.all(c.w[:3] == 0))
        for _ in range(60):
            c.step()
        self.assertTrue(np.allclose(c.x[:3], straight_curve([0, 0, 0], [0.06, 0, 0], 80)[:3]))
        self.assertLess(abs(c.length() / c.rest_length() - 1), 0.02)        # casi inextensible
        self.assertLess(c.x[-1, 2], 0.0)                                    # cede algo por gravedad (no rigida)
        self.assertGreater(c.x[-1, 2], -0.06)

    def test_hilo_cuelga_y_conserva_longitud(self):
        c = CurveXPBD(straight_curve([0, 0, 0], [0.1, 0, 0], 100), compliance_bend=1e-2, self_collision=False)
        c.pin(0)
        for _ in range(240):
            c.step()
        self.assertLess(c.x[-1, 2], -0.08)                                  # cuelga casi vertical
        self.assertLess(abs(c.length() / c.rest_length() - 1), 0.02)
        self.assertTrue(np.isfinite(c.x).all())

    def test_hash_espacial_igual_que_fuerza_bruta_y_separa(self):
        rng = np.random.default_rng(3)
        c = CurveXPBD(straight_curve([0, 0, 0], [0.03, 0, 0], 60), r_hilo=0.0005)
        self.assertAlmostEqual(c.cell_size(), CELDA_HASH_K * 0.0005)
        X = rng.uniform(0, 0.006, (60, 3))
        self.assertEqual(sorted(c.collision_pairs(X)), sorted(c.collision_pairs_brute(X)))
        self.assertGreater(len(c.collision_pairs_brute(X)), 0)
        c.x = X.copy(); n0 = len(c.collision_pairs()); c.resolve_self_collision(iters=8)
        self.assertLess(len(c.collision_pairs()), n0)

    def test_suelo(self):
        c = CurveXPBD(straight_curve([0, 0, 0.01], [0.05, 0, 0.01], 60), z_suelo=0.0, self_collision=False)
        for _ in range(120):
            c.step()
        self.assertGreaterEqual(float(c.x[:, 2].min()), -1e-9)


# ------------------------------------------------------------------------------------------------ 4. mapa de tension
class TensionMapTest(unittest.TestCase):
    def test_vertex_stretch_y_rampa(self):
        T = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
        vs = vertex_stretch([1.0, 1.9], T, 6)
        self.assertEqual(list(np.round(vs, 2)), [1.0, 1.9, 1.9, 1.9, 1.9, 1.0])
        vs2 = vertex_stretch([1.0, 1.9], T, 6, active=np.array([True, False]))
        self.assertEqual(float(vs2.max()), 1.0)                              # tets inactivos no cuentan
        base = np.full((4, 3), 0.5, np.float32)
        c = tension_vcol(base, np.array([1.0, 1.6, 2.0, 2.5]), 1.6, 2.0)
        self.assertTrue(np.allclose(c[0], 0.5))                              # neutro
        self.assertGreater(c[1, 0], c[1, 2]); self.assertGreater(c[1, 1], 0.5)   # ambar
        self.assertGreater(c[2, 0], 0.8); self.assertLess(c[2, 1], 0.25)      # rojo
        self.assertTrue(np.allclose(c[2], c[3]))
        self.assertTrue((np.diff(tension_vcol(base[:1].repeat(20, 0), np.linspace(1.3, 2.0, 20))[:, 1])[10:] <= 1e-6).all())

    def test_tension_map_solo_sube_si_cambia(self):
        T = np.array([[0, 1, 2, 3]]); tm = TensionMap(np.full((4, 3), 0.4, np.float32), T)
        self.assertIsNone(tm.colors([1.0]))                                  # nada que cambiar (key None == None)
        c = tm.colors([1.9]); self.assertIsNotNone(c); self.assertIsNone(tm.colors([1.9]))
        back = tm.colors([1.0]); self.assertTrue(np.allclose(back, 0.4))     # vuelve al base una vez
        self.assertEqual(tm.updates, 2)
        self.assertTrue(np.allclose(AMBAR, [1.0, 0.7, 0.1])); self.assertGreater(ROJO[0], 0.9)

    def test_render_gl_conectado(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "render_gl.py"), encoding="utf-8").read()
        self.assertIn("_tension_vcol", src); self.assertIn("last_stretch", src)
        tsrc = open(os.path.join(ROOT, "endotrainer", "sim3d", "tissue.py"), encoding="utf-8").read()
        self.assertIn("self.last_stretch = st", tsrc); self.assertIn("fx.grasp_ok", tsrc); self.assertIn("fx.force", tsrc)


# ------------------------------------------------------------------------------------------------ 5. metricas uniformes
class MetricasUniformesTest(unittest.TestCase):
    def test_economia_filtra_temblor_saltos_y_perdidas(self):
        m = MetricasUniformes("drill_energia", field_m=FIELD)
        t = 0.0
        p = np.array([0.05, 0.03, 0.0])
        m.update(t, {L: tl(p)})
        for i in range(10):                                                  # 10 x 2 mm = 2 cm
            t += DT; m.update(t, {L: tl(p + [0.002 * (i + 1), 0, 0])})
        for i in range(5):                                                   # temblor 0,3 mm: no suma
            t += DT; m.update(t, {L: tl(p + [0.02 + 0.0003 * (i % 2), 0, 0])})
        t += DT; m.update(t, {L: tl(p + [0.07, 0, 0])})                      # salto de 50 mm: no suma
        t += DT; m.update(t, {L: tl(p + [0.07, 0, 0])}, lost={L: 1})        # perdida (lost=1): no suma
        self.assertAlmostEqual(m.report()["economia_izq_cm"], 2.0, places=1)
        self.assertEqual(m.report()["economia_der_cm"], 0.0)

    def test_colision_con_histeresis(self):
        m = MetricasUniformes("x")
        self.assertAlmostEqual(m.umbral_entrada(), 0.005); self.assertAlmostEqual(m.umbral_rearme(), 0.009)
        seq = [0.02, 0.004, 0.003, 0.006, 0.004, 0.008, 0.0045, 0.010, 0.004]      # rearma solo con > 9 mm
        for i, d in enumerate(seq):
            ev = m.update(i * DT, {L: tl([0, 0, 0]), R: tl([d, 0, 0])})
        self.assertEqual(m.colisiones, 2)

    def test_tension_fuera_de_campo_y_dt_clamp(self):
        m = MetricasUniformes("drill_esponja", field_m=FIELD)
        m.update(0.0, {L: tl([0.05, 0.03, 0])}, tension=True)
        m.update(0.5, {L: tl([0.05, 0.03, 0])}, tension=True)               # dt 0,5 s -> 0,3 (clamp)
        m.update(0.6, {L: tl([0.05, 0.03, 0])}, tension=False)
        m.update(0.7, {L: tl([0.05, 0.03, 0])}, tension=True)
        self.assertEqual(m.tension_eventos, 2); self.assertAlmostEqual(m.tension_s, 0.3 + 0.1, places=6)
        m.update(0.8, {})                                                    # la mano vista desaparece -> fuera de campo
        m.update(0.9, {})
        m.update(1.0, {L: tl([0.3, 0.03, 0])})                               # punta fuera del campo
        m.update(1.1, {L: tl([0.05, 0.03, 0])})
        self.assertEqual(m.fuera_eventos, 1); self.assertAlmostEqual(m.fuera_s, 0.3, places=6)

    def test_pesos_cero_en_legacy(self):
        for legacy in ("pelvis", "colecistectomia", "drill_posicion", "drill_corte", "anastomosis"):
            self.assertTrue(all(v == 0.0 for v in pesos_de(legacy).values()), legacy)
            m = MetricasUniformes(legacy); m.colisiones = 9; m.tension_s = 10; m.fuera_s = 10
            self.assertEqual(m.penalizacion(), 0.0)
        m = MetricasUniformes("drill_energia"); m.colisiones = 2; m.tension_s = 1.0
        self.assertAlmostEqual(m.penalizacion(), 2 * 2.0 + 1.0)
        self.assertEqual(pesos_de("drill_energia", {"pesos": {"drill_energia": {"colisiones_pinzas": 0}}})["colisiones_pinzas"], 0.0)
        cj = json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["sim3d_gpu"]["metricas_uniformes"]
        self.assertEqual(set(cj["pesos"]), {"drill_energia", "drill_esponja"})

    def test_columnas_al_final_de_los_csv(self):
        P1 = [c for c in scoring.COLUMNS if c.startswith("p1_")]   # 1.3.64: p1_* (Anat) despues, al final
        self.assertEqual(scoring.COLUMNS[-len(COLUMNAS) - len(P1):-len(P1) or None], COLUMNAS); self.assertEqual(ent.COLUMNS[-len(COLUMNAS):], COLUMNAS)
        self.assertEqual(scoring.COLUMNS[:30][-1], "fps"); self.assertEqual(ent.COLUMNS[16], "version")

    def test_csv_entrenamiento_antiguo_se_actualiza_sin_descolocar(self):
        old = ent.COLUMNS[:ent.COLUMNS.index("version") + 1]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "entrenamiento.csv")
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";"); w.writerow(old)
                w.writerow(["2026-12-01 10:00", "OG", "drill_corte", "residente", "si", "33,5", "1", "70", "2", "1", "1",
                            "10", "20", "30", "", "", "1.3.50"])
            rep = {"drill": "drill_energia", "dificultad": "estudiante", "completado": True, "tiempo_s": 10, "errores": 0,
                   "puntuacion": 90, "estrellas": 3, "objetivos": 1, "objetivos_total": 1, "recorrido_mm": {},
                   "metricas_uniformes": {"economia_izq_cm": 12.5, "colisiones_pinzas": 2, "penalizacion_uniforme": 4.0}}
            ent.append_csv(ent.row_from_report(rep, "OG", "1.3.51"), p)
            rows = ent.read_csv(p)
            self.assertEqual(rows[0]["drill"], "drill_corte"); self.assertEqual(rows[0]["tiempo_s"], "33,5")
            self.assertEqual(rows[0]["economia_izq_cm"], ""); self.assertEqual(rows[1]["colisiones_pinzas"], "2")
            self.assertEqual(rows[1]["economia_izq_cm"], "12,5")
            with open(p, encoding="utf-8-sig", newline="") as f:
                self.assertEqual(next(csv.reader(f, delimiter=";")), ent.COLUMNS)
            back = [r for r in rows if not r.get("_grant")]
            self.assertEqual(ent.best(back, "OG", "drill_corte")["puntuacion"], 70)      # parsers existentes intactos

    def test_progreso_csv_con_metricas(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "progreso.csv")
            old = scoring.COLUMNS[:scoring.COLUMNS.index("alumno") + 1]
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";"); w.writerow(old); w.writerow(["2026-11-01", "pelvis"] + [""] * (len(old) - 2))
            row = {c: "" for c in scoring.COLUMNS}; row.update(procedimiento="vats", colisiones_pinzas=3, fuera_campo_s=1.5)
            scoring.append_csv(row, p)
            with open(p, encoding="utf-8-sig", newline="") as f:
                rec = list(csv.reader(f, delimiter=";"))
            self.assertEqual(rec[0], scoring.COLUMNS); self.assertEqual(rec[1][1], "pelvis")
            data = dict(zip(rec[0], rec[2])); self.assertEqual(data["colisiones_pinzas"], "3"); self.assertEqual(data["fuera_campo_s"], "1,5")


# ------------------------------------------------------------------------------------------------ 6. Vessel Energy
def run_model(m, tools, secs, t0):
    t = t0
    for _ in range(int(round(secs * 60))):
        t += DT; m.update(t, tools)
    return t


class VesselEnergyTest(unittest.TestCase):
    def model(self, **p):
        v = Vessel("v", [0.0, 0.0, 0.0], [0.08, 0.0, 0.0], 0.002)
        q = FxQueue(min_gap_s=0.0)
        return v, VesselEnergyModel([v], 0.0, ((-0.01, -0.02), (0.09, 0.02)), 0.002, {"separacion_sellos_mm": 6, **p}, q), q

    def test_sellado_bipolar_progresivo_aplana_y_cambia_color(self):
        v, m, q = self.model()
        p = [0.03, 0.0, 0.0]; k = v.locate(p)[2]
        t = run_model(m, {L: tl(p, "CERRADA", True, "bipolar")}, 0.5, 0.0)
        self.assertTrue(0.3 < v.segs[k].sealed < 0.7)                                      # progresivo
        self.assertTrue(m.indic[L]["seal"])
        t = run_model(m, {L: tl(p, "CERRADA", True, "bipolar")}, 0.55, t)
        self.assertGreaterEqual(v.segs[k].sealed, SELLADO_OK)                             # ~1,0 s en Max
        self.assertAlmostEqual(v.segs[k].r_curr, 0.002 * (1 - APLANAMIENTO * v.segs[k].sealed))
        self.assertGreater(v.segs[k].color()[2], 0.8)                                     # blanco
        self.assertGreater(q.counts.get("bipolar", 0), 0)                                 # arco azul
        self.assertFalse(v.segs[k].cut)
        m.update(t + DT, {L: tl(p, "ABIERTA", False, "bipolar")})
        self.assertFalse(m.indic[L]["seal"])

    def test_modo_min_mas_lento(self):
        v, m, _ = self.model(); k = v.locate([0.03, 0, 0])[2]
        run_model(m, {L: {**tl([0.03, 0, 0], "CERRADA", True, "bipolar"), "modo_energia": "Min"}}, 1.0, 0.0)
        self.assertTrue(0.6 < v.segs[k].sealed < 0.75)                                    # Min ~1,5 s

    def test_corte_limpio_entre_dos_sellos(self):
        v, m, _ = self.model()
        t = run_model(m, {L: tl([0.030, 0, 0], "CERRADA", True, "bipolar")}, 1.05, 0.0)
        t = run_model(m, {L: tl([0.045, 0, 0], "CERRADA", True, "bipolar")}, 1.05, t)
        m.update(t + DT, {R: tl([0.0375, 0, 0], "ABIERTA", False, "tijera")})
        m.update(t + 2 * DT, {R: tl([0.0375, 0, 0], "CERRADA", False, "tijera")})
        self.assertEqual(m.cortes_limpios, 1); self.assertEqual(len(m.bleeds), 0)
        self.assertEqual(m.divided_clean(), 1); self.assertEqual(m.complicaciones, [])

    def test_sellos_poco_separados_no_dan_corte_limpio(self):
        v, m, _ = self.model(separacion_sellos_mm=20)
        t = run_model(m, {L: tl([0.030, 0, 0], "CERRADA", True, "bipolar")}, 1.05, 0.0)
        t = run_model(m, {L: tl([0.042, 0, 0], "CERRADA", True, "bipolar")}, 1.05, t)
        self.assertEqual(len(v.seal_zones()), 2)
        s_mid = 0.036
        self.assertFalse(m.cut_clean_at(v, s_mid))                                         # ~12 mm < 20 mm minimos
        m.update(t + DT, {R: tl([s_mid, 0, 0], "ABIERTA", False, "tijera")})
        m.update(t + 2 * DT, {R: tl([s_mid, 0, 0], "CERRADA", False, "tijera")})
        self.assertEqual(m.cortes_sangrantes, 1); self.assertEqual(len(m.active_bleeds()), 1)

    def test_corte_sin_sellar_sangrado_pulsatil_y_coagulacion(self):
        v, m, q = self.model()
        p = [0.05, 0.0, 0.0]
        m.update(DT, {R: tl(p, "ABIERTA", False, "tijera")}); m.update(2 * DT, {R: tl(p, "CERRADA", False, "tijera")})
        self.assertEqual(len(m.active_bleeds()), 1); self.assertEqual(m.cortes_sangrantes, 1)
        self.assertEqual(m.complicaciones[0]["tipo"], "sangrado_arterial"); self.assertIsNone(m.complicaciones[0]["controlado_t"])
        b = m.bleeds[0]
        flows = [b.flow(b.t0 + i / 120) for i in range(120)]
        self.assertGreater(max(flows) - min(flows), 0.5)                                   # pulsatil
        t = run_model(m, {R: tl([0.07, 0.01, 0.0], "ABIERTA", False, "tijera")}, 1.0, 2 * DT)
        self.assertGreater(m.pool_ml(), 0.5)                                               # se acumula
        ml = m.pool_ml()
        m.update(t + DT, {L: tl([0.051, 0.001, 0.0], "CERRADA", True, "bipolar")})        # coagula el munon: al instante
        self.assertEqual(len(m.active_bleeds()), 0); self.assertIsNotNone(m.complicaciones[0]["controlado_t"])
        run_model(m, {}, 1.0, t + DT)
        self.assertAlmostEqual(m.pool_ml(), ml, places=1)                                  # deja de crecer
        self.assertGreater(q.counts.get("bleed", 0), 0); self.assertGreater(q.counts.get("coag", 0), 0)
        self.assertEqual(m.divided_clean(), 1)

    def test_monopolar_vaporiza_fascia_y_lesiona_vaso_sin_sellar(self):
        v, m, q = self.model()
        f0 = float(m.fascia.sum())
        m.update(DT, {L: tl([0.03, 0.012, 0.0], "ABIERTA", True, "monopolar")})          # lejos del vaso
        self.assertLess(float(m.fascia.sum()), f0); self.assertGreater(q.counts.get("mono", 0), 0)
        self.assertEqual(m.lesiones, 0)
        m.update(2 * DT, {L: tl([0.06, 0.0, 0.0], "ABIERTA", True, "monopolar")})        # fascia encima: la vaporiza
        self.assertEqual(m.lesiones, 0)
        m.update(3 * DT, {L: tl([0.06, 0.0, 0.0], "ABIERTA", True, "monopolar")})        # ya sin fascia: lesiona
        self.assertEqual(m.lesiones, 1); self.assertEqual(len(m.active_bleeds()), 1)

    def test_bipolar_sigue_y_acciona_cuchilla(self):
        v, m, _ = self.model()
        run_model(m, {L: tl([0.03, 0, 0], "CERRADA", True, "bipolar")}, 1.5, 0.0)
        self.assertEqual(m.cortes_limpios, 1); self.assertEqual(len(m.bleeds), 0)

    def test_drill_energia_registrado_y_completa(self):
        self.assertIn("drill_energia", ent.drill_ids()); self.assertEqual(ent.meta("drill_energia")["key"], "W")
        d = ent.make_drill("drill_energia", "residente", FIELD, Z0)
        self.assertEqual(d.total(), 2); self.assertTrue(d.model.need_clear)
        d = ent.make_drill("drill_energia", "estudiante", FIELD, Z0)
        v = d.vessels[0]; pa = v.a + 0.4 * (v.b - v.a); pb = v.a + 0.6 * (v.b - v.a)
        t = 0.0
        for q in (pa, pb):
            for _ in range(62):
                t += DT; d.update(t, {L: tl(q, "CERRADA", True)})                      # rol sugerido IZQ = bipolar
            t += DT; d.update(t, {L: tl(q, "ABIERTA")})
        pm = 0.5 * (pa + pb)
        for jaw in ("ABIERTA", "CERRADA"):
            t += DT; d.update(t, {R: tl(pm, jaw)})                                       # DER = tijera
        self.assertTrue(d.completed()); self.assertEqual(d.errors, 0); self.assertEqual(d.stars(), 3)
        d.penal_uniforme = 30.0; self.assertLess(d.score(), 85)                          # penalizacion uniforme resta
        img = np.zeros((480, 680, 3), np.uint8)
        d.draw(img, lambda P: (np.asarray(P)[:, :2] * 6000 + 40, np.full(len(P), 6000.0)))
        self.assertGreater(int(img.any(axis=2).sum()), 500)
        self.assertIn("energia", d.report())


# ------------------------------------------------------------------------------------------------ 7. Esponja movil
class MobileSpongeTest(unittest.TestCase):
    def sp(self):
        return MobileSponge([0.05, 0.035], (0.05, 0.035), 0.008, 0.0)

    def test_mu_k_y_nodos_base(self):
        s = self.sp(); self.assertAlmostEqual(s.mu_k, 0.75 * s.mu_s)
        self.assertTrue(np.all(s.base_w == 0))
        s.pos += [0.01, 0.0]; s.yaw = 0.3
        B = s.base_nodes()
        self.assertTrue(np.allclose(B, s.pos[None] + s.local @ np.array([[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]]).T))

    def test_stick_con_empuje_lento(self):
        s = self.sp(); p = np.array([0.05, 0.035, 0.0])
        for i in range(60):                                                  # 1 mm/s: no vence la friccion estatica
            s.step({R: tl(p + [0.001 * i / 60, 0, 0])}, DT)
        self.assertLess(np.linalg.norm(s.pos - s.pos0), 1e-9); self.assertFalse(s.slipping)

    def test_slip_desplaza_y_rota_sin_contratraccion(self):
        s = self.sp(); p = np.array([0.065, 0.045, 0.0])                   # fuera del centro -> par
        for i in range(30):                                                  # 6 cm/s
            s.step({R: tl(p + [0.0, -0.001 * i, 0], "ABIERTA")}, DT)
        d, g = s.displacement()
        self.assertGreater(d, 0.004); self.assertGreater(g, 1.0)
        for _ in range(60):                                                  # suelta: la friccion cinetica la frena y se pega
            s.step({}, DT)
        self.assertLess(np.linalg.norm(s.vel), 1e-6); self.assertEqual(s.omega, 0.0)
        B = s.base_nodes(); self.assertTrue(np.allclose(s.top[:, :2], B))

    def test_contratraccion_la_sujeta(self):
        s = self.sp(); hold = np.array([0.05 - 0.023, 0.035, 0.0]); p = np.array([0.055, 0.035, 0.0])
        s.step({L: tl(hold, "CERRADA")}, DT)
        self.assertIn(L, s.holds)
        for i in range(30):
            s.step({L: tl(hold, "CERRADA"), R: tl(p + [0.0004 * i, 0, 0], "CERRADA")}, DT)   # 2,4 cm/s, lejos del borde
        self.assertLess(s.displacement()[0], 0.0005)
        self.assertNotIn(R, s.holds)                                         # el centro no es borde: no agarra
        for i in range(30):                                                  # la mano que sujeta arrastra la esponja
            s.step({L: tl(hold + [0.0005 * i, 0, 0], "CERRADA")}, DT)
        self.assertGreater(s.displacement()[0], 0.008)

    def test_drill_esponja(self):
        self.assertIn("drill_esponja", ent.drill_ids()); self.assertEqual(ent.meta("drill_esponja")["key"], "X")
        d = ent.make_drill("drill_esponja", "residente", FIELD, Z0)
        sp = d.sp; hold = np.array([*sp.to_world([-0.45 * sp.w, 0.35 * sp.h]), Z0])
        t = 0.0
        q = np.array([*sp.to_world(d.targets[0]), Z0])
        for _ in range(25):                                                  # sin contratraccion: no cuenta
            t += DT; d.update(t, {R: tl(q, "CERRADA")})
        self.assertEqual(d.done(), 0)
        t += DT; d.update(t, {L: tl(hold, "ABIERTA")}); t += DT; d.update(t, {L: tl(hold, "CERRADA")})
        for k, tg in enumerate(d.targets):
            q = np.array([*sp.to_world(tg), Z0])
            for _ in range(24):
                t += DT; d.update(t, {L: tl(hold, "CERRADA"), R: tl(q, "CERRADA")})
            t += DT; d.update(t, {L: tl(hold, "CERRADA"), R: tl(q + [0, 0, 0.03], "CERRADA")})
        self.assertTrue(d.completed()); self.assertEqual(d.errors, 0)
        d2 = ent.make_drill("drill_esponja", "residente", FIELD, Z0); t = 0.0
        p = np.array([*d2.sp.pos, Z0])
        for i in range(40):                                                  # empuja sin sujetar -> se mueve -> error
            t += DT; d2.update(t, {R: tl(p + [0.0015 * i, 0, 0], "ABIERTA")})
        self.assertEqual(d2.err_kind.get("esponja_desplazada"), 1)
        img = np.zeros((480, 680, 3), np.uint8)
        d2.draw(img, lambda P: (np.asarray(P)[:, :2] * 6000 + 40, np.full(len(P), 6000.0)))
        self.assertGreater(int(img.any(axis=2).sum()), 500)


# ------------------------------------------------------------------------------------------------ 8. selector + Freeze + Hide UI
class InstrumentSelectorTest(unittest.TestCase):
    def test_roles_ciclo_y_teclas(self):
        s = InstrumentSelector()
        self.assertEqual(ROLES, ("grasper", "maryland", "tijera", "bipolar", "monopolar", "engrapadora", "succion"))
        self.assertEqual((s.role(L), s.role(R)), ("grasper", "maryland"))
        self.assertEqual(s.handle_key(ord("i")), "cycle_izq"); self.assertEqual(s.role(L), "maryland")
        self.assertEqual(s.handle_key(ord("I")), "cycle_der"); self.assertEqual(s.role(R), "tijera")
        for _ in range(len(ROLES)):
            s.cycle(L)
        self.assertEqual(s.role(L), "maryland")
        self.assertEqual(s.handle_key(ord("e")), "energia"); self.assertEqual(s.modo[L], "Min")
        self.assertIsNone(s.handle_key(ord("q")))
        s2 = InstrumentSelector({"roles": {L: "bipolar", R: "nada"}, "mano_asistente": R})
        self.assertEqual((s2.role(L), s2.role(R), s2.assist), ("bipolar", "maryland", R))

    def test_apply_role_y_freeze(self):
        s = InstrumentSelector(); s.set_role(R, "monopolar")
        tools = {L: tl([0.01, 0.02, 0.0], "CERRADA"), R: tl([0.05, 0.02, 0.0], "ABIERTA", True)}
        out = s.apply(tools)
        self.assertEqual(out[R]["role"], "monopolar"); self.assertEqual(out[R]["energia"], "mono"); self.assertEqual(out[L]["energia"], None)
        self.assertNotIn("role", tools[L])                                  # no muta la entrada
        self.assertEqual(s.handle_key(ord("f"), out), "freeze_asist"); self.assertIn(L, s.frozen)
        moved = {R: tl([0.06, 0.03, 0.0])}                                  # la pinza IZQ real se suelta / desaparece
        out2 = s.apply(moved)
        self.assertTrue(np.allclose(out2[L]["pos"], [0.01, 0.02, 0.0])); self.assertEqual(out2[L]["jaw"], "CERRADA")
        self.assertFalse(out2[L]["cautery"]); self.assertTrue(out2[L]["frozen"])
        out3 = s.apply({L: tl([0.09, 0.0, 0.0], "ABIERTA")})
        self.assertTrue(np.allclose(out3[L]["pos"], [0.01, 0.02, 0.0]))     # sigue congelada hasta desactivar
        s.handle_key(ord("f")); self.assertNotIn(L, s.frozen)
        self.assertTrue(np.allclose(s.apply({L: tl([0.09, 0.0, 0.0])})[L]["pos"], [0.09, 0.0, 0.0]))
        self.assertFalse(s.toggle_freeze(R, {}))                            # sin punta no congela

    def test_hide_ui_barra_y_clic(self):
        s = InstrumentSelector()
        hits = s.layout(1280, 720); acts = [h[0] for h in hits]
        self.assertEqual(acts.count("cycle"), 2); self.assertEqual(acts.count("freeze"), 2); self.assertIn("hide_ui", acts)
        x0, y0, x1, y1 = next(h[2] for h in hits if h[0] == "cycle" and h[1] == R)
        self.assertEqual(s.click((x0 + x1) // 2, (y0 + y1) // 2, 1280, 720), "cycle"); self.assertEqual(s.role(R), "tijera")
        self.assertIsNone(s.click(10, 10, 1280, 720))
        img = np.zeros((720, 1280, 3), np.uint8); self.assertGreaterEqual(s.draw_bar(img), 5); self.assertTrue(img[600:].any())
        s.set_role(L, "bipolar"); s.set_indicators({L: {"seal": True}})
        img = np.zeros((720, 1280, 4), np.uint8); self.assertGreaterEqual(s.draw_bar(img, rgba=True), 7)
        k0 = s.bar_key(1280, 720)
        self.assertEqual(s.handle_key(ord("H")), "hide_ui"); self.assertTrue(s.hide_ui); self.assertNotEqual(s.bar_key(1280, 720), k0)
        self.assertEqual([h[0] for h in s.layout(1280, 720)], ["hide_ui"])

    def test_integracion_app3d(self):
        from endotrainer.sim3d import app3d as A
        ins = InstrumentSelector()
        sim = SimpleNamespace(instr=ins, _last_tools={})
        out = A.Sim3D._instr_apply(sim, {L: tl([0, 0, 0], "CERRADA")}, 0.0)
        self.assertEqual(out[L]["role"], "grasper"); self.assertIs(sim._last_tools, out)
        for k, act in ((ord("i"), "maryland"), (ord("I"), "tijera")):
            self.assertIsNone(A._handle_key(sim, k, None, {}, lambda: None, None))
        self.assertEqual((ins.role(L), ins.role(R)), ("maryland", "tijera"))
        A._handle_key(sim, ord("f"), None, {}, lambda: None, None); self.assertIn(L, ins.frozen)
        A._handle_key(sim, ord("H"), None, {}, lambda: None, None); self.assertTrue(ins.hide_ui)
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn("UI oculta (H = mostrar)", src); self.assertIn("sim.instr.click(x, y", src)
        self.assertIn("self._metricas_tick(t_sim, tools)", src); self.assertIn("overlay_v1351", src)

    def test_metricas_tick_y_penalizacion_solo_drills_nuevos(self):
        from endotrainer.sim3d import app3d as A
        drill = ent.make_drill("drill_energia", "estudiante", FIELD, Z0)
        legacy = ent.make_drill("drill_corte", "estudiante", FIELD, Z0)
        for d, proc in ((drill, "drill_energia"), (legacy, "drill_corte")):
            sim = SimpleNamespace(metricas=MetricasUniformes(proc, field_m=FIELD), tissue=SimpleNamespace(drill=d, t=0.0),
                                  c={"tear": {"warn_stretch": 1.6}}, fx=FxQueue(), instr=InstrumentSelector())
            sim.fx_queue = lambda s=sim: A.Sim3D.fx_queue(s)
            for i, dd in enumerate((0.02, 0.003, 0.02, 0.003)):
                A.Sim3D._metricas_tick(sim, i * DT, {L: tl([0.05, 0.03, 0]), R: tl([0.05 + dd, 0.03, 0])})
            self.assertEqual(sim.metricas.colisiones, 2)
            if proc == "drill_energia":
                self.assertAlmostEqual(d.penal_uniforme, 4.0); self.assertGreater(d.fxq.counts.get("collision", 0), 0)
            else:
                self.assertFalse(hasattr(d, "penal_uniforme"))

    def test_pinza_virtual_sigue_apagada(self):
        e = open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read()
        self.assertIn("pinza_virtual: false", e)
        from endotrainer.sim3d import app3d as A
        self.assertEqual(A.ADAPT_MIN_FRAC, 0.7)


class VersionYDocs(unittest.TestCase):
    def _read(self, rel):
        return open(os.path.join(ROOT, rel), encoding="utf-8").read()

    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.75")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.75")
        for rel in ("README.md", "FEATURES.md"):
            self.assertIn("1.3.51", self._read(rel), rel)
        e = self._read("config.yaml.example")
        for k in ("instrumentos:", "mapa_tension: true", "metricas_uniformes:"):
            self.assertIn(k, e)
        src = self._read("main3d.py"); bat = open(os.path.join(ROOT, "run3d_windows.bat"), "rb").read().decode("ascii")
        for d in ("drill_energia", "drill_esponja"):
            self.assertIn(f'"{d}"', src); self.assertIn(d, bat)


if __name__ == "__main__":
    unittest.main()
