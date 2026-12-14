"""1.3.58: objetos BLANDOS en los drills (peticion de Oswaldo tras probar la 1.3.57, 13 dic 2026):
transferencia = pelota que se aplasta con el cierre y rebota, clipaje = vaso manipulable con clip que se cierra con la
mordaza (y solo donde estan las mordazas), corte = gasa que se tensa y se corta solo con tijeretazos reales (abrir -> cerrar).
Logica pura (sin taichi ni GL), salvo la comprobacion de app3d._cierre_continuo con un objeto minimo."""
import json, os, time, unittest
from types import SimpleNamespace

import numpy as np

from endotrainer.sim3d import entrenamiento as ent
from endotrainer.sim3d.blandos_drill import BolaBlanda, TelaCorte, VasoBlando, icosphere

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L, R = "izquierda", "derecha"
O, C = ent.OPEN, ent.CLOSED
FIELD, Z0 = (0.1, 0.07), 0.008
DT = 1 / 60


def tool(xy, jaw=O, dz=0.0, cierre=None, caut=False):
    t = {"pos": np.array([xy[0], xy[1], Z0 + dz]), "jaw": jaw, "cautery": caut}
    if cierre is not None:
        t["cierre"] = cierre
    return t


class Clock:
    def __init__(self, d, fis=True):
        self.d, self.t, self.fis = d, 0.0, fis

    def step(self, tools, n=1):
        for _ in range(n):
            self.d.update(self.t, tools)
            if self.fis:
                self.d.fisica(self.t)
            self.t += DT


class Base(unittest.TestCase):
    def setUp(self):
        ent.set_local(None)

    def tearDown(self):
        ent.set_local(None)


def proj_cenital(P):
    P = np.asarray(P, float).reshape(-1, 3)
    z = 0.25 - P[:, 2]
    return np.stack([3000 * P[:, 0] / z * 0.25 + 50, 3000 * P[:, 1] / z * 0.25 + 50], 1), 750 / z


class Cuerpos(unittest.TestCase):
    def test_icosfera_cerrada_y_hacia_fuera(self):
        V, F = icosphere(2)
        self.assertEqual((len(V), len(F)), (162, 320))
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.assertTrue(np.all((n * V[F].mean(1)).sum(1) > 0))

    def test_pelota_se_aplasta_conserva_volumen_y_rebota(self):
        b = BolaBlanda((0.02, 0.03), Z0, 0.005, compresion=0.4)
        c = np.array([0.02, 0.03, Z0 + 0.015]); a = np.array([1.0, 0.0, 0.0])
        for i in range(40):
            b.step((0.02, 0.03), (c, a, min(1.0, i / 15)))
        ext = np.ptp(b.x, axis=0)
        self.assertLess(ext[0], 0.0065)                           # aplastada a lo largo del eje de cierre (10 mm -> 6 mm)
        self.assertGreater(ext[1], 0.0102)                        # abomba hacia los lados
        self.assertAlmostEqual(b._vol(b.x) / b.V0, 1.0, delta=0.1)
        self.assertLess(np.linalg.norm(b.centro() - c), 0.0015)   # sigue a la punta
        for _ in range(120):
            b.step((0.02, 0.03), None)
        ext = np.ptp(b.x, axis=0)
        self.assertTrue(np.all(np.abs(ext - 0.010) < 0.0008), ext)  # recupera la forma
        self.assertAlmostEqual(b.centro()[2], Z0 + 0.005, delta=0.0008)   # apoyada en la almohadilla
        self.assertFalse(b.step((0.02, 0.03), None) and b.dormida < 20)   # duerme en reposo (coste ~0)

    def test_vaso_empujado_vuelve_y_extremos_fijos(self):
        v = VasoBlando((0.012, 0.035), (0.088, 0.035), Z0)
        k = v.n // 2
        for _ in range(30):
            v.step({}, [((0.05, 0.0365), 0.0015)])
        self.assertGreater(abs(v.cur.x[k, 1] - 0.035), 0.0015)
        np.testing.assert_allclose(v.cur.x[0], v.rest[0]); np.testing.assert_allclose(v.cur.x[-1], v.rest[-1])
        for _ in range(240):
            v.step({}, [])
        self.assertLess(float(np.abs(v.cur.x - v.rest).max()), 0.0005)

    def test_gasa_corte_quita_aristas_del_sector(self):
        t = TelaCorte((0.05, 0.035), 0.022, 0.064, 0.064, Z0, 36)
        n0 = int(t.alive.sum())
        t.cortar([0, 1])
        self.assertLess(int(t.alive.sum()), n0)
        self.assertTrue(np.all(t.sector[~t.alive] <= 1)); self.assertFalse(t.tri_alive.all())


class GasaTranslucida(Base):
    def test_gasa_no_tapa_la_pinza_real(self):
        """La capa del drill no tiene oclusor: la gasa es translucida (tela_opacidad 0,45) y deja ver la camara."""
        from endotrainer.sim3d.blandos_drill import fill_translucido
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0)
        self.assertAlmostEqual(d.tela.opacidad, 0.45)
        img = np.zeros((40, 40, 3), np.uint8); img[:] = (0, 0, 200)
        tri = np.array([[[2.0, 2.0], [38.0, 2.0], [2.0, 38.0]]])
        fill_translucido(img, tri, np.array([[200.0, 200.0, 200.0]]), False, 0.45)
        px = img[8, 8].astype(int)
        self.assertGreater(px[2], 100)          # el fondo (rojo) sigue viendose
        self.assertGreater(px[0], 60)           # y la gasa tambien


class Transferencia(Base):
    def _guion(self, d, c):
        o = d.obj[0]; g = d.goals[0]; mid = d.xy(0.5, 0.5)
        c.step({L: tool(o["xy"], O)}, 1); c.step({L: tool(o["xy"], C)}, 1)
        c.step({L: tool(mid, C, dz=0.01), R: tool(mid, O, dz=0.01)}, 2)
        c.step({L: tool(mid, C, dz=0.01), R: tool(mid, C, dz=0.01)}, 2)
        c.step({L: tool(d.xy(0.3, 0.95), O), R: tool(g, C)}, 2)
        c.step({R: tool(g, O)}, 10)
        return (o["state"], d.transfers, d.errors, d.done())

    def test_la_pelota_no_cambia_la_logica(self):
        a = ent.make_drill("drill_transferencia", "estudiante", FIELD, Z0)
        ent.set_local({"drills": {"drill_transferencia": {"comun": {"bola": False}}}})
        b = ent.make_drill("drill_transferencia", "estudiante", FIELD, Z0)
        self.assertTrue(a.bolas); self.assertFalse(b.bolas)
        self.assertEqual(self._guion(a, Clock(a)), self._guion(b, Clock(b, fis=False)))
        self.assertEqual(self._guion(a, Clock(a))[0], "en_diana")

    def test_pelota_llevada_aplastada_segun_el_cierre(self):
        d = ent.make_drill("drill_transferencia", "estudiante", FIELD, Z0); c = Clock(d)
        o = d.obj[0]; xy = o["xy"].copy(); b = d.bolas[0]
        c.step({L: tool(xy, O)}, 2); c.step({L: tool(xy, C, cierre=0.7)}, 30)
        a1 = b.aplaste
        c.step({L: tool(xy, C, cierre=1.0)}, 30)
        self.assertEqual(o["state"], "llevada")
        self.assertGreater(b.aplaste, a1); self.assertGreater(b.aplaste, 0.3)
        k0 = d.draw_key(); c.step({L: tool(xy + np.array([0.004, 0.0]), C, cierre=1.0)}, 3)
        self.assertNotEqual(d.draw_key(), k0)                    # la capa se rehace mientras la pelota se mueve
        img = np.zeros((200, 400, 3), np.uint8); d.draw(img, proj_cenital)
        self.assertGreater(int((img.sum(2) > 0).sum()), 200)

    def test_rampa_de_cierre_visual(self):
        d = ent.make_drill("drill_transferencia", "estudiante", FIELD, Z0); c = Clock(d)
        p = d.xy(0.5, 0.5)
        c.step({L: tool(p, O)}, 1); c.step({L: tool(p, C)}, 3)
        self.assertTrue(0.1 < d.cierre(L) < 0.6)                  # binario (raton/guion): se ve cerrarse en ~0,15 s
        c.step({L: tool(p, C)}, 10)
        self.assertAlmostEqual(d.cierre(L), 1.0)
        c.step({L: tool(p, O, cierre=0.5)}, 20)
        self.assertAlmostEqual(d.cierre(L), 0.5, delta=1e-6)      # continuo (app3d): sigue la apertura medida


class Clipaje(Base):
    def test_clip_se_cierra_con_la_mordaza_y_solo_donde_esta(self):
        d = ent.make_drill("drill_clipaje", "estudiante", FIELD, Z0); c = Clock(d)
        z = d.a + d.zones[0] * (d.b - d.a)
        c.step({R: tool(z, O)}, 2)
        self.assertIn(R, d._forma)                               # clip ABIERTO visible en la punta junto al vaso
        c.step({R: tool(z, O, cierre=0.55)}, 10)
        k = d._forma[R]
        self.assertGreater(d.vaso.pinch[k], 0.1); self.assertEqual(d.clips, [])   # cerrandose: pellizca, aun no puesto
        c.step({R: tool(z, C)}, 30)
        self.assertEqual(d.done(), 1)
        s = d.clips[0][0]
        self.assertLess(abs(s - d.zones[0]) * d.vaso.L, 0.003)  # donde estaban las mordazas
        lejos = d.a + 0.5 * (d.b - d.a) + np.array([0.0, 0.012])
        c.step({R: tool(lejos, O)}, 2); c.step({R: tool(lejos, C)}, 40)
        self.assertEqual(len(d.clips), 1)                        # lejos del vaso: no aparece ningun clip

    def test_la_otra_pinza_sujeta_y_mueve_el_vaso(self):
        d = ent.make_drill("drill_clipaje", "estudiante", FIELD, Z0); c = Clock(d)
        g = d.a + 0.5 * (d.b - d.a)
        c.step({L: tool(g, O)}, 2); c.step({L: tool(g, C)}, 2)
        self.assertIn(L, d._agarre)
        for i in range(30):
            c.step({L: tool(g + np.array([0.0, -0.0003 * i]), C, dz=0.0003 * i)}, 1)
        k = d._agarre[L]["k"]
        self.assertGreater(abs(d.vaso.cur.x[k, 1] - 0.035), 0.005)    # traccionado
        self.assertGreater(d.vaso.cur.x[k, 2], d.vaso.zc + 0.002)      # levantado
        self.assertEqual(d.clips, []); self.assertEqual(d.errors, 0)   # sujetar NO pone clips
        c.step({L: tool(g, O)}, 2)
        self.assertNotIn(L, d._agarre)

    def test_punta_cerrada_empuja_abierta_no(self):
        d = ent.make_drill("drill_clipaje", "estudiante", FIELD, Z0); c = Clock(d)
        p = d.a + 0.5 * (d.b - d.a) + np.array([0.0, 0.002])
        k = d.vaso.n // 2
        c.step({L: tool(p, O)}, 1); c.step({L: tool(p + np.array([0.0, 0.006]), O)}, 1)  # abierta cerca: sin agarre
        c.step({L: tool(p + np.array([0.0, 0.006]), C)}, 2)                               # se cierra lejos del vaso
        c.step({L: tool(p, C)}, 20)                                                        # y empuja: se aparta
        self.assertGreater(abs(d.vaso.cur.x[k, 1] - 0.035), 0.001)

    def test_vaso_blando_off_y_cualquiera(self):
        ent.set_local({"drills": {"drill_clipaje": {"comun": {"vaso_blando": False, "mano_clip": "cualquiera"}}}})
        d = ent.make_drill("drill_clipaje", "estudiante", FIELD, Z0); c = Clock(d)
        z = d.a + d.zones[0] * (d.b - d.a)
        self.assertIsNone(d.vaso)
        c.step({L: tool(z, O)}, 1); c.step({L: tool(z, C)}, 40)
        self.assertEqual(d.done(), 1)


class Corte(Base):
    def _q(self, d, a):
        return d.c + d.R * np.array([np.cos(a), np.sin(a)])

    def test_cerrada_arrastrada_no_corta_y_avisa(self):
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        for k in range(108):
            c.step({R: tool(self._q(d, 2 * np.pi * k / 108), C)}, 1)
        self.assertEqual(d.done(), 0); self.assertIn("CERRADA no corta", d.msg or "")

    def test_tijeretazo_abrir_cerrar_corta_progresivamente(self):
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        q = self._q(d, 1.0)
        c.step({R: tool(q, O)}, 2)
        c.step({R: tool(q, O, cierre=0.6)}, 12)                   # medio cerrada: incision a medias
        self.assertIn(R, d.inc); p1 = d.inc[R][1]
        self.assertTrue(0.2 < p1 < 0.8, p1)
        c.step({R: tool(q, C)}, 12)
        self.assertEqual(d.snips, 1); self.assertGreater(sum(d.cut), 0)
        n1 = sum(d.cut)
        c.step({R: tool(q + np.array([0.0005, 0.0]), C)}, 12)    # sin reabrir: no hay otro corte
        self.assertEqual(sum(d.cut), n1)
        self.assertFalse(d.tela.alive[np.isin(d.tela.sector, np.nonzero(d.cut)[0])].any())   # la gasa se abre ahi

    def test_tijeretazos_completan_y_fuera_de_banda_es_desviacion(self):
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        out = d.c + np.array([d.R + d.band + 0.003, 0.0])
        c.step({R: tool(out, O)}, 2); c.step({R: tool(out, C)}, 12)
        self.assertEqual(d.err_kind.get("desviacion"), 1); self.assertEqual(d.done(), 0)
        for k in range(d.ns):
            q = self._q(d, 2 * np.pi * (k + 0.5) / d.ns)
            c.step({R: tool(q, O)}, 3); c.step({R: tool(q, C)}, 12)
        self.assertTrue(d.completed()); self.assertEqual(d.errors, 1)
        self.assertGreaterEqual(d.report()["cortes_tijera"], 35)        # 1 desviado + 34-35 hasta el 95 %

    def test_pinza_sujeta_y_tensa_la_gasa(self):
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        gp = d.c + np.array([0.0, -d.R - 0.006])
        c.step({L: tool(gp, O)}, 2); c.step({L: tool(gp, C)}, 2)
        self.assertIn(L, d._agarre)
        for i in range(30):
            c.step({L: tool(gp + np.array([0.0, -0.0003 * i]), C, dz=0.0004 * i)}, 1)
        self.assertGreater(float(d.tela.estiramiento_nodos().max()), 1.02)
        self.assertGreater(float(d.tela.x[:, 2].max()), d.tela.zc + 0.004)
        self.assertEqual(d.done(), 0)

    def test_energia_sigue_igual(self):
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        for k in range(3 * d.ns):
            c.step({R: tool(self._q(d, 2 * np.pi * k / (3 * d.ns)), O, caut=True)}, 1)
        self.assertTrue(d.completed())

    def test_rol_tijera_del_selector(self):
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        q = self._q(d, 0.5)
        t_o = {**tool(q, O), "role": "tijera"}; t_c = {**tool(q, C), "role": "tijera"}
        c.step({L: t_o}, 2); c.step({L: t_c}, 12)
        self.assertEqual(d.snips, 1)                              # la izquierda con rol Tijera corta


class Rendimiento(Base):
    def test_fisica_y_dibujo_tiempo_real(self):
        for did in ("drill_transferencia", "drill_clipaje", "drill_corte"):
            d = ent.make_drill(did, "estudiante", FIELD, Z0); c = Clock(d)
            p = d.xy(0.5, 0.5) if did != "drill_transferencia" else d.obj[0]["xy"]
            if did == "drill_corte":
                p = d.c + np.array([0.0, -d.R - 0.006])
            c.step({L: tool(p, O)}, 2); c.step({L: tool(p, C)}, 2)
            ts = []
            for i in range(40):
                t0 = time.perf_counter(); c.step({L: tool(p + np.array([0.0, -0.0002 * i]), C, dz=0.0003 * i)}, 1)
                ts.append((time.perf_counter() - t0) * 1000)
            self.assertLess(float(np.percentile(ts, 50)), 8.0, did)   # box sin GPU; en la LOQ ~1-2 ms
            img = np.zeros((360, 640, 4), np.uint8); t0 = time.perf_counter(); d.draw(img, proj_cenital, rgba=True)
            self.assertLess((time.perf_counter() - t0) * 1000, 40.0, did)


class AppCierreContinuo(unittest.TestCase):
    def test_cierre_desde_apertura_y_umbrales(self):
        from endotrainer.sim3d.app3d import Sim3D
        g = SimpleNamespace(cfg={"calib_close_frac": 0.35, "calib_open_frac": 0.65}, thresholds_eff=lambda h: (0.135, 0.165))
        s = SimpleNamespace(grasp=g, _openings={L: 0.10, R: 0.20})          # C = 0,1  O = 0,2
        self.assertAlmostEqual(Sim3D._cierre_continuo(s, L), 1.0)
        self.assertAlmostEqual(Sim3D._cierre_continuo(s, R), 0.0)
        s._openings = {L: 0.15, R: None}
        self.assertAlmostEqual(Sim3D._cierre_continuo(s, L), 0.5)
        self.assertIsNone(Sim3D._cierre_continuo(s, R))


class Config(unittest.TestCase):
    def test_claves_nuevas_en_el_json_y_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.61")
        with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["version"], "1.3.61")
        dr = data["sim3d_gpu"]["entrenamiento"]["drills"]
        self.assertTrue(dr["drill_transferencia"]["comun"]["bola"])
        self.assertEqual(dr["drill_clipaje"]["comun"]["mano_clip"], "derecha")
        self.assertEqual(dr["drill_corte"]["comun"]["modo_mordaza"], "tijera")

    def test_constantes_protegidas(self):
        src = open(os.path.join(ROOT, "endotrainer", "sim3d", "blandos_drill.py"), encoding="utf-8").read()
        self.assertIn("DT = 1.0 / 60.0", src)
        app = open(os.path.join(ROOT, "endotrainer", "sim3d", "app3d.py"), encoding="utf-8").read()
        self.assertIn("dt = 1.0 / 60.0", app)
        self.assertIn('dt_["novis"] = True', app)                 # la pinza virtual sigue eliminada


if __name__ == "__main__":
    unittest.main()
