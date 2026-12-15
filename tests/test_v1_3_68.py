"""v1.3.68: Anat P1/P2 de la colecistectomia (banderas TODAS apagadas por defecto)."""
import copy
import unittest

import numpy as np

from endotrainer.sim3d import app3d, contexto as CX, scoring

try:
    from endotrainer.sim3d import backend
    import taichi  # noqa: F401
    HAS_TI = True
except Exception:  # pragma: no cover
    HAS_TI = False

CIST = "Conducto cístico (ligar tras CVS)"


ALL_OFF = {"cistico_oblicuo": False, "peritoneo": False, "duodeno_grasa": False, "alerta_traccion": False, "modo_tarea": False,
           "lecho": False, "fondo_fijo": False}          # 1.3.68 (2): las banderas aprobadas estan ENCENDIDAS por defecto; OFF = todas apagadas


def cfg_ctx(anat=None, extra=None, local=None):
    """anat: dict de banderas que se mezcla SOBRE todas apagadas (None = todas apagadas)."""
    cfg = app3d._merge(app3d.proc_cfg("colecistectomia"), extra or {})
    lc = dict(local or {})
    lc["contexto_anat"] = {**ALL_OFF, **(anat or {})}
    return CX.aplicar(cfg, "colecistectomia", lc)


def cfg_def(local=None):
    """Configuracion con los defectos de 1.3.68 (2)."""
    return CX.aplicar(app3d.proc_cfg("colecistectomia"), "colecistectomia", local)


class Banderas(unittest.TestCase):
    def test_defectos_aprobados_por_oswaldo(self):
        # 1.3.68 (2) (Oswaldo: "Dejalos encendidos para probarlos"): encendidas todas menos modo_tarea
        c = cfg_def()
        self.assertEqual(c["contexto_cfg"]["anat_p1_efectivo"], {**{k: True for k in CX.ANAT_P1_CLAVES}, "modo_tarea": False})
        self.assertTrue(c.get("layers")); self.assertIn("stretch_capa", c["tear"])
        self.assertTrue(c["vesicula"]["on"]); self.assertTrue(c["vesicula"]["fondo_fijo"])

    def test_todas_apagadas_explicito(self):
        c = cfg_ctx()
        self.assertEqual(c["contexto_cfg"]["anat_p1_efectivo"], {k: False for k in CX.ANAT_P1_CLAVES})
        self.assertFalse(c.get("layers")); self.assertNotIn("stretch_capa", c["tear"])

    def test_vesicula_apagada_explicita_y_contexto_off(self):
        c = cfg_def({"sim3d_gpu": {"vesicula": {"on": False}}})
        self.assertFalse(c["vesicula"]["on"])                                   # config.yaml explicito manda
        base = app3d.proc_cfg("colecistectomia")
        self.assertFalse(base["vesicula"]["on"])                                # sin contexto (golden): vesicula apagada

    def test_apagadas_cfg_identica(self):
        a = cfg_ctx(); b = cfg_ctx({"cistico_oblicuo": False, "peritoneo": "off", "claves_raras": True})
        for k in ("structures", "mobilization", "contexto", "tear", "colors", "layers"):
            self.assertEqual(a.get(k), b.get(k), k)

    def test_yaml_enciende_y_no_muta(self):
        base = app3d.proc_cfg("colecistectomia"); snap = copy.deepcopy(base)
        c = CX.aplicar(base, "colecistectomia", {"contexto_anat": {"peritoneo": "on"}})
        self.assertTrue(c["contexto_cfg"]["anat_p1_efectivo"]["peritoneo"]); self.assertTrue(c["layers"])
        self.assertEqual(base, snap)

    def test_sin_contexto_no_hace_nada(self):
        c = CX.aplicar(app3d.proc_cfg("pelvis"), "pelvis", {"contexto_anat": {"peritoneo": True}})
        self.assertNotIn("contexto_cfg", c)


class CisticoOblicuo(unittest.TestCase):
    def test_trazado_y_zonas(self):
        c0, c1 = cfg_ctx(), cfg_ctx({"cistico_oblicuo": True})
        s0 = [s for s in c0["structures"] if s["name"] == CIST][0]; s1 = [s for s in c1["structures"] if s["name"] == CIST][0]
        self.assertEqual(s1["pts"][0], [0.026, 0.05, 0.007]); self.assertEqual(s1["pts"][-1], s0["pts"][-1])
        self.assertEqual(s1["radius"], s0["radius"])
        L = sum(float(np.linalg.norm(np.diff(np.asarray(s1["pts"]), axis=0), axis=1).sum()) for _ in [0]) * 1000
        self.assertTrue(33.0 < L < 35.5, L)                         # largo ~34 mm (spec fila 2)
        z = {m.get("hud"): m for m in c1["mobilization"]}
        self.assertEqual(z["anterior"]["min"], [0.03, 0.008, 0.0115]); self.assertEqual(z["posterior"]["max"], [0.06, 0.046, 0.0115])
        self.assertEqual({m.get("hud"): m for m in c0["mobilization"]}["anterior"]["max"], [0.058, 0.036, 0.03])

    def test_resto_igual(self):
        c0, c1 = cfg_ctx(), cfg_ctx({"cistico_oblicuo": True})
        n0 = {s["name"]: s for s in c0["structures"]}; n1 = {s["name"]: s for s in c1["structures"]}
        self.assertEqual(set(n0), set(n1))
        for k in n0:
            if k != CIST:
                self.assertEqual(n0[k], n1[k], k)
        self.assertEqual(c0["vaso_zonas"], c1["vaso_zonas"])


class Duodeno(unittest.TestCase):
    def test_color_y_lamina(self):
        c0, c1 = cfg_ctx(), cfg_ctx({"duodeno_grasa": True})
        d = [o for o in c1["contexto"] if o["nombre"].startswith("Duodeno D1-D2")][0]
        self.assertEqual(d["color"], [0.62, 0.46, 0.42]); self.assertNotIn("color", [o for o in c0["contexto"] if o["nombre"].startswith("Duodeno D1-D2")][0])
        self.assertEqual(len(c1["contexto"]), len(c0["contexto"]) + 1)
        pz = c1["contexto"][-1]; self.assertEqual(pz["clase"], "pieza"); self.assertEqual(pz["material"], "grasa")
        self.assertEqual([s for s in c1["structures"]], [s for s in c0["structures"]])      # el no-go no se mueve


class CorteCercaClip(unittest.TestCase):
    VP = {"sellos": [{"vaso": "c", "como": "clip", "zona": "proximal1", "s_mm": 9.5, "a_mm": 8.5, "b_mm": 10.5, "biliar": True},
                     {"vaso": "c", "como": "clip", "zona": "proximal2", "s_mm": 14.5, "a_mm": 13.5, "b_mm": 15.5, "biliar": True},
                     {"vaso": "c", "como": "clip", "zona": "distal", "s_mm": 26.5, "a_mm": 25.5, "b_mm": 27.5, "biliar": True}],
          "cortes": [{"vaso": "c", "limpio": True, "proximales_ok": True, "zona": "corte", "s_mm": 16.0, "biliar": True}]}

    def test_peso_cero_no_cambia(self):
        pz = {"corte_fuera_zona": 4, "corte_cerca_clip": 0}
        pts, cols, tips = scoring.p1_penalizacion(self.VP, pz)
        self.assertEqual(pts, 0.0); self.assertEqual(cols["p1_cortes_cerca_clip"], 0)

    def test_defecto_peso_3_y_columna_al_final(self):
        from endotrainer.sim3d import contexto as CX2
        self.assertEqual(CX2.datos()["contexto_cfg"]["penalizaciones_p1"]["corte_cerca_clip"], 3)
        pts, cols, tips = scoring.p1_penalizacion(self.VP)
        self.assertEqual(pts, 3.0); self.assertEqual(cols["p1_cortes_cerca_clip"], 1)
        self.assertEqual(scoring.COLUMNS[-1], "p1_cortes_cerca_clip"); self.assertEqual(list(cols)[-1], "p1_cortes_cerca_clip")

    def test_corte_pegado_al_clip(self):
        pz = {"corte_cerca_clip": 5, "corte_cerca_clip_mm": 2.0}
        pts, cols, tips = scoring.p1_penalizacion(self.VP, pz)
        self.assertEqual(pts, 5.0); self.assertEqual(cols["p1_cortes_cerca_clip"], 1); self.assertTrue(any("clip" in t for t in tips))
        self.assertEqual(list(cols)[-1], "p1_cortes_cerca_clip")                       # columna al final

    def test_sin_doble_conteo_con_corte_fuera_de_zona(self):
        vp = copy.deepcopy(self.VP); vp["cortes"][0]["zona"] = "proximal2"          # fuera de zona (-4) y pegado al clip
        pts, cols, _ = scoring.p1_penalizacion(vp)
        self.assertEqual(pts, 4.0); self.assertEqual(cols["p1_cortes_fuera_zona"], 1); self.assertEqual(cols["p1_cortes_cerca_clip"], 0)

    def test_sin_doble_conteo_con_clips_insuficientes(self):
        vp = copy.deepcopy(self.VP); vp["cortes"][0]["proximales_ok"] = False        # < 2 clips proximales (-5) y pegado al clip
        pts, cols, _ = scoring.p1_penalizacion(vp)
        self.assertEqual(pts, 5.0); self.assertEqual(cols["p1_clips_insuficientes"], 1); self.assertEqual(cols["p1_cortes_cerca_clip"], 0)
        vp["cortes"][0]["zona"] = "proximal2"                                       # las dos reglas de corte: -5 y -4, sin -3
        pts, cols, _ = scoring.p1_penalizacion(vp)
        self.assertEqual(pts, 9.0); self.assertEqual(cols["p1_cortes_cerca_clip"], 0)

    def test_sin_doble_conteo_con_fuga_biliar(self):
        vp = copy.deepcopy(self.VP); vp["cortes"][0].update(limpio=False, fuga=True)
        pts, cols, _ = scoring.p1_penalizacion(vp)
        self.assertEqual(pts, 5.0); self.assertEqual(cols["p1_cortes_cerca_clip"], 0)

    def test_cada_regla_una_vez_por_corte(self):
        vp = copy.deepcopy(self.VP); vp["cortes"] = [dict(vp["cortes"][0]), dict(vp["cortes"][0], s_mm=16.2)]
        pts, cols, _ = scoring.p1_penalizacion(vp)
        self.assertEqual(pts, 6.0); self.assertEqual(cols["p1_cortes_cerca_clip"], 2)   # dos cortes distintos: -3 cada uno

    def test_corte_a_3_mm_no_penaliza(self):
        vp = copy.deepcopy(self.VP); vp["cortes"][0]["s_mm"] = 18.6
        pts, cols, _ = scoring.p1_penalizacion(vp, {"corte_cerca_clip": 5, "corte_cerca_clip_mm": 2.0})
        self.assertEqual(pts, 0.0); self.assertEqual(cols["p1_cortes_cerca_clip"], 0)


@unittest.skipUnless(HAS_TI, "taichi")
class Peritoneo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def _t(self, anat=None, tear=None):
        from endotrainer.sim3d.tissue import Tissue3D
        from tests.test_v1_3_60_f1 import _FX
        cfg = cfg_ctx(anat)
        cfg["grasp"] = {**cfg["grasp"], "correa": False, "marcador": False, "intencion": False, "blando_maryland": False}   # 1.3.69: este test mide la regla de la lamina, no el agarre (v1_3_69 prueba el agarre)
        if tear is not None:
            cfg = dict(cfg); cfg["tear"] = {**cfg["tear"], **tear}
        t = Tissue3D(cfg, "media"); t.fx = _FX(); return t

    def _pull(self, t):
        from tests.test_v1_3_60_f1 import run, top_vertex
        run(t, None, None, 30); p0 = top_vertex(t)
        run(t, p0 + np.array([0, 0, 0.03]), "ABIERTA", 2); run(t, p0, "CERRADA", 2)
        for k in range(90):
            run(t, p0 + np.array([0, 0, 0.0007 * k]), "CERRADA", 1)
            if t.tears:
                return 0.7 * k
        return None

    def test_off_sin_capa(self):
        t = self._t(); self.assertEqual(int((t.scene.mat == 2).sum()), 0)

    def test_on_capa_rigida_superficial(self):
        t = self._t({"peritoneo": True}); m2 = t.scene.mat == 2
        self.assertGreater(int(m2.sum()), 50); self.assertLess(m2.mean(), 0.3)
        cz = t.scene.X[t.scene.T].mean(1)[:, 2]
        self.assertGreater(float(cz[m2].mean()), float(cz[t.scene.mat == 0].mean()))        # la capa esta ARRIBA
        mu = t.scene.mu
        self.assertGreater(float(mu[m2].mean()), 8 * float(mu[t.scene.mat == 0].mean()))
        self.assertTrue(t.fat[m2].all())                                                # retirable como la grasa

    def test_lamina_se_desgarra_antes(self):
        on = self._pull(self._t({"peritoneo": True}))
        ctrl = self._pull(self._t({"peritoneo": True}, {"stretch_capa": None}))
        self.assertIsNotNone(on); self.assertTrue(ctrl is None or on < ctrl, (on, ctrl))

    def test_cvs_cuenta_la_capa(self):
        t = self._t({"peritoneo": True})
        z = [m for _, m, cv, _ in t.mob_zones if cv][0]
        self.assertTrue((t.scene.mat[z] == 2).any())                                    # la capa cae dentro de la zona CVS
        t._deactivate(np.nonzero(z)[0])
        self.assertGreaterEqual(t.cvs_zone_pcts()[t.mob_zones[0][0]], 99.0)


def _tissue(anat, extra=None, local=None, preset="test"):
    from endotrainer.sim3d.tissue import Tissue3D
    return Tissue3D(cfg_ctx(anat, extra, local), preset)


@unittest.skipUnless(HAS_TI, "taichi")
class Practica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend.init(["cpu"])

    def test_todo_off_no_hay_objeto(self):
        t = _tissue(None, {"vesicula": {"on": True}})
        self.assertIsNone(t.p1); self.assertNotIn("practica_p1", t.report()); self.assertIsNone(t.vesicula.fondo)

    def test_defectos_crean_practica(self):
        from endotrainer.sim3d.tissue import Tissue3D
        t = Tissue3D(cfg_def(), "test")
        self.assertIsNotNone(t.p1); self.assertIsNotNone(t.vesicula); self.assertIsNotNone(t.vesicula.fondo)
        self.assertFalse(t.p1.tarea)

    def test_modo_tarea_cvs_hecha(self):
        from endotrainer.sim3d.tissue import Tissue3D
        t0 = _tissue(None); t1 = _tissue({"modo_tarea": True})
        self.assertLess(max(t0.cvs_zone_pcts().values()), 1.0)
        self.assertGreaterEqual(min(t1.cvs_zone_pcts().values()), 99.0)
        self.assertGreater(t1.p1.n_prelimpio, 10)
        t1.step(1 / 60.0, {}, 1 / 60.0)
        self.assertTrue(t1.cvs_ok()); self.assertIsNotNone(t1.cvs_at)
        self.assertEqual(t1.report()["practica_p1"]["tarea"]["tets_retirados"], t1.p1.n_prelimpio)
        self.assertTrue(any(e["tipo"] == "modo_tarea" for e in t1.events))
        outside = ~np.any([m for _, m, cv, _ in t1.mob_zones if cv], axis=0)
        self.assertTrue(t1.active[outside].all())                       # fuera de las zonas CVS no se toca nada
        self.assertEqual(t1.cleared_fat, 0)                             # no cuenta como grasa retirada por el alumno

    def _agarrar_y_llevar(self, t, disp, n_rampa=60, n_hold=100):
        from endotrainer.sim3d.tissue import OPEN, CLOSED
        v = t.vesicula; i = int(np.argmin(np.abs(v.u - 0.22) + 10 * v.cuello)); p0 = v.x[i].astype(float); now = 0.0
        for k in range(10):
            now += 1 / 60.0; t.step(1 / 60.0, {}, now)
        for k in range(8):
            now += 1 / 60.0; t.step(1 / 60.0, {"R": {"pos": p0, "jaw": OPEN, "cautery": False}}, now)
        for k in range(n_rampa + n_hold):
            now += 1 / 60.0; a = min(1.0, k / n_rampa)
            t.step(1 / 60.0, {"R": {"pos": p0 + np.asarray(disp) * a, "jaw": CLOSED, "cautery": False}}, now)
        self.assertTrue(v.tiene_agarre("R"))
        return now

    def test_traccion_que_cierra_alerta_sin_cartel(self):
        t = _tissue({"alerta_traccion": True}, {"vesicula": {"on": True}})
        self._agarrar_y_llevar(t, [-0.012, -0.012, 0.0])
        ev = [e for e in t.events if e["tipo"] == "traccion_cierra_triangulo"]
        self.assertGreaterEqual(len(ev), 1); self.assertLess(ev[0]["cos"], -0.2)
        self.assertGreater(t.report()["practica_p1"]["traccion_infundibulo"]["cierra_s"], 1.0)
        self.assertIsNone(t.banner)                                     # sin contexto_ayuda no hay cartel didactico
        self.assertEqual(list(t.p1.csv()), ["p1_traccion_cierra_s", "p1_traccion_alertas"])

    def test_traccion_que_abre_no_alerta(self):
        t = _tissue({"alerta_traccion": True}, {"vesicula": {"on": True}})
        self._agarrar_y_llevar(t, [0.012, 0.012, 0.0])
        self.assertFalse([e for e in t.events if e["tipo"] == "traccion_cierra_triangulo"])
        r = t.report()["practica_p1"]["traccion_infundibulo"]; self.assertEqual(r["alertas"], 0); self.assertGreater(r["abre_s"], 1.0)

    def test_cartel_solo_con_ayuda(self):
        t = _tissue({"alerta_traccion": True}, {"vesicula": {"on": True}}, {"contexto_ayuda": True})
        self._agarrar_y_llevar(t, [-0.012, -0.012, 0.0], n_hold=70)
        self.assertTrue(any(e["tipo"] == "traccion_cierra_triangulo" for e in t.events))

    def test_lecho_orden_y_evento(self):
        for orden, signo in ((1, 1), (-1, -1)):
            t = _tissue({"lecho": True}, {"vesicula": {"on": True}}); v = t.vesicula
            idx = np.nonzero(v.aon > 0)[0]; idx = idx[np.argsort(v.u[idx])][::orden]; now = 0.0
            self.assertEqual(t.report()["practica_p1"]["lecho"]["disecado_pct"], 0.0)
            for k, grupo in enumerate(np.array_split(idx, 10)):
                now += 1.0; v._romper_uniones(grupo, now, "energia")
            now += 0.1; t.step(1 / 60.0, {}, now)
            r = t.report()["practica_p1"]["lecho"]
            self.assertEqual(r["disecado_pct"], 100.0); self.assertGreater(signo * r["orden_retrogrado"], 0.9)
            self.assertEqual(len([e for e in t.events if e["tipo"] == "lecho_disecado"]), 1)

    def test_cuello_libre_tras_cortar_el_cistico(self):
        t = _tissue({"lecho": True}, {"vesicula": {"on": True}}); v = t.vesicula
        t.step(1 / 60.0, {}, 0.1); self.assertTrue(v.non.any())
        t.vasos_ligados["Conducto cístico (ligar tras CVS)"] = 1.0
        t.step(1 / 60.0, {}, 0.2)
        self.assertFalse(v.non.any()); self.assertTrue(t.report()["practica_p1"]["lecho"]["cuello_liberado"])
        self.assertTrue(any(e["tipo"] == "vesicula_cuello_liberado" for e in t.events))

    def test_cuello_sigue_sin_bandera(self):
        t = _tissue({"lecho": False}, {"vesicula": {"on": True}}); t.vasos_ligados["Conducto cístico (ligar tras CVS)"] = 1.0
        t.step(1 / 60.0, {}, 0.1); self.assertTrue(t.vesicula.non.any())

    def test_fondo_fijo(self):
        d = {}
        for fijo in (False, True):
            t = _tissue({"fondo_fijo": fijo}, {"vesicula": {"on": True}}); v = t.vesicula
            self._agarrar_y_llevar(t, [0.0, -0.02, 0.0])
            f = np.nonzero(v.u > 0.93)[0]; d[fijo] = float(np.linalg.norm(v.x[f] - v.x0[f], axis=1).max())
            if fijo:
                self.assertIsNotNone(v.fondo); self.assertTrue((v.kin[v.fondo] == 1).all())
        self.assertLess(d[True], 0.5 * d[False], d); self.assertLess(d[True], 1e-3)   # fijo = objetivo cinematico (como el agarre): las aristas lo mueven < 0,5 mm


if __name__ == "__main__":
    unittest.main()
