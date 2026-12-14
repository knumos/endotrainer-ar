"""1.3.64: (0, Anat) duodeno/colon de contexto fuera del cono central y vesicula en el encuadre inicial (avance 0,10)."""
import unittest

import numpy as np

from endotrainer.sim3d import contexto as CX
from endotrainer.sim3d.ar import VirtualScope, intrinsics
from tests.test_v1_3_61_anat import on

W_, H_ = 1280, 720


def _vista():
    c = on(); K, _ = intrinsics(W_, H_, c["camera"]["hfov_deg"], None); R, t = VirtualScope(c).pose()
    return c, K, R, np.ravel(t)


def _px(K, R, t, P):
    cam = (R @ np.atleast_2d(P).T).T + t; q = (K @ cam.T).T
    return q[:, 0] / q[:, 2], q[:, 1] / q[:, 2], cam[:, 2]


class EncuadreAnat(unittest.TestCase):
    def test_trocar_y_avance_sin_cambiar(self):
        c = on(); v = c["virtual_scope"]
        self.assertEqual(v["trocar"], [0.05, 0.16, 0.15]); self.assertAlmostEqual(v["avance_m"], 0.10)

    def test_duodeno_y_colon_fuera_del_cono_central(self):
        """Ningun vertice de duodeno/colon de contexto dentro del circulo central (radio 40 % del alto) salvo que quede
        >= 5 mm por detras de la superficie de la grasa del triangulo (z 0,012) a lo largo del rayo."""
        c, K, R, t = _vista(); ctx = CX.Contexto(c, "test"); eye = -R.T @ t
        vistos = 0
        for nombre, off, n in ctx.rangos:
            if not (nombre.startswith("Duodeno") or nombre.startswith("Colon")):
                continue
            S = ctx.V[off:off + n]; u, w, z = _px(K, R, t, S)
            dentro = (np.hypot(u - W_ / 2, w - H_ / 2) < 0.4 * H_) & (z > 0)
            d = S - eye; s = (0.012 - eye[2]) / d[:, 2]; detras = (1 - s) * np.linalg.norm(d, axis=1) >= 0.005
            self.assertEqual(int((dentro & ~detras).sum()), 0, nombre)
            vistos += int(((u > 0) & (u < W_) & (w > 0) & (w < H_) & (z > 0)).sum())
        self.assertGreater(vistos, 0)                                    # D1 sigue en el campo (abajo)

    def test_d1_bajo_y_medial_a_la_vesicula(self):
        c, K, R, t = _vista(); ctx = CX.Contexto(c, "test")
        off, n = next((o, k) for nm, o, k in ctx.rangos if nm.startswith("Duodeno"))
        u, w, z = _px(K, R, t, ctx.V[off:off + n]); vis = (z > 0) & (u > 0) & (u < W_) & (w < H_)
        ui, wi, _ = _px(K, R, t, [0.064, 0.031, 0.021])                  # infundibulo (bolsa de Hartmann)
        mm = (w[vis].min() - wi[0]) / (W_ * 1.0) * 0.10 * 1.0            # px -> m aprox. (campo de 0,10 m ~ ancho)
        self.assertGreater(w[vis].min(), wi[0] + 150)                    # borde craneal de D1 bien por debajo
        self.assertGreater(float(np.median(u[vis])), ui[0])               # medial (a la derecha de la imagen)
        self.assertGreater(mm, 0.010)

    def test_infundibulo_y_cuerpo_en_el_campo(self):
        c, K, R, t = _vista()
        u, w, z = _px(K, R, t, [[0.064, 0.031, 0.021], [0.085, 0.017, 0.02]])
        self.assertTrue(np.all((u > 0) & (u < W_) & (w > 0) & (w < H_ * 0.55) & (z > 0)), (u, w))


# --------------------------------------------------------------------------------------------- 1.3.64 Bloque D F4
import hashlib, json, os

from endotrainer.sim3d import grapado_proc as GP
from endotrainer.sim3d.engrapadora import Engrapadora

try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import app3d, backend
    backend.init(["cpu"], verbose=False)
    HAVE = True
except Exception:
    HAVE = False

DT = 1 / 60
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = {"pelvis": "008b0298d50f5091", "colecistectomia": "f2538be87efe4b90"}


class F4Parametros(unittest.TestCase):
    def test_defectos_spec(self):
        g, l, c = GP.parametros({})
        self.assertFalse(g["on"]); self.assertFalse(l["on"]); self.assertTrue(c["on"]); self.assertFalse(c["efecto"])
        self.assertEqual((g["g_c_mm"], g["espera_s"]["vascular"], g["espera_s"]["parenquima"]), (1.5, 10.0, 15.0))
        self.assertTrue(2.0 <= g["brecha_mm"] <= 3.0)
        self.assertEqual((g["filas_por_lado"], g["sep_filas_mm"], g["paso_mm"]), (3, 1.2, 1.5))
        self.assertEqual((l["nodos"], l["largo_m"], l["friccion"], l["cierre_mm"]), (40, 0.15, 0.4, 3.0))
        self.assertEqual((list(c["rango"]), c["radius_cautery_mult"], c["thermal_spread_mult"]), ([1.15, 1.5], 1.3, 0.7))

    def test_json(self):
        d = json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["sim3d_gpu"]
        self.assertFalse(d["grapado"]["on"]); self.assertFalse(d["vessel_loop"]["on"])
        self.assertTrue(d["contratraccion"]["on"]); self.assertFalse(d["contratraccion"]["efecto"])
        for k in ("g_c_mm", "espera_s", "brecha_mm", "filas_por_lado", "sep_filas_mm", "paso_mm"):
            self.assertEqual(d["grapado"][k], GP.GRAPADO_DEFECTO[k], k)
        for k in ("nodos", "largo_m", "friccion", "cierre_mm"):
            self.assertEqual(d["vessel_loop"][k], GP.VESSEL_LOOP_DEFECTO[k], k)

    def test_g_t(self):
        g0, gc, cs = 0.012, 0.0015, 3.0
        self.assertAlmostEqual(GP.g_t(0, g0, gc, cs), g0)
        self.assertAlmostEqual(GP.g_t(1.0, g0, gc, cs), gc + (g0 - gc) * np.exp(-1.0))       # tau = compresion_s / 3
        self.assertAlmostEqual(GP.g_t(100, g0, gc, cs), gc, places=9)
        self.assertEqual(GP.g_t(1.0, 0.001, gc, cs), 0.001)                                  # ya mas fino que g_c

    def test_filas_escalonadas(self):
        P, lado, fila, u, w = GP.filas_grapas([0, 0, 0], [0.03, 0, 0], 0.0025, 3, 0.0012, 0.0015)
        offs = sorted({round(float(p @ w) * 1000, 2) for p in P})
        self.assertEqual(offs, [-3.65, -2.45, -1.25, 1.25, 2.45, 3.65])                      # 2 x 3 filas, 1,2 mm
        for sd in (1, -1):
            s0 = sorted(P[(lado == sd) & (fila == 0)] @ u); s1 = sorted(P[(lado == sd) & (fila == 1)] @ u)
            self.assertAlmostEqual(float(np.diff(s0).mean()), 0.0015)                        # paso 1,5 mm
            self.assertAlmostEqual(s1[0] - s0[0], 0.00075)                                   # escalonadas medio paso

    def test_blanqueo_realista(self):
        c = GP.blanquear(np.array([[0.7, 0.4, 0.3]], np.float32), np.array([0.6], np.float32))[0]
        self.assertGreater(c.mean(), 0.55); self.assertLess(np.ptp(c), 0.3)                  # mas palido, sin tinte didactico

    def test_engrapadora_prematuro_solo_con_flag(self):
        for flag in (False, True):
            g = Engrapadora({"modo": "realista"}); g.disparo_prematuro = flag
            tl = lambda jaw: {"d": {"pos": np.array([0.05, 0.03, 0.01]), "jaw": jaw, "role": "engrapadora", "axis": np.array([0, 1.0, 0.3])}}
            g.update(0.0, tl("ABIERTA")); g.update(0.1, tl("CERRADA"))
            ev = g.update(2.0, tl("CERRADA"), pedal=True)
            self.assertEqual(any(e[0] == "disparo" for e in ev), flag)

    def test_espera_override_y_defecto(self):
        g = Engrapadora({"modo": "practica"}); self.assertIsNone(g.espera_s); self.assertTrue(g.dibujar_grapas)
        self.assertFalse(g.disparo_prematuro)


@unittest.skipUnless(HAVE, "taichi no disponible")
class F4Tejido(unittest.TestCase):
    def tissue(self, proc="colecistectomia", over=None, preset="test"):
        from endotrainer.sim3d.tissue import Tissue3D
        return Tissue3D(app3d._merge(app3d.proc_cfg(proc), over or {}), preset)

    def test_off_bit_a_bit(self):
        from tests.test_v1_3_60_f1 import guion
        for proc in ("pelvis", "colecistectomia"):
            t = self.tissue(proc, {"grasp": {"lift_pausa_aviso": False}, "amort": {"on": False}, "soporte": {"on": False}, "retorno": {"on": False}})   # 1.3.64: defaults ON (lift_pausa, amort, soporte, retorno) (Oswaldo)
            self.assertIsNone(t.grapado); self.assertIsNone(t.vloop); self.assertIsNotNone(t.contra)
            self.assertEqual(guion(t), REF[proc], proc)            # contratraccion.on (metrica) no cambia la fisica
            self.assertFalse(np.any(t.solver.push.to_numpy()))

    def _banda(self, t):
        W, H = t.cfg["field_m"]
        return np.array([0.3 * W, 0.5 * H, 0.0]), np.array([0.7 * W, 0.5 * H, 0.0])

    def test_compresion_push_blanqueo_y_cancelar(self):
        t = self.tissue(over={"grapado": {"on": True}}); gp = t.grapado; a, b = self._banda(t)
        gp.iniciar(a, b, 0.0, "parenquima"); z0 = float(np.ptp(t.positions()[gp.idx, 2])); now = 0.0
        for _ in range(120):
            now += DT; gp.comprimir(now, 3.0); t.step(DT, {}, now)
        push = t.solver.push.to_numpy(); fuera = np.setdiff1d(np.arange(len(push)), gp.idx)
        self.assertFalse(np.any(push[fuera])); self.assertFalse(np.any(push[:, :2])); self.assertTrue(np.any(push[gp.idx, 2]))
        self.assertLess(float(np.ptp(t.positions()[gp.idx, 2])), z0)              # el tejido de la banda se adelgaza
        self.assertLess(gp.g, 0.5 * gp.g0)
        self.assertAlmostEqual(float(gp.blanqueo[gp.idx].max()), 0.6 * (1 - gp.g / gp.g0), delta=0.02)
        self.assertEqual(float(gp.blanqueo[fuera].max()), 0.0)
        gp.cancelar(now)
        self.assertFalse(np.any(t.solver.push.to_numpy())); self.assertEqual(float(gp.blanqueo.max()), 0.0)

    def test_sin_espera_rezuma_con_espera_corte_limpio(self):
        t = self.tissue(over={"grapado": {"on": True}}); gp = t.grapado; a, b = self._banda(t)
        gp.iniciar(a, b, 0.0, "parenquima"); n0 = int(t.active.sum())
        d1 = gp.disparar(3.0)
        self.assertFalse(d1["limpio"]); self.assertAlmostEqual(d1["rezumado"], 1 - 3.0 / 15.0, places=3)
        self.assertEqual(len(t.bleeds), 1); self.assertAlmostEqual(t.bleeds[0]["rezumado"], 0.8, places=6)
        self.assertIn("grapado_rezumado", [e["tipo"] for e in t.events])
        self.assertLess(int(t.active.sum()), n0); self.assertEqual(d1["grapas"] % 6, 0); self.assertGreater(d1["grapas"], 0)
        W, H = t.cfg["field_m"]
        gp.iniciar(a + [0, 0.25 * H, 0], b + [0, 0.25 * H, 0], 10.0, "vascular")
        d2 = gp.disparar(10.0 + 10.01)
        self.assertTrue(d2["limpio"]); self.assertEqual(len(t.bleeds), 1)
        self.assertIn("grapado_corte_limpio", [e["tipo"] for e in t.events])
        self.assertAlmostEqual(gp.espera_media(), round((3.0 + 10.01) / 2, 2), places=2)
        P, _ = gp.grapas_mundo(); self.assertEqual(len(P), d1["grapas"] + d2["grapas"])

    def test_objetivos_vasculares_y_vats_parenquima(self):
        from endotrainer.sim3d.engrapadora import objetivos_de_proc
        t = self.tissue("colecistectomia")
        nombres = [o.nombre for o in objetivos_de_proc(t)]
        self.assertTrue(any("cística" in n for n in nombres), nombres)
        t2 = self.tissue("vats", {"grapado": {"on": True}})
        self.assertEqual(objetivos_de_proc(t2), [])                                 # VATS: parenquima (15 s)
        gp = t2.grapado; a, b = self._banda(t2); gp.iniciar(a, b, 0.0, "parenquima")
        self.assertFalse(gp.disparar(14.0)["limpio"]); gp.iniciar(a, b, 20.0, "parenquima")
        self.assertTrue(gp.disparar(35.0)["limpio"])

    def test_vessel_loop_eleva_sin_atravesar(self):
        t = self.tissue(over={"vaso_proc": {"on": True}, "vessel_loop": {"on": True}}); vp = t.vasos_proc; vl = t.vloop
        j = next(i for i, v in enumerate(vp.vasos) if v.name.startswith("A. c")); c = vp.curvas[j]; r = vp.vasos[j].segs[0].r0
        q = c.x[c.n // 2].copy(); p = q - np.array([0, 0, r + 0.0015]); now = 0.0
        lejos = q + np.array([0, 0, 0.03])
        for _ in range(3):                                                           # por encima del vaso: no se cierra
            now += DT; t.step(DT, {"d": {"pos": lejos, "jaw": "CERRADA", "cautery": False}}, now)
        self.assertEqual(vl.estado, "libre")
        for _ in range(3):
            now += DT; t.step(DT, {"d": {"pos": p, "jaw": "CERRADA", "cautery": False}}, now)
        self.assertEqual(vl.estado, "cerrado"); self.assertEqual(vl.curva.n, 40)
        for i in range(90):
            now += DT; pp = p + np.array([0, 0, 0.035 * min(1.0, (i + 1) / 60)])
            t.step(DT, {"d": {"pos": pp, "jaw": "CERRADA", "cautery": False}}, now)
        self.assertGreaterEqual(float(np.linalg.norm(c.x[vl.k] - q)), 0.005)       # eleva el vaso >= 5 mm
        ax = c.x[vl.k]; ct = vl.contacto(); u = (pp - ax) / np.linalg.norm(pp - ax)
        self.assertGreaterEqual(float(np.linalg.norm(ct - ax)), 0.9 * r)            # no atraviesa el vaso
        self.assertLess(float((ct - ax) @ u), 0.0)                                   # apoya en la cara opuesta a la traccion
        self.assertGreater(vl.T, 0.0)
        now += DT; t.step(DT, {"d": {"pos": pp, "jaw": "ABIERTA", "cautery": False}}, now)
        self.assertEqual(vl.estado, "suelto")

    def test_contratraccion_metrica_y_efecto(self):
        from tests.test_v1_3_60_f1 import top_vertex
        hashes = {}
        for on in (False, True):
            t = self.tissue(over={"contratraccion": {"on": on}}); now = 0.0
            for _ in range(20):
                now += DT; t.step(DT, {}, now)
            p0 = top_vertex(t); W, H = t.cfg["field_m"]; pe = p0 + np.array([0.015, 0.0, 0.0])
            for jaw, dz, n in (("ABIERTA", 0.0, 2), ("CERRADA", 0.0, 10), ("CERRADA", 0.012, 30)):
                for _ in range(n):
                    now += DT; t.step(DT, {"izquierda": {"pos": p0 + [0, 0, dz], "jaw": jaw, "cautery": False},
                                           "derecha": {"pos": pe, "jaw": "ABIERTA", "cautery": True}}, now)
            hashes[on] = hashlib.sha256(np.ascontiguousarray(t.positions(), np.float32).tobytes()).hexdigest()
            if on:
                self.assertGreater(t.contra.n_total, 0); self.assertIsNotNone(t.contra.t_plano)
                self.assertTrue(0.0 <= t.contra.pct() <= 100.0); self.assertIn("contratraccion", t.report())
            else:
                self.assertIsNone(t.contra)
        self.assertEqual(hashes[False], hashes[True])                               # solo metrica
        res = {}
        for ef in (False, True):
            t = self.tissue(over={"contratraccion": {"on": True, "efecto": ef}}); now = 0.0
            for _ in range(5):
                now += DT; t.step(DT, {}, now)
            t.contra.en_rango = True; p0 = top_vertex(t)
            t._clear_and_energy("derecha", p0, "ABIERTA", True, now + 1.0, DT); res[ef] = t.cleared_fat
        self.assertGreaterEqual(res[True], res[False])

    def test_rezumado_por_la_api_de_fuentes_de_phys(self):
        t = self.tissue(over={"grapado": {"on": True}, "sangrado_proc": {"on": True}}); gp = t.grapado; a, b = self._banda(t)
        gp.iniciar(a, b, 0.0, "parenquima"); gp.disparar(6.0)
        bl = t.bleeds[-1]; self.assertEqual(bl["fluido"], {"tipo": "menor"}); self.assertAlmostEqual(bl["q_mult"], 0.6)
        t.fluido.update(6.0 + DT, DT); f = t.fluido.fuentes[-1]
        self.assertEqual(f["tipo"], "menor"); self.assertGreater(t.fluido.emitido_ml, 0.0)
        self.assertTrue(np.isfinite(t.fluido.charco.h).any())


class DefectosOswaldo1364(unittest.TestCase):
    """1.3.64: defaults aprobados por Oswaldo (14 dic 05:42): grasp.lift_pausa_aviso ON y grasp.slip_stretch 1,65."""

    def test_defaults_json(self):
        from endotrainer import shared
        g = shared.data()["sim3d_gpu"]["grasp"]
        self.assertTrue(g["lift_pausa_aviso"]); self.assertFalse(g["slip"])
        self.assertEqual(g["slip_stretch"], 1.65)
        self.assertGreater(g["slip_stretch"], shared.data()["sim3d_gpu"]["tear"]["warn_stretch"])

    def test_config_yaml_viejo_y_explicito(self):
        import copy
        from endotrainer import shared
        from endotrainer.sim3d.app3d import overrides_sim3d_gpu
        base = lambda: copy.deepcopy(shared.data()["sim3d_gpu"])
        for viejo in ({}, None, {"sim3d_gpu": None}, {"sim3d_gpu": {"amort": {"on": False}}}, {"sim3d_gpu": {"grasp": {"slip": False}}}):
            c = overrides_sim3d_gpu(base(), viejo)
            self.assertTrue(c["grasp"]["lift_pausa_aviso"]); self.assertEqual(c["grasp"]["slip_stretch"], 1.65)
            self.assertEqual(c["grasp"]["lift_m"], 0.008)
        c = overrides_sim3d_gpu(base(), {"sim3d_gpu": {"grasp": {"lift_pausa_aviso": False, "slip_stretch": 1.45}}})
        self.assertFalse(c["grasp"]["lift_pausa_aviso"]); self.assertEqual(c["grasp"]["slip_stretch"], 1.45)
        self.assertEqual(c["grasp"]["radius"], 0.004)


class ContextoPorDefecto1364(unittest.TestCase):
    """1.3.64 (Oswaldo, 14 dic 05:46): contexto anatomico de la colecistectomia ENCENDIDO por defecto."""

    def test_config_yaml_viejo_enciende_y_off_explicito_respeta(self):
        on = lambda lc, proc="colecistectomia": bool(CX.pedido(lc) and CX.disponible(proc))   # = Sim3D.contexto_on
        for viejo in ({}, None, {"display": {"backend": "opencv"}}, {"contexto_halo": False}):
            self.assertTrue(on(viejo), viejo)
        for off in ({"contexto": "off"}, {"contexto": False}, {"contexto": "false"}, {"contexto": 0}):
            self.assertFalse(on(off), off)
        self.assertTrue(on({"contexto": "on"})); self.assertTrue(on({"contexto": True}))
        for proc in ("pelvis", "vats", "tamis"):
            self.assertFalse(on({}, proc), proc)                 # solo la colecistectomia tiene contexto

    def test_cli_gana_sobre_el_defecto(self):
        import os
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main3d.py"), encoding="utf-8").read()
        self.assertIn('ap.add_argument("--contexto", choices=["on", "off"], default=None', src)
        self.assertIn('cfg["contexto"] = a.contexto', src)


class ColorYAnatomiaSoloContexto1364(unittest.TestCase):
    """1.3.64: color de la vesicula aprobado (sin marca provisional) y anatomia nueva solo con el contexto encendido."""

    def test_color_vesicula_aprobado_sin_provisional(self):
        import os
        raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for f in ("shared/sim3d_contexto.json", "config.yaml.example"):
            txt = open(os.path.join(raiz, f), encoding="utf-8").read()
            self.assertNotIn("PENDIENTE de la aprobacion", txt, f); self.assertNotIn("PENDIENTE de tu visto bueno", txt, f)
        v = CX.datos()["contexto_cfg"]["vesicula_color"]
        self.assertEqual((v["a"], v["b"], v["rosa_frac"]), ([0.60, 0.64, 0.58], [0.72, 0.70, 0.66], 0.30))   # valores sin cambio

    def test_contexto_apagado_no_trae_anatomia_nueva(self):
        from endotrainer.sim3d import app3d
        c = app3d.proc_cfg("colecistectomia")
        for k in ("contexto", "contexto_cfg", "contexto_activo", "virtual_scope_contexto", "vaso_zonas"):
            self.assertNotIn(k, c, k)
        on = CX.aplicar(c, "colecistectomia")
        self.assertTrue(on["contexto_activo"]); self.assertIn("contexto", on)
        self.assertNotIn("contexto_activo", c)


class PenalizacionesP1Anat1364(unittest.TestCase):
    """1.3.64: penalizaciones P1 de Anat (aprobadas por Oswaldo): corte fuera de zona -4; bipolar en el conducto = sello
    prohibido -10 sin doble conteo."""

    def sello(self, vaso="Conducto cístico", como="energia", zona="distal", biliar=True):
        return {"vaso": vaso, "s_mm": 26.0, "como": como, "biliar": biliar, "zona": zona}

    def corte(self, vaso="Conducto cístico", zona="corte", limpio=True, prox=2, biliar=True):
        return {"vaso": vaso, "s_mm": 20.0, "limpio": limpio, "proximales": prox, "proximales_ok": prox >= 2, "fuga": not limpio and biliar,
                "biliar": biliar, "zona": zona}

    def pen(self, sellos=(), cortes=()):
        from endotrainer.sim3d.scoring import p1_penalizacion
        return p1_penalizacion({"sellos": list(sellos), "cortes": list(cortes)})

    def test_pesos_en_el_json(self):
        pz = CX.datos()["contexto_cfg"]["penalizaciones_p1"]
        self.assertEqual((pz["corte_fuera_zona"], pz["sello_prohibido_conducto"]), (4, 10))

    def test_corte_fuera_de_zona_menos_4(self):
        p, c, _ = self.pen(cortes=[self.corte(zona="proximal1")])
        self.assertEqual(p, 4.0); self.assertEqual(c["p1_cortes_fuera_zona"], 1)
        self.assertEqual(self.pen(cortes=[self.corte()])[0], 0.0)                 # en la zona corte: sin penalizar

    def test_bipolar_en_el_conducto_es_sello_prohibido_menos_10_una_vez(self):
        for zona in ("distal", "prohibida", "proximal1"):                          # tambien si ademas cae en la prohibida
            p, c, _ = self.pen(sellos=[self.sello(zona=zona)])
            self.assertEqual(p, 10.0, zona); self.assertEqual(c["p1_sellos_prohibidos"], 1)
        p, c, _ = self.pen(sellos=[self.sello(zona="proximal1"), self.sello(zona="proximal2")], cortes=[self.corte(prox=2)])
        self.assertEqual(p, 20.0)                                                  # dos sellos = dos veces -10, el corte no suma
        p, c, _ = self.pen(sellos=[self.sello(zona="proximal1")], cortes=[self.corte(prox=1)])
        self.assertEqual(p, 10.0); self.assertEqual(c["p1_clips_insuficientes"], 0)   # sin doble conteo con "clips insuficientes"

    def test_arteria_clip_y_prohibida(self):
        art = dict(vaso="A. cística", biliar=False)
        self.assertEqual(self.pen(sellos=[self.sello(como="energia", zona="proximal1", **art)])[0], 0.0)   # bipolar = clip valido
        self.assertEqual(self.pen(sellos=[self.sello(como="energia", zona="prohibida", **art)])[0], 5.0)
        self.assertEqual(self.pen(sellos=[self.sello(como="clip", zona="prohibida")])[0], 10.0)             # clip en la prohibida del conducto
        self.assertEqual(self.pen(sellos=[self.sello(como="clip", zona="fuera") for _ in range(5)])[0], 3.0)  # -1 c/u, max -3

    def test_corte_sin_clips_y_fuga(self):
        p, c, _ = self.pen(cortes=[self.corte(prox=1, biliar=False, vaso="A. cística")])
        self.assertEqual(p, 5.0); self.assertEqual(c["p1_clips_insuficientes"], 1)
        p, c, _ = self.pen(cortes=[self.corte(limpio=False, prox=0)])
        self.assertEqual(p, 5.0); self.assertEqual(c["p1_fugas_biliares"], 1); self.assertEqual(c["p1_clips_insuficientes"], 0)

    def test_summarize_resta_y_columnas_al_final(self):
        from endotrainer.sim3d import scoring
        self.assertEqual(scoring.COLUMNS[-7:], ["p1_puntos", "p1_sellos_prohibidos", "p1_clips_fuera_zona", "p1_clips_insuficientes",
                                                  "p1_cortes_fuera_zona", "p1_fugas_biliares", "p1_cortes_cerca_clip"])   # 1.3.68 (2): + la nueva al final
        self.assertEqual(scoring.COLUMNS[-9:-7], ["succion_ml", "vesicula_perforaciones"])
        base = {"procedimiento": "colecistectomia", "duracion_s": 60,
                "diseccion_3d": {"contexto": {"contactos": {"x": 1}}, "exposicion_ganglios": {"a": 1.0}}}
        s0 = scoring.summarize(base)
        con = {**base, "diseccion_3d": {**base["diseccion_3d"], "vasos_proc": {
            "sellos": [self.sello(zona="proximal1")], "cortes": [self.corte(zona="proximal1")]}}}
        s1 = scoring.summarize(con)
        self.assertEqual(s0["seguridad"] - s1["seguridad"], 14); self.assertEqual(s1["p1_puntos"], 14.0)
        self.assertNotIn("p1_puntos", s0)                                         # sin vaso_proc: nada cambia
        self.assertIn("técnica de clips/cortes −14", s1["contexto_linea"])

    def test_vivo_bipolar_en_conducto_y_corte_en_proximal(self):
        from endotrainer.sim3d.tissue import Tissue3D
        from tests.test_v1_3_61_f2 import tools, punto
        t = Tissue3D(app3d._merge(app3d.proc_cfg("colecistectomia"), {"vaso_proc": {"on": True, "legacy": False}, "cvs_gate": None,
                     "vaso_zonas": {"Conducto cístico": {"prohibida": [0, 5], "proximal1": [8, 11], "proximal2": [13, 16],
                                                         "corte": [18, 22], "distal": [24, 29]}}}), "test")
        vp = t.vasos_proc; P = np.asarray(t.scene.structures[vp.idx[0]]["pts"])
        run = lambda tl, n: [t.step(1 / 60, tl, t.t + 1 / 60) for _ in range(n)]
        run(tools(punto(P, 26), "ABIERTA", "bipolar"), 2); run(tools(punto(P, 26), "CERRADA", "bipolar", True), 62); run({}, 1)
        run(tools(punto(P, 12), "ABIERTA", "tijera"), 2); run(tools(punto(P, 12), "CERRADA", "tijera"), 1); run({}, 2)
        from endotrainer.sim3d.scoring import p1_penalizacion
        p, c, _ = p1_penalizacion(vp.report())
        self.assertEqual(c["p1_sellos_prohibidos"], 1); self.assertEqual(c["p1_fugas_biliares"], 1); self.assertEqual(c["p1_cortes_fuera_zona"], 1)
        self.assertEqual(p, 10 + 5 + 4)


class FisicaF1PorDefecto1364(unittest.TestCase):
    """1.3.64 (Oswaldo, 14 dic 05:42): amort, retorno y soporte ENCENDIDOS por defecto; config.yaml viejo / OFF explicito."""

    def test_json_y_config_yaml(self):
        import copy
        from endotrainer import shared
        from endotrainer.sim3d.app3d import overrides_sim3d_gpu
        base = lambda: copy.deepcopy(shared.data()["sim3d_gpu"])
        d = base()
        for k in ("amort", "retorno", "soporte"):
            self.assertTrue(d[k]["on"], k)
        self.assertFalse(d["grasp"]["slip"]); self.assertFalse(d["vaso_proc"]["on"]); self.assertFalse(d["sangrado_proc"]["on"])
        self.assertFalse(d["succion"]["on"]); self.assertEqual(d["zonas_rigidez"], [])
        for viejo in ({}, None, {"sim3d_gpu": {"amort": {"tau_s": 0.006}}}, {"sim3d_gpu": {"soporte": {"tau_home_s": {"grasa": 2.0}}}}):
            c = overrides_sim3d_gpu(base(), viejo)
            for k in ("amort", "retorno", "soporte"):
                self.assertTrue(c[k]["on"], (k, viejo))
        c = overrides_sim3d_gpu(base(), {"sim3d_gpu": {"amort": {"on": False}, "retorno": {"on": False}, "soporte": {"on": False}}})
        for k in ("amort", "retorno", "soporte"):
            self.assertFalse(c[k]["on"], k)
        self.assertEqual(c["amort"]["tau_s"], 0.004)

    def test_tejido_por_defecto_y_off_explicito(self):
        from endotrainer.sim3d.tissue import Tissue3D
        t = Tissue3D(app3d.proc_cfg("pelvis"), "test")
        self.assertTrue(t.solver.amort_on and t.solver.rel_on); self.assertTrue(hasattr(t.scene, "home_k"))
        t = Tissue3D(app3d._merge(app3d.proc_cfg("pelvis"), {"amort": {"on": False}, "retorno": {"on": False}, "soporte": {"on": False}}), "test")
        self.assertFalse(t.solver.amort_on or t.solver.rel_on); self.assertFalse(hasattr(t.scene, "home_k"))
