"""1.3.44: contexto anatomico de la colecistectomia (geometria, caja, oclusion, datos) - solo numpy.
1.3.45: revision anatomica de Anat (clase Revision1345).
Plan: plan_cavidad_colecisto.md rev. 2 (aprobado por Oswaldo el 22 nov 2026)."""
import json
import os
import unittest

import numpy as np

from endotrainer import shared
from endotrainer.sim3d import contexto as CX

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cfg_proc(proc="colecistectomia"):
    try:
        from endotrainer.sim3d.app3d import proc_cfg
    except Exception as e:  # noqa
        raise unittest.SkipTest(f"app3d no importa: {e!r}")
    return proc_cfg(proc)


def cfg_on():
    return CX.aplicar(cfg_proc(), "colecistectomia")


# puntos del triangulo de Calot / zona de trabajo que la optica debe ver
def calot_puntos(cfg):
    pts = []
    for s in cfg["structures"]:
        if s["name"].startswith(("Conducto cístico", "A. cística", "Vesícula: cuello", "Vesícula: bolsa de Hartmann",
                                 "Conducto hepático común", "Surco de Rouvière")):
            P = np.asarray(s["pts"], float)
            pts += [P[len(P) // 2], P[0], P[-1]] if not s["name"].startswith("Conducto hepático común") else [P[len(P) // 2]]
    return pts


class Datos(unittest.TestCase):
    def test_encendido_por_defecto_1364(self):
        # 1.3.64 (Oswaldo, 14 dic 05:46): ENCENDIDO por defecto (antes off); contexto: off explicito lo sigue apagando
        self.assertEqual(CX.datos()["contexto_cfg"]["activo"], "on")
        self.assertTrue(CX.pedido({})); self.assertTrue(CX.pedido(None)); self.assertFalse(CX.pedido({"contexto": "off"}))
        self.assertFalse(CX.pedido({"contexto": False}))
        self.assertTrue(CX.pedido({"contexto": "on"})); self.assertTrue(CX.pedido({"contexto": True}))   # YAML on -> True

    def test_solo_colecistectomia(self):
        procs = shared.data()["sim3d_gpu"]["procedures"]
        self.assertTrue(CX.disponible("colecistectomia"))
        for p in procs:
            if p != "colecistectomia":
                self.assertFalse(CX.disponible(p), p)
                c = cfg_proc(p) if p in ("pelvis", "vats") else None
                if c is not None:
                    self.assertIs(CX.aplicar(c, p), c)            # sin contexto: la misma configuracion

    def test_web_congelada_json_compartido_intacto(self):
        with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
            txt = f.read()
        for k in ("contexto_cfg", "virtual_scope_contexto", "colors_realista", "exterior_cm"):
            self.assertNotIn(k, txt)                             # los datos del contexto viven en sim3d_contexto.json

    def test_aplicar_no_muta_la_config(self):
        c = cfg_proc(); antes = json.dumps(c, sort_keys=True, default=str)
        on = CX.aplicar(c, "colecistectomia")
        self.assertEqual(json.dumps(c, sort_keys=True, default=str), antes)
        self.assertTrue(on["contexto_activo"]); self.assertNotIn("contexto_activo", c)
        self.assertEqual(on["virtual_scope"]["trocar"], c["virtual_scope"]["trocar"])    # 1.3.45: la misma optica umbilical
        self.assertEqual(on["colors"]["grasa"], c["colors"]["grasa"])          # la grasa del campo no cambia de color
        self.assertNotEqual(on["colors"]["biliar"], c["colors"]["biliar"])     # criticas en color realista

    def test_version_y_changelog(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.68")
        self.assertEqual(shared.data()["version"], "1.3.68")
        # 1.3.47: el README publicado ya no lleva el changelog por versión (queda en FEATURES.md y en git): se comprueba ahí.
        with open(os.path.join(ROOT, "FEATURES.md"), encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("## 1.3.44", txt); self.assertIn("--contexto on", txt); self.assertIn("exteriores", txt)
        self.assertIn("## 1.3.45", txt); self.assertIn("golden", txt.split("## 1.3.45")[1].split("## 1.3.44")[0])
        for pmid in ("29494012", "32681224", "15938598", "15376204", "8044385", "16966035"):     # citas de Anat
            self.assertIn(pmid, txt)

    def test_pesos_aprobados(self):               # 1.3.45: revision de Anat aprobada por Oswaldo
        cc = CX.datos()["contexto_cfg"]["contacto"]; pz = cc["penalizaciones"]
        self.assertEqual(pz["lesion"], {"hueca": 6, "solido": 3, "ligamento": 1, "grasa": 0, "pared": 2})
        self.assertEqual(pz["energia"], {"hueca": 12, "solido": 5, "ligamento": 2, "grasa": 3, "pared": 3})
        self.assertIs(cc["energia_hueca_por_episodio"], True)
        self.assertEqual(cfg_proc()["energia_cerca_critica_pesos"], {"intestino": 12})


class Caja(unittest.TestCase):
    def test_medidas_exteriores_del_fabricante(self):
        cj = CX.datos()["caja"]
        self.assertEqual(cj["exterior_cm"], [32, 26, 37])
        self.assertIn("EXTERIORES", cj["_fuente"])
        self.assertEqual((cj["optica"]["diametro_mm"], cj["optica"]["largo_mm"]), (10, 200))
        self.assertEqual((cj["pinzas"]["diametro_mm"], cj["pinzas"]["largo_mm"]), (5, 330))

    def test_contexto_cabe_en_la_caja(self):
        c = cfg_on(); x0, x1, y0, y1, alto = CX.caja_interior(c)
        self.assertAlmostEqual(x1 - x0, 0.31); self.assertAlmostEqual(y1 - y0, 0.25)
        for preset in ("test", "baja", "ultra"):
            lo, hi = CX.Contexto(c, preset).bbox()
            self.assertGreaterEqual(lo[0], x0 - 1e-6); self.assertLessEqual(hi[0], x1 + 1e-6)
            self.assertGreaterEqual(lo[1], y0 - 1e-6); self.assertLessEqual(hi[1], y1 + 1e-6)
            self.assertLess(hi[2], alto); self.assertGreater(lo[2], -0.005)   # nada bajo el suelo (> 5 mm)

    def test_optica_y_trocares_dentro_de_la_caja(self):
        c = cfg_on(); x0, x1, y0, y1, alto = CX.caja_interior(c)
        for p in [c["virtual_scope"]["trocar"], *c["virtual_scope"]["trocars_tools"].values()]:
            self.assertTrue(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and 0 < p[2] < alto, p)


class Geometria(unittest.TestCase):
    def test_malla_coincide_con_sdf(self):
        c = cfg_on()
        for preset in ("test", "baja", "media", "ultra"):
            ctx = CX.Contexto(c, preset)
            self.assertLessEqual(CX.max_error_malla(ctx), 0.0015, preset)    # plan §2.5 (10): <= 1,5 mm

    def test_sin_conflictos_con_las_estructuras(self):
        self.assertEqual(CX.conflictos(cfg_on()), [])

    def test_lod_por_preset_y_coste_de_arranque(self):
        c = cfg_on(); n = [CX.Contexto(c, p).n_tris for p in ("test", "baja", "media", "ultra")]
        self.assertEqual(n, sorted(n)); self.assertGreater(n[0], 1000)
        ctx = CX.Contexto(c, "baja"); self.assertLess(ctx.build_ms, 700)        # plan §5: arranque +<= 0,7 s
        self.assertEqual(len(ctx.V), len(ctx.N)); self.assertEqual(len(ctx.V), len(ctx.M))
        self.assertTrue(set(np.unique(ctx.M).astype(int)) <= set(CX.MATERIALES.values()))
        self.assertTrue(np.isfinite(ctx.V).all() and np.isfinite(ctx.N).all())

    def test_determinista(self):
        c = cfg_on(); a, b = CX.Contexto(c, "baja"), CX.Contexto(c, "baja")
        self.assertTrue(np.array_equal(a.V, b.V) and np.array_equal(a.C, b.C) and np.array_equal(a.F, b.F))

    def test_vena_cava_no_visible(self):
        nombres = [o["nombre"] for o in CX.Contexto(cfg_on(), "test").organos]
        self.assertFalse(any("cava" in n for n in nombres))


class Revision1345(unittest.TestCase):
    """1.3.45: revision anatomica de Anat (hallazgos_ctx1344.md), aprobada por Oswaldo el 22 nov 2026."""
    def setUp(self):
        self.c = cfg_on(); self.ctx = CX.Contexto(self.c, "test")
        self.org = {o["nombre"]: o for o in self.c["contexto"]}

    def test_lamina_sdf_exacto(self):
        pr = {"tipo": "lamina", "o": [0.01, 0.02, 0.03], "u": [0.03, 0.0, 0.01], "v": [0.0, 0.04, 0.0], "e": 0.001}
        o, uh, vh, nh, Lu, Lv, e = CX.lamina_base(pr)
        A, B = np.meshgrid(np.linspace(0, Lu, 241), np.linspace(0, Lv, 241))      # rectangulo muestreado (fuerza bruta)
        R = o + A.reshape(-1, 1) * uh + B.reshape(-1, 1) * vh
        P = np.random.default_rng(1).uniform([-0.02, -0.01, 0.0], [0.06, 0.07, 0.06], (300, 3))
        bruto = np.sqrt(((P[:, None] - R[None]) ** 2).sum(2)).min(1) - e
        self.assertLess(np.abs(CX.sdf_lamina(P, pr) - bruto).max(), 2.5e-4)       # error de muestreo de la fuerza bruta
        self.assertAlmostEqual(float(CX.sdf_lamina((o + 0.5 * Lu * uh + 0.5 * Lv * vh)[None], pr)[0]), -e)

    def test_falciforme_lamina_pasa_la_prueba_de_malla(self):
        f = self.org["Ligamento falciforme"]; self.assertEqual(f["primitivas"][0]["tipo"], "lamina")
        k = [o["nombre"] for o in self.ctx.organos].index("Ligamento falciforme")
        for preset in ("test", "baja", "ultra"):
            self.assertLessEqual(CX.max_error_malla(CX.Contexto(self.c, preset), k), 0.0015, preset)
        self.assertEqual(f["clase"], "ligamento")

    def test_duodeno_d1_corto_d2_medial_y_piloro(self):
        d1, d2 = self.org["Duodeno D1-D2 (contexto)"]["primitivas"]
        largo = sum(np.linalg.norm(np.diff(np.asarray(d1["pts"]), axis=0), axis=1))
        self.assertLess(largo + 0.027, 0.07)                                       # D1 ~6 cm hasta la flexura (x 0,059)
        xs = [p[0] for p in d2["pts"]]; self.assertTrue(0.059 <= min(xs) and max(xs) <= 0.065, xs)
        self.assertLessEqual(max(d2["r"]), 0.0095)
        est = self.org["Estómago: antro y píloro"]["primitivas"][0]
        self.assertEqual(est["r"][1], 0.0075); self.assertLess(est["r"][1], min(est["r"][0], est["r"][2]))   # anillo pilorico

    def test_duodeno_critico_recortado_sin_subir_el_radio(self):
        duo = next(s for s in self.c["structures"] if s["name"] == "Duodeno (no-go térmico)")
        xs = [p[0] for p in duo["pts"]]
        self.assertEqual((min(xs), max(xs)), (0.032, 0.059)); self.assertEqual(duo["radius"], 0.006)

    def test_flexura_hepatica_fuera_del_higado(self):
        col = self.org["Colon transverso y flexura hepática"]["primitivas"][0]
        self.assertIn([0.15, 0.092, 0.018], col["pts"])
        ax = np.concatenate([np.asarray(col["pts"][i]) + np.linspace(0, 1, 30)[:, None] * np.subtract(col["pts"][i + 1], col["pts"][i])
                             for i in range(len(col["pts"]) - 1)])
        for n in ("Hígado: lóbulo derecho lateral", "Hígado: cara inferior S4b/S5 y borde libre"):
            self.assertGreater(CX.sdf_organo(ax, self.org[n]).min(), 0.0, n)       # el eje del colon no entra al higado

    def test_rouviere_sobre_el_caudado(self):
        h = {(o, s): g for o, s, g in CX.holguras(self.c, self.ctx)}
        g = h[("Hígado: proceso caudado y S6 (surco de Rouvière)", "Surco de Rouvière (referencia R4U)")]
        self.assertLess(abs(g), 0.002)                                             # antes flotaba a >= 4 cm del higado

    def test_s4b_s5_toca_la_placa_y_redondo_hacia_la_pared(self):
        h = {(o, s): g for o, s, g in CX.holguras(self.c, self.ctx)}
        self.assertLess(h[("Hígado: cara inferior S4b/S5 y borde libre", "Placa cística / lecho hepático (no-go: sangra si se profundiza)")], 0.001)
        red = self.org["Ligamento redondo (borde libre del falciforme)"]["primitivas"][0]["pts"]
        self.assertTrue(red[-1][2] > red[0][2] and red[-1][1] > red[0][1])         # hacia la pared anterior / ombligo
        self.assertTrue(all(p[0] < 0 for p in red))                                 # a la izquierda del triangulo

    def test_epiplon_mayor_sobre_el_transverso_y_fondo(self):
        ep = self.org["Epiplón mayor"]["primitivas"][0]
        self.assertEqual(ep["z0"], 0.03); self.assertGreaterEqual(ep["y1"] - ep["y0"], 0.03)
        self.assertEqual(max(self.org["Fondo vesicular sobre el hígado (pieza)"]["primitivas"][0]["r"]), 0.017)   # 1.3.60: pera de Anat (antes 0,0105)
        vci = self.org["Vena cava inferior (referencia)"]
        self.assertFalse(vci.get("visible", True)); self.assertGreater(vci["primitivas"][0]["pts"][0][0], 0.015)   # lateral a la porta


class Oclusion(unittest.TestCase):
    """La optica (propia del contexto y la global) ve el triangulo de Calot sin organos de contexto en medio."""
    def _visible(self, ctx, eye, pts):
        bad = []
        for q in pts:
            q = np.asarray(q, float); d = q - eye; q2 = q - d / np.linalg.norm(d) * 0.002   # 2 mm antes del objetivo
            if not CX.rayo_libre(ctx, eye, q2, margen=0.0005):
                bad.append(q.round(3).tolist())
        return bad

    def test_optica_del_contexto_y_global(self):
        from endotrainer.sim3d.ar import VirtualScope
        c = cfg_on(); ctx = CX.Contexto(c, "test"); pts = calot_puntos(c)
        self.assertGreaterEqual(len(pts), 10)
        for vs in (c["virtual_scope"], cfg_proc()["virtual_scope"]):
            for adv in (0.0, 0.03, 0.06):                        # avance de la optica (zoom) por el eje del trocar
                s = VirtualScope({"virtual_scope": vs}); s.advance = adv
                R, t = s.pose(); eye = -R.T @ np.ravel(t)
                # 1.3.68 (2): con cistico_oblicuo (defecto aprobado) la UNION del cistico con el hepatico (0,026, 0,050, 0,007)
                # queda detras del duodeno D1 desde la optica (como el hepatico comun, cubierto); se admite solo ese punto.
                self.assertEqual([q for q in self._visible(ctx, eye, pts) if q != [0.026, 0.05, 0.007]], [], (vs["trocar"], adv))

    def test_campo_dentro_del_cono_de_la_optica_del_contexto(self):
        from endotrainer.sim3d.ar import VirtualScope
        c = cfg_on(); s = VirtualScope(c); R, t = s.pose(); eye = s.trocar
        W, H = c["field_m"]
        for p in [(W / 2, H / 2, 0.01), (0, 0, 0), (W, 0, 0), (0, H, 0), (W, H, 0)]:
            v = np.asarray(p) - eye; v /= np.linalg.norm(v)
            self.assertLess(np.degrees(np.arccos(v @ R[2])), 20.0 if p[2] else 35.0, p)   # 1.3.64 (Anat): eje al triangulo; esquinas caudales a ~33 grados desde el trocar


if __name__ == "__main__":
    unittest.main()
