"""1.3.60 (2/2): P0 1-6 de la spec de Anat (spec_col_lapmentor.md, colecistectomia tipo LAP Mentor), SOLO con el contexto
encendido: vesicula en pera (radio variable), grasa con huella poligonal y rampa, falda continua del higado, colores de §2,
placa cistica/lecho bajo la vesicula nueva, coledoco/hepatico comun cubiertos. Contexto apagado = 1.3.59 (golden intacto).
Solo numpy (sin Taichi ni OpenGL)."""
import copy
import json
import os
import unittest

import numpy as np

from endotrainer.sim3d import contexto as CX

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GB = "Vesícula: cuerpo y fondo (pieza, tracción a craneal)"
NECK = "Vesícula: cuello (pieza)"
HART = "Vesícula: bolsa de Hartmann (pieza)"
PLACA = "Placa cística / lecho hepático (no-go: sangra si se profundiza)"
POLY = [(0.012, 0.004), (0.050, 0.004), (0.064, 0.018), (0.066, 0.036), (0.060, 0.046), (0.040, 0.060), (0.034, 0.070),
        (0.000, 0.070), (0.000, 0.030)]


def off():
    from endotrainer.sim3d.app3d import proc_cfg
    return proc_cfg("colecistectomia")


def on(local=None):
    return CX.aplicar(off(), "colecistectomia", local)


def st(c):
    return {s["name"]: s for s in c["structures"]}


class Apagado(unittest.TestCase):
    def test_sin_contexto_nada_cambia(self):
        c = off()
        self.assertNotIn("fat_huella", c); self.assertNotIn("realista_contexto", c)
        self.assertTrue(all(s.get("radii") is None for s in c["structures"]))
        self.assertAlmostEqual(st(c)[GB]["radius"], 0.008)

    def test_aplicar_no_muta(self):
        c = off(); antes = json.dumps(c, sort_keys=True, default=str)
        o = CX.aplicar(c, "colecistectomia")
        self.assertEqual(json.dumps(c, sort_keys=True, default=str), antes)
        self.assertIn("fat_huella", o); self.assertIsNot(o["structures"], c["structures"])

    def test_fat_top_apagado_igual(self):
        from endotrainer.sim3d.scene import fat_top
        c = off(); x = np.linspace(0, 0.1, 7); y = np.linspace(0, 0.07, 7)
        th = c["fat_thickness_m"]; u, v = x / 0.1, y / 0.07
        ref = th * (0.75 + 0.25 * np.sin(np.pi * u) * np.sin(np.pi * v) + 0.05 * np.sin(7 * u + 3 * v))
        self.assertTrue(np.array_equal(fat_top(x, y, c), ref))

    def test_uniforms_sin_contexto_vacios(self):
        from endotrainer.sim3d.shader_realista import uniforms_contexto
        self.assertEqual(uniforms_contexto(off()), {})


class Vesicula(unittest.TestCase):
    def test_pera_radio_variable(self):
        s = st(on())
        self.assertEqual(list(s[NECK]["radii"]), [0.0035, 0.004, 0.008])
        self.assertEqual(list(s[GB]["radii"]), [0.008, 0.013, 0.016]); self.assertEqual(s[GB]["radius"], 0.016)
        self.assertEqual(s[HART]["radius"], 0.009)
        c = np.mean(np.asarray(s[HART]["pts"]), 0); self.assertTrue(np.allclose(c, [0.060, 0.031, 0.017]))

    def test_sigue_en_el_contexto_y_mide_9_cm(self):
        c = on(); s = st(c)
        fo = next(o for o in c["contexto"] if o["nombre"].startswith("Fondo vesicular"))["primitivas"][0]
        self.assertEqual(list(fo["pts"][0]), list(s[GB]["pts"][-1])); self.assertEqual(fo["r"][0], s[GB]["radii"][-1])
        self.assertEqual(max(fo["r"]), 0.017)
        P = np.concatenate([np.asarray(s[NECK]["pts"]), np.asarray(s[GB]["pts"][1:]), np.asarray(fo["pts"][1:])])
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) + fo["r"][-1]
        self.assertTrue(0.075 <= L <= 0.10, L)

    def test_carvado_con_radio_variable(self):
        from endotrainer.sim3d.scene import Scene, sdist_estructura
        c = on(); sc = Scene(c, "baja"); cent = sc.X[sc.T].mean(1)
        for s in sc.structures:
            if s.get("radii") is not None:
                self.assertGreater(float(sdist_estructura(cent, s)[0].min()), 0.0, s["name"])

    def test_tube_mesh_radio_por_punto(self):
        from endotrainer.sim3d.render_gl import tube_mesh
        P = np.array([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]], float); R = [0.002, 0.004, 0.001]
        V, N, F = tube_mesh(P, R, seg=8, rings_per_seg=4)
        rad = np.hypot(V[:, 1], V[:, 2]); x = V[:, 0]
        self.assertTrue(np.allclose(rad, np.interp(x, P[:, 0], R), atol=1e-6))
        V1, _, _ = tube_mesh(P, 0.003, seg=8, rings_per_seg=4)
        self.assertTrue(np.allclose(np.hypot(V1[:, 1], V1[:, 2]), 0.003, atol=1e-6))

    def test_placa_sigue_la_fosa(self):
        p = np.asarray(st(on())[PLACA]["pts"])
        self.assertTrue(np.allclose(p, [[0.058, 0.032, 0.004], [0.064, 0.018, 0.005], [0.067, 0.004, 0.006]]))
        le = next(o for o in on()["contexto"] if o["nombre"].startswith("Lecho vesicular"))
        self.assertEqual(le["clase"], "pieza"); self.assertGreaterEqual(np.linalg.norm(le["primitivas"][0]["u"]), 0.025)


class Grasa(unittest.TestCase):
    def setUp(self):
        from endotrainer.sim3d.scene import grosor_huella, _dist_poligono
        self.c = on(); self.g = lambda x, y: grosor_huella(np.asarray(x, float), np.asarray(y, float), self.c)
        self.dp = _dist_poligono

    def test_rampa_sin_caras_verticales(self):
        from endotrainer.sim3d.scene import grosor_huella
        c = copy.deepcopy(self.c); c["fat_huella"] = {k: v for k, v in c["fat_huella"].items() if k not in ("cubrir", "bajo_vesicula")}
        g = lambda x, y: grosor_huella(np.asarray(x, float), np.asarray(y, float), c)
        P = np.asarray(POLY); cen = np.array([0.03, 0.045])
        for a, b in zip(P, np.roll(P, -1, 0)):
            m = 0.5 * (a + b); q = m + (cen - m) / np.linalg.norm(cen - m) * 0.0002
            if m[1] > 0.066 or m[0] < 0.002:
                continue                                         # bordes del campo (ligamento hepatoduodenal sigue)
            self.assertLessEqual(float(g(q[0], q[1])), 0.0025, m)    # borde: 1,5 mm (+-2 %)
        self.assertGreaterEqual(float(self.g(0.03, 0.04)), 0.017)  # centro (2-4 mm sobre el cistico y la arteria)

    def test_coledoco_cubierto_2mm(self):
        s = st(self.c)["Conducto hepático común / colédoco (no-go)"]; P = np.asarray(s["pts"])
        for i in range(len(P) - 1):
            for t in np.linspace(0, 1, 9):
                q = P[i] + t * (P[i + 1] - P[i])
                self.assertGreaterEqual(float(self.g(q[0], q[1])) - (q[2] + s["radius"]), 0.002 - 1e-9, q)

    def test_fuera_del_poligono_solo_bajo_la_vesicula_o_cubriendo(self):
        from endotrainer.sim3d.scene import Scene, radios
        sc = Scene(self.c, "baja"); X = sc.X
        d = self.dp(X[:, 0], X[:, 1], POLY)
        fuera = X[(d < -sc.spacing) & (X[:, 2] > 0.001)]          # (los vertices del suelo de los tets del borde no cuentan)
        s = st(self.c); ok = np.zeros(len(fuera), bool)
        for nm in (NECK, GB, HART, "Conducto hepático común / colédoco (no-go)", "Conducto hepático derecho (no-go)"):
            S = s[nm]; P = np.asarray(S["pts"], float); R = radios(S)
            for i in range(len(P) - 1):
                a, b = P[i, :2], P[i + 1, :2]; ab = b - a
                t = np.clip(((fuera[:, :2] - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
                dd = np.linalg.norm(fuera[:, :2] - (a + t[:, None] * ab), axis=1)
                ok |= dd <= R[i] + t * (R[i + 1] - R[i]) + 0.015       # 1.3.61: caida del cubrimiento 4 -> 10 mm
        # 1.3.63 (Anat): rampa 10 -> 20 mm: la rampa tambien deja grasa fina fuera del poligono, hasta rampa_m
        ok |= -d[(d < -sc.spacing) & (X[:, 2] > 0.001)] <= float(self.c["fat_huella"]["rampa_m"]) + sc.spacing
        self.assertTrue(ok.all(), fuera[~ok][:5])
        lat = X[(X[:, 0] > 0.080) & (X[:, 1] < 0.030) & (X[:, 2] > 0.001)]
        self.assertEqual(len(lat), 0)                            # lateral a la vesicula: higado/lecho, sin grasa

    def test_zonas_cvs_con_tets(self):
        from endotrainer.sim3d.scene import Scene, zona_mask
        sc = Scene(self.c, "baja"); cent = sc.X[sc.T].mean(1)
        zs = [z for z in self.c["mobilization"] if z.get("cvs")]
        self.assertEqual(len(zs), 3)
        for z in zs:
            self.assertGreaterEqual(int(zona_mask(cent, z).sum()), 20, z["hud"])
        ti = next(z for z in zs if z["hud"] == "tercio inferior")
        self.assertEqual(ti["min"], [0.054, 0.012, 0.006]); self.assertEqual(ti["max"], [0.076, 0.034, 0.012])
        z0 = next(z for z in off()["mobilization"] if z["hud"] == "anterior")
        # 1.3.68 (2): cistico_oblicuo ENCENDIDO por defecto (Oswaldo) amplia la zona anterior; apagado = la de 1.3.60
        za = next(z for z in zs if z["hud"] == "anterior")
        self.assertEqual((za["min"], za["max"]), ([0.03, 0.008, 0.0115], [0.06, 0.046, 0.03]))
        c_off = on({"contexto_anat": {"cistico_oblicuo": False}})
        self.assertEqual(next(z for z in c_off["mobilization"] if z["hud"] == "anterior"), z0)


class Higado(unittest.TestCase):
    def test_falda_y_sin_conflictos(self):
        c = on()
        fa = next(o for o in c["contexto"] if o["nombre"].startswith("Hígado: falda"))
        pr = fa["primitivas"][0]; self.assertEqual(fa["clase"], "solido"); self.assertEqual(pr["r"][:2], [0.12, 0.050])
        self.assertEqual(CX.conflictos(c), [])
        ctx = CX.Contexto(c, "test"); self.assertLessEqual(CX.max_error_malla(ctx), 0.0015)
        k = [o["nombre"] for o in ctx.organos].index(fa["nombre"])
        # cubre el fondo entre los lobulos detras del triangulo (craneal y lateral a la vesicula)
        P = np.array([[0.08, 0.00, 0.0], [0.03, -0.01, 0.0], [0.09, 0.03, 0.0], [0.11, 0.045, 0.0]])
        self.assertTrue((ctx.sdf(P)[:, k] < 0).all())


class Colores(unittest.TestCase):
    def test_materiales_de_anat(self):
        m = CX.datos()["contexto_cfg"]["materiales"]
        self.assertEqual(m["higado"]["color"], [0.52, 0.20, 0.15]); self.assertEqual(m["serosa"]["color"], [0.74, 0.50, 0.44])
        cr = on()["colors"]; self.assertEqual(cr["arteria"], [0.62, 0.14, 0.10]); self.assertEqual(cr["ganglio"], [0.70, 0.48, 0.40])
        self.assertEqual(cr["grasa"], off()["colors"]["grasa"])

    def test_vesicula_color_defecto_y_config(self):
        v = on()["contexto_cfg"]["vesicula_color_efectivo"]
        self.assertEqual(v["a"], [0.60, 0.64, 0.58]); self.assertEqual(v["b"], [0.72, 0.70, 0.66]); self.assertEqual(v["rosa_frac"], 0.30)
        fo = next(o for o in on()["contexto"] if o["nombre"].startswith("Fondo vesicular"))
        self.assertEqual(fo["color"], v["media"])
        v2 = on({"contexto_vesicula_color": [0.5, 0.6, 0.4]})["contexto_cfg"]["vesicula_color_efectivo"]
        self.assertEqual(v2["a"], [0.5, 0.6, 0.4]); self.assertEqual(v2["b"], [0.5, 0.6, 0.4])
        v3 = on({"contexto_vesicula_color": {"rosa_frac": 0.1}})["contexto_cfg"]["vesicula_color_efectivo"]
        self.assertEqual(v3["rosa_frac"], 0.1); self.assertEqual(v3["a"], [0.60, 0.64, 0.58])

    def test_uniforms_con_contexto(self):
        from endotrainer.sim3d.shader_realista import uniforms_contexto
        u = uniforms_contexto(on({"contexto_vesicula_color": [0.5, 0.6, 0.4]}))
        self.assertEqual(u["col_ctx"], 1.0); self.assertTrue(np.allclose(u["cx_ves_a"], [0.5, 0.6, 0.4]))
        self.assertTrue(np.allclose(u["cx_oro"], [1.00, 0.80, 0.52])); self.assertAlmostEqual(u["cx_art_rim"], 0.2)
        self.assertTrue(np.allclose(u["cx_hig"], [0.664, 0.408, 0.36]))

    def test_glsl_conserva_las_formulas_de_1354(self):
        from endotrainer.sim3d import shader_realista as SR
        for k in ("vec3(1.00, 0.95, 0.74)", "vec3(0.40, 0.085, 0.060)", "vec3(0.26, 0.44, 0.18)", "vec3(0.55, 0.64, 0.30)",
                  "vec3(0.80, 0.15, 0.13)", "rimK = col_ctx > 0.5 ? cx_art_rim : 0.45"):
            self.assertIn(k, SR.GLSL_MAT)
        self.assertEqual(SR.GLSL_MAT.count("col_ctx > 0.5"), 8)


class Ayuda(unittest.TestCase):
    def test_capa_didactica_apagada_por_defecto(self):
        from endotrainer.sim3d.render_gl import _ayuda_didactica
        self.assertTrue(_ayuda_didactica(off()))
        self.assertFalse(_ayuda_didactica(on()))
        self.assertTrue(_ayuda_didactica(on({"contexto_ayuda": "on"})))


class Version(unittest.TestCase):
    def test_version_y_docs(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.72")
        readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
        self.assertIn("Novedades de la 1.3.60", readme); self.assertIn("What's new in 1.3.60", readme)
        feat = open(os.path.join(ROOT, "FEATURES.md"), encoding="utf-8").read(); self.assertIn("## 1.3.60", feat)
        self.assertIn("contexto_vesicula_color", open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8").read())


if __name__ == "__main__":
    unittest.main()
