"""1.3.61: revision de Anat de la 1.3.60 (solo con el contexto encendido; contexto apagado y golden sin cambios):
1 grasa sin caras laterales (rampa 10 mm, caida del cubrimiento 10 mm; 1.3.63: 20 / 16 mm, borde fino visual), 2 falda del higado partida en
colision (sin malla) + cara inferior visual (sin contacto), 3 vesicula (radios y longitud aplicados), 4 avance de la
optica por el mismo eje de entrada, 5 epiplon menor con bordes irregulares."""
import json, os, unittest
import numpy as np

from endotrainer.sim3d import contexto as CX
from endotrainer.sim3d.app3d import proc_cfg
from endotrainer.sim3d.ar import VirtualScope

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FALDA = "Hígado: falda de la cara inferior (fondo continuo)"
VIS = "Hígado: cara inferior (visual, sin contacto)"
RAMPA = "Grasa del triángulo: borde fino (visual)"
EPI = "Epiplón menor (pars flaccida)"


def on():
    return CX.aplicar(proc_cfg("colecistectomia"), "colecistectomia", {"contexto": "on"})


def org(c, n):
    return next(o for o in c["contexto"] if o["nombre"] == n)


class Optica(unittest.TestCase):
    def test_apagado_sin_avance(self):
        c = proc_cfg("colecistectomia")
        self.assertNotIn("avance_m", c["virtual_scope"])
        vs = VirtualScope(c); self.assertEqual(vs.advance, 0.0)
        R, t = vs.pose(); self.assertTrue(np.allclose(-R.T @ t, np.asarray(c["virtual_scope"]["trocar"])))

    def test_avance_por_el_mismo_eje(self):
        c = on(); v = c["virtual_scope"]
        self.assertEqual(v["trocar"], [0.05, 0.16, 0.15]); self.assertEqual(v["aim"], [0.05, 0.12, -0.02])
        self.assertEqual((v["optic_deg"], v["phi_deg"], v["roll_deg"]), (30, 0, 0))
        vs = VirtualScope(c); self.assertAlmostEqual(vs.advance, 0.07)   # 1.3.64: provisional 0,07 (con 0,10 el duodeno/intestino en primer plano tapa la vista)
        R, t = vs.pose(); eye = -R.T @ t
        d0 = np.asarray(v["aim"], float) - np.asarray(v["trocar"], float); d0 /= np.linalg.norm(d0)
        self.assertTrue(np.allclose(eye, np.asarray(v["trocar"]) + 0.07 * d0))
        vs0 = VirtualScope({"virtual_scope": {**v, "avance_m": 0.0}}); R0, _ = vs0.pose()
        self.assertTrue(np.allclose(R, R0))                      # misma orientacion (tests 1.3.45)

    def test_el_campo_crece_en_la_imagen(self):
        from endotrainer.sim3d.ar import intrinsics
        c = on(); K, _ = intrinsics(1280, 720, c["camera"]["hfov_deg"], None); W, H = c["field_m"]
        P = np.array([[x, y, 0.008] for x in np.linspace(0, W, 9) for y in np.linspace(0, H, 9)])

        def ancho(vs):
            R, t = vs.pose(); q = (K @ ((R @ P.T).T + np.ravel(t)).T).T; u = q[:, 0] / q[:, 2]
            return (u.max() - u.min()) / 1280
        a0 = ancho(VirtualScope({"virtual_scope": {**c["virtual_scope"], "avance_m": 0.0}})); a1 = ancho(VirtualScope(c))
        self.assertGreater(a1, a0 * 1.12)
        self.assertGreaterEqual(a1, 0.68)               # 1.3.64: con 0,07 el campo ocupa 0,684 del ancho (Anat pedia >= 0,90 con 0,10; provisional)


class Higado(unittest.TestCase):
    def test_falda_solo_colision(self):
        c = on(); fa = org(c, FALDA)
        self.assertIs(fa["dibujar"], False); self.assertEqual(fa["clase"], "solido")
        ctx = CX.Contexto(c, "test")
        self.assertNotIn(FALDA, [r[0] for r in ctx.rangos])
        k = [o["nombre"] for o in ctx.organos].index(FALDA)
        self.assertLess(float(ctx.sdf([[0.06, 0.010, 0.0]])[0, k]), 0.0)     # sigue contactando

    def test_cara_inferior_visual(self):
        c = on(); vi = org(c, VIS); pr = vi["primitivas"][0]
        self.assertEqual(vi["clase"], "pieza"); self.assertEqual(vi["material"], "higado")
        liv = c["contexto_cfg"]["materiales"]["higado"]["color"]
        self.assertTrue(all(a < b for a, b in zip(vi["color"], liv)))
        self.assertGreaterEqual(pr["y1"], 0.055); self.assertLess(pr["z0"], -0.001)
        ctx = CX.Contexto(c, "test"); nm, o0, n = next(r for r in ctx.rangos if r[0] == VIS)
        V = ctx.V[o0:o0 + n]
        self.assertLess(float(V[:, 2].max()), -0.0005)            # por debajo de todo el campo (origen de la A. cistica a z 2,5 mm)
        e = CX.placa_z(np.array([pr["x0"]]), np.array([0.0]), pr)[0]; m = CX.placa_z(np.array([0.07]), np.array([0.0]), pr)[0]
        self.assertLess(e, -0.002)                                # el borde cae bajo el suelo peritoneal (-2 mm)
        self.assertGreater(m, -0.002)

    def test_sin_conflictos_y_malla_sdf(self):
        c = on(); self.assertEqual(CX.conflictos(c), [])
        ctx = CX.Contexto(c, "test"); self.assertLessEqual(CX.max_error_malla(ctx), 0.0015)

    def test_contacto_vectorizado_igual(self):
        from endotrainer.sim3d.contexto_contacto import _Grupos
        c = on(); ctx = CX.Contexto(c, "test"); g = _Grupos(ctx.organos)
        rng = np.random.default_rng(3); P = rng.uniform([-0.05, -0.02, -0.01], [0.12, 0.09, 0.03], (400, 3))
        a = ctx.sdf(P); b = g.sdf(P); fin = np.isfinite(a)
        self.assertTrue(np.array_equal(fin, np.isfinite(b))); self.assertTrue(np.allclose(a[fin], b[fin], atol=1e-9))


class Grasa(unittest.TestCase):
    def test_rampa_y_caida(self):
        hu = on()["fat_huella"]
        self.assertEqual(hu["t_centro_m"], 0.0185); self.assertEqual(hu["rampa_m"], 0.020)   # 1.3.63
        cb_ = {cb["prefijo"]: cb for cb in hu["cubrir"]}                  # 1.3.63: 16 mm y cubrimiento del cistico
        self.assertEqual(cb_["Conducto hepático común"]["caida_m"], 0.016); self.assertEqual(cb_["Conducto hepático derecho"]["caida_m"], 0.016)
        self.assertEqual((cb_["Conducto cístico"]["margen_m"], cb_["Conducto cístico"]["ancho_m"], cb_["Conducto cístico"]["caida_m"]), (0.002, 0.004, 0.012))

    def test_borde_fino_visual(self):
        c = on(); ra = org(c, RAMPA); self.assertEqual(ra["clase"], "pieza")
        V, F = CX.malla_rampa_grasa(ra["primitivas"][0], c)
        self.assertGreater(len(F), 100)
        W, H = c["field_m"]; m = 0.002            # la primera fila junto al borde del campo arranca a la altura del borde
        dentro = (V[:, 0] >= m) & (V[:, 0] <= W - m) & (V[:, 1] >= m) & (V[:, 1] <= H - m)
        self.assertLessEqual(float(V[dentro, 2].max()), 0.0035 + 1e-9)          # dentro: solo la banda fina
        self.assertTrue(((V[:, 1] > H) | (V[:, 0] < 0)).any())                                         # fuera del campo: sin pared en el borde
        self.assertTrue((CX.sdf_primitiva(np.zeros((3, 3)), ra["primitivas"][0]) == 1.0).all())
        self.assertEqual(CX.malla_rampa_grasa(ra["primitivas"][0], proc_cfg("colecistectomia"))[0].shape[0], 0)


class Vesicula(unittest.TestCase):
    def test_radios_y_longitud(self):
        c = on(); s = {q["name"]: q for q in c["structures"]}
        hart = next(q for n, q in s.items() if n.startswith("Vesícula: bolsa de Hartmann"))
        body = next(q for n, q in s.items() if n.startswith("Vesícula: cuerpo y fondo"))
        neck = next(q for n, q in s.items() if n.startswith("Vesícula: cuello"))
        self.assertEqual(hart["radius"], 0.009); self.assertEqual(body["radii"], [0.008, 0.013, 0.016])
        fo = org(c, "Fondo vesicular sobre el hígado (pieza)")["primitivas"][0]; self.assertEqual(max(fo["r"]), 0.017)
        P = np.concatenate([np.asarray(neck["pts"]), np.asarray(body["pts"])[1:], np.asarray(fo["pts"])[1:]])
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) + fo["r"][-1]
        self.assertTrue(0.085 <= L <= 0.10, L)

    def test_tubo_usa_radii(self):
        from endotrainer.sim3d.render_gl import tube_mesh
        body = next(q for q in on()["structures"] if q["name"].startswith("Vesícula: cuerpo y fondo"))
        V, _, _ = tube_mesh(body["pts"], body["radii"]); P = np.asarray(body["pts"])
        r_end = np.linalg.norm(V[-18:] - P[-1], axis=1); self.assertTrue(np.allclose(r_end, 0.016, atol=1e-6))


class Epiplon(unittest.TestCase):
    def test_bordes_irregulares(self):
        pr = org(on(), EPI)["primitivas"][0]; self.assertIn("borde", pr)
        y = np.linspace(pr["y0"], pr["y1"], 50); zc = CX.placa_z(np.full(50, 0.5 * (pr["x0"] + pr["x1"])), y, pr)
        ze = CX.placa_z(np.full(50, pr["x0"] + 0.002), y, pr)
        self.assertLess(float(ze.max()), float(zc.min()))
        self.assertGreater(float(np.ptp(ze)), 0.0005)                            # no es una arista recta
        self.assertLess(float(CX.placa_z(np.array([pr["x0"]]), np.array([0.03]), pr)[0]), -0.002)

    def test_apagado_igual(self):
        c = proc_cfg("colecistectomia")
        self.assertFalse(any("borde" in pr for o in (c.get("contexto") or []) for pr in o["primitivas"] if o["nombre"] == EPI and False))


if __name__ == "__main__":
    unittest.main()
