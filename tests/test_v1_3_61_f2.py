"""1.3.61 Bloque D F2 (Phys, SPEC_BLOQUE_D.md §F2): vasos vivos (vaso_proc.py). Pretension, sellado/corte con
VesselEnergyModel, retroceso de los cabos, zonas de clip de Anat (P1, solo con contexto) y segS en el shader.
OFF por defecto: con vaso_proc OFF el resultado es bit a bit el de 1.3.60 (hashes de test_v1_3_60_f1)."""
import hashlib, os, unittest
import numpy as np

from endotrainer.sim3d import vaso_proc as VP
from endotrainer.sim3d.vessel_energy import VesselEnergyModel

try:
    import taichi  # noqa: F401
    from endotrainer.sim3d import app3d, backend
    backend.init(["cpu"], verbose=False)
    HAVE = True
except Exception:
    HAVE = False

DT = 1 / 60
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = {"pelvis": "008b0298d50f5091", "colecistectomia": "f2538be87efe4b90"}   # = test_v1_3_60_f1.REF (1.3.59/1.3.60)


def curva(L=0.031, n=10, p=None):
    p = p or VP.parametros({})
    P = np.linspace([0, 0, 0], [L, 0, 0], n)
    c = VP.VasoCurva(P, masa_total=p["masa_efectiva_kg"], compliance_dist=p["compliance"], compliance_bend=10.0,
                     gravity=(0, 0, 0), damping=p["damping"], self_collision=False, lra=False)
    c.L = c.L / p["prestretch"]; c.L2 = c.L2 / p["prestretch"]; c.pin(0); c.pin(n - 1)
    return c


def retroceso(c, k, lado, frames=90):
    for _ in range(40):
        c.step(DT)
    x0 = c.x.copy(); c.cut[k] = True
    tip, anc = (k, 0) if lado == 0 else (k + 1, c.n - 1)
    lam = VP.parametros({})["prestretch"]
    obj = (1 - 1 / lam) * np.linalg.norm(x0[tip] - x0[anc])
    ds = []
    for _ in range(frames):
        c.step(DT); ds.append(np.linalg.norm(c.x[tip] - x0[tip]) / obj)
    ds = np.array(ds); t = np.arange(1, frames + 1) * DT
    return (float(t[np.argmax(ds >= 0.9)]) if (ds >= 0.9).any() else None), float(ds.max() - 1.0), float(ds[-1])


def tools(p, jaw, role, cautery=False):
    return {"d": {"pos": np.asarray(p, float), "jaw": jaw, "cautery": cautery, "role": role, "modo_energia": "Max"}}


class TestParametros(unittest.TestCase):
    def test_defectos_spec(self):
        p = VP.parametros({})
        self.assertEqual(p["prestretch"], 1.2); self.assertEqual(p["damping"], 0.15)
        self.assertEqual(VP.VASO_PROC_DEFECTO, {"on": False, "legacy": True})
        self.assertEqual(VP.parametros({"vaso": {"prestretch": 3.0}})["prestretch"], 1.5)
        self.assertEqual(VP.parametros({"vaso": {"prestretch": 1.0}})["prestretch"], 1.1)

    def test_json_off_por_defecto(self):
        import json
        d = json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["sim3d_gpu"]
        self.assertFalse(d["vaso_proc"]["on"]); self.assertTrue(d["vaso_proc"]["legacy"])
        self.assertEqual(d["vaso"]["prestretch"], 1.2); self.assertEqual(d["vaso"]["damping"], 0.15)
        self.assertEqual(d["vaso"]["separacion_corte_mm"], 6.0)

    def test_off_cfg_mismo_objeto(self):
        cfg = {"structures": [{"name": "a", "pts": [[0, 0, 0], [1, 0, 0]], "radius": 0.001, "ligate": True}]}
        self.assertIs(VP.preparar_cfg(cfg), cfg)
        on = VP.preparar_cfg({**cfg, "vaso_proc": {"on": True}})
        self.assertEqual(len(on["structures"][0]["pts"]), 10); self.assertEqual(len(cfg["structures"][0]["pts"]), 2)


class TestRetroceso(unittest.TestCase):
    def test_pretension(self):
        c = curva()
        for _ in range(30):
            c.step(DT)
        L = np.linalg.norm(c.x[1:] - c.x[:-1], axis=1)
        self.assertAlmostEqual(float((L / c.L).mean()), 1.2, places=2)

    def test_cabo_90_en_02_04_s_overshoot_10(self):
        for lado in (0, 1):
            t90, over, fin = retroceso(curva(), 4, lado)
            self.assertIsNotNone(t90)
            self.assertTrue(0.2 <= t90 <= 0.4, (lado, t90)); self.assertLess(over, 0.10, (lado, over))
            self.assertGreater(fin, 0.9)

    def test_cabo_se_acorta_a_su_reposo(self):
        c = curva(); retroceso(c, 4, 0, frames=150)
        L = np.linalg.norm(c.x[1:5] - c.x[:4], axis=1)
        self.assertTrue(np.allclose(L, c.L[:4], rtol=0.03))


def modelo(zonas=None):
    P = np.array([[0.0, 0, 0.01], [0.012, 0.001, 0.01], [0.024, 0.0, 0.011], [0.032, 0.0, 0.011]])
    P = VP.remuestrear(P, 10)
    v = VP.VesselPoly("Conducto cístico (ligar tras CVS)", P, 0.002, 4, arterial=False)
    m = VesselEnergyModel([v], 0.01, p={"separacion_sellos_mm": 6.0, "z_tol_mm": 25.0})
    return v, m, P


def punto(P, s_mm):
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(P[1:] - P[:-1], axis=1))])
    return np.array([np.interp(s_mm / 1000, d, P[:, k]) for k in range(3)])


class TestSelladoCorte(unittest.TestCase):
    def sellar(self, m, p, t):
        m.update(t, tools(p, "ABIERTA", "bipolar")); t += DT
        for _ in range(64):
            m.update(t, tools(p, "CERRADA", "bipolar", True)); t += DT
        m.update(t, {}); return t + DT

    def cortar(self, m, p, t):
        m.update(t, tools(p, "ABIERTA", "tijera")); m.update(t + DT, tools(p, "CERRADA", "tijera")); return t + 2 * DT

    def test_corte_sin_sellar_sangrado_arterial(self):
        v, m, P = modelo()
        self.cortar(m, punto(P, 16), 0.0)
        self.assertEqual(m.cortes_sangrantes, 1); self.assertEqual(len(m.bleeds), 1)
        self.assertIn("sangrado_arterial", [e["tipo"] for e in m.eventos])

    def test_corte_entre_sellos_limpio(self):
        v, m, P = modelo(); t = 0.0
        t = self.sellar(m, punto(P, 8), t); t = self.sellar(m, punto(P, 25), t)
        self.assertEqual(len(v.seal_zones()), 2)
        self.cortar(m, punto(P, 16.5), t)
        self.assertEqual(m.cortes_limpios, 1); self.assertEqual(m.cortes_sangrantes, 0)
        self.assertIn("corte_limpio", [e["tipo"] for e in m.eventos])

    def test_sello_aplana_y_blanquea(self):
        v, m, P = modelo(); self.sellar(m, punto(P, 12), 0.0)
        sg = max(v.segs, key=lambda q: q.sealed)
        self.assertGreaterEqual(sg.sealed, 0.95); self.assertLess(sg.r_curr, 0.002 * 0.5)
        self.assertGreater(sg.color()[1], 0.8)

    def test_polilinea_locate_arco_reposo(self):
        v, m, P = modelo()
        d, s, k = v.locate(punto(P, 20))
        self.assertLess(d, 1e-6); self.assertAlmostEqual(s * 1000, 20.0, delta=0.05)


class TestZonasAnat(unittest.TestCase):
    def test_clasificar(self):
        import json
        nu = json.load(open(os.path.join(ROOT, "shared", "sim3d_contexto.json"), encoding="utf-8"))["procedures"]["colecistectomia"]["nucleo"]
        z = VP._zonas_de("Conducto cístico (ligar tras CVS)", nu["zonas_clip"])
        self.assertEqual(VP.clasificar(2, z), "prohibida"); self.assertEqual(VP.clasificar(9.5, z), "proximal1")
        self.assertEqual(VP.clasificar(20, z), "corte"); self.assertEqual(VP.clasificar(26, z), "distal")
        self.assertEqual(VP.clasificar(12, z), "fuera")
        za = VP._zonas_de("A. cística (ligar tras CVS)", nu["zonas_clip"])
        self.assertEqual(VP.clasificar(18, za), "corte")

    def test_solo_con_contexto(self):
        from endotrainer.sim3d import contexto
        from endotrainer.sim3d.app3d import proc_cfg
        base = proc_cfg("colecistectomia")
        self.assertNotIn("vaso_zonas", base)
        on = contexto.aplicar(base, "colecistectomia", {"contexto": "on"})
        self.assertIn("Conducto cístico", on["vaso_zonas"]); self.assertNotIn("vaso_zonas", base)


class TestShader(unittest.TestCase):
    def test_inject_vaso_solo_inserta(self):
        from endotrainer.sim3d import shader_realista as SR
        from endotrainer.sim3d.render_gl import FS_MESH
        fs = SR.inject_fs(FS_MESH); fv = SR.inject_vaso(fs)
        self.assertIn("uniform vec4 segS[%d]" % SR.MAX_SEG, fv); self.assertIn("vaso_on", fv)
        self.assertNotIn("segS", fs)
        self.assertEqual(fv.replace(SR.GLSL_VASO, "").replace(" " + SR.GLSL_VASO_UNI, ""), fs)


@unittest.skipUnless(HAVE, "requiere taichi")
class TestTejido(unittest.TestCase):
    def tissue(self, proc, over=None, preset="baja"):
        from endotrainer.sim3d.tissue import Tissue3D
        return Tissue3D(app3d._merge(app3d.proc_cfg(proc), over or {}), preset)

    def test_off_bit_a_bit(self):
        from tests.test_v1_3_60_f1 import guion
        for proc in ("pelvis", "colecistectomia"):
            t = self.tissue(proc, {"grasp": {"lift_pausa_aviso": False}, "amort": {"on": False}, "soporte": {"on": False}, "retorno": {"on": False}}, "test")   # 1.3.64: defaults ON (lift_pausa, amort, soporte, retorno)
            self.assertIsNone(t.vasos_proc)
            self.assertEqual(guion(t), REF[proc], proc)

    def test_on_sellar_cortar_retroceso(self):
        t = self.tissue("colecistectomia", {"vaso_proc": {"on": True, "legacy": False}, "cvs_gate": None})
        vp = t.vasos_proc
        self.assertEqual(len(vp.vasos), 2); self.assertTrue(all(m is not None and m[1] == 9 for m in vp.map))
        P = np.asarray(t.scene.structures[vp.idx[0]]["pts"])

        def run(tl, n):
            for _ in range(n):
                t.step(DT, tl, t.t + DT)
        for s in (10, 26):
            run(tools(punto(P, s), "ABIERTA", "bipolar"), 2); run(tools(punto(P, s), "CERRADA", "bipolar", True), 62); run({}, 1)
        self.assertEqual(vp.sellados, 2)
        run(tools(punto(P, 18), "ABIERTA", "tijera"), 2); run(tools(punto(P, 18), "CERRADA", "tijera"), 1); run({}, 40)
        nom = vp.vasos[0].name
        self.assertIn(nom, t.vasos_ligados)
        self.assertIn("vaso_corte_limpio", [e["tipo"] for e in t.events])
        ini, n = vp.map[0]; sr = t.solver.sr.to_numpy()[ini:ini + n]
        self.assertAlmostEqual(float(sr.min()), VP.R_CORTADO, places=7)
        self.assertGreater(vp.report()["vasos"][0]["retraccion_mm"], 2.0)
        self.assertIn("vasos_proc", t.report())

    def test_on_corte_sin_sellar_va_a_bleeds_y_se_coagula(self):
        t = self.tissue("colecistectomia", {"vaso_proc": {"on": True, "legacy": False}, "cvs_gate": None})
        vp = t.vasos_proc; P = np.asarray(t.scene.structures[vp.idx[1]]["pts"]); p = punto(P, 14)
        for tl in (tools(p, "ABIERTA", "tijera"), tools(p, "CERRADA", "tijera")):
            t.step(DT, tl, t.t + DT)
        self.assertEqual(len(t.bleeds), 1); self.assertEqual(t.bleeds[0]["vaso"], vp.vasos[1].name)
        self.assertNotIn(vp.vasos[1].name, t.vasos_ligados)
        for _ in range(3):
            t.step(DT, tools(p, "CERRADA", "bipolar", True), t.t + DT)
        self.assertIsNotNone(t.bleeds[0]["coag"])

    def test_compuerta_cvs_intacta(self):
        t = self.tissue("colecistectomia", {"vaso_proc": {"on": True, "legacy": False}})
        self.assertTrue(t.cfg.get("cvs_gate"))
        vp = t.vasos_proc; P = np.asarray(t.scene.structures[vp.idx[0]]["pts"])
        for s in (10, 26):
            for tl, n in ((tools(punto(P, s), "ABIERTA", "bipolar"), 2), (tools(punto(P, s), "CERRADA", "bipolar", True), 62), ({}, 1)):
                for _ in range(n):
                    t.step(DT, tl, t.t + DT)
        for tl in (tools(punto(P, 18), "ABIERTA", "tijera"), tools(punto(P, 18), "CERRADA", "tijera")):
            t.step(DT, tl, t.t + DT)
        self.assertEqual(t.vasos_ligados, {}); self.assertGreaterEqual(t.cvs_blocked, 1)


class TestVersion(unittest.TestCase):
    def test_version(self):
        import endotrainer, json
        self.assertEqual(endotrainer.__version__, "1.3.76")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.76")


if __name__ == "__main__":
    unittest.main()
