"""1.3.63: arreglos de la revision de Phys (lift_pausa_aviso OFF, soltar_ramp/soltar_clear, cabo dormido, radios por arco,
sellos por solape, cache de asentar_home, home_desconectar incremental, _check_tear con candidatos, VesselPoly
vectorizado, VBO del vaso en su sitio, estiramiento normalizado por lambda) y de Anat (encuadre 0,10 m, grasa, epiplon,
cara inferior del higado, clasificacion por extension, fuga biliar, rol clip OFF, registro de clips proximales y de
energia en el conducto; SIN cambios de puntuacion). Todo lo nuevo OFF por defecto; OFF = 1.3.62 bit a bit."""
import json, os, unittest
import numpy as np

from endotrainer.sim3d import vaso_proc as VP
from endotrainer.sim3d.vessel_energy import VesselEnergyModel
from endotrainer.sim3d.tool_collider import point_segment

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
ZONAS = {"prohibida": [0, 5], "proximal1": [8, 11], "proximal2": [13, 16], "corte": [18, 22], "distal": [24, 29]}


def modelo(biliar=True, arterial=False, ancho_clip=2.0):
    P = VP.remuestrear(np.array([[0.0, 0, 0.01], [0.012, 0.001, 0.01], [0.024, 0.0, 0.011], [0.032, 0.0, 0.011]]), 10)
    v = VP.VesselPoly("Conducto cístico (ligar tras CVS)", P, 0.002, 4, arterial=arterial, biliar=biliar)
    m = VesselEnergyModel([v], 0.01, p={"separacion_sellos_mm": 6.0, "z_tol_mm": 25.0, "ancho_clip_mm": ancho_clip})
    return v, m, P


def en_arco(v, s_mm):
    L = v.seg_len(); k = int(s_mm / 1000 / L); sg = v.segs[k]; f = (s_mm / 1000 - k * L) / L
    return sg.p0 + f * (sg.p1 - sg.p0)


class Datos(unittest.TestCase):
    def test_defectos_off(self):
        d = json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["sim3d_gpu"]
        self.assertTrue(d["grasp"]["lift_pausa_aviso"]); self.assertFalse(d["grasp"]["slip"])   # 1.3.64: ON (Oswaldo)
        self.assertFalse(d["clip"]["on"]); self.assertEqual(d["clip"]["ancho_mm"], 2.0)
        for k in ("amort", "retorno", "soporte"):
            self.assertTrue(d[k]["on"], k)               # 1.3.64: ENCENDIDOS por defecto (Oswaldo, 14 dic 05:42)

    def test_contexto_anat(self):
        from endotrainer.sim3d import contexto as CX
        from endotrainer.sim3d.contexto_vis import FS_CTX
        c = json.load(open(os.path.join(ROOT, "shared", "sim3d_contexto.json"), encoding="utf-8"))
        s = json.dumps(c, ensure_ascii=False)
        self.assertIn('"avance_m": 0.10', s.replace('"avance_m": 0.1,', '"avance_m": 0.10,'))
        self.assertIn('"rampa_m": 0.020', s.replace('"rampa_m": 0.02,', '"rampa_m": 0.020,'))
        self.assertEqual(CX.MATERIALES["grasa"], 8); self.assertIn("vm == 8", FS_CTX)
        orgs = {o["nombre"]: o for o in c["procedimientos"]["colecistectomia"]["contexto"]} if "procedimientos" in c else None
        if orgs:
            self.assertEqual(orgs["Grasa del triángulo: borde fino (visual)"]["material"], "grasa")


class Vasos(unittest.TestCase):
    def test_radios_por_arco(self):
        P = [[0, 0, 0], [0.01, 0, 0], [0.03, 0, 0]]
        r = VP.radios_por_arco(P, [0.001, 0.002, 0.004], 4)
        self.assertTrue(np.allclose(r, [0.001, 0.002, 0.003, 0.004]))
        cfg = {"vaso_proc": {"on": True}, "structures": [{"name": "c", "pts": P, "radius": 0.004, "radii": [0.001, 0.002, 0.004], "ligate": True}]}
        s = VP.preparar_cfg(cfg)["structures"][0]
        self.assertNotIn("radii", s); self.assertEqual(len(s["radios_nodo"]), 10)
        self.assertAlmostEqual(s["radios_nodo"][0], 0.001); self.assertAlmostEqual(s["radios_nodo"][-1], 0.004)
        v = VP.VesselPoly("c", VP.remuestrear(P, 10), np.array(s["radios_nodo"]), 4)
        r0 = [sg.r0 for sg in v.segs]; self.assertTrue(np.all(np.diff(r0) >= -1e-12)); self.assertLess(r0[0], r0[-1])

    def test_locate_vectorizado_igual(self):
        v, m, P = modelo(); rng = np.random.default_rng(1)
        v.segs[7].cut = True
        for p in rng.uniform([-0.005, -0.004, 0.006], [0.037, 0.004, 0.015], (60, 3)):
            best = None
            for k, sg in enumerate(v.segs):
                if sg.cut:
                    continue
                d, t, _ = point_segment(p, sg.p0, sg.p1)
                if best is None or d < best[0]:
                    best = (d, t, k)
            d, s, k = v.locate(p)
            self.assertEqual(k, best[2]); self.assertAlmostEqual(d, best[0], places=12)
            self.assertAlmostEqual(s, (best[2] + best[1]) * v.seg_len(), places=12)

    def test_clasificar_por_extension(self):
        self.assertEqual(VP.clasificar_ext(3.5, 9.7, ZONAS), "prohibida")       # centro 6,6 ('fuera') pero toca la prohibida
        self.assertEqual(VP.clasificar_ext(8.5, 10.5, ZONAS), "proximal1")
        self.assertEqual(VP.clasificar_ext(13.5, 15.5, ZONAS), "proximal2")

    def test_fuga_biliar_y_arterial(self):
        v, m, P = modelo(biliar=True)
        m.cut(v, 0.020, int(0.020 / v.seg_len()), 1.0)
        self.assertEqual([e["tipo"] for e in m.eventos], ["fuga_biliar"]); self.assertEqual(m.bleeds, [])
        self.assertEqual(m.fugas_biliares, 1); self.assertEqual(m.cortes_sangrantes, 0)
        v, m, P = modelo(biliar=False, arterial=True)
        m.cut(v, 0.020, int(0.020 / v.seg_len()), 1.0)
        self.assertEqual([e["tipo"] for e in m.eventos], ["sangrado_arterial"]); self.assertEqual(len(m.bleeds), 1)

    def test_clip_2mm_no_se_funden(self):
        v, m, P = modelo()
        for i, s in enumerate((9.5, 14.5, 26.5)):
            p = en_arco(v, s)
            m.update(1.0 + i * 0.1, {"d": {"pos": p, "jaw": "ABIERTA", "role": "clip"}})
            m.update(1.05 + i * 0.1, {"d": {"pos": p, "jaw": "CERRADA", "role": "clip"}})
        self.assertEqual(len(m.clips), 3); self.assertEqual(len(v.seal_zones()), 3)
        for c in m.clips:
            self.assertLessEqual(c["b_mm"] - c["a_mm"], 3.6)
        self.assertTrue(m.cut_clean_at(v, 0.020))
        self.assertTrue(all(np.allclose(sg.color(), (0.72, 0.10, 0.10)) for sg in v.segs if sg.clip))

    def test_estiramiento_normalizado(self):
        p = VP.parametros({}); P = np.linspace([0, 0, 0], [0.031, 0, 0], 10)
        c = VP.VasoCurva(P, masa_total=p["masa_efectiva_kg"], compliance_dist=p["compliance"], compliance_bend=10.0,
                         gravity=(0, 0, 0), damping=p["damping"], self_collision=False, lra=False)
        c.L = c.L / p["prestretch"]; c.L2 = c.L2 / p["prestretch"]; c.pin(0); c.pin(9); c.lam = p["prestretch"]
        for _ in range(30):
            c.step(DT)
        self.assertAlmostEqual(float(c.stretch().mean()), 1.0, places=2)


class Instrumentos(unittest.TestCase):
    def test_clip_solo_con_flag(self):
        from endotrainer.sim3d.instrumentos import InstrumentSelector, ROLES
        s = InstrumentSelector()
        self.assertNotIn("clip", ROLES)
        vistos = {s.cycle("izquierda") for _ in range(len(ROLES))}; self.assertNotIn("clip", vistos)
        self.assertIsNone(None if s.set_role("izquierda", "clip") != "clip" else 1)
        s.habilitar_clip(); vistos = {s.cycle("izquierda") for _ in range(len(ROLES) + 1)}
        self.assertIn("clip", vistos)

    def test_clip_mesh(self):
        from endotrainer.sim3d.render_gl import clip_mesh
        V, N, F = clip_mesh((0.02, 0.03, 0.01), (1.0, 0, 0), 0.002)
        ext = V.max(0) - V.min(0)
        self.assertAlmostEqual(float(ext[1]), 0.009, delta=0.0012)   # cruza el vaso (~9 mm)
        self.assertEqual(F.max() + 1, len(V))


@unittest.skipUnless(HAVE, "requiere taichi")
class Tejido(unittest.TestCase):
    def tissue(self, proc, over=None, preset="baja"):
        from endotrainer.sim3d.tissue import Tissue3D
        return Tissue3D(app3d._merge(app3d.proc_cfg(proc), over or {}), preset)

    def test_off_bit_a_bit(self):
        from tests.test_v1_3_60_f1 import guion
        for proc in ("pelvis", "colecistectomia"):
            self.assertEqual(guion(self.tissue(proc, {"grasp": {"lift_pausa_aviso": False}, "amort": {"on": False}, "soporte": {"on": False}, "retorno": {"on": False}}, "test")), REF[proc], proc)   # 1.3.64: defaults ON (lift_pausa, amort, soporte, retorno)

    def test_vaso_clips_proximales_conducto_y_fuga(self):
        from tests.test_v1_3_61_f2 import tools, punto
        t = self.tissue("colecistectomia", {"vaso_proc": {"on": True, "legacy": False}, "cvs_gate": None, "clip": {"on": True},
                                            "vaso_zonas": {"Conducto cístico": ZONAS}})
        vp = t.vasos_proc; P = np.asarray(t.scene.structures[vp.idx[0]]["pts"])

        def run(tl, n):
            for _ in range(n):
                t.step(DT, tl, t.t + DT)
        for s in (9.5, 14.5, 26.5):
            run(tools(punto(P, s), "ABIERTA", "clip"), 2); run(tools(punto(P, s), "CERRADA", "clip"), 1); run({}, 1)
        r = vp.report(); self.assertEqual(r["clips"], 3); self.assertEqual(r["sellados_bipolares"], 0)
        zs = [e.get("zona") for e in t.events if e["tipo"] == "vaso_clip"]
        self.assertEqual(zs, ["proximal1", "proximal2", "distal"])
        run(tools(punto(P, 20), "ABIERTA", "tijera"), 2); run(tools(punto(P, 20), "CERRADA", "tijera"), 1); run({}, 2)
        self.assertTrue(vp.cortes[-1]["limpio"]); self.assertEqual(vp.cortes[-1]["proximales"], 2)
        self.assertTrue(vp.cortes[-1]["proximales_ok"])
        # sin clip previo: bipolar en el conducto (registro) y conducto cortado sin sellar = fuga biliar, no sangre
        t = self.tissue("colecistectomia", {"vaso_proc": {"on": True, "legacy": False}, "cvs_gate": None})
        vp = t.vasos_proc; P = np.asarray(t.scene.structures[vp.idx[0]]["pts"])
        run(tools(punto(P, 26), "ABIERTA", "bipolar"), 2); run(tools(punto(P, 26), "CERRADA", "bipolar", True), 62); run({}, 1)
        self.assertIn("sello_energia_conducto", [e["tipo"] for e in t.events])
        run(tools(punto(P, 12), "ABIERTA", "tijera"), 2); run(tools(punto(P, 12), "CERRADA", "tijera"), 1); run({}, 2)
        tipos = [e["tipo"] for e in t.events]
        self.assertIn("vaso_fuga_biliar", tipos); self.assertNotIn("vaso_sangrado_arterial", tipos)
        self.assertEqual([b for b in t.bleeds if b.get("vaso") == vp.vasos[0].name], [])

    def test_asentar_cache_y_home_incremental(self):
        import time
        self.tissue("pelvis", {"soporte": {"on": True}, "amort": {"on": False}}, "test")   # otra cfg: no debe servir su cache (1.3.64: amort ON por defecto)
        ov = {"soporte": {"on": True}}
        from endotrainer.sim3d import xpbd as XP
        n0 = len(XP._XH_CACHE)
        a = time.perf_counter(); t1 = self.tissue("pelvis", ov, "test"); t_a = time.perf_counter() - a
        a = time.perf_counter(); t2 = self.tissue("pelvis", ov, "test"); t_b = time.perf_counter() - a
        self.assertTrue(np.array_equal(t1.solver.xh.to_numpy(), t2.solver.xh.to_numpy()))
        self.assertTrue(np.array_equal(t1.positions(), t2.positions())); self.assertEqual(len(XP._XH_CACHE), n0 + 1)
        t3 = self.tissue("pelvis", {"soporte": {"on": True}, "amort": {"on": False}}, "test")
        self.assertFalse(np.array_equal(t3.solver.xh.to_numpy(), t1.solver.xh.to_numpy()))
        sv = t2.solver; T = np.asarray(t2.scene.T); act = t2.active.copy()
        r0 = sv.home_desconectar(T, act)
        cent = np.asarray(t2.scene.X)[T].mean(1); act2 = act.copy(); act2[np.abs(cent[:, 0] - cent[:, 0].mean()) < 0.003] = False
        r_inc = sv.home_desconectar(T, act2); m_inc = sv.home_mask.copy()
        sv._hd_prev = None; r_full = sv.home_desconectar(T, act2)
        self.assertEqual(r_inc, r_full); self.assertTrue(np.array_equal(m_inc, sv.home_mask)); self.assertGreaterEqual(r_inc, r0)

    def test_soltar_clear_solo_sel_y_lift_pausa(self):
        from tests.test_v1_3_61_retorno import soltar_y_medir
        from tests.test_v1_3_60_f1 import tissue
        t, dz0, zs, ci, p0 = soltar_y_medir(tissue("pelvis", "media", {"retorno": {"on": True}}), retira=False, n=4)
        pin = t.solver.rpin.to_numpy(); idx = np.nonzero(pin)[0]
        self.assertGreater(len(idx), 1)
        t.solver.soltar_clear(idx[:1]); pin2 = t.solver.rpin.to_numpy()
        self.assertEqual(int(pin2[idx[0]]), 0); self.assertEqual(int(pin2.sum()), len(idx) - 1)
        g = {"grasp": {"lift_pausa_aviso": True}, "tear": {"stretch": 9.0, "warn_stretch": 1.0001}}
        t = self.tissue("pelvis", g, "test")
        for _ in range(20):
            t.step(DT, {}, t.t + DT)
        x = t.positions(); vs = t._surface_verts(); p = x[vs[np.argmax(x[vs, 2])]].astype(float)
        for jaw, n in (("ABIERTA", 2), ("CERRADA", 30)):
            for _ in range(n):
                t.step(DT, {"izquierda": {"pos": p, "jaw": jaw, "cautery": False}}, t.t + DT)
        g_ = t.grab.get("izquierda")
        self.assertIsNotNone(g_); self.assertLess(g_.get("lift_a", 0.0), 30 * DT / t.cfg["grasp"]["lift_time"] - 1e-9)


class Version(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.70")


if __name__ == "__main__":
    unittest.main()
