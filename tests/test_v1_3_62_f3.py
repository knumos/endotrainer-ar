"""1.3.62 Bloque D F3 (Phys, SPEC_BLOQUE_D.md §F3): sangrado procedural (sangrado_proc.py). Q ~ r^4 (1,5 ml/s a 2 mm,
tope 3 ml/s), pulso 75 lpm, chorro 0,5-0,9 m/s, charco con agua, control (presion <= 5 mm -> x0,1; venoso coagula a
20 s; arterial: sellado bipolar o vaso vivo sellado), succion 8 ml/s en r <= 6 mm e irrigacion. OFF por defecto:
bit a bit 1.3.61 (hashes de test_v1_3_60_f1)."""
import json, os, unittest
import numpy as np

from endotrainer.sim3d import sangrado_proc as SP
from endotrainer.sim3d import metricas_uniformes as MU
from endotrainer.sim3d.vessel_energy import SELLADO_OK, T_SELLO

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
ON = {"sangrado_proc": {"on": True}, "succion": {"on": True}}
V1362 = ["sangre_ml", "sangrado_control_s", "sellados_bipolares", "cortes_sangrantes_proc", "grapado_espera_s",
         "contratraccion_pct", "succion_ml", "vesicula_perforaciones"]


class Parametros(unittest.TestCase):
    def test_defectos_spec(self):
        self.assertEqual(SP.SANGRADO_PROC_DEFECTO, {"on": False}); self.assertFalse(SP.SUCCION_DEFECTO["on"])
        s, su = SP.parametros({})
        self.assertEqual((s["q_ref_ml_s"], s["r_ref_mm"], s["q_max_ml_s"], s["pulso_lpm"]), (1.5, 2.0, 3.0, 75.0))
        self.assertEqual((s["pulso_base"], s["pulso_amp"], list(s["chorro_v_m_s"])), (0.45, 0.55, [0.5, 0.9]))
        self.assertEqual((s["presion_radio_mm"], s["presion_factor"], s["venoso_coag_s"]), (5, 0.1, 20))
        self.assertEqual((su["tasa_ml_s"], su["radio_mm"]), (8.0, 6.0))
        self.assertFalse(SP.activo({})); self.assertTrue(SP.activo({"succion": {"on": True}}))

    def test_json_off(self):
        d = json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["sim3d_gpu"]
        self.assertFalse(d["sangrado_proc"]["on"]); self.assertFalse(d["succion"]["on"])
        self.assertEqual(d["sangrado"]["q_ref_ml_s"], 1.5); self.assertEqual(d["succion"]["tasa_ml_s"], 8)

    def test_caudal_r4_y_tope(self):
        self.assertAlmostEqual(SP.caudal(0.002), 1.5); self.assertAlmostEqual(SP.caudal(0.001), 0.09375)
        self.assertAlmostEqual(SP.caudal(0.0022), 1.5 * 1.1 ** 4, places=6); self.assertEqual(SP.caudal(0.004), 3.0)

    def test_pulso(self):
        t = np.arange(0, 2.0, 1e-3); q = np.array([SP.pulso(1.0, x) for x in t])
        self.assertAlmostEqual(q.min(), 0.45, places=3); self.assertAlmostEqual(q.max(), 1.0, places=3)
        picos = np.nonzero((q[1:-1] > q[:-2]) & (q[1:-1] >= q[2:]))[0]
        self.assertAlmostEqual(float(np.diff(t[picos]).mean()), 60 / 75, places=2)

    def test_columnas_csv_al_final(self):
        from endotrainer.sim3d import scoring, entrenamiento
        self.assertEqual(MU.COLUMNAS_V1362, V1362); self.assertEqual(MU.COLUMNAS[-8:], V1362)
        self.assertEqual([c for c in scoring.COLUMNS if c in V1362], V1362); self.assertEqual(scoring.COLUMNS.index(V1362[0]), scoring.COLUMNS.index("grapados") + 1)   # 1.3.64: p1_* (Anat) despues, al final
        self.assertEqual(entrenamiento.COLUMNS[-8:], V1362)
        i = scoring.COLUMNS.index("grapados"); self.assertEqual(scoring.COLUMNS[i + 1:i + 9], V1362)

    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.67")
        self.assertEqual(json.load(open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8"))["version"], "1.3.67")

    def test_glsl_inyeccion(self):
        from endotrainer.sim3d import sangre_vis as SV
        from endotrainer.sim3d.render_gl import FS_MESH as FS
        fs = SV.inject_fs_proc(FS)
        for k in ("bl_pool_on", "uniform sampler2D bl_pool", "pa.r + pa.b", "exp(-vec3("):
            self.assertIn(k, fs)
        self.assertNotIn("bl_pool_on", FS)


@unittest.skipUnless(HAVE, "taichi no disponible")
class Fluido(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d.tissue import Tissue3D
        cls.T = Tissue3D

    def tissue(self, proc="colecistectomia", extra=ON, preset="baja"):
        cfg = app3d.proc_cfg(proc)
        return self.T(app3d._merge(cfg, extra) if extra else cfg, preset)

    def fuente(self, t, kind=None, critica=True, radio=None):
        """Desgarro en un vertice de superficie superior cuya estructura critica mas cercana es de ese tipo."""
        x = t.positions(); vs = t._surface_verts(); vs = vs[np.argsort(-x[vs, 2])][:400]
        sts = {q["name"]: q for q in t.scene.structures}
        for vi in vs:
            p = x[vi].astype(float)
            if kind is not None:
                st = sts.get(t.nearest_critical(p)[0], {})
                if kind not in str(st.get("kind", "")) or (radio is not None and abs(float(st.get("radius", 0)) - radio) > 1e-9):
                    continue
            t.bleeds.append({"p": p.copy(), "t0": t.t, "coag": None, "critica": critica})
            return p
        self.fail("sin vertice para " + str(kind))

    def avanza(self, fl, tools, n, t0):
        for k in range(n):
            fl.preparar({h: dict(v) for h, v in tools.items()} if tools else {})
            if tools:
                fl._tools = {h: ({**v, "jaw": "ABIERTA", "cautery": False} if v.get("role") == "succion" else v) for h, v in tools.items()}
            fl.update(t0 + (k + 1) * DT, DT)
        return t0 + n * DT

    def test_off_bit_a_bit(self):
        from tests.test_v1_3_60_f1 import guion
        for proc in ("pelvis", "colecistectomia"):
            t = self.tissue(proc, {"sangrado_proc": {"on": False}, "succion": {"on": False}, "grasp": {"lift_pausa_aviso": False}, "amort": {"on": False}, "soporte": {"on": False}, "retorno": {"on": False}}, "test")
            self.assertIsNone(getattr(t, "fluido", None))
            self.assertEqual(guion(t), REF[proc], proc)

    def test_arterial_masa_succion_irrigacion(self):
        t = self.tissue(); fl = t.fluido
        p = self.fuente(t, "arter", radio=0.002); now = self.avanza(fl, {}, 1, t.t)
        f = fl.fuentes[0]
        self.assertEqual(f["tipo"], "arterial"); self.assertAlmostEqual(f["Q"], 1.5)
        ev = [e for e in t.events if e["tipo"] == "sangrado_proc"]; self.assertEqual(ev[-1]["q_ml_s"], 1.5)
        now = self.avanza(fl, {}, 180, now)
        b = fl.balance(); self.assertAlmostEqual(b["sangre_contada_ml"], b["sangre_emitida_ml"], delta=0.01 * b["sangre_emitida_ml"])
        self.assertGreater(b["sangre_emitida_ml"], 3 * 1.5 * 0.6)
        # succion: a 3 mm del punto, 1 s -> <= 8 ml/s; lejos (80 mm encima, fuera del alcance) nada
        lejos = {"d": {"pos": p + np.array([0, 0, 0.08]), "jaw": "CERRADA", "cautery": False, "role": "succion"}}
        s0 = fl.succion_b_ml; now = self.avanza(fl, lejos, 30, now); self.assertEqual(fl.succion_b_ml, s0)
        cerca = {"d": {"pos": p + np.array([0.003, 0, 0.002]), "jaw": "CERRADA", "cautery": False, "role": "succion"}}
        now = self.avanza(fl, cerca, 60, now); sm = fl.succion_b_ml + fl.succion_w_ml - s0
        self.assertGreater(sm, 0.5); self.assertLessEqual(sm, 8.0 * 1.0 + 1e-6)
        # irrigacion 1 s = 10 ml de agua contados
        irr = {"d": {"pos": p + np.array([0.003, 0, 0.01]), "jaw": "ABIERTA", "cautery": True, "role": "succion"}}
        now = self.avanza(fl, irr, 60, now); now = self.avanza(fl, {}, 60, now)
        b = fl.balance()
        self.assertAlmostEqual(b["agua_irrigada_ml"], 10.0, places=6)
        self.assertAlmostEqual(b["agua_contada_ml"], b["agua_irrigada_ml"], delta=0.01 * b["agua_irrigada_ml"])
        self.assertAlmostEqual(b["sangre_contada_ml"], b["sangre_emitida_ml"], delta=0.01 * b["sangre_emitida_ml"])
        r = fl.report()
        for k in ("sangre_ml", "sangrado_control_s", "succion_ml", "balance", "fuentes"):
            self.assertIn(k, r)

    def test_presion_menos_de_1s_y_bipolar(self):
        t = self.tissue(); fl = t.fluido
        p = self.fuente(t, "arter", radio=0.002); now = self.avanza(fl, {}, 30, t.t); f = fl.fuentes[0]
        g = {"d": {"pos": p, "jaw": "CERRADA", "cautery": False, "role": "grasper"}}
        now = self.avanza(fl, g, 60, now)
        self.assertLessEqual(f["k"], 0.101); self.assertIsNone(f["stop"])
        now = self.avanza(fl, {}, 60, now); self.assertGreater(f["k"], 0.95)
        mono = {"d": {"pos": p, "jaw": "CERRADA", "cautery": True, "role": "monopolar", "modo_energia": "Max"}}
        now = self.avanza(fl, mono, 90, now); self.assertIsNone(f["stop"])
        t_b = now
        bip = {"d": {"pos": p, "jaw": "CERRADA", "cautery": True, "role": "bipolar", "modo_energia": "Max"}}
        now = self.avanza(fl, bip, 75, now)
        self.assertEqual(f["como"], "bipolar"); self.assertGreaterEqual(f["stop"] - t_b, T_SELLO["Max"] * SELLADO_OK - 2 * DT)
        self.assertEqual(f["q"], 0.0); self.assertIsNotNone(f["b"]["coag"])
        self.assertTrue(any(e["tipo"] == "sangrado_detenido" and e["como"] == "bipolar" for e in t.events))

    def test_venoso_coagula_20s_y_menor(self):
        t = self.tissue(); fl = t.fluido
        self.fuente(t, "ven"); self.fuente(t, None, critica=False)
        now = self.avanza(fl, {}, 1, t.t)
        fv, fm = fl.fuentes
        self.assertEqual(fv["tipo"], "venoso"); self.assertAlmostEqual(fv["Q"], 1.5 * 0.5 ** 4)
        self.assertEqual(fm["tipo"], "menor"); self.assertAlmostEqual(fm["Q"], 1.5 * 0.25 ** 4)
        now = self.avanza(fl, {}, int(19.5 / DT), now); self.assertIsNone(fv["stop"])
        now = self.avanza(fl, {}, 60, now)
        self.assertEqual(fv["como"], "coagulo_espontaneo"); self.assertEqual(fm["como"], "coagulo_espontaneo")
        self.assertAlmostEqual(fl.control_s(), 40.0, delta=0.1)

    def test_rol_succion_no_agarra_ni_quema_y_humo(self):
        t = self.tissue(); fl = t.fluido
        x = t.positions(); vs = t._surface_verts(); p = x[vs[np.argmax(x[vs, 2])]].astype(float)
        tl = {"d": {"pos": p, "jaw": "CERRADA", "cautery": True, "role": "succion"}}
        out = fl.preparar(tl)
        self.assertEqual(out["d"]["jaw"], "ABIERTA"); self.assertFalse(out["d"]["cautery"]); self.assertEqual(tl["d"]["jaw"], "CERRADA")
        for _ in range(10):
            t.step(DT, {"d": {"pos": p - np.array([0, 0, 0.001]), "jaw": "CERRADA", "cautery": True, "role": "succion"}}, t.t + DT)
        self.assertFalse(t.grab.get("d"))
        self.assertFalse(any(e["tipo"] in ("coagulacion", "quemadura", "energia") for e in t.events))
        t.smoke = np.array([[*(p + [0, 0, 0.005]), 0, 0, 0, 0], [*(p + [0, 0, 0.04]), 0, 0, 0, 0]], np.float32)
        fl.preparar({"d": {"pos": p, "jaw": "CERRADA", "cautery": False, "role": "succion"}}); fl.update(t.t + DT, DT)
        self.assertEqual(len(t.smoke), 1); self.assertEqual(fl.humo_aspirado, 1)

    def test_metricas_csv_on(self):
        m = MU.MetricasUniformes() if hasattr(MU, "MetricasUniformes") else None
        if m is None:
            self.skipTest("sin clase de metricas")
        m.extra.update({"sangre_ml": 1.234, "succion_ml": 2.0})
        r = m.report()
        self.assertEqual(r["sangre_ml"], 1.23); self.assertEqual(r["succion_ml"], 2.0); self.assertEqual(r["vesicula_perforaciones"], 0.0)


if __name__ == "__main__":
    unittest.main()
