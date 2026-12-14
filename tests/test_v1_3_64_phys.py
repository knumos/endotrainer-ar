"""1.3.64 (Phys): parche de la revision de F3: sellado continuo, clip controla el sangrado, API de fuentes (fluido/q_mult),
gotas independientes del fps, calentar() sin cambio de estado. Todo con sangrado_proc.on (OFF por defecto)."""
import unittest
import numpy as np
from endotrainer.sim3d import app3d, backend
backend.init(["cpu"], verbose=False)
from endotrainer.sim3d.tissue import Tissue3D
DT = 1 / 60
T = lambda p, jw, role, en=False: {"d": {"pos": p, "jaw": jw, "cautery": en, "role": role, "modo_energia": "Max"}}


def montar(extra=None, preset="baja"):
    c = app3d._merge(app3d.proc_cfg("colecistectomia"), {"vaso_proc": {"on": True, "legacy": False}, "sangrado_proc": {"on": True}, **(extra or {})})
    t = Tissue3D(c, preset); vp = t.vasos_proc; j = [i for i, v in enumerate(vp.vasos) if v.name.startswith("A. c")][0]
    P = np.asarray(t.scene.structures[vp.idx[j]]["pts"], float); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    at = lambda smm: np.array([np.interp(smm / 1000, d, P[:, k]) for k in range(3)])

    def st(tl, n):
        for _ in range(n): t.step(DT, tl, t.t + DT)
    st({}, 10); mid = d[-1] * 500
    st(T(at(mid), "ABIERTA", "tijera"), 2); st(T(at(mid), "CERRADA", "tijera"), 1); st({}, 20)
    return t, vp, at, st, mid


class Fix(unittest.TestCase):
    def test_sellado_continuo(self):
        t, vp, at, st, mid = montar(); b = vp.model.bleeds[0]; p = at(mid)
        st(T(p, "ABIERTA", "bipolar"), 1); st(T(p, "CERRADA", "bipolar", True), 30); self.assertIsNone(b.controlled_t)
        st({}, 40); self.assertEqual(b.sello_s, 0.0)
        st(T(p, "CERRADA", "bipolar", True), 30); self.assertIsNone(b.controlled_t)
        st(T(p, "CERRADA", "bipolar", True), 40); self.assertIsNotNone(b.controlled_t); self.assertIsNotNone(t.fluido.fuentes[0]["stop"])

    def test_clip_controla_el_cabo(self):
        t, vp, at, st, mid = montar(); b = vp.model.bleeds[0]
        for s_ in (mid - 1.5, mid + 1.5):
            st(T(at(s_), "ABIERTA", "clip"), 2); st(T(at(s_), "CERRADA", "clip"), 2); st({}, 6)
        st({}, 20); self.assertIsNotNone(b.controlled_t); self.assertIsNotNone(t.fluido.fuentes[0]["stop"])

    def test_api_fuente_f4(self):
        t, vp, at, st, mid = montar(); fl = t.fluido; x = t.positions(); vs = t._surface_verts(); pp = x[vs[np.argmax(x[vs, 2])]].astype(float)
        t.bleeds.append({"p": pp, "t0": t.t, "coag": None, "critica": False, "fluido": {"tipo": "venoso", "r_mm": 0.8}, "q_mult": 0.5})
        st({}, 5); f = fl.fuentes[-1]
        self.assertEqual(f["tipo"], "venoso"); self.assertAlmostEqual(f["r"], 0.0008); self.assertAlmostEqual(f["q"], 0.5 * f["Q"], places=6)
        t.bleeds[-1]["q_mult"] = 0.0; st({}, 3); self.assertEqual(fl.fuentes[-1]["q"], 0.0)
        b = fl.balance(); self.assertAlmostEqual(b["sangre_contada_ml"], b["sangre_emitida_ml"], delta=0.01 * b["sangre_emitida_ml"] + 1e-9)

    def test_gotas_independientes_del_fps(self):
        from endotrainer.sim3d import sangre_vis as SV
        cnt = [0]; orig = SV.Gotas.emitir

        def em(self, p, tipo, n, vol, seed):
            if tipo == "arterial":
                cnt[0] += int(min(n, self.cap - len(self.d)))
            return orig(self, p, tipo, n, vol, seed)
        SV.Gotas.emitir = em
        try:
            r = {}
            for fps in (30, 120):
                c = app3d._merge(app3d.proc_cfg("colecistectomia"), {"sangrado_proc": {"on": True}}); t = Tissue3D(c, "baja")
                s = next(q for q in t.scene.structures if q["name"].startswith("A. c")); pts = np.asarray(s["pts"], float)
                t.bleeds.append({"p": pts[len(pts) // 2].copy(), "t0": t.t, "coag": None, "critica": False, "vaso": s["name"]})
                cnt[0] = 0; h = 1.0 / fps
                for k in range(3 * fps):
                    t.step(h, {}, t.t + h)
                r[fps] = cnt[0] / 3.0
        finally:
            SV.Gotas.emitir = orig
        self.assertGreater(r[30], 20.0); self.assertAlmostEqual(r[120] / r[30], 1.0, delta=0.15)

    def test_calentar_no_cambia_estado(self):
        c = app3d._merge(app3d.proc_cfg("colecistectomia"), {})
        a, b = Tissue3D(c, "baja"), Tissue3D(c, "baja"); b.calentar()
        for _ in range(15): a.step(DT, {}, a.t + DT); b.step(DT, {}, b.t + DT)
        self.assertTrue(np.array_equal(a.positions(), b.positions()))


if __name__ == "__main__":
    unittest.main()
