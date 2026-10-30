"""Tejido 2D (modo 6): agarre/traccion/suelta/desgarro, ganglios moviles, vasos fijos, limpieza con pinza abierta, coste."""
import math, time, unittest
import numpy as np
from endotrainer import shared
from endotrainer.core.tissue import TissueSim
from endotrainer.core.grasp import OPEN, CLOSED


def fat_box(x, y):   # grasa analitica para pruebas (misma funcion en la prueba de paridad JS)
    return -0.6 <= x <= 0.6 and -0.6 <= y <= 0.8


def tissue_seq():
    """Secuencia determinista: abre, cierra en (0,0.2), tracciona 0.15, suelta, recupera, cierra y tracciona hasta desgarrar."""
    seq = [((0.0, 0.2), OPEN)] * 3 + [((0.0, 0.2), CLOSED)] * 2
    seq += [((0.015 * k, 0.2 - 0.01 * k), CLOSED) for k in range(1, 11)]
    seq += [((0.15, 0.1), OPEN)] * 40 + [((0.0, 0.2), CLOSED)] * 2
    seq += [((-0.03 * k, 0.2 + 0.02 * k), CLOSED) for k in range(1, 12)] + [((0.3, 0.3), OPEN)] * 5
    return seq


def run_seq(seq):
    t = TissueSim(shared.data()["tissue"]); snaps = []
    for i, (p, s) in enumerate(seq):
        t.step({"izquierda": p}, {"izquierda": s}, fat_box, 1000 + 0.05 * i)
        snaps.append(t.max_disp())
    return t, snaps


class TestTissue(unittest.TestCase):
    def test_mesh_capped(self):
        t = TissueSim(shared.data()["tissue"])
        self.assertLessEqual(t.n_nodes, shared.data()["tissue"]["max_nodes"])
        t2 = TissueSim({**shared.data()["tissue"], "spacing": 0.02})
        self.assertLessEqual(t2.n_nodes, shared.data()["tissue"]["max_nodes"])

    def test_grab_traction_release_tear(self):
        seq = tissue_seq()
        t, snaps = run_seq(seq)
        self.assertEqual(t.grabs, 2)
        self.assertGreater(snaps[14], 0.12)                 # traccion: el tejido sigue a la punta
        self.assertLess(snaps[14 + 40], 0.01)               # suelta: vuelve a reposo
        self.assertEqual(len(t.tears), 1)
        e = t.tears[0]
        self.assertGreater(e["traccion"], shared.data()["tissue"]["tear_traction"])
        self.assertEqual(e["sangrado"], "menor")
        self.assertEqual(t.report()["desgarros"], 1)

    def test_no_grab_without_fat_or_open(self):
        t = TissueSim(shared.data()["tissue"])
        for i in range(5):
            t.step({"izquierda": (1.5, 0.95)}, {"izquierda": OPEN if i < 2 else CLOSED}, fat_box, i * 0.05)
        t.step({"izquierda": (0, 0)}, {"izquierda": OPEN}, fat_box, 1)
        self.assertEqual(t.grabs, 0)

    def test_overlay_nodes_move_vessels_fixed_and_open_clears(self):
        from endotrainer.core.app import State, tissue_demo
        st = State({}); ov = st.modes[6]; T = st.transform(1280, 720)
        node = next(s for s in ov.anatomy if s.kind == "ganglio")
        vessels = {s.name: list(s.pts) for s in ov.anatomy if s.kind in ("arteria", "vena", "nervio")}

        class G: state = {}
        cx, cy = node.rest_pts[0]
        g = G()
        g.state = {"izquierda": OPEN}; ov.update_grasp({"izquierda": T.to_px(cx + 0.05, cy)}, {}, g, T, 0)
        g.state = {"izquierda": CLOSED}; ov.update_grasp({"izquierda": T.to_px(cx + 0.05, cy)}, {}, g, T, 0.05)
        for k in range(1, 6):
            ov.update_grasp({"izquierda": T.to_px(cx + 0.05 + 0.02 * k, cy)}, {}, g, T, 0.05 + 0.05 * k)
        self.assertGreater(node.pts[0][0] - cx, 0.03)       # el ganglio se mueve con su paquete de grasa
        for s in ov.anatomy:
            if s.name in vessels:
                self.assertEqual(s.pts, vessels[s.name])
        before = ov.metrics(1)["zona_objetivo_despejada_pct"]
        g.state = {"izquierda": OPEN}
        ov.update_grasp({"izquierda": T.to_px(0.1, 0.0)}, {"izquierda": T.to_px(0.1, 0.0)}, g, T, 1)   # ABIERTA limpia
        self.assertGreater(ov.metrics(1)["zona_objetivo_despejada_pct"], before)

    def test_pipeline_demo_and_frame_time(self):
        from endotrainer.core.app import tissue_demo
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            rep, saved, times = tissue_demo(d, 1280, 720, {})
        self.assertEqual((rep["agarres_grasa"], rep["desgarros"]), (2, 1))
        t = TissueSim(shared.data()["tissue"]); seq = tissue_seq(); t0 = time.perf_counter()
        for i, (p, s) in enumerate(seq):
            t.step({"izquierda": p}, {"izquierda": s}, fat_box, i * 0.05)
        sim_ms = 1000 * (time.perf_counter() - t0) / len(seq)
        print(f"\n[tejido] sim Python {sim_ms:.2f} ms/paso, frame completo medio {1000 * np.mean(times):.1f} ms ({t.n_nodes} nodos)")
        self.assertLess(sim_ms, 8.0)


if __name__ == "__main__":
    unittest.main()
