"""Paridad Python <-> Web: build no obsoleto, mismos modos/estructuras, y geometria/hit-tests identicos (via node)."""
import json, os, re, shutil, subprocess, sys, tempfile, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_web  # noqa: E402
from endotrainer import shared  # noqa: E402
from endotrainer.core.alerts import AlertManager  # noqa: E402
from endotrainer.core.geometry import bevel_transform  # noqa: E402
from endotrainer.overlays import build_modes  # noqa: E402

NODE = shutil.which("node")


def embedded_data():
    html = open(build_web.OUT, encoding="utf-8").read()
    m = re.search(r'<script id="endotrainer-data" type="application/json">(.*?)</script>', html, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))


WEB_CONGELADA = ("version web CONGELADA desde 1.3.43 (decision de Oswaldo): web/index.html no se regenera; "
                 "solo difiere por la version y la seccion sim3d_gpu del escritorio")

# 1.3.45: claves del JSON compartido que la web NO lee (solo escritorio). sim3d_gpu es el simulador 3D de escritorio
# (la web no tiene 3D: ni web/ ni tools/build_web.py la usan). Asi el recorte del duodeno critico de la colecistectomia
# (revision de Anat) no obliga a regenerar la web congelada.
SOLO_ESCRITORIO = ("version", "sim3d_gpu")


def _only_version_differs():
    """1.3.43: True si el JSON embebido es el compartido salvo la clave version (cambio solo del escritorio).
    1.3.45: tambien se ignora sim3d_gpu (solo escritorio)."""
    emb, sh = dict(embedded_data()), dict(shared.data())
    return emb.get("version") != sh.get("version") and {k: v for k, v in emb.items() if k not in SOLO_ESCRITORIO} == \
        {k: v for k, v in sh.items() if k not in SOLO_ESCRITORIO}


class TestWebBuild(unittest.TestCase):
    def test_build_not_stale(self):
        self.assertTrue(os.path.exists(build_web.OUT), "falta web/index.html: python tools/build_web.py")
        html = open(build_web.OUT, encoding="utf-8").read()
        if html != build_web.build() and _only_version_differs():
            from unittest.mock import patch
            emb = embedded_data()
            data = dict(shared.data(), **{k: emb[k] for k in SOLO_ESCRITORIO if k in emb})
            read = build_web.read
            with patch.object(build_web, "read", side_effect=lambda p: json.dumps(data, ensure_ascii=False, indent=1) if p == build_web.DATA else read(p)):
                same = html == build_web.build()
            if same:
                self.skipTest(WEB_CONGELADA)
        self.assertEqual(html, build_web.build(),
                         "web/index.html desactualizado (fuentes o shared JSON cambiaron): python tools/build_web.py")

    def test_embedded_json_equals_shared(self):
        if _only_version_differs():
            self.skipTest(WEB_CONGELADA)
        self.assertEqual(embedded_data(), shared.data())

    def test_version_is_literal_html_text(self):
        from unittest.mock import patch
        data = dict(shared.data(), version='1.3.11 & laboratorio <educativo> "demo"')
        read = build_web.read
        with patch.object(build_web, "read", side_effect=lambda p: json.dumps(data) if p == build_web.DATA else read(p)):
            html = build_web.build()
        self.assertIn("<title>Endotrainer AR (web) v1.3.11 &amp; laboratorio &lt;educativo&gt; &quot;demo&quot;</title>", html)

    @unittest.skipIf(NODE is None, "node no instalado")
    def test_ui_literal_text_regressions(self):
        r = subprocess.run([NODE, "--test", os.path.join(ROOT, "tests", "js", "ui.test.js"), os.path.join(ROOT, "tests", "js", "content.test.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_same_modes_and_structures(self):
        web, py = embedded_data(), build_modes({})
        self.assertEqual([(m["id"], m["name"]) for m in web["modes"]], [(k, ov.name) for k, ov in py.items()])
        for m in web["modes"]:
            raw = web["anatomy_sets"][m["anatomy_set"]] if "anatomy_set" in m else m.get("anatomy", [])
            self.assertEqual([s["name"] for s in raw], [s.name for s in py[m["id"]].anatomy], m["name"])
            self.assertEqual(m["legend"], [list(x) for x in py[m["id"]].legend])


@unittest.skipIf(NODE is None, "node no instalado: se omite la paridad JS")
class TestJsParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.configs = [dict(w=1280, h=720, bevel=0, lock=False, mode=2), dict(w=1024, h=768, bevel=45, lock=False, mode=4),
                       dict(w=1920, h=1080, bevel=-30, lock=True, mode=5), dict(w=1180, h=820, bevel=90, lock=False, mode=3),
                       dict(w=640, h=480, bevel=15, lock=False, mode=6), dict(w=1280, h=720, bevel=0, lock=False, mode=1)]
        modes = build_modes({})
        cases = {"data_path": shared.DATA_PATH, "transforms": []}
        for c in cls.configs:
            c["scale"] = modes[c["mode"]].scale
            T = bevel_transform(c["w"], c["h"], c["bevel"], c["lock"], c["scale"], shared.data()["optic"]["bevel_offset"])
            # puntos aleatorios + puntos sobre/cerca de cada estructura (donde importan los umbrales)
            px = [[float(x), float(y)] for x, y in rng.uniform([0, 0], [c["w"], c["h"]], (40, 2))]
            for s in modes[c["mode"]].anatomy:
                for p in s.pts:
                    for d in (0.0, 0.03, 0.08, 0.15):
                        X, Y = T.to_px_f(p[0] + d, p[1] - d / 2); px.append([X, Y])
            c["norm_pts"] = rng.uniform(-1.5, 1.5, (30, 2)).tolist(); c["px_pts"] = px
            cases["transforms"].append({k: c[k] for k in ("w", "h", "bevel", "lock", "scale", "mode", "norm_pts", "px_pts")})
            c["T"] = T
        path = []
        for row, y in enumerate(np.linspace(-0.38, 0.38, 7)):
            xs = np.linspace(-0.15, 0.5, 14); xs = xs if row % 2 == 0 else xs[::-1]
            path += [[float(x), float(y)] for x in xs]
        cls.path = path[: int(len(path) * 0.7)]
        cases["dissection_path"] = cls.path
        from tests.test_grasp import HYST_SEQ
        cases["grasp_seq"] = HYST_SEQ
        # antirrebote + oclusion con los valores por defecto (dt 33 ms): rebote corto, cierre real, perdida breve y larga
        cls.db_seq = [0.08] * 3 + [0.02, 0.08] + [0.08] * 2 + [0.02] * 5 + [None] * 4 + [0.02] * 3 + [None] * 12 + [0.08] * 2
        cases["grasp_db_seq"] = cls.db_seq
        from tests.test_grasp_debounce import TIMED_SEQ
        cases["grasp_timed"] = TIMED_SEQ
        Tg = bevel_transform(1280, 720, 30, False, 1.0, shared.data()["optic"]["bevel_offset"])
        cls.Tg = Tg
        cls.grasp_pts = [list(Tg.to_px_f(*p)) for s in modes[2].anatomy for p in s.pts] + rng.uniform([0, 0], [1280, 720], (30, 2)).tolist()
        cases["grasp_pts"] = cls.grasp_pts
        from tests.test_tissue import tissue_seq
        cases["tissue_seq"] = [[list(p), s] for p, s in tissue_seq()]
        from tests.test_suture import suture_seq
        cases["suture_seq"] = [np.asarray(p, float).ravel().tolist() for p in suture_seq()]
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(cases, f); f.close()
        out = subprocess.run([NODE, os.path.join(ROOT, "tools", "js_parity_runner.js"), f.name], capture_output=True, text=True, check=True)
        os.unlink(f.name)
        cls.js, cls.modes = json.loads(out.stdout), modes

    def test_modes_and_structures_js(self):
        self.assertEqual([tuple(x) for x in self.js["modes"]], [(k, ov.name) for k, ov in self.modes.items()])
        for k, ov in self.modes.items():
            self.assertEqual(self.js["structures"][str(k)], [s.name for s in ov.anatomy])

    def test_transform_and_hit_tests(self):
        for c, r in zip(self.configs, self.js["transforms"]):
            T, structs = c["T"], self.modes[c["mode"]].anatomy
            self.assertEqual([list(T.to_px(*p)) for p in c["norm_pts"]], r["to_px"], c)
            np.testing.assert_allclose([T.to_norm(*p) for p in c["px_pts"]], r["to_norm"], atol=1e-9)
            py = [[s.distance_px(p, T) for s in structs] for p in c["px_pts"]]
            np.testing.assert_allclose(py, r["dist"], rtol=0, atol=1e-3,  # zona: cv2.pointPolygonTest en float32
                                       err_msg=str({k: c[k] for k in ("w", "h", "bevel", "mode")}))
            self.assertEqual([list(s.label_point(T)) for s in structs], r["labels"])
            am = AlertManager({})
            lv = []
            for p in c["px_pts"]:
                am.update({"izquierda": tuple(p), "derecha": None}, structs, T, 0.0); lv.append(am.levels); am.reset()
            edge = [min((abs(d - t * T.u) for d in py[i] for t in (am.warn, am.crit)), default=1) < 1e-3 for i in range(len(lv))]
            for i, (a, b) in enumerate(zip(lv, r["levels"])):
                if edge[i]:   # justo en el umbral: float32 de OpenCV vs float64 de JS, no comparable
                    continue
                self.assertEqual(a, b, (c["mode"], c["bevel"], i, c["px_pts"][i], py[i], r["dist"][i], am.warn * T.u))

    def test_dissection_metrics_close(self):
        ov = build_modes({})[6]
        from endotrainer.core.geometry import Transform
        T = Transform(1280, 720)
        for i, (x, y) in enumerate(self.path):
            ov.update({"izquierda": T.to_px_f(x, y)}, T, 1000 + i * 0.25)
        m_py, m_js = ov.metrics(1000 + len(self.path) * 0.25), self.js["dissection"]["metrics"]
        self.assertAlmostEqual(m_py["zona_objetivo_despejada_pct"], m_js["zona_objetivo_despejada_pct"], delta=1.5)
        self.assertEqual(m_py["ganglios_expuestos"], m_js["ganglios_expuestos"])
        self.assertEqual(m_py["ganglios_total"], m_js["ganglios_total"])
        self.assertAlmostEqual(m_py["tiempo_s"], m_js["tiempo_s"], delta=0.01)
        for s in ov.anatomy:
            self.assertAlmostEqual(ov.exposure(s), self.js["dissection"]["exposure"][s.name], delta=0.05, msg=s.name)

    def test_grasp_parity(self):
        from tests.test_grasp import HYST_SEQ, hyst_states
        from endotrainer.core.grasp import GraspMonitor
        states, g = hyst_states(HYST_SEQ)
        self.assertEqual(states, self.js["grasp"]["states"])
        self.assertEqual(g.report(), self.js["grasp"]["report"])
        A, crit = self.modes[2].anatomy, []
        for p in self.grasp_pts:
            g2 = GraspMonitor(shared.data()["grasp"])   # valores por defecto compartidos (antirrebote 0,08 s: el cierre se confirma en el 3.er frame)
            g2.update({"izquierda": 0.1}, {"izquierda": p}, A, self.Tg, 0); g2.update({"izquierda": 0.0}, {"izquierda": p}, A, self.Tg, 0.1); g2.update({"izquierda": 0.0}, {"izquierda": p}, A, self.Tg, 0.2)
            crit.append(g2.events[0]["estructura_critica"])
        self.assertEqual(crit, self.js["grasp"]["crit"])
        self.assertTrue(any(crit) and not all(crit))

    def test_grasp_debounce_parity(self):
        from endotrainer.core.grasp import GraspMonitor
        g = GraspMonitor(shared.data()["grasp"]); st = []
        for i, o in enumerate(self.db_seq):
            g.update({"izquierda": o}, {}, [], None, i / 30); st.append(g.state["izquierda"])
        self.assertEqual(st, self.js["grasp_db"]["states"])
        self.assertEqual(g.report(), self.js["grasp_db"]["report"])
        self.assertEqual(g.grasps["izquierda"], 1)   # el rebote de 1 frame no cuenta; la oclusion breve mantiene; la larga suelta (None)
        self.assertIn(None, st)
        from tests.test_grasp_debounce import TIMED_SEQ, run
        st2, g2 = run(TIMED_SEQ)
        self.assertEqual(st2, self.js["grasp_timed"]["states"]); self.assertEqual(g2.report(), self.js["grasp_timed"]["report"])

    def test_suture_parity(self):
        from tests.test_suture import suture_seq, run_seq
        py, js = run_seq(suture_seq()).report(), self.js["suture"]
        self.assertEqual(py["puntos_hechos"], js["puntos_hechos"]); self.assertEqual(py["tension"], js["tension"])
        for a, b in zip(py["por_punto"], js["por_punto"]):
            for k in ("cruce", "desviacion", "espaciado", "tension_sag", "tension", "centrado", "espaciado_ok"):
                if isinstance(a[k], float) or isinstance(a[k], list):
                    np.testing.assert_allclose(a[k], b[k], atol=1e-4)
                else:
                    self.assertEqual(a[k], b[k], k)
        self.assertAlmostEqual(py["espaciado_cv"], js["espaciado_cv"], places=3)

    def test_tissue_parity(self):
        from tests.test_tissue import tissue_seq, run_seq
        t, disp = run_seq(tissue_seq())
        j = self.js["tissue"]
        np.testing.assert_allclose(t.x.ravel(), j["x"], atol=1e-9)
        np.testing.assert_allclose(disp, j["disp"], atol=1e-9)
        self.assertEqual(t.report(), j["report"])
        np.testing.assert_allclose(t.disp_at(0.05, 0.25), j["dispAt"], atol=1e-9)

    def test_sim3d_js_tests(self):
        r = subprocess.run([NODE, "--test", os.path.join(ROOT, "tests", "js", "sim3d.test.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])

    def test_sim3d_config_and_bundle(self):
        d = shared.data(); c = d["sim3d"]
        self.assertEqual(c["mode"]["id"], 7); self.assertNotIn(7, [m["id"] for m in d["modes"]])   # Python no ve el modo 3D
        nx, ny, nz = c["grid"]; self.assertTrue(1500 <= 5 * nx * ny * nz <= 3000)
        self.assertLess(c["warn_traction"], c["tear_threshold"]); self.assertEqual(c["node_exposed_fraction"], d["dissection"]["node_exposed_fraction"])
        self.assertEqual(c["require_jaw"], d["dissection"]["require_jaw"])
        b = c["budget_ms"]; self.assertEqual(b["tracking"] + b["sim"] + b["render"] + b["margin"], b["frame"])
        html = open(build_web.OUT, encoding="utf-8").read()
        self.assertIn("Copyright 2010-2023 Three.js Authors", html); self.assertIn("EndoSim3D", html); self.assertNotIn("<script src", html)

    def test_js_unit_tests(self):
        r = subprocess.run([NODE, "--test", os.path.join(ROOT, "tests", "js", "core.test.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:])


if __name__ == "__main__":
    unittest.main()
