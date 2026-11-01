import importlib.util, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import perf_bench as pb


class TestPerfBench(unittest.TestCase):
    def test_pct(self):
        self.assertEqual(pb.pct(list(range(1, 101)), 99), 99)
        self.assertEqual(pb.pct([], 99), 0.0)

    def test_sistema(self):
        s = pb.sistema()
        for k in ("cpu", "ram_gb", "gpu", "so"):
            self.assertIn(k, s)

    def test_veredicto(self):
        res = [{"modo": "una_mano", "preset": "baja", "backend": "cuda", "fps_total_medio": 60, "fps_total_p1": 40},
               {"modo": "una_mano", "preset": "media", "backend": "cuda", "fps_total_medio": 35, "fps_total_p1": 22},
               {"modo": "una_mano", "preset": "alta", "backend": "cuda", "fps_total_medio": 25, "fps_total_p1": 15},
               {"modo": "uniportal", "preset": "baja", "backend": "cuda", "fps_total_medio": 22, "fps_total_p1": 12}]
        v = "\n".join(pb.veredicto(res, {"vram_mb": 2048}))
        self.assertIn("«MEDIA»", v); self.assertIn("tirones", v); self.assertIn("2048 MB", v)

    @unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado: se omite el caso corto (0.5 s, CPU, preset test)")
    def test_caso_corto(self):
        r = pb.run_case("test", "una_mano", 0.5, "cpu", 320, 180)
        self.assertGreater(r["frames"], 0); self.assertGreater(r["fps_fisica_medio"], 0)


if __name__ == "__main__":
    unittest.main()
