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
        self.assertIn("tejido_paso", r["etapas"]); self.assertIn("solver_ms", r["fisica_desglose"])
        self.assertFalse(any(k.startswith(("gl_", "cpu_")) for k in r["etapas"]))
        self.assertNotIn("kernels", r)

    @unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado")
    def test_caso_perfil_kernels(self):
        """--kprof en subproceso: profiler de Taichi -> kernels XPBD con llamadas y ms por frame."""
        import json, subprocess
        tool = os.path.join(os.path.dirname(__file__), "..", "tools", "perf_bench.py")
        out = subprocess.run([sys.executable, tool, "--caso", "test:una_mano", "--segundos", "0.5", "--backend", "cpu",
                              "--kprof"], capture_output=True, text=True, timeout=600)
        line = next(l for l in out.stdout.splitlines() if l.startswith("@@RESULT@@"))
        r = json.loads(line[10:])
        self.assertTrue(r["perfil_fisica"]); ks = r["kernels"]
        self.assertNotIn("error", ks)
        self.assertTrue(any("_solve" in k for k in ks), list(ks))
        k = next(v for n, v in ks.items() if "_solve" in n)
        self.assertGreater(k["llamadas"], 0); self.assertGreaterEqual(k["ms_por_frame"], 0)
        txt = "\n".join(pb.texto_etapas([r]))
        self.assertIn("KERNELS DE FISICA", txt); self.assertIn("_solve", txt)
        self.assertIn("_solve", r["kernels_por_tipo"]); self.assertGreater(r["kernels_por_tipo"]["_solve"]["lanzamientos_por_frame"], 0)

    def test_texto_etapas(self):
        r = {"modo": "una_mano", "preset": "media", "etapas": {"tejido_paso": {"medio": 25.0, "p95": 30.0},
             "render": {"medio": 20.0, "p95": 22.0}}, "fisica_desglose": {"solver_ms": 23.0, "logica_tejido_ms": 2.0}}
        k = {"modo": "una_mano", "preset": "media", "backend": "cuda", "frames": 10, "perfil_fisica": True,
             "kernels": {"XPBDSolver._solve_c80_0_kernel_0_range_for": {"llamadas": 140, "total_ms": 50.0, "medio_ms": 0.357,
                                                                       "max_ms": 1.0, "ms_por_frame": 5.0}}}
        txt = "\n".join(pb.texto_etapas([r, k]))
        self.assertIn("solver 23.00 · logica 2.00", txt); self.assertIn("KERNELS DE FISICA", txt)
        self.assertIn("NO comparable", txt)
        # la fila del profiler no entra en la tabla principal ni en el veredicto
        full = pb.texto({"so": "x", "python": "3", "cpu": "c", "nucleos_logicos": 1, "ram_gb": 1, "gpu": "g"},
                        [{**r, "backend": "cuda", "fps_total_medio": 40, "fps_total_p1": 30}, k], [], 1)
        self.assertEqual(sum(1 for l in full.splitlines() if l.startswith("  una_mano  media") and "solver" not in l), 1)

    def test_fisica_perf_arg(self):
        self.assertEqual(pb.fisica_perf_arg("hud_panel=off, dist_vec=on,solape_gpu"),
                         {"hud_panel": "off", "dist_vec": "on", "solape_gpu": "on"})
        self.assertEqual(pb.fisica_perf_arg(None), {})

    def test_bat_perfil_fisica(self):
        bat = open(os.path.join(os.path.dirname(__file__), "..", "perf_render_d_windows.bat"), encoding="utf-8").read()
        self.assertIn("--perfil-fisica", bat); self.assertIn("--gl-timers", bat)


if __name__ == "__main__":
    unittest.main()
