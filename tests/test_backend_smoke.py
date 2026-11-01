"""Primer uso Windows+NVIDIA: un backend GPU solo se acepta si ejecuta un kernel de prueba (backend._smoke); si falla,
se prueba el siguiente (Vulkan/CPU) en vez de caer en el primer frame. En esta maquina (sin GPU) se simula el arch.
Cada caso corre en un subproceso: backend guarda el estado activo y Taichi es global al proceso."""
import importlib.util, os, subprocess, sys, tempfile, textwrap, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(code):
    env = {**os.environ, "PYTHONPATH": ROOT}; env.pop("ENDO_BACKEND", None)
    with tempfile.TemporaryDirectory() as d:      # archivo real: Taichi necesita el codigo fuente de los kernels
        p = os.path.join(d, "caso.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(code))
        r = subprocess.run([sys.executable, p], capture_output=True, text=True, cwd=ROOT, env=env, timeout=300)
    return r.returncode, r.stdout + r.stderr


@unittest.skipUnless(importlib.util.find_spec("taichi"), "taichi no instalado: se omite la prueba de backend")
class TestBackendSmoke(unittest.TestCase):
    def test_smoke_ok_y_campos_despues(self):
        """El kernel de prueba es correcto y despues se pueden crear campos/kernels como hace el solver."""
        rc, out = run("""
            import taichi as ti
            from endotrainer.sim3d import backend
            ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.WARN)
            backend._smoke(ti)
            x = ti.field(ti.f32, shape=8)
            @ti.kernel
            def f():
                for i in x: x[i] = i + 1.0
            f(); assert abs(float(x.to_numpy().sum()) - 36.0) < 1e-6
            print("OK_SMOKE")""")
        self.assertIn("OK_SMOKE", out, out)

    def test_gpu_con_kernel_fallido_pasa_al_siguiente(self):
        """CUDA 'inicializa' pero su primer kernel falla -> se descarta con el motivo y queda CPU (no se cae el 3D)."""
        rc, out = run("""
            from endotrainer.sim3d import backend
            names = iter(["cuda"])
            real = backend._arch_name
            backend._arch_name = lambda ti: next(names, None) or real(ti)
            calls = []
            def bad(ti):
                calls.append(1); raise RuntimeError("CUDA_ERROR_NO_BINARY_FOR_GPU (simulado)")
            backend._smoke = bad
            a = backend.init(["cuda", "vulkan", "cpu"], verbose=False)
            print("ACTIVE", a, "CALLS", len(calls), "ERR", backend.ERRORS.get("cuda"))""")
        self.assertIn("ACTIVE cpu CALLS 1", out, out)
        self.assertIn("kernel de prueba fallido", out, out)

    def test_gpu_con_kernel_correcto_se_acepta(self):
        """Con el _smoke real (ejecutado aqui en CPU) un backend GPU que pasa la prueba se acepta; CPU no la ejecuta."""
        rc, out = run("""
            from endotrainer.sim3d import backend
            real_arch, real_smoke, calls = backend._arch_name, backend._smoke, []
            backend._arch_name = lambda ti: "vulkan" if not calls or calls[-1] != "done" else real_arch(ti)
            def spy(ti):
                calls.append("vulkan"); real_smoke(ti); calls.append("done")
            backend._smoke = spy
            a = backend.init(["vulkan", "cpu"], verbose=False)
            print("ACTIVE", a, "CALLS", calls, "ERR", dict(backend.ERRORS))""")
        self.assertIn("ACTIVE vulkan CALLS ['vulkan', 'done'] ERR {}", out, out)

    def test_cpu_no_ejecuta_kernel_de_prueba(self):
        rc, out = run("""
            from endotrainer.sim3d import backend
            backend._smoke = lambda ti: (_ for _ in ()).throw(AssertionError("no deberia llamarse en CPU"))
            print("ACTIVE", backend.init(["cpu"], verbose=False), dict(backend.ERRORS))""")
        self.assertIn("ACTIVE cpu {}", out, out)


if __name__ == "__main__":
    unittest.main()
