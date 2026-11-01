"""Seleccion de backend Taichi con fallback automatico: CUDA (NVIDIA, Windows/Linux) > Vulkan > CPU.
ENDO_BACKEND=cuda|vulkan|cpu fuerza uno. Devuelve el nombre del backend realmente activo."""
import os, time

_ACTIVE = None
ERRORS = {}      # backend -> motivo del fallo (para --check / --selftest)
GPU_SMOKE = ("cuda", "vulkan", "metal")   # backends GPU que deben ejecutar un kernel de prueba antes de aceptarse


def _arch_name(ti):
    """Arch realmente activo tras ti.init ('cpu' para x64/arm64)."""
    got = str(ti.lang.impl.current_cfg().arch).split(".")[-1].lower()
    return "cpu" if got.startswith("x64") or got.startswith("arm64") else got


def _smoke(ti):
    """Kernel minimo (ndarray, atomico, reduccion) ejecutado y leido de vuelta. ti.init puede tener exito y fallar el
    primer kernel real (driver antiguo, GPU sin soporte en el wheel de Taichi): asi el fallo se ve aqui y se prueba el
    siguiente backend en vez de caer en el primer frame (y de ahi a la version 2D). Lanza RuntimeError si no cuadra."""
    import numpy as np
    n = 256
    a = ti.ndarray(ti.f32, shape=n)
    s = ti.ndarray(ti.f32, shape=1)

    @ti.kernel
    def k(a: ti.types.ndarray(), s: ti.types.ndarray()):
        for i in range(n):
            a[i] = 0.5 * i
            ti.atomic_add(s[0], a[i])

    k(a, s); ti.sync()
    got, exp = float(s.to_numpy()[0]), 0.5 * n * (n - 1) / 2
    if not np.isfinite(got) or abs(got - exp) > 1e-3 * exp or abs(float(a.to_numpy()[n - 1]) - 0.5 * (n - 1)) > 1e-3:
        raise RuntimeError(f"kernel de prueba incorrecto ({got} != {exp})")


def init(order=None, debug=False, verbose=True):
    global _ACTIVE
    if _ACTIVE:
        return _ACTIVE
    import taichi as ti
    forced = os.environ.get("ENDO_BACKEND")
    order = [forced] if forced else list(order or ["cuda", "vulkan", "cpu"])
    if "cpu" not in order:
        order.append("cpu")
    errors = ERRORS; errors.clear()
    for name in order:
        arch = {"cuda": ti.cuda, "vulkan": ti.vulkan, "metal": ti.metal, "cpu": ti.cpu}[name]
        try:
            ti.reset()
            kw = {"cpu_max_num_threads": 1} if name == "cpu" and os.environ.get("ENDO_SINGLE_THREAD") else {}
            # cache offline de kernels: el tope por defecto de Taichi (100 MB) se llena con los kernels de todos los
            # procedimientos x presets y entra en LRU (recompila ~15 s por solver). 1 GB por defecto (ENDO_TI_CACHE_MB).
            kw["offline_cache_max_size_of_files"] = int(os.environ.get("ENDO_TI_CACHE_MB", "1024")) * 1024 * 1024
            ti.init(arch=arch, default_fp=ti.f32, offline_cache=True, log_level=ti.WARN, random_seed=1, **kw)
            got = _arch_name(ti)
            if got != name and name != "cpu":      # Taichi cae a CPU en silencio si el arch no existe
                errors[name] = f"no disponible (Taichi usa {got})"; continue
            if name in GPU_SMOKE:                  # init OK no garantiza que los kernels corran (primer uso Windows+NVIDIA)
                try:
                    _smoke(ti)
                except Exception as e:   # noqa
                    errors[name] = "kernel de prueba fallido: " + repr(e)[:130]
                    continue
            _ACTIVE = name
            break
        except Exception as e:   # noqa
            errors[name] = repr(e)[:160]
    if verbose:
        for k, v in errors.items():
            print(f"[endo3d] backend {k}: {v}")
        print(f"[endo3d] backend activo: {_ACTIVE}")
    return _ACTIVE


def active():
    return _ACTIVE


def nvidia_info():
    """Driver/GPU NVIDIA via nvidia-smi (si existe). None si no hay."""
    import shutil, subprocess
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return out or None
    except Exception:
        return None


def describe():
    """Texto claro en espanol del backend activo (CUDA = GPU NVIDIA nativa, Vulkan = GPU generica, CPU = sin GPU)."""
    return {"cuda": "CUDA (GPU NVIDIA, optimo)", "vulkan": "Vulkan (GPU, sin CUDA)", "metal": "Metal (GPU Apple)",
            "cpu": "CPU (SIN GPU: funcionara lento; revisa driver NVIDIA)"}.get(_ACTIVE, str(_ACTIVE))
