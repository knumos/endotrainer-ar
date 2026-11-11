"""Autodiagnostico para el primer uso sin desarrollador: sistema, GPU/backend, OpenGL, camaras, ArUco, y una prueba corta
de cada procedimiento 3D. Escribe informes/autotest_FECHA.txt (+ .json) para enviarlo al desarrollador.
python main3d.py --selftest   (o run3d_windows.bat --selftest)"""
import io, json, os, platform, sys, time, traceback
from datetime import datetime


def _ver(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "?")
    except Exception as e:      # noqa
        return f"NO INSTALADO ({type(e).__name__})"


def probe_cameras(max_index=4, backend_name="auto"):
    """[(indice, ancho, alto, ok_frame)] de camaras que abren (OpenCV)."""
    import cv2
    from endotrainer.core.camera import BACKENDS, auto_backends
    b = auto_backends()[0] if backend_name == "auto" else backend_name
    out = []
    for i in range(max_index + 1):
        try:
            cap = cv2.VideoCapture(i, BACKENDS.get(b, cv2.CAP_ANY))
            if cap.isOpened():
                ok, fr = cap.read()
                out.append((i, int(cap.get(3)), int(cap.get(4)), bool(ok and fr is not None)))
            cap.release()
        except Exception:
            pass
    return out


def run(procs=None, frames=40, cameras=True, out_dir="informes", measure=True, log=None):
    os.makedirs(out_dir, exist_ok=True)
    buf = io.StringIO()

    def p(*a):
        s = " ".join(str(x) for x in a); buf.write(s + "\n")
        (log or print)(s)

    rep = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "ok": True, "fallos": []}

    def fail(what, e):
        rep["ok"] = False; rep["fallos"].append(f"{what}: {e}")
        p(f"  [FALLO] {what}: {e}")

    from endotrainer import __version__
    p(f"=== Autodiagnostico Endotrainer v{__version__} · {rep['fecha']} ===")
    p(f"Sistema: {platform.platform()} · Python {sys.version.split()[0]} ({platform.architecture()[0]})")
    if not ((3, 10) <= sys.version_info[:2] <= (3, 12)):
        fail("Python", "se requiere 3.10-3.12 para taichi")
    rep["versiones"] = {m: _ver(m) for m in ("numpy", "cv2", "taichi", "moderngl", "yaml", "PIL")}
    p("Paquetes:", ", ".join(f"{k} {v}" for k, v in rep["versiones"].items()))
    try:
        import cv2
        cv2.aruco.ArucoDetector  # noqa
    except Exception as e:      # noqa
        fail("OpenCV ArUco", f"falta opencv-contrib-python ({e!r})")
    from . import backend
    nv = backend.nvidia_info(); rep["nvidia"] = nv
    p("GPU NVIDIA:", nv or "no detectada (nvidia-smi no encontrado; instala/actualiza el driver NVIDIA)")
    active = None
    try:
        from . import app3d
        active = backend.init(app3d.cfg3d()["backend_order"], verbose=False)
        rep["backend"] = active; rep["backend_errores"] = dict(backend.ERRORS)
        p("Backend de simulacion:", backend.describe())
        for k, v in backend.ERRORS.items():
            p(f"  {k} no usado: {v}")
        if nv and active != "cuda":
            p("  [AVISO] Hay GPU NVIDIA pero CUDA no arranco: actualiza el driver NVIDIA (>= 525) y reinicia.")
    except Exception as e:      # noqa
        fail("Backend taichi", repr(e)); p(traceback.format_exc())
    try:
        from .render_gl import create_context
        rep["opengl"] = create_context().info["GL_RENDERER"]; p("OpenGL:", rep["opengl"])
        if "llvmpipe" in rep["opengl"].lower() or "microsoft basic" in rep["opengl"].lower():
            p("  [AVISO] OpenGL por software: en Windows, Panel NVIDIA > Configuracion 3D > python.exe = procesador NVIDIA.")
    except Exception as e:      # noqa
        fail("OpenGL", repr(e))
    if cameras:
        try:
            cams = probe_cameras(); rep["camaras"] = cams
            p("Camaras:", ", ".join(f"#{i} {w}x{h}{'' if ok else ' (sin imagen)'}" for i, w, h, ok in cams) or "NINGUNA (conecta la camara USB del endotrainer)")
        except Exception as e:      # noqa
            p("Camaras: error", repr(e))
    if active:
        from . import app3d
        rep["procedimientos"] = {}
        for proc in procs or app3d.PROCEDURES:
            t0 = time.time()
            try:
                b = app3d.bench("baja" if active == "cpu" else app3d.choose_preset(active), active, frames=frames, procedure=proc)
                rep["procedimientos"][proc] = {**b, "ok": True, "s": round(time.time() - t0, 1)}
                p(f"  {proc:18s} OK  preset {b['preset']:5s} {b['tets']:6d} tets  {b['frame_ms']:.1f} ms/frame (~{1000 / max(b['frame_ms'], 1e-3):.0f} FPS)")
            except Exception as e:      # noqa
                rep["procedimientos"][proc] = {"ok": False, "error": repr(e)[:300]}
                fail(f"procedimiento {proc}", repr(e)[:300]); p(traceback.format_exc()[-1500:])
        if measure:
            p("Eligiendo calidad por FPS medido (objetivo 30 FPS):")
            try:
                best, res = app3d.measure_preset(active, "pelvis", log=p)
                rep["preset_elegido"] = best; p(f"  => preset '{best}' guardado en {app3d.PRESET_CACHE}")
            except Exception as e:      # noqa
                fail("medida de preset", repr(e))
            try:                        # opcion D: seccion render_d de preset_medido.json (no cambia el preset)
                sec = app3d.measure_render_d(active, rep.get("preset_elegido") or "media", "pelvis", log=p)
                rep["render_d"] = sec; p(f"  render D: tier {sec['tier']} · presupuesto {sec['presupuesto_ms']} ms/frame")
            except Exception as e:      # noqa  (nunca hace fallar el autodiagnostico)
                p("  render D: medida omitida", repr(e)[:200])
    p("RESULTADO:", "TODO CORRECTO" if rep["ok"] else f"{len(rep['fallos'])} FALLO(S) - envia este informe")
    stem = os.path.join(out_dir, datetime.now().strftime("autotest_%Y%m%d_%H%M%S"))
    with open(stem + ".txt", "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
    p("Informe guardado en:", os.path.abspath(stem + ".txt"))
    rep["archivo"] = stem + ".txt"
    return rep
