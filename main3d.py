#!/usr/bin/env python3
"""Simulador 3D principal (GPU). python main3d.py [--camera N] [--test] [--virtual] [--preset auto|ultra|alta|media|baja]
   [--proc pelvis|anastomosis|anastomosis_colon|vats|tamis|uniportal] [--backend cuda|vulkan|cpu] [--demo DIR] [--bench] [--sheet DIR] [--check] [--calib calib.json] [--niveles]"""
import argparse, json, os, sys, traceback
from datetime import datetime
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import yaml

ap = argparse.ArgumentParser(description="Endotrainer 3D (GPU)")
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--camera", type=int)
ap.add_argument("--test", action="store_true", help="sin camara (fondo sintetico)")
ap.add_argument("--virtual", action="store_true", help="forzar laparoscopio virtual (sin ArUco)")
ap.add_argument("--preset", default="auto")
ap.add_argument("--proc", default=None, choices=["pelvis", "anastomosis", "anastomosis_colon", "vats", "tamis", "uniportal", "tamis_cierre", "ivor_abdominal", "ivor_toracica", "ivor_anastomosis", "hemicolectomia_der", "hemicolectomia_izq", "anastomosis_ileocolica", "gastrectomia_distal", "anastomosis_gastroyeyunal", "resection_anterior_baja", "anastomosis_colorrectal", "apendicectomia", "colecistectomia",
                                               "drill_posicion", "drill_agarre", "drill_transferencia", "drill_clipaje", "drill_corte",
                                               "drill_energia", "drill_esponja", "drill_nudo_virtual", "drill_sutura_continua",
                                               "drill_needle_targeting", "drill_ring_tower", "drill_recorrer_intestino", "drill_cateter"],
                help="pelvis = linfadenectomia pelvica + diseccion; anastomosis(_colon) = sutura manual termino-terminal; "
                     "vats = VATS izquierda (4L/7/10L); tamis = escision de espesor completo; uniportal = sleeve bronquial por puerto unico; "
                     "gastrectomia_distal = control vascular + D2 JGCA + movilizacion; "
                     "anastomosis_gastroyeyunal = sustituto manual termino-terminal APROXIMADO; "
                     "resection_anterior_baja = ligadura alta de AMI + D3 JSCCR (253/252/251) + TME APROXIMADO; "
                     "anastomosis_colorrectal = sutura manual colorrectal APROXIMADA (en clinica suele ser mecanica); "
                     "apendicectomia = arteria apendicular + ventana del mesoapendice en la base APROXIMADO (nivel N1); "
                     "colecistectomia = vision critica de seguridad (CVS) antes de ligar cistico y A. cistica APROXIMADO (nivel N1); "
                     "drill_* = calentamiento tipo FLS con las pinzas reales (1.3.46): posicion, agarre, transferencia, clipaje, corte")
ap.add_argument("--dificultad", choices=["estudiante", "residente", "cirujano"], default=None,
                help="1.3.46: fuerza la dificultad de los drills (por defecto adaptativa segun sessions/entrenamiento.csv); "
                     "tambien config.yaml dificultad_drill")
ap.add_argument("--backend", choices=["cuda", "vulkan", "metal", "cpu"])
ap.add_argument("--demo", metavar="DIR"); ap.add_argument("--bench", action="store_true")
ap.add_argument("--sheet", metavar="DIR", help="genera la hoja de marcadores ArUco (PNG+PDF)")
ap.add_argument("--check", action="store_true", help="diagnostico: GPU, backend, OpenGL")
ap.add_argument("--calib", default="calib_camera.json")
ap.add_argument("--selftest", action="store_true", help="autodiagnostico completo -> informes/autotest_*.txt (para enviar)")
ap.add_argument("--setup", action="store_true", help="asistente de primer uso: camara, colores, hoja ArUco")
ap.add_argument("--no-fallback", action="store_true", help="no pasar a la version 2D si el 3D falla")
ap.add_argument("--niveles", action="store_true", help="muestra la jerarquia de procedimientos N0-N4 (recomienda, no bloquea)")
ap.add_argument("--menu", action="store_true", help="abre el menu grafico de procedimientos (por defecto si no se pasa --proc)")
ap.add_argument("--alumno", default=None, help="nombre o iniciales del alumno (si falta se pregunta; tambien config.yaml: alumno)")
ap.add_argument("--render-d", choices=["off", "auto", "on"], help="opcion D (mejoras visuales): interruptor maestro; off gana sobre config.yaml")
ap.add_argument("--gl-timers", action="store_true", help="timers GL por pasada + desglose CPU del render (informe, tecla g, CSV)")
ap.add_argument("--display", choices=["opencv", "glfw"], default=None,
                help="salida de video: opencv (defecto) o glfw (ventana OpenGL nativa, opcional: pip install glfw); "
                     "tambien config.yaml display.backend")
ap.add_argument("--contexto", choices=["on", "off"], default=None,
                help="1.3.44: organos de contexto alrededor del campo (colecistectomia): contacto que puntua, aspecto realista "
                     "y halo de criticas. ENCENDIDO por defecto desde la 1.3.64 (--contexto off lo apaga); tambien config.yaml contexto: off")
a = ap.parse_args()
if a.niveles:
    from endotrainer.sim3d.niveles import format_levels
    print("\n".join(format_levels())); sys.exit(0)
from endotrainer.localcfg import load_config   # noqa: E402  (crea config.yaml desde la plantilla si falta)
cfg = load_config(a.config)
if a.contexto:                          # 1.3.44: la CLI gana sobre config.yaml
    cfg["contexto"] = a.contexto
if a.dificultad:                        # 1.3.46: dificultad forzada de los drills (no cuenta para subir/bajar)
    cfg["dificultad_drill"] = a.dificultad
if a.render_d or a.gl_timers:          # opcion D: la CLI se aplica sobre sim3d_gpu.render_d de config.yaml
    _sg = cfg["sim3d_gpu"] = dict(cfg.get("sim3d_gpu") or {})
    _rd = _sg["render_d"] = dict(_sg.get("render_d") or {})
    if a.render_d:
        _rd["modo"] = a.render_d
    if a.gl_timers:
        _rd["gl_timers"] = True
_rd_local = {"sim3d_gpu": {"render_d": cfg["sim3d_gpu"]["render_d"]}} if (a.render_d or a.gl_timers) else None


def fallback_2d(err):
    """El 3D no pudo arrancar: guarda el error en informes/ y abre la version 2D (misma camara y marcadores)."""
    os.makedirs("informes", exist_ok=True)
    p = os.path.join("informes", datetime.now().strftime("error_3d_%Y%m%d_%H%M%S.txt"))
    with open(p, "w", encoding="utf-8") as f:
        f.write(err)
    print("\n" + "=" * 70 + "\n[3D NO DISPONIBLE] Se abre la version 2D (superposicion AR) para que puedas entrenar igualmente.")
    print(f"Detalle guardado en {os.path.abspath(p)} - envialo junto con el autodiagnostico (--selftest).\n" + "=" * 70)
    if a.no_fallback:
        sys.exit(2)
    from endotrainer.core.app import run
    run(cfg, a.camera, a.test)
    sys.exit(0)


if a.setup:
    from endotrainer.setup_wizard import run_wizard
    sys.exit(run_wizard(a.config, a.camera))
try:
    from endotrainer.sim3d import app3d, backend
except Exception:
    fallback_2d("Importacion del motor 3D fallida (taichi/moderngl):\n" + traceback.format_exc())
if a.sheet:
    from endotrainer.sim3d.ar import make_sheet
    os.makedirs(a.sheet, exist_ok=True)
    make_sheet(app3d.cfg3d(), os.path.join(a.sheet, "aruco_sheet_A4.png"), os.path.join(a.sheet, "aruco_sheet_A4.pdf"))
    from endotrainer.sim3d.ar import make_collar
    make_collar(app3d.cfg3d(), os.path.join(a.sheet, "collar_pinzas_aruco.png"), os.path.join(a.sheet, "collar_pinzas_aruco.pdf"))
    print("Hoja en", a.sheet); sys.exit(0)
if a.check or a.selftest:
    from endotrainer.sim3d import selftest
    rep = selftest.run(frames=20 if a.check else 60, cameras=True, procs=None if a.selftest else ["pelvis"])
    sys.exit(0 if rep["ok"] else 1)
proc_cli = a.proc or "pelvis"          # --proc sin dar = menu en vivo; --bench/--demo usan pelvis
if a.bench:
    print(json.dumps(app3d.bench(a.preset, a.backend, procedure=proc_cli, local_cfg=_rd_local), indent=1)); sys.exit(0)
if a.demo:
    key = app3d.report_key(proc_cli)
    if key == "anastomosis_3d":
        sim_, rep, _ = app3d.run_demo_anastomosis(a.demo, preset=a.preset, backend_name=a.backend, procedure=proc_cli)
    else:
        sim_, rep, _ = app3d.run_demo(a.demo, preset=a.preset, backend_name=a.backend, procedure=proc_cli)
    sim_.close()
    print(json.dumps(rep[key], indent=1, ensure_ascii=False, default=float)); sys.exit(0)
try:
    from endotrainer.sim3d import menu as menu3d
    alumno = menu3d.resolve_alumno(cfg, a.alumno)
    if a.proc is None or a.menu:
        if not alumno:
            alumno = menu3d.ask_alumno("")
        sel = menu3d.run(cfg, alumno=alumno)
        if not sel or sel.get("action") != "start" or sel.get("procedure") not in ap._option_string_actions["--proc"].choices:
            raise SystemExit(0)
        proc = sel["procedure"]; alumno = sel.get("alumno", alumno) or alumno
    else:
        proc = a.proc
        if not alumno:
            alumno = menu3d.ask_alumno("")
    while True:   # tarjeta final: N = siguiente recomendado, R = repetir, Q/Esc = cerrar
        res = app3d.run_live(cfg, a.camera, a.test, a.preset, a.backend, a.calib, a.virtual, proc, alumno=alumno, display=a.display) or {}
        if res.get("action") not in ("next", "repeat") or res.get("procedure") not in ap._option_string_actions["--proc"].choices:
            break
        proc = res["procedure"]; a.proc = proc
except KeyboardInterrupt:
    pass
except Exception:
    fallback_2d(f"Fallo en el simulador 3D (--proc {a.proc}):\n" + traceback.format_exc())
