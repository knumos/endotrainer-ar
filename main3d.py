#!/usr/bin/env python3
"""Simulador 3D principal (GPU). python main3d.py [--camera N] [--test] [--virtual] [--preset auto|ultra|alta|media|baja]
   [--proc pelvis|anastomosis|anastomosis_colon|vats|tamis|uniportal] [--backend cuda|vulkan|cpu] [--demo DIR] [--bench] [--sheet DIR] [--check] [--calib calib.json]"""
import argparse, json, os, sys
import yaml

ap = argparse.ArgumentParser(description="Endotrainer 3D (GPU)")
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--camera", type=int)
ap.add_argument("--test", action="store_true", help="sin camara (fondo sintetico)")
ap.add_argument("--virtual", action="store_true", help="forzar laparoscopio virtual (sin ArUco)")
ap.add_argument("--preset", default="auto")
ap.add_argument("--proc", choices=["pelvis", "anastomosis", "anastomosis_colon", "vats", "tamis", "uniportal"], default="pelvis",
                help="pelvis = linfadenectomia pelvica + diseccion; anastomosis(_colon) = sutura manual termino-terminal; "
                     "vats = VATS izquierda (4L/7/10L); tamis = escision de espesor completo; uniportal = sleeve bronquial por puerto unico")
ap.add_argument("--backend", choices=["cuda", "vulkan", "metal", "cpu"])
ap.add_argument("--demo", metavar="DIR"); ap.add_argument("--bench", action="store_true")
ap.add_argument("--sheet", metavar="DIR", help="genera la hoja de marcadores ArUco (PNG+PDF)")
ap.add_argument("--check", action="store_true", help="diagnostico: GPU, backend, OpenGL")
ap.add_argument("--calib", default="calib_camera.json")
a = ap.parse_args()
cfg = {}
if os.path.exists(a.config):
    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
from endotrainer.sim3d import app3d, backend
if a.sheet:
    from endotrainer.sim3d.ar import make_sheet
    os.makedirs(a.sheet, exist_ok=True)
    make_sheet(app3d.cfg3d(), os.path.join(a.sheet, "aruco_sheet_A4.png"), os.path.join(a.sheet, "aruco_sheet_A4.pdf"))
    print("Hoja en", a.sheet); sys.exit(0)
if a.check:
    print("NVIDIA:", backend.nvidia_info() or "no detectada (instala el driver NVIDIA reciente; nvidia-smi no encontrado)")
    act = backend.init([a.backend] if a.backend else app3d.cfg3d()["backend_order"])
    from endotrainer.sim3d.render_gl import create_context
    try:
        print("OpenGL:", create_context().info["GL_RENDERER"])
    except Exception as e:
        print("OpenGL: ERROR", e)
    print("Preset automatico:", app3d.choose_preset(act)); sys.exit(0)
if a.bench:
    print(json.dumps(app3d.bench(a.preset, a.backend, procedure=a.proc), indent=1)); sys.exit(0)
if a.demo:
    key = app3d.report_key(a.proc)
    if key == "anastomosis_3d":
        _, rep, _ = app3d.run_demo_anastomosis(a.demo, preset=a.preset, backend_name=a.backend, procedure=a.proc)
    else:
        _, rep, _ = app3d.run_demo(a.demo, preset=a.preset, backend_name=a.backend, procedure=a.proc)
    print(json.dumps(rep[key], indent=1, ensure_ascii=False, default=float)); sys.exit(0)
app3d.run_live(cfg, a.camera, a.test, a.preset, a.backend, a.calib, a.virtual, a.proc)
