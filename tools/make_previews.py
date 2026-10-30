"""Regenera docs/preview_py3d_<modo>.png con las demos 3D (CPU vale; ~2-3 min por modo)."""
import os, shutil, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from endotrainer.sim3d import app3d

PICK = {"pelvis": "3", "vats": "3", "tamis": "3", "anastomosis": "6_nudo", "anastomosis_colon": "6_nudo", "uniportal": "6_nudo", "tamis_cierre": "6_nudo",
        "ivor_abdominal": "4", "ivor_toracica": "4", "hemicolectomia_der": "4", "hemicolectomia_izq": "4", "ivor_anastomosis": "6_nudo", "anastomosis_ileocolica": "6_nudo"}
root = os.path.join(os.path.dirname(__file__), "..", "docs")
for proc in sys.argv[1:] or app3d.PROCEDURES:
    d = tempfile.mkdtemp()
    if app3d.engine_of(proc) == "anastomosis":
        app3d.run_demo_anastomosis(d, preset="baja", backend_name="cpu", verbose=False, procedure=proc)
    else:
        app3d.run_demo(d, preset="baja", backend_name="cpu", verbose=False, procedure=proc)
    shots = sorted(f for f in os.listdir(d) if f.endswith(".png") and not f.startswith("_"))
    pick = [f for f in shots if f.split("_", 2)[-1].startswith(PICK.get(proc, "zz")) or f"_{PICK.get(proc)}" in f] or shots[-1:]
    shutil.copy(os.path.join(d, pick[0]), os.path.join(root, f"preview_py3d_{proc}.png"))
    print(proc, "->", pick[0]); shutil.rmtree(d)
