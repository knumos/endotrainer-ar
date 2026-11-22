"""1.3.45: capturas del HUD del simulador 3D (colecistectomia, hoja ArUco CANONICA, ID 0 arriba-izq) y medida del
coste del HUD en la salida GPU (camino _gl_finish de GLFW, con un FBO propio headless) y en la de OpenCV.

Uso: python tools/captura_hud.py --out DIR --tag antes|despues [--w 1280 --h 720] [--preset baja]
Escribe hud_<tag>_normal.png (HUD por defecto), hud_<tag>_g.png (panel g abierto), hud_<tag>_h.png (tecla h) y
hud_<tag>.json (ms medios/p95 del HUD por camino). El cronometro muestra el tiempo SIMULADO de la sesion (tissue.t)."""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main(argv=None):
    import cv2
    from endotrainer.sim3d import app3d
    from endotrainer.sim3d.ar import make_sheet
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="capturas_hud"); ap.add_argument("--tag", default="despues")
    ap.add_argument("--preset", default="baja"); ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--contexto", default="off")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    sim = app3d.Sim3D(a.w, a.h, a.preset, "cpu", local_cfg={"contexto": a.contexto}, verbose=False, procedure="colecistectomia")
    info = {"w": a.w, "h": a.h, "gl": sim.renderer.info}
    try:
        sheet = make_sheet(sim.c, os.path.join(a.out, "_sheet_hud.png"), dpi=100)
        R0, t0 = sim.scope.pose()
        raw = app3d.synthetic_box_frame(sim, R0, t0, a.w, a.h, sheet)
        W, H = sim.tissue.cfg["field_m"]
        K = sim.K
        proj = lambda p: tuple((K @ (R0 @ np.asarray(p) + t0))[:2] / (K @ (R0 @ np.asarray(p) + t0))[2])
        now = [0.0]

        def fr(n, jaw="ABIERTA"):
            img = None
            for _ in range(n):
                img = sim.frame(raw, now[0], {"izquierda": proj([W * 0.45, H * 0.45, 0.03])}, {"izquierda": jaw}, {"izquierda": False})
                now[0] += 1 / 30
            return img
        fr(40)
        sim.t_start -= 133.0           # cronometro visible (~2:14) sin simular dos minutos (tissue.t = now - t_start)
        img = fr(3)
        cv2.imwrite(os.path.join(a.out, f"hud_{a.tag}_normal.png"), img)
        sim.show_gl = True
        img = fr(3)
        cv2.imwrite(os.path.join(a.out, f"hud_{a.tag}_g.png"), img)
        sim.show_gl = False; sim.show_help = True
        img = fr(3)
        cv2.imwrite(os.path.join(a.out, f"hud_{a.tag}_h.png"), img)
        sim.show_help = False
        # coste del HUD: OpenCV (como perf_bench) y GPU (_gl_finish con FBO propio), panel g abierto
        from endotrainer.sim3d.window_gl import PresentTarget
        for name, gl in (("opencv", False), ("gpu_glfw", True)):
            sim.show_gl = True
            pt = PresentTarget(sim.renderer.ctx, a.w, a.h) if gl else None
            sim.gl_out = pt
            try:
                fr(5)
                sim.stage_ms.get("hud", []).clear() if hasattr(sim.stage_ms.get("hud", []), "clear") else None
                t = time.perf_counter(); fr(a.n); el = (time.perf_counter() - t) / a.n * 1000
                hv = np.asarray(list(sim.stage_ms.get("hud", [])), float)[-a.n:]
                info[name] = {"hud_ms_medio": round(float(hv.mean()), 2), "hud_ms_p95": round(float(np.percentile(hv, 95)), 2),
                              "frame_ms_medio": round(el, 1), "frames": int(len(hv))}
                if gl:
                    cv2.imwrite(os.path.join(a.out, f"hud_{a.tag}_g_gpu.png"), pt.read_bgr())
            finally:
                sim.gl_out = None
                if pt is not None:
                    pt.release()
            print(name, info[name])
        info["duracion_s_informe"] = sim.report().get("duracion_s")
    finally:
        sim.renderer.release()
    with open(os.path.join(a.out, f"hud_{a.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
