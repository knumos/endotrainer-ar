"""1.3.44: capturas del contexto anatomico (colecistectomia) con el renderer del simulador (sin camara: fondo sintetico).

Uso: python tools/captura_contexto.py [--out DIR] [--preset baja] [--w 1280 --h 720]
Escribe off.png (v1.3.43), on.png (optica propia del contexto), on_optica_global.png, on_halo.png (punta a < 2 mm de
una critica), on_hundimiento.png (punta presionando el higado) y capturas.json (gl, triangulos, ms)."""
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
    from endotrainer.sim3d.ar import VirtualScope
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="capturas_contexto"); ap.add_argument("--preset", default="baja")
    ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--backend", default="cpu")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True); info = {}

    def tools_for(W, H):
        return [{"pos": np.array([W * 0.45, H * 0.5, 0.022]), "axis": np.array([-0.3, -0.6, 0.75]), "len": 0.25, "jaw": "ABIERTA", "cautery": False},
                {"pos": np.array([W * 0.65, H * 0.42, 0.02]), "axis": np.array([0.3, -0.6, 0.75]), "len": 0.25, "jaw": "CERRADA", "cautery": True}]

    def shot(name, ctx_on, scope=None, steps=(), tools=None):
        sim = app3d.Sim3D(a.w, a.h, a.preset, a.backend, local_cfg={"contexto": "on" if ctx_on else "off"}, verbose=False,
                          procedure="colecistectomia")
        try:
            if scope is not None:
                sim.scope = VirtualScope({"virtual_scope": scope})
            W, H = sim.tissue.cfg["field_m"]
            for st in steps:
                sim.tissue.step(1 / 30, st)
            R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, a.w, a.h)
            tl = tools if tools is not None else tools_for(W, H)
            sim.renderer.render(raw, sim.K, R0, t0, 1.0, tl, 0.96)
            t = time.perf_counter(); n = 5
            for i in range(n):
                img = sim.renderer.render(raw, sim.K, R0, t0, 1.0 + (i + 1) / 30, tl, 0.96)
            ms = (time.perf_counter() - t) / n * 1000
            cv2.imwrite(os.path.join(a.out, name + ".png"), img)
            cx = getattr(sim.tissue, "contexto", None)
            info[name] = {"gl": sim.renderer.info, "render_ms_cpu_gl": round(ms, 1), "contexto": ctx_on,
                          "triangulos_contexto": cx.n_tris if cx is not None else 0,
                          "halo": dict(getattr(sim.renderer.ctxgl, "halo_last", {}) or {}) if sim.renderer.ctxgl else {},
                          "eventos": [e["tipo"] for e in sim.tissue.events][-6:]}
            print(name, info[name])
        finally:
            sim.renderer.release()

    from endotrainer.sim3d.app3d import proc_cfg
    base = proc_cfg("colecistectomia")
    shot("off", False)
    shot("on", True)
    from endotrainer import shared
    shot("on_optica_global", True, scope=shared.data()["sim3d_gpu"]["virtual_scope"])   # 1.3.45: optica global (craneal) de sim3d_gpu
    # halo: punta derecha a ~1 mm del coledoco (critica) durante 10 pasos
    ch = [s for s in base["structures"] if s["name"].startswith("Conducto hepático común")][0]
    p = np.asarray(ch["pts"][1], float) + np.array([0.0, 0.0, ch["radius"] + 0.001])
    st = [{"derecha": {"pos": p, "jaw": "ABIERTA", "cautery": False}}] * 10
    W, H = base["field_m"]
    shot("on_halo", True, steps=st, tools=[{"pos": p, "axis": np.array([0.3, -0.6, 0.75]), "len": 0.25, "jaw": "ABIERTA", "cautery": False}])
    # hundimiento: punta 3 mm dentro de la cara inferior del higado (S4b/S5, fuera del campo)
    q = np.array([0.03, -0.02, 0.0])
    from endotrainer.sim3d import contexto as CX
    c = CX.aplicar(base, "colecistectomia"); ctx = CX.Contexto(c, "test")
    zs = np.linspace(0.06, 0.0, 600); d = ctx.sdf(np.c_[np.full(600, q[0]), np.full(600, q[1]), zs])[:, 0]
    q[2] = zs[np.argmax(d < 0)] - 0.003
    st = [{"izquierda": {"pos": q, "jaw": "CERRADA", "cautery": False}}] * 10
    shot("on_hundimiento", True, steps=st, tools=[{"pos": q, "axis": np.array([-0.2, 0.5, 0.85]), "len": 0.25, "jaw": "CERRADA", "cautery": False}])
    with open(os.path.join(a.out, "capturas.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
