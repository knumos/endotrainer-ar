"""Microbench de la sombra: mismo Sim3D (pinza sintetica a 5 mm del tejido), dos LapRenderer (sombra OFF / ON) sobre el
MISMO tejido, render intercalado OFF/ON N veces y mediana de cada uno (aisla el coste de la sombra del ruido de la fisica).
Uso: python tools/bench_sombra_render.py [--preset media] [--n 200] [--procs pelvis,anastomosis] [--w 1280 --h 720]"""
import argparse, copy, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    from endotrainer.sim3d.app3d import Sim3D, synthetic_box_frame
    from endotrainer.sim3d.render_gl import LapRenderer
    from endotrainer.sim3d.sombra import project_tools, surface_height_under
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="media"); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--procs", default="pelvis,anastomosis"); ap.add_argument("--backend", default=None)
    ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=720); ap.add_argument("--salida")
    a = ap.parse_args(); out = {}
    for proc in a.procs.split(","):
        sim = Sim3D(a.w, a.h, a.preset, a.backend, verbose=False, procedure=proc,
                    local_cfg={"sim3d_gpu": {"sombra": {"activa": False}}})
        c_on = copy.deepcopy(sim.c); c_on["sombra"] = {"activa": True}
        r_off = sim.renderer; r_on = LapRenderer(sim.tissue, a.w, a.h, c_on, c_on["colors"])
        R, tv = sim.scope.pose(); raw = synthetic_box_frame(sim, R, tv, a.w, a.h)
        W, H = sim.tissue.cfg["field_m"]; tools = []
        for dx in (-0.15, 0.15):
            p = np.array([W * (0.5 + dx), H * 0.5, 1.0]); z = surface_height_under(sim.tissue, p)
            p[2] = (z if z is not None else 0.0) + 0.005
            tools.append({"pos": p, "axis": np.array([-dx * 2, -0.5, 0.8]), "len": 0.2, "jaw": 0.0, "cautery": False})
        t = {"off": [], "on": []}
        for i in range(a.n + 10):
            for k, r in (("off", r_off), ("on", r_on)) if i % 2 == 0 else (("on", r_on), ("off", r_off)):
                with r.ctx:                     # dos contextos standalone: hacer actual el de este renderer
                    t0 = time.perf_counter(); r.render(raw, sim.K, R, tv, i / 60, tools, sim.opacity)
                    dt = (time.perf_counter() - t0) * 1000
                if i >= 10:
                    t[k].append(dt)
        tp = []
        for i in range(500):
            t0 = time.perf_counter(); project_tools(tools, sim.tissue, r_on.sombra); tp.append((time.perf_counter() - t0) * 1000)
        med = {k: float(np.median(v)) for k, v in t.items()}
        out[proc] = {"render_off_ms": round(med["off"], 3), "render_on_ms": round(med["on"], 3),
                     "delta_ms": round(med["on"] - med["off"], 3), "p25_delta": round(float(np.percentile(t["on"], 25) - np.percentile(t["off"], 25)), 3),
                     "project_tools_ms": round(float(np.median(tp)), 4), "gl": r_off.info, "n": a.n, "wh": [a.w, a.h]}
        print(proc, out[proc], flush=True)
        r_on.release(); r_off.release()
    if a.salida:
        with open(a.salida, "w", encoding="utf-8") as f_out:
            json.dump(out, f_out, indent=1)


if __name__ == "__main__":
    main()
