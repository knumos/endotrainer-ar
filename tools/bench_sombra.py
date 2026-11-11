"""Coste de la sombra virtual de la pinza (sim3d_gpu.sombra): bench() de app3d con la pinza sintetica, ON vs OFF,
cada caso en su propio proceso y alternando ON/OFF por rondas (el ruido del equipo afecta a los dos por igual).
Uso: python tools/bench_sombra.py [--preset media] [--frames 240] [--rondas 3] [--procs pelvis,anastomosis] [--backend cpu]"""
import argparse, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def caso(preset, proc, on, frames, backend, w, h):
    from endotrainer.sim3d.app3d import bench
    return bench(preset, backend, frames=frames, w=w, h=h, procedure=proc, tools=True,
                 local_cfg={"sim3d_gpu": {"sombra": {"activa": bool(on)}}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="media"); ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--rondas", type=int, default=3); ap.add_argument("--procs", default="pelvis,anastomosis")
    ap.add_argument("--backend", default=None); ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--caso", help=argparse.SUPPRESS); ap.add_argument("--salida", default=None)
    a = ap.parse_args()
    if a.caso:
        proc, on = a.caso.split(":")
        print("JSON" + json.dumps(caso(a.preset, proc, on == "1", a.frames, a.backend, a.w, a.h), default=str)); return
    res = {}
    for proc in a.procs.split(","):
        for r in range(a.rondas):
            for on in ((0, 1) if r % 2 == 0 else (1, 0)):
                cmd = [sys.executable, __file__, "--caso", f"{proc}:{on}", "--preset", a.preset, "--frames", str(a.frames),
                       "--w", str(a.w), "--h", str(a.h)] + (["--backend", a.backend] if a.backend else [])
                out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
                line = [l for l in out.stdout.splitlines() if l.startswith("JSON")]
                if not line:
                    print(out.stderr[-2000:]); continue
                d = json.loads(line[-1][4:]); res.setdefault(proc, {"on": [], "off": []})["on" if on else "off"].append(d)
                print(proc, "ON " if on else "OFF", r, "render_ms", d["render_ms"], "frame_ms", d["frame_ms"], flush=True)
    resumen = {}
    for proc, d in res.items():
        med = lambda L, k: sorted(x[k] for x in L)[len(L) // 2] if L else None
        resumen[proc] = {k: {"off": med(d["off"], k), "on": med(d["on"], k)} for k in ("render_ms", "frame_ms")}
        for k in ("render_ms", "frame_ms"):
            v = resumen[proc][k]; v["delta"] = None if None in v.values() else round(v["on"] - v["off"], 3)
        resumen[proc]["gl"] = (d["on"] or d["off"])[0]["gl"]
    print(json.dumps(resumen, indent=1, default=str))
    if a.salida:
        with open(a.salida, "w") as f:
            json.dump({"preset": a.preset, "frames": a.frames, "resumen": resumen, "crudo": res}, f, indent=1, default=str)


if __name__ == "__main__":
    main()
