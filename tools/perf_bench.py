"""Benchmark de rendimiento de Endotrainer 3D SIN webcam (entradas sinteticas del instrumento).

Uso:  python tools/perf_bench.py [--segundos 20] [--presets baja,media,alta,ultra] [--modos una_mano,uniportal]
                                  [--backend cuda|vulkan|cpu] [--salida informes]
Cada caso (preset x modo) corre en un subproceso propio (memoria limpia, sin arrastre de campos Taichi).
Escribe informes/rendimiento_<fecha>.txt y .json con un veredicto en espanol.
Umbrales de veredicto (30 fps medios y p1 >= 20 fps) = criterio APROXIMADO del proyecto, no medido clinicamente."""
import argparse, json, math, os, platform, shutil, subprocess, sys, time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PRESETS = ["baja", "media", "alta", "ultra"]
MODOS = {"una_mano": "pelvis", "uniportal": "uniportal"}
# solo si se piden con --modos (no cambian la prueba por defecto): opcion D, colecistectomia con dos manos
MODOS_EXTRA = {"colecisto": "colecistectomia"}
OBJ_FPS, OBJ_P1 = 30.0, 20.0          # APROXIMADO: fluidez minima aceptable para entrenamiento


# ------------------------------------------------------------------ sistema
def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        pass
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                       [(n, ctypes.c_size_t) for n in ("Peak", "WS", "QPPP", "QPP", "QNPPP", "QNPP", "PU", "PPU")]
        c = PMC(); c.cb = ctypes.sizeof(c)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WS / 2**20
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / 1024
    except Exception:
        return None


def ram_total_gb():
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "abcdefg"]
            m = MS(); m.l = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.a / 2**30, 1)
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemTotal:"):
                return round(int(ln.split()[1]) / 2**20, 1)
    except Exception:
        return None


def cpu_name():
    try:
        if os.name == "nt":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "desconocida"


def nvidia(query="name,driver_version,memory.total,memory.used"):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5).stdout.strip().splitlines()
        return [s.strip() for s in out[0].split(",")] if out else None
    except Exception:
        return None


def vram_used_mb():
    n = nvidia("memory.used")
    try:
        return float(n[0]) if n else None
    except Exception:
        return None


def sistema():
    n = nvidia()
    return {"so": f"{platform.system()} {platform.release()} ({platform.machine()})", "python": platform.python_version(),
            "cpu": cpu_name(), "nucleos_logicos": os.cpu_count(), "ram_gb": ram_total_gb(),
            "gpu": n[0] if n else "sin GPU NVIDIA detectada (nvidia-smi no disponible)",
            "driver": n[1] if n else None, "vram_mb": float(n[2]) if n else None}


# ------------------------------------------------------------------ un caso (subproceso)
def pct(a, q):
    a = sorted(a)
    return a[min(len(a) - 1, max(0, int(math.ceil(q / 100 * len(a))) - 1))] if a else 0.0


def perfil_render_d(perfil, gl_timers=False):
    """Perfil A/B de la opcion D -> sim3d_gpu.render_d. off | auto | on | solo:<efecto> (ese efecto on, resto off)."""
    perfil = (perfil or "off").strip()
    if perfil.startswith("solo:"):
        cfg = {"modo": "por_efecto", perfil[5:]: "on"}
    elif perfil in ("off", "auto", "on"):
        cfg = {"modo": perfil}
    else:
        raise ValueError(f"perfil render D desconocido: {perfil}")
    if gl_timers:
        cfg["gl_timers"] = True
    return cfg


def activar_perfil_kernels():
    """Envuelve ti.init para encender el profiler de kernels de Taichi (CUDA: eventos por kernel; CPU: tiempo de
    host). Solo para el caso --perfil-fisica: el profiler sincroniza tras cada kernel, asi que sus tiempos NO se
    mezclan con las columnas fps de los casos normales."""
    import taichi as ti
    if getattr(ti.init, "_endo_kprof", False):
        return
    orig = ti.init

    def init(*args, **kw):
        kw["kernel_profiler"] = True
        return orig(*args, **kw)
    init._endo_kprof = True
    ti.init = init


def kernels_info(frames):
    """{kernel: {llamadas, total_ms, medio_ms, max_ms, ms_por_frame}} del profiler de Taichi (vacio si no esta)."""
    try:
        import taichi as ti
        kp = ti.profiler.kernel_profiler.get_default_kernel_profiler()
        kp._update_records(); kp._count_statistics()
        out = {}
        for name, s in kp._statistical_results.items():
            out[name] = {"llamadas": s.counter, "total_ms": round(s.total_time, 3),
                         "medio_ms": round(s.total_time / max(1, s.counter), 4), "max_ms": round(s.max_time, 4),
                         "ms_por_frame": round(s.total_time / max(1, frames), 4)}
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["total_ms"]))
    except Exception as e:   # noqa
        return {"error": repr(e)}


def etapas_info(sim):
    """Etapas por frame {etapa: {medio, p95}} (sin gl_/cpu_, que van en gl_ms) + desglose de tejido_paso en solver
    (sim_ms: kernels XPBD + sync) y logica Python del tejido (resto). Solo lee contadores ya existentes."""
    import numpy as np
    rep = sim.stage_report()
    et = {k: v for k, v in rep.items() if not k.startswith(("gl_", "cpu_"))}
    sm = list(sim.tissue.sim_ms)
    solver = float(np.mean(sm)) if sm else 0.0
    tp = (et.get("tejido_paso") or {}).get("medio")
    des = {"solver_ms": round(solver, 2), "solver_p95": round(float(np.percentile(sm, 95)), 2) if sm else 0.0}
    if tp is not None:
        des["logica_tejido_ms"] = round(max(0.0, tp - solver), 2)
    return {"etapas": et, "fisica_desglose": des}


def fisica_perf_arg(txt):
    """'hud_panel=off,dist_vec=on' -> {'hud_panel': 'off', 'dist_vec': 'on'} (sim3d_gpu.fisica_perf)."""
    out = {}
    for kv in (txt or "").split(","):
        if kv.strip():
            k, _, v = kv.partition("=")
            out[k.strip()] = v.strip() or "on"
    return out


def run_case(preset, modo, segundos, backend_name, w=1280, h=720, perfil=None, gl_timers=False, kprof=False, fisica_perf=None,
             contexto=None):
    if kprof:
        activar_perfil_kernels()
    from endotrainer.sim3d.app3d import Sim3D, synthetic_box_frame, OPEN, CLOSED
    t_build = time.perf_counter(); vram0 = vram_used_mb()
    lc = {"sim3d_gpu": {"render_d": perfil_render_d(perfil, gl_timers)}} if (perfil or gl_timers) else None
    if fisica_perf:
        lc = lc or {"sim3d_gpu": {}}; lc["sim3d_gpu"]["fisica_perf"] = fisica_perf_arg(fisica_perf)
    if contexto:                                  # 1.3.44: --ab-contexto off,on (lo mismo que --contexto de main3d.py)
        lc = lc or {}; lc["contexto"] = contexto
    sim = Sim3D(w, h, preset, backend_name, local_cfg=lc, verbose=False, procedure={**MODOS, **MODOS_EXTRA}[modo])
    sim._adapt = lambda: None                     # subpasos fijos: medimos el preset tal cual
    R0, t0 = sim.scope.pose(); raw = synthetic_box_frame(sim, R0, t0, w, h)
    hands = ["izquierda"] if modo == "una_mano" else ["izquierda", "derecha"]

    def inputs(t):
        """Puntas sinteticas: circulo lento por el campo; pinza cierra 1 s de cada 3 s (agarre + traccion)."""
        tips, jaws = {}, {}
        for k, hd in enumerate(hands):
            ph = t * 0.6 + k * math.pi
            cx = w * (0.42 if k == 0 else 0.58)
            tips[hd] = (cx + 0.12 * w * math.cos(ph), h * 0.5 + 0.12 * h * math.sin(ph))
            jaws[hd] = CLOSED if (t + k * 1.5) % 3.0 < 1.0 else OPEN
        return tips, jaws

    dt, now = 1 / 60, 0.0
    for _ in range(15):                           # calentamiento: compilacion JIT fuera de la medida
        sim.frame(raw, now, *inputs(now)); now += dt
    build_s = time.perf_counter() - t_build
    sim.frame_ms.clear(); sim.render_ms.clear(); sim.tissue.sim_ms.clear(); sim.stage_ms.clear()
    if kprof:
        import taichi as ti
        ti.profiler.clear_kernel_profiler_info()
    mem0 = rss_mb(); mem_pk = mem0 or 0; vram_pk = vram0 or 0; n = 0
    tend = time.perf_counter() + segundos
    while time.perf_counter() < tend:
        sim.frame(raw, now, *inputs(now)); now += dt; n += 1
        if n % 60 == 0:
            mem_pk = max(mem_pk, rss_mb() or 0); vram_pk = max(vram_pk, vram_used_mb() or 0)
    fm, rm, sm = sim.frame_ms, sim.render_ms, sim.tissue.sim_ms
    sub = sim.tissue.substeps
    fps = lambda ms: round(1000.0 / ms, 1) if ms > 0 else None
    mean = lambda a: sum(a) / len(a) if a else 0.0
    return {"preset": sim.preset, "modo": modo, "procedimiento": {**MODOS, **MODOS_EXTRA}[modo], "backend": sim.active, "frames": n,
            "tets": getattr(getattr(sim.tissue, "scene", None), "n_tets", None),
            "subpasos": sub, "arranque_s": round(build_s, 1),
            "fps_total_medio": fps(mean(fm)), "fps_total_p1": fps(pct(fm, 99)),
            "fps_fisica_medio": fps(mean(sm)), "fps_fisica_p1": fps(pct(sm, 99)),
            "fps_render_medio": fps(mean(rm)), "fps_render_p1": fps(pct(rm, 99)),
            "fisica_ms_medio": round(mean(sm), 2), "ms_por_subpaso": round(mean(sm) / max(1, sub), 3),
            "render_ms_medio": round(mean(rm), 2), "frame_ms_medio": round(mean(fm), 2),
            "ram_proceso_mb": round(mem_pk, 0) if mem_pk else None,
            "vram_usada_mb": round(vram_pk - (vram0 or 0), 0) if vram0 is not None else None,
            **render_d_info(sim, perfil), **etapas_info(sim),
            **({"fisica_perf": dict(sim.c.get("fisica_perf") or {})} if fisica_perf else {}),
            **(contexto_info(sim, contexto) if contexto else {}),
            **(perfil_kernels(n) if kprof else {})}


def contexto_info(sim, contexto):
    """1.3.44: estado del contexto del caso y coste de la deteccion de contacto (ms por llamada, por punta)."""
    cc = getattr(sim.tissue, "ctx_contacto", None)
    out = {"contexto": contexto, "contexto_activo": cc is not None}
    if cc is not None:
        ms = list(cc.ms)
        out.update(contexto_tris=sim.tissue.contexto.n_tris, contexto_build_ms=sim.tissue.contexto.build_ms,
                   contacto_ms_mediana=round(pct(ms, 50), 4) if ms else None, contacto_ms_p95=round(pct(ms, 95), 4) if ms else None,
                   contacto_llamadas=len(ms))
    return out


def ab_contexto_deltas(res):
    """--ab-contexto off,on: por (modo, preset) medias de los pares y delta on - off de render/fisica/frame (ms) y fps,
    mas gl_contexto/gl_halo (con --gl-timers) y contacto_ms. Criterios del plan rev. 2 §5 (LOQ, RTX 5060): delta render
    <= 0,5 ms, contacto <= 0,2 ms; en otra maquina se reporta sin veredicto de LOQ."""
    out = []
    keys = sorted({(r.get("modo"), r.get("preset")) for r in res if "error" not in r and r.get("contexto")})
    avg = lambda v: round(sum(v) / len(v), 3) if v else None
    for m, p in keys:
        g = lambda c, k: [r[k] for r in res if r.get("modo") == m and r.get("preset") == p and "error" not in r
                          and r.get("contexto") == c and r.get(k) is not None]
        row = {"modo": m, "preset": p, "pares": min(len(g("off", "frame_ms_medio")), len(g("on", "frame_ms_medio")))}
        for k in ("render_ms_medio", "fisica_ms_medio", "frame_ms_medio", "fps_total_medio", "fps_total_p1"):
            a_, b_ = avg(g("off", k)), avg(g("on", k))
            row[k] = {"off": a_, "on": b_, "delta": None if a_ is None or b_ is None else round(b_ - a_, 3)}
        gl = {}
        for k in ("gl_contexto", "gl_halo", "gl_tejido", "gl_estaticas"):
            v = [((r.get("gl_ms") or {}).get(k) or {}).get("medio") for r in res if r.get("modo") == m and r.get("preset") == p
                 and r.get("contexto") == "on" and "error" not in r]
            v = [x for x in v if x is not None]
            if v:
                gl[k] = avg(v)
        row["gl_ms_on"] = gl
        row["contacto_ms_mediana"] = avg(g("on", "contacto_ms_mediana")); row["contexto_tris"] = (g("on", "contexto_tris") or [None])[0]
        dr = row["render_ms_medio"]["delta"]
        row["criterio_plan"] = {"delta_render_ms_<=0.5": None if dr is None else dr <= 0.5,
                                "contacto_ms_<=0.2": None if row["contacto_ms_mediana"] is None else row["contacto_ms_mediana"] <= 0.2,
                                "nota": "criterios definidos para la LOQ (RTX 5060, CUDA); en otra maquina son orientativos"}
        out.append(row)
    return out


def texto_ab_contexto(ab):
    L = ["", "A/B CONTEXTO (1.3.44: off = v1.3.43; on = organos de contexto + aspecto realista + halo)"]
    for r in ab:
        f = lambda k: r[k]
        L.append(f"  {r['modo']:<10}{r['preset']:<8} pares {r['pares']} · render {f('render_ms_medio')['off']} -> {f('render_ms_medio')['on']} ms "
                 f"(Δ {f('render_ms_medio')['delta']}) · física Δ {f('fisica_ms_medio')['delta']} ms · frame Δ {f('frame_ms_medio')['delta']} ms · "
                 f"fps {f('fps_total_medio')['off']} -> {f('fps_total_medio')['on']} · contacto {r['contacto_ms_mediana']} ms · "
                 f"{r['contexto_tris']} tris" + (" · " + " ".join(f"{k} {v}" for k, v in r["gl_ms_on"].items()) if r["gl_ms_on"] else ""))
    return "\n".join(L)


def perfil_kernels(frames):
    """Caso --kprof: kernels individuales + agrupados por kernel Python (_solve, _predict, ...) con lanzamientos/frame."""
    import re
    ks = kernels_info(frames); grp = {}
    for name, v in ks.items():
        if name == "error":
            continue
        g = re.sub(r"_c\d+_\d+_kernel_\d+_\w+$", "", name)
        d = grp.setdefault(g, {"lanzamientos_por_frame": 0.0, "ms_por_frame": 0.0})
        d["lanzamientos_por_frame"] = round(d["lanzamientos_por_frame"] + v["llamadas"] / max(1, frames), 2)
        d["ms_por_frame"] = round(d["ms_por_frame"] + v["ms_por_frame"], 4)
    return {"perfil_fisica": True, "kernels": ks, "kernels_por_tipo": dict(sorted(grp.items(), key=lambda kv: -kv[1]["ms_por_frame"]))}


def render_d_info(sim, perfil):
    """Columnas de la opcion D (solo si hay perfil o timers): gl_ms {pasada: {medio, p95}} y render_d {perfil, tier}."""
    r = getattr(sim, "renderer", None)
    if r is None or not getattr(r, "rd_on", False):
        return {} if not perfil else {"render_d": {"perfil": perfil}}
    gl = {k: {"medio": round(sum(v) / len(v), 3), "p95": round(pct(list(v), 95), 3)}
          for k, v in sim.stage_ms.items() if k.startswith(("gl_", "cpu_")) and len(v)}
    out = {"render_d": {"perfil": perfil or "off", "tier": r.tier, "gl_renderer": r.info, "efectos": dict(r.rd_act)}}
    if gl:
        out["gl_ms"] = gl
    return out


def ab_deltas(res, perfiles):
    """Pares A/B intercalados -> por (modo, preset): fps medio/p1 de cada perfil y criterio de no regresion
    (fps medio B >= 0,97 x A y p1 B >= 0,95 x A; APROXIMADO, diseno D §4)."""
    out = []
    a, b = perfiles[0], perfiles[1]
    keys = sorted({(r.get("modo"), r.get("preset")) for r in res if "error" not in r})
    for m, p in keys:
        g = lambda perf, k: [r[k] for r in res if r.get("modo") == m and r.get("preset") == p and "error" not in r
                             and (r.get("render_d") or {}).get("perfil") == perf and r.get(k)]
        ma, mb, pa, pb_ = g(a, "fps_total_medio"), g(b, "fps_total_medio"), g(a, "fps_total_p1"), g(b, "fps_total_p1")
        if not (ma and mb):
            continue
        avg = lambda v: sum(v) / len(v)
        rm = avg(mb) / avg(ma); rp = (avg(pb_) / avg(pa)) if (pa and pb_) else None
        out.append({"modo": m, "preset": p, "a": a, "b": b, "fps_medio_a": round(avg(ma), 1), "fps_medio_b": round(avg(mb), 1),
                    "ratio_medio": round(rm, 3), "ratio_p1": None if rp is None else round(rp, 3),
                    "sin_regresion": rm >= 0.97 and (rp is None or rp >= 0.95), "pares": min(len(ma), len(mb))})
    return out


# ------------------------------------------------------------------ veredicto
def ok(r):
    return r.get("fps_total_medio") and r["fps_total_medio"] >= OBJ_FPS and (r.get("fps_total_p1") or 0) >= OBJ_P1


def veredicto(res, sis):
    lines = []
    for modo, txt in (("una_mano", "con una mano"), ("uniportal", "en uniportal con dos manos")):
        rs = [r for r in res if r.get("modo") == modo and "error" not in r]
        good = [r["preset"] for r in rs if ok(r)]
        best = max(good, key=PRESETS.index) if good else None
        if best:
            lines.append(f"- {txt.capitalize()}: usa la calidad «{best.upper()}» (va fluida, ≥{OBJ_FPS:.0f} fps).")
        elif rs:
            f = max(rs, key=lambda r: r.get("fps_total_medio") or 0)
            lines.append(f"- {txt.capitalize()}: ninguna calidad llega a {OBJ_FPS:.0f} fps; la mejor es «{f['preset'].upper()}» "
                         f"con {f['fps_total_medio']} fps. Se podrá usar, pero irá a tirones.")
    bk = next((r["backend"] for r in res if r.get("backend")), None)
    if bk == "cpu":
        lines.append("- Aviso: el simulador está usando la CPU, no la tarjeta gráfica. Instala o actualiza el driver de "
                     "NVIDIA y en el Panel de control de NVIDIA asigna Python a la GPU NVIDIA.")
    elif bk == "vulkan":
        lines.append("- Aviso: se usa Vulkan, no CUDA. Funciona, pero un driver NVIDIA reciente suele dar más rendimiento.")
    if sis.get("vram_mb") and sis["vram_mb"] < 4000:
        lines.append(f"- La gráfica tiene {sis['vram_mb']:.0f} MB de memoria; es poca, mejor no subir de la calidad recomendada.")
    lines.append("- En portátil: tenlo enchufado y en modo de máximo rendimiento durante el uso.")
    return lines


def texto(sis, res, ver, segundos, ab=None):
    L = [f"ENDOTRAINER 3D · PRUEBA DE RENDIMIENTO · {datetime.now():%Y-%m-%d %H:%M}", "",
         "EQUIPO", f"  Sistema: {sis['so']}  ·  Python {sis['python']}", f"  CPU: {sis['cpu']} ({sis['nucleos_logicos']} hilos)",
         f"  RAM: {sis['ram_gb']} GB", f"  GPU: {sis['gpu']}" + (f"  ·  VRAM {sis['vram_mb']:.0f} MB  ·  driver {sis['driver']}" if sis.get('vram_mb') else ""),
         f"  Motor de cálculo: {next((r['backend'] for r in res if r.get('backend')), 'ninguno')}", "",
         f"RESULTADOS ({segundos:.0f} s por caso, sin webcam, entradas sintéticas; p1 = el 1 % de fotogramas más lentos)",
         f"  {'modo':<10}{'calidad':<8}{'fps tot':>8}{'p1':>6}{'física':>8}{'p1':>6}{'render':>8}{'p1':>6}{'subp':>5}{'ms/sub':>7}{'RAM MB':>8}{'VRAM':>6}  ok"
         + ("  perfil D  GPU ms" if any("render_d" in r for r in res) else "")]
    for r in [x for x in res if not x.get("perfil_fisica")]:
        if "error" in r:
            L.append(f"  {r['modo']:<10}{r['preset']:<8}  ERROR: {r['error'][:90]}"); continue
        v = lambda k: "-" if r.get(k) is None else f"{r[k]:.0f}" if isinstance(r[k], float) and r[k] >= 100 else str(r[k])
        L.append(f"  {r['modo']:<10}{r['preset']:<8}{v('fps_total_medio'):>8}{v('fps_total_p1'):>6}{v('fps_fisica_medio'):>8}"
                 f"{v('fps_fisica_p1'):>6}{v('fps_render_medio'):>8}{v('fps_render_p1'):>6}{v('subpasos'):>5}{v('ms_por_subpaso'):>7}"
                 f"{v('ram_proceso_mb'):>8}{v('vram_usada_mb'):>6}  {'sí' if ok(r) else 'no'}"
                 + (f"  {r['render_d'].get('perfil', '-'):<9}" + (f"{sum(x['medio'] for k, x in r['gl_ms'].items() if k.startswith('gl_')):7.2f}"
                    if r.get("gl_ms") else "      -") if "render_d" in r else ""))
    L += ["", "VEREDICTO", *ver, "", "Umbral usado: 30 fps de media y 20 fps en el p1 (criterio APROXIMADO)."]
    L += texto_etapas(res)
    if ab:
        L += ["", "A/B OPCION D (pares intercalados; sin regresion = fps medio >= 0,97 x A y p1 >= 0,95 x A, APROXIMADO)"]
        for d in ab:
            L.append(f"  {d['modo']:<10}{d['preset']:<8}{d['a']} {d['fps_medio_a']} fps -> {d['b']} {d['fps_medio_b']} fps · "
                     f"x{d['ratio_medio']} (p1 x{d['ratio_p1']}) · {d['pares']} pares · {'OK' if d['sin_regresion'] else 'REGRESION'}")
    return "\n".join(L)


def texto_etapas(res):
    """Seccion ETAPAS (ms medios por frame) y KERNELS (caso --perfil-fisica: profiler de Taichi)."""
    L = []
    ok_ = [r for r in res if "error" not in r and r.get("etapas") and not r.get("perfil_fisica")]
    if ok_:
        L += ["", "ETAPAS POR FRAME (ms medios; tejido_paso = solver + logica Python del tejido)"]
        for r in ok_:
            d = r.get("fisica_desglose") or {}
            et = "  ".join(f"{k} {v['medio']:.2f}" for k, v in r["etapas"].items())
            L.append(f"  {r['modo']:<10}{r['preset']:<8}{(r.get('render_d') or {}).get('perfil', '') or '':<6}"
                     f"solver {d.get('solver_ms', 0):.2f} · logica {d.get('logica_tejido_ms', 0):.2f} · {et}")
    for r in res:
        if not r.get("perfil_fisica") or "error" in r:
            continue
        ks = r.get("kernels") or {}
        L += ["", f"KERNELS DE FISICA · {r['modo']} · {r['preset']} · {r.get('backend')} · {r.get('frames')} frames "
                  "(profiler de Taichi; sincroniza tras cada kernel, NO comparable con los fps de arriba)"]
        if "error" in ks:
            L.append(f"  profiler no disponible: {ks['error'][:120]}"); continue
        for g, v in (r.get("kernels_por_tipo") or {}).items():
            L.append(f"  {g:<44}{v['lanzamientos_por_frame']:>9.1f} lanz/frame{v['ms_por_frame']:>10.3f} ms/frame")
        L.append(f"  {'kernel':<44}{'llamadas':>9}{'ms/frame':>10}{'medio ms':>10}{'max ms':>9}")
        for k, v in list(ks.items())[:20]:
            L.append(f"  {k[:44]:<44}{v['llamadas']:>9}{v['ms_por_frame']:>10.3f}{v['medio_ms']:>10.4f}{v['max_ms']:>9.3f}")
    return L


def main():
    ap = argparse.ArgumentParser(description="Benchmark de rendimiento Endotrainer 3D (sin webcam)")
    ap.add_argument("--segundos", type=float, default=20)
    ap.add_argument("--presets", default=",".join(PRESETS))
    ap.add_argument("--modos", default=",".join(MODOS))
    ap.add_argument("--backend", choices=["cuda", "vulkan", "cpu"])
    ap.add_argument("--salida", default=os.path.join(ROOT, "informes"))
    ap.add_argument("--caso", help=argparse.SUPPRESS)      # interno: preset:modo -> JSON por stdout
    ap.add_argument("--ab-render-d", metavar="PERFIL_A,PERFIL_B",
                    help="opcion D: A/B intercalado (perfiles off, auto, on, solo:<efecto>), p. ej. off,auto")
    ap.add_argument("--repeticiones", type=int, default=3, help="pares A/B por caso (con --ab-render-d o --ab-contexto)")
    ap.add_argument("--ab-contexto", metavar="off,on", help="1.3.44: pares A/B intercalados contexto apagado/encendido "
                    "(solo modos con contexto: colecisto)")
    ap.add_argument("--contexto", choices=["on", "off"], help=argparse.SUPPRESS)   # interno: contexto del subproceso
    ap.add_argument("--gl-timers", action="store_true", help="timers GL por pasada (columnas gl_ms en el JSON)")
    ap.add_argument("--perfil", help=argparse.SUPPRESS)     # interno: perfil D del subproceso
    ap.add_argument("--perfil-fisica", action="store_true",
                    help="caso extra por modo (preset 1.o, 15 s) con el profiler de kernels de Taichi: seccion KERNELS")
    ap.add_argument("--kprof", action="store_true", help=argparse.SUPPRESS)   # interno: subproceso con profiler
    ap.add_argument("--fisica-perf", metavar="CLAVE=on|off,...",
                    help="kill switches de fisica-perf para todos los casos, p. ej. hud_panel=off,dist_vec=off")
    a = ap.parse_args()
    if a.caso:
        p, m = a.caso.split(":")
        try:
            r = run_case(p, m, a.segundos, a.backend, perfil=a.perfil, gl_timers=a.gl_timers, kprof=a.kprof,
                         fisica_perf=a.fisica_perf, contexto=a.contexto)
        except Exception as e:   # noqa
            r = {"preset": p, "modo": m, "error": repr(e)}
        print("@@RESULT@@" + json.dumps(r, default=float)); return 0
    sis = sistema(); res = []
    print(f"CPU: {sis['cpu']} · RAM {sis['ram_gb']} GB · GPU: {sis['gpu']}")
    presets = [p.strip() for p in a.presets.split(",") if p.strip()]
    modos = [m.strip() for m in a.modos.split(",") if m.strip()]
    perfiles = [x.strip() for x in a.ab_render_d.split(",") if x.strip()] if a.ab_render_d else [None]
    if a.ab_render_d and len(perfiles) != 2:
        ap.error("--ab-render-d necesita exactamente dos perfiles: A,B")
    for pf in perfiles:
        if pf:
            perfil_render_d(pf)               # valida antes de lanzar subprocesos
    ctxs = [x.strip() for x in a.ab_contexto.split(",") if x.strip()] if a.ab_contexto else [None]
    if a.ab_contexto and (sorted(ctxs) != ["off", "on"] or a.ab_render_d):
        ap.error("--ab-contexto espera exactamente off,on (y no se combina con --ab-render-d)")
    reps = max(1, a.repeticiones) if (a.ab_render_d or a.ab_contexto) else 1
    runs = [(m, p, pf, False, cx) for m in modos for p in presets for _ in range(reps) for pf in perfiles for cx in ctxs]   # A,B,A,B...
    if a.perfil_fisica:                       # al final: el profiler no perturba los pares A/B
        runs += [(m, presets[0], perfiles[0], True, ctxs[0]) for m in modos]
    total = len(runs); i = 0
    for m, p, pf, kp, cx in runs:
        i += 1
        seg = min(a.segundos, 15.0) if kp else a.segundos
        print(f"[{i}/{total}] {m} · calidad {p}" + (f" · D {pf}" if pf else "") + (" · perfil kernels" if kp else "") + (f" · contexto {cx}" if cx else "")
              + f" ({seg:.0f} s + arranque)...", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--caso", f"{p}:{m}", "--segundos", str(seg)]
        if kp:
            cmd += ["--kprof"]
        if a.fisica_perf:
            cmd += ["--fisica-perf", a.fisica_perf]
        if a.backend:
            cmd += ["--backend", a.backend]
        if pf:
            cmd += ["--perfil", pf]
        if cx:
            cmd += ["--contexto", cx]
        if a.gl_timers:
            cmd += ["--gl-timers"]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=seg * 6 + 300)
            line = next((l for l in out.stdout.splitlines() if l.startswith("@@RESULT@@")), None)
            r = json.loads(line[10:]) if line else {"preset": p, "modo": m, "error": (out.stderr or "sin salida").strip()[-300:]}
        except subprocess.TimeoutExpired:
            r = {"preset": p, "modo": m, "error": "tiempo agotado"}
        res.append(r)
        print("     " + (f"ERROR {r['error'][:120]}" if "error" in r else
                         f"{r['fps_total_medio']} fps (p1 {r['fps_total_p1']}) · {r['backend']}"), flush=True)
    medidos = [r for r in res if not r.get("perfil_fisica")]
    ver = veredicto([r for r in medidos if (r.get("render_d") or {}).get("perfil") in (None, perfiles[0])], sis)
    ab = ab_deltas(medidos, perfiles) if a.ab_render_d else None
    abc = ab_contexto_deltas(medidos) if a.ab_contexto else None
    os.makedirs(a.salida, exist_ok=True); stamp = datetime.now().strftime("%Y%m%d_%H%M")
    base = os.path.join(a.salida, f"rendimiento_{stamp}")
    txt = texto(sis, res, ver, a.segundos, ab) + (texto_ab_contexto(abc) if abc else "")
    with open(base + ".txt", "w", encoding="utf-8") as f_txt:
        f_txt.write(txt)
    with open(base + ".json", "w", encoding="utf-8") as f_json:
        json.dump({"sistema": sis, "resultados": res, "veredicto": ver, "segundos_por_caso": a.segundos,
                   "umbral": {"fps_medio": OBJ_FPS, "fps_p1": OBJ_P1, "nota": "APROXIMADO"},
                   **({"render_d": {"perfiles": perfiles, "repeticiones": reps, "deltas": ab}} if ab is not None else {}),
                   **({"contexto_ab": {"repeticiones": reps, "deltas": abc}} if abc is not None else {})},
                  f_json, indent=1, ensure_ascii=False)
    print("\n" + txt + f"\n\nInforme: {base}.txt / .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
