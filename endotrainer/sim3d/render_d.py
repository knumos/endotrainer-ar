"""Opcion D (mejora visual ModernGL), fase F0: instrumentacion, tiers de GPU de render y flags.

Diseno: /workspace/endophys/runs/render_d_diseno_20261111.md (EndoPhys, 11-nov-2026). Solo dibujo/medida: nada de
este modulo toca la fisica, la puntuacion, _adapt, ADAPT_MIN_FRAC, hold_frames, el clamp de 300 ms ni el dt de XPBD.

Principio "OFF byte a byte": con todos los flags en off (por defecto) no se inyecta GLSL, no se crean programas, FBO,
texturas ni queries, no cambia el orden de las llamadas GL y el informe no gana la clave render_d.

Flags (sim3d_gpu.render_d; defaults EN CODIGO, shared/endotrainer_data.json no cambia):
  modo        "por_efecto" (defecto: cada efecto usa su valor) | "off" (gana sobre todo) | "auto" | "on"
              auto/on: los efectos IMPLEMENTADOS que el usuario no configuro explicitamente pasan a auto/on.
  gl_timers   False | True   timers GL_TIME_ELAPSED por pasada + desglose CPU (independiente de modo)
  csv         True           con gl_timers, run_live escribe informes/render_pasadas_<stamp>.csv
  <efecto>    "off" | "auto" | "on"   ("on" fuerza el efecto aunque el tier diga que no)
Efectos: instr_cache (F0-b), sangrado (F1, sangre_vis.py; alias 'sangre' del diseno), detalle (F2, detalle_normal.py;
alias 'detalle_normal'), ao (F3a, ao_vol.py: volumen horneado + capsulas). Reservados (sin efecto hasta su fase):
ssao (F3b). sombra_mapa (F4, sombra_mapa.py: shadow map ortografico cenital; render_d.sombra_mapa_modo
mapa|ambas).
config.yaml:  sim3d_gpu: {render_d: {instr_cache: on}}   (tambien se acepta sim3d: {render_d: ...})
CLI main3d:   --render-d off|auto|on   --gl-timers
"""
import contextlib
import json
import re
import time
from collections import deque
from datetime import datetime

VALID = ("off", "auto", "on")
MODOS = ("por_efecto", "off", "auto", "on")
IMPLEMENTED = ("instr_cache", "sangrado", "detalle", "ao", "sombra_mapa")   # efectos con codigo (F0-b, F1, F2, F3a, F4)
RESERVED = ("ssao",)                                              # F3b: se acepta y se ignora
ALIAS = {"sangre": "sangrado", "detalle_normal": "detalle"}       # nombre del diseno/otro -> clave del flag
EFFECTS = IMPLEMENTED + RESERVED
# sombra_celdas (F0-c): alturas bajo las puntas sin heightmap completo. Resultado identico -> ON siempre; no es un
# efecto visual (no cuenta para any_on ni para modo off). 'off' = heightmap completo de v1.3.29 (kill switch).
# superficie_rapida y lectura_rapida (F0-d): misma salida bit a bit, ON siempre; tampoco son efectos. 'off' = camino
# de v1.3.29: np.unique de la frontera tras cada desgarro / lectura RGB + volteo numpy del frame final.
KILL_SWITCHES = ("sombra_celdas", "superficie_rapida", "lectura_rapida")
RENDER_D_DEFAULT = {"modo": "por_efecto", "gl_timers": False, "csv": True, **{k: "on" for k in KILL_SWITCHES}, "sombra_mapa_modo": "mapa",
                    **{e: "off" for e in EFFECTS}}

# Pasadas instrumentadas (orden del frame; sombra_mapa solo existe con F4 ON). Futura: ssao.
# 1.3.44: "contexto" (organos de contexto) y "halo" (criticas en alerta) solo dibujan con --contexto on.
PASES = ("sombra_mapa", "oclusion", "bg", "estaticas", "contexto", "tejido", "halo", "instrumentos", "extras", "humo", "gotas", "post")
CPU_ETAPAS = ("cpu_subida_cam", "cpu_uniforms", "cpu_sombra", "cpu_sync_fisica", "cpu_normales", "cpu_sangre", "cpu_sangrado", "cpu_ao", "cpu_mallas_instr",
              "cpu_readback", "cpu_flip")

# ------------------------------------------------------------------ tiers de GPU de render (F0-c)
SOFTWARE_PATTERNS = (r"llvmpipe", r"softpipe", r"swiftshader", r"microsoft basic render", r"gdi generic")
INTEGRATED_PATTERNS = (r"\bintel\b", r"intel\(r\)", r"radeon\s*(\(tm\)\s*)?graphics", r"radeon\s*(\(tm\)\s*)?vega",
                       r"\bvega\s*\d+\s*graphics", r"\bapple\s*m\d",
                       r"radeon\s*(\(tm\)\s*)?\d{3}m\b")          # iGPU Ryzen: Radeon 680M / 760M / 780M / 880M / 890M
# Intel Arc DEDICADA (A310..A770, A370M, B570/B580): no es integrada. Las Arc iGPU (Meteor/Lunar Lake: 'Arc(TM) Graphics',
# 'Arc(TM) 140V/130V GPU') siguen como integrada por \bintel\b.
INTEL_DISCRETE_PATTERNS = (r"\barc\s*(\(tm\))?\s*[ab]\d{3}m?\b",)
MODEST_RADEON_PATTERNS = (r"\bRX\s*[45]\d\d\b",)
TIERS = ("software", "integrada", "modesta", "normal")


def render_tier(gl_renderer, gl_vendor=""):
    """GL_RENDERER (+ GL_VENDOR) -> 'software' | 'integrada' | 'modesta' | 'normal'.
    Se decide por GL (la GPU que DIBUJA), no por nvidia-smi: con Optimus la fisica puede ir en la NVIDIA (CUDA) y el
    GL en la integrada. NVIDIA modesta = MODEST_GPU_PATTERNS de app3d (1.3.26, sin duplicarla)."""
    s = f"{gl_renderer or ''}".strip()
    low = s.lower()
    if not s or any(re.search(p, low) for p in SOFTWARE_PATTERNS):
        return "software"
    if any(re.search(p, low) for p in INTEL_DISCRETE_PATTERNS):
        return "normal"
    if any(re.search(p, low) for p in INTEGRATED_PATTERNS):
        return "integrada"
    from .app3d import MODEST_GPU_PATTERNS
    nvidia = "nvidia" in low or "geforce" in low or "nvidia" in f"{gl_vendor or ''}".lower()
    if nvidia and any(re.search(p, s, re.I) for p in MODEST_GPU_PATTERNS):
        return "modesta"
    if any(re.search(p, s, re.I) for p in MODEST_RADEON_PATTERNS):
        return "modesta"
    return "normal"


def gl_is_nvidia(gl_renderer, gl_vendor=""):
    return any("nvidia" in f"{x or ''}".lower() or "geforce" in f"{x or ''}".lower() for x in (gl_renderer, gl_vendor))


def optimus_aviso(gl_renderer, gl_vendor="", nvidia=None):
    """Aviso (texto) si hay una NVIDIA (nvidia-smi la ve: `nvidia` = salida de backend.nvidia_info(), None si no hay) y
    el OpenGL NO dibuja en ella (portatil Optimus/hibrido: GL en la iGPU AMD/Intel). None si no aplica.
    Desde Python no se puede exportar NvOptimusEnablement/AmdPowerXpressRequestHighPerformance (son simbolos del .exe
    que el driver lee al cargar; python.exe no los tiene): la solucion es la configuracion de Windows o del panel NVIDIA."""
    if not nvidia or gl_is_nvidia(gl_renderer, gl_vendor):
        return None
    gpu = str(nvidia).split(",")[0].strip() or "NVIDIA"
    tier = render_tier(gl_renderer, gl_vendor)
    donde = "la GPU integrada" if tier == "integrada" else ("un render por SOFTWARE" if tier == "software" else "otra GPU")
    return (f"El render 3D usa {donde} ({gl_renderer or '?'}) aunque hay una {gpu}. Forzar la NVIDIA para python.exe: "
            "Windows Configuracion > Sistema > Pantalla > Graficos > python.exe > Alto rendimiento, o Panel de control "
            "NVIDIA > Administrar configuracion 3D > Configuracion de programa > python.exe > Procesador NVIDIA de alto "
            "rendimiento; reiniciar el simulador.")


# ------------------------------------------------------------------ presupuesto (ms, ESTIMADO, validar en la 1050)
# Total de D por frame (GPU + CPU en el camino critico) sin contar el ahorro de F0-b. §4 del diseno.
# 'software' no esta en la tabla del diseno: se usa el de 'integrada' (APROXIMADO).
BUDGET_TOTAL_MS = {"baja": 0.5, "media": 1.0, "alta": 1.8, "ultra": 2.4}
BUDGET_TIER_MS = {"integrada": 0.6, "software": 0.6}
# Por efecto y preset (columna 'modesta/normal'); integrada aparte. instr_cache AHORRA ~1,3 ms de CPU (medido en el
# box); para la compuerta de auto se le exige no costar mas que el ruido (0,05 ms).
EFFECT_BUDGET_MS = {
    "gl_timers":   {"baja": 0.02, "media": 0.02, "alta": 0.02, "ultra": 0.02, "integrada": 0.03},
    "instr_cache": {"baja": 0.05, "media": 0.05, "alta": 0.05, "ultra": 0.05, "integrada": 0.05},
    "sangrado":    {"baja": 0.25, "media": 0.35, "alta": 0.45, "ultra": 0.55, "integrada": 0.40},
    "detalle":     {"baja": 0.0, "media": 0.15, "alta": 0.20, "ultra": 0.25, "integrada": 0.0},
    "ao":          {"baja": 0.0, "media": 0.15, "alta": 0.15, "ultra": 0.20, "integrada": 0.0},
    "ssao":        {"baja": 0.0, "media": 0.0, "alta": 0.6, "ultra": 0.8, "integrada": 0.0},
    "sombra_mapa": {"baja": 0.0, "media": 0.30, "alta": 0.40, "ultra": 0.60, "integrada": 0.0},
}
CPU_SAVING_MS = {"instr_cache": -1.3}      # MEDIDO en el box (1,36 ms); se informa aparte
D_COSTE = ("gl_gotas", "cpu_sangrado", "cpu_ao", "gl_sombra_mapa")      # pasadas/etapas que solo existen con efectos D (panel g)


def _preset_key(preset):
    return preset if preset in BUDGET_TOTAL_MS else "baja"       # 'test' u otros -> baja


def budget_ms(preset, tier):
    """Presupuesto total de D (ms/frame) para el preset y el tier de render."""
    if tier in BUDGET_TIER_MS:
        return BUDGET_TIER_MS[tier]
    return BUDGET_TOTAL_MS[_preset_key(preset)]


def effect_budget_ms(effect, preset, tier):
    t = EFFECT_BUDGET_MS.get(effect, {})
    return t.get("integrada" if tier in ("integrada", "software") else _preset_key(preset), 0.0)


def budget_table():
    """Tabla presupuesto por preset/tier (para el informe y el README)."""
    return {"total_ms": {**BUDGET_TOTAL_MS, **BUDGET_TIER_MS}, "por_efecto_ms": EFFECT_BUDGET_MS,
            "ahorro_cpu_ms": CPU_SAVING_MS, "nota": "ESTIMADO; validar en el PC de Oswaldo (GTX 1050) con F0"}


# Matriz de 'auto' (§5). Valor = activo o no por tier y preset. Solo instr_cache tiene codigo en F0-b.
def _auto_matrix(effect, tier, preset):
    p = _preset_key(preset)
    if effect == "instr_cache":
        return True
    if effect == "sangrado":            # software: solo la sangre por vertice de 1.3.29 (sin textura) = off
        return tier != "software"
    if effect == "detalle":
        return tier != "software"
    if effect == "ao":
        return tier in ("modesta", "normal") and p != "baja"
    if effect == "ssao":
        return tier == "normal" and p in ("alta", "ultra")
    if effect == "sombra_mapa":
        return tier in ("modesta", "normal") and p != "baja"
    return False


# ------------------------------------------------------------------ flags
def _norm_val(v):
    if v is True:
        return "on"
    if v is False or v is None:
        return "off"
    v = str(v).strip().lower()
    return v if v in VALID else None


def render_d_cfg(cfg=None, cli=None):
    """proc_cfg (o dict con 'render_d') + overrides de CLI -> (flags normalizados, avisos).
    cli: {'modo': off|auto|on, 'gl_timers': bool} (None = no tocar). Valores invalidos -> off con aviso."""
    src = (cfg or {}).get("render_d") or {}
    src = dict(src) if isinstance(src, dict) else {}
    cli = dict(cli or {})
    out = dict(RENDER_D_DEFAULT); avisos = []; explicit = set()
    for k, v in src.items():
        if k in ALIAS:
            if ALIAS[k] in src:
                avisos.append(f"render_d.{k} ignorado: ya esta render_d.{ALIAS[k]}"); continue
            k = ALIAS[k]
        if k not in RENDER_D_DEFAULT:
            avisos.append(f"render_d.{k} desconocido (ignorado)"); continue
        if k == "modo":
            m = str(v).strip().lower() if v is not None else "por_efecto"
            if m not in MODOS:
                avisos.append(f"render_d.modo={v!r} invalido -> off"); m = "off"
            out["modo"] = m
        elif k in KILL_SWITCHES:
            nv = _norm_val(v)
            if nv is None:
                avisos.append(f"render_d.{k}={v!r} invalido -> on"); nv = "on"
            out[k] = "off" if nv == "off" else "on"
        elif k == "sombra_mapa_modo":        # F4: 'mapa' (sin oscuro analitico; aviso y contacto se quedan) | 'ambas'
            m = str(v).strip().lower()
            if m not in ("mapa", "ambas"):
                avisos.append(f"render_d.sombra_mapa_modo={v!r} invalido -> mapa"); m = "mapa"
            out[k] = m
        elif k in ("gl_timers", "csv"):
            out[k] = bool(v) if not isinstance(v, str) else v.strip().lower() in ("1", "true", "on", "si", "sí", "yes")
        else:
            nv = _norm_val(v)
            if nv is None:
                avisos.append(f"render_d.{k}={v!r} invalido -> off"); nv = "off"
            out[k] = nv; explicit.add(k)
    if cli.get("modo") is not None:
        m = str(cli["modo"]).strip().lower()
        if m not in ("off", "auto", "on"):
            avisos.append(f"--render-d {cli['modo']!r} invalido -> off"); m = "off"
        out["modo"] = m
    if cli.get("gl_timers"):
        out["gl_timers"] = True
    out["_explicitos"] = sorted(explicit)
    return out, avisos


def any_on(flags):
    """True si algun flag difiere de off (la clave render_d del informe solo aparece entonces)."""
    if flags.get("gl_timers"):
        return True
    if flags.get("modo") in ("auto", "on"):
        return True
    if flags.get("modo") == "off":
        return False
    return any(flags.get(e, "off") != "off" for e in EFFECTS)


def resolve_effects(flags, tier, preset, medido=None):
    """-> {efecto: bool activo} solo de efectos IMPLEMENTADOS; motivo por efecto en 'motivos'.
    medido: seccion render_d de preset_medido.json YA validada por clave_gl (o None)."""
    modo = flags.get("modo", "por_efecto"); explicit = set(flags.get("_explicitos", ()))
    act, why = {}, {}
    for e in IMPLEMENTED:
        v = flags.get(e, "off")
        if modo == "off":
            act[e], why[e] = False, "modo off"; continue
        if modo in ("auto", "on") and e not in explicit:
            v = modo
        if v == "off":
            act[e], why[e] = False, "off"
        elif v == "on":
            act[e], why[e] = True, "forzado (on)"
        else:   # auto
            me = ((medido or {}).get("efectos") or {}).get(e)
            if me is not None:
                lim = effect_budget_ms(e, preset, tier) * 1.2
                ok = bool(me.get("ok")) and float(me.get("ms", 1e9)) <= lim
                act[e], why[e] = ok, f"auto (medido {me.get('ms')} ms, limite {lim:.2f})"
            else:
                act[e], why[e] = _auto_matrix(e, tier, preset), f"auto (tier {tier})"
    return act, why


# ------------------------------------------------------------------ preset_medido.json: seccion render_d
def clave_gl(info):
    """info = ctx.info (dict) -> '<GL_RENDERER>|<GL_VERSION>'."""
    return f"{info.get('GL_RENDERER', '?')}|{info.get('GL_VERSION', '?')}"


def read_medido(path, clave):
    """Seccion render_d de preset_medido.json si existe y su clave_gl coincide; si no, None (manda la tabla por tier)."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        s = d.get("render_d")
        if isinstance(s, dict) and s.get("clave_gl") == clave:
            return s
    except Exception:
        pass
    return None


def write_medido(path, section):
    """Anade/sustituye SOLO la clave render_d; clave, preset, medidas_ms y objetivo_fps quedan intactos."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if not isinstance(d, dict):
            d = {}
    except Exception:
        d = {}
    d["render_d"] = dict(section)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    return d


def medido_section(info, tier, preset, efectos, fecha=None):
    return {"clave_gl": clave_gl(info), "tier": tier, "preset": preset, "presupuesto_ms": budget_ms(preset, tier),
            "efectos": efectos, "fecha": fecha or datetime.now().strftime("%Y-%m-%d %H:%M")}


# ------------------------------------------------------------------ timers GL por pasada + CPU
_NULL = contextlib.nullcontext()
INVALID_NS = 2 ** 32 - 1       # llvmpipe devuelve 0xFFFFFFFF en la primera query de un contexto: se descarta


class GLTimers:
    """Timers GL_TIME_ELAPSED por pasada (moderngl ctx.query(time=True)) + desglose CPU con perf_counter.
    OFF (enabled=False): pase()/cpu() devuelven nullcontext; cero queries y la misma secuencia GL.
    Las queries se crean UNA vez en __init__ (sin fugas). Se leen tras out.read(), que ya sincroniza la GPU.
    Si el driver no soporta timer queries, queda desactivado con aviso y sin excepcion."""

    def __init__(self, ctx, enabled=False, pases=PASES, ventana=120):
        self.enabled = bool(enabled); self.aviso = None; self.q = {}
        self.hist = {}; self.ventana = ventana; self.last = {}; self.frames = 0; self.descartadas = 0
        self._used = set(); self._cpu = {}
        if not self.enabled:
            return
        try:
            for p in pases:
                self.q[p] = ctx.query(time=True)
        except Exception as e:   # noqa  (driver sin GL_TIME_ELAPSED / ARB_timer_query)
            self.enabled = False; self.q = {}; self.aviso = f"timers GL no disponibles: {e!r}"[:200]

    def pase(self, name):
        if not self.enabled:
            return _NULL
        q = self.q.get(name)
        if q is None:
            return _NULL
        self._used.add(name)
        return q

    @contextlib.contextmanager
    def _cpu_cm(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._cpu[name] = self._cpu.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0

    def cpu(self, name):
        return self._cpu_cm(name) if self.enabled else _NULL

    def collect(self):
        """Tras el readback: {'gl_<pase>': ms, 'cpu_<etapa>': ms} del frame (vacio si OFF)."""
        if not self.enabled:
            return {}
        out = {}
        try:
            for name in self._used:
                ns = self.q[name].elapsed
                if ns is None or ns < 0 or ns >= INVALID_NS:
                    self.descartadas += 1; continue
                out["gl_" + name] = ns / 1e6
        except Exception as e:   # noqa
            self.enabled = False; self.aviso = f"lectura de timers GL fallida: {e!r}"[:200]
        for k, v in self._cpu.items():
            out[k if k.startswith("cpu_") else "cpu_" + k] = v
        self._used = set(); self._cpu = {}
        self.frames += 1; self.last = out
        for k, v in out.items():
            self.hist.setdefault(k, deque(maxlen=self.ventana)).append(v)
        return out

    def resumen(self):
        """{clave: (medio, p95)} de la ventana (ultimos 120 frames)."""
        import numpy as np
        return {k: (float(np.mean(v)), float(np.percentile(v, 95))) for k, v in self.hist.items() if len(v)}

    def gpu_sum_ms(self):
        r = self.resumen()
        return sum(m for k, (m, _) in r.items() if k.startswith("gl_"))

    def release(self):
        for q in self.q.values():
            try:
                q.mglo.release() if hasattr(q, "mglo") and hasattr(q.mglo, "release") else None
            except Exception:
                pass
        self.q = {}


class PassCSV:
    """informes/render_pasadas_<stamp>.csv: una fila por frame (solo con --gl-timers)."""
    COLS = ["frame", "t", "preset", "gl_renderer", "tier", "flags_hash"] + ["gl_" + p for p in PASES] + \
           list(CPU_ETAPAS) + ["render_ms", "frame_ms", "camara_lectura", "frame_3d", "pantalla"]

    def __init__(self, path):
        import csv, os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path; self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f); self.w.writerow(self.COLS); self.n = 0

    def row(self, values):
        self.w.writerow([("" if values.get(c) is None else (round(values[c], 4) if isinstance(values[c], float) else values[c]))
                         for c in self.COLS])
        self.n += 1
        if self.n % 120 == 0:
            self.f.flush()

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


def flags_hash(flags):
    import hashlib
    s = json.dumps({k: v for k, v in sorted(flags.items()) if not k.startswith("_")}, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:8]


def aviso_lines(aviso, ancho=78):
    """Aviso largo -> lineas cortas para el panel g (prefijo AVISO)."""
    import textwrap
    return textwrap.wrap("AVISO: " + aviso, ancho) if aviso else []


def panel_lines(timers, preset, tier, renderer, flags, aviso=None):
    """Lineas del panel 'g' (media y p95 de las pasadas, ultimos 120 frames) + (texto suma, dentro de presupuesto).
    aviso: texto de optimus_aviso() (GL fuera de la NVIDIA) -> va arriba del panel."""
    av = aviso_lines(aviso)
    if not timers.enabled:
        return [f"Render D · GL {renderer} · tier {tier}", *av,
                "Timers GL apagados: arranca con --gl-timers" + (f" ({timers.aviso})" if timers.aviso else "")], None
    r = timers.resumen(); b = budget_ms(preset, tier)
    lines = [f"Render D · GL {renderer} · tier {tier} · preset {preset} · flags {flags_hash(flags)}", *av]
    for k in ["gl_" + p for p in PASES] + list(CPU_ETAPAS):
        if k in r:
            lines.append(f"  {k:<18s} {r[k][0]:6.2f} ms  p95 {r[k][1]:6.2f}")
    s = timers.gpu_sum_ms()
    # coste D separable: pasadas/etapas propias de los efectos (F1: gl_gotas + cpu_sangrado). El sombreado extra de la
    # sangre va DENTRO de gl_tejido (no separable por pasada: se mide con A/B off/on).
    d = sum(r[k][0] for k in D_COSTE if k in r)
    ok = d <= b
    lines.append(f"  suma GPU {s:.2f} ms · coste D {d:.2f} / presupuesto {b:.2f} ms/frame (+ shader en gl_tejido)")
    return lines, ok
