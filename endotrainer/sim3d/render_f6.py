"""1.3.66 Bloque D F6 (Phys, SPEC_BLOQUE_D.md §F6): GLSL hacia Lap Mentor sobre el shader realista. TODO APAGADO por defecto.

render.f6 (config.yaml o JSON del procedimiento; cada efecto por separado):
  pelicula_humeda   rugosidad de la pelicula serosa 0.05-0.08 con ruido; 'wet' sube con la sangre (por vertice) y con la
                    irrigacion (agua_irrigada_ml, se seca en ~30 s); luz casi coaxial (fibra a luz_offset_mm del eje optico).
  sss_espesor       SSS por espesor: el tejido estirado o comprimido (mas fino) es mas translucido (tinte calido + transmision).
  tension_realista  el mapa de tension en modo realista: blanqueo del tejido estirado (pierde el rojo capilar) en lugar de los
                    colores didacticos ambar/rojo (que no se dibujan con este efecto).
  isquemia          isquemia distal: tras un clip (vaso_proc) o una linea de grapas (grapado) el tejido distal vira hacia
                    isquemia_color (0.35, 0.15, 0.2) en isquemia_s (60 s), con un frente que avanza distalmente.
  humo_soft         humo con soft particles (se desvanece contra la profundidad de la escena, sin bordes duros), flotacion
                    (sube y se ensancha) y velo (haze) que decae en ~haze_s (4 s) cuando el humo se va.
Con todo OFF: ni GLSL, ni objetos GL, ni cambios en la fisica del humo (imagen identica byte a byte).
Todos menos humo_soft requieren el shader realista (render.shader_realista / realista_procs); sin el quedan off con motivo.
Sin colores didacticos, sin instrumento virtual, todo procedural. Valores APROXIMADOS (criterio visual, no calibrados)."""
import math

import numpy as np

F6_DEFECTO = {"pelicula_humeda": False, "sss_espesor": False, "tension_realista": False, "isquemia": False,
              "humo_soft": False,
              "rugosidad": [0.05, 0.08], "luz_offset_mm": 4.0, "secado_s": 30.0, "ml_mojado": 20.0,
              "isquemia_color": [0.35, 0.15, 0.2], "isquemia_s": 60.0, "isquemia_largo_mm": 30.0,
              "isquemia_largo_clip_mm": 20.0,
              "haze_s": 4.0, "humo_suave_mm": 6.0, "humo_flotacion": 0.03, "haze_max": 0.30}
EFECTOS = ("pelicula_humeda", "sss_espesor", "tension_realista", "isquemia", "humo_soft")
MAX_ISQ = 16


def _bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "on", "si", "sí", "yes")
    return bool(v)


def f6_cfg(cfg):
    rc = (cfg or {}).get("render") or {}
    f = rc.get("f6") if isinstance(rc.get("f6"), dict) else {}
    out = {**F6_DEFECTO, **f}
    for e in EFECTOS:
        out[e] = _bool(out[e])
    return out


def humo_soft_on(cfg):
    return f6_cfg(cfg)["humo_soft"]


def activos(cfg, realista):
    """-> (dict efecto -> bool, dict efecto -> motivo si quedo off)."""
    c = f6_cfg(cfg); act = {}; mot = {}
    for e in EFECTOS:
        act[e] = bool(c[e])
        if act[e] and e != "humo_soft" and not realista:
            act[e] = False; mot[e] = "requiere el shader realista (render.shader_realista / realista_procs)"
    return act, mot


# ---------------------------------------------------------------- GLSL (solo se inyecta lo de los efectos activos)
A_VS_MAIN = "vb = blood;"
A_FS_MAIN = "void main(){"
A_FS_BASE = "  base = mix(base, vec3(0.42, 0.02, 0.03), clamp(vb, 0.0, 1.0));"
A_LUZ = "vec3 Ld = eye - wp;"
A_SH = "c = (base * wrapR + sssC) * attR * cav + vec3(s1 + s2) * attR * mix(1.0, cav, 0.6) + amb + rim;"


def _glsl_vec(v):
    return "vec3(%s)" % ", ".join("%.4f" % float(x) for x in v)


def inject_vs(vs):
    assert vs.count(A_VS_MAIN) == 1 and vs.count("in float blood;") == 1, "VS cambio: revisar render_f6"
    return vs.replace("in float blood;", "in float blood; in vec2 f6a; out vec2 vf6;").replace(A_VS_MAIN, A_VS_MAIN + " vf6 = f6a;")


def usa_atributo(act):
    return bool(act.get("sss_espesor") or act.get("tension_realista"))


def inject_fs(fs, act, c):
    """Sobre el FS realista (despues de shader_realista.inject_fs / inject_vaso). Solo inserta (y desplaza la luz si
    pelicula_humeda): las anclas de los demas inyectores siguen unicas."""
    for a in (A_FS_MAIN, A_FS_BASE, A_SH):
        assert fs.count(a) == 1, "FS realista cambio: revisar render_f6 (%s)" % a
    uni = []; mat = ["  float f6_thin = 0.0;"]
    if usa_atributo(act):
        uni.append("in vec2 vf6;")
    mat.append("  if (RL && mid < 9.5) {                       // 1.3.66 F6 (Bloque D)")
    if act.get("isquemia"):
        uni.append("uniform float f6_now; uniform int nisq; uniform vec4 isA[%d]; uniform vec4 isB[%d]; uniform vec4 isC[%d];"
                   % (MAX_ISQ, MAX_ISQ, MAX_ISQ))
        mat.append("""    float isq = 0.0;                             // isquemia distal (clip: cilindro; grapas: banda tras la linea)
    if (nisq > 0) for (int i = 0; i < %(N)d; i++) { if (i >= nisq) break;
      vec3 q = wp - isA[i].xyz; vec3 d = isB[i].xyz; float a = dot(q, d); if (a <= 0.0) continue;
      float Lq = isB[i].w; float k = clamp((f6_now - isA[i].w) / %(T).3f, 0.0, 1.0);
      float fr = clamp(k * 1.25 - 0.25 * a / Lq, 0.0, 1.0);          // el frente avanza distalmente
      float hl = isC[i].w; float m;
      if (hl < 0.0) { float rad = length(q - d * a); m = 1.0 - smoothstep(-hl * 1.2, -hl * 2.2 + 0.001, rad); }
      else { float s = abs(dot(q, isC[i].xyz)); m = (1.0 - smoothstep(hl, hl + 0.004, s)) * smoothstep(0.0005, 0.003, a); }
      m *= 1.0 - smoothstep(0.7 * Lq, Lq, a);
      isq = max(isq, m * fr); }
    base = mix(base, %(C)s * (0.85 + 0.30 * fbm(wp * 140.0)), 0.80 * isq);
    kS *= 1.0 - 0.30 * isq; sssK *= 1.0 - 0.50 * isq;""" % {"N": MAX_ISQ, "T": float(c["isquemia_s"]), "C": _glsl_vec(c["isquemia_color"])})
    if act.get("tension_realista"):
        mat.append("""    float blq = smoothstep(0.0, 1.0, vf6.x);       // blanqueo por tension (realista, sin mapa didactico)
    float luq = dot(base, vec3(0.30, 0.59, 0.11));
    base = mix(base, vec3(luq) * vec3(1.10, 1.02, 0.98) + vec3(0.16, 0.13, 0.12), 0.55 * blq);""")
    if act.get("sss_espesor"):
        mat.append("""    f6_thin = clamp(vf6.y, 0.0, 1.0);             // SSS por espesor: estirado/comprimido = mas fino
    sssK *= 1.0 + 1.6 * f6_thin; wrapK = min(wrapK + 0.25 * f6_thin, 0.9);""")
    if act.get("pelicula_humeda"):
        r0, r1 = (float(x) for x in c["rugosidad"])
        uni.append("uniform float f6_wet; uniform vec3 f6_lofs;")
        mat.append("""    vec3 Pq = use_rest > 0.5 ? vrr : wp;          // pelicula humeda: rugosidad %(a).2f-%(b).2f con ruido
    float wetF = clamp(f6_wet + 0.9 * vb, 0.0, 1.0);
    float rN = mix(%(a).4f, %(b).4f, noise(Pq * 900.0));
    rS = mix(rN, %(a).4f, 0.8 * wetF); kS *= 1.0 + 0.7 * wetF; kB *= 1.0 + 0.3 * wetF; base *= 1.0 - 0.06 * wetF;""" % {"a": r0, "b": r1})
    mat.append("  }")
    head, sep, tail = fs.partition(A_FS_MAIN)
    tail = tail.replace(A_FS_BASE, "\n".join(mat) + "\n" + A_FS_BASE)
    if act.get("sss_espesor"):
        tail = tail.replace(A_SH, A_SH + "\n    c += base * sssT * f6_thin * 0.12 * attR;      // 1.3.66 F6: transmision del tejido fino")
    if act.get("pelicula_humeda"):
        assert tail.count(A_LUZ) == 1, "FS cambio: revisar render_f6 (luz)"
        tail = tail.replace(A_LUZ, "vec3 Ld = eye + f6_lofs - wp;")      # luz casi coaxial (fibra junto a la optica)
    return head + "\n".join(uni) + "\n" + sep + tail


# ---------------------------------------------------------------- humo con soft particles + velo
VS_HUMO = """#version 330
uniform mat4 mvp; uniform float scale; uniform float life; in vec3 pos; in float age; out float va; out float vz; out float vs;
void main(){ vec4 c = mvp * vec4(pos, 1.0); gl_Position = c; va = age; vz = c.w; vs = float(gl_VertexID % 97);
  float g = age / life; gl_PointSize = scale * (0.5 + 1.1 * g) / max(c.w, 0.01); }"""
FS_HUMO = """#version 330
uniform float life; uniform sampler2D dep; uniform float znear; uniform float zfar; uniform float suave;
in float va; in float vz; in float vs; out vec4 o;
float lin(float d){ return znear * zfar / (zfar - d * (zfar - znear)); }
float h2(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float n2(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }
void main(){ vec2 q = gl_PointCoord * 2.0 - 1.0; float r = dot(q, q); if (r > 1.0) discard;
  float zs = lin(texelFetch(dep, ivec2(gl_FragCoord.xy), 0).r);
  float fade = clamp((zs - vz) / suave, 0.0, 1.0); if (fade <= 0.0) discard;   // soft particle (y prueba de profundidad)
  float g = va / life; vec2 sd = vec2(vs * 1.37, vs * 2.11);
  float wisp = 0.45 + 0.55 * (0.65 * n2(q * 2.2 + sd + g * 1.5) + 0.35 * n2(q * 5.0 - sd));   // volutas (no disco plano)
  float a = pow(1.0 - r, 1.6) * 0.11 * wisp * (1.0 - g) * smoothstep(0.0, 0.08, g) * fade;
  o = vec4(vec3(0.86, 0.85, 0.82), a); }"""
VS_HAZE = """#version 330
in vec2 p; out vec2 uv; void main(){ uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }"""
FS_HAZE = """#version 330
uniform sampler2D dep; uniform float haze; uniform float znear; uniform float zfar; in vec2 uv; out vec4 o;
float lin(float d){ return znear * zfar / (zfar - d * (zfar - znear)); }
void main(){ float z = lin(texelFetch(dep, ivec2(gl_FragCoord.xy), 0).r);
  float k = haze * mix(0.55, 1.0, smoothstep(0.06, 0.30, z));                   // mas velo cuanto mas lejos
  o = vec4(vec3(0.80, 0.79, 0.76), k); }"""


def paso_humo(smoke, dt, cfg):
    """Fisica del humo con humo_soft: flotacion (acelera hacia arriba) y se ensancha (turbulencia lateral amortiguada)."""
    if len(smoke):
        c = f6_cfg(cfg)
        smoke[:, 5] += float(c["humo_flotacion"]) * dt
        smoke[:, 3:5] *= 0.995
    return smoke


def lado_distal(C, u, structures, tissue_x=None):
    """Normal (unitaria, en planta) hacia el lado DISTAL de una linea de grapas: si la cruza un vaso/conducto, hacia donde
    crece su arco (los arcos van del origen hacia la periferia); si no, hacia el lado con menos tejido (la pieza)."""
    u = np.asarray(u, float); w = np.cross([0.0, 0.0, 1.0], u); w /= max(np.linalg.norm(w), 1e-12)
    c = C.mean(0); hl = 0.5 * float(np.ptp(C @ u)) + 0.002
    for s in structures or ():
        if s.get("kind") not in ("arteria", "vena", "biliar"):
            continue
        P = np.asarray(s["pts"], float)
        for k in range(len(P) - 1):
            a, b = P[k] - c, P[k + 1] - c
            la, lb = a @ w, b @ w
            if la * lb <= 0 and la != lb:
                f = la / (la - lb); m = a + f * (b - a)
                if abs(m @ u) <= hl:
                    return w if (b - a) @ w > 0 else -w
    if tissue_x is not None and len(tissue_x):
        l = (np.asarray(tissue_x)[:, :2] - c[:2]) @ w[:2]; s_ = (np.asarray(tissue_x)[:, :2] - c[:2]) @ u[:2]
        band = np.abs(s_) <= hl
        if (l[band] > 0).sum() > (l[band] < 0).sum():
            return -w
    return w


class F6Estado:
    """Estado por frame de los efectos F6 en LapRenderer (solo se crea con algun efecto activo)."""

    def __init__(self, r, tissue, cfg, act, mot):
        self.r = r; self.t = tissue; self.c = f6_cfg(cfg); self.act = act; self.motivos = mot
        self.wet = 0.0; self.haze = 0.0; self._irr = None; self._tprev = None; self._dist = {}
        self.b_f6 = None; self._f6_key = None; self.p_humo = self.p_haze = None; self._res = []
        n = len(tissue.scene.X) if hasattr(tissue, "scene") else 0
        if usa_atributo(act) and n:
            self.b_f6 = r.ctx.buffer(np.zeros((n, 2), np.float32).tobytes()); self._res.append(self.b_f6)
        if act.get("humo_soft"):
            ctx = r.ctx
            self.p_humo = ctx.program(vertex_shader=VS_HUMO, fragment_shader=FS_HUMO)
            self.p_haze = ctx.program(vertex_shader=VS_HAZE, fragment_shader=FS_HAZE)
            self.vao_humo = ctx.vertex_array(self.p_humo, [(r.b_smoke, "3f 1f", "pos", "age")])
            self.vao_haze = ctx.vertex_array(self.p_haze, [(r.b_quad, "2f", "p")])
            self.fbo_nd = ctx.framebuffer([r.col_tex])                       # sin profundidad: se LEE dep_tex
            self._res += [self.p_humo, self.p_haze, self.vao_humo, self.vao_haze, self.fbo_nd]

    def release(self):
        for o in self._res:
            try:
                o.release()
            except Exception:  # noqa
                pass
        self._res = []

    # ---- atributo por vertice (x = blanqueo por tension, y = finura para el SSS)
    def atributo(self, t, n):
        if self.b_f6 is None:
            return
        from .tension_map import smoothstep
        st = getattr(t, "last_stretch", None); tc = (getattr(t, "cfg", None) or {}).get("tear") or {}
        warn, lim = float(tc.get("warn_stretch", 1.6)), float(tc.get("stretch", 2.0))
        a = np.zeros((n, 2), np.float32)
        if st is not None and len(st) == len(t.scene.T):
            st = np.asarray(st, np.float32).reshape(-1); m = st > 1.05           # = tension_map.vertex_stretch, solo tets
            vs = np.ones(n, np.float32)                                          # estirados (pocos): ~10x mas rapido
            if m.any():
                Tt = self.__dict__.get("_T64")
                if Tt is None:
                    Tt = self._T64 = np.asarray(t.scene.T, np.int64).reshape(-1, 4)
                np.maximum.at(vs, Tt[m].ravel(), np.repeat(st[m], 4))
            s0 = 0.5 * (1.0 + warn)                     # como el 'hot' de 1.3.64 (no infla con la pretension de reposo)
            if self.act.get("tension_realista"):
                a[:, 0] = smoothstep(s0, lim, vs)
            if self.act.get("sss_espesor"):
                a[:, 1] = 0.8 * smoothstep(1.05, lim, vs)
        gp = getattr(t, "grapado", None)
        if self.act.get("sss_espesor") and gp is not None and len(gp.blanqueo) == n:
            a[:, 1] = np.maximum(a[:, 1], np.clip(gp.blanqueo / 0.6, 0.0, 1.0))
        key = hash(np.round(a * 50).astype(np.int8).tobytes())
        if key != self._f6_key:
            self._f6_key = key; self.b_f6.write(a.tobytes())

    # ---- uniforms del frame
    def _dt(self, now):
        dt = 0.0 if self._tprev is None else min(max(float(now) - self._tprev, 0.0), 0.25)
        self._tprev = float(now)
        return dt

    def fuentes_isquemia(self, t):
        A = []; B = []; C = []
        vp = getattr(t, "vasos_proc", None)
        if vp is not None:
            for i in vp.idx:
                name = t.scene.structures[i]["name"]; cl = [c for c in vp.model.clips if c["vaso"] == name]
                for c_, (p, d, r0) in zip(cl, vp.clips_de(i)):
                    A.append((*p, float(c_.get("t", 0.0)))); B.append((*d, float(self.c["isquemia_largo_clip_mm"]) / 1000.0))
                    C.append((1.0, 0.0, 0.0, -max(float(r0), 0.0015)))
        gp = getattr(t, "grapado", None)
        if gp is not None and len(gp.grapas_v):
            P, U = gp.grapas_mundo()
            for j, dis in enumerate(gp.disparos):
                sel = gp.grapas_disp == j
                if not sel.any():
                    continue
                Q = P[sel]; u = U[sel][0]
                if j not in self._dist:
                    self._dist[j] = lado_distal(Q, u, t.scene.structures, t.positions())
                d = self._dist[j]; hl = 0.5 * float(np.ptp(Q @ u))
                A.append((*Q.mean(0), float(dis["t"]))); B.append((*d, float(self.c["isquemia_largo_mm"]) / 1000.0))
                C.append((*u, hl))
        return A[:MAX_ISQ], B[:MAX_ISQ], C[:MAX_ISQ]

    def uniforms(self, pm, t, now, R):
        from .render_gl import _u
        dt = self._dt(now)
        if self.act.get("pelicula_humeda"):
            fl = getattr(t, "fluido", None); irr = float(getattr(fl, "irrigado_ml", 0.0)) if fl is not None else 0.0
            d_irr = 0.0 if self._irr is None else max(irr - self._irr, 0.0); self._irr = irr
            self.wet = min(1.0, self.wet * math.exp(-dt / max(float(self.c["secado_s"]), 1e-3)) + d_irr / max(float(self.c["ml_mojado"]), 1e-3))
            _u(pm, "f6_wet", float(self.wet))
            off = np.asarray(R, float).T @ np.array([float(self.c["luz_offset_mm"]) / 1000.0, 0.0, 0.0])
            _u(pm, "f6_lofs", tuple(float(v) for v in off))
        if self.act.get("isquemia"):
            A, B, C = self.fuentes_isquemia(t)
            z = [(0.0, 0.0, 0.0, 0.0)] * (MAX_ISQ - len(A))
            _u(pm, "f6_now", float(now)); _u(pm, "nisq", int(len(A)))
            _u(pm, "isA", np.asarray(list(A) + z, np.float32)); _u(pm, "isB", np.asarray(list(B) + z, np.float32))
            _u(pm, "isC", np.asarray(list(C) + z, np.float32))
        if self.act.get("humo_soft"):
            sm = t.smoke; mx = float(t.cfg["smoke"]["max"]) if hasattr(t, "cfg") else 600.0
            tau = max(float(self.c["haze_s"]), 0.1) / 3.0                  # ~95 % menos en haze_s
            dens = min(1.0, len(sm) / max(0.35 * mx, 1.0))
            self.haze = max(self.haze * math.exp(-dt / tau), float(self.c["haze_max"]) * dens)

    def dibujar_humo(self, mvp, near, far):
        """Humo soft + velo, sobre col_tex leyendo dep_tex (FBO sin profundidad). Devuelve True si dibujo algo."""
        from .render_gl import _u
        r = self.r; ctx, mgl = r.ctx, r.mgl; sm = r.t.smoke
        if not len(sm) and self.haze < 0.004:
            return False
        self.fbo_nd.use(); ctx.viewport = (0, 0, r.w, r.h)
        ctx.disable(mgl.DEPTH_TEST); ctx.enable(mgl.BLEND); ctx.blend_func = mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA
        r.dep_tex.use(8)
        if len(sm):
            ctx.enable(mgl.PROGRAM_POINT_SIZE)
            r.b_smoke.write(np.ascontiguousarray(sm[:, [0, 1, 2, 6]], np.float32).tobytes())
            p = self.p_humo
            _u(p, "mvp", mvp); _u(p, "scale", r.h * 0.07); _u(p, "life", r.cfg["smoke"]["life_s"]); _u(p, "dep", 8)
            _u(p, "znear", near); _u(p, "zfar", far); _u(p, "suave", float(self.c["humo_suave_mm"]) / 1000.0)
            self.vao_humo.render(mgl.POINTS, vertices=len(sm))
        if self.haze >= 0.004:
            p = self.p_haze
            _u(p, "dep", 8); _u(p, "haze", float(self.haze)); _u(p, "znear", near); _u(p, "zfar", far)
            self.vao_haze.render(mgl.TRIANGLE_STRIP)
        ctx.disable(mgl.BLEND); r.fbo.use(); ctx.enable(mgl.DEPTH_TEST)
        return True
