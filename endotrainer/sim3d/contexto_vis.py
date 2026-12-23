"""1.3.44: dibujo del contexto anatomico (malla fusionada de contexto.py) y halo de las estructuras criticas.

Programas PROPIOS (p_ctx, p_halo): VS_MESH/FS_MESH no cambian, asi que con el contexto apagado la imagen es identica byte
a byte a v1.3.43 (ni un objeto GL nuevo). Todo procedural y determinista (sin imagenes externas ni assets CC-BY-SA):
- atlas 2D de vasos 512^2 generado con numpy al cargar (ruido de valor con domain warping + crestas), semilla fija;
- ruido de valor en el shader para lobulillos (higado, epiplon) en media/alta/ultra.
Materiales (id en contexto.MATERIALES): higado (Glisson humeda: 2 lobulos especulares), serosa (rosa salmon + red de
vasos subserosos), colon (serosa + tenias por coordenada), epiplon (grasa lobulillar, wrap + borde calido), peritoneo
(rosa palido brillante, vasos finos), ligamento, vesicula. Atenuacion por distancia al campo para esconder los bordes.
Hundimiento: los vertices semirrigidos se hunden <= 4 mm alrededor de la punta que los presiona (solo dibujo)."""
import numpy as np

from .contexto import MATERIALES

VS_CTX = """#version 330
uniform mat4 mvp; uniform vec4 tipA; uniform vec4 tipB; uniform float dent_r;
in vec3 pos; in vec3 nrm; in vec3 col; in float mid; in float semi;
out vec3 wp; out vec3 wn; out vec3 vc; flat out int vm;
vec3 dent(vec3 p, vec3 n, vec4 t){
  if (t.w <= 0.0) return vec3(0.0);
  float d = distance(p, t.xyz); float k = exp(-(d * d) / (dent_r * dent_r));
  return -n * t.w * k;
}
void main(){
  vec3 p = pos + semi * (dent(pos, nrm, tipA) + dent(pos, nrm, tipB));
  wp = p; wn = nrm; vc = col; vm = int(mid + 0.5); gl_Position = mvp * vec4(p, 1.0);
}"""

FS_CTX = """#version 330
uniform vec3 eye; uniform float power; uniform sampler2D vasos; uniform int detalle; uniform vec2 centro; uniform vec2 aten;
in vec3 wp; in vec3 wn; in vec3 vc; flat in int vm; out vec4 o;
float h(vec3 p){ return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float noise(vec3 p){ vec3 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  return mix(mix(mix(h(i), h(i+vec3(1,0,0)), f.x), mix(h(i+vec3(0,1,0)), h(i+vec3(1,1,0)), f.x), f.y),
             mix(mix(h(i+vec3(0,0,1)), h(i+vec3(1,0,1)), f.x), mix(h(i+vec3(0,1,1)), h(i+vec3(1,1,1)), f.x), f.y), f.z); }
float vas(vec3 p, vec3 n, float f){             // atlas de vasos biplanar (xy / proyeccion lateral)
  vec3 a = abs(n); float w = a.z / max(a.x + a.y + a.z, 1e-4);
  return mix(texture(vasos, p.xz * f + 0.37).r, texture(vasos, p.xy * f).r, w);
}
float ggx(vec3 n, vec3 H, float a){ float x = clamp(dot(n, H), 0.0, 1.0); float d = max(x*x*(a*a-1.0)+1.0, 1e-4); return a*a / (3.14159*d*d); }
void main(){
  vec3 n = normalize(wn); vec3 V = normalize(eye - wp); if (dot(n, V) < 0.0) n = -n;
  vec3 base = vc; float r1 = 0.30, k1 = 0.9, r2 = 0.0, k2 = 0.0, wrapk = 0.30; vec3 rim = vec3(0.0);
  if (vm == 1) {                                  // higado: lobulillos sutiles + Glisson humeda
    if (detalle >= 2) { float l = noise(wp * 700.0); base *= 0.90 + 0.16 * smoothstep(0.25, 0.75, l); }
    float b = noise(wp * 90.0); base *= 0.92 + 0.12 * b;
    r1 = 0.16; k1 = 1.25; r2 = 0.55; k2 = 0.35; wrapk = 0.25;
  } else if (vm == 2 || vm == 3) {                // 1.3.64 (Anat): serosa rosa-gris / tostada, vasos serosos finos; colon con tenias y apendices
    base = mix(base, vec3(0.68, 0.55, 0.47), 0.45);
    base *= 0.94 + 0.09 * noise(wp * 240.0);       // moteado fino de la serosa (no plastico liso)
    float v = detalle >= 1 ? vas(wp, n, 24.0) : 0.0;
    base = mix(base, vec3(0.60, 0.22, 0.21), smoothstep(0.30, 0.95, v) * 0.32);
    r1 = 0.12; k1 = 0.75; r2 = 0.45; k2 = 0.12; wrapk = 0.16;
    if (vm == 3) {
      float a = atan(n.y, n.x) * 3.0 + wp.z * 40.0;
      float t = smoothstep(0.86, 0.97, sin(a));    // tenia: banda longitudinal blanquecina mas brillante
      base = mix(base, vec3(0.80, 0.74, 0.64), t * 0.55); r1 = mix(r1, 0.09, t);
      float s = smoothstep(0.55, 0.80, sin(a - 0.9)); // apendices epiploicos: grumos amarillos junto a la tenia
      float g = noise(wp * vec3(140.0, 140.0, 60.0)); float ap = s * smoothstep(0.62, 0.78, g);
      float lob = 0.86 + 0.18 * noise(wp * 520.0);
      base = mix(base, vec3(0.86, 0.70, 0.34) * lob, ap * 0.85);
      rim = vec3(1.0, 0.78, 0.40) * pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.10 * ap;
    }
  } else if (vm == 4) {                           // epiplon: grasa lobulillar, translucidez falsa
    float l = noise(wp * (detalle >= 2 ? 520.0 : 260.0)); base *= 0.84 + 0.22 * l;
    float v = detalle >= 1 ? vas(wp, n, 14.0) : 0.0; base = mix(base, vec3(0.62, 0.16, 0.12), v * 0.45);
    r1 = 0.30; k1 = 0.8; wrapk = 0.55; rim = vec3(1.0, 0.75, 0.35) * pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.18;
  } else if (vm == 8) {                           // 1.3.63 grasa (borde fino): globulos como la grasa de los tets
    vec3 P = wp * (detalle >= 2 ? 260.0 : 160.0); vec3 ip = floor(P); float d1 = 9.0, d2 = 9.0; float hc = 0.0;
    for (int k = 0; k < 27; k++) { vec3 o3 = vec3(float(k % 3) - 1.0, float((k / 3) % 3) - 1.0, float(k / 9) - 1.0);
      vec3 c = ip + o3 + vec3(h(ip + o3), h(ip + o3 + 7.1), h(ip + o3 + 3.3)); float dd = length(P - c);
      if (dd < d1) { d2 = d1; d1 = dd; hc = h(ip + o3 + 1.7); } else if (dd < d2) { d2 = dd; } }
    float surco = smoothstep(0.0, 0.30, d2 - d1); float dome = sqrt(max(1.0 - d1 * d1 * 1.3, 0.04));
    base *= (0.80 + 0.30 * hc) * mix(0.78, 1.0, surco) * (0.88 + 0.20 * noise(wp * 45.0));
    base = mix(base, vec3(1.0, 0.90, 0.62), 0.12 * dome);
    float v = detalle >= 1 ? vas(wp, n, 14.0) : 0.0; base = mix(base, vec3(0.70, 0.16, 0.10), v * 0.35);
    r1 = 0.16; k1 = 1.4; wrapk = 0.55; rim = vec3(1.0, 0.75, 0.35) * pow(1.0 - max(dot(n, V), 0.0), 3.0) * 0.12;
  } else if (vm == 5) {                           // peritoneo parietal
    float v = detalle >= 1 ? vas(wp, n, 6.0) : 0.0; base = mix(base, vec3(0.60, 0.18, 0.20), v * 0.35);
    r1 = 0.20; k1 = 1.1; wrapk = 0.30;
  } else if (vm == 6) { r1 = 0.28; k1 = 0.9; wrapk = 0.35; }        // ligamento redondo
  else if (vm == 7) { r1 = 0.18; k1 = 1.3; wrapk = 0.30; }          // fondo vesicular
  vec3 Ld = eye - wp; float d2 = max(dot(Ld, Ld), 1e-4); vec3 L = Ld / sqrt(d2);
  float att = min(power * 0.012 / d2, 3.0);
  float ndl = max(dot(n, L), 0.0); float wrap = max((dot(n, L) + wrapk) / (1.0 + wrapk), 0.0);
  vec3 H = normalize(L + V);
  float F = 0.028 + 0.972 * pow(clamp(1.0 - dot(H, V), 0.0, 1.0), 5.0);
  float spec = (ggx(n, H, r1) * k1 + (k2 > 0.0 ? ggx(n, H, r2) * k2 : 0.0)) * F * ndl * 0.25;
  vec3 sss = base * vec3(1.0, 0.35, 0.25) * (wrap - ndl) * 0.6;
  vec3 c = (base * wrap + sss) * att + vec3(spec) * att + base * 0.04 + rim * att;
  float fd = 1.0 - smoothstep(aten.x, aten.y, distance(wp.xy, centro));       // luz del laparoscopio: bordes en sombra
  o = vec4(c * (0.15 + 0.85 * fd), 1.0);
}"""

VS_HALO = """#version 330
uniform mat4 mvp; in vec3 pos; in vec3 nrm; out vec3 wn; out vec3 wp;
void main(){ wn = nrm; wp = pos; gl_Position = mvp * vec4(pos, 1.0); }"""
FS_HALO = """#version 330
uniform vec3 eye; uniform vec3 color; uniform float amp; in vec3 wn; in vec3 wp; out vec4 o;
void main(){ vec3 n = normalize(wn); vec3 V = normalize(eye - wp); float f = 1.0 - abs(dot(n, V));
  o = vec4(color * amp * (0.25 + 0.75 * f * f), 1.0); }"""

HALO_COL = {1: (0.95, 0.80, 0.15), 2: (1.0, 0.18, 0.12)}


def atlas_vasos(n=512, seed=1344):
    """Atlas tileable de vasos (R8): crestas de un ruido de valor con domain warping. Determinista."""
    rng = np.random.default_rng(seed)

    def vnoise(period, X, Y):
        L = rng.random((period, period))
        x, y = X * period, Y * period; i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - i, y - j; fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        a = L[i % period, j % period]; b = L[(i + 1) % period, j % period]
        c = L[i % period, (j + 1) % period]; d = L[(i + 1) % period, (j + 1) % period]
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    u = np.arange(n) / n; X, Y = np.meshgrid(u, u, indexing="ij")
    wx = vnoise(4, X, Y) * 0.6 + vnoise(8, X, Y) * 0.3; wy = vnoise(4, Y, X) * 0.6 + vnoise(8, Y, X) * 0.3
    Xw, Yw = (X + 0.18 * wx) % 1.0, (Y + 0.18 * wy) % 1.0
    v = np.zeros_like(X)
    for per, a, wdt in ((6, 1.0, 0.035), (12, 0.6, 0.025), (24, 0.35, 0.02)):
        r = np.abs(vnoise(per, Xw, Yw) - 0.5)
        v = np.maximum(v, a * np.clip(1.0 - r / wdt, 0, 1) ** 2)
    return (np.clip(v, 0, 1) * 255).astype(np.uint8)


class ContextoGL:
    """Recursos GL del contexto (creados solo con el contexto encendido)."""
    def __init__(self, ctx, mgl, contexto, cfg, structures, preset="baja"):
        from .render_gl import tube_mesh
        self.ctx, self.mgl, self.cx = ctx, mgl, contexto
        cc = cfg.get("contexto_cfg") or {}
        self.detalle = int((cc.get("detalle_por_preset") or {}).get(preset, 0))
        self.aten = tuple(float(v) for v in cc.get("atenuacion_m", (0.11, 0.17)))
        hd = cc.get("hundimiento") or {}
        self.dent_r, self.dent_max = float(hd.get("radio_m", 0.012)), float(hd.get("max_m", 0.004))
        W, H = cfg["field_m"]; self.centro = (float(W) / 2, float(H) / 2)
        self.halo_on = bool(cc.get("halo", True))
        self.res = []
        fs_ctx = FS_CTX
        if cc.get("perfil_174_visual"):     # 1.3.74 (Anat P1-5c y P1-7), solo con perfil_174: lobulillos del higado desde detalle >= 1
            for a_, b_ in (("if (detalle >= 2) { float l = noise(wp * 700.0);", "if (detalle >= 1) { float l = noise(wp * 700.0);"),
                           ("wp * (detalle >= 2 ? 260.0 : 160.0)", "wp * (detalle >= 2 ? 520.0 : 420.0)")):
                if a_ in fs_ctx:
                    fs_ctx = fs_ctx.replace(a_, b_)
        self.p_ctx = ctx.program(vertex_shader=VS_CTX, fragment_shader=fs_ctx); self.res.append(self.p_ctx)
        V, N, C, M, S, F = contexto.V, contexto.N, contexto.C, contexto.M, contexto.S, contexto.F
        bufs = [(ctx.buffer(np.ascontiguousarray(V, np.float32).tobytes()), "3f", "pos"),
                (ctx.buffer(np.ascontiguousarray(N, np.float32).tobytes()), "3f", "nrm"),
                (ctx.buffer(np.ascontiguousarray(C, np.float32).tobytes()), "3f", "col"),
                (ctx.buffer(np.ascontiguousarray(M, np.float32).tobytes()), "1f", "mid"),
                (ctx.buffer(np.ascontiguousarray(S, np.float32).tobytes()), "1f", "semi")]
        ib = ctx.buffer(np.ascontiguousarray(F, np.int32).tobytes())
        self.res += [b for b, _, _ in bufs] + [ib]
        self.vao = ctx.vertex_array(self.p_ctx, bufs, ib, skip_errors=True); self.res.append(self.vao)
        at = atlas_vasos()
        self.tex = ctx.texture(at.shape[::-1], 1, np.ascontiguousarray(at.T).tobytes())
        self.tex.build_mipmaps(); self.tex.filter = (mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR); self.tex.repeat_x = self.tex.repeat_y = True
        self.res.append(self.tex)
        self.halos = {}                        # nombre de critica -> vao
        if self.halo_on:
            self.p_halo = ctx.program(vertex_shader=VS_HALO, fragment_shader=FS_HALO); self.res.append(self.p_halo)
            for s in structures:
                if not s.get("critical"):
                    continue
                Vh, Nh, Fh = tube_mesh(s["pts"], float(s["radius"]) * 1.6 + 0.0008, 14, 6)
                b1 = ctx.buffer(Vh.astype(np.float32).tobytes()); b2 = ctx.buffer(Nh.astype(np.float32).tobytes())
                bi = ctx.buffer(Fh.astype(np.int32).tobytes())
                vao = ctx.vertex_array(self.p_halo, [(b1, "3f", "pos"), (b2, "3f", "nrm")], bi, skip_errors=True)
                self.res += [b1, b2, bi, vao]; self.halos[s["name"]] = vao
        self.halo_last = {}

    def tips_uniform(self, ultimo):
        """ultimo: ContactoContexto.ultimo {mano: (organo, penetracion_m, xyz)} -> 2 vec4 (xyz punta, hundimiento m)."""
        out = []
        for u in list((ultimo or {}).values())[:2]:
            if u:
                p = u[2]; out.append((float(p[0]), float(p[1]), float(p[2]), min(max(float(u[1]), 0.0), self.dent_max)))
        while len(out) < 2:
            out.append((0.0, 0.0, 0.0, 0.0))
        return out

    def draw(self, mvp, eye, power, tips):
        from .render_gl import _u
        pc = self.p_ctx
        _u(pc, "mvp", mvp); _u(pc, "eye", eye); _u(pc, "power", float(power)); _u(pc, "detalle", int(self.detalle))
        _u(pc, "centro", self.centro); _u(pc, "aten", self.aten); _u(pc, "dent_r", self.dent_r)
        _u(pc, "tipA", tuple(tips[0])); _u(pc, "tipB", tuple(tips[1]))
        self.tex.use(8); _u(pc, "vasos", 8)
        self.vao.render()

    def draw_halo(self, mvp, eye, alert_levels, now):
        """Halo aditivo SIN profundidad (se ve a traves de la grasa) en la critica de nivel >= 1 de cada mano."""
        from .render_gl import _u
        self.halo_last = {}
        if not self.halos:
            return 0
        act = {}
        for _, (lvl, name, _) in (alert_levels or {}).items():
            if lvl >= 1 and name in self.halos:
                act[name] = max(act.get(name, 0), int(lvl))
        if not act:
            return 0
        ctx, mgl = self.ctx, self.mgl
        ctx.disable(mgl.DEPTH_TEST); ctx.enable(mgl.BLEND); ctx.blend_func = mgl.ONE, mgl.ONE; ctx.depth_mask = False
        ph = self.p_halo; _u(ph, "mvp", mvp); _u(ph, "eye", eye)
        for name, lvl in act.items():
            pulse = 0.5 + 0.5 * np.sin(now * (9.0 if lvl == 2 else 5.0))
            _u(ph, "color", HALO_COL[min(lvl, 2)]); _u(ph, "amp", float((0.45 if lvl == 2 else 0.28) * (0.6 + 0.4 * pulse)))
            self.halos[name].render()
        ctx.depth_mask = True; ctx.disable(mgl.BLEND); ctx.enable(mgl.DEPTH_TEST)
        self.halo_last = act
        return len(act)

    def release(self):
        for o in reversed(self.res):
            try:
                o.release()
            except Exception:  # noqa
                pass
        self.res = []; self.halos = {}
