"""Render laparoscopico con moderngl (OpenGL 3.3) compuesto sobre la imagen de la camara.
Luz puntual coaxial en la optica (caida 1/d^2), tejido humedo (GGX + normales perturbadas), grasa con
textura procedural, vasos/nervio/ureter como tubos, ganglios, sangre, humo de energia, instrumento virtual.
Postproceso: profundidad de campo, distorsion tipo ojo de pez, vineteado circular y tonemapping."""
import numpy as np

from .geom_util import check_faces, side_vector

VS_BG = """#version 330
in vec2 p; out vec2 uv; void main(){ uv = vec2(p.x*0.5+0.5, 0.5-p.y*0.5); gl_Position = vec4(p, 0.9999, 1.0); }"""
FS_BG = """#version 330
uniform sampler2D cam; uniform float dim; in vec2 uv; out vec4 o;
void main(){ o = vec4(texture(cam, uv).bgr * dim, 1.0); }"""

VS_MESH = """#version 330
uniform mat4 mvp; uniform mat4 view;
in vec3 pos; in vec3 nrm; in vec3 col; in float blood;
out vec3 wp; out vec3 wn; out vec3 vc; out float vb;
void main(){ wp = pos; wn = nrm; vc = col; vb = blood; gl_Position = mvp * vec4(pos, 1.0); }"""
FS_MESH = """#version 330
uniform vec3 eye; uniform float rough; uniform float power; uniform float alpha; uniform float wet; uniform float procedural;
uniform float time;
in vec3 wp; in vec3 wn; in vec3 vc; in float vb; out vec4 o;
float h(vec3 p){ return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float noise(vec3 p){ vec3 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  return mix(mix(mix(h(i), h(i+vec3(1,0,0)), f.x), mix(h(i+vec3(0,1,0)), h(i+vec3(1,1,0)), f.x), f.y),
             mix(mix(h(i+vec3(0,0,1)), h(i+vec3(1,0,1)), f.x), mix(h(i+vec3(0,1,1)), h(i+vec3(1,1,1)), f.x), f.y), f.z); }
float fbm(vec3 p){ float s = 0.0, a = 0.5; for(int k=0;k<4;k++){ s += a*noise(p); p *= 2.03; a *= 0.5; } return s; }
void main(){
  vec3 n = normalize(wn); vec3 V = normalize(eye - wp); if (dot(n, V) < 0.0) n = -n;
  vec3 base = vc;
  if (procedural > 0.5) {                       // grasa: lobulillos + capilares finos
    float lob = fbm(wp * 900.0); float cap = smoothstep(0.47, 0.5, abs(noise(wp * 260.0) - 0.5) < 0.012 ? 0.5 : 0.0);
    base = mix(base * 0.82, base * 1.08, lob); base = mix(base, vec3(0.62, 0.12, 0.10), cap * 0.55);
    vec3 e = vec3(0.00025, 0.0, 0.0);
    vec3 g = vec3(fbm((wp+e.xyy)*900.0)-fbm((wp-e.xyy)*900.0), fbm((wp+e.yxy)*900.0)-fbm((wp-e.yxy)*900.0), fbm((wp+e.yyx)*900.0)-fbm((wp-e.yyx)*900.0));
    n = normalize(n - g * 1.6);
  }
  base = mix(base, vec3(0.42, 0.02, 0.03), clamp(vb, 0.0, 1.0));            // sangre
  vec3 Ld = eye - wp; float d2 = max(dot(Ld, Ld), 1e-4); vec3 L = Ld / sqrt(d2);
  float att = power * 0.012 / d2; att = min(att, 3.0);
  float ndl = max(dot(n, L), 0.0); float wrap = max((dot(n, L) + 0.35) / 1.35, 0.0);
  vec3 H = normalize(L + V); float a = rough * rough * (1.0 - 0.5 * vb);
  float ndh = clamp(dot(n, H), 0.0, 1.0); float dd = max(ndh*ndh*(a*a-1.0)+1.0, 1e-4); float D = a*a / (3.14159 * dd * dd);
  float F = 0.028 + 0.972 * pow(clamp(1.0 - dot(H, V), 0.0, 1.0), 5.0);
  float spec = D * F * ndl * wet * 0.25;
  vec3 sss = base * vec3(1.0, 0.35, 0.25) * (wrap - ndl) * 0.6;            // translucidez rojiza
  vec3 c = (base * wrap + sss) * att + vec3(spec) * att + base * 0.04;
  o = vec4(c, alpha);
}"""

VS_PTS = """#version 330
uniform mat4 mvp; uniform float scale; in vec3 pos; in float age; out float va;
void main(){ vec4 c = mvp * vec4(pos, 1.0); gl_Position = c; va = age; gl_PointSize = scale * (0.4 + age) / max(c.w, 0.01); }"""
FS_PTS = """#version 330
uniform float life; in float va; out vec4 o;
void main(){ vec2 q = gl_PointCoord * 2.0 - 1.0; float r = dot(q, q); if (r > 1.0) discard;
  float a = (1.0 - r) * 0.22 * (1.0 - va / life); o = vec4(vec3(0.85, 0.85, 0.82), a); }"""

VS_POST = """#version 330
in vec2 p; out vec2 uv; void main(){ uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }"""
FS_POST = """#version 330
uniform sampler2D col; uniform sampler2D dep; uniform vec2 res; uniform float k1; uniform float vig;
uniform float focus; uniform float dof; uniform float znear; uniform float zfar; uniform float circle;
in vec2 uv; out vec4 o;
float lin(float d){ return znear * zfar / (zfar - d * (zfar - znear)); }
const vec2 PD[12] = vec2[](vec2(-0.326,-0.406),vec2(-0.840,-0.074),vec2(-0.696,0.457),vec2(-0.203,0.621),
  vec2(0.962,-0.195),vec2(0.473,-0.480),vec2(0.519,0.767),vec2(0.185,-0.893),vec2(0.507,0.064),vec2(0.896,0.412),
  vec2(-0.322,-0.933),vec2(-0.792,-0.598));
void main(){
  vec2 c = uv * 2.0 - 1.0; float asp = res.x / res.y; vec2 q = vec2(c.x * asp, c.y);
  float r2 = dot(q, q) / (asp * asp);
  vec2 d = c * (1.0 + k1 * r2);                                   // ojo de pez / barril
  vec2 suv = d * 0.5 + 0.5;
  if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) { o = vec4(0, 0, 0, 1); return; }
  float z = lin(texture(dep, suv).r);
  float coc = clamp(dof * abs(1.0 / z - 1.0 / focus) * 0.06, 0.0, 6.0) / res.y;
  vec3 s = texture(col, suv).rgb; float wsum = 1.0;
  for (int i = 0; i < 12; i++) { s += texture(col, suv + PD[i] * coc * vec2(1.0 / asp, 1.0) * 1.0).rgb; wsum += 1.0; }
  s /= wsum;
  float rr = length(q) / circle;                                  // campo circular del laparoscopio
  float v = smoothstep(1.0, 1.0 - 0.10, rr) * (1.0 - vig * rr * rr * 0.6);
  s = s / (1.0 + s * 0.35); s = pow(s, vec3(0.95));
  o = vec4(s * v, 1.0);
}"""


# 1.3.43 (salida GPU opcional, --display glfw): el MISMO FS_POST (y su variante con oclusor) con el espejo hecho en la
# GPU (lee la columna simetrica en vez de voltear la imagen en la CPU). Las constantes originales no cambian.
_MIRROR_SRC = "vec2 c = uv * 2.0 - 1.0;"
_MIRROR_DST = "vec2 c = vec2(mirror_x > 0.5 ? 1.0 - uv.x : uv.x, uv.y) * 2.0 - 1.0;"


def fs_post_screen(src):
    """Version de pantalla de un postproceso: anade uniform mirror_x y el espejo por coordenada."""
    assert _MIRROR_SRC in src, "FS_POST cambio: revisar fs_post_screen"
    return src.replace("in vec2 uv;", "uniform float mirror_x; in vec2 uv;", 1).replace(_MIRROR_SRC, _MIRROR_DST, 1)


VS_HUD = """#version 330
in vec2 p; out vec2 uv;
void main(){ uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); gl_Position = vec4(p, 0.0, 1.0); }"""
FS_HUD = """#version 330
uniform sampler2D hud; in vec2 uv; out vec4 o;
void main(){ o = texture(hud, uv); }"""

def _u(prog, name, val):
    """Asigna un uniform solo si el compilador GLSL no lo elimino."""
    if name in prog:
        m = prog[name]
        if isinstance(val, np.ndarray):
            m.write(np.ascontiguousarray(val, "f4").tobytes())
        else:
            m.value = val


def tube_mesh(pts, r, seg=18, rings_per_seg=10):
    """r escalar (de siempre) o 1.3.60: un radio por punto (vesicula en pera), interpolado por anillo."""
    pts = np.asarray(pts, float)
    P = []; Rr = None if np.ndim(r) == 0 else []
    for i in range(len(pts) - 1):
        for t in np.linspace(0, 1, rings_per_seg, endpoint=False):
            P.append(pts[i] * (1 - t) + pts[i + 1] * t)
            if Rr is not None:
                Rr.append(r[i] * (1 - t) + r[i + 1] * t)
    P.append(pts[-1]); P = np.array(P)
    if Rr is not None:
        Rr.append(r[-1])
    V, N = [], []
    for i, c in enumerate(P):
        tng = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        tng /= max(np.linalg.norm(tng), 1e-12)
        up = np.array([1.0, 0.0, 0.0]) if abs(tng[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
        a = np.cross(tng, up); a /= max(np.linalg.norm(a), 1e-12); b = np.cross(tng, a)
        for k in range(seg):
            th = 2 * np.pi * k / seg; n = np.cos(th) * a + np.sin(th) * b
            V.append(c + n * (r if Rr is None else Rr[i])); N.append(n)
    F = []
    for i in range(len(P) - 1):
        for k in range(seg):
            a0, a1 = i * seg + k, i * seg + (k + 1) % seg; b0, b1 = a0 + seg, a1 + seg
            F += [(a0, b0, a1), (a1, b0, b1)]
    return np.array(V, np.float32), np.array(N, np.float32), np.array(F, np.int32)


_TUBE_TABLES = {}


def _ayuda_didactica(cfg):
    """1.3.60: con el contexto encendido las referencias didacticas (kind referencia: R4U, surco) solo se dibujan con la
    capa de ayuda (contexto_cfg.ayuda_didactica, apagada por defecto). Sin contexto: siempre (como antes)."""
    if not cfg.get("contexto_activo"):
        return True
    v = (cfg.get("contexto_cfg") or {}).get("ayuda_didactica", False)
    return str(v).strip().lower() in ("1", "true", "on", "si", "sí", "yes")


def _tube_tables(n_pts, seg, rings_per_seg):
    """Constantes de tube_mesh por forma (n puntos, seg, anillos): t de cada anillo, cos/sin de cada segmento y caras.
    Calculadas con las MISMAS expresiones escalares que tube_mesh (resultado identico bit a bit)."""
    key = (n_pts, seg, rings_per_seg)
    tb = _TUBE_TABLES.get(key)
    if tb is None:
        ts = np.linspace(0, 1, rings_per_seg, endpoint=False)
        cs = np.array([np.cos(2 * np.pi * k / seg) for k in range(seg)], float)
        sn = np.array([np.sin(2 * np.pi * k / seg) for k in range(seg)], float)
        n_rings = (n_pts - 1) * rings_per_seg + 1
        F = []
        for i in range(n_rings - 1):
            for k in range(seg):
                a0, a1 = i * seg + k, i * seg + (k + 1) % seg; b0, b1 = a0 + seg, a1 + seg
                F += [(a0, b0, a1), (a1, b0, b1)]
        F = np.array(F, np.int32); F.setflags(write=False)
        tb = _TUBE_TABLES[key] = (ts, cs[None, :, None], sn[None, :, None], F)
    return tb


def tubes_fast(specs):
    """Varias llamadas a tube_mesh(pts, r, seg, rings) de golpe -> [(V, N, F)] IDENTICOS bit a bit a tube_mesh.
    Mismas operaciones IEEE en el mismo orden: anillos con la misma interpolacion escalar, normas con
    np.linalg.norm por vector (misma reduccion que tube_mesh) y np.cross/productos/sumas elemento a elemento en bloque
    (np.cross hace las mismas multiplicaciones y restas con cualquier forma). Opcion D F0-b (render_d.instr_cache).
    Las caras devueltas son de solo lectura (compartidas entre frames)."""
    Ps, spans = [], []
    for pts, r, seg, rings in specs:
        pts = np.asarray(pts, float); ts = _tube_tables(len(pts), seg, rings)[0]
        P = []
        for i in range(len(pts) - 1):
            for t in ts:
                P.append(pts[i] * (1 - t) + pts[i + 1] * t)
        P.append(pts[-1]); P = np.array(P)
        n = len(P); idx = np.arange(n)
        spans.append((len(Ps) and sum(len(x) for x in Ps), n, np.minimum(idx + 1, n - 1), np.maximum(idx - 1, 0)))
        Ps.append(P)
    if not Ps:
        return []
    PA = np.concatenate(Ps)
    nxt = np.concatenate([o + a for o, _, a, _ in spans]); prv = np.concatenate([o + b for o, _, _, b in spans])
    tng = PA[nxt] - PA[prv]
    tng = tng / np.array([max(np.linalg.norm(v), 1e-12) for v in tng])[:, None]
    up = np.where((np.abs(tng[:, 2]) > 0.9)[:, None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    A = np.cross(tng, up)
    A = A / np.array([max(np.linalg.norm(v), 1e-12) for v in A])[:, None]
    B = np.cross(tng, A)
    out = []
    for (o, n, _, _), (pts, r, seg, rings), P in zip(spans, specs, Ps):
        _, cs, sn, F = _tube_tables(len(np.asarray(pts)), seg, rings)
        nn = cs * A[o:o + n, None, :] + sn * B[o:o + n, None, :]
        V = P[:, None, :] + nn * r
        out.append((V.reshape(-1, 3).astype(np.float32), nn.reshape(-1, 3).astype(np.float32), F))
    return out


def tube_mesh_fast(pts, r, seg=18, rings_per_seg=10):
    """tube_mesh identico bit a bit, vectorizado (ver tubes_fast)."""
    return tubes_fast([(pts, r, seg, rings_per_seg)])[0]


def sphere_mesh(c, r, n=14):
    V, N = [], []
    for i in range(n + 1):
        th = np.pi * i / n
        for j in range(2 * n):
            ph = 2 * np.pi * j / (2 * n)
            d = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
            V.append(np.asarray(c) + d * r); N.append(d)
    F = []
    for i in range(n):
        for j in range(2 * n):
            a, b = i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n); c2, d2 = a + 2 * n, b + 2 * n
            F += [(a, c2, b), (b, c2, d2)]
    return np.array(V, np.float32), np.array(N, np.float32), np.array(F, np.int32)


def vertex_normals(x, F):
    F = check_faces(F, len(x), "vertex_normals")        # 1.3.38: la misma validacion de F que el kernel (Sec H4)
    n = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
    # bincount (acumula en float64) en vez de np.add.at: mismas normales (dif. < 1e-5), ~1,6x mas rapido en ultra
    vn = np.empty_like(x); idx = np.asarray(F).ravel()
    for d in range(3):
        vn[:, d] = np.bincount(idx, weights=np.repeat(n[:, d], 3), minlength=len(x))
    L = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(L, 1e-12)).astype(np.float32)


def gl_projection(K, w, h, near, far):
    """Proyeccion OpenGL desde intrinsecos OpenCV (camara mira a +z, y hacia abajo)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.zeros((4, 4))
    P[0, 0] = 2 * fx / w; P[0, 2] = 1 - 2 * cx / w
    P[1, 1] = 2 * fy / h; P[1, 2] = 2 * cy / h - 1
    P[2, 2] = -(far + near) / (far - near); P[2, 3] = -2 * far * near / (far - near); P[3, 2] = -1
    cv2gl = np.diag([1, -1, -1, 1.0])
    return P @ cv2gl


def _cv2_ok():
    """F0-d: la lectura rapida necesita OpenCV (ya es dependencia de la app); sin el, camino de 1.3.29."""
    try:
        import cv2  # noqa: F401
        return True
    except Exception:  # noqa
        return False


def create_context():
    import moderngl
    errs = []
    for kw in ({}, {"backend": "egl"}):
        try:
            return moderngl.create_standalone_context(require=330, **kw)
        except Exception as e:  # noqa
            errs.append(repr(e)[:120])
    raise RuntimeError("Sin contexto OpenGL 3.3: " + " | ".join(errs))



COLOR_CLIP = (0.60, 0.61, 0.64)               # 1.3.63: clip de titanio (gris metalico)


def clip_mesh(p, d, r_vaso, largo=0.009, r_alambre=0.00035, abre=0.0007):
    """1.3.63 (Anat): clip en V de ~9 mm que cruza el vaso: vertice a un lado y dos patas hasta el otro."""
    p = np.asarray(p, float); d = np.asarray(d, float); d = d / max(float(np.linalg.norm(d)), 1e-12)
    u = np.cross(d, (0.0, 0.0, 1.0))
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(d, (1.0, 0.0, 0.0))
    u = u / np.linalg.norm(u); w = np.cross(u, d)
    a = p - u * 0.5 * largo + w * 0.2 * r_vaso
    Vs, Ns, Fs, o = [], [], [], 0
    for sg in (-1.0, 1.0):
        b = p + u * 0.5 * largo + d * sg * abre + w * 0.2 * r_vaso
        V, N, F = tube_mesh([a + d * sg * 0.0002, b], r_alambre, 8, 2)
        Vs.append(V); Ns.append(N); Fs.append(F + o); o += len(V)
    return np.concatenate(Vs).astype(np.float32), np.concatenate(Ns).astype(np.float32), np.concatenate(Fs)

class LaminaGL:
    """1.3.77 (peritoneo.lamina_calot, OFF): malla dinamica de la lamina peritoneal del triangulo de Calot. Solo tejido:
    no dibuja ningun instrumento. Se dibuja por las dos caras con el programa de malla (material grasa/areolar)."""

    def __init__(self, ctx, prog, lam, color=(0.86, 0.74, 0.58)):
        self.ctx = ctx; n = lam.n
        self.b_pos = ctx.buffer(reserve=n * 12, dynamic=True); self.b_nrm = ctx.buffer(reserve=n * 12, dynamic=True)
        self.b_col = ctx.buffer(np.tile(np.asarray(color, np.float32), (n, 1)).astype("f4").tobytes())
        self.b_bld = ctx.buffer(b"\x00" * (n * 4))
        self.b_rp = ctx.buffer(np.ascontiguousarray(lam.X0, np.float32).tobytes())
        self.b_idx = ctx.buffer(reserve=max(1, len(lam.F)) * 2 * 12, dynamic=True)
        self.vao = ctx.vertex_array(prog, [(self.b_pos, "3f", "pos"), (self.b_nrm, "3f", "nrm"), (self.b_col, "3f", "col"),
                                           (self.b_bld, "1f", "blood"), (self.b_rp, "3f", "rp_r")], self.b_idx, skip_errors=True)
        self._ver = -1; self._n_idx = 0; self.draws = 0

    def draw(self, lam):
        if lam is None:
            return
        if lam.ver != self._ver:
            from .vesicula import normales
            x = np.asarray(lam.x, np.float64)
            F = np.asarray(lam.caras(), np.int64)
            self.b_pos.write(np.ascontiguousarray(x, np.float32).tobytes())
            nrm = normales(x, lam.F) if len(lam.F) else np.zeros_like(x)
            self.b_nrm.write(np.ascontiguousarray(nrm, np.float32).tobytes())
            Fd = np.concatenate([F, F[:, ::-1]]) if len(F) else F          # dos caras
            self.b_idx.write(np.ascontiguousarray(Fd, np.int32).tobytes()); self._n_idx = int(Fd.size); self._ver = lam.ver
        if self._n_idx:
            self.vao.render(vertices=self._n_idx); self.draws += 1

    def release(self):
        for o in (self.vao, self.b_pos, self.b_nrm, self.b_col, self.b_bld, self.b_rp, self.b_idx):
            try:
                o.release()
            except Exception:
                pass


class VesiculaGL:
    """1.3.67 F5 (solo con vesicula.on): malla dinamica de la vesicula (642 vertices), VBO propios y UN draw call con el programa
    de malla (en el realista, material vesicula). Normales por vertice en el host (642 v: ~0,1 ms). Las caras de una arista
    perforada no se dibujan (agujero)."""

    def __init__(self, ctx, prog, ves, color, fina=False):
        self.ctx = ctx; n = ves.n; self.n = n; self.ncap = len(ves.F)
        # 1.3.77 (vesicula.malla_dibujo_fina, OFF): subdivision de Loop solo para dibujar; la fisica no cambia
        self.fina = None
        if fina:
            from .malla_fina import MallaFina
            self.fina = MallaFina(ves.F); n = self.fina.n; self.ncap = 4 * len(ves.F)
        self.b_pos = ctx.buffer(reserve=n * 12, dynamic=True); self.b_nrm = ctx.buffer(reserve=n * 12, dynamic=True)
        self.b_col = ctx.buffer(np.tile(np.asarray(color, np.float32), (n, 1)).astype("f4").tobytes())
        self.b_bld = ctx.buffer(b"\x00" * (n * 4)); self.b_idx = ctx.buffer(reserve=self.ncap * 12, dynamic=True)
        self.vao = ctx.vertex_array(prog, [(self.b_pos, "3f", "pos"), (self.b_nrm, "3f", "nrm"), (self.b_col, "3f", "col"),
                                           (self.b_bld, "1f", "blood")], self.b_idx, skip_errors=True)
        self._x = None; self._ver = -1; self._n_idx = 0; self.draws = 0

    def draw(self, ves):
        if ves is None or ves.n != self.n:
            return
        if self.fina is not None:              # 1.3.77: dibujo subdividido (solo con vesicula.malla_dibujo_fina)
            if ves.x is not self._x:
                from .vesicula import normales
                xf = self.fina.posiciones(ves.x)
                self.b_pos.write(np.ascontiguousarray(xf, np.float32).tobytes())
                self.b_nrm.write(normales(xf, self.fina.F4).astype(np.float32).tobytes()); self._x = ves.x
            if ves._vis_ver != self._ver or self._n_idx == 0:
                fon = None if ves.F_vis is ves.F else ves.fon
                F = np.ascontiguousarray(self.fina.caras(fon), np.int32); self.b_idx.write(F.tobytes()); self._n_idx = int(F.size); self._ver = ves._vis_ver
            if self._n_idx:
                self.vao.render(vertices=self._n_idx); self.draws += 1
            return
        if ves.x is not self._x:
            from .vesicula import normales
            self.b_pos.write(np.ascontiguousarray(ves.x, np.float32).tobytes())
            self.b_nrm.write(normales(ves.x.astype(np.float64), ves.F).astype(np.float32).tobytes()); self._x = ves.x
        if ves._vis_ver != self._ver or self._n_idx == 0:
            F = np.ascontiguousarray(ves.F_vis, np.int32); self.b_idx.write(F.tobytes()); self._n_idx = int(F.size); self._ver = ves._vis_ver
        if self._n_idx:
            self.vao.render(vertices=self._n_idx); self.draws += 1

    def release(self):
        for o in (self.vao, self.b_pos, self.b_nrm, self.b_col, self.b_bld, self.b_idx):
            try:
                o.release()
            except Exception:
                pass


class LapRenderer:
    def __init__(self, tissue, w, h, cfg, colors, ctx=None):
        import moderngl
        self.mgl = moderngl
        self.t, self.cfg, self.rc = tissue, cfg, cfg["render"]
        self._vp = getattr(tissue, "vasos_proc", None); self._vp_cache = {}     # 1.3.61 F2 (None con vaso_proc OFF)
        self._vp_col = {}
        self.w, self.h = w, h
        # 1.3.43: ctx externo = contexto de la ventana GLFW (salida GPU opcional); None = standalone propio (como siempre)
        self._owns_ctx = ctx is None
        self.ctx = create_context() if ctx is None else ctx
        self._cam_uploaded = False; self._screen_ready = False; self._screen_res = []
        ctx = self.ctx
        self.info = ctx.info.get("GL_RENDERER", "?")
        # opcion D, F0 (render_d.py): flags (todo off por defecto), tier de la GPU que DIBUJA y timers GL por pasada.
        # Con todo off: sin queries ni GLSL nuevos y la misma secuencia GL que v1.3.29 (imagen identica byte a byte).
        from .render_d import render_d_cfg, render_tier, GLTimers, any_on, resolve_effects, read_medido, clave_gl
        self.gl_vendor = ctx.info.get("GL_VENDOR", "?"); self.gl_version = ctx.info.get("GL_VERSION", "?")
        self.tier = render_tier(self.info, self.gl_vendor)
        self.rd, self.rd_avisos = render_d_cfg(cfg)
        self.rd_on = any_on(self.rd)
        self.preset = getattr(getattr(tissue, "scene", None), "preset", None) or "baja"
        self.rd_medido = None
        if self.rd_on:
            from .app3d import PRESET_CACHE
            self.rd_medido = read_medido(PRESET_CACHE, clave_gl(ctx.info))
        self.rd_act, self.rd_motivos = resolve_effects(self.rd, self.tier, self.preset, self.rd_medido)
        self.timers = GLTimers(ctx, self.rd["gl_timers"])
        self.last_timings = {}
        self.p_bg = ctx.program(vertex_shader=VS_BG, fragment_shader=FS_BG)
        from .sombra import sombra_cfg, inject
        self.sombra = sombra_cfg(cfg)          # sim3d_gpu.sombra; OFF = shader de 1.3.26 sin tocar (imagen identica)
        self._sombra_on = bool(self.sombra["activa"])
        # F1 (render_d.sangrado) y F2 (render_d.detalle): solo si el efecto queda activo se crean sus recursos y se
        # inyecta su GLSL (OFF = shaders de 1.3.29). Los recursos se crean ANTES del programa: si fallan, el efecto queda
        # off con aviso y el programa (y todos los VAO) se crean una sola vez con los shaders que correspondan.
        self.sangrado = None; self.detalle = None; self._det_gmax = None; self._bl_res = []; self._dn_res = []
        self.ao = None; self._ao_res = []
        self.smap = None; self._sm_res = []
        if self.rd_act.get("detalle") and not (float(getattr(tissue, "procedural", 1.0)) > 0.5 and hasattr(getattr(tissue, "scene", None), "X")):
            self.rd_act["detalle"] = False; self.rd_motivos["detalle"] = "sin grasa procedural en este procedimiento"
        if getattr(tissue, "fluido", None) is not None and hasattr(tissue, "height_cells"):   # 1.3.62 F3
            self.rd_act["sangrado"] = True; self.rd_motivos["sangrado"] = "sangrado_proc / succion (F3)"
        if self.rd_act.get("sangrado") and not (hasattr(tissue, "height_cells") and hasattr(tissue, "bleeds")):
            self.rd_act["sangrado"] = False; self.rd_motivos["sangrado"] = "sin heightmap/desgarros en este procedimiento"
        for e_, init_, rel_, que in (("detalle", self._init_detalle, self._release_detalle, "la textura 3D"),
                                     ("sangrado", self._init_sangrado, self._release_sangrado, "texturas/programa"),
                                     ("ao", self._init_ao, self._release_ao, "la textura 3D de AO"),
                                     ("sombra_mapa", self._init_smap, self._release_smap, "el FBO de profundidad")):
            if self.rd_act.get(e_):
                try:
                    init_(tissue, len(tissue.scene.X))
                except Exception as e:         # noqa  p.ej. sin texturas 3D/float: efecto off sin excepcion
                    rel_()
                    self.rd_act[e_] = False; self.rd_motivos[e_] = f"init fallo: {e!r}"[:160]
                    self.rd_avisos.append(f"render_d.{e_} desactivado: fallo al crear {que}")
        # 1.3.54: shader realista (render.shader_realista; Sim3D lo resuelve por procedimiento). OFF = sin inyeccion.
        self.realista = bool(self.rc.get("shader_realista", False)); self.real_on = self.realista
        from . import areolar as _AR
        self.areolar_on = False                # 1.3.77: se activa abajo solo si el shader realista esta compilado
        from .render_f6 import activos as _f6_activos           # 1.3.66 Bloque D F6 (todo off por defecto)
        self.f6_act, self.f6_motivos = _f6_activos(cfg, self.realista); self.f6 = None
        self._vs_mesh_src, fs = self._mesh_sources()
        self._fs_mesh_src = inject(fs) if self._sombra_on else fs
        if self.smap is not None and self._sombra_on and self.smap["modo"] == "mapa":
            from .sombra_mapa import quitar_oscuro_analitico
            self._fs_mesh_src = quitar_oscuro_analitico(self._fs_mesh_src)
        try:
            self.p_mesh = ctx.program(vertex_shader=self._vs_mesh_src, fragment_shader=self._fs_mesh_src)
        except Exception as e:                 # noqa  fallback: efectos off, aviso y shaders de 1.3.29
            if self._vs_mesh_src is VS_MESH:
                raise
            for e_, rel_ in (("sangrado", self._release_sangrado), ("detalle", self._release_detalle), ("ao", self._release_ao),
                             ("sombra_mapa", self._release_smap)):
                if self.rd_act.get(e_):
                    rel_(); self.rd_act[e_] = False; self.rd_motivos[e_] = f"shader fallo: {e!r}"[:160]
                    self.rd_avisos.append(f"render_d.{e_} desactivado: el shader no compila")
            if self.realista:
                self.realista = self.real_on = False; self.rd_avisos.append("shader_realista desactivado: el shader no compila")
            for e_ in ("pelicula_humeda", "sss_espesor", "tension_realista", "isquemia"):
                if self.f6_act.get(e_):
                    self.f6_act[e_] = False; self.f6_motivos[e_] = "shader fallo"
            self._vs_mesh_src = VS_MESH; self._fs_mesh_src = inject(FS_MESH) if self._sombra_on else FS_MESH
            self.p_mesh = ctx.program(vertex_shader=VS_MESH, fragment_shader=self._fs_mesh_src)
        self.areolar_on = bool(_AR.areolar_on(self.cfg) and self.realista)   # 1.3.77: necesita el shader realista (coordenadas de reposo)
        if _AR.areolar_on(self.cfg) and not self.realista:
            self.rd_avisos.append("render.areolar sin efecto: requiere render.shader_realista")
        self.sombra_last = None                # (n, A, B, P) del ultimo frame (tests y capturas)
        self.p_pts = ctx.program(vertex_shader=VS_PTS, fragment_shader=FS_PTS)
        self.p_post = ctx.program(vertex_shader=VS_POST, fragment_shader=self._fs_post())
        quad = self.b_quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32))
        self.vao_bg = ctx.vertex_array(self.p_bg, [(quad, "2f", "p")])
        self.vao_post = ctx.vertex_array(self.p_post, [(quad, "2f", "p")])
        self.cam_tex = ctx.texture((w, h), 3); self.cam_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.col_tex = ctx.texture((w, h), 4, dtype="f2"); self.col_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.dep_tex = ctx.depth_texture((w, h))
        self.fbo = ctx.framebuffer([self.col_tex], self.dep_tex)
        self.out_rb = ctx.renderbuffer((w, h), 3); self.out = ctx.framebuffer([self.out_rb])
        self._lectura_rapida = self.rd.get("lectura_rapida", "on") != "off" and _cv2_ok()
        if self._lectura_rapida:               # F0-d: buffer de lectura reutilizado (sin 2,7 MB nuevos por frame)
            self._rb_buf = bytearray(w * h * 4); self._rb_img = np.frombuffer(self._rb_buf, np.uint8).reshape(h, w, 4)
        # estructuras estaticas
        self.static = []; self.static_done = {}; self._static_bufs = []
        self._ayuda = _ayuda_didactica(cfg)
        for s in tissue.scene.structures:
            V, N, F = tube_mesh(s["pts"], s["radii"] if s.get("radii") is not None else s["radius"])
            c = np.array(colors.get(s["kind"], (0.8, 0.8, 0.8)), np.float32)
            if self._vp is not None:
                self._vp_col[s["name"]] = c
            vao, bufs = self._mesh_vao(V, N, np.tile(c, (len(V), 1)), np.zeros(len(V), np.float32), F)
            self.static.append(vao); self._static_bufs.extend(bufs)
            if s.get("ligate"):
                gray = np.array(colors.get("hecho", (0.45, 0.45, 0.45)), np.float32)
                vao, bufs = self._mesh_vao(V, N, np.tile(gray, (len(V), 1)), np.zeros(len(V), np.float32), F)
                self.static_done[s["name"]] = vao; self._static_bufs.extend(bufs)
        self.vesgl = None                      # 1.3.67 F5: vesicula deformable (solo con vesicula.on; sin ella ni un objeto GL)
        self.lamgl = None                      # 1.3.77 (solo con peritoneo.lamina_calot; sin ella ni un objeto GL)
        if getattr(tissue, "lamina", None) is not None:
            self.lamgl = LaminaGL(ctx, self.p_mesh, tissue.lamina)
        if getattr(tissue, "vesicula", None) is not None:
            _cv = (((cfg.get("contexto_cfg") or {}).get("vesicula_color_efectivo") or {}).get("media")) or colors.get("vesicula", (0.8, 0.8, 0.8))
            from .malla_fina import malla_fina_on
            self.vesgl = VesiculaGL(ctx, self.p_mesh, tissue.vesicula, _cv, fina=malla_fina_on(cfg))
            self._vmid_ves = None
        if self.smap is not None:              # F4: proyectores estaticos (solo posicion), una vez
            self._init_smap_estaticas(tissue)
        # 1.3.44: contexto anatomico (solo con --contexto on: el tejido trae la malla). Apagado: ni un objeto GL nuevo.
        self.ctxgl = None; self.tool_cols = None
        if getattr(tissue, "contexto", None) is not None and len(tissue.contexto.F):
            from .contexto_vis import ContextoGL
            self.ctxgl = ContextoGL(ctx, moderngl, tissue.contexto, cfg, tissue.scene.structures, self.preset)
        if cfg.get("contexto_activo"):         # aspecto realista: vastago negro, mordazas de acero (pinzas de 5 mm)
            self.tool_cols = ((0.05, 0.05, 0.06), (0.70, 0.71, 0.73))
        # tejido dinamico
        n = len(tissue.scene.X)
        self.fat_col = np.array(colors["grasa"], np.float32); self.node_col = np.array(colors["ganglio"], np.float32)
        nodew = np.zeros(n); cnt = np.zeros(n)
        np.add.at(nodew, tissue.scene.T.ravel(), np.repeat((tissue.scene.mat == 1).astype(float), 4))
        np.add.at(cnt, tissue.scene.T.ravel(), 1)
        nodew = np.clip(nodew / np.maximum(cnt, 1) * 1.6, 0, 1)[:, None]
        self.vcol = (self.fat_col * (1 - nodew) + self.node_col * nodew).astype(np.float32)
        if (tissue.scene.mat == 2).any() and "pared" in colors:     # capa superficial (pared rectal)
            lw = np.zeros(n); np.add.at(lw, tissue.scene.T.ravel(), np.repeat((tissue.scene.mat == 2).astype(float), 4))
            lw = np.clip(lw / np.maximum(cnt, 1) * 1.6, 0, 1)[:, None] * (1 - nodew)
            self.vcol = (self.vcol * (1 - lw) + np.array(colors["pared"], np.float32) * lw).astype(np.float32)
        if hasattr(tissue, "vertex_colors"):          # otros procedimientos (p.ej. anastomosis) aportan su color
            self.vcol = np.asarray(tissue.vertex_colors(), np.float32)
        self.proc_tex = float(getattr(tissue, "procedural", 1.0))
        self.b_pos = ctx.buffer(reserve=n * 12); self.b_nrm = ctx.buffer(reserve=n * 12)
        self.b_col = ctx.buffer(self.vcol.tobytes()); self.b_bld = ctx.buffer(reserve=n * 4)
        self.b_idx = None; self._topo = -1; self.vao_t = None
        self.b_rp_r = None
        if self.realista:                      # 1.3.54: posicion de reposo (relieve que no se desliza al deformar)
            from . import shader_realista as SR
            self.b_rp_r = ctx.buffer(np.ascontiguousarray(tissue.scene.X, np.float32).tobytes())
            self._smid = [SR.mat_estructura(s_) for s_ in tissue.scene.structures]
            self._tmid = SR.mat_tejido(tissue)
            nseg, sA, sB = SR.segmentos(tissue.scene.structures)
            _u(self.p_mesh, "nseg", int(nseg)); _u(self.p_mesh, "segA", sA); _u(self.p_mesh, "segB", sB)
            _u(self.p_mesh, "self_id", -1.0); _u(self.p_mesh, "mid", 0.0); _u(self.p_mesh, "use_rest", 0.0)
            self.colores_contexto = SR.uniforms_contexto(cfg)      # 1.3.60: {} sin contexto (col_ctx = 0)
            for k_, v_ in self.colores_contexto.items():
                _u(self.p_mesh, k_, v_)
        self.b_smoke = ctx.buffer(reserve=4 * 4 * cfg["smoke"]["max"])
        self.vao_smoke = ctx.vertex_array(self.p_pts, [(self.b_smoke, "3f 1f", "pos", "age")])
        if any(self.f6_act.values()):          # 1.3.66 F6: recursos solo con algun efecto activo
            from .render_f6 import F6Estado
            try:
                self.f6 = F6Estado(self, tissue, cfg, self.f6_act, self.f6_motivos)
            except Exception as e:             # noqa  (p.ej. el humo soft no compila): F6 off con aviso
                self.f6 = None; self.rd_avisos.append(f"render.f6 desactivado: {e!r}"[:160])
        self.tool_vaos = []
        self._init_extra()
        # oclusion de la pinza REAL (rama feat/oclusion-pinza): recursos perezosos, solo si alguna herramienta llega con
        # occ=True (pinza real seguida). Sin ellas: ni un objeto GL nuevo ni cambio de shaders (imagen identica a 1.3.35).
        from .oclusion import occ_cfg
        self.occ_cfg = occ_cfg(cfg.get("oclusion_pinza"))
        self.occ = None; self._occ_res = []; self.occ_last = {"oclusores": 0, "ocultas": 0}

    # ------------------------------------------------------------------ 1.3.34 (perf 1.1): mallas dinamicas
    # Instrumentos (vastago + mordazas) y extras (hilo, aguja) comparten UN juego de VBO y UN VAO reservados al crear
    # el renderer. Por frame: glBufferSubData (Buffer.write) de posiciones/normales; colores e indices solo si cambian;
    # orphan(tamano nuevo) solo si no caben (el VAO sigue valido: mismo objeto buffer). Antes (v1.3.33, instr_cache
    # off): 1 VAO + 5 buffers creados y liberados por malla y frame (~6 mallas con 2 pinzas, mas hilo/aguja).
    EXTRA_V0, EXTRA_I0 = 4096, 3 * 8192        # reserva inicial (vertices, indices): 2 pinzas = ~600 v / ~3,3k idx

    def _init_extra(self):
        ctx = self.ctx; cv, ci = self.EXTRA_V0, self.EXTRA_I0
        self.b_extra_pos = ctx.buffer(reserve=cv * 12, dynamic=True); self.b_extra_nrm = ctx.buffer(reserve=cv * 12, dynamic=True)
        self.b_extra_col = ctx.buffer(reserve=cv * 12, dynamic=True); self.b_extra_bld = ctx.buffer(b"\x00" * (cv * 4))
        self.b_extra_idx = ctx.buffer(reserve=ci * 4, dynamic=True)
        self.vao_extra = ctx.vertex_array(self.p_mesh, [(self.b_extra_pos, "3f", "pos"), (self.b_extra_nrm, "3f", "nrm"),
                                                        (self.b_extra_col, "3f", "col"), (self.b_extra_bld, "1f", "blood")],
                                          self.b_extra_idx, skip_errors=True)
        self.vao_extra_sm = None               # F4 (sombra_mapa): mismo pos/idx con el programa de profundidad
        self._extra_cap = (cv, ci); self._extra_ckey = self._extra_ikey = None
        self._extra_ranges = []; self._extra_key = None; self._extra_live = None; self.extra_grows = 0; self._frame_n = 0

    def _init_occ(self):
        """FBO del oclusor (alfa R8 + profundidad) a la resolucion de salida, programa y VBO/VAO crecientes."""
        from .oclusion import VS_OCC, FS_OCC, post_with_occlusion
        ctx, mgl = self.ctx, self.mgl
        self.occ_a = ctx.texture((self.w, self.h), 1); self.occ_a.filter = (mgl.LINEAR, mgl.LINEAR)
        self.occ_d = ctx.depth_texture((self.w, self.h))
        self.occ_d.compare_func = ""           # se lee como sampler2D (valor), no como comparacion
        self.occ_fbo = ctx.framebuffer([self.occ_a], self.occ_d)
        self.p_occ = ctx.program(vertex_shader=VS_OCC, fragment_shader=FS_OCC)
        self.p_post_occ = ctx.program(vertex_shader=VS_POST, fragment_shader=post_with_occlusion(self._fs_post(), aruco=bool(self.occ_cfg.get("excluir_aruco", False)), nucleo=bool(self.occ_cfg.get("nucleo_oscuro", False)), solo_mordaza=self._occ_solo_mordaza()))
        self.vao_post_occ = ctx.vertex_array(self.p_post_occ, [(self.b_quad, "2f", "p")])
        self._occ_cap = (0, 0); self.b_occ_pos = self.b_occ_nrm = self.b_occ_idx = self.vao_occ = None
        self._occ_res = [self.occ_a, self.occ_d, self.occ_fbo, self.p_occ, self.p_post_occ, self.vao_post_occ]
        if self.occ_cfg.get("nucleo_oscuro"):         # 1.3.71 (OFF: ni un objeto GL nuevo): mascara del nucleo estrecho (sin profundidad)
            self.occ_n = ctx.texture((self.w, self.h), 1); self.occ_n.filter = (mgl.LINEAR, mgl.LINEAR)
            self.occ_n_fbo = ctx.framebuffer([self.occ_n])
            self._occ_res += [self.occ_n, self.occ_n_fbo]
            if self._occ_solo_mordaza():                # 1.3.72 (OFF: ni un programa nuevo): mascara con valor (mordazas 1.0 / vastago 0.5)
                from .oclusion import FS_OCC_VAL
                self.p_occ_v = ctx.program(vertex_shader=VS_OCC, fragment_shader=FS_OCC_VAL)
                self._occ_res += [self.p_occ_v]
        self.occ = True

    def _occ_mask_draw(self, specs, prog):
        """Dibuja capsulas (tubes_fast) en el FBO activo sin profundidad: mascara del nucleo (1.3.71; con valor desde 1.3.72)."""
        ctx, mgl = self.ctx, self.mgl
        mn = tubes_fast(specs)
        Vn = np.concatenate([m[0] for m in mn]); Nn = np.concatenate([m[1] for m in mn])
        bn = np.cumsum([0] + [len(m[0]) for m in mn[:-1]])
        Fn = np.concatenate([np.asarray(m[2], np.int32).ravel() + np.int32(b) for m, b in zip(mn, bn)])
        bp = ctx.buffer(np.ascontiguousarray(Vn, np.float32).tobytes()); bnr = ctx.buffer(np.ascontiguousarray(Nn, np.float32).tobytes())
        bi = ctx.buffer(np.ascontiguousarray(Fn, np.int32).tobytes())
        va = ctx.vertex_array(prog, [(bp, "3f", "pos"), (bnr, "3f", "nrm")], bi, skip_errors=True)
        ctx.disable(mgl.DEPTH_TEST)
        if prog is self.p_occ:
            _u(self.p_occ, "borde", 0.0)
        va.render(vertices=len(Fn))
        ctx.enable(mgl.DEPTH_TEST)
        for o_ in (va, bp, bnr, bi):
            o_.release()

    def _occ_solo_mordaza(self):
        """1.3.72: nucleo_solo_mordaza solo tiene efecto con nucleo_oscuro."""
        oc = self.__dict__.get("occ_cfg") or {}
        return bool(oc.get("nucleo_oscuro", False) and oc.get("nucleo_solo_mordaza", False))

    def _aruco_quads(self, PV):
        """1.3.69: (n,4,2) cuadros ArUco en coordenadas suv (ver oclusion.aruco_quads_suv); vacio si el tejido no tiene hoja."""
        from .oclusion import aruco_quads_suv
        try:
            return aruco_quads_suv(self.t.cfg, PV, float(self.occ_cfg.get("aruco_dilat_mm", 1.5)))
        except (KeyError, TypeError, AttributeError):
            return np.zeros((0, 4, 2))

    def _occ_region(self):
        """1.3.69: (xmin, xmax, ymin, ymax) en m del tejido (y del contexto si lo hay) + vastago_margen_mm: el vastago real solo se muestra ahi."""
        r = self.__dict__.get("_occ_reg")
        if r is None:
            X = np.asarray(self.t.scene.X, float)
            lo, hi = X[:, :2].min(0), X[:, :2].max(0)
            cx = getattr(self.t, "contexto", None)
            if self.occ_cfg.get("region_sin_contexto"):
                cx = None                      # 1.3.71 (OFF): solo el campo de diseccion (la caja del contexto es mayor que la hoja)
            b = cx.bbox() if cx is not None and hasattr(cx, "bbox") else None
            if b is not None:
                lo = np.minimum(lo, b[0][:2]); hi = np.maximum(hi, b[1][:2])
            m = float(self.occ_cfg.get("vastago_margen_mm", 10.0)) / 1000.0
            r = self._occ_reg = (float(lo[0] - m), float(hi[0] + m), float(lo[1] - m), float(hi[1] + m))
        return r

    def _occ_pass(self, tools, mvp, eye):
        """Dibuja los oclusores de las pinzas reales en occ_fbo. Devuelve True si hay algo que mezclar en el post."""
        from .oclusion import occluder_specs
        specs = occluder_specs(tools, self.occ_cfg, self._occ_region() if self.occ_cfg.get("excluir_aruco") else None)
        if not specs:
            return False
        if self.occ is None:
            self._init_occ()
        ctx, mgl = self.ctx, self.mgl
        meshes = tubes_fast(specs)
        V = np.concatenate([m[0] for m in meshes]); N = np.concatenate([m[1] for m in meshes])
        base = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
        F = np.concatenate([np.asarray(m[2], np.int32).ravel() + np.int32(b) for m, b in zip(meshes, base)])
        if len(V) > self._occ_cap[0] or len(F) > self._occ_cap[1]:
            for b_ in (self.vao_occ, self.b_occ_pos, self.b_occ_nrm, self.b_occ_idx):
                if b_ is not None:
                    b_.release()
            cv, ci = int(len(V) * 1.5) + 64, int(len(F) * 1.5) + 192
            self.b_occ_pos = ctx.buffer(reserve=cv * 12, dynamic=True); self.b_occ_nrm = ctx.buffer(reserve=cv * 12, dynamic=True)
            self.b_occ_idx = ctx.buffer(reserve=ci * 4, dynamic=True)
            self.vao_occ = ctx.vertex_array(self.p_occ, [(self.b_occ_pos, "3f", "pos"), (self.b_occ_nrm, "3f", "nrm")],
                                            self.b_occ_idx, skip_errors=True)
            self._occ_cap = (cv, ci)
        self.b_occ_pos.write(np.ascontiguousarray(V, np.float32).tobytes())
        self.b_occ_nrm.write(np.ascontiguousarray(N, np.float32).tobytes())
        self.b_occ_idx.write(np.ascontiguousarray(F, np.int32).tobytes())
        self.occ_fbo.use(); ctx.viewport = (0, 0, self.w, self.h)
        ctx.clear(0, 0, 0, 0, depth=1.0)
        ctx.enable(mgl.DEPTH_TEST); ctx.disable(mgl.BLEND); ctx.depth_func = "<"
        _u(self.p_occ, "mvp", mvp); _u(self.p_occ, "eye", eye); _u(self.p_occ, "borde", float(self.occ_cfg["borde"]))
        self.vao_occ.render(vertices=len(F))
        if self.occ_cfg.get("nucleo_oscuro"):          # 1.3.71: nucleo estrecho -> occ_n (borde 0 = 1 dentro), sin prueba de profundidad
            from .oclusion import nucleo_specs
            ns = nucleo_specs(tools, self.occ_cfg, self._occ_region() if self.occ_cfg.get("excluir_aruco") else None)
            self.occ_n_fbo.use(); ctx.clear(0, 0, 0, 0)
            if self._occ_solo_mordaza():                # 1.3.72: primero el vastago (0.5, regla normal) y encima las mordazas (1.0, nucleo)
                from .oclusion import nucleo_vastago_specs
                vsp = nucleo_vastago_specs(tools, self.occ_cfg, self._occ_region() if self.occ_cfg.get("excluir_aruco") else None)
                _u(self.p_occ_v, "mvp", mvp)
                for sp_, val_ in ((vsp, 0.5), (ns, 1.0)):
                    if sp_:
                        _u(self.p_occ_v, "val", val_); self._occ_mask_draw(sp_, self.p_occ_v)
            elif ns:
                self._occ_mask_draw(ns, self.p_occ)
            self.occ_fbo.use()
        return True

    def _release_occ(self):
        for o in self._occ_res + [self.__dict__.get(k) for k in ("vao_occ", "b_occ_pos", "b_occ_nrm", "b_occ_idx")]:
            if o is not None:
                try:
                    o.release()
                except Exception:  # noqa
                    pass
        self._occ_res = []; self.occ = None; self.vao_occ = self.b_occ_pos = self.b_occ_nrm = self.b_occ_idx = None

    def _extra_upload(self, meshes):
        """Sube todas las mallas dinamicas (lista de (V, N, C, F)) concatenadas; devuelve [(primer_indice, n_indices)].
        Mismos vertices, colores e indices (desplazados a su base) que las mallas sueltas: la rasterizacion no cambia."""
        meshes = list(meshes)
        key = (self._frame_n, tuple(id(m[0]) for m in meshes))
        if key == self._extra_key and meshes:  # mismas mallas ya subidas en ESTE frame (F4: sombra y luego color)
            return self._extra_ranges
        self._extra_live = meshes              # mantiene vivos los arrays: sus id() no se reutilizan en el frame
        ranges, nv, ni = [], 0, 0
        for V_, _, _, F_ in meshes:
            n_ = int(np.size(F_)); ranges.append((ni, n_)); nv += len(V_); ni += n_
        self._extra_ranges = ranges; self._extra_key = key
        if not meshes or ni == 0:
            return ranges
        V = np.concatenate([m[0] for m in meshes]).astype(np.float32, copy=False)
        N = np.concatenate([m[1] for m in meshes]).astype(np.float32, copy=False)
        C = np.concatenate([m[2] for m in meshes]).astype(np.float32, copy=False)
        base = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
        F = np.concatenate([np.asarray(m[3], np.int32).ravel() + np.int32(b) for m, b in zip(meshes, base)])
        cv, ci = self._extra_cap
        if nv > cv or ni > ci:                 # crece (raro: hilo largo): orphan con tamano nuevo, sin rehacer el VAO
            cv, ci = max(cv, int(nv * 1.25) + 8), max(ci, int(ni * 1.25) + 24)
            for b_, sz in ((self.b_extra_pos, cv * 12), (self.b_extra_nrm, cv * 12), (self.b_extra_col, cv * 12),
                           (self.b_extra_idx, ci * 4)):
                b_.orphan(sz)
            self.b_extra_bld.orphan(cv * 4); self.b_extra_bld.write(b"\x00" * (cv * 4))
            self._extra_cap = (cv, ci); self._extra_ckey = self._extra_ikey = None; self.extra_grows += 1
        self.b_extra_pos.write(np.ascontiguousarray(V).tobytes()); self.b_extra_nrm.write(np.ascontiguousarray(N).tobytes())
        cb = np.ascontiguousarray(C).tobytes()
        if cb != self._extra_ckey:
            self.b_extra_col.write(cb); self._extra_ckey = cb
        ib = np.ascontiguousarray(F, np.int32).tobytes()
        if ib != self._extra_ikey:
            self.b_extra_idx.write(ib); self._extra_ikey = ib
        return ranges

    def _extra_draw(self, first, count, front, vao=None):
        """Dibuja el rango [first, first+count) de indices del VAO reservado (mismo estado GL que el camino de 1.3.33)."""
        if count <= 0:
            return
        vao = vao or self.vao_extra
        if front:
            # 1.3.22: el instrumento virtual se dibuja DELANTE del tejido (antes quedaba oculto si la punta caia en la
            # superficie o bajo ella y la pinza "iba por detras"). Pasada 1 sin prueba de profundidad (siempre pasa y
            # escribe su profundidad), pasada 2 normal: el instrumento se ocluye a si mismo bien y su profundidad
            # sigue siendo la real para la profundidad de campo del postproceso.
            ctx = self.ctx
            ctx.depth_func = "1"; vao.render(vertices=count, first=first)
            ctx.depth_func = "<="; vao.render(vertices=count, first=first)
            ctx.depth_func = "<"
        else:
            vao.render(vertices=count, first=first)

    def _mesh_sources(self):
        """(VS, FS sin sombra) con los efectos que siguen activos. Sin efectos = las constantes de 1.3.29 (mismo objeto)."""
        vs, fs = VS_MESH, FS_MESH
        if getattr(self, "realista", False):  # 1.3.54: primero (solo inserta; las anclas de los demas siguen unicas)
            from . import shader_realista as SR
            vs = SR.inject_vs(vs); fs = SR.inject_fs(fs)
            fs = SR.perfil_174_visual(fs, self.cfg)   # 1.3.74 (Anat P1-7, P2-3): solo con perfil_174; si no, el mismo texto
            from . import areolar as AR
            fs = AR.inject_fs(fs, self.cfg)    # 1.3.77 (render.areolar, OFF): solo inserta si esta encendido; si no, el mismo texto
            if getattr(self, "_vp", None) is not None:
                fs = SR.inject_vaso(fs)        # 1.3.61 F2: segS (solo con vaso_proc.on)
            fa = getattr(self, "f6_act", {}) or {}
            if any(fa.get(e_) for e_ in ("pelicula_humeda", "sss_espesor", "tension_realista", "isquemia")):
                from . import render_f6 as RF  # 1.3.66 F6: solo inserta (anclas de los demas intactas)
                if RF.usa_atributo(fa):
                    vs = RF.inject_vs(vs)
                fs = RF.inject_fs(fs, fa, RF.f6_cfg(self.cfg))
        if self.detalle is not None:
            from . import detalle_normal as DN
            vs = DN.inject_vs(vs); fs = DN.inject_fs(fs, self._det_gmax)
        if self.sangrado is not None:
            from . import sangre_vis as SV
            vs = SV.inject_vs(vs)
            fs = SV.inject_fs_proc(fs) if self.sangrado.proc is not None else SV.inject_fs(fs)
        if self.ao is not None:
            from . import ao_vol as AV
            fs = AV.inject_fs(fs)
            if getattr(self, "realista", False):
                from .shader_realista import con_ao
                fs = con_ao(fs)
        if self.smap is not None:
            from . import sombra_mapa as SM
            fs = SM.inject_fs(fs)
        return vs, fs

    def _fs_post(self):
        """1.3.54: FS_POST con el tone-mapping ACES/vineta del shader realista (uniform real_on) o el de siempre."""
        if getattr(self, "realista", False):
            from .shader_realista import inject_post
            return inject_post(FS_POST)
        return FS_POST

    def set_realista(self, on):
        """1.3.54 (tecla w): alterna el aspecto realista en vivo sin recompilar. Solo si se compilo con el."""
        if not self.realista:
            return False
        self.real_on = bool(on)
        return self.real_on

    def _init_detalle(self, tissue, n=None):
        """F2: texturas 3D (RGBA8 64^3 con mipmaps + R16F capilares) y buffer rp = scene.X. UNA vez (nada por frame)."""
        from . import detalle_normal as DN
        ctx, mgl = self.ctx, self.mgl
        rgba, self._det_gmax, cap = DN.campo_cacheado()
        n = rgba.shape[0]
        self.det_tex = ctx.texture3d((n, n, n), 4, np.ascontiguousarray(rgba).tobytes())
        self.det_tex.repeat_x = self.det_tex.repeat_y = self.det_tex.repeat_z = True
        self.det_tex.build_mipmaps(); self.det_tex.filter = (mgl.LINEAR_MIPMAP_LINEAR, mgl.LINEAR)
        self.det_cap = ctx.texture3d((n, n, n), 1, np.ascontiguousarray(cap).tobytes(), dtype="f2")
        self.det_cap.repeat_x = self.det_cap.repeat_y = self.det_cap.repeat_z = True
        self.det_cap.filter = (mgl.LINEAR, mgl.LINEAR)
        self.b_rp = ctx.buffer(np.ascontiguousarray(tissue.scene.X, np.float32).tobytes())
        self._dn_res = [self.det_tex, self.det_cap, self.b_rp]
        self.detalle = {"textura": n, "gmax": round(float(self._det_gmax), 4), "mb": round((rgba.nbytes * 8 / 7 + cap.nbytes) / 2**20, 2)}

    def _init_ao(self, tissue, n=None):
        """F3a: hornea el volumen de AO de las estructuras (numpy, una vez) y crea su textura 3D R8. Sin estructuras
        (anastomosis) no hay volumen: solo capsulas de instrumentos."""
        import time
        from . import ao_vol as AV
        t0 = time.perf_counter(); hv = AV.hornear(tissue); ms = (time.perf_counter() - t0) * 1e3
        self.ao_tex = None; self._ao_box = None
        if hv is not None:
            vol, vmin, vsize = hv; nz, ny, nx = vol.shape
            self.ao_tex = self.ctx.texture3d((nx, ny, nz), 1, np.ascontiguousarray(vol).tobytes())
            self.ao_tex.repeat_x = self.ao_tex.repeat_y = self.ao_tex.repeat_z = False
            self.ao_tex.filter = (self.mgl.LINEAR, self.mgl.LINEAR)
            self._ao_res = [self.ao_tex]; self._ao_box = (tuple(map(float, vmin)), tuple(map(float, vsize)))
        self.ao = {"volumen": None if hv is None else list(hv[0].shape[::-1]), "horneado_ms": round(ms, 1),
                   "intensidad": AV.AO["intensidad"], "capsulas_max": AV.AO["max_capsulas"]}

    def _init_smap(self, tissue, n=None):
        """F4: FBO de profundidad (sampler2DShadow) + programa de profundidad. Caja de luz fija (escena en reposo)."""
        from . import sombra_mapa as SM
        ctx = self.ctx
        res = SM.resolucion(self.preset)
        caja = SM.caja_luz(tissue)
        self.sm_tex = ctx.depth_texture((res, res)); self._sm_res = [self.sm_tex]
        self.sm_tex.compare_func = "<="; self.sm_tex.filter = (self.mgl.LINEAR, self.mgl.LINEAR)
        self.sm_tex.repeat_x = self.sm_tex.repeat_y = False
        self.sm_fbo = ctx.framebuffer(depth_attachment=self.sm_tex); self._sm_res.append(self.sm_fbo)
        self.p_sm = ctx.program(vertex_shader=SM.VS_SM, fragment_shader=SM.FS_SM); self._sm_res.append(self.p_sm)
        self._sm_vp = SM.light_vp(caja); self._sm_caja = caja; self._sm_offset = tuple(map(float, SM.SOMBRA_MAPA["offset"]))
        texel = max(caja[2], caja[3]) / res
        self._sm_u = {"smK": float(SM.SOMBRA_MAPA["k"]), "smOff": float(SM.SOMBRA_MAPA["bias_normal_texel"] * texel),
                      "smBias": float(SM.SOMBRA_MAPA["bias_z"]), "smTexel": 1.0 / res,
                      "smTaps": 4 if self.preset in ("alta", "ultra") else 1}
        self.vao_ts = None; self._topo_s = None; self._sm_static = []
        self.smap = {"resolucion": res, "modo": self.rd.get("sombra_mapa_modo", "mapa"), "k": SM.SOMBRA_MAPA["k"],
                     "contraste_objetivo": SM.SOMBRA_MAPA["contraste_objetivo"], "rango_mishra": list(SM.SOMBRA_MAPA["rango_mishra"]),
                     "caja_m": [round(float(v), 4) for v in caja], "taps": 1 + (4 if self._sm_u["smTaps"] > 1 else 0)}

    def _init_smap_estaticas(self, tissue):
        for s in tissue.scene.structures:
            V, _, F = tube_mesh(s["pts"], s["radii"] if s.get("radii") is not None else s["radius"])
            bp = self.ctx.buffer(V.astype(np.float32).tobytes()); bi = self.ctx.buffer(F.astype(np.int32).tobytes())
            self._sm_static.append(self.ctx.vertex_array(self.p_sm, [(bp, "3f", "pos")], bi))
            self._sm_res.extend([bp, bi, self._sm_static[-1]])

    def _release_smap(self):
        if getattr(self, "vao_extra_sm", None) is not None:    # 1.3.34: VAO de profundidad sobre los VBO reservados
            try:
                self.vao_extra_sm.release()
            except Exception:
                pass
            self.vao_extra_sm = None
        for r in ([getattr(self, "vao_ts", None)] if getattr(self, "vao_ts", None) is not None else []) + getattr(self, "_sm_res", [])[::-1]:
            try:
                r.release()
            except Exception:  # noqa
                pass
        self._sm_res = []; self.smap = None; self.vao_ts = None

    def _pase_sombra(self, F, tool_meshes, extra):
        """F4: profundidad desde la luz cenital. Proyectores: estaticas, tejido (b_pos ya subido), instrumentos, extras."""
        ctx = self.ctx; ps = self.p_sm
        if self._topo_s != self._topo:         # el VAO del tejido para la luz se rehace solo con la topologia
            if self.vao_ts is not None:
                self.vao_ts.release()
            self.vao_ts = ctx.vertex_array(ps, [(self.b_pos, "3f", "pos")], self.b_idx); self._topo_s = self._topo
        self.sm_fbo.use(); r = self.smap["resolucion"]; ctx.viewport = (0, 0, r, r)
        self.sm_fbo.clear(depth=1.0)
        ctx.enable(self.mgl.DEPTH_TEST); ctx.disable(self.mgl.BLEND); ctx.depth_func = "<"
        ctx.polygon_offset = self._sm_offset
        _u(ps, "lvp", self._sm_vp.astype("f4").T.copy())
        for vao in self._sm_static:
            vao.render()
        if len(F):
            self.vao_ts.render()
        meshes = list(tool_meshes) + list(extra)
        rg = self._extra_upload(meshes)        # 1.3.34: mismas mallas que la pasada de color (se suben una vez)
        n_ = sum(c for _, c in rg)
        if n_:                                 # solo profundidad con '<': el orden no cambia el mapa -> UN draw
            if self.vao_extra_sm is None:
                self.vao_extra_sm = ctx.vertex_array(ps, [(self.b_extra_pos, "3f", "pos")], self.b_extra_idx)
            self.vao_extra_sm.render(vertices=n_, first=0)
        ctx.polygon_offset = (0.0, 0.0)

    def _subir_tejido(self, x, F, now):
        """Topologia (VAO), posiciones, normales y sangre por vertice del tejido (mismo codigo y orden GL que 1.3.29)."""
        ctx, t, pm, tm = self.ctx, self.t, self.p_mesh, self.timers
        if self._topo != t.topo:
            if self.vao_t is not None:
                self.vao_t.release()
            if self.b_idx is not None:
                self.b_idx.release()
            self.b_idx = ctx.buffer(F.astype(np.int32).tobytes() if len(F) else b"\x00" * 12)
            attrs = [(self.b_pos, "3f", "pos"), (self.b_nrm, "3f", "nrm"), (self.b_col, "3f", "col"), (self.b_bld, "1f", "blood")]
            if self.sangrado is not None:      # F1: uv de reposo + peso de cara hacia arriba (cambia solo con la topologia)
                from .sangre_vis import ruv_reposo
                self.b_ruv.write(ruv_reposo(t.scene.X, F, t.cfg["field_m"]).tobytes())
                attrs.append((self.b_ruv, "3f", "ruv"))
            if self.detalle is not None:       # F2: posicion de reposo (indices de vertice estables con la topologia)
                attrs.append((self.b_rp, "3f", "rp"))
            if self.b_rp_r is not None:        # 1.3.54: reposo para el relieve del shader realista
                attrs.append((self.b_rp_r, "3f", "rp_r"))
            if self.f6 is not None and self.f6.b_f6 is not None:     # 1.3.66 F6: (blanqueo, finura) por vertice
                attrs.append((self.f6.b_f6, "2f", "f6a"))
            self.vao_t = ctx.vertex_array(pm, attrs, self.b_idx, skip_errors=True)
            self._topo = t.topo
        with tm.cpu("cpu_normales"):
            self.b_pos.write(x.tobytes()); self.b_nrm.write(self._normales(x, F).tobytes())
        with tm.cpu("cpu_sangre"):
            self.b_bld.write(t.bleed_weights(x, now).astype(np.float32).tobytes())
        self._tension_vcol(t)
        if self.f6 is not None:
            self.f6.atributo(t, len(x))

    def _tension_vcol(self, t):
        """1.3.51: mapa de tension (neutro -> ambar -> rojo) desde tissue.last_stretch (solver.stretch por tet) sobre
        vcol. Solo sube b_col cuando cambia algo visible (y una vez para volver al color base). render.mapa_tension."""
        gp = getattr(t, "grapado", None)               # 1.3.64 F4: blanqueo del tejido comprimido (solo con grapado.on)
        if gp is not None and len(gp.blanqueo) == len(self.vcol):
            return self._grapado_vcol(t, gp)
        if not getattr(self, "tension_on", True):
            return
        if (getattr(self, "f6_act", None) or {}).get("tension_realista"):
            return                             # 1.3.66 F6: blanqueo en el shader, sin ambar/rojo didactico
        st = getattr(t, "last_stretch", None)
        if st is None or getattr(t, "scene", None) is None:
            return
        tmap = self.__dict__.get("_tmap")
        if tmap is None:
            from .tension_map import TensionMap
            tc = (getattr(t, "cfg", None) or {}).get("tear") or {}
            if len(self.vcol) != len(t.scene.X) or len(st) != len(t.scene.T):
                self.tension_on = False
                return
            tmap = self._tmap = TensionMap(self.vcol, t.scene.T, float(tc.get("warn_stretch", 1.6)), float(tc.get("stretch", 2.0)))
        col = tmap.colors(st)
        if col is not None:
            self.b_col.write(np.ascontiguousarray(col, np.float32).tobytes())

    def _grapado_vcol(self, t, gp):
        """1.3.64 F4: mapa de tension (si esta activo) + palidez proporcional a 1 - g/g0 en la banda de la engrapadora."""
        from .tension_map import tension_vcol, vertex_stretch
        from .grapado_proc import blanquear
        st = getattr(t, "last_stretch", None); tc = (getattr(t, "cfg", None) or {}).get("tear") or {}
        warn, lim = float(tc.get("warn_stretch", 1.6)), float(tc.get("stretch", 2.0)); vs = None
        if getattr(self, "tension_on", True) and st is not None and len(st) == len(t.scene.T)                 and not (getattr(self, "f6_act", None) or {}).get("tension_realista"):
            vs = vertex_stretch(st, t.scene.T, len(self.vcol))
        hot = None if vs is None else vs > 0.5 * (1.0 + warn)
        kt = None if hot is None or not hot.any() else (int(hot.sum()), int(round(float(vs[hot].sum()) / 0.02)))
        key = (gp.vis_version, kt)
        if key == self.__dict__.get("_gp_key"):
            return
        self._gp_key = key
        col = np.asarray(self.vcol, np.float32).reshape(-1, 3)
        if kt is not None:
            col = tension_vcol(col, vs, warn, lim)
        self.b_col.write(np.ascontiguousarray(blanquear(col, gp.blanqueo), np.float32).tobytes())

    def _normales(self, x, F):
        """1.2 (fisica_perf.normales_kernel): normales del tejido en el kernel Taichi del solver si el tejido las
        expone (Tissue3D y Anastomosis3D: positions() == solver.x); si no, o si el kernel falla, CPU de v1.3.33."""
        nk = self.__dict__.get("_nk")
        if nk is None:
            from .fisica_perf import fp_on
            sv = getattr(self.t, "solver", None)
            nk = self._nk = bool(fp_on(getattr(self.t, "cfg", None), "normales_kernel") and hasattr(sv, "vertex_normals"))
        if nk and len(F):
            try:
                return self.t.solver.vertex_normals(F)
            except Exception as e:  # noqa: nunca romper el render por esta optimizacion
                print("[aviso] normales_kernel desactivado (se usa CPU):", repr(e)); self._nk = False
        return vertex_normals(x, F)

    def _release_ao(self):
        for r in getattr(self, "_ao_res", []):
            try:
                r.release()
            except Exception:  # noqa
                pass
        self._ao_res = []; self.ao = None

    def _release_detalle(self):
        for r in getattr(self, "_dn_res", []):
            try:
                r.release()
            except Exception:  # noqa
                pass
        self._dn_res = []; self.detalle = None

    def _init_sangrado(self, tissue, n):
        """F1: estado numpy + texturas (mancha N^2 RGB32F, charco 72^2 RG32F), buffer ruv y programa de gotas.
        Todo se crea UNA vez aqui (nada por frame)."""
        from . import sangre_vis as SV
        ctx, mgl = self.ctx, self.mgl
        n_tex, dmax = SV.resolucion(self.tier, self.preset)
        fl = getattr(tissue, "fluido", None)                  # 1.3.62 F3: charco/gotas fisicos (RGBA: sangre, nivel, agua)
        self.sangrado = SV.SangradoVis(tissue, n_tex, dmax, proc=fl)
        self.bl_st = ctx.texture((n_tex, n_tex), 3, dtype="f4"); self.bl_st.filter = (mgl.LINEAR, mgl.LINEAR)
        self.bl_st.repeat_x = self.bl_st.repeat_y = False
        self.bl_st.write(np.zeros((n_tex, n_tex, 3), np.float32).tobytes())
        nc = 4 if fl is not None else 2
        self.bl_pool = ctx.texture((72, 72), nc, dtype="f4"); self.bl_pool.filter = (mgl.LINEAR, mgl.LINEAR)
        self.bl_pool.repeat_x = self.bl_pool.repeat_y = False
        self.bl_pool.write(np.zeros((72, 72, nc), np.float32).tobytes())
        self.b_ruv = ctx.buffer(reserve=n * 12)
        self.p_drops = ctx.program(vertex_shader=VS_PTS, fragment_shader=SV.fs_gotas(FS_PTS))
        self.b_drops = ctx.buffer(reserve=4 * 4 * dmax)
        self.vao_drops = ctx.vertex_array(self.p_drops, [(self.b_drops, "3f 1f", "pos", "age")])
        self._bl_res = [self.bl_st, self.bl_pool, self.b_ruv, self.vao_drops, self.b_drops, self.p_drops]
        self.vao_agua = None
        if fl is not None:                     # 1.3.62 F3: gotas esfericas sombreadas; agua clara y translucida
            self.p_drops.release(); self.vao_drops.release()
            self.p_drops = ctx.program(vertex_shader=SV.VS_GOTA, fragment_shader=SV.FS_GOTA)
            self.p_drops["dcol"].value = SV.C_GOTA_SANGRE; self.p_drops["dalpha"].value = 0.95
            self.vao_drops = ctx.vertex_array(self.p_drops, [(self.b_drops, "3f 1f", "pos", "age")])
            self._bl_res[3] = self.vao_drops; self._bl_res[5] = self.p_drops
            self.p_agua = ctx.program(vertex_shader=SV.VS_GOTA, fragment_shader=SV.FS_GOTA)
            self.p_agua["dcol"].value = SV.GOTA_AGUA; self.p_agua["dalpha"].value = 0.22
            self.b_agua = ctx.buffer(reserve=4 * 4 * fl.agua.cap)
            self.vao_agua = ctx.vertex_array(self.p_agua, [(self.b_agua, "3f 1f", "pos", "age")])
            self._bl_res += [self.vao_agua, self.b_agua, self.p_agua]

    def _release_sangrado(self):
        for r in getattr(self, "_bl_res", []):
            try:
                r.release()
            except Exception:  # noqa
                pass
        self._bl_res = []; self.sangrado = None

    def _sangrado_frame(self, x, now):
        """Actualiza el estado numpy y sube solo lo que cambio (rectangulo sucio de la mancha, charco 72^2)."""
        sv = self.sangrado
        trel = sv.actualizar(x, now)
        d = sv.mancha.tomar_sucio()
        if d is not None:
            x0, y0, w_, h_, data = d
            self.bl_st.write(data, viewport=(x0, y0, w_, h_))
        if sv.charco_cambio:
            tex = sv.charco.textura4() if sv.proc is not None else sv.charco.textura()
            self.bl_pool.write(tex.tobytes()); sv.charco_cambio = False
        return trel

    def _vaso_vaos(self, i_):
        """1.3.61 F2: VAOs del vaso vivo i_. 1.3.63 (Phys): la malla se reconstruye solo si cambia la TOPOLOGIA (trozos
        entre cortes, n.o de clips); si no, mapa vertice -> nodo fijo y los VBO (pos, nrm, col) se actualizan en su sitio.
        (Anat) clips del rol clip: V gris metalica de ~9 mm que cruza el vaso. -> [(vao, es_clip)]"""
        pz = self._vp.piezas(i_) or []
        cl = self._vp.clips_de(i_) if hasattr(self._vp, "clips_de") else []
        key = b"".join(np.ascontiguousarray(q, np.float32).tobytes() for p_ in pz for q in p_) + b"".join(
            np.ascontiguousarray(q, np.float32).tobytes() for c_ in cl for q in c_)
        topo = (tuple(len(p_[0]) for p_ in pz), len(cl))
        old = self._vp_cache.get(i_)
        if old is not None and old["key"] == key:
            return old["vaos"]
        kc = self._vp_col.get(self.t.scene.structures[i_]["name"], np.array((0.8, 0.8, 0.8), np.float32))
        mallas = []
        for P_, R_, C_, W_ in pz:
            V, N, F = tube_mesh(P_, R_)
            mallas.append((V, N, F, P_, C_, W_))
        clm = [clip_mesh(p_, d_, r_) for p_, d_, r_ in cl]
        if old is not None and old["topo"] == topo and all(len(m_[0]) == n_ for m_, n_ in zip(mallas, old["nv"])):
            for (V, N, F, P_, C_, W_), nn_, bf in zip(mallas, old["nn"], old["bufs_t"]):
                col = (kc[None, :] * (1.0 - W_[nn_, None]) + C_[nn_] * W_[nn_, None]).astype(np.float32)
                bf[0].write(V.astype(np.float32).tobytes()); bf[1].write(N.astype(np.float32).tobytes()); bf[2].write(col.tobytes())
            for (V, N, F), bf in zip(clm, old["bufs_c"]):
                bf[0].write(V.astype(np.float32).tobytes()); bf[1].write(N.astype(np.float32).tobytes())
            old["key"] = key
            return old["vaos"]
        if old is not None:
            for b_ in old["todos"]:
                b_.release()
            for v_, _ in old["vaos"]:
                v_.release()
        vaos, todos, nns, nvs, bt, bc = [], [], [], [], [], []
        for V, N, F, P_, C_, W_ in mallas:
            nn_ = np.argmin(np.linalg.norm(V[:, None, :] - P_[None, :, :].astype(np.float32), axis=2), axis=1)
            col = (kc[None, :] * (1.0 - W_[nn_, None]) + C_[nn_] * W_[nn_, None]).astype(np.float32)   # color del tipo -> sello
            vao, b_ = self._mesh_vao(V, N, col, np.zeros(len(V), np.float32), F)
            vaos.append((vao, False)); todos.extend(b_); nns.append(nn_); nvs.append(len(V)); bt.append(b_)
        for V, N, F in clm:
            col = np.tile(np.array(COLOR_CLIP, np.float32), (len(V), 1))
            vao, b_ = self._mesh_vao(V, N, col, np.zeros(len(V), np.float32), F)
            vaos.append((vao, True)); todos.extend(b_); bc.append(b_)
        self._vp_cache[i_] = {"key": key, "topo": topo, "vaos": vaos, "todos": todos, "nn": nns, "nv": nvs, "bufs_t": bt, "bufs_c": bc}
        return vaos

    def _mesh_vao(self, V, N, C, B, F):
        ctx = self.ctx
        bufs = [(ctx.buffer(V.astype(np.float32).tobytes()), "3f", "pos"), (ctx.buffer(N.astype(np.float32).tobytes()), "3f", "nrm"),
                (ctx.buffer(C.astype(np.float32).tobytes()), "3f", "col"), (ctx.buffer(B.astype(np.float32).tobytes()), "1f", "blood")]
        ib = ctx.buffer(F.astype(np.int32).tobytes())
        return self.ctx.vertex_array(self.p_mesh, bufs, ib, skip_errors=True), [b for b, _, _ in bufs] + [ib]

    def _tool_meshes(self, tools):
        """Instrumento virtual: vastago + 2 mordazas (abiertas/cerradas) en la punta."""
        out = []
        for tl in tools:
            p, axis, jaw = np.asarray(tl["pos"], float), np.asarray(tl["axis"], float), tl.get("jaw")
            axis = axis / np.linalg.norm(axis)
            tc = getattr(self, "tool_cols", None) or ((0.55, 0.56, 0.58), (0.35, 0.36, 0.38))
            col = np.array(tc[0], np.float32)
            L = float(np.clip(tl.get("len", 0.12), 0.12, 0.40))   # 1.3.22: hasta el borde si el eje viene de la imagen
            V, N, F = tube_mesh([p + axis * 0.009, p + axis * L], 0.0025, 12, 2)
            out.append((V, N, np.tile(col, (len(V), 1)), F))
            side = side_vector(axis)
            op = 0.004 if jaw == "ABIERTA" else 0.0006
            for sg in (-1, 1):
                V, N, F = tube_mesh([p + axis * 0.009 + side * sg * 0.0007, p + side * sg * op], 0.0009, 10, 2)
                jc = np.array((0.85, 0.75, 0.25) if tl.get("cautery") else tc[1], np.float32)
                out.append((V, N, np.tile(jc, (len(V), 1)), F))
        return out

    def _tool_meshes_fast(self, tools):
        """Igual que _tool_meshes (mismos arrays bit a bit) con tubes_fast y colores cacheados (F0-b)."""
        cc = self.__dict__.setdefault("_col_cache", {}) if self is not None else {}

        def tile(col, n):
            k = (col, n); a = cc.get(k)
            if a is None:
                a = cc[k] = np.tile(np.array(col, np.float32), (n, 1))
            return a
        specs, cols = [], []
        tc = getattr(self, "tool_cols", None) or ((0.55, 0.56, 0.58), (0.35, 0.36, 0.38))
        for tl in tools:
            p, axis, jaw = np.asarray(tl["pos"], float), np.asarray(tl["axis"], float), tl.get("jaw")
            axis = axis / np.linalg.norm(axis)
            L = float(np.clip(tl.get("len", 0.12), 0.12, 0.40))
            specs.append(([p + axis * 0.009, p + axis * L], 0.0025, 12, 2)); cols.append(tuple(tc[0]))
            side = side_vector(axis)
            op = 0.004 if jaw == "ABIERTA" else 0.0006
            for sg in (-1, 1):
                specs.append(([p + axis * 0.009 + side * sg * 0.0007, p + side * sg * op], 0.0009, 10, 2))
                cols.append((0.85, 0.75, 0.25) if tl.get("cautery") else tuple(tc[1]))
        return [(V, N, tile(c, len(V)), F) for (V, N, F), c in zip(tubes_fast(specs), cols)]

    def _render_scene(self, frame_bgr, K, R, tvec, now, tools=(), opacity=0.96, dim=1.0, upload_cam=True):
        """1.3.43: pasadas 3D comunes hacia self.fbo (mismo codigo y orden GL que render() de v1.3.41).
        Devuelve (occ_on, near, far) para el postproceso. upload_cam=False reutiliza la textura de camara ya subida."""
        import cv2
        ctx, t = self.ctx, self.t
        self._frame_n += 1
        tm = self.timers                       # off: pase()/cpu() = nullcontext (cero llamadas GL extra)
        if upload_cam or not self._cam_uploaded:
            with tm.cpu("cpu_subida_cam"):
                if frame_bgr.shape[1] != self.w or frame_bgr.shape[0] != self.h:
                    frame_bgr = cv2.resize(frame_bgr, (self.w, self.h))
                self.cam_tex.write(np.ascontiguousarray(frame_bgr).tobytes())
                self._cam_uploaded = True
                from .oclusion import fondo_vref
                self.occ_vref = fondo_vref(frame_bgr)   # 1.3.56: el oclusor solo deja ver pixeles oscuros/saturados (pinza)
        if self.sangrado is not None:          # F1: subir texturas ANTES de dibujar (si no, el driver espera a las pasadas
            with tm.cpu("cpu_sync_fisica"):    # del frame que ya las leen: en llvmpipe costaba ~3 ms de espera)
                xs = t.positions()
            with tm.cpu("cpu_sangrado"):
                self._bl_t = self._sangrado_frame(xs.astype(np.float32), now)
        pre = None
        if self.smap is not None:              # F4: tejido e instrumentos ANTES, pasada de profundidad desde la luz cenital
            with tm.cpu("cpu_sync_fisica"):
                x_ = t.positions().astype(np.float32)
            F_ = t.surface()
            self._subir_tejido(x_, F_, now)
            with tm.cpu("cpu_mallas_instr"):
                cache_ = self.rd_act.get("instr_cache", False)
                extra_ = list(t.extra_meshes()) if hasattr(t, "extra_meshes") else []
                tools_ = []                    # 1.3.56: pinza virtual ELIMINADA (nunca se generan mallas de instrumento)
            with tm.pase("sombra_mapa"):
                # 1.3.48: una pinza invisible (AR sin pinza virtual) tampoco proyecta sombra, salvo tool["sombra"] (3 mallas por herramienta)
                sh_ = []                       # 1.3.56: sin mallas de instrumento no hay sombra de pinza virtual
                self._pase_sombra(F_, sh_, extra_)
            pre = (x_, F_, tools_, extra_)
        near, far = 0.005, 2.0
        P = gl_projection(K, self.w, self.h, near, far)
        V = np.eye(4); V[:3, :3] = R; V[:3, 3] = np.ravel(tvec)
        mvp = (P @ V).astype("f4").T.copy()
        eye = (-R.T @ np.ravel(tvec)).astype("f4")
        occ_on = bool(self.occ_cfg.get("enabled", True)) and any(tl.get("occ") for tl in tools)
        if occ_on and self.occ_cfg.get("excluir_aruco"):     # 1.3.69: cuadros ArUco proyectados con la pose actual (peso del oclusor 0 dentro)
            q2d_ = self.__dict__.get("occ_aruco_2d")
            if self.occ_cfg.get("aruco_2d") and q2d_:           # 1.3.71 (OFF): esquinas 2D detectadas (cache) + texto 'id N'; 3D para el resto
                from .oclusion import aruco_quads_suv_ids, aruco_quads_mezcla
                try:
                    q3_ = aruco_quads_suv_ids(self.t.cfg, P @ V, float(self.occ_cfg.get("aruco_dilat_mm", 1.5)))
                except (KeyError, TypeError, AttributeError):
                    q3_ = {}
                self._occ_aq = aruco_quads_mezcla(q3_, q2d_)
            else:
                self._occ_aq = self._aruco_quads(P @ V)
        if occ_on:                             # pinza REAL: oclusor (FBO propio) antes de la escena
            with tm.pase("oclusion"):
                occ_on = self._occ_pass(tools, mvp, eye)
        # 1.3.56: la pinza virtual se ELIMINO por completo (Oswaldo, 13 dic 2026): NINGUNA herramienta se dibuja como malla,
        # ni proyecta sombra ni oclusion ambiental, sea cual sea la config (render.pinza_virtual/_ar se leen y se ignoran).
        # Las puntas siguen llegando aqui solo para el oclusor de la pinza real (tl['occ']).
        hidden = set(range(len(tools)))
        tools_fx = []
        sr_ = self.__dict__.get("sombra") or {}
        if sr_.get("pinza_real") and self._sombra_on:  # 1.3.71 (OFF): SOLO la sombra de contacto de las puntas reales sobre el tejido;
            # ninguna malla de instrumento (hidden = todas), sin franja de vastago ni AO de vastago (solo oscurecimiento bajo la punta)
            tools_fx = [{"pos": tl["pos"], "axis": tl.get("axis", (0.0, 0.0, 1.0))} for tl in tools
                        if tl.get("occ") and tl.get("pos") is not None][:2]
        self.occ_last = {"oclusores": sum(1 for tl in tools if tl.get("occ")) if occ_on else 0, "ocultas": len(hidden)}
        self.fbo.use(); ctx.viewport = (0, 0, self.w, self.h)
        with tm.pase("bg"):
            ctx.clear(0, 0, 0, 1, depth=1.0)
            ctx.disable(self.mgl.DEPTH_TEST | self.mgl.BLEND)
            self.cam_tex.use(0); _u(self.p_bg, "cam", 0); _u(self.p_bg, "dim", dim)
            self.vao_bg.render(self.mgl.TRIANGLE_STRIP)
        ctx.enable(self.mgl.DEPTH_TEST)
        pm = self.p_mesh
        if tm.enabled:                         # solo con timers: la espera de la fisica (positions() sincroniza con CUDA y
            with tm.cpu("cpu_sync_fisica"):    # queda cacheada por paso) se mide aqui y no dentro de cpu_sombra
                t.positions()
        with tm.cpu("cpu_uniforms"):
            _u(pm, "mvp", mvp); _u(pm, "eye", eye); _u(pm, "power", self.rc["light_power"])
            _u(pm, "rough", 0.42); _u(pm, "wet", 0.7); _u(pm, "alpha", 1.0); _u(pm, "procedural", 0.0)
            if self.realista:
                _u(pm, "real_on", 1.0 if self.real_on else 0.0); _u(pm, "use_rest", 0.0)
            if self.f6 is not None:            # 1.3.66 F6: wet, luz casi coaxial, fuentes de isquemia, velo
                self.f6.uniforms(pm, t, now, R)
            if getattr(self, "areolar_on", False):   # 1.3.77 (render.areolar, OFF)
                from . import areolar as AR
                AR.uniforms(pm, self.cfg)
        with tm.cpu("cpu_sombra"):             # incluye el heightmap del tejido si nadie lo calculo antes en el frame
            if self._sombra_on:                # sombra sobre estructuras estaticas y tejido; nunca sobre instrumentos
                from .sombra import project_tools
                n_, A_, B_, P_ = self.sombra_last = project_tools(tools_fx, t, self.sombra)
                _u(pm, "nsh", int(n_)); _u(pm, "shA", A_); _u(pm, "shB", B_); _u(pm, "shP", P_)
                _u(pm, "shI", float(self.sombra["intensidad"]))
                _u(pm, "shV", 0.0 if tools_fx else float(self.sombra["vastago_intensidad"]))   # 1.3.71: pinza real sin franja de vastago
        if self.sangrado is not None:          # charco tambien sobre estructuras (huecos de diseccion); mancha solo tejido
            self.bl_st.use(2); self.bl_pool.use(3)
            _u(pm, "bl_st", 2); _u(pm, "bl_pool", 3); _u(pm, "bl_on", 1.0); _u(pm, "bl_field", tuple(map(float, t.cfg["field_m"])))
            _u(pm, "bl_pool_on", 0.0)          # 1.3.62 F3: el charco fisico solo sobre el tejido (el heightmap no ve las estructuras)
        if self.ao is not None:                # F3a: volumen (unidad 6) + capsulas de los instrumentos de este frame
            with tm.cpu("cpu_ao"):
                from .ao_vol import capsulas_instr, AO as _AO
                nc, cA, cB, cR = capsulas_instr([])     # 1.3.56/1.3.71: nunca capsulas de instrumento en el AO
                _u(pm, "ao_on", 1.0); _u(pm, "ao_vol", 0.0); _u(pm, "ao_I", float(_AO["intensidad"])); _u(pm, "ao_n", int(nc))
                _u(pm, "aoA", cA); _u(pm, "aoB", cB); _u(pm, "aoR", cR)
                if self.ao_tex is not None:
                    self.ao_tex.use(6); _u(pm, "ao_tex", 6); _u(pm, "ao_min", self._ao_box[0]); _u(pm, "ao_size", self._ao_box[1])
        if self.smap is not None:              # F4: mapa en la unidad 7; receptores = estaticas y tejido
            self.sm_tex.use(7); _u(pm, "smTex", 7); _u(pm, "smVP", self._sm_vp.astype("f4").T.copy()); _u(pm, "sm_on", 1.0)
            for k_, v_ in self._sm_u.items():
                _u(pm, k_, v_)
        if self.detalle is not None:           # F2: unidades 4/5 (0/1 = post, 2/3 = sangrado)
            self.det_tex.use(4); self.det_cap.use(5); _u(pm, "det_tex", 4); _u(pm, "det_cap", 5)
        if self._vp is not None and self.realista:     # 1.3.61 F2: capsulas vivas + estado del sello por capsula
            from . import shader_realista as SR
            n_, A_, B_, S_ = self._vp.estado_gl(t.scene.structures, SR.MAX_SEG)
            _u(pm, "nseg", int(n_)); _u(pm, "segA", A_); _u(pm, "segB", B_); _u(pm, "segS", S_); _u(pm, "vaso_on", 1.0)
        with tm.pase("estaticas"):
            for i_, (s, vao) in enumerate(zip(t.scene.structures, self.static)):
                vpi = self._vp is not None and i_ in self._vp.idx
                if s["name"] in getattr(t, "vasos_ligados", {}) and not vpi:
                    vao = self.static_done.get(s["name"], vao)
                if not self._ayuda and s.get("kind") == "referencia":
                    continue                   # 1.3.60: capa de ayuda apagada (contexto encendido)
                if self.vesgl is not None and s.get("kind") == "vesicula":
                    continue                   # 1.3.67 F5: la vesicula deformable sustituye al tubo (la fisica de las capsulas sigue)
                if self.realista:              # 1.3.54: material por tipo de estructura (ligada = gris didactico)
                    ligada = s["name"] in getattr(t, "vasos_ligados", {}) and not vpi
                    _u(pm, "mid", 10.0 if ligada else self._smid[i_]); _u(pm, "self_id", float(i_))
                if vpi:                        # 1.3.61 F2: tubo vivo (trozos entre cortes, radio y color por nodo)
                    for vao_, es_clip in self._vaso_vaos(i_):
                        if es_clip and self.realista:          # 1.3.63: clip de titanio (gris metalico)
                            _u(pm, "mid", 10.0)
                        vao_.render()
                    continue
                vao.render()
            if self.vesgl is not None:         # 1.3.67 F5: vesicula deformable
                if self.realista:
                    if self._vmid_ves is None:
                        self._vmid_ves = next((self._smid[i_] for i_, s_ in enumerate(t.scene.structures) if s_.get("kind") == "vesicula"), 2.0)
                    _u(pm, "mid", float(self._vmid_ves)); _u(pm, "self_id", -1.0)
                self.vesgl.draw(getattr(t, "vesicula", None))
            if getattr(self, "lamgl", None) is not None:   # 1.3.77 (OFF): lamina peritoneal del triangulo de Calot
                if self.realista:
                    _u(pm, "mid", 3.0); _u(pm, "self_id", -1.0); _u(pm, "use_rest", 1.0)
                self.lamgl.draw(getattr(t, "lamina", None))
                if self.realista:
                    _u(pm, "mid", 0.0); _u(pm, "use_rest", 0.0)
        if self.ctxgl is not None:             # 1.3.44: organos de contexto (programa propio, un draw call)
            with tm.pase("contexto"):
                self.ctxgl.draw(mvp, eye, self.rc["light_power"], self.ctxgl.tips_uniform(getattr(t.ctx_contacto, "ultimo", None)))
        # tejido
        if pre is None:
            with tm.cpu("cpu_sync_fisica"):    # con CUDA incluye la espera del solver (positions() sincroniza)
                x = t.positions().astype(np.float32)
            F = t.surface()
            self._subir_tejido(x, F, now)
        else:                                  # F4: ya subido antes de la pasada de sombra
            x, F = pre[0], pre[1]
        if self.sangrado is not None:
            _u(pm, "bl_t", float(self._bl_t)); _u(pm, "bl_pool_on", 1.0)
        _u(pm, "rough", self.rc["spec_rough"]); _u(pm, "wet", 1.0); _u(pm, "procedural", self.proc_tex); _u(pm, "alpha", opacity)
        if self.realista:                      # 1.3.54: grasa realista (la procedural de siempre solo si render_d.detalle)
            _u(pm, "mid", self._tmid); _u(pm, "self_id", -1.0); _u(pm, "use_rest", 1.0)
            if self.real_on and self.detalle is None:
                _u(pm, "procedural", 0.0)
        if self.ao is not None and self.ao_tex is not None:
            _u(pm, "ao_vol", 1.0)              # volumen solo sobre el tejido (en los tubos se autoocluiria)
        with tm.pase("tejido"):
            if opacity < 0.999:
                ctx.enable(self.mgl.BLEND); ctx.blend_func = self.mgl.SRC_ALPHA, self.mgl.ONE_MINUS_SRC_ALPHA
            if len(F):
                self.vao_t.render()
            ctx.disable(self.mgl.BLEND)
        if self.ctxgl is not None and self.ctxgl.halo_on:
            with tm.pase("halo"):              # 1.3.44: halo de la critica en alerta (aditivo, a traves de la grasa)
                self.ctxgl.draw_halo(mvp, eye, getattr(t, "alert_levels", {}), now)
        _u(pm, "procedural", 0.0); _u(pm, "alpha", 1.0); _u(pm, "rough", 0.25); _u(pm, "wet", 1.6)
        if self.realista:
            _u(pm, "mid", 0.0); _u(pm, "use_rest", 0.0)   # instrumentos e hilo: aspecto de siempre
        if self._sombra_on:
            _u(pm, "nsh", 0)                   # instrumentos y mallas extra (hilo, aguja) sin sombra
        if self.sangrado is not None:
            _u(pm, "bl_on", 0.0)               # ni mancha ni charco sobre instrumentos/hilo
        if self.ao is not None:
            _u(pm, "ao_on", 0.0)               # F3a: sin AO sobre instrumentos/hilo
        if self.smap is not None:
            _u(pm, "sm_on", 0.0)               # F4: los instrumentos no reciben sombra
        front = bool(self.rc.get("tools_in_front", True))
        cache = self.rd_act.get("instr_cache", False)      # F0-b: mallas con tubes_fast (mismos arrays bit a bit)
        if pre is None:
            with tm.cpu("cpu_mallas_instr"):
                extra = list(t.extra_meshes()) if hasattr(t, "extra_meshes") else []
                tool_meshes = []               # 1.3.56: pinza virtual eliminada
        else:                                  # F4: las mismas mallas que proyectaron la sombra
            tool_meshes, extra = pre[2], pre[3]
        # 1.3.34 (perf 1.1): una subida a los VBO reservados y dibujo por rangos del MISMO VAO, en el mismo orden GL
        # que v1.3.29 (instrumentos y luego extras). Instrumentos delante del tejido: 2 pasadas por malla (como antes:
        # fusionarlas cambiaria que malla gana en los solapes). Extras (hilo, aguja): UN solo draw call. Sin 'front'
        # (tools_in_front: false) y sin timers GL: instrumentos + extras en UN solo draw call.
        ntool = len(tool_meshes)
        with tm.cpu("cpu_mallas_instr"):
            rg = self._extra_upload(list(tool_meshes) + list(extra))
        n_ext = sum(c for _, c in rg[ntool:])
        if hidden:                             # oclusion: la pinza virtual de las manos reales no se dibuja (3 mallas
            owner = [i for i, tl in enumerate(tools) for _ in range(3)]          # por herramienta: vastago + 2 mordazas)
            with tm.pase("instrumentos"):
                for j, (f0, c) in enumerate(rg[:ntool]):
                    if j >= len(owner) or owner[j] not in hidden:
                        self._extra_draw(f0, c, front)
            if extra and n_ext:
                with tm.pase("extras"):
                    self._extra_draw(rg[ntool][0], n_ext, False)
        elif not front and not tm.enabled:
            with tm.pase("instrumentos"):
                self._extra_draw(0, sum(c for _, c in rg), False)
        else:
            with tm.pase("instrumentos"):
                for f0, c in rg[:ntool]:
                    self._extra_draw(f0, c, front)
            if extra:
                with tm.pase("extras"):
                    if n_ext:
                        self._extra_draw(rg[ntool][0], n_ext, False)
        # humo
        sm = t.smoke
        if self.f6 is not None and self.f6.act.get("humo_soft"):
            with tm.pase("humo"):              # 1.3.66 F6: soft particles + velo (lee la profundidad de la escena)
                self.f6.dibujar_humo(mvp, near, far)
        elif len(sm):
            with tm.pase("humo"):
                ctx.enable(self.mgl.BLEND); ctx.blend_func = self.mgl.SRC_ALPHA, self.mgl.ONE_MINUS_SRC_ALPHA
                ctx.enable(self.mgl.PROGRAM_POINT_SIZE); ctx.depth_mask = False
                self.b_smoke.write(np.ascontiguousarray(sm[:, [0, 1, 2, 6]], np.float32).tobytes())
                _u(self.p_pts, "mvp", mvp); _u(self.p_pts, "scale", self.h * 0.06); _u(self.p_pts, "life", self.cfg["smoke"]["life_s"])
                self.vao_smoke.render(self.mgl.POINTS, vertices=len(sm))
                ctx.depth_mask = True; ctx.disable(self.mgl.BLEND)
        if self.sangrado is not None and len(self.sangrado.gotas.d):
            with tm.pase("gotas"):             # F1: gotas (programa propio; el humo no cambia)
                gd = self.sangrado.gotas.d
                ctx.enable(self.mgl.BLEND); ctx.blend_func = self.mgl.SRC_ALPHA, self.mgl.ONE_MINUS_SRC_ALPHA
                ctx.enable(self.mgl.PROGRAM_POINT_SIZE); ctx.depth_mask = False
                self.b_drops.write(np.ascontiguousarray(gd[:, [0, 1, 2, 6]], np.float32).tobytes())
                _u(self.p_drops, "mvp", mvp); _u(self.p_drops, "scale", self.h * (0.0016 if self.sangrado.proc is not None else 0.012))
                _u(self.p_drops, "life", float(self.sangrado.cfg["gota_vida_s"]))
                self.vao_drops.render(self.mgl.POINTS, vertices=len(gd))
                ctx.depth_mask = True; ctx.disable(self.mgl.BLEND)
        if self.sangrado is not None and getattr(self, "vao_agua", None) is not None and len(self.sangrado.proc.agua.d):
            with tm.pase("gotas_agua"):        # 1.3.62 F3: irrigacion (agua clara)
                gd = self.sangrado.proc.agua.d
                ctx.enable(self.mgl.BLEND); ctx.blend_func = self.mgl.SRC_ALPHA, self.mgl.ONE_MINUS_SRC_ALPHA
                ctx.enable(self.mgl.PROGRAM_POINT_SIZE); ctx.depth_mask = False
                self.b_agua.write(np.ascontiguousarray(gd[:, [0, 1, 2, 6]], np.float32).tobytes())
                _u(self.p_agua, "mvp", mvp); _u(self.p_agua, "scale", self.h * 0.0018)
                _u(self.p_agua, "life", float(self.sangrado.cfg["gota_vida_s"]))
                self.vao_agua.render(self.mgl.POINTS, vertices=len(gd))
                ctx.depth_mask = True; ctx.disable(self.mgl.BLEND)
        return occ_on, near, far

    def _post_uniforms(self, pp, occ_on, near, far, dim):
        self.col_tex.use(0); self.dep_tex.use(1)
        if occ_on:
            self.cam_tex.use(2); self.occ_a.use(3); self.occ_d.use(4); self.dep_tex.use(5)
            _u(pp, "cam", 2); _u(pp, "occ_a", 3); _u(pp, "occ_d", 4); _u(pp, "dep_sh", 5); _u(pp, "dim", float(dim))
            _u(pp, "banda", float(self.occ_cfg["banda_mm"]) / 1000.0)
            _u(pp, "occ_vref", float(getattr(self, "occ_vref", 0.7)))           # 1.3.56: brillo del fondo real (hoja)
            _u(pp, "occ_gate", 1.0 if self.occ_cfg.get("solo_pixeles_pinza", True) else 0.0)
            _u(pp, "occ_depth", 1.0 if self.occ_cfg.get("profundidad", False) else 0.0)
            if self.occ_cfg.get("nucleo_oscuro") and "occ_n" in pp:      # 1.3.71
                self.occ_n.use(8); _u(pp, "occ_n", 8); _u(pp, "occ_uo", float(self.occ_cfg.get("umbral_oscuro_nucleo", 0.45)))
            if self.occ_cfg.get("excluir_aruco") and "aq_n" in pp:       # 1.3.69
                q = np.asarray(self.__dict__.get("_occ_aq", np.zeros((0, 4, 2))), np.float32).reshape(-1, 2)[:16]
                buf = np.zeros((16, 2), np.float32); buf[:len(q)] = q
                _u(pp, "aq", buf); _u(pp, "aq_n", int(len(q) // 4))
        _u(pp, "col", 0); _u(pp, "dep", 1); _u(pp, "res", (float(self.w), float(self.h))); _u(pp, "k1", self.rc["fisheye_k"])
        _u(pp, "vig", self.rc["vignette"]); _u(pp, "focus", self.rc["dof_focus_m"]); _u(pp, "dof", self.rc["dof_strength"])
        _u(pp, "znear", near); _u(pp, "zfar", far); _u(pp, "circle", self.rc.get("circle", 1.12) * self.w / self.h)
        if self.realista:
            _u(pp, "real_on", 1.0 if self.real_on else 0.0)

    def render(self, frame_bgr, K, R, tvec, now, tools=(), opacity=0.96, dim=1.0):
        """R,tvec: mundo(tejido, m) -> camara OpenCV. Devuelve imagen BGR uint8 (h,w,3)."""
        import cv2
        ctx, tm = self.ctx, self.timers
        occ_on, near, far = self._render_scene(frame_bgr, K, R, tvec, now, tools, opacity, dim)
        # post
        self.out.use(); ctx.disable(self.mgl.DEPTH_TEST)
        pp = self.p_post_occ if occ_on else self.p_post
        self._post_uniforms(pp, occ_on, near, far, dim)
        with tm.pase("post"):
            (self.vao_post_occ if occ_on else self.vao_post).render(self.mgl.TRIANGLE_STRIP)
        if self._lectura_rapida:               # F0-d: RGBA (camino rapido de glReadPixels) en un buffer fijo + volteo y
            with tm.cpu("cpu_readback"):       # RGB->BGR con OpenCV (SIMD): mismos bytes que el camino de 1.3.29
                self.out.read_into(self._rb_buf, components=4)
            with tm.cpu("cpu_flip"):
                img = cv2.cvtColor(cv2.flip(self._rb_img, 0), cv2.COLOR_RGBA2BGR)
        else:
            with tm.cpu("cpu_readback"):
                img = np.frombuffer(self.out.read(components=3), np.uint8).reshape(self.h, self.w, 3)
            with tm.cpu("cpu_flip"):
                img = np.ascontiguousarray(img[::-1, :, ::-1])
        if tm.enabled:
            self.last_timings = tm.collect()   # tras el readback: la GPU ya termino, q.elapsed no espera
        return img

    def _init_screen_resources(self):
        """1.3.43: programas de postproceso de pantalla y textura RGBA del HUD (perezosos: solo con --display glfw)."""
        if self._screen_ready:
            return
        ctx, mgl = self.ctx, self.mgl
        from .oclusion import post_with_occlusion
        self.p_post_scr = ctx.program(vertex_shader=VS_POST, fragment_shader=fs_post_screen(self._fs_post()))
        self.vao_post_scr = ctx.vertex_array(self.p_post_scr, [(self.b_quad, "2f", "p")])
        self.p_post_scr_occ = ctx.program(vertex_shader=VS_POST, fragment_shader=fs_post_screen(post_with_occlusion(self._fs_post(), aruco=bool(self.occ_cfg.get("excluir_aruco", False)), nucleo=bool(self.occ_cfg.get("nucleo_oscuro", False)), solo_mordaza=self._occ_solo_mordaza())))
        self.vao_post_scr_occ = ctx.vertex_array(self.p_post_scr_occ, [(self.b_quad, "2f", "p")])
        self.p_hud = ctx.program(vertex_shader=VS_HUD, fragment_shader=FS_HUD)
        self.vao_hud = ctx.vertex_array(self.p_hud, [(self.b_quad, "2f", "p")])
        self.hud_tex = ctx.texture((self.w, self.h), 4)
        self.hud_tex.filter = (mgl.LINEAR, mgl.LINEAR)
        self._screen_res = [self.vao_post_scr, self.p_post_scr, self.vao_post_scr_occ, self.p_post_scr_occ,
                            self.vao_hud, self.p_hud, self.hud_tex]
        self._screen_ready = True

    def render_to_screen(self, frame_bgr, K, R, tvec, now, tools=(), opacity=0.96, dim=1.0, mirror=False,
                         hud_rgba=None, hud_dirty=False, upload_cam=True, target_fbo=None, viewport=None):
        """1.3.43 (salida GPU opcional): mismas pasadas 3D y el mismo postproceso que render(), pero dibuja en
        target_fbo (el FBO de presentacion de la ventana GLFW) en vez de leer la imagen a la CPU. Espejo en GPU.
        hud_rgba opcional: ver blend_hud. No devuelve imagen (la lectura bajo demanda es del FBO de presentacion)."""
        self._init_screen_resources()
        ctx, tm = self.ctx, self.timers
        occ_on, near, far = self._render_scene(frame_bgr, K, R, tvec, now, tools, opacity, dim, upload_cam=upload_cam)
        fbo = target_fbo if target_fbo is not None else ctx.screen
        fbo.use()
        ctx.viewport = viewport if viewport is not None else (0, 0, self.w, self.h)
        ctx.disable(self.mgl.DEPTH_TEST); ctx.disable(self.mgl.BLEND)
        pp = self.p_post_scr_occ if occ_on else self.p_post_scr
        self._post_uniforms(pp, occ_on, near, far, dim)
        _u(pp, "mirror_x", 1.0 if mirror else 0.0)
        with tm.pase("post"):
            (self.vao_post_scr_occ if occ_on else self.vao_post_scr).render(self.mgl.TRIANGLE_STRIP)
        if hud_rgba is not None:
            self.blend_hud(hud_rgba, hud_dirty, fbo, viewport)
        if tm.enabled:
            self.last_timings = tm.collect()

    def blend_hud(self, hud_rgba, dirty=True, target_fbo=None, viewport=None):
        """1.3.43: mezcla una capa HUD (h, w, 4) uint8, fila 0 arriba, RGB PREMULTIPLICADO por alfa (window_gl.
        overlay_layer) sobre target_fbo: dst = rgb + (1 - a) * dst. dirty=False reutiliza la textura ya subida."""
        self._init_screen_resources()
        ctx = self.ctx
        (target_fbo if target_fbo is not None else ctx.screen).use()
        ctx.viewport = viewport if viewport is not None else (0, 0, self.w, self.h)
        if dirty:
            self.hud_tex.write(np.ascontiguousarray(hud_rgba, np.uint8).tobytes())
        ctx.disable(self.mgl.DEPTH_TEST)
        ctx.enable(self.mgl.BLEND)
        ctx.blend_func = self.mgl.ONE, self.mgl.ONE_MINUS_SRC_ALPHA
        self.hud_tex.use(0); _u(self.p_hud, "hud", 0)
        self.vao_hud.render(self.mgl.TRIANGLE_STRIP)
        ctx.disable(self.mgl.BLEND)
        ctx.blend_func = self.mgl.SRC_ALPHA, self.mgl.ONE_MINUS_SRC_ALPHA

    def render_d_report(self):
        """Seccion render_d del informe (solo si algun flag != off)."""
        from .render_d import budget_ms, flags_hash
        r = {"gl_renderer": self.info, "gl_vendor": self.gl_vendor, "gl_version": self.gl_version, "tier": self.tier,
             "flags": {k: v for k, v in self.rd.items() if not k.startswith("_")}, "flags_hash": flags_hash(self.rd),
             "efectos_activos": dict(self.rd_act), "motivos": dict(self.rd_motivos),
             "presupuesto_ms": budget_ms(self.preset, self.tier), "medido_preset": self.rd_medido is not None,
             "timers_gl": bool(self.timers.enabled)}
        if self.timers.aviso:
            r["aviso_timers"] = self.timers.aviso
        if self.timers.descartadas:
            r["timers_descartados"] = self.timers.descartadas
        if self.rd_avisos:
            r["avisos"] = list(self.rd_avisos)
        if self.smap is not None:
            r["sombra_mapa"] = {**self.smap, "nota": "luz cenital virtual (pista de profundidad); intensidad segun Mishra 2004, analitica 0,45 sin cambios"}
        if self.ao is not None:
            r["ao"] = {**self.ao, "nota": "AO APROXIMADO (pista perceptiva; volumen de estructuras + capsulas de instrumentos)"}
        if self.detalle is not None:
            r["detalle"] = {**self.detalle, "nota": "detalle de normales en reposo, frecuencias/amplitud APROXIMADO (visual)"}
        if self.sangrado is not None:
            r["sangrado"] = {**self.sangrado.estado(), "nota": "sangrado visual APROXIMADO (unidades didacticas, no mL)"}
        return r

    def release(self):
        """Libera recursos y el contexto standalone propio; nunca durante el bucle vivo."""
        if getattr(self, "_released", False):
            return
        self._released = True
        if getattr(self, "f6", None) is not None:
            self.f6.release()
        if getattr(self, "vesgl", None) is not None:
            self.vesgl.release()
        if getattr(self, "timers", None) is not None:
            self.timers.release()
        for nm in ("vao_extra_sm", "vao_extra", "b_extra_pos", "b_extra_nrm", "b_extra_col", "b_extra_bld", "b_extra_idx"):
            o = getattr(self, nm, None)
            if o is not None:
                try:
                    o.release()
                except Exception:
                    pass
            setattr(self, nm, None)
        self._release_sangrado(); self._release_detalle(); self._release_ao(); self._release_smap(); self._release_occ()
        if getattr(self, "ctxgl", None) is not None:
            self.ctxgl.release(); self.ctxgl = None
        for obj in getattr(self, "_screen_res", []):
            try:
                obj.release()
            except Exception:  # noqa
                pass
        self._screen_res = []; self._screen_ready = False
        objects = [self.vao_t, self.b_idx, getattr(self, "b_rp_r", None), self.b_pos, self.b_nrm, self.b_col, self.b_bld,
                   self.vao_smoke, self.b_smoke, self.vao_bg, self.vao_post, self.b_quad,
                   self.fbo, self.out, self.out_rb, self.cam_tex, self.col_tex, self.dep_tex,
                   self.p_bg, self.p_mesh, self.p_pts, self.p_post]
        for obj in self.static + list(self.static_done.values()) + self._static_bufs + objects:
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        if getattr(self, "_owns_ctx", True) and getattr(self, "ctx", None) is not None:   # 1.3.43: el de GLFW no
            try:
                self.ctx.release()
            except Exception:
                pass
