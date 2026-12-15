"""Sombra virtual de la pinza sobre el tejido + aviso de proximidad (rama feat/sombra-pinza). Solo dibujo: no cambia
fisica, puntuacion, tracking ni agarre.

Por que asi (y no shadow maps): la luz del laparoscopio es COAXIAL con la optica, asi que una sombra fisica queda justo
detras del instrumento y no se ve; ademas un shadow map pide una pasada de profundidad extra por frame. Aqui la sombra
es una SENAL de profundidad: la punta y el vastago se proyectan en VERTICAL (eje z del mundo = "arriba" de la caja)
sobre el tejido y el fragment shader del tejido oscurece segun la distancia en el plano xy:
- mancha suave bajo la punta: mas pequena y mas oscura cuanto mas cerca esta la punta de la superficie;
- franja bajo el vastago (punta -> 80 mm hacia el trocar): se ensancha y aclara con la altura del vastago;
- aviso: anillo tenue cuando la punta esta a <= aviso_mm (3 mm) y brillo calido de contacto a <= contacto_mm.
La altura de la punta sobre el tejido se lee del heightmap que ya calcula el raycast de las puntas (Tissue3D) o, en
los motores sin heightmap (anastomosis), del vertice de superficie mas alto bajo la punta. Coste: 2 instrumentos x
(1 distancia a punto + 1 a segmento) por fragmento de tejido y unas pocas operaciones numpy por frame.
OFF (activa: false) usa el shader de 1.3.26 sin cambios: imagen identica bit a bit.
Limite conocido: con tracking.depth apagado (por defecto) la punta real se apoya en la superficie, asi que la mancha
marca casi siempre "contacto"; la altura cambia con la rueda del raton, al levantar tejido agarrado, en el plano de
trabajo en el aire de las anastomosis o donde el rayo no toca tejido. La franja del vastago se ve siempre.
APROXIMADOS (criterio visual, no clinico)."""
import numpy as np

SOMBRA_DEFAULT = {"activa": True, "intensidad": 0.45, "radio_mm": 7.0, "aviso_mm": 3.0, "contacto_mm": 0.5,
                  "altura_max_mm": 30.0, "vastago_mm": 80.0, "vastago_intensidad": 0.6,
                  "contexto_altura": False,   # 1.3.70: la altura de la punta tambien cuenta los organos del contexto (OFF = 1.3.69)
                  "pinza_real": False}        # 1.3.71: sombra de contacto bajo la punta de la pinza REAL (sin dibujar instrumento). OFF = 1.3.70
MAX_TOOLS = 2


def sombra_cfg(cfg):
    """proc_cfg (o dict con 'sombra') -> dict completo de sim3d_gpu.sombra (claves ausentes = SOMBRA_DEFAULT)."""
    s = (cfg or {}).get("sombra") or {}
    out = dict(SOMBRA_DEFAULT)
    for k, v in (s.items() if isinstance(s, dict) else ()):
        if k in out and v is not None:
            out[k] = type(SOMBRA_DEFAULT[k])(v)
    return out


def params_for_height(h_m, sc):
    """Altura de la punta sobre el tejido (m) -> (radio m, alpha, anillo 0..1, contacto 0..1).
    None (sin tejido debajo) o no finita -> sin sombra (0, 0, 0, 0)."""
    if h_m is None or not np.isfinite(h_m):
        return 0.0, 0.0, 0.0, 0.0
    h = max(0.0, float(h_m)); hmax = max(1e-4, sc["altura_max_mm"] / 1000.0)
    if h > hmax:
        return 0.0, 0.0, 0.0, 0.0
    f = h / hmax
    r = sc["radio_mm"] / 1000.0 * (0.45 + 0.55 * min(1.0, h / 0.02))
    a = float(np.clip(sc["intensidad"], 0.0, 1.0)) * (1.0 - 0.75 * f)
    av = sc["aviso_mm"] / 1000.0
    ring = 0.0 if av <= 0 else float(np.clip((1.5 * av - h) / (0.5 * av), 0.0, 1.0))
    ct = sc["contacto_mm"] / 1000.0
    contact = 1.0 if h <= ct else 0.0
    return r, a, ring, contact


def surface_height_under(tissue, p):
    """z de la superficie del tejido bajo p (proyeccion vertical) o None si no hay tejido debajo."""
    p = np.asarray(p, float)
    if p.shape != (3,) or not np.isfinite(p).all():
        return None
    if hasattr(tissue, "height_cells"):    # F0-c: solo la celda bajo la punta (mismo valor que el heightmap completo)
        W, H = tissue.cfg["field_m"]; g = 72
        if not (0 <= p[0] < W and 0 <= p[1] < H):
            return None
        z = tissue.height_cells([int(p[0] / W * g)], [int(p[1] / H * g)], g)[0]
        return None if z < 0 else float(z)
    if hasattr(tissue, "_heightmap"):
        hm = tissue._heightmap(); W, H = tissue.cfg["field_m"]; g = hm.shape[0]
        if not (0 <= p[0] < W and 0 <= p[1] < H):
            return None
        z = hm[int(p[0] / W * g), int(p[1] / H * g)]
        return None if z < 0 else float(z)
    x = tissue.positions(); F = tissue.surface()
    if not len(F):
        return None
    key = (id(F), len(F), getattr(tissue, "topo", None))
    c = getattr(tissue, "_sombra_vidx", None)     # 1.3.37: cache en la propia instancia (antes dict global por id(): fuga y colision)
    if c is None or c[0] != key:       # indices de superficie cacheados por topologia (np.unique costaba ~0,4 ms/frame)
        c = (key, np.unique(np.asarray(F).ravel()))
        try:
            tissue._sombra_vidx = c
        except AttributeError:
            pass
    v = x[c[1]]
    near = v[(np.abs(v[:, 0] - p[0]) < 0.003) & (np.abs(v[:, 1] - p[1]) < 0.003)]
    near = near[near[:, 2] <= p[2] + 0.002]          # superficie por debajo (o casi) de la punta, no un techo encima
    return None if not len(near) else float(near[:, 2].max())


def altura_contexto(tissue, p, hmax, paso=0.001):
    """1.3.70: z de la superficie de los organos del contexto justo debajo de p (primer cruce del SDF a 0 bajando hasta hmax) o None.
    Una sola llamada vectorizada al SDF (hmax/paso muestras). Solo lectura; no toca el tejido."""
    cc = getattr(tissue, "ctx_contacto", None)
    if cc is None or getattr(cc, "g", None) is None or not len(getattr(cc, "organos", ())):
        return None
    p = np.asarray(p, float)
    if p.shape != (3,) or not np.isfinite(p).all():
        return None
    n = int(max(2, round(hmax / paso))) + 1
    zs = p[2] - np.arange(n) * paso
    P = np.repeat(p[None], n, 0); P[:, 2] = zs
    d = np.asarray(cc.g.sdf(P)).min(1)
    ins = np.nonzero(d <= 0.0)[0]
    if not len(ins):
        return None
    i = int(ins[0])
    if i == 0:
        return float(p[2])                            # la punta ya esta dentro/en la superficie
    d0, d1 = float(d[i - 1]), float(d[i])
    f = d0 / max(d0 - d1, 1e-12)
    return float(zs[i - 1] + (zs[i] - zs[i - 1]) * f)


def project_tools(tools, tissue, sc):
    """tools del render ([{pos, axis, ...}]) -> uniforms (n, A[2x3], B[2x3], P[2x4]) del shader. A = punta, B = punto
    del vastago a vastago_mm; P = (radio, alpha, anillo, contacto). Puntas no finitas o sin tejido debajo: sin mancha."""
    A = np.zeros((MAX_TOOLS, 3), np.float32); B = np.zeros((MAX_TOOLS, 3), np.float32); P = np.zeros((MAX_TOOLS, 4), np.float32)
    n = 0
    for tl in tools or ():
        if n >= MAX_TOOLS:
            break
        p = np.asarray(tl.get("pos"), float) if tl.get("pos") is not None else None
        if p is None or p.shape != (3,) or not np.isfinite(p).all():
            continue
        ax = np.asarray(tl.get("axis", (0, 0, 1)), float); L = np.linalg.norm(ax)
        ax = ax / L if L > 1e-9 and np.isfinite(ax).all() else np.array([0.0, 0.0, 1.0])
        z = surface_height_under(tissue, p)
        if sc.get("contexto_altura"):                 # 1.3.70: sombra de contacto tambien sobre higado/lecho/organos del contexto
            zo = altura_contexto(tissue, p, sc["altura_max_mm"] / 1000.0)
            if zo is not None and (z is None or zo > z):
                z = zo
        r, a, ring, ct = params_for_height(None if z is None else p[2] - z, sc)
        A[n] = p; B[n] = p + ax * sc["vastago_mm"] / 1000.0; P[n] = (r, a, ring, ct)
        n += 1
    return n, A, B, P


def shadow_at(q, A, B, P, sc, shaft_r=0.0025):
    """Oscurecimiento (0..1) en el punto q del tejido: MISMA formula que el shader (para tests y capturas)."""
    q = np.asarray(q, float); dark = 0.0
    r, a = float(P[0]), float(P[1])
    d = float(np.hypot(*(q[:2] - A[:2])))
    if r > 0 and q[2] <= A[2] + 0.0005:
        dark = max(dark, (1.0 - _smooth(0.35 * r, r, d)) * a)
    ab = np.asarray(B[:2], float) - A[:2]; L2 = max(float(ab @ ab), 1e-10)
    s = float(np.clip((q[:2] - A[:2]) @ ab / L2, 0.0, 1.0))
    zs = A[2] + s * (B[2] - A[2]); hz = zs - q[2]
    if s > 0 and hz > 0 and a > 0:
        dd = float(np.hypot(*(q[:2] - (A[:2] + s * ab)))); w = shaft_r * 1.2 * (1.0 + hz / 0.01)
        k = (1.0 - _smooth(0.4 * w, w, dd)) * float(sc["intensidad"]) * float(sc["vastago_intensidad"]) * max(0.0, 1.0 - hz / 0.06)
        dark = max(dark, k)
    return dark


def _smooth(e0, e1, x):
    t = float(np.clip((x - e0) / max(e1 - e0, 1e-12), 0.0, 1.0)); return t * t * (3 - 2 * t)


# GLSL: se inyecta en FS_MESH solo con activa=true (OFF = shader de 1.3.26 sin tocar)
GLSL_UNIFORMS = """
uniform int nsh; uniform vec3 shA[2]; uniform vec3 shB[2]; uniform vec4 shP[2]; uniform float shI; uniform float shV;
float sm_(float e0, float e1, float x){ float t = clamp((x - e0) / max(e1 - e0, 1e-12), 0.0, 1.0); return t*t*(3.0-2.0*t); }
vec3 sombra(vec3 c, vec3 p){
  float dark = 0.0; vec3 tint = vec3(0.0);
  for (int i = 0; i < 2; i++) {
    if (i >= nsh) break;
    vec3 A = shA[i]; vec3 B = shB[i]; vec4 P = shP[i];
    float d = length(p.xy - A.xy);
    if (P.x > 0.0 && p.z <= A.z + 0.0005) {
      dark = max(dark, (1.0 - sm_(0.35 * P.x, P.x, d)) * P.y);
      tint += vec3(0.30, 0.62, 0.66) * P.z * (1.0 - sm_(0.0, 0.0007, abs(d - 0.95 * P.x))) * 0.30;   // anillo de aviso
      tint += vec3(0.55, 0.45, 0.20) * P.w * (1.0 - sm_(0.0, 0.3 * P.x, d)) * 0.35;                // contacto
    }
    vec2 ab = B.xy - A.xy; float L2 = max(dot(ab, ab), 1e-10);
    float s = clamp(dot(p.xy - A.xy, ab) / L2, 0.0, 1.0);
    float hz = mix(A.z, B.z, s) - p.z;
    if (s > 0.0 && hz > 0.0 && P.y > 0.0) {
      float dd = length(p.xy - (A.xy + s * ab)); float w = 0.0025 * 1.2 * (1.0 + hz / 0.01);
      dark = max(dark, (1.0 - sm_(0.4 * w, w, dd)) * shI * shV * max(0.0, 1.0 - hz / 0.06));
    }
  }
  return c * (1.0 - dark) + tint;
}
"""


def inject(fs_mesh):
    """FS_MESH de 1.3.26 -> variante con sombra (uniforms + llamada antes de la salida)."""
    head, sep, tail = fs_mesh.partition("void main(){")
    assert sep and "o = vec4(c, alpha);" in tail
    return head + GLSL_UNIFORMS + sep + tail.replace("o = vec4(c, alpha);", "c = sombra(c, wp); o = vec4(c, alpha);")
