"""Opcion D, F2 (render_d.detalle): detalle de normales de la grasa SIN tangentes ni UV, en espacio de REPOSO.

v1.3.29 evalua la grasa procedural en wp (posicion DEFORMADA): el relieve "nada" sobre el tejido al traccionar y cuesta
7 fbm de 4 octavas por fragmento (~220 hashes). Aqui:
- campo de detalle precalculado UNA vez (numpy, determinista): textura 3D tileable 64^3 RGBA8 con mipmaps =
  (dh/dx, dh/dy, dh/dz, h) de un fbm de ruido de valor de 4 octavas (periodos 8/16/32/64 celdas: tileable) y textura
  3D 64^3 R16F con el ruido de una octava de los capilares;
- se muestrea en la posicion de reposo rp = scene.X (atributo estatico, subido una vez): el detalle se pega al tejido;
- perturbacion por surface gradient (Mikkelsen 2010): g_s = g - (g.n) n ; n' = normalize(n - beta g_s).
  El gradiente es el de reposo proyectado al plano de la normal ACTUAL (con giros grandes del tejido la direccion del
  relieve es aproximada; ruido isotropo).
Frecuencias (900 y 260 ciclos de red por metro) y beta (0,72 = el 1,6 x diferencia central de v1.3.29) se eligen para
parecerse a la grasa de v1.3.29: APROXIMADO, criterio visual. Solo grafico; no toca fisica, eventos ni puntuacion."""
import functools
import numpy as np

DETALLE = {
    "n": 64,                 # texels por lado (64^3 RGBA8 = 1 MB + mipmaps)
    "celdas": 8,             # periodo de la octava base en celdas de red por tesela (octavas 8, 16, 32, 64)
    "f_lob": 900.0,          # celdas de red por metro (igual que fbm(wp*900) de v1.3.29)
    "f_cap": 260.0,          # capilares: noise(wp*260) de v1.3.29
    "beta": 0.72,            # amplitud de la perturbacion (v1.3.29: 1,6 x (2 x 0,00025 m x 900) = 0,72)
    "seed": 1329,
}


def _smooth(f):
    return f * f * (3.0 - 2.0 * f), 6.0 * f * (1.0 - f)


def _value_noise_grad(P, period, rng):
    """Ruido de valor periodico (red de 'period' celdas) en P (N x 3, en celdas) con suavizado cubico como el GLSL de
    v1.3.29. Devuelve (valor, gradiente en celdas^-1). Analitico."""
    L = rng.random((period, period, period))
    i = np.floor(P).astype(np.int64); f = P - i
    s, ds = _smooth(f)
    v = np.zeros(len(P)); g = np.zeros((len(P), 3))
    for dx in (0, 1):
        wx = s[:, 0] if dx else 1 - s[:, 0]; gx = ds[:, 0] if dx else -ds[:, 0]
        for dy in (0, 1):
            wy = s[:, 1] if dy else 1 - s[:, 1]; gy = ds[:, 1] if dy else -ds[:, 1]
            for dz in (0, 1):
                wz = s[:, 2] if dz else 1 - s[:, 2]; gz = ds[:, 2] if dz else -ds[:, 2]
                c = L[(i[:, 0] + dx) % period, (i[:, 1] + dy) % period, (i[:, 2] + dz) % period]
                v += c * wx * wy * wz
                g[:, 0] += c * gx * wy * wz; g[:, 1] += c * wx * gy * wz; g[:, 2] += c * wx * wy * gz
    return v, g


@functools.lru_cache(maxsize=2)
def _campo_cache(key):
    return campo(dict(key))


def campo_cacheado(cfg=DETALLE):
    """campo() una vez por proceso (~0,6 s en el box); los arrays devueltos no se deben modificar."""
    return _campo_cache(tuple(sorted(cfg.items())))


def campo(cfg=DETALLE):
    """-> (rgba uint8 (n,n,n,4) indexado [z,y,x], gmax, cap float16 (n,n,n)). Determinista (semilla fija).
    rgb = gradiente de h respecto a la coordenada de la octava base (celdas), codificado (g/gmax)*0.5+0.5; a = h."""
    n, c0 = int(cfg["n"]), int(cfg["celdas"])
    rng = np.random.default_rng(int(cfg["seed"]))
    ax = (np.arange(n) + 0.5) / n                       # centros de texel en [0,1) de tesela
    Z, Y, X = np.meshgrid(ax, ax, ax, indexing="ij")
    U = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    h = np.zeros(len(U)); g = np.zeros((len(U), 3)); a = 0.5
    for k in range(4):                                  # fbm: s += a*noise(p); p *= 2; a *= 0.5
        per = c0 * 2 ** k
        v, gv = _value_noise_grad(U * per, per, rng)
        h += a * v; g += a * gv * 2 ** k                # d/d(celda base)
        a *= 0.5
    gmax = float(np.abs(g).max()) or 1.0
    rgba = np.empty((len(U), 4), np.uint8)
    rgba[:, :3] = np.clip(np.round((g / gmax * 0.5 + 0.5) * 255), 0, 255)
    rgba[:, 3] = np.clip(np.round(h * 255), 0, 255)
    capv, _ = _value_noise_grad(U * c0, c0, rng)
    return rgba.reshape(n, n, n, 4), gmax, capv.astype(np.float16).reshape(n, n, n)


# ------------------------------------------------------------------ GLSL (solo ON; OFF = shaders de 1.3.29)
A_VS_IN = "in float blood;"
A_VS_MAIN = "vb = blood;"
A_FS_IN = "in float vb;"
A_FS_PROC = """  if (procedural > 0.5) {                       // grasa: lobulillos + capilares finos
    float lob = fbm(wp * 900.0); float cap = smoothstep(0.47, 0.5, abs(noise(wp * 260.0) - 0.5) < 0.012 ? 0.5 : 0.0);
    base = mix(base * 0.82, base * 1.08, lob); base = mix(base, vec3(0.62, 0.12, 0.10), cap * 0.55);
    vec3 e = vec3(0.00025, 0.0, 0.0);
    vec3 g = vec3(fbm((wp+e.xyy)*900.0)-fbm((wp-e.xyy)*900.0), fbm((wp+e.yxy)*900.0)-fbm((wp-e.yxy)*900.0), fbm((wp+e.yyx)*900.0)-fbm((wp-e.yyx)*900.0));
    n = normalize(n - g * 1.6);
  }"""


def inject_vs(vs):
    assert vs.count(A_VS_IN) == 1 and vs.count(A_VS_MAIN) == 1
    return vs.replace(A_VS_IN, A_VS_IN + " in vec3 rp; out vec3 vrp;").replace(A_VS_MAIN, A_VS_MAIN + " vrp = rp;")


def inject_fs(fs, gmax, cfg=DETALLE):
    """Sustituye el bloque procedural de FS_MESH (H_NORMAL) por 2 fetches 3D en reposo + surface gradient."""
    assert fs.count(A_FS_IN) == 1 and fs.count(A_FS_PROC) == 1
    c0 = float(cfg["celdas"])
    body = ("  if (procedural > 0.5) {                       // F2: grasa en REPOSO (textura 3D) + surface gradient\n"
            "    vec4 dt = texture(det_tex, vrp * %.4f); float lob = dt.a;\n"
            "    float cap = smoothstep(0.47, 0.5, abs(texture(det_cap, vrp * %.4f).r - 0.5) < 0.012 ? 0.5 : 0.0);\n"
            "    base = mix(base * 0.82, base * 1.08, lob); base = mix(base, vec3(0.62, 0.12, 0.10), cap * 0.55);\n"
            "    vec3 g = (dt.rgb * 2.0 - 1.0) * %.5f;\n"
            "    vec3 gs = g - dot(g, n) * n;                // Mikkelsen 2010: gradiente de superficie\n"
            "    n = normalize(n - %.4f * gs);\n"
            "  }") % (cfg["f_lob"] / c0, cfg["f_cap"] / c0, gmax, cfg["beta"])
    return (fs.replace(A_FS_IN, A_FS_IN + " in vec3 vrp; uniform sampler3D det_tex; uniform sampler3D det_cap;")
              .replace(A_FS_PROC, body))
