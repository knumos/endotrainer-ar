"""Opcion D, F3a (render_d.ao): oclusion ambiental APROXIMADA = volumen 3D horneado de las estructuras estaticas +
capsulas analiticas de los instrumentos. Pista perceptiva (con la luz coaxial no hay "AO fisico" que imitar).

- Volumen: textura 3D R8 64x48x16 sobre el AABB del campo (field_m x altura de la escena). En cada voxel, oclusion
  hemisferica cenital (normal +z, hacia la optica) por las capsulas de scene.structures (polilinea x radio), con la
  aproximacion de esfera de Quilez (iquilezles.org, tecnica grafica): occ = max(0, n.d/|d|) * (r/|d|)^2 con la esfera
  centrada en el punto de la capsula mas cercano. Por estructura, el maximo de sus tramos; entre estructuras, la suma.
  Se hornea en numpy al construir LapRenderer (las estructuras son rigidas en el mundo: el AO en wp sigue valiendo
  aunque el tejido se mueva). La ligadura (static_done) no cambia la geometria.
- Capsulas: hasta 6 (2 vastagos + 4 mordazas, la misma geometria que _tool_meshes) como uniforms; la misma formula con
  la normal real del fragmento. Oscurece tambien alrededor de la punta en contacto (pista de profundidad).
- Aplicacion: ao = 1 - intensidad * clamp(occ); multiplica el ambiente (base*0.04) y el difuso wrap + sss, nunca el
  especular. Volumen solo sobre el tejido (sobre los propios tubos el muestreo cenital se autoocluiria); capsulas sobre
  tejido y estructuras; nada sobre instrumentos ni hilo. Intensidad 0,5: APROXIMADO (criterio visual)."""
import numpy as np

AO = {"intensidad": 0.5, "res": (64, 48, 16), "margen_z_m": 0.005, "max_capsulas": 6}


def _seg_closest(P, A, B):
    """Punto mas cercano de cada segmento AB (M) a cada punto P (N) -> (N, M, 3)."""
    BA = B - A
    t = np.einsum("nmk,mk->nm", P[:, None, :] - A[None], BA) / np.maximum((BA * BA).sum(1), 1e-18)[None]
    t = np.clip(t, 0.0, 1.0)
    return A[None] + t[..., None] * BA[None]


def occ_capsulas(P, N, caps):
    """Oclusion de las capsulas [(A, B, r)] en puntos P con normales N (N x 3). Suma sobre capsulas; sin clamp."""
    out = np.zeros(len(P))
    for A, B, r in caps:
        C = _seg_closest(P, np.asarray(A, float)[None], np.asarray(B, float)[None])[:, 0]
        d = C - P; l = np.maximum(np.linalg.norm(d, axis=1), 1e-5)
        out += np.maximum((N * d).sum(1) / l, 0.0) * np.minimum(r * r / (l * l), 1.0)
    return out


def caja(tissue, cfg=AO):
    """AABB del volumen: x, y = field_m; z = [min, max] de tejido en reposo y estructuras (+ margen arriba)."""
    W, H = map(float, tissue.cfg["field_m"])
    X = np.asarray(tissue.scene.X, float); z0, z1 = float(X[:, 2].min()), float(X[:, 2].max())
    for s in tissue.scene.structures:
        p = np.asarray(s["pts"], float); z0 = min(z0, float(p[:, 2].min() - s["radius"])); z1 = max(z1, float(p[:, 2].max() + s["radius"]))
    return np.array([0.0, 0.0, z0]), np.array([W, H, z1 + cfg["margen_z_m"] - z0])


def hornear(tissue, cfg=AO, chunk=8192):
    """-> (vol uint8 (nz, ny, nx), vmin, vsize) o None si no hay estructuras. Centros de voxel; normal +z."""
    S = getattr(tissue.scene, "structures", None) or []
    if not S:
        return None
    nx, ny, nz = cfg["res"]
    vmin, vsize = caja(tissue, cfg)
    ax = [(np.arange(n) + 0.5) / n * vsize[i] + vmin[i] for i, n in enumerate((nx, ny, nz))]
    Z, Y, Xg = np.meshgrid(ax[2], ax[1], ax[0], indexing="ij")
    P = np.stack([Xg.ravel(), Y.ravel(), Z.ravel()], 1)
    occ = np.zeros(len(P)); up = np.array([0.0, 0.0, 1.0])
    for s in S:
        pts = np.asarray(s["pts"], float); r = float(s["radius"])
        A, B = pts[:-1], pts[1:]
        for i in range(0, len(P), chunk):
            Pc = P[i:i + chunk]
            C = _seg_closest(Pc, A, B)                                   # (n, m, 3)
            d = C - Pc[:, None]; l = np.maximum(np.linalg.norm(d, axis=2), 1e-5)
            o = np.maximum(d[..., 2] / l, 0.0) * np.minimum(r * r / (l * l), 1.0)
            o[l < r] = 1.0                                               # dentro del tubo
            occ[i:i + chunk] += o.max(1)
    vol = np.clip(np.round(np.clip(occ, 0, 1) * 255), 0, 255).astype(np.uint8).reshape(nz, ny, nx)
    return vol, vmin.astype(np.float32), vsize.astype(np.float32)


def capsulas_instr(tools, cfg=AO):
    """Misma geometria que LapRenderer._tool_meshes: vastago r 2,5 mm + 2 mordazas r 0,9 mm por instrumento.
    -> (n, A (6x3), B (6x3), R (6,)) float32 para los uniforms."""
    m = cfg["max_capsulas"]
    A = np.zeros((m, 3), np.float32); B = np.zeros((m, 3), np.float32); R = np.zeros(m, np.float32); n = 0
    for tl in tools:
        p, axis, jaw = np.asarray(tl["pos"], float), np.asarray(tl["axis"], float), tl.get("jaw")
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(axis))) or np.linalg.norm(axis) < 1e-9:
            continue
        axis = axis / np.linalg.norm(axis)
        L = float(np.clip(tl.get("len", 0.12), 0.12, 0.40))
        side = np.cross(axis, [0, 0, 1.0]); side /= max(np.linalg.norm(side), 1e-9)
        op = 0.004 if jaw == "ABIERTA" else 0.0006
        caps = [(p + axis * 0.009, p + axis * L, 0.0025)] + [(p + axis * 0.009 + side * sg * 0.0007, p + side * sg * op, 0.0009) for sg in (-1, 1)]
        for a, b, r in caps:
            if n < m:
                A[n], B[n], R[n] = a, b, r; n += 1
    return n, A, B, R


# ------------------------------------------------------------------ GLSL (solo ON; OFF = shaders de 1.3.29)
A_FS_MAIN = "void main(){"
A_FS_AMB = "  vec3 c = (base * wrap + sss) * att + vec3(spec) * att + base * 0.04;"
GLSL_AO = """uniform float ao_on; uniform float ao_vol; uniform sampler3D ao_tex; uniform vec3 ao_min; uniform vec3 ao_size;
uniform int ao_n; uniform vec3 aoA[6]; uniform vec3 aoB[6]; uniform float aoR[6]; uniform float ao_I;
float ao_f(vec3 p, vec3 nn){
  float oc = (ao_vol > 0.5) ? texture(ao_tex, (p - ao_min) / ao_size).r : 0.0;
  for (int i = 0; i < 6; i++) {
    if (i >= ao_n) break;
    vec3 ba = aoB[i] - aoA[i]; float hh = clamp(dot(p - aoA[i], ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
    vec3 d = aoA[i] + ba * hh - p; float l = max(length(d), 1e-5);
    oc += max(dot(nn, d / l), 0.0) * min(aoR[i] * aoR[i] / (l * l), 1.0);
  }
  return 1.0 - ao_I * clamp(oc, 0.0, 1.0);
}
"""


def inject_fs(fs):
    """Funcion ao_f antes de main + ambiente/difuso x ao en H_AMB (el especular no)."""
    assert fs.count(A_FS_MAIN) == 1 and fs.count(A_FS_AMB) == 1
    head, sep, tail = fs.partition(A_FS_MAIN)
    tail = tail.replace(A_FS_AMB, "  float aof = (ao_on > 0.5) ? ao_f(wp, n) : 1.0;\n"
                                  "  vec3 c = (base * wrap + sss) * att * aof + vec3(spec) * att + base * 0.04 * aof;   // F3a AO")
    return head + GLSL_AO + sep + tail
