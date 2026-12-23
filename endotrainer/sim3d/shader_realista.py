"""1.3.54: shader PBR realista de tejido humedo laparoscopico (look tipo LAP Mentor) sin salir de Python/ModernGL.

Se INYECTA sobre FS_MESH/VS_MESH/FS_POST (las constantes de 1.3.29 no cambian: con render.shader_realista apagado la imagen
es identica byte a byte). Todas las anclas que usan los demas inyectores (sombra, render_d.detalle/sangrado/ao/sombra_mapa,
oclusion, espejo de pantalla) se conservan: solo se insertan lineas.

- Doble lobulo especular (GGX nitido de pelicula serosa + lobulo ancho) con Fresnel de Schlick, luz coaxial del laparoscopio.
- Difuso con wrap lighting + SSS aproximado (tinte calido por material en el terminador y a contraluz rasante).
- Relieve procedural por material (bump por derivadas dFdx/dFdy de una altura evaluada en coordenadas de REPOSO del tejido
  para que no se deslice al deformarse; las estructuras son estaticas): grasa en globulos (celular 3D), higado con
  microlobulillos, vesicula con red de capilares ramificados, vasos y conductos con realce de silueta (Fresnel).
- Oclusion por curvatura (pliegues) + contacto analitico con las estructuras (capsulas, sin texturas ni pasadas extra).
- Rebote rojizo de cavidad, vineta optica sutil y tone-mapping filmico ACES (sin quemar los brillos humedos).
- uniform real_on: la tecla w alterna el aspecto en vivo sin recompilar (0 = formulas de 1.3.53).
Valores visuales APROXIMADOS (no calibrados contra tejido real)."""
import re

import numpy as np

# procedimientos con el shader realista activo por defecto (ademas de render.shader_realista del JSON del procedimiento)
PROCS_DEFECTO = ("colecistectomia",)
MAX_SEG = 48

# id de material por tipo de estructura (kind del JSON) -> firma visual en el shader
MAT = {"higado": 1, "nogo": 1, "vesicula": 2, "grasa": 3, "ganglio": 3, "biliar": 4, "arteria": 5, "vena": 6,
       "intestino": 7, "serosa": 7, "peritoneo": 8, "referencia": 10, "nervio": 10, "ureter": 10, "ligamento": 10}
MAT_NOMBRES = {1: "higado", 2: "vesicula", 3: "grasa", 4: "conducto", 5: "arteria", 6: "vena", 7: "serosa",
               8: "peritoneo", 10: "didactico"}


def _bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "on", "si", "sí", "yes")
    return bool(v)


def realista_procs(cfg, local_cfg=None):
    """1.3.66 (Bloque D F6): render.realista_procs = lista de procedimientos (o "todos") con el shader realista en 'auto'.
    config.yaml manda sobre el JSON. Ausente/vacio = None (comportamiento de 1.3.54: solo PROCS_DEFECTO)."""
    for src in ((local_cfg or {}).get("render"), (cfg or {}).get("render")):
        if isinstance(src, dict) and src.get("realista_procs") not in (None, "", []):
            v = src["realista_procs"]
            if isinstance(v, str):
                v = [x for x in re.split(r"[,\s]+", v) if x]
            return [str(x).strip().lower() for x in v]
    return None


def resolver(cfg, local_cfg=None, procedure=None):
    """render.shader_realista efectivo: config.yaml (true/false) manda; 'auto'/ausente = render.realista_procs (1.3.66),
    JSON del procedimiento (render.shader_realista) o PROCS_DEFECTO."""
    lv = ((local_cfg or {}).get("render") or {}).get("shader_realista", "auto") if isinstance((local_cfg or {}).get("render"), dict) else "auto"
    if lv is not None and str(lv).strip().lower() != "auto":
        return _bool(lv)
    rp = realista_procs(cfg, local_cfg)
    if rp is not None and ("todos" in rp or "all" in rp or str(procedure).lower() in rp):
        return True
    jv = (cfg.get("render") or {}).get("shader_realista")
    if jv is not None and str(jv).strip().lower() != "auto":
        return _bool(jv)
    return procedure in PROCS_DEFECTO


def mat_estructura(s):
    return float(MAT.get(s.get("kind"), 10))


def mat_tejido(tissue):
    """Grasa procedural (diseccion) = 3; mallas con color propio (anastomosis, drills) = serosa 7."""
    return 3.0 if float(getattr(tissue, "procedural", 1.0)) > 0.5 and not hasattr(tissue, "vertex_colors") else 7.0


REALISTA_CONTEXTO_DEFECTO = {"higado": [0.52, 0.20, 0.15], "lecho": [0.664, 0.408, 0.36], "grasa_oro": [1.00, 0.80, 0.52],
                             "arteria": [0.62, 0.14, 0.10], "arteria_rim": 0.2, "conducto": [0.70, 0.66, 0.50],
                             "grasa_cuello": [0.84, 0.50, 0.26], "cuello_c": [0.058, 0.033, 0.014], "cuello_r_m": 0.010}


def uniforms_contexto(cfg):
    """1.3.60 (Anat §2): uniforms de color del shader realista con el contexto encendido; {} sin contexto (col_ctx = 0:
    formulas de 1.3.54 tal cual). La placa/lecho (kind nogo, material 1) usa el color de lecho (higado mas palido)."""
    if not cfg.get("contexto_activo"):
        return {}
    rc = {**REALISTA_CONTEXTO_DEFECTO, **(cfg.get("realista_contexto") or {})}
    v = (cfg.get("contexto_cfg") or {}).get("vesicula_color_efectivo")
    if v is None:
        from .contexto import vesicula_color
        v = vesicula_color(cfg.get("contexto_cfg") or {})
    f3 = lambda q: np.asarray(q, np.float32)
    return {"col_ctx": 1.0, "cx_hig": f3(rc["lecho"]), "cx_oro": f3(rc["grasa_oro"]), "cx_art": f3(rc["arteria"]),
            "cx_art_rim": float(rc["arteria_rim"]), "cx_con": f3(rc["conducto"]), "cx_ves_a": f3(v["a"]), "cx_ves_b": f3(v["b"]),
            "cx_ves_rosa": f3(v["rosa"]), "cx_ves_fina": f3(v["pared_fina"]), "cx_ves_sss": f3(v["sss"]),
            "cx_rosa_f": float(v["rosa_frac"]), "cx_fina_f": float(v["pared_fina_frac"]), "cx_cuello_c": f3(rc["cuello_c"]),
            "cx_cuello_col": f3(rc["grasa_cuello"]), "cx_cuello_r": float(rc["cuello_r_m"])}


def segmentos(structures, max_seg=MAX_SEG):
    """Capsulas de las estructuras para la oclusion de contacto: A=(xyz, radio), B=(xyz, indice de estructura)."""
    A = np.zeros((max_seg, 4), np.float32); B = np.zeros((max_seg, 4), np.float32); B[:, 3] = -99.0
    k = 0
    for i, s in enumerate(structures):
        p = np.asarray(s["pts"], float)
        rr = s.get("radii")                    # 1.3.60: radio variable -> radio medio del segmento
        for j, (a, b) in enumerate(zip(p[:-1], p[1:])):
            if k >= max_seg:
                break
            r_ = float(s["radius"]) if rr is None else 0.5 * (float(rr[j]) + float(rr[j + 1]))
            A[k, :3] = a; A[k, 3] = r_; B[k, :3] = b; B[k, 3] = float(i); k += 1
    return k, A, B


# ------------------------------------------------------------------ GLSL
A_VS_IN = "in float blood;"
A_VS_MAIN = "vb = blood;"
A_FS_IN = "in float vb;"
A_FS_MAIN = "void main(){"
A_FS_BASE = "  base = mix(base, vec3(0.42, 0.02, 0.03), clamp(vb, 0.0, 1.0));"
A_FS_AMB = "  vec3 c = (base * wrap + sss) * att + vec3(spec) * att + base * 0.04;"
A_POST_TONE = "  s = s / (1.0 + s * 0.35); s = pow(s, vec3(0.95));"

GLSL_FUN = """uniform float real_on; uniform float mid; uniform float self_id; uniform float use_rest; uniform int nseg;
uniform vec4 segA[%(N)d]; uniform vec4 segB[%(N)d];
uniform float col_ctx; uniform vec3 cx_hig; uniform vec3 cx_oro; uniform vec3 cx_art; uniform float cx_art_rim; uniform vec3 cx_con;
uniform vec3 cx_ves_a; uniform vec3 cx_ves_b; uniform vec3 cx_ves_rosa; uniform vec3 cx_ves_fina; uniform vec3 cx_ves_sss;
uniform float cx_rosa_f; uniform float cx_fina_f; uniform vec3 cx_cuello_c; uniform vec3 cx_cuello_col; uniform float cx_cuello_r;
vec3 rh3(vec3 p){ p = vec3(dot(p, vec3(127.1, 311.7, 74.7)), dot(p, vec3(269.5, 183.3, 246.1)), dot(p, vec3(113.5, 271.9, 124.6)));
  return fract(sin(p) * 43758.5453); }
vec3 rcellv(vec3 p, out vec3 rv){                // celular 3D: (F1, F2, id de celda); rv = vector al centro mas cercano
  vec3 i = floor(p), f = fract(p); float F1 = 9.0, F2 = 9.0, id = 0.0; rv = vec3(0.0);
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec3 g = vec3(x, y, z); vec3 r = g + rh3(i + g) * 0.8 + 0.1 - f; float d = dot(r, r);
    if (d < F1) { F2 = F1; F1 = d; id = h(i + g); rv = r; } else if (d < F2) { F2 = d; } }
  return vec3(sqrt(F1), sqrt(F2), id); }
vec3 rcell(vec3 p){ vec3 rv; return rcellv(p, rv); }
float rridge(vec3 p){ return 1.0 - abs(noise(p) * 2.0 - 1.0); }
float rvasos(vec3 p){                            // capilares ramificados: crestas de ruido con domain warping
  vec3 q = p + vec3(noise(p * 0.6), noise(p * 0.6 + 5.2), noise(p * 0.6 + 9.1)) * 1.6;
  float v = pow(rridge(q), 42.0) + 0.8 * pow(rridge(q * 2.3 + 3.1), 56.0) + 0.6 * pow(rridge(q * 5.2 + 7.7), 70.0);
  v *= smoothstep(0.25, 0.65, noise(p * 0.45 + 11.0));     // los capilares aparecen y se pierden (no malla uniforme)
  return clamp(v, 0.0, 1.0); }
float rggx(float ndh, float a){ float a2 = a * a; float d = ndh * ndh * (a2 - 1.0) + 1.0; return a2 / (3.14159 * d * d); }
vec3 rgradf(vec3 q){                             // gradiente de fbm por diferencias centrales (en espacio de objeto)
  const float e = 0.12;
  return vec3(fbm(q + vec3(e, 0, 0)) - fbm(q - vec3(e, 0, 0)), fbm(q + vec3(0, e, 0)) - fbm(q - vec3(0, e, 0)),
              fbm(q + vec3(0, 0, e)) - fbm(q - vec3(0, 0, e))) / (2.0 * e); }
vec3 rperturb(vec3 n, vec3 g){ return normalize(n - (g - n * dot(g, n))); }
float rcontacto(vec3 p){                         // oclusion de contacto con las capsulas de las estructuras
  float occ = 0.0;
  for (int i = 0; i < %(N)d; i++) { if (i >= nseg) break; if (abs(segB[i].w - self_id) < 0.5) continue;
    vec3 a = segA[i].xyz, ab = segB[i].xyz - a; float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    float r = segA[i].w; float gap = max(length(p - (a + ab * t)) - r, 0.0);
    occ = max(occ, exp(-gap / (0.8 * r + 0.0010))); }
  return occ; }
""" % {"N": MAX_SEG}

GLSL_MAT = """  float rS = 0.08, kS = 1.0, rB = 0.40, kB = 0.3, wrapK = 0.35, sssK = 0.3, rimK = 0.0, aoK = 1.0;
  vec3 sssT = vec3(1.0, 0.35, 0.25), rimC = vec3(1.0);
  float hgt = 0.0; vec3 ng = normalize(wn); if (dot(ng, V) < 0.0) ng = -ng;
  bool RL = real_on > 0.5 && mid > 0.5;
  if (RL) {                                      // 1.3.54: firma visual por material (shader realista)
    vec3 P = use_rest > 0.5 ? vrr : wp;
    int m = int(mid + 0.5);
    if (m == 3) {                                // grasa: globulos adiposos amarillo-dorados + surcos + capilares
      vec3 Pw = P + vec3(noise(P * 160.0), noise(P * 160.0 + 3.7), noise(P * 160.0 + 8.1)) * 0.0022;
      vec3 r1, r2; vec3 c1 = rcellv(Pw * 260.0, r1); vec3 c2 = rcellv(P * 75.0 + 7.3, r2);
      float surco = smoothstep(0.0, 0.30, c1.y - c1.x); float lobulo = smoothstep(0.0, 0.35, c2.y - c2.x);
      float dome = sqrt(max(1.0 - c1.x * c1.x * 1.3, 0.04)); float dome2 = sqrt(max(1.0 - c2.x * c2.x * 1.1, 0.09));
      // relieve ANALITICO de los globulos (gradiente de la cupula hacia su centro: sin escalones de dFdx)
      vec3 gr = r1 * (0.0016 * 1.3 * 260.0 / dome) * surco + r2 * (0.0012 * 1.1 * 75.0 / dome2);
      vec3 nb0 = procedural > 0.5 ? n : ng; n = normalize(nb0 - (gr - nb0 * dot(gr, nb0)));
      vec3 gold = vc * (col_ctx > 0.5 ? cx_oro : vec3(1.00, 0.95, 0.74)) + vec3(0.02, 0.015, 0.0);
      base = gold * (0.80 + 0.30 * c1.z) * mix(0.80, 1.0, surco) * mix(0.86, 1.0, lobulo) * (0.86 + 0.24 * fbm(P * 45.0));
      base = mix(base, vec3(1.0, 0.90, 0.62), 0.12 * dome);
      float cap = rvasos(P * 95.0); base = mix(base, vec3(0.70, 0.16, 0.10), cap * 0.50);
      if (col_ctx > 0.5) {                       // 1.3.60 (contexto): grasa naranja alrededor del cuello vesicular
        float kc = 1.0 - smoothstep(0.35 * cx_cuello_r, cx_cuello_r, length(P - cx_cuello_c));
        base = mix(base, cx_cuello_col * (0.82 + 0.30 * c1.z) * mix(0.80, 1.0, surco), kc * 0.75);
      }
      rS = 0.080; kS = 2.4; rB = 0.30; kB = 0.8; wrapK = 0.55; sssK = 0.60; sssT = vec3(1.0, 0.60, 0.20);
    } else if (m == 1) {                         // higado / lecho: parenquima rojo-marron oscuro, microlobulillos
      vec3 c1 = rcell(P * 300.0); float lob = smoothstep(0.0, 0.25, c1.y - c1.x);
      base = (col_ctx > 0.5 ? cx_hig : vec3(0.40, 0.085, 0.060)) * (0.80 + 0.30 * lob) * (0.9 + 0.2 * fbm(P * 60.0));
      rS = 0.055; kS = 1.8; rB = 0.30; kB = 0.6; wrapK = 0.25; sssK = 0.35; sssT = vec3(0.9, 0.18, 0.10);
      n = rperturb(ng, rgradf(P * 40.0) * 0.30 + rgradf(P * 300.0) * 0.05);
    } else if (m == 2) {                         // vesicula: verde oliva / rosado traslucido + capilares
      float t = fbm(P * 70.0);
      if (col_ctx > 0.5) {                       // 1.3.60 (contexto): gris perla rosado (Anat; contexto_vesicula_color)
        base = mix(cx_ves_a, cx_ves_b, t);
        base = mix(base, cx_ves_rosa, cx_rosa_f * fbm(P * 35.0 + 3.0));
        float fz = smoothstep(1.0 - cx_fina_f - 0.06, 1.0 - cx_fina_f + 0.06, fbm(P * 22.0 + 7.0));
        base = mix(base, cx_ves_fina, fz * 0.85);          // pared fina verde-azulada (<= cx_fina_f del area)
      } else {
      base = mix(vec3(0.26, 0.44, 0.18), vec3(0.46, 0.52, 0.30), t);
      base = mix(base, vec3(0.62, 0.46, 0.40), 0.30 * fbm(P * 35.0 + 3.0));
      }
      float cap = rvasos(P * 230.0); float cap2 = rvasos(P * 520.0 + 4.0) * 0.7;
      base = mix(base, vec3(0.58, 0.12, 0.16), clamp(cap * 0.70 + cap2 * 0.45, 0.0, 0.80));
      rS = 0.060; kS = 2.2; rB = 0.30; kB = 1.4; wrapK = 0.55; sssK = 0.85; sssT = col_ctx > 0.5 ? cx_ves_sss : vec3(0.55, 1.0, 0.30);
      n = rperturb(ng, rgradf(P * 45.0) * 0.38);   // abombamientos suaves de la pared tensa (brillos humedos)
    } else if (m == 4) {                         // conducto biliar: verde-amarillento, brillo tubular, silueta
      base = mix(col_ctx > 0.5 ? cx_con : vec3(0.55, 0.64, 0.30), vc, 0.25) * (0.9 + 0.15 * fbm(P * 150.0));
      float cap = rvasos(P * 200.0); base = mix(base, vec3(0.62, 0.16, 0.16), cap * 0.40);
      rS = 0.045; kS = 1.5; rB = 0.30; kB = 0.3; wrapK = 0.45; sssK = 0.70; sssT = vec3(0.80, 1.0, 0.35);
      rimK = 0.45; rimC = vec3(0.85, 1.0, 0.55); n = rperturb(ng, rgradf(P * 120.0) * 0.15);
    } else if (m == 5) {                         // arteria: rojo arterial vivo + silueta
      base = (col_ctx > 0.5 ? cx_art : vec3(0.80, 0.15, 0.13)) * (0.9 + 0.15 * fbm(P * 160.0));
      rS = 0.045; kS = 1.5; rB = 0.30; kB = 0.3; wrapK = 0.40; sssK = 0.55; sssT = vec3(1.0, 0.30, 0.25);
      rimK = col_ctx > 0.5 ? cx_art_rim : 0.45; rimC = vec3(1.0, 0.45, 0.40); n = ng;
    } else if (m == 6) {                         // vena: azul-violaceo profundo
      base = vec3(0.22, 0.11, 0.30) * (0.9 + 0.15 * fbm(P * 120.0));
      rS = 0.055; kS = 1.3; wrapK = 0.35; sssK = 0.40; sssT = vec3(0.6, 0.3, 0.9); rimK = 0.30; rimC = vec3(0.55, 0.40, 0.85); n = ng;
    } else if (m == 7 || m == 8) {               // serosa intestinal / peritoneo: rosa salmon + vasos subserosos
      base = (m == 7 ? vec3(0.86, 0.56, 0.50) : vec3(0.88, 0.70, 0.66)) * (0.90 + 0.14 * fbm(P * 80.0));
      float cap = rvasos(P * 90.0); base = mix(base, vec3(0.62, 0.13, 0.18), cap * 0.60);
      rS = 0.065; kS = 1.5; rB = 0.32; kB = 0.6; wrapK = 0.45; sssK = 0.55; sssT = vec3(1.0, 0.40, 0.35);
      n = rperturb(ng, rgradf(P * 50.0) * 0.30);
    } else {                                     // didactico (referencias R4U...): conserva su color, humedo
      base = vc; rS = 0.08; kS = 0.9; wrapK = 0.35; sssK = 0.2; n = ng;
    }
  }
"""

GLSL_SHADE = """  if (RL) {                                      // 1.3.54: iluminacion realista (doble lobulo + SSS + AO)
    float ndlR = dot(n, L); float ndlP = max(ndlR, 0.0);
    float wrapR = max((ndlR + wrapK) / (1.0 + wrapK), 0.0);
    float ndv = clamp(dot(n, V), 0.0, 1.0);
    vec3 Hh = normalize(L + V); float ndhR = clamp(dot(n, Hh), 0.0, 1.0);
    float Fr = 0.05 + 0.95 * pow(1.0 - clamp(dot(Hh, V), 0.0, 1.0), 5.0);
    float s1 = rggx(ndhR, rS) * Fr * ndlP * kS * 0.32;           // lobulo nitido: pelicula serosa
    float s2 = rggx(ndhR, rB) * Fr * ndlP * kB * 1.6;             // lobulo ancho: brillo difuso humedo
    vec3 sssC = base * sssT * ((wrapR - ndlP) * sssK + pow(1.0 - ndv, 2.0) * sssK * 0.30);
    vec3 ngc = normalize(wn); if (dot(ngc, V) < 0.0) ngc = -ngc;
    vec3 dx = dFdx(wp), dy = dFdy(wp);
    float curv = (dot(dFdx(ngc), dx) + dot(dFdy(ngc), dy)) / max(dot(dx, dx) + dot(dy, dy), 1e-14);
    float cav = 1.0 - 0.40 * smoothstep(20.0, 450.0, -curv);      // pliegues/cortes (curvatura concava, 1/m)
    cav *= 1.0 - 0.58 * rcontacto(wp) * aoK;                       // contacto entre estructuras y lecho
    /*AO_EXTRA*/
    float attR = min(att * 1.10, 3.5);
    vec3 amb = base * vec3(0.085, 0.040, 0.032) * cav;             // rebote rojizo de la cavidad abdominal
    vec3 rim = rimC * base * pow(1.0 - ndv, 2.5) * rimK * attR;
    c = (base * wrapR + sssC) * attR * cav + vec3(s1 + s2) * attR * mix(1.0, cav, 0.6) + amb + rim;
  }
"""

GLSL_POST_FUN = """vec3 aces(vec3 x){ return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
"""
GLSL_POST_TONE = """  if (real_on > 0.5) {                           // 1.3.54: tone-mapping filmico ACES + vineta optica sutil
    s = aces(s * 0.85); float lu = dot(s, vec3(0.299, 0.587, 0.114)); s = max(mix(vec3(lu), s, 1.10), 0.0);
    v *= 1.0 - 0.22 * smoothstep(0.30, 1.0, rr);
  } else {
""" + A_POST_TONE + """
  }"""


def inject_vs(vs):
    assert vs.count(A_VS_IN) == 1 and vs.count(A_VS_MAIN) == 1, "VS_MESH cambio: revisar shader_realista"
    return vs.replace(A_VS_IN, A_VS_IN + " in vec3 rp_r; out vec3 vrr;").replace(A_VS_MAIN, A_VS_MAIN + " vrr = rp_r;")


def inject_fs(fs):
    """FS_MESH (o variante sin sombra con efectos render_d) -> realista. Solo inserta: las anclas siguen unicas."""
    for a in (A_FS_IN, A_FS_MAIN, A_FS_BASE, A_FS_AMB):
        assert fs.count(a) == 1, "FS_MESH cambio: revisar shader_realista (%s)" % a
    head, sep, tail = fs.partition(A_FS_MAIN)
    head = head.replace(A_FS_IN, A_FS_IN + " in vec3 vrr;")
    tail = tail.replace(A_FS_BASE, GLSL_MAT + A_FS_BASE).replace(A_FS_AMB, A_FS_AMB + "\n" + GLSL_SHADE.rstrip("\n"))
    return head + GLSL_FUN + sep + tail


A_AO_EXTRA = "/*AO_EXTRA*/"


def con_ao(fs):
    """render_d.ao activo: el volumen de AO (aof) tambien oscurece el sombreado realista."""
    return fs.replace(A_AO_EXTRA, "cav *= aof;                                                    // F3a AO (render_d.ao)", 1)


GLSL_VASO_UNI = "uniform vec4 segS[%(N)d]; uniform float vaso_on;" % {"N": MAX_SEG}
GLSL_VASO = """  if (vaso_on > 0.5 && real_on > 0.5) {         // 1.3.61 F2: segS = (sealed, charred, r/r0, cut) por capsula
    float bestd = 1e9; vec4 sS = vec4(0.0); float halo = 0.0;
    for (int i = 0; i < %(N)d; i++) { if (i >= nseg) break;
      vec4 q = segS[i]; if (q.x < 0.01 && q.y < 0.01) continue;
      vec3 a = segA[i].xyz, ab = segB[i].xyz - a; float t = clamp(dot(wp - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
      float d = length(wp - (a + ab * t));
      if (abs(segB[i].w - self_id) < 0.5) { if (d < bestd) { bestd = d; sS = q; } }
      else { float r = max(segA[i].w, 0.0005); halo = max(halo, q.x * (1.0 - smoothstep(r, r + 0.003, d))); }
    }
    if (bestd < 1e8) {                            // VesselSegment.color(): rojo -> blanco (sellado) -> carbon
      vec3 cs = mix(vec3(0.72, 0.10, 0.10), vec3(0.93, 0.90, 0.86), sS.x); cs = mix(cs, vec3(0.12, 0.10, 0.09), sS.y);
      base = mix(base, cs * (0.90 + 0.15 * fbm(wp * 160.0)), clamp(max(sS.x, sS.y), 0.0, 1.0));
    }
    base = mix(base, vec3(0.88, 0.85, 0.80), 0.45 * halo);   // halo blanqueado <= 3 mm alrededor del sello
  }
""" % {"N": MAX_SEG}
A_SEG_UNI = "uniform vec4 segA[%(N)d]; uniform vec4 segB[%(N)d];" % {"N": MAX_SEG}


def inject_vaso(fs):
    """1.3.61 F2 (solo con vaso_proc.on): sobre el FS ya realista, color del sello por capsula (segS) y halo blanqueado."""
    assert fs.count(A_SEG_UNI) == 1 and fs.count(A_FS_BASE) == 1, "FS realista cambio: revisar inject_vaso"
    return fs.replace(A_SEG_UNI, A_SEG_UNI + " " + GLSL_VASO_UNI).replace(A_FS_BASE, GLSL_VASO + A_FS_BASE)


def inject_post(fs_post):
    assert fs_post.count(A_POST_TONE) == 1 and fs_post.count(A_FS_MAIN) == 1, "FS_POST cambio: revisar shader_realista"
    head, sep, tail = fs_post.partition(A_FS_MAIN)
    head = head.replace("#version 330\n", "#version 330\nuniform float real_on;\n", 1)
    return head + GLSL_POST_FUN + sep + tail.replace(A_POST_TONE, GLSL_POST_TONE)


def perfil_174_visual(fs, cfg):
    """1.3.74 (Anat P1-7 y P2-3), solo con perfil_174 (contexto_cfg.perfil_174_visual): globulos/lobulos de grasa mas pequenos
    (Pw*260 -> 420, P*75 -> 110) y especular de la vesicula ~30 % menor (kS 2,2 -> 1,55; kB 1,4 -> 0,98). Sin el perfil
    devuelve el mismo texto."""
    if not (cfg.get("contexto_cfg") or {}).get("perfil_174_visual"):
        return fs
    for a, b in (("rcellv(Pw * 260.0, r1)", "rcellv(Pw * 420.0, r1)"), ("rcellv(P * 75.0 + 7.3, r2)", "rcellv(P * 110.0 + 7.3, r2)"),
                 ("0.0016 * 1.3 * 260.0 / dome", "0.0016 * 1.3 * 420.0 / dome"), ("0.0012 * 1.1 * 75.0 / dome2", "0.0012 * 1.1 * 110.0 / dome2"),
                 ("rS = 0.060; kS = 2.2; rB = 0.30; kB = 1.4;", "rS = 0.060; kS = 1.55; rB = 0.30; kB = 0.98;")):
        if a in fs:
            fs = fs.replace(a, b)
    return fs
