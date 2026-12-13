"""Oclusion de la pinza REAL sobre el tejido virtual (rama feat/oclusion-pinza, sobre v1.3.35). APROXIMADO.

Problema (sesion de Oswaldo, 16 nov 2026): la imagen de la camara se dibuja como FONDO sin profundidad y el tejido
virtual se pinta encima de TODOS sus pixeles; la pinza real solo existe como pixeles del fondo, asi que el modelo 3D
siempre queda "entre la pinza y el ojo", aunque la punta real este delante.

Solucion: por cada pinza REAL seguida (no raton, no guion) se dibuja un "oclusor" invisible con la geometria estimada
del instrumento (vastago desde la punta hacia la entrada real en la imagen + capsula de mordazas), algo dilatado, en un
FBO propio (alfa con borde suave + profundidad). En el postproceso, donde el oclusor esta MAS CERCA de la camara que la
escena virtual se muestran los pixeles de la camara (la pinza real); donde el tejido queda delante (punta dentro del
tejido) el tejido la tapa. La pinza VIRTUAL de esas manos no se dibuja (se ve la real; su sombra virtual se conserva).
Con la tecla x (o enabled: false) no hay oclusor (1.3.56: la pinza virtual ya no existe). Coste: 1 pasada pequena (~300 triangulos) + 3 lecturas de textura en el post; CPU ~0,2 ms.

Config (config.yaml):
  oclusion_pinza:
    enabled: true          # tecla x lo alterna en vivo
    radio_mm: 2.5          # radio del vastago real (5 mm)
    dilatacion: 2.5        # x radio (1.3.56: 2.5; antes 1.5): margen para el error de pose/profundidad
    mordaza_abierta_mm: 6  # radio de la capsula de mordazas abierta / cerrada
    mordaza_cerrada_mm: 3.5
    punta_extra_mm: 5      # la punta real se extiende mas alla del punto medio de las cintas
    sin_eje_mm: 25         # sin eje fiable (trocar fijo): solo este tramo de vastago
    borde: 0.35            # suavizado del borde (|n.v|; 0 = duro)
    solo_pixeles_pinza: true  # 1.3.56: dentro del oclusor solo pixeles oscuros/saturados (pinza), nunca la hoja blanca
    profundidad: false     # 1.3.56: false = pinza real siempre delante (sin 'punta dentro del tejido')
    banda_mm: 2.0          # transicion suave de profundidad tejido/pinza (contacto)
    max_dentro_mm: 25      # con tracking.depth: profundidad maxima de la punta bajo la superficie
"""
import numpy as np

OCC_DEFAULTS = {"enabled": True, "radio_mm": 2.5, "dilatacion": 2.5, "mordaza_abierta_mm": 6.0,
                "mordaza_cerrada_mm": 3.5, "punta_extra_mm": 5.0, "sin_eje_mm": 25.0, "borde": 0.35, "banda_mm": 2.0,
                "max_dentro_mm": 25.0, "solo_pixeles_pinza": True, "profundidad": False,
                "umbral_oscuro": 0.70, "umbral_saturacion": 0.22}

# 1.3.56 (Oswaldo, 13 dic 2026: "sigo viendo las pinzas virtuales y deforman el modelo"): la sesion 12:55-12:57 dibujo
# CERO pinzas virtuales (pinza_virtual_frames_dibujadas = {}); lo que se veia era ESTE oclusor: una capsula geometrica
# (radio 2,5 mm x 1,5, punta +5 mm, desplazada de la pinza real por el error de pose/eje) que dejaba ver la camara
# ENTERA dentro de la capsula. Bajo la almohadilla virtual la camara ve la hoja BLANCA -> un "tubo blanco" con extremo
# redondeado pegado a la pinza real, y con la punta estimada dentro del tejido (punta_dentro_tejido 70-94 % de los
# frames) la banda de profundidad le dibujaba un borde -> parecia una pinza virtual hundiendo/deformando el modelo
# (el drill no tiene fisica: la deformacion era solo visual).
# Ahora (solo_pixeles_pinza): dentro de la capsula solo se muestran los pixeles de camara que PARECEN pinza (oscuros
# respecto a la hoja o saturados = funda de color); la hoja blanca vuelve a quedar tapada por el tejido. Como un
# oclusor ancho ya no deja "tubos", la dilatacion sube a 2,5 (cubre el desfase de pose). profundidad: false (defecto)
# = la pinza real siempre delante del tejido (la profundidad monocular no es fiable); true = comportamiento 1.3.35.


def fondo_vref(frame_bgr):
    """Brillo de referencia del fondo real (hoja/placa) en [0,1]: percentil 75 del canal maximo, submuestreado.
    La hoja ocupa la mayor parte de la imagen de la caja; la pinza y los ArUco son minoria (oscuros)."""
    try:
        f = np.asarray(frame_bgr)[::8, ::8]
        v = f.max(axis=2) if f.ndim == 3 else f
        return float(np.clip(np.percentile(v, 75) / 255.0, 0.15, 1.0))
    except Exception:  # noqa
        return 0.7


def pixel_pinza(bgr, vref, umbral_oscuro=0.70, umbral_saturacion=0.22):
    """Version NumPy de la compuerta del shader (para pruebas y diagnostico): peso [0,1] de 'pixel de pinza real'."""
    c = np.asarray(bgr, float) / 255.0
    v = c.max(axis=-1); mn = c.min(axis=-1); s = (v - mn) / np.maximum(v, 1e-3)
    def ss(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0); return t * t * (3 - 2 * t)
    dark = 1.0 - ss(umbral_oscuro * vref, (umbral_oscuro + 0.1) * vref, v)
    sat = ss(umbral_saturacion, umbral_saturacion + 0.1, s)
    return np.maximum(dark, sat)


def occ_cfg(v):
    """config.yaml oclusion_pinza: bool o dict -> dict completo (valores fuera de rango -> defecto)."""
    out = dict(OCC_DEFAULTS)
    if isinstance(v, bool):
        out["enabled"] = v
    elif isinstance(v, dict):
        for k, d in OCC_DEFAULTS.items():
            if k not in v:
                continue
            x = v[k]
            if isinstance(d, bool):
                out[k] = x if isinstance(x, bool) else str(x).strip().lower() in ("1", "true", "yes", "si", "on")
            else:
                try:
                    x = float(x)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(x) and x >= 0:
                    out[k] = x
    return out


def occluder_specs(tools, cfg):
    """[(pts, radio, seg, anillos)] para tubes_fast: solo herramientas con 'occ' True. Unidades m (mundo del tejido).
    Cada pinza: capsula de mordazas (punta_extra por delante del punto medio de las cintas hasta 12 mm atras) y vastago
    hasta 'len' (eje desde la imagen) o solo sin_eje_mm (eje de trocar fijo: no sabemos por donde entra la real)."""
    specs = []
    for tl in tools:
        if not tl.get("occ"):
            continue
        p = np.asarray(tl.get("occ_pos", tl["pos"]), float); ax = np.asarray(tl["axis"], float)
        n = float(np.linalg.norm(ax))
        if not np.all(np.isfinite(p)) or n < 1e-9:
            continue
        ax = ax / n
        r = cfg["radio_mm"] * cfg["dilatacion"] / 1000.0
        L = float(np.clip(tl.get("len", 0.12), 0.012, 0.40)) if tl.get("occ_eje", True) else cfg["sin_eje_mm"] / 1000.0
        rj = (cfg["mordaza_abierta_mm"] if tl.get("jaw") == "ABIERTA" else cfg["mordaza_cerrada_mm"]) / 1000.0
        ext = cfg["punta_extra_mm"] / 1000.0
        specs.append(([p - ax * ext, p + ax * 0.012], max(rj, r), 12, 2))
        specs.append(([p + ax * 0.008, p + ax * max(L, 0.012)], r, 12, 2))
    return specs


VS_OCC = """#version 330
uniform mat4 mvp; in vec3 pos; in vec3 nrm; out vec3 wp; out vec3 wn;
void main(){ wp = pos; wn = nrm; gl_Position = mvp * vec4(pos, 1.0); }"""
FS_OCC = """#version 330
uniform vec3 eye; uniform float borde; in vec3 wp; in vec3 wn; out vec4 o;
void main(){ float c = abs(dot(normalize(wn), normalize(eye - wp)));
  o = vec4(borde > 0.0 ? smoothstep(0.0, borde, c) : 1.0, 0.0, 0.0, 1.0); }"""


def post_with_occlusion(fs_post):
    """FS_POST + mezcla con la camara donde el oclusor (pinza real) esta delante de la escena virtual. Se mezcla
    ANTES del tonemapping: la pinza real recibe el mismo tonemapping que el fondo de camara (mismo aspecto).
    La profundidad de la escena se lee con sampler2DShadow (dep_sh): dep_tex tiene compare_func '<=' (moderngl por
    defecto) y leerla como sampler2D no es fiable. Dos comparaciones (+-banda en metros) = transicion suave al contacto."""
    head = ("uniform sampler2D cam; uniform sampler2D occ_a; uniform sampler2D occ_d; uniform sampler2DShadow dep_sh;"
            " uniform float dim; uniform float banda; uniform float occ_vref; uniform float occ_gate; uniform float occ_depth;\n"
            "float occ_peso(vec3 c){ float v = max(c.r, max(c.g, c.b)); float mn = min(c.r, min(c.g, c.b));\n"
            "  float s_ = (v - mn) / max(v, 1e-3);\n"
            "  float dk = 1.0 - smoothstep(" + f"{OCC_DEFAULTS['umbral_oscuro']:.3f}" + " * occ_vref, " + f"{OCC_DEFAULTS['umbral_oscuro'] + 0.1:.3f}" + " * occ_vref, v);\n"
            "  float st = smoothstep(" + f"{OCC_DEFAULTS['umbral_saturacion']:.3f}, {OCC_DEFAULTS['umbral_saturacion'] + 0.1:.3f}" + ", s_);\n"
            "  return max(dk, st); }\n"
            "float ndc(float z){ return (zfar - znear * zfar / z) / (zfar - znear); }\n"
            "in vec2 uv; out vec4 o;")
    src = fs_post.replace("in vec2 uv; out vec4 o;", head, 1)
    mix_ = ("  s /= wsum;\n"
            "  float oa = texture(occ_a, suv).r;\n"
            "  if (oa > 0.0) { float od = texture(occ_d, suv).r;\n"
            "    if (od < 1.0) { float zo = lin(od);\n"
            "      float w_ = 0.5 * (texture(dep_sh, vec3(suv, ndc(max(zo - banda, znear)))) + texture(dep_sh, vec3(suv, ndc(zo + banda))));\n"
            "      if (occ_depth < 0.5) w_ = 1.0;\n"
            "      vec3 cc = texture(cam, vec2(suv.x, 1.0 - suv.y)).bgr;\n"
            "      float g_ = occ_gate > 0.5 ? occ_peso(cc) : 1.0;\n"
            "      s = mix(s, cc * dim, oa * w_ * g_); } }\n")
    assert "  s /= wsum;\n" in src
    return src.replace("  s /= wsum;\n", mix_, 1)
