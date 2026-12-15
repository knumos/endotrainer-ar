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
    excluir_aruco: false   # 1.3.69: proyecta los 4 cuadros ArUco con la pose actual, los ensancha aruco_dilat_mm y pone a 0 el peso del oclusor dentro
                           #   (los cuadros negros de la hoja pasaban el filtro 'pixel oscuro' y se veian a traves del modelo); ademas acorta la capsula
                           #   del vastago a la parte que esta sobre el tejido/contexto (+ vastago_margen_mm). La colecistectomia con contexto la enciende.
    aruco_dilat_mm: 1.5
    vastago_margen_mm: 10
    # 1.3.71 (todas APAGADAS = 1.3.70 bit a bit; el perfil opt-in perfil_171 las enciende con el contexto):
    region_sin_contexto: false  # el vastago se recorta al campo de diseccion (scene.X), SIN la caja del contexto (30 x 24 cm: mas que la hoja)
    sin_eje_sin_vastago: false  # sin eje en la imagen (occ_eje False) no se dibuja el tramo de vastago del trocar virtual: solo las mordazas
    nucleo_oscuro: false        # la compuerta 'pixel oscuro' solo cuenta en un nucleo estrecho (nucleo_frac x radio_mm) sobre mordazas/vastago;
    nucleo_frac: 1.1            #   en el halo ancho solo pasan pixeles saturados (fundas). Umbral oscuro del nucleo: umbral_oscuro_nucleo x vref
    umbral_oscuro_nucleo: 0.45  #   (la sombra de la pinza sobre la hoja blanca ya no pasa como metal)
    nucleo_solo_mordaza: false  # 1.3.72: el nucleo estrecho solo en mordazas/punta; el vastago vuelve a la regla normal (umbral_oscuro 0.70, halo ancho)
    aruco_2d: false             # los cuadros ArUco excluidos salen de las esquinas 2D DETECTADAS (cache por id aruco_2d_cache_s), ensanchadas
    aruco_2d_dilat: 0.25        #   aruco_2d_dilat (fraccion del lado) y alargadas aruco_2d_etiqueta hacia el texto 'id N' impreso encima;
    aruco_2d_etiqueta: 0.3      #   los ids sin deteccion reciente usan la proyeccion 3D de siempre
    aruco_2d_cache_s: 3.0
"""
import numpy as np

OCC_DEFAULTS = {"enabled": True, "radio_mm": 2.5, "dilatacion": 2.5, "mordaza_abierta_mm": 6.0,
                "mordaza_cerrada_mm": 3.5, "punta_extra_mm": 5.0, "sin_eje_mm": 25.0, "borde": 0.35, "banda_mm": 2.0,
                "max_dentro_mm": 25.0, "solo_pixeles_pinza": True, "profundidad": False,
                "umbral_oscuro": 0.70, "umbral_saturacion": 0.22,
                "excluir_aruco": False, "aruco_dilat_mm": 1.5, "vastago_margen_mm": 10.0,
                "region_sin_contexto": False, "sin_eje_sin_vastago": False, "nucleo_oscuro": False, "nucleo_frac": 1.1,
                "umbral_oscuro_nucleo": 0.45, "nucleo_solo_mordaza": False, "aruco_2d": False, "aruco_2d_dilat": 0.25, "aruco_2d_etiqueta": 0.3, "aruco_2d_cache_s": 3.0}
# 1.3.71: lo que enciende el perfil opt-in perfil_171 (una clave explicita de oclusion_pinza manda)
OCC_PERFIL_171 = {"region_sin_contexto": True, "sin_eje_sin_vastago": True, "nucleo_oscuro": True, "aruco_2d": True}
# 1.3.72 (prueba en vivo: 'casi no se ven los vastagos'): lo que enciende perfil_172 encima de perfil_171. El nucleo estrecho (1.1 x radio,
# umbral 0.45) dejaba fuera el vastago real con cualquier error de eje; sin eje de imagen no habia vastago. Ahora: nucleo solo en mordazas
# (mas ancho y menos estricto), vastago con la regla normal y, con eje de trocar, un vastago corto (sin_eje_mm) en vez de ninguno.
OCC_PERFIL_172 = {"nucleo_solo_mordaza": True, "nucleo_frac": 1.8, "umbral_oscuro_nucleo": 0.55, "sin_eje_sin_vastago": False}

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


def recortar_vastago(a, b, region):
    """Tramo del segmento a-b (m) que cae dentro de region = (xmin, xmax, ymin, ymax) (plano XY del mundo); None si no entra."""
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a
    t0, t1 = 0.0, 1.0
    for k, (lo, hi) in enumerate(((region[0], region[1]), (region[2], region[3]))):
        if abs(d[k]) < 1e-12:
            if a[k] < lo or a[k] > hi:
                return None
            continue
        u0, u1 = (lo - a[k]) / d[k], (hi - a[k]) / d[k]
        if u0 > u1:
            u0, u1 = u1, u0
        t0, t1 = max(t0, u0), min(t1, u1)
        if t0 > t1:
            return None
    return a + d * t0, a + d * t1


def aruco_quads_suv(scene_cfg, PV, dilat_mm=1.5):
    """(n,4,2) esquinas de los cuadros ArUco proyectadas con la pose actual (PV = P @ V, 4x4) en coordenadas 'suv' del postproceso
    (0..1, y hacia arriba), ensanchadas dilat_mm en el plano de la hoja. Cuadros detras de la camara se omiten."""
    from .ar import sheet_object_points
    m = float(scene_cfg["aruco"]["marker_mm"]) / 1000.0
    k = (m / 2 + float(dilat_mm) / 1000.0) / (m / 2)
    out = []
    for _, P in sorted(sheet_object_points(scene_cfg).items()):
        c = P.mean(0); Q = c + (P - c) * k
        h = np.concatenate([Q, np.ones((4, 1))], axis=1) @ np.asarray(PV, float).T
        if np.any(h[:, 3] <= 1e-6):
            continue
        out.append(h[:, :2] / h[:, 3:4] * 0.5 + 0.5)
    return np.asarray(out, float).reshape(-1, 4, 2)


def aruco_quads_suv_ids(scene_cfg, PV, dilat_mm=1.5):
    """1.3.71: como aruco_quads_suv pero {id: (4,2)} (para mezclar con las detecciones 2D)."""
    from .ar import sheet_object_points
    m = float(scene_cfg["aruco"]["marker_mm"]) / 1000.0
    k = (m / 2 + float(dilat_mm) / 1000.0) / (m / 2)
    out = {}
    for i, P in sorted(sheet_object_points(scene_cfg).items()):
        c = P.mean(0); Q = c + (P - c) * k
        h = np.concatenate([Q, np.ones((4, 1))], axis=1) @ np.asarray(PV, float).T
        if np.any(h[:, 3] <= 1e-6):
            continue
        out[int(i)] = h[:, :2] / h[:, 3:4] * 0.5 + 0.5
    return out


def aruco_quad_2d(c4_px, w, h, dilat=0.25, etiqueta=0.3):
    """1.3.71: esquinas 2D detectadas (TL, TR, BR, BL en pixeles de la camara) -> cuadro en 'suv' ensanchado dilat (fraccion del lado,
    respecto al centro) y alargado 'etiqueta' x lado por el borde superior del marcador (texto 'id N' impreso encima en la hoja)."""
    c = np.asarray(c4_px, float).reshape(4, 2); ctr = c.mean(0)
    Q = ctr + (c - ctr) * (1.0 + float(dilat))
    Q[0] = Q[0] + (Q[0] - Q[3]) * float(etiqueta); Q[1] = Q[1] + (Q[1] - Q[2]) * float(etiqueta)
    return np.stack([Q[:, 0] / float(w), 1.0 - Q[:, 1] / float(h)], axis=1)


def aruco_quads_mezcla(q3d, q2d):
    """1.3.71: (n,4,2) con el cuadro 2D de cada id detectado (o en cache) y el 3D proyectado para el resto (como mucho 4)."""
    ids = sorted(set(q3d) | set(q2d))
    out = [q2d[i] if i in q2d else q3d[i] for i in ids][:4]
    return np.asarray(out, float).reshape(-1, 4, 2)


def nucleo_specs(tools, cfg, region=None):
    """1.3.71 (nucleo_oscuro): capsulas ESTRECHAS (nucleo_frac x radio_mm) sobre mordazas y vastago (mismo tramo que el oclusor):
    solo dentro de ellas cuenta la compuerta 'pixel oscuro'. Nunca se dibujan en pantalla (solo una mascara del postproceso)."""
    specs = []
    r = float(cfg["radio_mm"]) * float(cfg.get("nucleo_frac", 1.1)) / 1000.0
    for tl in tools:
        if not tl.get("occ"):
            continue
        p = np.asarray(tl.get("occ_pos", tl["pos"]), float); ax = np.asarray(tl["axis"], float)
        n = float(np.linalg.norm(ax))
        if not np.all(np.isfinite(p)) or n < 1e-9:
            continue
        ax = ax / n
        ext = cfg["punta_extra_mm"] / 1000.0
        specs.append(([p - ax * ext, p + ax * 0.012], r, 10, 2))
        if cfg.get("nucleo_solo_mordaza"):
            continue                                   # 1.3.72: el vastago no entra en el nucleo (va en nucleo_vastago_specs con la regla normal)
        eje = tl.get("occ_eje", True)
        if eje is False and cfg.get("sin_eje_sin_vastago"):
            continue
        L = float(np.clip(tl.get("len", 0.12), 0.012, 0.40)) if eje else cfg["sin_eje_mm"] / 1000.0
        seg = [p + ax * 0.008, p + ax * max(L, 0.012)]
        if cfg.get("excluir_aruco") and region is not None:
            seg = recortar_vastago(seg[0], seg[1], region) or [p + ax * 0.008, p + ax * 0.012]
        specs.append((list(seg), r, 10, 2))
    return specs


def nucleo_vastago_specs(tools, cfg, region=None):
    """1.3.72 (nucleo_solo_mordaza): capsulas ANCHAS (radio_mm x dilatacion, como el oclusor) del vastago: alli la compuerta vuelve a la regla
    normal (umbral_oscuro). Solo una mascara del postproceso; nunca se dibujan."""
    specs = []
    r = float(cfg["radio_mm"]) * float(cfg["dilatacion"]) / 1000.0
    for tl in tools:
        if not tl.get("occ"):
            continue
        p = np.asarray(tl.get("occ_pos", tl["pos"]), float); ax = np.asarray(tl["axis"], float)
        n = float(np.linalg.norm(ax))
        if not np.all(np.isfinite(p)) or n < 1e-9:
            continue
        ax = ax / n
        eje = tl.get("occ_eje", True)
        if eje is False and cfg.get("sin_eje_sin_vastago"):
            continue
        L = float(np.clip(tl.get("len", 0.12), 0.012, 0.40)) if eje else cfg["sin_eje_mm"] / 1000.0
        seg = [p + ax * 0.008, p + ax * max(L, 0.012)]
        if cfg.get("excluir_aruco") and region is not None:
            seg = recortar_vastago(seg[0], seg[1], region) or [p + ax * 0.008, p + ax * 0.012]
        specs.append((list(seg), r, 10, 2))
    return specs


def occluder_specs(tools, cfg, region=None):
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
        seg = [p + ax * 0.008, p + ax * max(L, 0.012)]
        if cfg.get("excluir_aruco") and region is not None:        # 1.3.69: el vastago solo donde hay modelo debajo
            seg = recortar_vastago(seg[0], seg[1], region) or [p + ax * 0.008, p + ax * 0.012]
        rj = (cfg["mordaza_abierta_mm"] if tl.get("jaw") == "ABIERTA" else cfg["mordaza_cerrada_mm"]) / 1000.0
        ext = cfg["punta_extra_mm"] / 1000.0
        specs.append(([p - ax * ext, p + ax * 0.012], max(rj, r), 12, 2))
        if cfg.get("sin_eje_sin_vastago") and tl.get("occ_eje", True) is False:
            continue                                   # 1.3.71 (OFF): sin eje fiable no se dibuja el vastago del trocar virtual
        specs.append((list(seg), r, 12, 2))
    return specs


VS_OCC = """#version 330
uniform mat4 mvp; in vec3 pos; in vec3 nrm; out vec3 wp; out vec3 wn;
void main(){ wp = pos; wn = nrm; gl_Position = mvp * vec4(pos, 1.0); }"""
FS_OCC = """#version 330
uniform vec3 eye; uniform float borde; in vec3 wp; in vec3 wn; out vec4 o;
void main(){ float c = abs(dot(normalize(wn), normalize(eye - wp)));
  o = vec4(borde > 0.0 ? smoothstep(0.0, borde, c) : 1.0, 0.0, 0.0, 1.0); }"""
# 1.3.72 (nucleo_solo_mordaza): mascara del nucleo con valor (1.0 = mordazas, nucleo estricto; 0.5 = vastago, regla normal). Solo con la bandera.
FS_OCC_VAL = """#version 330
uniform float val; in vec3 wp; in vec3 wn; out vec4 o;
void main(){ o = vec4(val, 0.0, 0.0, 1.0); }"""


def post_with_occlusion(fs_post, aruco=False, nucleo=False, solo_mordaza=False):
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
    if aruco:                                  # 1.3.69: peso 0 dentro de los cuadros ArUco proyectados (uniform aq: n cuadros x 4 esquinas, en suv)
        fn = ("uniform vec2 aq[16]; uniform int aq_n;\n"
              "float cr2(vec2 a, vec2 b){ return a.x * b.y - a.y * b.x; }\n"
              "bool en_aruco(vec2 t){ for (int k = 0; k < aq_n; k++){ vec2 a = aq[4*k], b = aq[4*k+1], c = aq[4*k+2], d = aq[4*k+3];\n"
              "    float s0 = cr2(b - a, t - a), s1 = cr2(c - b, t - b), s2 = cr2(d - c, t - c), s3 = cr2(a - d, t - d);\n"
              "    if ((s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s0 <= 0.0 && s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0)) return true; }\n"
              "  return false; }\n")
        assert "float ndc(float z)" in src
        src = src.replace("float ndc(float z)", fn + "float ndc(float z)", 1)
        old_ = "      s = mix(s, cc * dim, oa * w_ * g_); } }\n"
        assert old_ in mix_
        mix_ = mix_.replace(old_, "      if (aq_n > 0 && en_aruco(suv)) g_ = 0.0;\n" + old_)
    if nucleo:                                 # 1.3.71: componente oscura solo en el nucleo estrecho (textura occ_n), umbral propio
        fn2 = ("uniform sampler2D occ_n; uniform float occ_uo;\n"
               "float occ_peso_n(vec3 c, float nk){ float v = max(c.r, max(c.g, c.b)); float mn = min(c.r, min(c.g, c.b));\n"
               "  float s_ = (v - mn) / max(v, 1e-3);\n"
               "  float dk = (1.0 - smoothstep(occ_uo * occ_vref, (occ_uo + 0.1) * occ_vref, v)) * nk;\n"
               "  float st = smoothstep(" + f"{OCC_DEFAULTS['umbral_saturacion']:.3f}, {OCC_DEFAULTS['umbral_saturacion'] + 0.1:.3f}" + ", s_);\n"
               "  return max(dk, st); }\n")
        src = src.replace("float ndc(float z)", fn2 + "float ndc(float z)", 1)
        old2 = "      float g_ = occ_gate > 0.5 ? occ_peso(cc) : 1.0;\n"
        assert old2 in mix_
        if solo_mordaza:                       # 1.3.72: occ_n > 0.75 mordazas (nucleo); 0.25-0.75 vastago (regla normal occ_peso); 0 solo saturacion
            src = src.replace("float ndc(float z)", "float occ_peso_nm(vec3 c, float nk){ return nk > 0.75 ? occ_peso_n(c, 1.0) : "
                              "(nk > 0.25 ? occ_peso(c) : occ_peso_n(c, 0.0)); }\n" + "float ndc(float z)", 1)
            mix_ = mix_.replace(old2, "      float g_ = occ_gate > 0.5 ? occ_peso_nm(cc, texture(occ_n, suv).r) : 1.0;\n")
        else:
            mix_ = mix_.replace(old2, "      float g_ = occ_gate > 0.5 ? occ_peso_n(cc, texture(occ_n, suv).r) : 1.0;\n")
    return src.replace("  s /= wsum;\n", mix_, 1)
