"""Opcion D, F4 (render_d.sombra_mapa, OFF por defecto): shadow map ORTOGRAFICO CENITAL (luz direccional virtual desde
+z del mundo, la misma convencion de proyeccion vertical que la sombra analitica de sombra.py), para CUALQUIER
geometria: vastago sobre pliegues, tejido levantado que sombrea, hilo y aguja, estructuras sobre la grasa.

- Pasada de profundidad (FBO solo depth, programa trivial) antes de la escena: proyectores = estructuras, tejido,
  instrumentos y extras; receptores = tejido y estructuras (los instrumentos no reciben sombra, como hoy).
- Caja de luz fija al arrancar: x, y = field_m (o el AABB de la malla si no hay field_m); z = de 1 cm bajo la escena a
  6 cm sobre ella (lo que queda mas alto no proyecta: equivale al desvanecimiento de la franja analitica con hz/0,06).
- 512^2 en media (0,1 m / 512 ~ 0,2 mm por texel), 1024^2 alta, 2048^2 ultra; polygon offset con pendiente + bias de
  normal de 1,5 texel; PCF 2x2 por hardware (sampler2DShadow, filtro lineal) y 4 tomas extra en alta/ultra.
  En caras casi verticales respecto a la luz (|n_geom.z| < 0,45, normal geometrica por derivadas de pantalla, no la
  suavizada) la sombra se desvanece (smoothstep 0,15-0,45): evita el acne en las paredes del bloque, que la luz roza.
- Intensidad: Mishra RK et al., Arch Surg 2004;139:889-92 (PMID 15302699): con iluminacion cenital, contraste de
  sombra del 22 % y del 42 % dio menos errores que sin sombra y que el 65 %. Objetivo 0,30 medido en la imagen final
  (tras el tonemap del post); el factor lineal se calibra para caer en [0,22; 0,42] (test). SOLO con el flag ON.
- Modo (render_d.sombra_mapa_modo): 'mapa' (defecto) quita el oscurecimiento analitico pero mantiene el anillo de
  aviso <= 3 mm y el brillo de contacto (no son sombra, son aviso de proximidad); 'ambas' deja tambien la analitica.
  La intensidad analitica (sombra.intensidad 0,45) NO cambia en ningun caso.
Solo grafico: no cambia fisica, eventos ni puntuacion. OFF = shaders y orden GL de 1.3.29."""
import numpy as np

SOMBRA_MAPA = {"k": 0.36, "contraste_objetivo": 0.30, "rango_mishra": (0.22, 0.42), "offset": (2.0, 2.0),
               "bias_normal_texel": 1.5, "bias_z": 0.0005, "z_abajo_m": 0.01, "z_arriba_m": 0.06}
MODOS = ("mapa", "ambas")


def resolucion(preset):
    return {"alta": 1024, "ultra": 2048}.get(preset, 512)


def caja_luz(tissue, cfg=SOMBRA_MAPA):
    """-> (x0, y0, W, H, z_bot, z_top) de la proyeccion ortografica (fija, desde la escena en reposo)."""
    X = np.asarray(tissue.scene.X, float)
    lo, hi = X.min(0), X.max(0)
    for s in getattr(tissue.scene, "structures", None) or []:
        p = np.asarray(s["pts"], float); r = float(s["radius"])
        lo = np.minimum(lo, p.min(0) - r); hi = np.maximum(hi, p.max(0) + r)
    fm = (getattr(tissue, "cfg", None) or {}).get("field_m")
    if fm is not None:
        x0, y0, W, H = 0.0, 0.0, float(fm[0]), float(fm[1])
    else:
        m = 0.005; x0, y0 = lo[0] - m, lo[1] - m; W, H = hi[0] - lo[0] + 2 * m, hi[1] - lo[1] + 2 * m
    return x0, y0, W, H, float(lo[2] - cfg["z_abajo_m"]), float(hi[2] + cfg["z_arriba_m"])


def light_vp(caja):
    """Matriz (fila) mundo -> NDC de la luz cenital: x, y lineales en la caja; z_ndc = -1 arriba (cerca de la luz)."""
    x0, y0, W, H, zb, zt = caja; D = zt - zb
    return np.array([[2 / W, 0, 0, -1 - 2 * x0 / W], [0, 2 / H, 0, -1 - 2 * y0 / H],
                     [0, 0, -2 / D, 2 * zt / D - 1], [0, 0, 0, 1]], np.float64)


def visible_cpu(depth, M, p, n, texel_m, cfg=SOMBRA_MAPA):
    """Referencia numpy del lookup del shader (1 toma, sin PCF): 1 = iluminado, 0 = en sombra. depth: [fila y][col x]."""
    q = np.asarray(p, float) + np.asarray(n, float) * cfg["bias_normal_texel"] * texel_m
    l = M @ np.append(q, 1.0); u = l[:3] * 0.5 + 0.5
    if u[0] < 0 or u[0] > 1 or u[1] < 0 or u[1] > 1 or u[2] > 1:
        return 1.0
    r = depth.shape[0]; i, j = min(r - 1, int(u[1] * r)), min(r - 1, int(u[0] * r))
    return 1.0 if u[2] - cfg["bias_z"] <= depth[i, j] else 0.0


VS_SM = """#version 330
uniform mat4 lvp; in vec3 pos; void main(){ gl_Position = lvp * vec4(pos, 1.0); }"""
FS_SM = """#version 330
void main(){ }"""

A_FS_MAIN = "void main(){"
A_FS_OUT = "o = vec4(c, alpha);"
GLSL_MAPA = """uniform sampler2DShadow smTex; uniform mat4 smVP; uniform float sm_on; uniform float smK; uniform float smOff;
uniform float smBias; uniform float smTexel; uniform int smTaps;
float smapa_vis(vec3 p, vec3 ng){
  vec4 l = smVP * vec4(p + ng * smOff, 1.0); vec3 u = l.xyz * 0.5 + 0.5;
  if (u.x < 0.0 || u.y < 0.0 || u.x > 1.0 || u.y > 1.0 || u.z > 1.0) return 1.0;
  float v = texture(smTex, vec3(u.xy, u.z - smBias));
  if (smTaps > 1) {
    v += texture(smTex, vec3(u.xy + vec2( 1.5, 0.5) * smTexel, u.z - smBias));
    v += texture(smTex, vec3(u.xy + vec2(-0.5, 1.5) * smTexel, u.z - smBias));
    v += texture(smTex, vec3(u.xy + vec2(-1.5,-0.5) * smTexel, u.z - smBias));
    v += texture(smTex, vec3(u.xy + vec2( 0.5,-1.5) * smTexel, u.z - smBias));
    v *= 0.2;
  }
  return v;
}
"""
A_SOMBRA_RET = "  return c * (1.0 - dark) + tint;"


def inject_fs(fs):
    """Lookup del mapa antes de la salida (despues se inyecta la sombra analitica, que se engancha a la misma salida)."""
    assert fs.count(A_FS_MAIN) == 1 and fs.count(A_FS_OUT) == 1
    head, sep, tail = fs.partition(A_FS_MAIN)
    tail = tail.replace(A_FS_OUT, "if (sm_on > 0.5) { vec3 ng = normalize(wn); if (ng.z < 0.0) ng = -ng;"
                                  " c *= 1.0 - smK * (1.0 - smapa_vis(wp, ng)) * smoothstep(0.15, 0.45, abs(normalize(cross(dFdx(wp), dFdy(wp))).z)); }   // F4 mapa cenital\n  " + A_FS_OUT)
    return head + GLSL_MAPA + sep + tail


def quitar_oscuro_analitico(fs_con_sombra):
    """Modo 'mapa': sin el oscurecimiento analitico (mancha y franja); anillo de aviso y contacto se mantienen."""
    assert fs_con_sombra.count(A_SOMBRA_RET) == 1
    return fs_con_sombra.replace(A_SOMBRA_RET, "  return c + tint;   // F4 modo mapa: anillo de aviso y contacto, sin oscurecer")
