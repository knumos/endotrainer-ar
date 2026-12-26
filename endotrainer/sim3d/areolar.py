"""1.3.77 (P0-2, render.areolar, OFF): material AREOLAR translucido en GLSL sobre la grasa del triangulo de Calot.

Solo inserta codigo en el shader realista cuando la bandera esta encendida; apagada, el texto del shader es el mismo
objeto que en 1.3.76 (imagen identica byte a byte). Todo procedural, sin colores didacticos:
- zona: elipsoide en coordenadas de REPOSO alrededor del triangulo (cuello / infundibulo, conducto y arteria cisticos);
- cordones palidos orientados por el estiramiento local: la direccion es la del desplazamiento (wp - reposo) y, sin
  desplazamiento, la del eje del triangulo; los cordones corren a lo largo de esa direccion y se enderezan al estirar;
- translucidez: aclara y calienta el tejido, mas en el borde de la silueta (pelicula fina);
- bordes fibrosos: donde la grasa vecina ya se diseco quedan surcos fibrosos cortos (curvatura concava de la normal).
"""

AREOLAR_DEFECTO = {"on": False, "centro": [0.050, 0.032, 0.014], "radios": [0.024, 0.018, 0.014], "eje": [0.80, -0.25, 0.55],
                   "fuerza": 0.75, "cordones_por_m": 900.0}


def _on(v):
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "on", "yes", "si", "sí")


def areolar_cfg(cfg):
    r = ((cfg or {}).get("render") or {}).get("areolar")
    p = dict(AREOLAR_DEFECTO)
    if isinstance(r, dict):
        p.update(r)
    elif r is not None:
        p["on"] = r
    p["on"] = _on(p["on"])
    return p


def areolar_on(cfg):
    return areolar_cfg(cfg)["on"]


GLSL_UNI = "uniform float ar_on; uniform vec3 ar_c; uniform vec3 ar_r; uniform vec3 ar_eje; uniform float ar_k; uniform float ar_f;"

GLSL_AREOLAR = """  if (ar_on > 0.5 && RL && int(mid + 0.5) == 3 && use_rest > 0.5) {   // 1.3.77: tejido areolar del triangulo de Calot
    vec3 q = (vrr - ar_c) / ar_r; float zona = 1.0 - smoothstep(0.55, 1.0, length(q));
    if (zona > 0.001) {
      vec3 desp = wp - vrr; float dl = length(desp);
      float est = smoothstep(0.0004, 0.006, dl);                    // estiramiento local (desplazamiento desde el reposo)
      vec3 dir = normalize(mix(normalize(ar_eje), desp / max(dl, 1e-7), est));
      vec3 tg = normalize(cross(dir, abs(dir.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0)));
      float lado = dot(vrr, tg); float largo = dot(vrr, dir);
      float ond = 0.0012 * (1.0 - 0.7 * est) * sin(largo * 420.0 + 3.0 * noise(vrr * 90.0));
      float cord = pow(0.5 + 0.5 * cos(6.2831853 * ar_f * (lado + ond)), 6.0);   // cordones a lo largo de la traccion
      cord *= 0.55 + 0.45 * noise(vec3(largo * 160.0, lado * 300.0, 1.7));
      float ndvA = clamp(dot(normalize(wn), normalize(eye - wp)), 0.0, 1.0);
      float borde = pow(1.0 - ndvA, 1.6);                            // pelicula fina en la silueta
      vec3 ngA = normalize(wn); vec3 dxA = dFdx(wp), dyA = dFdy(wp);
      float curvA = (dot(dFdx(ngA), dxA) + dot(dFdy(ngA), dyA)) / max(dot(dxA, dxA) + dot(dyA, dyA), 1e-14);
      float fibroso = smoothstep(60.0, 500.0, -curvA) * (0.5 + 0.5 * noise(vrr * 700.0));   // bordes de la grasa disecada
      float k = ar_k * zona;
      vec3 palido = vec3(0.93, 0.86, 0.76);
      base = mix(base, palido, k * (0.22 + 0.30 * borde + 0.18 * est));
      base = mix(base, palido * 1.05, k * cord * (0.35 + 0.45 * est));
      base *= 1.0 - k * 0.22 * fibroso;
      sssK = mix(sssK, 0.95, k * (0.5 + 0.5 * borde)); sssT = mix(sssT, vec3(1.0, 0.72, 0.55), k * 0.6);
      wrapK = mix(wrapK, 0.75, k * 0.6);
    }
  }
"""


def inject_fs(fs, cfg):
    """Inserta el material areolar si render.areolar esta encendido; si no, devuelve fs sin cambios."""
    if not areolar_on(cfg):
        return fs
    from .shader_realista import A_FS_BASE
    assert fs.count(A_FS_BASE) == 1 and fs.count("uniform float real_on;") == 1, "FS realista cambio: revisar areolar"
    fs = fs.replace("uniform float real_on;", GLSL_UNI + " uniform float real_on;", 1)
    return fs.replace(A_FS_BASE, GLSL_AREOLAR + A_FS_BASE)


def uniforms(prog, cfg):
    p = areolar_cfg(cfg)
    vals = {"ar_on": 1.0 if p["on"] else 0.0, "ar_c": tuple(float(v) for v in p["centro"]),
            "ar_r": tuple(float(v) for v in p["radios"]), "ar_eje": tuple(float(v) for v in p["eje"]),
            "ar_k": float(p["fuerza"]), "ar_f": float(p["cordones_por_m"])}
    for k, v in vals.items():
        u = prog.get(k, None)
        if u is not None:
            u.value = v
