"""1.3.69: interaccion con el tejido (Oswaldo, 14 dic 2026, tras la sesion de las 16:53: 26 agarres = 26 desgarros, la grasa se
diseca "sola" con la pinza abierta y nada con la cerrada). Cada pieza es una BANDERA independiente, APAGADA en el codigo (apagada = bit a bit
la 1.3.68); en la colecistectomia con el contexto encendido las enciende contexto.aplicar (aprobado por Oswaldo, 14 dic 17:26). Se leen de
sim3d_gpu.grasp.* / sim3d_gpu.clear.* / sim3d_gpu.vesicula.* de config.yaml (una clave explicita manda). Sin instrumento virtual: todo el
feedback va sobre el TEJIDO (anillo en el punto de agarre) y no se dibuja nada sobre la pinza.

  grasp.correa            el objetivo del agarre avanza como mucho correa_mm por paso (correa_mm_tension con el tejido ya tenso): el estiramiento
                          sube de forma gradual y el tejido sigue a la punta con holgura (antes: todo el desplazamiento del cuadro en un paso).
  grasp.marcador          anillo PERSISTENTE sobre el tejido, en el punto de agarre; su color sigue max(estiramiento, estiramiento previsto en
                          marcador_anticipa_s segun la velocidad de subida): cian (sujeto) -> ambar (aviso) -> rojo (a punto de desgarrar).
  grasp.intencion         solo agarra si la mordaza sigue cerrada intencion_s (0,25 s) y la punta no se movio mas de intencion_mov_mm.
  grasp.blando_maryland   el Maryland (rol) agarra con menos particulas y SUELTA (no desgarra) si el estiramiento pasa de blando_suelta_stretch
                          durante blando_suelta_s.
  clear.diseccion_roma    disecciona SOLO con el gesto: pinza cerrada -> abre con la punta en el tejido (lente proporcional a la apertura,
                          tools[h]["cierre"]); hay que volver a cerrar para repetir; empujar cerrada abre un tunel <= roma_tunel_mm (un tetra cada roma_tunel_s = 0,2 s y como mucho roma_tunel_max = 1 por cierre; nunca en la grasa a preservar); abierta e
                          inmovil no hace nada. La energia (cauterio) no cambia.
  vesicula.union_hold_s / vesicula.perf_episodio   (la vesicula): las uniones al lecho aguantan union_hold_s por encima de union_stretch antes de
                          romperse; y la perforacion se cuenta UNA vez por episodio (hueco de perf_episodio_gap_s), no por arista. perf_episodio
                          corrige un error de PUNTAJE (149 perforaciones = -745 puntos por una sola rotura): tambien tiene bandera.
  oclusion_pinza.excluir_aruco   ver oclusion.py."""
import numpy as np

DEF_GRASP = {"correa": False, "correa_mm": 3.0, "correa_mm_tension": 0.6, "correa_desde": 1.3,
             "marcador": False, "marcador_anticipa_s": 0.25,
             "intencion": False, "intencion_s": 0.25, "intencion_mov_mm": 4.0,
             "blando_maryland": False, "blando_radio_frac": 0.6, "blando_particulas_frac": 0.5,
             "blando_suelta_stretch": 1.45, "blando_suelta_s": 0.1}
DEF_CLEAR = {"diseccion_roma": False, "roma_largo_mm": 4.5, "roma_grosor_mm": 1.5, "roma_eje_mm": 2.5, "roma_tunel_mm": 1.5,
             "roma_cerrada": 0.75, "roma_abre": 0.35, "roma_empuje_mm": 0.5, "roma_tunel_s": 0.2, "roma_tunel_max": 1}
DEF_VESICULA = {"union_hold_s": 0.0, "perf_episodio": False, "perf_episodio_gap_s": 3.0}
# lo que enciende contexto.aplicar en la colecistectomia con el contexto (bloque -> {clave: valor})
DEFECTOS_CONTEXTO = {"grasp": {"correa": True, "marcador": True, "intencion": True, "blando_maryland": True},
                     "clear": {"diseccion_roma": True},
                     "vesicula": {"union_hold_s": 0.3, "perf_episodio": True}}


def on(v):
    if isinstance(v, str):
        return v.strip().lower() in ("on", "1", "true", "si", "sí", "yes")
    return bool(v)


def flag(d, k, defs=DEF_GRASP):
    return on((d or {}).get(k, defs[k]))


def num(d, k, defs=DEF_GRASP):
    try:
        return float((d or {}).get(k, defs[k]))
    except (TypeError, ValueError):
        return float(defs[k])


def _ss(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / max(e1 - e0, 1e-9)))
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------------ 1. correa
def correa(g, tgt, gc, m_prev, warn):
    """Limita cuanto avanza el objetivo del agarre en este paso. g: estado del agarre (guarda 'tgt' y 'lag_mm'); tgt: objetivo pedido (m).
    El paso maximo baja de correa_mm a correa_mm_tension entre correa_desde y el estiramiento de aviso (warn)."""
    prev = g.get("tgt")
    if prev is None:
        prev = g["center"]
    a = _ss(num(gc, "correa_desde"), max(float(warn), num(gc, "correa_desde") + 1e-6), float(m_prev))
    smax = (num(gc, "correa_mm") * (1.0 - a) + num(gc, "correa_mm_tension") * a) * 1e-3
    d = np.asarray(tgt, float) - prev
    n = float(np.linalg.norm(d))
    out = np.asarray(tgt, float)
    if n > smax > 0.0:
        out = prev + d * (smax / n)
        g["lim"] = g.get("lim", 0) + 1
    g["tgt"] = out.copy()
    g["lag_mm"] = float(np.linalg.norm(np.asarray(tgt, float) - out)) * 1e3
    return out


# ------------------------------------------------------------------ 2. marcador sobre el tejido
def color_marcador(nivel, warn, lim):
    """cian (sujeto) -> ambar (warn) -> rojo (lim). nivel: estiramiento (o el previsto)."""
    cy = np.array([0.10, 0.80, 1.00]); am = np.array([1.00, 0.70, 0.10]); ro = np.array([1.00, 0.12, 0.08])
    s1 = _ss(1.15, warn, nivel); s2 = _ss(warn, lim, nivel)
    c = cy * (1 - s1) + am * s1
    c = c * (1 - s2) + ro * s2
    return tuple(float(v) for v in c), float(s1 * 0.5 + s2 * 0.5)


def marcador(fx, g, centro, m, now, hand, gc, tc):
    """Empuja el anillo (sobre el tejido, en el centro de las particulas agarradas). Devuelve el nivel usado (estiramiento o previsto)."""
    tp, mp, rate = g.get("mr_t"), g.get("mr_m"), g.get("mr_rate", 0.0)
    if tp is not None and now > tp:
        inst = (m - mp) / max(now - tp, 1e-3)
        rate = 0.5 * rate + 0.5 * inst
    g["mr_t"], g["mr_m"], g["mr_rate"] = now, m, rate
    nivel = max(float(m), float(m) + max(rate, 0.0) * num(gc, "marcador_anticipa_s"))
    col, s = color_marcador(nivel, float(tc["warn_stretch"]), float(tc["stretch"]))
    r = 3.5 + 3.0 * s
    fx.push("agarre", centro, now, hand, force=True, rgba=(*col, 0.95), r0_mm=r, r1_mm=r, ttl=0.25)
    g["nivel"] = nivel
    return nivel


# ------------------------------------------------------------------ 3. intencion y agarre blando
def es_blando(gc, tl):
    return flag(gc, "blando_maryland") and (tl or {}).get("role") == "maryland"


def gc_blando(gc):
    """grasp con radio y numero de particulas reducidos (agarre suave del disector)."""
    return {**gc, "radius": float(gc["radius"]) * num(gc, "blando_radio_frac"),
            "max_particles": max(2, int(round(int(gc["max_particles"]) * num(gc, "blando_particulas_frac"))))}


def intencion_paso(T, hand, h, p, jaw, now, x, blando):
    """Avanza la intencion de agarre pendiente de 'hand' (jaw: estado de este cuadro). True si agarro."""
    it = T._intent.get(hand)
    if it is None:
        return False
    gc = T.cfg["grasp"]
    if jaw == "ABIERTA" or hand in T.grab or now - it["t0"] > 4.0 * max(num(gc, "intencion_s"), 0.05) + 1.0:
        T._intent.pop(hand, None); return False
    if float(np.linalg.norm(np.asarray(p, float) - it["p"])) > num(gc, "intencion_mov_mm") * 1e-3:
        T._intent.pop(hand, None); T.intenciones_canceladas = getattr(T, "intenciones_canceladas", 0) + 1; return False
    if jaw == "CERRADA" and now - it["t0"] >= num(gc, "intencion_s"):
        T._intent.pop(hand, None)
        T._try_grasp(hand, h, p, x, now, blando=blando)
        return hand in T.grab
    return False


def blando_suelta(T, hand, g, m, now):
    """Agarre blando: pasa de blando_suelta_stretch durante blando_suelta_s -> se suelta (no se desgarra). True si soltó."""
    gc = T.cfg["grasp"]
    if not g.get("blando"):
        return False
    if m > num(gc, "blando_suelta_stretch"):
        g.setdefault("bs_t0", now)
        if now - g["bs_t0"] >= num(gc, "blando_suelta_s"):
            T.blando_sueltas = getattr(T, "blando_sueltas", 0) + 1
            fx = getattr(T, "fx", None)
            if fx is not None:
                fx.force(T.positions()[g["idx"]].mean(0), now, hand)
            T._event("agarre_blando_suelto", now, estiramiento=round(float(m), 2))
            T._release(hand)
            return True
    else:
        g.pop("bs_t0", None)
    return False


# ------------------------------------------------------------------ 4. diseccion roma
class Roma:
    """Estado del gesto por mano: armada (hubo cierre), gastada (ya abrio desde ese cierre), apertura maxima del gesto."""

    def __init__(self):
        self.h = {}
        self.aperturas = 0; self.tuneles = 0

    def estado(self, hand):
        return self.h.setdefault(hand, {"armada": False, "gastada": False, "a_max": 0.0, "p": None, "evento": False})


def _ejes(tl):
    ax = np.asarray(tl.get("axis") if tl is not None and tl.get("axis") is not None else (0.0, 1.0, 0.0), float)
    n = float(np.linalg.norm(ax))
    ax = ax / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ax, np.array([0.0, 0.0, 1.0]))
    nu = float(np.linalg.norm(u))
    u = u / nu if nu > 1e-6 else np.array([1.0, 0.0, 0.0])
    w = np.cross(ax, u); w = w / max(float(np.linalg.norm(w)), 1e-9)
    return ax, u, w


def roma_paso(T, hand, p, jaw, tl, now):
    """Diseccion roma de este paso (sin cauterio). Devuelve True si manejo la mano (el cuerpo legacy no corre)."""
    cc = T.cfg["clear"]
    R = T.__dict__.get("roma")
    if R is None:
        R = T.roma = Roma()
    S = R.estado(hand)
    cierre = (tl or {}).get("cierre")
    if cierre is None:
        cierre = 1.0 if jaw == "CERRADA" else (0.0 if jaw == "ABIERTA" else None)
    if cierre is None:
        S["p"] = np.asarray(p, float).copy(); return True
    cierre = float(np.clip(cierre, 0.0, 1.0)); a = 1.0 - cierre
    cerrada = cierre >= num(cc, "roma_cerrada", DEF_CLEAR)
    prev = S["p"]; S["p"] = np.asarray(p, float).copy()
    if cerrada:
        if not S.get("c_prev"):
            S["tun_n"] = 0                           # cierre nuevo: otra cuota de tunel
        S["armada"] = True; S["gastada"] = False; S["a_max"] = 0.0; S["evento"] = False
    S["c_prev"] = cerrada
    if hand in T.grab or now - T._last_clear.get(hand, -1e9) < cc["interval_s"]:
        return True
    # solo se piden las posiciones (lectura de GPU) cuando el gesto puede actuar en este cuadro: el resto de los cuadros no cuesta nada
    if cerrada:
        mov = 0.0 if prev is None else float(np.linalg.norm(np.asarray(p, float) - prev))
        actua = mov >= num(cc, "roma_empuje_mm", DEF_CLEAR) * 1e-3 and now - S.get("t_tun", -1e9) >= num(cc, "roma_tunel_s", DEF_CLEAR) \
            and S.get("tun_n", 0) < num(cc, "roma_tunel_max", DEF_CLEAR)   # 1 tetra por roma_tunel_s (cada baja de tetra recalcula la malla: ~90 ms en ultra)
    else:
        actua = S["armada"] and not S["gastada"] and a >= num(cc, "roma_abre", DEF_CLEAR) and a >= S["a_max"] - 1e-6
        if S["armada"] and not S["gastada"] and not actua and a < S["a_max"] - 0.1:
            S["gastada"] = True                      # empezo a cerrar: gesto terminado; hay que cerrar del todo para repetir
    if not actua:
        return True
    x = T.positions(); vs = T._surface_verts()
    if np.min(np.linalg.norm(x[vs] - p, axis=1)) > max(0.002, 0.75 * T.scene.spacing):
        return True                                  # la punta no esta en el tejido
    cent = T._centroids(); d = cent - np.asarray(p, float)
    activo = T.active & T.fat
    sel = None; tunel = False
    if cerrada:
        rt = num(cc, "roma_tunel_mm", DEF_CLEAR) * 1e-3
        if T.keep_zones:                             # el empuje romo nunca abre tunel en la grasa a preservar (eso solo lo hace la apertura)
            ku = T.__dict__.get("_keep_union")
            if ku is None:
                ku = T._keep_union = np.any([m for _, m in T.keep_zones], axis=0)
            activo = activo & ~ku
        dist = np.linalg.norm(d, axis=1); dist[~activo] = 1e9
        k = int(np.argmin(dist))
        if dist[k] <= max(rt, 0.55 * T.scene.spacing):
            sel = np.array([k]); tunel = True; S["t_tun"] = now; S["tun_n"] = S.get("tun_n", 0) + 1
    else:
        S["a_max"] = a
        ax, u, w = _ejes(tl)
        f = 0.55 * T.scene.spacing
        L = max(num(cc, "roma_largo_mm", DEF_CLEAR) * 1e-3 * a, f)
        tz = max(num(cc, "roma_grosor_mm", DEF_CLEAR) * 1e-3, f)
        ez = max(num(cc, "roma_eje_mm", DEF_CLEAR) * 1e-3, f)
        q = (d @ u / L) ** 2 + (d @ ax / ez) ** 2 + (d @ w / tz) ** 2
        sel = np.nonzero(activo & (q < 1.0))[0]
        if a >= 0.9:
            S["gastada"] = True
    if sel is None or not len(sel):
        return True
    T._last_clear[hand] = now
    n = T._deactivate(sel); T.cleared_fat += n
    if T.keep_zones and n:
        T._keep_fat(sel, now)
    if T.ex is not None and n:
        T._excision(sel, now, p)
    if n:
        if tunel:
            R.tuneles += 1
        elif not S["evento"]:
            S["evento"] = True; R.aperturas += 1
            T._event("diseccion_roma", now, tets=int(n), apertura=round(float(a), 2))
    name, dist_c = T.nearest_critical(p)
    if dist_c < 0.001:
        T.contacts += 1
    return True
