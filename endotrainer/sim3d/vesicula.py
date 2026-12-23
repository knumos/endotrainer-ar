"""1.3.67 Bloque D F5 (Phys, SPEC_BLOQUE_D.md §F5, experimental): VESICULA DEFORMABLE. APAGADA por defecto (vesicula.on false:
ningun objeto, ningun kernel; OFF = 1.3.66 bit a bit).

Cascaron XPBD (Macklin 2016 'small steps': 4 subpasos x 1 iteracion, lambda reiniciada por subpaso) sobre una icosfera de
642 vertices (subdivisiones 3; 1280 caras, 1920 aristas) con forma de pera tomada de la cadena de estructuras 'vesicula' (cuello ->
Hartmann -> cuerpo) y de la pieza 'fondo' del contexto. Restricciones:
  * distancia por arista (rigidez 1 / (1 + alpha_dist): compliance RELATIVA a la masa efectiva, independiente de la escala),
  * flexion isometrica: distancia cruzada entre los dos vertices opuestos de cada bisagra (Muller et al. 2007), reposo = la pera,
  * volumen global V = V0 (gradiente de volumen firmado; se APAGA al perforar: el cascaron deja de estar cerrado),
  * uniones al lecho (peritoneo, tejido areolar): cada vertice posterior de la region corporal lleva una union a un ancla fija
    a union_mm detras de la pared; se ROMPE con energia (cauterio <= 3 mm del ancla >= 0,2 s) o con stretch > 1,5,
  * cuello fijo (el conducto cistico lo sujeta), agarre cinematico del fondo / Hartmann con la pinza real (rol grasper),
  * colision UNIDIRECCIONAL contra las capsulas sa/sb/sr de las estructuras (el cascaron se aparta; ellas no se mueven);
    los pares ya solapados en reposo quedan exentos.
Perforacion (cauterio <= 2,5 mm de la pared >= 0,5 s, o stretch de arista > 1,6): evento de bilis, la arista se rompe (las caras
adyacentes dejan de dibujarse) y suma a la columna vesicula_perforaciones. Sin instrumento virtual: el unico feedback es el tejido.
Valores marcados APROXIMADO (criterio visual y docente, no calibrados con tejido real). Unidades: metros, segundos, kg."""
import math

import numpy as np

VESICULA_DEFECTO = {
    "on": False, "subdivisiones": 3, "substeps": 4, "masa_kg": 0.05, "gravedad_m_s2": 0.3, "amortiguamiento_1_s": 30.0,
    "alpha_dist": 0.01, "alpha_flex": 0.8, "alpha_vol": 0.002, "alpha_union": 4.0, "margen_mm": 0.4,
    "union_mm": 2.5, "union_u": [0.15, 0.9], "union_stretch": 1.5, "union_energia_s": 0.2, "union_energia_mm": 3.0,
    "cuello_u": 0.08, "cuello_alpha": 100.0, "iter_dist": 1, "agarre_radio_mm": 8.0, "agarre_max": 10, "agarre_max_paso_mm": 12.0,
    "perf_stretch": 1.8, "perf_stretch_s": 0.1, "perf_energia_s": 0.5, "perf_energia_mm": 2.5, "dormir": True,
    "pretension": 1.0, "color": None, "fusion_gpu": True, "fondo_fijo": False, "fondo_u": 0.93,
    # 1.3.69 (APAGADAS = 1.3.68 bit a bit; la colecistectomia con contexto las enciende): union_hold_s > 0: una union al lecho solo se rompe
    # tras ese tiempo por encima de union_stretch (antes: al instante, 176 de 181 en 1,5 s). perf_episodio: la perforacion se cuenta UNA vez por
    # episodio (hueco de perf_episodio_gap_s sin perforar) en vez de una por arista nueva (error de puntaje: 149 perforaciones = -745).
    "union_hold_s": 0.0, "perf_episodio": False, "perf_episodio_gap_s": 3.0,
    # 1.3.71 (APAGADAS = 1.3.70 bit a bit; solo el perfil opt-in perfil_171 las enciende). Sesion del 15 dic: el lecho se "diseco" 100 % sin
    # energia porque el agarre es cinematico rigido (agarre_max_paso_mm esta declarado pero no se usa) y nunca se suelta.
    #   agarre_correa_mm > 0      el objetivo del agarre avanza como mucho esto por paso (el cascaron sigue a la punta con holgura).
    #   suelta_exceso             la pinza SUELTA la vesicula (no la arranca) si una arista pasa de suelta_stretch durante suelta_s o una union
    #                             al lecho lleva suelta_union_s por encima de union_stretch (antes de romperse): aviso sobre el tejido.
    #   agarre_cuerpo             se puede agarrar todo el cuerpo (u > cuello_u), no solo fondo y Hartmann.
    #   agarre_reintento_s > 0    ventana tras el cierre en la que se sigue intentando agarrar (no solo el cuadro exacto del cierre).
    #   union_traccion_max_pct    tope (% de las uniones iniciales) que la TRACCION puede romper; el resto solo con energia. 0 = sin tope.
    #   plano_agarre / snap       (app3d) el rayo de la punta se corta con el plano del agarre de la vesicula; la profundidad se ajusta a la
    #                             pared vesicular (rayo-malla) si esta delante de la grasa.
    "agarre_correa_mm": 0.0, "suelta_exceso": False, "suelta_stretch": 1.65, "suelta_s": 0.1, "suelta_union_s": 0.15,
    "agarre_cuerpo": False, "agarre_reintento_s": 0.0, "union_traccion_max_pct": 0.0, "plano_agarre": False, "snap": False,
    # 1.3.72 (APAGADAS = 1.3.71 bit a bit; solo el perfil opt-in perfil_172 las enciende). Detalle en acople_cistico.py:
    #   acople_cistico            el cistico (vaso_proc) sigue al cuello; el cuello se libera en parte: correa cuello_correa_mm desde el reposo
    #                             (dentro de la correa no hay correccion) y cuello_alpha_acople en vez de cuello_alpha fuera de ella.
    #   calot_arrastre / tienda_coledoco   objetivos suaves de home de la grasa del Calot / aviso de tienda del coledoco.
    #   fondo_semifijo            con fondo_fijo: un agarre del fondo lo lleva hasta fondo_craneal_mm a craneal (fondo_dir_craneal) y
    #                             fondo_correa_mm en las demas direcciones; el fondo sigue cinematico y queda donde se deja.
    "acople_cistico": False, "cuello_correa_mm": 7.0, "cuello_alpha_acople": 300.0, "acople_subpasos": 3, "acople_umbral_mm": 0.05,
    "calot_arrastre": False, "calot_radio_mm": 10.0, "calot_ganancia": 0.8, "calot_max_mm": 6.0, "calot_umbral_mm": 0.2,
    "tienda_coledoco": False, "tienda_stretch": 1.30, "tienda_s": 0.5, "tienda_cooldown_s": 6.0,
    "fondo_semifijo": False, "fondo_craneal_mm": 20.0, "fondo_correa_mm": 3.0, "fondo_dir_craneal": [0.0, -1.0, 0.0],
}
BD_GPU = 512         # hilos del UNICO bloque del kernel fusionado de GPU (1.3.68)
NC_MAX = 14          # colores maximos de aristas / bisagras (el icosaedro subdividido usa 7-9)


def _on(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "on", "yes", "si", "sí")
    return bool(v)


def vesicula_on(cfg):
    return _on(((cfg or {}).get("vesicula") or {}).get("on", False))


def parametros(cfg):
    p = {**VESICULA_DEFECTO, **((cfg or {}).get("vesicula") or {})}
    p["on"] = _on(p["on"]); p["dormir"] = _on(p["dormir"])
    p["subdivisiones"] = int(min(4, max(1, int(p["subdivisiones"])))); p["substeps"] = int(min(8, max(1, int(p["substeps"]))))
    return p


# ---------------------------------------------------------------- geometria
def icosfera(sub=3):
    """(V (n,3) unitarios, F (m,3) con orientacion hacia afuera). sub=3 -> 642 vertices."""
    t = (1.0 + 5 ** 0.5) / 2.0
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.asarray(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(int(sub)):
        cache = {}; nf = []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]; V.append(m / np.linalg.norm(m)); cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = nf
    return np.asarray(V, float), np.asarray(F, np.int32)


def cadena_vesicula(cfg):
    """Cadena (pts (k,3), radios (k,)) de la vesicula: estructuras kind 'vesicula' del campo (cuello, Hartmann, cuerpo) + la
    pieza de contexto con material vesicula (fondo), sin duplicados. Hartmann (2 puntos coincidentes) no aporta."""
    P, R = [], []

    def add(p, r):
        p = np.asarray(p, float)
        if P and np.linalg.norm(p - P[-1]) < 0.0015:
            R[-1] = max(R[-1], float(r)); return
        P.append(p); R.append(float(r))
    for s in cfg.get("structures", []):
        if s.get("kind") != "vesicula":
            continue
        pts = np.asarray(s["pts"], float); rad = s.get("radii")
        rad = np.full(len(pts), float(s["radius"])) if rad is None else np.asarray(rad, float)
        if len(pts) >= 2 and np.linalg.norm(pts[-1] - pts[0]) < 0.0015:
            continue
        for p, r in zip(pts, rad):
            add(p, r)
    for o in cfg.get("contexto") or []:
        if o.get("material") != "vesicula":
            continue
        for pr in o.get("primitivas", []):
            if pr.get("tipo") == "capsulas":
                for p, r in zip(pr["pts"], pr["r"]):
                    add(p, r)
    return np.asarray(P, float).reshape(-1, 3), np.asarray(R, float)


def forma_pera(pts, radios, V, expo=0.6):
    """Icosfera unitaria -> pera: eje z de la esfera = longitud de arco de la cadena (area uniforme por Arquimedes), radio
    r(u) interpolado x sin(theta)^expo (extremos redondeados). Devuelve (X (n,3), u (n,) en [0,1], eje (k,3) en la cadena)."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); arc = np.concatenate([[0.0], np.cumsum(seg)]); L = float(arc[-1])
    u = 0.5 * (1.0 - V[:, 2])                       # 0 = cuello, 1 = fondo
    s = u * L
    C = np.stack([np.interp(s, arc, pts[:, k]) for k in range(3)], 1)
    r = np.interp(s, arc, radios)
    # marco de Frenet por transporte paralelo
    T = np.diff(pts, axis=0) / np.maximum(seg[:, None], 1e-12)
    Tn = np.vstack([T[0], T, T[-1]]); mids = np.concatenate([[0.0], 0.5 * (arc[:-1] + arc[1:]), [L]])
    Ts = np.stack([np.interp(s, mids, Tn[:, k]) for k in range(3)], 1); Ts /= np.maximum(np.linalg.norm(Ts, axis=1, keepdims=True), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(Ts[:, 2].mean()) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(Ts, ref); e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12); e2 = np.cross(Ts, e1)
    rho = np.hypot(V[:, 0], V[:, 1]); ph = np.arctan2(V[:, 1], V[:, 0])
    rad = r * np.clip(rho, 0.0, 1.0) ** float(expo)
    X = C + rad[:, None] * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
    return X, u, L


def volumen(X, F):
    c = X.mean(0); a, b, d = (X[F[:, k]] - c for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, d)).sum() / 6.0)


def normales(X, F):
    N = np.zeros_like(X); a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]; fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def aristas_y_bisagras(F):
    """(E (m,2), H (m_int,2) vertices opuestos, ef (m,2) caras por arista [-1 si borde], opuestos (m_int,2))."""
    ed = {}
    for fi, f in enumerate(F):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3]); key = (min(a, b), max(a, b))
            ed.setdefault(key, []).append((fi, int(f[(k + 2) % 3])))
    E = np.array(sorted(ed), np.int32); ef = -np.ones((len(E), 2), np.int32); H = []; Hi = []
    for i, k in enumerate(map(tuple, E)):
        fl = ed[k]
        for j, (fi, _) in enumerate(fl[:2]):
            ef[i, j] = fi
        if len(fl) == 2:
            H.append((fl[0][1], fl[1][1])); Hi.append(i)
    return E, np.asarray(H, np.int32).reshape(-1, 2), ef, np.asarray(Hi, np.int32)


def colorear(pares, n, nc_max=NC_MAX):
    """Coloreado voraz: pares (m,2) de vertices que no comparten color si comparten vertice. -> (color (m,), n colores)."""
    uso = [set() for _ in range(n)]; col = np.zeros(len(pares), np.int32)
    for i, (a, b) in enumerate(pares):
        c = 0
        while c in uso[a] or c in uso[b]:
            c += 1
        col[i] = c; uso[a].add(c); uso[b].add(c)
    nc = int(col.max()) + 1 if len(col) else 0
    if nc > nc_max:
        raise ValueError(f"demasiados colores ({nc} > {nc_max})")
    return col, nc


def tabla_colores(col, nc, nc_max=NC_MAX):
    cnt = np.bincount(col, minlength=nc_max)[:nc_max]; M = max(int(cnt.max()), 1)
    T = -np.ones((nc_max, M), np.int32)
    for c in range(nc):
        idx = np.nonzero(col == c)[0]; T[c, :len(idx)] = idx
    return T


# ---------------------------------------------------------------- kernels Taichi (ndarrays: se compilan UNA vez por proceso)
_K = {}


def _kernels():
    if _K:
        return _K
    import taichi as ti
    from taichi.lang import impl
    V3 = ti.types.ndarray(dtype=ti.math.vec3, ndim=1); F1 = ti.types.ndarray(dtype=ti.f32, ndim=1)
    I1 = ti.types.ndarray(dtype=ti.i32, ndim=1); I2 = ti.types.ndarray(dtype=ti.i32, ndim=2)

    @ti.func
    def _dist(x: ti.template(), w: ti.template(), a: ti.i32, b: ti.i32, rest: ti.f32, ar: ti.f32):
        d = x[a] - x[b]; ln = d.norm()
        if ln > 1e-9:
            wa = w[a]; wb = w[b]; ws = wa + wb
            if ws > 0.0:
                dl = -(ln - rest) / (ws * (1.0 + ar)); n = d / ln
                x[a] += wa * dl * n; x[b] -= wb * dl * n

    # ---- etapas (cada una es un bucle de nivel superior: en GPU = un kernel paralelo; en CPU se encadenan en UN kernel serial)
    @ti.func
    def f_pred(x: ti.template(), xp: ti.template(), v: ti.template(), w: ti.template(), kin: ti.template(), tgt: ti.template(), h: ti.f32, g: ti.f32, damp: ti.f32):
        for i in range(x.shape[0]):
            xp[i] = x[i]
            if kin[i] != 0:
                x[i] = tgt[i]; v[i] = ti.Vector([0.0, 0.0, 0.0])
            elif w[i] > 0.0:
                v[i] = (v[i] + ti.Vector([0.0, 0.0, -g]) * h) * ti.exp(-damp * h)
                x[i] += v[i] * h

    @ti.func
    def f_union(x: ti.template(), w: ti.template(), aon: ti.template(), apos: ti.template(), alen: ti.template(), ar: ti.f32):
        for i in range(x.shape[0]):
            if aon[i] != 0 and w[i] > 0.0:
                d = x[i] - apos[i]; ln = d.norm()
                if ln > 1e-9:
                    x[i] += -(ln - alen[i]) / (1.0 + ar) * d / ln

    @ti.func
    def f_edges(x: ti.template(), w: ti.template(), ea: ti.template(), eb: ti.template(), erest: ti.template(), eon: ti.template(), eidx: ti.template(), ar: ti.f32):
        for c in ti.static(range(NC_MAX)):
            for k in range(eidx.shape[1]):
                e = eidx[c, k]
                if e >= 0 and eon[e] != 0:
                    _dist(x, w, ea[e], eb[e], erest[e], ar)

    @ti.func
    def f_vol(x: ti.template(), w: ti.template(), F: ti.template(), grad: ti.template(), par: ti.template()):
        for _ in range(1):
            c = ti.Vector([0.0, 0.0, 0.0])
            for i in range(x.shape[0]):
                c += x[i]
                grad[i] = ti.Vector([0.0, 0.0, 0.0])
            c /= x.shape[0]
            vol = 0.0
            for f in range(F.shape[0]):
                a = x[F[f, 0]] - c; b = x[F[f, 1]] - c; d = x[F[f, 2]] - c
                vol += a.dot(b.cross(d)) / 6.0
                grad[F[f, 0]] += b.cross(d) / 6.0; grad[F[f, 1]] += d.cross(a) / 6.0; grad[F[f, 2]] += a.cross(b) / 6.0
            par[3] = vol
            if par[2] > 0.5:
                sw = 0.0
                for i in range(x.shape[0]):
                    sw += w[i] * grad[i].dot(grad[i])
                if sw > 1e-30:
                    lam = -(vol - par[0]) / (sw * (1.0 + par[1]))
                    for i in range(x.shape[0]):
                        x[i] += w[i] * lam * grad[i]

    @ti.func
    def f_colision(x: ti.template(), w: ti.template(), ca: ti.template(), cb: ti.template(), cr: ti.template(), cm: ti.template(), ex: ti.template(), margen: ti.f32):
        for i in range(x.shape[0]):
            if w[i] > 0.0:
                p = x[i]
                for s in range(ca.shape[0]):
                    if cm[s] != 0 and ex[i, s] == 0:
                        a = ca[s]; ab = cb[s] - a; t = ab.dot(p - a) / ti.max(ab.dot(ab), 1e-12)
                        t = ti.min(1.0, ti.max(0.0, t)); q = a + t * ab; d = p - q; ln = d.norm(); r = cr[s] + margen
                        if ln < r and ln > 1e-9:
                            p += d / ln * (r - ln)
                x[i] = p

    @ti.func
    def f_vel(x: ti.template(), xp: ti.template(), v: ti.template(), w: ti.template(), kin: ti.template(), h: ti.f32):
        for i in range(x.shape[0]):
            if kin[i] == 0 and w[i] > 0.0:
                v[i] = (x[i] - xp[i]) / h

    @ti.kernel
    def k_pred(x: V3, xp: V3, v: V3, w: F1, kin: I1, tgt: V3, h: ti.f32, g: ti.f32, damp: ti.f32):
        f_pred(x, xp, v, w, kin, tgt, h, g, damp)

    @ti.kernel
    def k_union(x: V3, w: F1, aon: I1, apos: V3, alen: F1, ar: ti.f32):
        f_union(x, w, aon, apos, alen, ar)

    @ti.kernel
    def k_edges(x: V3, w: F1, ea: I1, eb: I1, erest: F1, eon: I1, eidx: I2, ar: ti.f32):
        f_edges(x, w, ea, eb, erest, eon, eidx, ar)

    @ti.kernel
    def k_vol(x: V3, w: F1, F: I2, grad: V3, par: F1):
        f_vol(x, w, F, grad, par)

    @ti.kernel
    def k_col(x: V3, w: F1, ca: V3, cb: V3, cr: F1, cm: I1, ex: I2, margen: ti.f32):
        f_colision(x, w, ca, cb, cr, cm, ex, margen)

    @ti.kernel
    def k_vel(x: V3, xp: V3, v: V3, w: F1, kin: I1, h: ti.f32):
        f_vel(x, xp, v, w, kin, h)

    @ti.kernel
    def k_frame(x: V3, xp: V3, v: V3, w: F1, kin: I1, tgt: V3, aon: I1, apos: V3, alen: F1, ea: I1, eb: I1, erest: F1, eon: I1, eidx: I2,
                ha: I1, hb: I1, hrest: F1, hon: I1, hidx: I2, F: I2, grad: V3, par: F1, ca: V3, cb: V3, cr: F1, cm: I1, ex: I2,
                non: I1, npos: V3, nlen: F1,
                nsub: ti.i32, nit: ti.i32, h: ti.f32, g: ti.f32, damp: ti.f32, a_d: ti.f32, a_b: ti.f32, a_u: ti.f32, a_n: ti.f32, margen: ti.f32):
        """CPU: todo el cuadro (nsub subpasos) en UN kernel serial: sin lanzamientos ni sincronizacion de hilos por color."""
        for _ in range(1):
            for s in range(nsub):
                f_pred(x, xp, v, w, kin, tgt, h, g, damp)
                f_union(x, w, aon, apos, alen, a_u)
                f_union(x, w, non, npos, nlen, a_n)
                for it in range(nit):
                    f_edges(x, w, ea, eb, erest, eon, eidx, a_d)
                    f_edges(x, w, ha, hb, hrest, hon, hidx, a_b)
                f_vol(x, w, F, grad, par)
                f_colision(x, w, ca, cb, cr, cm, ex, margen)
                f_vel(x, xp, v, w, kin, h)

    @ti.kernel
    def k_frame_gpu(x: V3, xp: V3, v: V3, w: F1, kin: I1, tgt: V3, aon: I1, apos: V3, alen: F1, ea: I1, eb: I1, erest: F1, eon: I1, eidx: I2,
                    ha: I1, hb: I1, hrest: F1, hon: I1, hidx: I2, F: I2, gradf: F1, scr: F1, par: F1, ca: V3, cb: V3, cr: F1, cm: I1, ex: I2,
                    non: I1, npos: V3, nlen: F1,
                    nsub: ti.i32, nit: ti.i32, h: ti.f32, g: ti.f32, damp: ti.f32, a_d: ti.f32, a_b: ti.f32, a_u: ti.f32, a_n: ti.f32, margen: ti.f32,
                    det: ti.i32, vf: I2, vfn: I1):
        """1.3.68 GPU (CUDA): todo el cuadro (nsub subpasos) en UN kernel de UN solo bloque de BD_GPU hilos con ti.simt.block.sync() entre
        etapas (el camino por kernels sueltos eran ~136 lanzamientos por cuadro, ~9 ms en la LOQ; los colores de aristas son
        independientes dentro de cada color, asi que el orden de Gauss-Seidel es el mismo). Volumen: reducciones con atomicos
        (el orden de la suma cambia en el ultimo bit de float: la GPU no es determinista bit a bit, la CPU si)."""
        n = x.shape[0]; nf = F.shape[0]; ncap = ca.shape[0]; ne = eidx.shape[1]; nh = hidx.shape[1]
        nvj = (n + BD_GPU - 1) // BD_GPU; nfj = (nf + BD_GPU - 1) // BD_GPU; nej = (ne + BD_GPU - 1) // BD_GPU; nhj = (nh + BD_GPU - 1) // BD_GPU
        ti.loop_config(block_dim=BD_GPU)
        for tid in range(BD_GPU):
            for s in range(nsub):
                for j in range(nvj):
                    i = tid + j * BD_GPU
                    if i < n:
                        xp[i] = x[i]
                        if kin[i] != 0:
                            x[i] = tgt[i]; v[i] = ti.Vector([0.0, 0.0, 0.0])
                        elif w[i] > 0.0:
                            v[i] = (v[i] + ti.Vector([0.0, 0.0, -g]) * h) * ti.exp(-damp * h)
                            x[i] += v[i] * h
                        if aon[i] != 0 and w[i] > 0.0:
                            d = x[i] - apos[i]; ln = d.norm()
                            if ln > 1e-9:
                                x[i] += -(ln - alen[i]) / (1.0 + a_u) * d / ln
                        if non[i] != 0 and w[i] > 0.0:
                            d = x[i] - npos[i]; ln = d.norm()
                            if ln > 1e-9:
                                x[i] += -(ln - nlen[i]) / (1.0 + a_n) * d / ln
                ti.simt.block.sync()
                for it in range(nit):
                    for c in ti.static(range(NC_MAX)):
                        for j in range(nej):
                            k = tid + j * BD_GPU
                            if k < ne:
                                e = eidx[c, k]
                                if e >= 0 and eon[e] != 0:
                                    _dist(x, w, ea[e], eb[e], erest[e], a_d)
                        ti.simt.block.sync()
                    for c in ti.static(range(NC_MAX)):
                        for j in range(nhj):
                            k = tid + j * BD_GPU
                            if k < nh:
                                e = hidx[c, k]
                                if e >= 0 and hon[e] != 0:
                                    _dist(x, w, ha[e], hb[e], hrest[e], a_b)
                        ti.simt.block.sync()
                # 1.3.76: det != 0 (solo con perfil_174) -> reduccion determinista y paralela, sin atomicos: cada hilo suma en
                # serie un bloque fijo de indices; el hilo 0 suma los parciales en orden de hilo; el gradiente de cada vertice
                # suma sus caras incidentes (vf) en orden de cara. Mismo resultado en cada corrida de GPU.
                if det != 0:
                    if tid == 0:
                        for q in ti.static(range(8)):
                            scr[q] = 0.0
                    for j in range(nvj):
                        i = tid + j * BD_GPU
                        if i < n:
                            for q in ti.static(range(3)):
                                gradf[3 * i + q] = 0.0
                    ti.simt.block.sync()
                    cvd = (n + BD_GPU - 1) // BD_GPU
                    sxd = ti.Vector([0.0, 0.0, 0.0])
                    for j in range(cvd):
                        i = tid * cvd + j
                        if i < n:
                            sxd += x[i]
                    for q in ti.static(range(3)):
                        scr[8 + 4 * tid + q] = sxd[q]
                    ti.simt.block.sync()
                    if tid == 0:
                        c0d = ti.Vector([0.0, 0.0, 0.0])
                        for tb in range(BD_GPU):
                            c0d += ti.Vector([scr[8 + 4 * tb], scr[8 + 4 * tb + 1], scr[8 + 4 * tb + 2]])
                        c0d /= n
                        for q in ti.static(range(3)):
                            scr[q] = c0d[q]
                    ti.simt.block.sync()
                    c0 = ti.Vector([scr[0], scr[1], scr[2]])
                    cfd = (nf + BD_GPU - 1) // BD_GPU
                    vld = 0.0
                    for j in range(cfd):
                        f = tid * cfd + j
                        if f < nf:
                            a = x[F[f, 0]] - c0; b = x[F[f, 1]] - c0; d = x[F[f, 2]] - c0
                            vld += a.dot(b.cross(d)) / 6.0
                    scr[8 + 4 * tid + 3] = vld
                    for j in range(nvj):
                        i = tid + j * BD_GPU
                        if i < n:
                            gi = ti.Vector([0.0, 0.0, 0.0])
                            for k in range(vfn[i]):
                                f = vf[i, k] // 4; c = vf[i, k] % 4
                                a = x[F[f, 0]] - c0; b = x[F[f, 1]] - c0; d = x[F[f, 2]] - c0
                                if c == 0:
                                    gi += b.cross(d) / 6.0
                                elif c == 1:
                                    gi += d.cross(a) / 6.0
                                else:
                                    gi += a.cross(b) / 6.0
                            for q in ti.static(range(3)):
                                gradf[3 * i + q] = gi[q]
                    ti.simt.block.sync()
                    if tid == 0:
                        vs = 0.0
                        for tb in range(BD_GPU):
                            vs += scr[8 + 4 * tb + 3]
                        scr[3] = vs
                        par[3] = vs
                    ti.simt.block.sync()
                    vol = scr[3]
                    if par[2] > 0.5:
                        swd = 0.0
                        for j in range(cvd):
                            i = tid * cvd + j
                            if i < n:
                                gv = ti.Vector([gradf[3 * i], gradf[3 * i + 1], gradf[3 * i + 2]])
                                swd += w[i] * gv.dot(gv)
                        scr[8 + 4 * tid + 3] = swd
                        ti.simt.block.sync()
                        if tid == 0:
                            sws = 0.0
                            for tb in range(BD_GPU):
                                sws += scr[8 + 4 * tb + 3]
                            scr[4] = sws
                        ti.simt.block.sync()
                        swt = scr[4]
                        if swt > 1e-30:
                            lam = -(vol - par[0]) / (swt * (1.0 + par[1]))
                            for j in range(nvj):
                                i = tid + j * BD_GPU
                                if i < n:
                                    x[i] += w[i] * lam * ti.Vector([gradf[3 * i], gradf[3 * i + 1], gradf[3 * i + 2]])
                if det == 0:
                  # volumen global: centro, volumen y gradiente por reducciones atomicas
                  if tid == 0:
                    for q in ti.static(range(8)):
                          scr[q] = 0.0
                  for j in range(nvj):
                      i = tid + j * BD_GPU
                      if i < n:
                          for q in ti.static(range(3)):
                              gradf[3 * i + q] = 0.0
                  ti.simt.block.sync()
                  sx = ti.Vector([0.0, 0.0, 0.0])
                  for j in range(nvj):
                      i = tid + j * BD_GPU
                      if i < n:
                          sx += x[i]
                  for q in ti.static(range(3)):
                      ti.atomic_add(scr[q], sx[q])
                  ti.simt.block.sync()
                  c0 = ti.Vector([scr[0], scr[1], scr[2]]) / n
                  vl = 0.0
                  for j in range(nfj):
                      f = tid + j * BD_GPU
                      if f < nf:
                          i0 = F[f, 0]; i1 = F[f, 1]; i2 = F[f, 2]
                          a = x[i0] - c0; b = x[i1] - c0; d = x[i2] - c0
                          vl += a.dot(b.cross(d)) / 6.0
                          g0 = b.cross(d) / 6.0; g1 = d.cross(a) / 6.0; g2 = a.cross(b) / 6.0
                          for q in ti.static(range(3)):
                              ti.atomic_add(gradf[3 * i0 + q], g0[q]); ti.atomic_add(gradf[3 * i1 + q], g1[q]); ti.atomic_add(gradf[3 * i2 + q], g2[q])
                  ti.atomic_add(scr[3], vl)
                  ti.simt.block.sync()
                  vol = scr[3]
                  if tid == 0:
                      par[3] = vol
                  if par[2] > 0.5:
                      sw = 0.0
                      for j in range(nvj):
                          i = tid + j * BD_GPU
                          if i < n:
                              gv = ti.Vector([gradf[3 * i], gradf[3 * i + 1], gradf[3 * i + 2]])
                              sw += w[i] * gv.dot(gv)
                      ti.atomic_add(scr[4], sw)
                      ti.simt.block.sync()
                      swt = scr[4]
                      if swt > 1e-30:
                          lam = -(vol - par[0]) / (swt * (1.0 + par[1]))
                          for j in range(nvj):
                              i = tid + j * BD_GPU
                              if i < n:
                                  x[i] += w[i] * lam * ti.Vector([gradf[3 * i], gradf[3 * i + 1], gradf[3 * i + 2]])
                if det != 0:
                    ti.simt.block.sync()         # 1.3.76: todos los hilos ven x tras la reduccion en serie
                # colision unidireccional y velocidades (por vertice: sin sincronizacion)
                for j in range(nvj):
                    i = tid + j * BD_GPU
                    if i < n:
                        if w[i] > 0.0:
                            p = x[i]
                            for sc in range(ncap):
                                if cm[sc] != 0 and ex[i, sc] == 0:
                                    a = ca[sc]; ab = cb[sc] - a; t = ab.dot(p - a) / ti.max(ab.dot(ab), 1e-12)
                                    t = ti.min(1.0, ti.max(0.0, t)); q = a + t * ab; d = p - q; ln = d.norm(); r = cr[sc] + margen
                                    if ln < r and ln > 1e-9:
                                        p += d / ln * (r - ln)
                            x[i] = p
                        if kin[i] == 0 and w[i] > 0.0:
                            v[i] = (x[i] - xp[i]) / h
                ti.simt.block.sync()

    cpu = impl.current_cfg().arch in (ti.x64, ti.arm64)
    gpu1 = k_frame_gpu if impl.current_cfg().arch == ti.cuda else None
    _K.update(cpu=cpu, pred=k_pred, union=k_union, edges=k_edges, vol=k_vol, col=k_col, vel=k_vel, frame=k_frame, gpu1=gpu1)
    return _K


# ---------------------------------------------------------------- objeto
class Vesicula:
    """Cascaron XPBD de la vesicula. update(now, tools, dt) lo llama Tissue3D.step (antes del solver); try_grasp / soltar
    para el agarre del fondo / Hartmann. Estado publico para render y metricas: x (n,3) float32, F_vis (m,3), perforaciones,
    uniones_rotas, volumen, v0, dormida."""

    def __init__(self, tissue, cfg):
        import taichi as ti
        self.ti = ti; self.T = tissue; self.p = p = parametros(cfg)
        pts, rad = cadena_vesicula(cfg)
        if len(pts) < 2:
            raise ValueError("vesicula: la cadena de estructuras 'vesicula' tiene < 2 puntos")
        self.pts, self.rad = pts, rad
        Vu, F = icosfera(p["subdivisiones"])
        X, u, L = forma_pera(pts, rad, Vu)
        if volumen(X, F) < 0:                     # orientacion hacia afuera (el volumen firmado debe ser > 0)
            F = F[:, ::-1].copy()
        self.n = n = len(X); self.F = F.astype(np.int32); self.u = u; self.L = L
        # 1.3.74 (Phys P1-1) tear.reloj_sim (OFF): desgarro, resbalon y perforacion cuentan tiempo de simulacion (dt por cuadro)
        self.reloj_sim = _on(((getattr(tissue, "cfg", None) or {}).get("tear") or {}).get("reloj_sim", False))
        self.x0 = X.astype(np.float32); self.x = self.x0.copy(); self.xprev = self.x0.copy()
        self.E, self.H, self.ef, self.Hi = aristas_y_bisagras(F)
        ce, nce = colorear(self.E, n); ch, nch = colorear(self.H, n)
        self.nce, self.nch = nce, nch
        self.erest = (np.linalg.norm(X[self.E[:, 0]] - X[self.E[:, 1]], axis=1) * float(p["pretension"])).astype(np.float32)
        self.hrest = np.linalg.norm(X[self.H[:, 0]] - X[self.H[:, 1]], axis=1).astype(np.float32)
        self.eval_ = self.erest >= 0.5 * float(np.median(self.erest))      # sin las aristas degeneradas de los polos (stretch relativo mal condicionado)
        self.eon = np.ones(len(self.E), np.int32); self.hon = np.ones(len(self.H), np.int32)
        self.hinge_de_arista = -np.ones(len(self.E), np.int32); self.hinge_de_arista[self.Hi] = np.arange(len(self.Hi))
        self.fon = np.ones(len(self.F), bool)
        self.v0 = volumen(X, F); self.volumen = self.v0
        m_i = float(p["masa_kg"]) / n
        w = np.full(n, 1.0 / m_i, np.float32); self.cuello = u < float(p["cuello_u"]); self.w = w
        # uniones al lecho: vertices posteriores (cara al higado, -z) de la region corporal
        N = normales(X, F); gap = float(p["union_mm"]) * 1e-3
        u0, u1 = p["union_u"]
        post = (N[:, 2] < -0.35) & (u > u0) & (u < u1) & ~self.cuello
        self.aon = post.astype(np.int32); self.apos = (X - N * gap).astype(np.float32)
        self.alen = np.full(n, gap, np.float32); self.att_t = np.zeros(n, np.float32); self.n_uniones0 = int(post.sum())
        self.non = self.cuello.astype(np.int32); self.npos = self.x0.copy(); self.nlen = np.zeros(n, np.float32)
        self.uniones_rotas = 0; self.perforaciones = 0; self._perf_t = -9.0; self._perf_p = None; self.perforada = False
        self._over_t = 0.0; self._t_st = None; self._tear_t = -9.0; self._ev_t = -9.0; self._perf_en_t = 0.0
        # colisiones: capsulas del solver sin las de la propia vesicula ni el segmento 0 (ficticio)
        sv = tissue.solver; self.ns = int(sv.ns)
        self.cm = np.ones(self.ns, np.int32); self.cm[0] = 0
        for si, (n0, k) in getattr(sv, "seg_ini", {}).items():
            if tissue.scene.structures[si].get("kind") == "vesicula":
                self.cm[n0:n0 + k] = 0
        self.cm0 = self.cm.astype(bool); self._caps_sync(forzar=True)
        # 1.3.74 (Phys P1-2) vesicula.capsula_viva (OFF): la grasa choca con la vesicula DEFORMADA, no con su forma de reposo
        self.caps_viva = _on(p.get("capsula_viva", False)); self._cv = None; self._cv_ult = None
        self._cv_host = None; self._cv_host_ok = False; self._cv_sync_hecho = False
        # 1.3.76: vesicula.reduccion_determinista (OFF; perfil_174 lo enciende): en GPU el volumen de la vesicula se reduce en
        # serie (orden fijo) en vez de con atomicos, para que perfil_174 de el mismo resultado en corridas repetidas.
        self.reduccion_det = _on(p.get("reduccion_determinista", False))
        if self.caps_viva:
            self._cv_preparar()
        marg = float(p["margen_mm"]) * 1e-3
        ex = np.zeros((n, self.ns), np.int32)
        for s in range(self.ns):
            if self.cm[s]:
                a, b = self.ca[s], self.cb[s]; ab = b - a; t = np.clip(((X - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
                ex[:, s] = (np.linalg.norm(X - (a + t[:, None] * ab), axis=1) < self.cr[s] + marg + 1e-4)
        self.exentos = ex; self.n_exentos = int(ex.sum())
        # ndarrays Taichi
        f32, i32 = ti.f32, ti.i32
        def vec(a):
            q = ti.Vector.ndarray(3, f32, len(a)); q.from_numpy(np.asarray(a, np.float32)); return q
        def sca(a, dt):
            q = ti.ndarray(dt, shape=len(a)); q.from_numpy(np.asarray(a)); return q
        def mat(a):
            q = ti.ndarray(i32, shape=a.shape); q.from_numpy(np.asarray(a, np.int32)); return q
        self.g_x, self.g_xp, self.g_v = vec(self.x), vec(self.x), vec(np.zeros((n, 3))); self.g_tgt = vec(self.x); self.g_grad = vec(np.zeros((n, 3)))
        self.g_w = sca(w, f32); self.kin = np.zeros(n, np.int32); self.g_kin = sca(self.kin, i32)
        self.g_ea, self.g_eb = sca(self.E[:, 0], i32), sca(self.E[:, 1], i32); self.g_erest = sca(self.erest, f32); self.g_eon = sca(self.eon, i32)
        self.g_eidx = mat(tabla_colores(ce, nce))
        self.g_ha, self.g_hb = sca(self.H[:, 0], i32), sca(self.H[:, 1], i32); self.g_hrest = sca(self.hrest, f32); self.g_hon = sca(self.hon, i32)
        self.g_hidx = mat(tabla_colores(ch, nch))
        self.g_aon = sca(self.aon, i32); self.g_apos = vec(self.apos); self.g_alen = sca(self.alen, f32)
        self.g_non = sca(self.non, i32); self.g_npos = vec(self.npos); self.g_nlen = sca(self.nlen, f32)
        self.g_F = mat(self.F); self.g_ex = mat(ex); self.g_cm = sca(self.cm, i32)
        self.g_ca, self.g_cb = vec(self.ca), vec(self.cb); self.g_cr = sca(self.cr, f32)
        self.par = np.array([self.v0, p["alpha_vol"], 1.0, self.v0], np.float32); self.g_par = sca(self.par, f32)
        # 1.3.76: caras incidentes por vertice, en orden de cara (reduccion determinista del gradiente de volumen en GPU)
        _inc = [[] for _ in range(n)]
        for _f in range(len(self.F)):
            for _c in range(3):
                _inc[int(self.F[_f, _c])].append(4 * _f + _c)
        _km = max(1, max(len(q) for q in _inc)); _vf = np.zeros((n, _km), np.int32)
        for _i, _l in enumerate(_inc):
            _vf[_i, :len(_l)] = _l
        self.g_vf = mat(_vf); self.g_vfn = sca(np.array([len(q) for q in _inc], np.int32), i32)
        self.K = _kernels()
        self._fus = bool(self.K.get("gpu1") is not None and p.get("fusion_gpu", True)); self._kin_up = None
        if self._fus:                                    # 1.3.68: gradiente plano y escalares de reduccion del kernel fusionado de GPU
            self.g_gradf = sca(np.zeros(3 * n), f32); self.g_scr = sca(np.zeros(8 + 4 * 512), f32)   # 1.3.76: parciales por hilo (reduccion determinista)
        self.grabs = {}; self.dormida = False; self._quieto = 0; self._t_ant = None
        self.F_vis = self.F; self._vis_ver = 0
        self.max_stretch = 1.0; self.tgt = self.x.copy()
        self.att_rot_t = np.full(n, -1.0, np.float32)                  # 1.3.68: instante de rotura de cada union (metrica del lecho)
        self.fondo = None
        if _on(p.get("fondo_fijo", False)):                            # 1.3.68 (OFF): el fondo fijo a craneal (el ayudante, sin pinza dibujada)
            self.fondo = np.nonzero(self.u > float(p["fondo_u"]))[0]
            self.kin[self.fondo] = 1; self.tgt[self.fondo] = self._fondo_tgt(); self._subir_kin()
        self.ms = []; self._cull(); self.calentar(); self._asentar()

    # ------------------------------------------------------------ capsulas del solver
    def _cv_preparar(self):
        """Para cada subsegmento del solver de las estructuras kind == vesicula: anillo u del cascaron mas cercano a cada
        extremo, en reposo (centroide y radio medio del anillo)."""
        sv = self.T.solver; sts = self.T.scene.structures
        u = np.asarray(self.u, float); X0 = self.x0.astype(float)
        bins = np.clip(np.round(u * 40).astype(int), 0, 40)
        rings = {}
        for b in np.unique(bins):
            m = bins == b
            c = X0[m].mean(0)
            rings[int(b)] = (np.nonzero(m)[0], c, float(np.linalg.norm(X0[m] - c, axis=1).mean()))
        keys = sorted(rings)
        cen = np.array([rings[k][1] for k in keys])
        sa = sv.sa.to_numpy().astype(float); sb = sv.sb.to_numpy().astype(float)
        segs = []
        for si, st in enumerate(sts):
            if st.get("kind") == "vesicula" and si in sv.seg_ini:
                n0, k = sv.seg_ini[si]
                for s_ in range(n0, n0 + k):
                    ia = keys[int(np.argmin(np.linalg.norm(cen - sa[s_], axis=1)))]
                    ib = keys[int(np.argmin(np.linalg.norm(cen - sb[s_], axis=1)))]
                    segs.append((s_, ia, ib))
        self._cv = {"segs": segs, "rings": rings}

    def _capsula_viva(self):
        """Cada cuadro: extremos = centroide actual del anillo + (extremo de reposo - centroide de reposo); radio = radio de
        reposo x (radio medio actual / de reposo) del anillo. Escribe sa/sb/sr solo si cambiaron."""
        if not self._cv or not self._cv["segs"]:
            return
        sv = self.T.solver; x = self.x.astype(float)
        cur = {}
        for k, (idx, c0, r0) in self._cv["rings"].items():
            c = x[idx].mean(0)
            cur[k] = (c, c - c0, float(np.linalg.norm(x[idx] - c, axis=1).mean()) / max(r0, 1e-9))
        # 1.3.76: copia en el host de sa/sb/sr mientras nadie mas las escriba (mismo valor bit a bit que releerlas de la GPU;
        # evita 3 lecturas de GPU por cuadro). Si otro codigo las escribe (_caps_sync ve un cambio), se releen.
        hc = getattr(self, "_cv_host", None)
        if hc is not None and self._cv_host_ok and getattr(self, "_cv_sync_hecho", False):
            sa, sb, sr = (q.copy() for q in hc)
        else:
            sa = sv.sa.to_numpy(); sb = sv.sb.to_numpy(); sr = sv.sr.to_numpy()
        base = getattr(self.T.solver, "_cv_base", None)
        if base is None:
            base = self.T.solver._cv_base = (sa.copy(), sb.copy(), sr.copy())
        for s_, ia, ib in self._cv["segs"]:
            sa[s_] = base[0][s_] + cur[ia][1]; sb[s_] = base[1][s_] + cur[ib][1]
            sr[s_] = base[2][s_] * 0.5 * (cur[ia][2] + cur[ib][2])
        key = (sa.tobytes(), sb.tobytes(), sr.tobytes())
        if key != self._cv_ult:
            self._cv_ult = key
            sv.sa.from_numpy(sa); sv.sb.from_numpy(sb); sv.sr.from_numpy(sr)
        self._cv_host = (sa.copy(), sb.copy(), sr.copy()); self._cv_host_ok = bool(getattr(self, "_cv_sync_hecho", False))
        self._cv_sync_hecho = False

    def _caps_sync(self, forzar=False):
        sv = self.T.solver; ca, cb, cr = sv.sa.to_numpy(), sv.sb.to_numpy(), sv.sr.to_numpy()
        cambio = forzar or not (np.array_equal(ca, self.ca) and np.array_equal(cb, self.cb) and np.array_equal(cr, self.cr))
        if getattr(self, "caps_viva", False):
            self._cv_sync_hecho = True
            if self._cv_host_ok and not (np.array_equal(ca, self._cv_host[0]) and np.array_equal(cb, self._cv_host[1])
                                         and np.array_equal(cr, self._cv_host[2])):
                self._cv_host_ok = False      # 1.3.76: otro codigo cambio las capsulas del solver
        if cambio:
            self.ca, self.cb, self.cr = ca.copy(), cb.copy(), cr.copy()
            if hasattr(self, "g_ca"):
                self.g_ca.from_numpy(self.ca); self.g_cb.from_numpy(self.cb); self.g_cr.from_numpy(self.cr)
        return cambio

    def calentar(self):
        """Compila los kernels (una vez por proceso, con cache en disco) y deja el estado intacto."""
        x0 = self.g_x.to_numpy().copy()
        self._subpasos(1.0 / 60.0, 1)
        self.g_x.from_numpy(x0); self.g_v.from_numpy(np.zeros((self.n, 3), np.float32))

    def _asentar(self, max_frames=150):
        """Asienta el cascaron bajo su propio peso al crearlo (una vez, como mucho max_frames cuadros): asi nace dormido y sin
        coste en reposo, y el primer cuadro de juego no ve el asentamiento."""
        self.x = self.x0.copy(); xa = self.x0.copy()
        for _ in range(int(max_frames)):
            self._subpasos(1.0 / 60.0, int(self.p["substeps"]))
            xn = self.g_x.to_numpy(); mov = float(np.abs(xn - xa).max()); xa = xn
            if mov < 2e-6:
                self._quieto = 20
                break
        self.x = xa; self.xprev = xa.copy(); self.volumen = float(self.g_par.to_numpy()[3])
        if self._quieto >= 20 and self.p["dormir"]:
            self.dormida = True

    # ------------------------------------------------------------ 1.3.72 (OFF): cuello con correa y fondo semifijo
    def _a_n(self):
        p = self.p
        if _on(p.get("acople_cistico", False)):
            return float(p["cuello_alpha_acople"])
        return float(p["cuello_alpha"])

    def _correa_cuello(self):
        """acople_cistico: el ancla de cada vertice del cuello = reposo + desplazamiento recortado a cuello_correa_mm (dentro: sin correccion)."""
        if not self.non.any():
            return
        c = self.cuello; d = (self.x[c] - self.x0[c]).astype(np.float64); n = np.linalg.norm(d, axis=1)
        L = float(self.p["cuello_correa_mm"]) * 1e-3
        f = np.minimum(1.0, L / np.maximum(n, 1e-12))
        npos = self.npos.copy(); npos[c] = (self.x0[c] + d * f[:, None]).astype(np.float32)
        if not np.array_equal(npos, self.npos):
            self.npos = npos; self.g_npos.from_numpy(self.npos)

    def _fondo_tgt(self):
        off = self.__dict__.get("fondo_off")
        return self.x0[self.fondo] if off is None else (self.x0[self.fondo] + off).astype(np.float32)

    def _fondo_semifijo(self, g, q):
        """fondo_semifijo: un agarre del fondo desplaza el ancla cinematica del fondo (acotada) y la deja ahi."""
        p = self.p
        if float(np.mean(self.u[g["idx"]])) < float(p["fondo_u"]) - 0.15:
            return
        d = (np.asarray(q, float) + np.asarray(g["off"], float).mean(0)) - self.x0[g["idx"]].mean(0)
        cd = np.asarray(p["fondo_dir_craneal"], float); cd = cd / max(float(np.linalg.norm(cd)), 1e-9)
        a = float(np.clip(d @ cd, 0.0, float(p["fondo_craneal_mm"]) * 1e-3))
        r = d - (d @ cd) * cd; nr = float(np.linalg.norm(r)); Lr = float(p["fondo_correa_mm"]) * 1e-3
        if nr > Lr:
            r = r * (Lr / nr)
        self.fondo_off = (a * cd + r).astype(np.float32)
        self.tgt[self.fondo] = self._fondo_tgt()

    # ------------------------------------------------------------ fisica
    def _subpasos(self, dt, ns):
        p, K = self.p, self.K; h = dt / ns; mg = float(p["margen_mm"]) * 1e-3
        if K["cpu"]:
            K["frame"](self.g_x, self.g_xp, self.g_v, self.g_w, self.g_kin, self.g_tgt, self.g_aon, self.g_apos, self.g_alen, self.g_ea, self.g_eb,
                       self.g_erest, self.g_eon, self.g_eidx, self.g_ha, self.g_hb, self.g_hrest, self.g_hon, self.g_hidx, self.g_F, self.g_grad,
                       self.g_par, self.g_ca, self.g_cb, self.g_cr, self.g_cm, self.g_ex, self.g_non, self.g_npos, self.g_nlen, ns, int(p["iter_dist"]), h,
                       float(p["gravedad_m_s2"]), float(p["amortiguamiento_1_s"]), float(p["alpha_dist"]), float(p["alpha_flex"]),
                       float(p["alpha_union"]), self._a_n(), mg)
            return
        if self._fus:
            try:
                K["gpu1"](self.g_x, self.g_xp, self.g_v, self.g_w, self.g_kin, self.g_tgt, self.g_aon, self.g_apos, self.g_alen, self.g_ea, self.g_eb,
                          self.g_erest, self.g_eon, self.g_eidx, self.g_ha, self.g_hb, self.g_hrest, self.g_hon, self.g_hidx, self.g_F, self.g_gradf,
                          self.g_scr, self.g_par, self.g_ca, self.g_cb, self.g_cr, self.g_cm, self.g_ex, self.g_non, self.g_npos, self.g_nlen, ns,
                          int(p["iter_dist"]), h, float(p["gravedad_m_s2"]), float(p["amortiguamiento_1_s"]), float(p["alpha_dist"]),
                          float(p["alpha_flex"]), float(p["alpha_union"]), self._a_n(), mg,
                          1 if _on(p.get("reduccion_determinista", False)) else 0, self.g_vf, self.g_vfn)
                return
            except Exception as e:                       # el kernel fusionado no compilo / no lanzo: kernels sueltos (como 1.3.67)
                self._fus = False; self.fusion_error = repr(e)[:300]
                print("[aviso] vesicula: kernel fusionado de GPU no disponible, kernels sueltos:", self.fusion_error)
        for _ in range(ns):
            K["pred"](self.g_x, self.g_xp, self.g_v, self.g_w, self.g_kin, self.g_tgt, h, float(p["gravedad_m_s2"]), float(p["amortiguamiento_1_s"]))
            K["union"](self.g_x, self.g_w, self.g_aon, self.g_apos, self.g_alen, float(p["alpha_union"]))
            K["union"](self.g_x, self.g_w, self.g_non, self.g_npos, self.g_nlen, self._a_n())
            for _it in range(int(p["iter_dist"])):
                K["edges"](self.g_x, self.g_w, self.g_ea, self.g_eb, self.g_erest, self.g_eon, self.g_eidx, float(p["alpha_dist"]))
                K["edges"](self.g_x, self.g_w, self.g_ha, self.g_hb, self.g_hrest, self.g_hon, self.g_hidx, float(p["alpha_flex"]))
            K["vol"](self.g_x, self.g_w, self.g_F, self.g_grad, self.g_par)
            K["col"](self.g_x, self.g_w, self.g_ca, self.g_cb, self.g_cr, self.g_cm, self.g_ex, mg)
            K["vel"](self.g_x, self.g_xp, self.g_v, self.g_w, self.g_kin, h)

    def _cull(self):
        """Capsulas a < 15 mm de la caja de la vesicula (el resto no entra al bucle de colision). Sube cm solo si cambia."""
        lo, hi = self.x.min(0) - 0.015, self.x.max(0) + 0.015
        a, b, r = self.ca, self.cb, self.cr[:, None]
        l2, h2 = np.minimum(a, b) - r, np.maximum(a, b) + r
        cerca = np.all((l2 <= hi) & (h2 >= lo), axis=1)
        cm = (self.cm0 & cerca).astype(np.int32)
        if not np.array_equal(cm, self.cm):
            self.cm = cm; self.g_cm.from_numpy(cm)

    def _subir_kin(self):
        if self._kin_up is None or not np.array_equal(self._kin_up, self.kin):       # 1.3.68: kin solo si cambia (una subida menos por cuadro)
            self.g_kin.from_numpy(self.kin); self._kin_up = self.kin.copy()
        self.g_tgt.from_numpy(self.tgt.astype(np.float32))

    # ------------------------------------------------------------ agarre (fondo o Hartmann)
    def try_grasp(self, hand, p, now):
        """Cierra la pinza en p: agarra los vertices a < agarre_radio_mm (como mucho agarre_max) si p esta a <= radio de la pared.
        Solo en la region fondo (u > 0,6) o Hartmann (0,08 < u < 0,35); el cuerpo entre medias no se agarra aqui (agarre de tejido)."""
        pr = self.p; d = np.linalg.norm(self.x - np.asarray(p, float), axis=1)
        if _on(pr.get("agarre_cuerpo", False)):          # 1.3.71 (OFF): todo el cuerpo salvo el cuello
            zona = self.u > float(pr["cuello_u"])
        else:
            zona = (self.u > 0.6) | ((self.u > float(pr["cuello_u"])) & (self.u < 0.35))
        ok = zona & ~self.cuello & (d < float(pr["agarre_radio_mm"]) * 1e-3)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            return False
        idx = idx[np.argsort(d[idx])[:int(pr["agarre_max"])]]
        self.grabs[hand] = {"idx": idx, "off": (self.x[idx] - np.asarray(p, float)).astype(np.float32), "t0": now}
        self.n_agarres = getattr(self, "n_agarres", 0) + 1     # 1.3.71: solo contador (informes de replay)
        if float(pr.get("agarre_correa_mm", 0.0)) > 0.0 or _on(pr.get("plano_agarre", False)):
            self.grabs[hand]["q"] = np.asarray(p, np.float32).copy(); self.grabs[hand]["anchor"] = np.asarray(p, float).copy()   # 1.3.71
        self.dormida = False; self._quieto = 0
        return True

    def soltar(self, hand):
        g = self.grabs.pop(hand, None)
        if g is not None:
            self.kin[g["idx"]] = 0
            if self.fondo is not None:
                self.kin[self.fondo] = 1; self.tgt[self.fondo] = self._fondo_tgt()
            self._subir_kin(); self.dormida = False; self._quieto = 0

    def liberar_cuello(self, now):
        """1.3.68 (spec s.4 anclas 4 y 5, lado de la pieza): tras cortar el cistico el cuello ya no esta sujeto por el conducto."""
        if self.non.any():
            self.non[:] = 0; self.g_non.from_numpy(self.non); self.dormida = False; self._quieto = 0
            self.T._event("vesicula_cuello_liberado", now)

    def tiene_agarre(self, hand=None):
        return bool(self.grabs) if hand is None else hand in self.grabs

    def reintento_s(self):
        """1.3.71: ventana de reintento de agarre tras el cierre (0 = solo el cuadro del cierre, 1.3.70)."""
        try:
            return max(0.0, float(self.p.get("agarre_reintento_s", 0.0)))
        except (TypeError, ValueError):
            return 0.0

    def ray_hit(self, o, d):
        """1.3.71 (vesicula.snap): primer punto de la pared vesicular visible en el rayo o + t d (Moller-Trumbore) o None."""
        F = self.F_vis if len(getattr(self, "F_vis", ())) else self.F
        if not len(F):
            return None
        o = np.asarray(o, float); d = np.asarray(d, float); d = d / max(float(np.linalg.norm(d)), 1e-12)
        x = np.asarray(self.x, float); a = x[F[:, 0]]; e1 = x[F[:, 1]] - a; e2 = x[F[:, 2]] - a
        pv = np.cross(d, e2); det = (e1 * pv).sum(1)
        ok = np.abs(det) > 1e-12; inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - a; u = (tv * pv).sum(1) * inv
        qv = np.cross(tv, e1); v = (qv * d).sum(1) * inv; t = (qv * e2).sum(1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        if not hit.any():
            return None
        return o + d * float(t[hit].min())

    def _suelta_exceso(self, now, causa):
        """1.3.71: suelta todos los agarres de la vesicula (traccion excesiva); aviso sobre el tejido, nunca sobre la pinza."""
        for hand in list(self.grabs):
            g = self.grabs[hand]; c = self.x[g["idx"]].mean(0)
            self.soltar(hand)
            self.sueltas_exceso = getattr(self, "sueltas_exceso", 0) + 1
            fx = getattr(self.T, "fx", None)
            if fx is not None:
                fx.force(c, now, hand)
            self.T._event("vesicula_agarre_liberado", now, causa=causa, mano=hand)
        self.T._banner("TRACCIÓN EXCESIVA · AGARRE LIBERADO", now, 1.5)

    # ------------------------------------------------------------ energia / rotura / perforacion
    def _energia(self, tools, dt, now):
        pr = self.p
        for hand, tl in tools.items():
            pos = tl.get("pos")
            if pos is None or not tl.get("cautery"):
                continue
            q = np.asarray(pos, float); dw = np.linalg.norm(self.x - q, axis=1); iw = int(np.argmin(dw)); dwall = float(dw[iw])
            act = self.aon > 0
            da = np.full(self.n, 1e9)
            if act.any():
                da[act] = np.linalg.norm(self.apos[act] - q, axis=1)
            dmin_a = float(da.min()); self.dormida = False; self._quieto = 0
            r_u = float(pr["union_energia_mm"]) * 1e-3
            if dmin_a <= r_u:
                cerca = da <= r_u; self.att_t[cerca] += dt
                rotas = np.nonzero(cerca & (self.att_t >= float(pr["union_energia_s"])))[0]
                if len(rotas):
                    self._romper_uniones(rotas, now, "energia")
            elif self.att_t.any():
                self.att_t = np.maximum(self.att_t - 0.5 * dt, 0.0)
            if dwall <= float(pr["perf_energia_mm"]) * 1e-3 and dwall < dmin_a and not self.perforada:
                self._perf_en_t += dt
                if self._perf_en_t >= float(pr["perf_energia_s"]):
                    self._perforar(self.x[iw].copy(), now, "energia", None)
            elif dwall > float(pr["perf_energia_mm"]) * 1e-3 * 1.5:
                self._perf_en_t = max(0.0, self._perf_en_t - dt)

    def _romper_uniones(self, idx, now, causa):
        idx = np.asarray(idx, np.int64); idx = idx[self.aon[idx] > 0]
        if not len(idx):
            return
        self.att_rot_t[idx] = now
        self.aon[idx] = 0; self.att_t[idx] = 0.0; self.g_aon.from_numpy(self.aon); self.uniones_rotas += int(len(idx))
        self.dormida = False; self._quieto = 0
        if now - self._ev_t > 0.5:
            self._ev_t = now
            self.T._event("vesicula_union_rota", now, causa=causa, rotas=int(self.uniones_rotas), quedan=int((self.aon > 0).sum()))

    def _perforar(self, punto, now, causa, arista):
        if _on(self.p.get("perf_episodio", False)):      # 1.3.69: un episodio = actividad de perforacion sin huecos > perf_episodio_gap_s
            nueva = (self._perf_p is None) or (now - self._perf_t > float(self.p.get("perf_episodio_gap_s", 3.0)))
        else:
            nueva = (now - self._perf_t > 1.0) or (self._perf_p is None) or float(np.linalg.norm(punto - self._perf_p)) > 0.015
        self._perf_t = now; self._perf_p = np.asarray(punto, float).copy()
        if nueva:
            self.perforaciones += 1
            self.T._event("vesicula_perforada", now, causa=causa, bilis=True, n=int(self.perforaciones), punto_mm=[round(float(c) * 1000, 1) for c in punto])
            self.T._banner("PERFORACIÓN DE LA VESÍCULA: FUGA DE BILIS", now)
        if not self.perforada:
            self.perforada = True; self.par[2] = 0.0; self.g_par.from_numpy(self.par)    # el cascaron deja de estar cerrado
        if arista is not None:
            self._abrir_arista(arista)
        else:                                      # energia: abre la arista mas cercana al punto
            mid = 0.5 * (self.x[self.E[:, 0]] + self.x[self.E[:, 1]]); self._abrir_arista(int(np.argmin(np.linalg.norm(mid - punto, axis=1))))
        self.dormida = False; self._quieto = 0

    def _abrir_arista(self, e):
        if not self.eon[e]:
            return
        self.eon[e] = 0; self.g_eon.from_numpy(self.eon)
        h = self.hinge_de_arista[e]
        if h >= 0:
            self.hon[h] = 0; self.g_hon.from_numpy(self.hon)
        for f in self.ef[e]:
            if f >= 0:
                self.fon[f] = False
        self.F_vis = self.F[self.fon]; self._vis_ver += 1

    def _stretch(self, now):
        a, b = self.x[self.E[:, 0]], self.x[self.E[:, 1]]
        st = np.linalg.norm(a - b, axis=1) / np.maximum(self.erest, 1e-9); st[(self.eon == 0) | ~self.eval_] = 0.0
        e = int(np.argmax(st))
        self.max_stretch = float(st[e])
        sx_ = _on(self.p.get("suelta_exceso", False)) and bool(self.grabs)
        if sx_:                                             # 1.3.71 (OFF): suelta antes de perforar
            if st[e] > float(self.p.get("suelta_stretch", 1.65)):
                if self.reloj_sim:                  # 1.3.74 (Phys P1-1, OFF)
                    self._sx_t = getattr(self, "_sx_t", 0.0) + float(getattr(self, "_dt_cuadro", 1.0 / 60.0))
                else:
                    self._sx_t = getattr(self, "_sx_t", 0.0) + (max(now - self._t_st, 0.0) if self._t_st is not None else 0.0)
                if self._sx_t >= float(self.p.get("suelta_s", 0.1)):
                    self._sx_t = 0.0; self._suelta_exceso(now, "estiramiento")
            else:
                self._sx_t = 0.0
        if st[e] > float(self.p["perf_stretch"]):          # sostenido perf_stretch_s (los picos de un cuadro no perforan)
            if self.reloj_sim:                      # 1.3.74 (Phys P1-1, OFF): tiempo de simulacion, no de pared
                self._over_t += float(getattr(self, "_dt_cuadro", 1.0 / 60.0))
            else:
                self._over_t += max(now - self._t_st, 0.0) if self._t_st is not None else 0.0
            if self._over_t >= float(self.p["perf_stretch_s"]):
                for e in np.nonzero(st > float(self.p["perf_stretch"]))[0][:8]:
                    self._perforar(0.5 * (self.x[self.E[e, 0]] + self.x[self.E[e, 1]]).astype(float), now, "traccion", int(e))
        else:
            self._over_t = 0.0
        self._t_st = now
        # union: stretch > union_stretch rompe
        act = self.aon > 0
        if act.any():
            ln = np.linalg.norm(self.x - self.apos, axis=1) / self.alen
            rotas = np.nonzero(act & (ln > float(self.p["union_stretch"])))[0]
            hold = float(self.p.get("union_hold_s", 0.0))
            if hold > 0.0:                          # 1.3.69: la union aguanta union_hold_s por encima del umbral antes de romperse
                ou = self.__dict__.get("_un_over")
                if ou is None or len(ou) != len(ln):
                    ou = self._un_over = np.zeros(len(ln))
                tu = self.__dict__.get("_un_t"); self._un_t = now
                if self.reloj_sim:                  # 1.3.74 (Phys P1-1, OFF): mismo tope de 0,25 s
                    dtu = 0.0 if tu is None else min(float(getattr(self, "_dt_cuadro", 1.0 / 60.0)), 0.25)
                else:
                    dtu = 0.0 if tu is None else min(max(now - tu, 0.0), 0.25)
                sobre = act & (ln > float(self.p["union_stretch"]))
                ou[sobre] += dtu; ou[~sobre] = 0.0
                rotas = np.nonzero(sobre & (ou >= hold))[0]
                sobre_s = sobre
                u_inf = float(self.p.get("suelta_infundibulo_u", 0.0) or 0.0)
                if u_inf > 0.0:                     # 1.3.74 (Anat P0-2, 0 = OFF): las uniones del infundibulo (u < u_inf) no
                    sobre_s = sobre & (np.asarray(self.u) >= u_inf)   # disparan la suelta por union_lecho; la rotura no cambia
                if _on(self.p.get("suelta_exceso", False)) and self.grabs and sobre_s.any() \
                        and float(ou[sobre_s].max()) >= min(float(self.p.get("suelta_union_s", 0.15)), hold):
                    self._suelta_exceso(now, "union_lecho")     # 1.3.71 (OFF): suelta ANTES de que la union se rompa
                    ou[:] = 0.0; rotas = rotas[:0]
            tope = float(self.p.get("union_traccion_max_pct", 0.0))
            if tope > 0.0 and len(rotas):                  # 1.3.71 (OFF): la traccion sola solo rompe hasta el tope; el resto, con energia
                quedan = int(tope / 100.0 * float(self.n_uniones0)) - int(getattr(self, "rotas_traccion", 0))
                rotas = rotas[:max(quedan, 0)]
                self.rotas_traccion = int(getattr(self, "rotas_traccion", 0)) + len(rotas)
            if len(rotas):
                self._romper_uniones(rotas, now, "stretch")

    # ------------------------------------------------------------ paso
    def update(self, now, tools, dt):
        import time as _t
        t0 = _t.perf_counter(); pr = self.p
        dt = float(min(max(dt, 0.0), 1.0 / 30.0))
        if dt <= 0.0:
            return
        self._dt_cuadro = float(dt)
        capcambio = self._caps_sync() if (getattr(self.T, "vasos_proc", None) is not None or getattr(self.T, "vloop", None) is not None) else False
        if capcambio:
            self.dormida = False; self._quieto = 0
        self._energia(tools, dt, now)
        if self.grabs:
            self.tgt = self.x.copy().astype(np.float32); self.kin[:] = 0
            if self.fondo is not None:
                self.kin[self.fondo] = 1; self.tgt[self.fondo] = self._fondo_tgt()
            for hand, g in list(self.grabs.items()):
                tl = tools.get(hand); pos = None if tl is None else tl.get("pos")
                if pos is None:
                    self.soltar(hand); continue
                q = np.asarray(pos, np.float32)
                cm_ = float(pr.get("agarre_correa_mm", 0.0))
                if cm_ > 0.0 and g.get("q") is not None:    # 1.3.71 (OFF): correa del agarre de la vesicula
                    dq = q - g["q"]; nq = float(np.linalg.norm(dq))
                    if nq > cm_ * 1e-3:
                        q = (g["q"] + dq * (cm_ * 1e-3 / nq)).astype(np.float32); g["lim"] = g.get("lim", 0) + 1
                    g["q"] = q.copy()
                if self.fondo is not None and _on(pr.get("fondo_semifijo", False)):   # 1.3.72 (OFF)
                    self._fondo_semifijo(g, q)
                self.tgt[g["idx"]] = q + g["off"]; self.kin[g["idx"]] = 1
            if self.grabs:
                self._subir_kin()
        if self.dormida and pr["dormir"] and not self.grabs:
            self.ms.append((_t.perf_counter() - t0) * 1000.0); return
        self._cull()
        if _on(pr.get("acople_cistico", False)):         # 1.3.72 (OFF): cuello con correa (el cistico lo sigue en acople_cistico.py)
            self._correa_cuello()
        self._subpasos(dt, int(pr["substeps"]))
        self.x = self.g_x.to_numpy()
        mov = float(np.abs(self.x - self.xprev).max()); self.xprev = self.x
        self._quieto = self._quieto + 1 if (mov < 2e-6 and not self.grabs) else 0
        if self._quieto >= 20 and pr["dormir"]:
            self.dormida = True
        self.volumen = volumen(self.x, self.F) if self._fus else float(self.g_par.to_numpy()[3])   # GPU fusionada: sin lectura extra de par
        self._stretch(now)
        if self.caps_viva:                          # 1.3.74 (Phys P1-2, OFF): capsulas del solver = vesicula deformada
            self._capsula_viva()
        self.ms.append((_t.perf_counter() - t0) * 1000.0)

    def estado(self):
        out = {"perforaciones": int(self.perforaciones), "uniones_rotas": int(self.uniones_rotas), "uniones_quedan": int((self.aon > 0).sum()),
               "volumen_ml": round(self.volumen * 1e6, 2), "v0_ml": round(self.v0 * 1e6, 2), "dormida": bool(self.dormida)}
        if any(_on(self.p.get(k, False)) for k in ("suelta_exceso", "agarre_cuerpo", "plano_agarre", "snap")) \
                or float(self.p.get("agarre_correa_mm", 0.0)) > 0 or float(self.p.get("agarre_reintento_s", 0.0)) > 0 \
                or float(self.p.get("union_traccion_max_pct", 0.0)) > 0:      # 1.3.71: solo con alguna bandera nueva (OFF = mismo informe)
            out["v171"] = {"sueltas_exceso": int(getattr(self, "sueltas_exceso", 0)), "rotas_traccion": int(getattr(self, "rotas_traccion", 0))}
        return out

