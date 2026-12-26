"""1.3.44: contexto anatomico procedural alrededor de la zona de trabajo (plan_cavidad_colecisto.md rev. 2).

Cada organo del JSON (procedures.<proc>.contexto) es una lista de PRIMITIVAS analiticas; de ellas salen a la vez la
malla visible (una sola malla fusionada, subida una vez a la GPU) y el SDF de contacto (contexto_contacto.py), asi lo
que se ve y lo que se detecta coinciden por construccion. Solo numpy (se prueba sin GPU). Unidades SI, mismos ejes que
el campo: x medial->lateral, y craneal->caudal, z hacia la optica.

Primitivas:
  elipsoide  c, r (3 radios), corte opcional {n, d}: se conserva n.p <= d (cara plana, p. ej. la cara posterior)
  capsulas   pts (polilinea), r (radio por punto), haustras opcional {amp, paso} (solo malla, |amp| <= 1,5 mm)
  placa      x0,x1,y0,y1, z0, amp, ondas: superficie z = z0 + amp*ondas(x,y); SDF de un solo lado (debajo = dentro)
  lamina     o (esquina), u, v (aristas; v se ortogonaliza contra u), e (semiespesor): rectangulo barrido por una esfera
             de radio e; SDF EXACTO (1.3.45, falciforme: un elipsoide aplanado daba 3-9 mm de error malla/SDF)
Geometria y posiciones APROXIMADAS (docentes, revisables por Anat). Sin assets externos."""
import copy
import math
import time

import numpy as np

# material -> id del shader (contexto_vis.FS_CTX)
MATERIALES = {"higado": 1, "serosa": 2, "colon": 3, "epiplon": 4, "peritoneo": 5, "ligamento": 6, "vesicula": 7, "grasa": 8}
LOD = {"test": 0.6, "baja": 1.0, "media": 1.4, "alta": 1.8, "ultra": 2.2}
CLASES = ("hueca", "solido", "ligamento", "grasa", "pared", "pieza")


# ------------------------------------------------------------------ SDF (vectorizado sobre puntos P (N,3))
def sdf_elipsoide(P, c, r, corte=None):
    """Aproximacion de la distancia con signo a un elipsoide (Quilez: k0*(k0-1)/k1), recortado por un semiespacio."""
    q = (P - np.asarray(c, float)) / np.asarray(r, float)
    k0 = np.linalg.norm(q, axis=-1); k1 = np.linalg.norm(q / np.asarray(r, float), axis=-1)
    d = k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)
    if corte:
        n = np.asarray(corte["n"], float); n = n / np.linalg.norm(n)
        d = np.maximum(d, P @ n - float(corte["d"]))
    return d


def sdf_capsulas(P, pts, r):
    """Cadena de capsulas de radio interpolado (cono redondeado aproximado)."""
    pts = np.asarray(pts, float); r = np.broadcast_to(np.asarray(r, float), (len(pts),))
    best = np.full(len(P), np.inf)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]; ab = b - a
        t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1) - (r[i] + t * (r[i + 1] - r[i]))
        best = np.minimum(best, d)
    return best


def placa_z(x, y, pr):
    z0, amp = float(pr.get("z0", 0.0)), float(pr.get("amp", 0.0))
    z = z0 + amp * (0.6 * np.sin(x * 61.0 + 1.3) * np.sin(y * 47.0 + 0.4) + 0.4 * np.sin(x * 23.0 - y * 31.0))
    bd = pr.get("borde")
    if bd:                                     # 1.3.61 (Anat): borde irregular que cae bajo el suelo (sin aristas rectas)
        x = np.asarray(x, float); y = np.asarray(y, float)
        e = np.minimum(np.minimum(x - pr["x0"], pr["x1"] - x), np.minimum(y - pr["y0"], pr["y1"] - y))
        rz = float(bd.get("ruido", 0.005)) * (0.55 * np.sin(x * 157.0 + y * 31.0 + 0.7) + 0.45 * np.sin(y * 211.0 - x * 53.0 + 2.1))
        w = float(bd.get("ancho", 0.008)); s = np.clip((e - rz) / w, 0.0, 1.0)
        z = z - float(bd.get("caida", 0.006)) * (1.0 - s * s * (3.0 - 2.0 * s))
    return z


def sdf_placa(P, pr):
    """Columna bajo una superficie ondulada limitada al rectangulo (debajo = dentro)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    dz = z - placa_z(x, y, pr)
    edge = np.max(np.stack([pr["x0"] - x, x - pr["x1"], pr["y0"] - y, y - pr["y1"]]), axis=0)
    out = np.where((edge > 0) & (dz > 0), np.hypot(np.maximum(edge, 0), dz), np.maximum(dz, edge))
    return out


def lamina_base(pr):
    """(o, u_hat, v_hat, n_hat, Lu, Lv, e) de una lamina; v se ortogonaliza contra u (Gram-Schmidt)."""
    o = np.asarray(pr["o"], float); u = np.asarray(pr["u"], float); v = np.asarray(pr["v"], float)
    Lu = float(np.linalg.norm(u)); uh = u / Lu
    v = v - (v @ uh) * uh; Lv = float(np.linalg.norm(v)); vh = v / Lv
    return o, uh, vh, np.cross(uh, vh), Lu, Lv, float(pr["e"])


def sdf_lamina(P, pr):
    """Distancia exacta a un rectangulo (o + a*u + b*v, 0<=a<=Lu, 0<=b<=Lv) menos el semiespesor e."""
    o, uh, vh, nh, Lu, Lv, e = lamina_base(pr)
    Q = P - o; a = Q @ uh; b = Q @ vh; c = Q @ nh
    qa = np.maximum(np.maximum(-a, a - Lu), 0.0); qb = np.maximum(np.maximum(-b, b - Lv), 0.0)
    return np.sqrt(qa * qa + qb * qb + c * c) - e


def sdf_primitiva(P, pr):
    t = pr["tipo"]
    if t == "elipsoide":
        return sdf_elipsoide(P, pr["c"], pr["r"], pr.get("corte"))
    if t == "capsulas":
        return sdf_capsulas(P, pr["pts"], pr["r"])
    if t == "placa":
        return sdf_placa(P, pr)
    if t == "lamina":
        return sdf_lamina(P, pr)
    if t == "rampa_grasa":                     # 1.3.61: solo dibujo (pieza visual): nunca contacta
        return np.full(len(P), 1.0)              # "lejos" (1 m)
    raise ValueError(f"primitiva desconocida: {t}")


def sdf_organo(P, org):
    P = np.atleast_2d(np.asarray(P, float))
    return np.min([sdf_primitiva(P, pr) for pr in org["primitivas"]], axis=0)


# ------------------------------------------------------------------ mallas
def _normales(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    L = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(L, 1e-12)


def malla_elipsoide(pr, lod=1.0):
    nlat = max(8, int(round(18 * lod))); nlon = max(12, int(round(32 * lod)))
    th = np.linspace(0, np.pi, nlat + 1); ph = np.linspace(0, 2 * np.pi, nlon, endpoint=False)
    T, Ph = np.meshgrid(th, ph, indexing="ij")
    u = np.stack([np.sin(T) * np.cos(Ph), np.sin(T) * np.sin(Ph), np.cos(T)], -1).reshape(-1, 3)
    V = np.asarray(pr["c"], float) + u * np.asarray(pr["r"], float)
    if pr.get("corte"):
        n = np.asarray(pr["corte"]["n"], float); n = n / np.linalg.norm(n); s = V @ n - float(pr["corte"]["d"])
        V = V - np.maximum(s, 0)[:, None] * n
    F = []
    for i in range(nlat):
        for j in range(nlon):
            a = i * nlon + j; b = i * nlon + (j + 1) % nlon; c_ = a + nlon; d = b + nlon
            F += [[a, c_, b], [b, c_, d]]
    F = np.array(F, np.int64)
    ar = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return V, F[ar > 1e-14]


def malla_capsulas(pr, lod=1.0):
    pts = np.asarray(pr["pts"], float); r = np.broadcast_to(np.asarray(pr["r"], float), (len(pts),)).astype(float)
    seg = max(10, int(round(18 * lod))); per = max(4, int(round(10 * lod)))
    C, R_ = [pts[0]], [r[0]]
    for i in range(len(pts) - 1):
        for k in range(1, per + 1):
            t = k / per; C.append(pts[i] + t * (pts[i + 1] - pts[i])); R_.append(r[i] + t * (r[i + 1] - r[i]))
    C = np.array(C); R_ = np.array(R_)
    tg = np.gradient(C, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    ref = np.array([0, 0, 1.0]); V = []
    a0 = np.cross(tg[0], ref) if abs(tg[0] @ ref) < 0.95 else np.cross(tg[0], [1.0, 0, 0])
    a0 /= np.linalg.norm(a0); frames = []
    for i in range(len(C)):                  # marcos por transporte paralelo (sin giros bruscos)
        a0 = a0 - (a0 @ tg[i]) * tg[i]; a0 /= max(np.linalg.norm(a0), 1e-12)
        frames.append((a0, np.cross(tg[i], a0)))
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    for i, (u, v) in enumerate(frames):
        V.append(C[i] + R_[i] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v))
    V = np.concatenate(V); F = []
    for i in range(len(C) - 1):
        for j in range(seg):
            a = i * seg + j; b = i * seg + (j + 1) % seg; F += [[a, b, a + seg], [b, b + seg, a + seg]]
    for end, sgn in ((0, -1.0), (len(C) - 1, 1.0)):    # tapas: casquete de 3 anillos
        base = end * seg; prev = list(range(base, base + seg)); u, v = frames[end]
        for k, f in enumerate((0.7, 0.35)):
            ring = C[end] + sgn * tg[end] * R_[end] * math.sqrt(1 - f * f) + R_[end] * f * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
            i0 = len(V); V = np.concatenate([V, ring]); cur = list(range(i0, i0 + seg))
            for j in range(seg):
                a, b, c_, d = prev[j], prev[(j + 1) % seg], cur[j], cur[(j + 1) % seg]
                F += [[a, b, c_], [b, d, c_]] if sgn > 0 else [[a, c_, b], [b, c_, d]]
            prev = cur
        tip = len(V); V = np.concatenate([V, (C[end] + sgn * tg[end] * R_[end])[None]])
        for j in range(seg):
            F.append([prev[j], prev[(j + 1) % seg], tip] if sgn > 0 else [prev[j], tip, prev[(j + 1) % seg]])
    F = np.array(F, np.int64)
    for _ in range(4):                       # proyecta sobre el SDF (conos redondeados: la malla coincide con el contacto)
        d = sdf_capsulas(V, pts, r); e = 1e-5
        g = np.stack([(sdf_capsulas(V + e * np.eye(3)[k], pts, r) - d) / e for k in range(3)], 1)
        V = V - d[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-12)
    hs = pr.get("haustras")
    if hs:                                   # haustras del colon (solo malla, |amp| <= 1,5 mm): relieve a lo largo del eje
        Pa = np.asarray(pr["pts"], float)
        sc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pa, axis=0), axis=1))])
        segs = [(Pa[i], Pa[i + 1], sc[i]) for i in range(len(Pa) - 1)]
        best = np.full(len(V), np.inf); sv = np.zeros(len(V))
        for a, b, s0 in segs:
            ab = b - a; t = np.clip(((V - a) @ ab) / float(ab @ ab), 0, 1)
            dd = np.linalg.norm(V - (a + t[:, None] * ab), axis=1); m = dd < best
            best[m] = dd[m]; sv[m] = s0 + t[m] * np.linalg.norm(ab)
        nrm = _normales(V, F)
        V = V + (float(hs["amp"]) * np.cos(2 * np.pi * sv / float(hs["paso"])))[:, None] * nrm
    return V, F


def malla_placa(pr, lod=1.0):
    nx = max(8, int(round((pr["x1"] - pr["x0"]) / 0.006 * lod))); ny = max(6, int(round((pr["y1"] - pr["y0"]) / 0.006 * lod)))
    x = np.linspace(pr["x0"], pr["x1"], nx + 1); y = np.linspace(pr["y0"], pr["y1"], ny + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    V = np.stack([X, Y, placa_z(X, Y, pr)], -1).reshape(-1, 3); F = []
    for i in range(nx):
        for j in range(ny):
            a = i * (ny + 1) + j; b = a + ny + 1; F += [[a, b, a + 1], [b, b + 1, a + 1]]
    return V, np.array(F, np.int64)


def malla_lamina(pr, lod=1.0):
    """Caja delgada subdividida (6 caras) proyectada con Newton sobre el SDF exacto: caras planas a +-e y borde
    redondeado (semicilindros y esquinas esfericas). Error malla/SDF ~0 (prueba <= 1,5 mm)."""
    o, uh, vh, nh, Lu, Lv, e = lamina_base(pr)
    nu = max(6, int(round(Lu / 0.005 * lod))); nv = max(6, int(round(Lv / 0.005 * lod))); nw = 3
    ext = np.array([Lu + 2 * e, Lv + 2 * e, 2 * e]); org = np.array([-e, -e, -e])
    Vs, Fs, off = [], [], 0
    for ax in range(3):                      # pares de caras perpendiculares al eje ax
        i1, i2 = [k for k in range(3) if k != ax]
        n1, n2 = [(nu, nv, nw)[k] for k in (i1, i2)]
        s1 = np.linspace(0, 1, n1 + 1); s2 = np.linspace(0, 1, n2 + 1)
        S1, S2 = np.meshgrid(s1, s2, indexing="ij")
        for side in (0.0, 1.0):
            L = np.zeros(S1.shape + (3,)); L[..., ax] = side; L[..., i1] = S1; L[..., i2] = S2
            loc = (org + L * ext).reshape(-1, 3)
            Vs.append(o + loc[:, :1] * uh + loc[:, 1:2] * vh + loc[:, 2:3] * nh)
            F = []
            for i in range(n1):
                for j in range(n2):
                    a = i * (n2 + 1) + j; b = a + n2 + 1
                    F += [[a, b, a + 1], [b, b + 1, a + 1]]
            F = np.array(F, np.int64)
            out = (side > 0.5) == (((ax + 1) % 3 == i1))   # orientacion hacia fuera
            Fs.append((F if out else F[:, ::-1]) + off); off += len(Vs[-1])
    V = np.concatenate(Vs); F = np.concatenate(Fs)
    for _ in range(6):
        d = sdf_lamina(V, pr); h = 1e-6
        g = np.stack([(sdf_lamina(V + h * np.eye(3)[k], pr) - d) / h for k in range(3)], 1)
        V = V - d[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-12)
    ar = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return V, F[ar > 1e-14]


def malla_rampa_grasa(pr, cfg, lod=1.0):
    """1.3.61 (Anat P0-2 rev.): borde FINO de la grasa del triangulo, solo dibujo (campo de alturas, sin caras laterales).
    - Dentro del campo: donde la grasa real es fina (<= t_max_m; el filtro de volumen quita los tets planos) sigue
      grosor_huella (dz_m por debajo de la grasa real) y fuera del poligono baja de t_borde a 0 en ext_m.
    - Fuera del campo (los tets acaban en el borde del campo: el cubrimiento del coledoco dejaba una pared de ~1 cm
      mirando a la optica): continua la altura del borde y la baja a 0 en ext_campo_m."""
    from .scene import _dist_poligono, grosor_huella
    hu = cfg.get("fat_huella")
    if not hu:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    W, H = cfg["field_m"]
    ext = float(pr.get("ext_m", 0.004)); ext2 = float(pr.get("ext_campo_m", 0.012)); tmax = float(pr.get("t_max_m", 0.0035))
    paso = float(pr.get("paso_m", 0.0012)) / max(lod, 0.5); dz = float(pr.get("dz_m", -0.0003))
    x = np.arange(-ext2, W + ext2 + 0.5 * paso, paso); y = np.arange(-ext2, H + ext2 + 0.5 * paso, paso)
    X, Y = np.meshgrid(x, y, indexing="ij")
    Xc = np.clip(X, 0.0, W); Yc = np.clip(Y, 0.0, H); o = np.hypot(X - Xc, Y - Yc)
    sm = lambda u: u * u * (3.0 - 2.0 * u)
    d = _dist_poligono(Xc, Yc, hu["poligono"]); g = grosor_huella(Xc, Yc, cfg)
    tb = float(hu.get("t_borde_m", 0.0015)); t0 = float(hu.get("t_suelo_m", 0.0004))
    G = np.maximum(g, tb * (1.0 - sm(np.clip(-d / ext, 0.0, 1.0))))
    e2 = ext2 * (0.75 + 0.25 * np.sin(X * 173.0 + 0.3) * np.sin(Y * 131.0 + 1.1))     # caida irregular (sin aristas rectas)
    Z = G * (1.0 - sm(np.clip(o / e2, 0.0, 1.0))) + dz
    dentro = o <= 1e-12
    band = np.where(dentro, (Z <= tmax) & (G > 0.5 * tb), (G > 0.002) & (Z > 0.0002))
    nx, ny = X.shape; V = np.stack([X, Y, Z], -1).reshape(-1, 3); F = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            if band[i, j] or band[i + 1, j] or band[i, j + 1] or band[i + 1, j + 1]:
                if (dentro[i, j] and dentro[i + 1, j + 1]) and not (band[i, j] and band[i + 1, j] and band[i, j + 1] and band[i + 1, j + 1]):
                    continue
                a = i * ny + j; b = a + ny; F += [[a, b, a + 1], [b, b + 1, a + 1]]
    F = np.array(F, np.int64).reshape(-1, 3)
    if pr.get("suave") and len(F):
        # 1.3.63 (Anat): sin escalones: los vertices de las celdas incluidas que NO son de la banda (el contorno) bajan
        # bajo la grasa real / el suelo (dz - 1,5 mm), asi el borde se afina en rampa en vez de cortar en escalon.
        bv = band.reshape(-1); en = np.zeros(len(V), bool); en[F.ravel()] = True
        borde = en & ~bv
        V = V.copy(); V[borde, 2] = np.minimum(V[borde, 2], dz - 0.0015)
    used = np.unique(F); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[F]


def malla_primitiva(pr, lod):
    return {"elipsoide": malla_elipsoide, "capsulas": malla_capsulas, "placa": malla_placa,
            "lamina": malla_lamina}[pr["tipo"]](pr, lod)


def _ruido_baja(V, semilla):
    """Variacion de color de baja frecuencia horneada (sin coste por frame)."""
    s = float(semilla)
    return (0.5 * np.sin(V[:, 0] * 83.0 + s) * np.sin(V[:, 1] * 71.0 + 2 * s) + 0.5 * np.sin(V[:, 2] * 97.0 + V[:, 0] * 41.0 + 3 * s))


# ------------------------------------------------------------------ escena de contexto
def organos_activos(cfg):
    return [o for o in (cfg.get("contexto") or []) if o.get("visible", True)]


class Contexto:
    """Organos de contexto de un procedimiento: malla fusionada (V, N, C, M, F) y SDF por organo."""
    def __init__(self, cfg, preset="baja"):
        t0 = time.perf_counter()
        self.cfg = cfg; self.ccfg = dict(cfg.get("contexto_cfg") or {})
        self.organos = organos_activos(cfg)
        self.preset = preset; lod = LOD.get(preset, 1.0)
        mat_cols = self.ccfg.get("materiales") or {}
        Vs, Fs, Cs, Ms, Ss, off = [], [], [], [], [], 0
        self.rangos = []
        for k, org in enumerate(self.organos):
            if preset not in org.get("presets", list(LOD)):
                continue
            mat = org.get("material", "peritoneo"); mid = MATERIALES.get(mat, 5)
            base = np.asarray(org.get("color") or mat_cols.get(mat, {}).get("color") or (0.8, 0.6, 0.55), np.float32)
            if org.get("dibujar", True) is False:   # 1.3.61 (Anat): solo contacto/colision (sin malla)
                continue
            for pr in org["primitivas"]:
                V, F = malla_rampa_grasa(pr, cfg, lod) if pr["tipo"] == "rampa_grasa" else malla_primitiva(pr, lod)
                if not len(F):
                    continue
                var = _ruido_baja(V, k + 1)[:, None] * 0.07
                Vs.append(V); Fs.append(F + off); Cs.append(np.clip(base[None] * (1.0 + var), 0, 1))
                Ms.append(np.full(len(V), mid, np.float32)); Ss.append(np.full(len(V), 1.0 if org.get("semirrigido") else 0.0, np.float32))   # hundimiento solo semirrigidos
                self.rangos.append((org["nombre"], off, len(V))); off += len(V)
        if Vs:
            self.V = np.concatenate(Vs).astype(np.float32); self.F = np.concatenate(Fs).astype(np.int32)
            self.N = _normales(self.V.astype(np.float64), self.F).astype(np.float32)
            self.C = np.concatenate(Cs).astype(np.float32); self.M = np.concatenate(Ms); self.S = np.concatenate(Ss)
        else:
            self.V = np.zeros((0, 3), np.float32); self.F = np.zeros((0, 3), np.int32); self.N = self.V.copy()
            self.C = self.V.copy(); self.M = np.zeros(0, np.float32); self.S = np.zeros(0, np.float32)
        self.build_ms = round((time.perf_counter() - t0) * 1000, 1)

    @property
    def n_tris(self):
        return int(len(self.F))

    def sdf(self, P):
        """(N,3) -> (N, n_organos) distancias con signo."""
        P = np.atleast_2d(np.asarray(P, float))
        return np.stack([sdf_organo(P, o) for o in self.organos], axis=1) if self.organos else np.zeros((len(P), 0))

    def bbox(self):
        if not len(self.V):
            return None
        return self.V.min(0).astype(float), self.V.max(0).astype(float)

    def informe(self):
        b = self.bbox()
        return {"organos": [o["nombre"] for o in self.organos], "triangulos": self.n_tris, "vertices": int(len(self.V)),
                "build_ms": self.build_ms, "preset": self.preset,
                "bbox_m": None if b is None else [np.round(b[0], 3).tolist(), np.round(b[1], 3).tolist()]}


# ------------------------------------------------------------------ validaciones (tests / check_anatomy3d)
def caja_interior(cfg):
    """Huella util del suelo de la caja (m) centrada en el campo: (x0, x1, y0, y1, alto). Medidas EXTERIORES del
    fabricante menos la pared configurada (sin medida interior publicada: PROVISIONAL)."""
    cj = cfg.get("caja") or {}
    ext = np.asarray(cj.get("exterior_cm", [32, 26, 37]), float) / 100.0
    pared = float(cj.get("pared_cm", 0.5)) / 100.0
    W, H = cfg["field_m"]; cx, cy = W / 2, H / 2
    lx, ly, lz = ext - 2 * pared
    return cx - lx / 2, cx + lx / 2, cy - ly / 2, cy + ly / 2, lz


def holguras(cfg, ctx=None):
    """[(organo, estructura, holgura_m)] entre el contexto y las estructuras del campo (tubos + ganglios)."""
    ctx = ctx or Contexto(cfg)
    out = []
    for s in cfg.get("structures", []):
        P = np.asarray(s["pts"], float)
        P = np.concatenate([P[i] + np.linspace(0, 1, 40)[:, None] * (P[i + 1] - P[i]) for i in range(len(P) - 1)])
        if s.get("radii") is not None:         # 1.3.60: radio variable (interpolado igual que los puntos)
            Rv = np.asarray(s["radii"], float)
            R = np.concatenate([Rv[i] + np.linspace(0, 1, 40) * (Rv[i + 1] - Rv[i]) for i in range(len(Rv) - 1)])
        else:
            R = float(s["radius"])
        D = ctx.sdf(P)
        for k, o in enumerate(ctx.organos):
            out.append((o["nombre"], s["name"], float((D[:, k] - R).min())))
    return out


def conflictos(cfg, ctx=None):
    ok = {tuple(x) for x in cfg.get("contexts_intended", [])}
    return [(o, s, g) for o, s, g in holguras(cfg, ctx) if g < 0 and (o, s) not in ok]


def max_error_malla(ctx, org_i=None):
    """Distancia maxima |SDF| de los vertices de la malla a la superficie de SU organo (m)."""
    err = 0.0
    names = [o["nombre"] for o in ctx.organos]
    for nombre, off, n in ctx.rangos:
        k = names.index(nombre)
        if org_i is not None and k != org_i:
            continue
        if all(pr["tipo"] == "rampa_grasa" for pr in ctx.organos[k]["primitivas"]):
            continue                           # 1.3.61: solo dibujo (sin SDF)
        d = sdf_organo(ctx.V[off:off + n], ctx.organos[k])
        err = max(err, float(np.max(np.abs(d))))
    return err


def rayo_libre(ctx, a, b, margen=0.0, paso=0.0015):
    """True si el segmento a->b no entra en ningun organo de contexto (con margen)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.linalg.norm(b - a) / paso))
    P = a + np.linspace(0, 1, n)[:, None] * (b - a)
    D = ctx.sdf(P)
    return bool(D.size == 0 or D.min() > margen)


# ------------------------------------------------------------------ datos (shared/sim3d_contexto.json, solo escritorio)
import json as _json
import os as _os

DATA_PATH = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "shared", "sim3d_contexto.json")
_DATOS = None


def datos():
    global _DATOS
    if _DATOS is None:
        with open(DATA_PATH, encoding="utf-8") as f:
            _DATOS = _json.load(f)
    return _DATOS


def disponible(procedure):
    return bool((datos().get("procedures", {}).get(procedure) or {}).get("contexto"))


def _on(v):
    if isinstance(v, str):
        return v.strip().lower() in ("on", "1", "true", "si", "sí", "yes")
    return bool(v)


def pedido(local_cfg):
    """True si config.yaml / --contexto piden el contexto (por defecto: contexto_cfg.activo = on desde la 1.3.64; antes off).
    Un config.yaml sin la clave toma el defecto; contexto: off explicito lo apaga."""
    v = (local_cfg or {}).get("contexto", None)
    return _on(datos().get("contexto_cfg", {}).get("activo", "off") if v is None else v)


def aplicar(cfg, procedure, local_cfg=None):
    """Configuracion con el contexto encendido (copia superficial: no muta los dicts compartidos). Devuelve cfg sin
    cambios si el procedimiento no tiene contexto."""
    if not disponible(procedure):
        return cfg
    d = datos(); p = d["procedures"][procedure]
    c = dict(cfg)
    cc = {**d.get("contexto_cfg", {})}
    if local_cfg is not None and "contexto_halo" in local_cfg:
        cc["halo"] = _on(local_cfg["contexto_halo"])
    c["contexto_cfg"] = cc; c["caja"] = d.get("caja", {})
    c["contexto"] = p["contexto"]; c["contexts_intended"] = p.get("contexts_intended", [])
    c["colors"] = {**cfg.get("colors", {}), **p.get("colors_realista", {})}
    if p.get("virtual_scope_contexto"):
        c["virtual_scope"] = {**cfg.get("virtual_scope", {}), **p["virtual_scope_contexto"]}
    if local_cfg is not None and "contexto_ayuda" in local_cfg:
        cc["ayuda_didactica"] = _on(local_cfg["contexto_ayuda"])
    # 1.3.74 (Oswaldo, 22 dic 2026, Anat P2-4): el halo de proximidad de las criticas pasa a la capa de ayuda didactica
    # (contexto_ayuda, APAGADA por defecto): sin ella no hay halo. contexto_halo: false lo sigue apagando aunque haya ayuda.
    # Solo con el contexto encendido; apagado = golden sin cambios.
    cc["halo"] = _on(cc.get("halo", True)) and _on(cc.get("ayuda_didactica", False))
    nu = p.get("nucleo")
    if nu:
        _aplicar_nucleo(c, cfg, nu)
    fl = anat_p1(cc, local_cfg)                  # 1.3.68: banderas de Anat P1/P2 (todas apagadas por defecto)
    cc["anat_p1_efectivo"] = fl
    if p.get("nucleo_p1") and any(fl.values()):
        _aplicar_p1(c, p["nucleo_p1"], fl)
    ves = vesicula_color(cc, local_cfg)
    cc["vesicula_color_efectivo"] = ves
    c["contexto"] = [_con_color_vesicula(o, ves) for o in c["contexto"]]
    lv_ = ((local_cfg or {}).get("sim3d_gpu") or {}).get("vesicula")
    if not (isinstance(lv_, dict) and "on" in lv_) and _on(cc.get("vesicula_contexto_defecto", False)):
        c["vesicula"] = {**(c.get("vesicula") or {}), "on": True}   # 1.3.68 (2) (Oswaldo): vesicula deformable ON por defecto SOLO con el contexto
    if _on(cc.get("interaccion_contexto_defecto", False)):   # 1.3.69 (Oswaldo, 14 dic 17:26): las 6 mejoras de interaccion ON por defecto SOLO con el contexto
        from .interaccion import DEFECTOS_CONTEXTO
        lg_ = (local_cfg or {}).get("sim3d_gpu") or {}
        for blq_, kv_ in DEFECTOS_CONTEXTO.items():
            lb_ = lg_.get(blq_) if isinstance(lg_.get(blq_), dict) else {}
            c[blq_] = {**(c.get(blq_) or {}), **{k_: v_ for k_, v_ in kv_.items() if k_ not in lb_}}      # una clave explicita de config.yaml manda
    if _on(cc.get("perfil_170_contexto_defecto", False)) and _on((local_cfg or {}).get("perfil_170", True)):
        from .v170 import DEFECTOS_CONTEXTO_170      # 1.3.70 (Oswaldo, 14 dic 18:21-18:23): perfil de uso real ON SOLO con el contexto
        lg_ = (local_cfg or {}).get("sim3d_gpu") or {}
        for blq_, kv_ in DEFECTOS_CONTEXTO_170.items():
            lb_ = lg_.get(blq_) if isinstance(lg_.get(blq_), dict) else {}
            c[blq_] = {**(c.get(blq_) or {}), **{k_: v_ for k_, v_ in kv_.items() if k_ not in lb_}}      # una clave explicita de config.yaml manda
    p172_ = (local_cfg or {}).get("perfil_172")
    p172_on = _on(cc.get("perfil_172_contexto_defecto", False) if p172_ is None else p172_)   # 1.3.72: opt-in, APAGADO por defecto
    p171_ = (local_cfg or {}).get("perfil_171")
    if ((_on(cc.get("perfil_171_contexto_defecto", False)) or p172_on) if p171_ is None else _on(p171_)):     # perfil_172 se apoya en perfil_171
        from .interaccion import DEFECTOS_PERFIL_171  # 1.3.71: perfil PROPUESTO, opt-in (config.yaml perfil_171: on); APAGADO por defecto
        lg_ = (local_cfg or {}).get("sim3d_gpu") or {}
        for blq_, kv_ in DEFECTOS_PERFIL_171.items():
            lb_ = lg_.get(blq_) if isinstance(lg_.get(blq_), dict) else {}
            c[blq_] = {**(c.get(blq_) or {}), **{k_: v_ for k_, v_ in kv_.items() if k_ not in lb_}}      # una clave explicita de config.yaml manda
        cc["perfil_171_efectivo"] = True
    if p172_on:
        from .acople_cistico import DEFECTOS_PERFIL_172   # 1.3.72: acople cistico/Calot, tienda del coledoco, fondo semifijo (+ oclusion en app3d)
        lg_ = (local_cfg or {}).get("sim3d_gpu") or {}
        for blq_, kv_ in DEFECTOS_PERFIL_172.items():
            lb_ = lg_.get(blq_) if isinstance(lg_.get(blq_), dict) else {}
            c[blq_] = {**(c.get(blq_) or {}), **{k_: v_ for k_, v_ in kv_.items() if k_ not in lb_}}      # una clave explicita de config.yaml manda
        cc["perfil_172_efectivo"] = True
    if _on((c.get("vesicula") or {}).get("on", False)):      # 1.3.67 F5: la vesicula deformable sustituye al dibujo de la pieza
        c["contexto"] = [({**o, "dibujar": False} if o.get("material") == "vesicula" else o) for o in c["contexto"]]
    p174_ = (local_cfg or {}).get("perfil_174")
    if _on(cc.get("perfil_174_contexto_defecto", False) if p174_ is None else p174_):   # 1.3.74: opt-in, APAGADO por defecto
        _aplicar_perfil_174(c, cc, local_cfg)
    p177_ = (local_cfg or {}).get("perfil_177")
    if _on(False if p177_ is None else p177_):   # 1.3.77: opt-in (desde 1.3.78 redundante: ya es el defecto)
        _aplicar_perfil_177(c, cc, local_cfg)
    # 1.3.78 (Oswaldo, 26 dic 2026, 9:35: aprobadas ON por defecto): las tres mejoras de 1.3.77 ENCENDIDAS por defecto,
    # SOLO con el contexto de la colecistectomia (aplicar solo corre con el contexto). Una clave EXPLICITA de config.yaml
    # manda: false apaga cada una. Sin el contexto nada cambia (el golden sigue igual).
    _aplicar_defecto_178(c, local_cfg)
    if procedure == "colecistectomia" and c.get("keep_fat"):   # 1.3.74 (Anat P0-1; Oswaldo lo aprobo ON por defecto con el contexto)
        c["keep_fat"] = keep_fat_p01(c["keep_fat"])
    c["contexto_activo"] = True
    return c


# 1.3.74 (Anat P0-1): la zona 2 de keep_fat (lado caudal de la linea R4U) llegaba hasta x 0,1 y cubria las zonas de clip y corte
# del cistico: disecar para clipar daba "GRASA A PRESERVAR". Se limita a x <= 0,0315 (coledoco y union cistico-coledociana) y
# se anade "Caudal al cistico", paralela al cistico y ~6,5 mm caudal a su eje. Solo con el contexto encendido.
KEEP_FAT_P01_ZONA2_MAX_X = 0.0312   # 1.3.76: 0,0315 en 1.3.74; en alta un tet de borde (x 31,25 mm) daba aviso a s = 9 mm
KEEP_FAT_P01_NUEVA = {"label": "Caudal al cístico (hacia duodeno y colédoco)", "min": [0.0315, 0.0, 0.0],
                     "max": [0.1, 0.07, 0.03],
                     "linea": {"a": [0.026, 0.0565], "b": [0.056, 0.0415], "lado": "caudal", "recortar": True, "margen_m": 0.0}}


def keep_fat_p01(kf):
    zs = [dict(z) for z in (kf if isinstance(kf, list) else [kf])]
    if len(zs) < 2 or "linea" not in zs[1] or any(str(z.get("label", "")).startswith("Caudal al cístico") for z in zs):
        return kf
    zs[1] = {**zs[1], "label": "Por debajo de la línea R4U (colédoco y unión cístico-coledociana)",
             "max": [KEEP_FAT_P01_ZONA2_MAX_X] + list(zs[1]["max"])[1:]}
    zs.insert(2, {**KEEP_FAT_P01_NUEVA, "linea": dict(KEEP_FAT_P01_NUEVA["linea"])})
    return zs


ANAT_P1_CLAVES = ("cistico_oblicuo", "peritoneo", "duodeno_grasa", "alerta_traccion", "modo_tarea", "lecho", "fondo_fijo")


def anat_p1(cc, local_cfg=None):
    """1.3.68: banderas de Anat P1/P2, TODAS apagadas por defecto. contexto_cfg.anat_p1 (JSON) y config.yaml contexto_anat
    ({clave: true}) las encienden. Claves desconocidas se ignoran."""
    f = {k: False for k in ANAT_P1_CLAVES}
    src0 = (cc or {}).get("anat_p1")
    if isinstance(src0, dict):
        for k, v in src0.items():
            if k in f:
                f[k] = _on(v)
    for src in ((local_cfg or {}).get("contexto_anat"),):
        if isinstance(src, dict):
            for k, v in src.items():
                if k in f:
                    f[k] = _on(v)
    return f


def _aplicar_p1(c, p1, fl):
    """1.3.68: cambios del campo por bandera (copias: no muta cfg ni el JSON). Se aplican DESPUES del nucleo."""
    if fl.get("fondo_fijo"):                      # P1 fila 14: el fondo queda fijo a craneal (sin pinza dibujada); solo actua con vesicula.on
        c["vesicula"] = {**(c.get("vesicula") or {}), "fondo_fijo": True}
    co = p1.get("cistico_oblicuo")
    if fl.get("cistico_oblicuo") and co:
        rep = co.get("estructuras") or {}
        c["structures"] = [({**s, **rep[s["name"]]} if s["name"] in rep else s) for s in c.get("structures", [])]
        zr = co.get("zonas_cvs") or {}
        if zr and c.get("mobilization"):
            c["mobilization"] = [({**z, **zr[z.get("hud")]} if z.get("hud") in zr else z) for z in c["mobilization"]]
    pe = p1.get("peritoneo")
    if fl.get("peritoneo") and pe:
        c["layers"] = list(c.get("layers") or []) + [dict(x) for x in pe.get("layers", [])]
        c["tear"] = {**c.get("tear", {}), **(pe.get("tear") or {})}
        c["colors"] = {**c.get("colors", {}), **(pe.get("colors") or {})}
    dg = p1.get("duodeno_grasa")
    if fl.get("duodeno_grasa") and dg:
        obj = []
        for o in c.get("contexto", []):
            obj.append({**o, "color": list(dg["color_duodeno"])} if o.get("nombre", "").startswith("Duodeno D1-D2") and dg.get("color_duodeno") else o)
        c["contexto"] = obj + [dict(x) for x in dg.get("piezas", [])]


VESICULA_COLOR_DEFECTO = {"a": [0.60, 0.64, 0.58], "b": [0.72, 0.70, 0.66], "rosa": [0.78, 0.60, 0.58], "rosa_frac": 0.30,
                          "pared_fina": [0.40, 0.55, 0.52], "pared_fina_frac": 0.25, "sss": [0.55, 0.85, 0.75]}


def vesicula_color(cc, local_cfg=None):
    """1.3.60 (Anat §2): color de la vesicula con el contexto encendido. contexto_cfg.vesicula_color (JSON) y config.yaml
    contexto_vesicula_color (dict parcial o [r, g, b] = color unico) lo cambian. Defecto: el termino medio de Anat."""
    v = {**VESICULA_COLOR_DEFECTO, **(cc.get("vesicula_color") or {})}
    lv = (local_cfg or {}).get("contexto_vesicula_color")
    if isinstance(lv, dict):
        v.update(lv)
    elif isinstance(lv, (list, tuple)) and len(lv) == 3:
        v["a"] = v["b"] = [float(q) for q in lv]
    for k in ("a", "b", "rosa", "pared_fina", "sss"):
        v[k] = [float(np.clip(float(q), 0.0, 1.0)) for q in v[k]]
    for k in ("rosa_frac", "pared_fina_frac"):
        v[k] = float(np.clip(float(v[k]), 0.0, 1.0))
    v["media"] = [round((0.5 * (a + b)) * (1 - 0.5 * v["rosa_frac"]) + r * 0.5 * v["rosa_frac"], 4)
                  for a, b, r in zip(v["a"], v["b"], v["rosa"])]
    return v


def _con_color_vesicula(o, ves):
    if o.get("material") != "vesicula" or o.get("color"):
        return o
    return {**o, "color": list(ves["media"])}


def _aplicar_nucleo(c, cfg, nu):
    """1.3.60 (Anat P0 1, 2, 5, 6): cambios del CAMPO solo con el contexto encendido. Estructuras por nombre (pts,
    radius, radii), huella de la grasa, zonas CVS por hud y pares de contacto intencionados extra. Copias: no muta cfg."""
    rep = nu.get("estructuras") or {}
    sts = []
    for s in cfg.get("structures", []):
        ov = rep.get(s["name"])
        sts.append({**s, **ov} if ov else s)
    c["structures"] = sts
    if nu.get("fat_huella"):
        c["fat_huella"] = nu["fat_huella"]
    zr = nu.get("zonas_cvs") or {}
    if zr and cfg.get("mobilization"):
        c["mobilization"] = [({**z, **zr[z.get("hud")]} if z.get("hud") in zr else z) for z in cfg["mobilization"]]
    if nu.get("contacts_intended_extra"):
        c["contacts_intended"] = list(cfg.get("contacts_intended", [])) + [list(x) for x in nu["contacts_intended_extra"]]
    if nu.get("realista"):
        c["realista_contexto"] = nu["realista"]
    if nu.get("zonas_clip"):                   # 1.3.61 F2 (Anat P1): zonas invisibles de clip/corte (vaso_proc)
        c["vaso_zonas"] = nu["zonas_clip"]


# ---------------------------------------------------------------------------------------------------------------
# 1.3.74: PERFIL PROPUESTO perfil_174 (revisiones de Anat y Phys de v1.3.72). Opt-in: config.yaml perfil_174: on, solo con el
# contexto de la colecistectomia. APAGADO por defecto (contexto_cfg.perfil_174_contexto_defecto: false). Apagado = 1.3.73 bit a bit.
# Una clave EXPLICITA de config.yaml (sim3d_gpu.<bloque>.<clave>) manda sobre el perfil.
DEFECTOS_PERFIL_174 = {
    "vesicula": {"acople_cistico": True, "calot_arrastre": True, "suelta_infundibulo_u": 0.3, "capsula_viva": True, "reduccion_determinista": True},
    "malla": {"proyeccion_solver": True},
}


def _aplicar_perfil_174(c, cc, local_cfg):
    lg_ = (local_cfg or {}).get("sim3d_gpu") or {}
    for blq_, kv_ in DEFECTOS_PERFIL_174.items():
        lb_ = lg_.get(blq_) if isinstance(lg_.get(blq_), dict) else {}
        c[blq_] = {**(c.get(blq_) or {}), **{k_: v_ for k_, v_ in kv_.items() if k_ not in lb_}}
    cc["perfil_174_efectivo"] = True
    if (local_cfg or {}).get("_p174_sin_visual"):
        return
    # --- Anat P1-1..P1-3: cubrimiento de grasa de la A. hepatica comun/propia, la A. cistica y el hepatico derecho
    fh = c.get("fat_huella")
    if isinstance(fh, dict):
        fh = copy.deepcopy(fh)
        cub = [dict(x) for x in fh.get("cubrir", [])]
        for x in cub:
            if str(x.get("prefijo", "")).startswith("Conducto hepático derecho"):
                x["margen_m"] = 0.0025                                   # P1-3
        pref = {str(x.get("prefijo", "")) for x in cub}
        if not any(k.startswith("A. hepática común") for k in pref):
            cub.append({"prefijo": "A. hepática común", "margen_m": 0.002, "ancho_m": 0.004, "caida_m": 0.016})   # P1-1
        if not any(k.startswith("A. cística") for k in pref):
            cub.append({"prefijo": "A. cística", "margen_m": 0.0015, "ancho_m": 0.003, "caida_m": 0.010})        # P1-2
        fh["cubrir"] = cub
        c["fat_huella"] = fh
    # --- Anat P1-4: bolsa de Hartmann (abombamiento infero-medial)
    sts = []
    for st in c.get("structures", []):
        nm = str(st.get("name", ""))
        if nm.startswith("Vesícula: bolsa de Hartmann"):
            st = {**st, "pts": [[0.0585, 0.0335, 0.0165], [0.0600, 0.0320, 0.0175]], "radius": 0.010}
        elif nm.startswith("Vena porta"):                                  # Anat P2-1
            st = {**st, "radius": 0.0055, "pts": [[q[0], q[1], 0.0] for q in st["pts"]]}
        sts.append(st)
    c["structures"] = sts
    # --- Anat P1-5a, P1-6, P2-3: piezas del contexto
    ctx = []
    for o in c.get("contexto", []):
        nm = str(o.get("nombre", ""))
        if nm.startswith("Hígado: falda de la cara inferior"):
            o = {**o, "dibujar": True, "semirrigido": True}              # P1-5a: falda continua visible (tapa huecos entre lobulos)
        elif nm.startswith("Ligamento falciforme"):                        # P2-2: material peritoneo -> tono graso amarillento en la base
            o = {**o, "color": [0.80, 0.68, 0.42]}
        ctx.append(o)
    ctx.append({"nombre": "Riñón derecho bajo peritoneo (receso de Morison)", "clase": "pared", "material": "peritoneo",
                "primitivas": [{"tipo": "elipsoide", "c": [0.12, 0.07, -0.012], "r": [0.035, 0.05, 0.015]}]})   # P1-6
    c["contexto"] = ctx
    mats = copy.deepcopy(cc.get("materiales") or {})
    if "peritoneo" in mats:
        mats["peritoneo"] = {**mats["peritoneo"], "color": [0.66, 0.42, 0.38]}   # P1-6
        cc["materiales"] = mats
    vc = cc.get("vesicula_color")
    if isinstance(vc, dict):
        cc["vesicula_color"] = {**vc, "rosa_frac": 0.20}                    # P2-3
    cc["perfil_174_visual"] = True                                          # P1-5c, P1-7, P2-3 (shaders)
    ves = vesicula_color(cc, local_cfg)
    cc["vesicula_color_efectivo"] = ves
    c["contexto"] = [_con_color_vesicula(o, ves) for o in c["contexto"]]


# ---------------------------------------------------------------------------------------------------------------
# 1.3.77: PERFIL PROPUESTO perfil_177 (propuestas P0 de la referencia de modelo y fisica). Opt-in: config.yaml
# perfil_177: on, solo con el contexto de la colecistectomia. APAGADO por defecto. Apagado = 1.3.76 bit a bit.
# Enciende las tres banderas nuevas: vesicula.malla_dibujo_fina, render.areolar y peritoneo.lamina_calot.
# Una clave EXPLICITA de config.yaml manda sobre el perfil. No forma parte de perfil_174 ni lo modifica.
def _aplicar_perfil_177(c, cc, local_cfg):
    lg_ = (local_cfg or {}).get("sim3d_gpu") or {}
    lv_ = lg_.get("vesicula") if isinstance(lg_.get("vesicula"), dict) else {}
    if "malla_dibujo_fina" not in lv_:
        c["vesicula"] = {**(c.get("vesicula") or {}), "malla_dibujo_fina": True}
    lr_ = (local_cfg or {}).get("render") if isinstance((local_cfg or {}).get("render"), dict) else {}
    if "areolar" not in lr_:
        c["render"] = {**(c.get("render") or {}), "areolar": True}
    lp_ = (local_cfg or {}).get("peritoneo")
    lp_explicito = lp_ is not None and (not isinstance(lp_, dict) or "lamina_calot" in lp_)
    if not lp_explicito:
        c["peritoneo"] = {**(c.get("peritoneo") or {}), "lamina_calot": True}
    cc["perfil_177_efectivo"] = True


# 1.3.78: vesicula.malla_dibujo_fina, render.areolar y peritoneo.lamina_calot ON por defecto SOLO con el contexto.
# Misma regla que perfil_177: una clave EXPLICITA de config.yaml manda (false la apaga). No toca perfil_177_efectivo.
def _aplicar_defecto_178(c, local_cfg):
    lg_ = (local_cfg or {}).get("sim3d_gpu") or {}
    lv_ = lg_.get("vesicula") if isinstance(lg_.get("vesicula"), dict) else {}
    if "malla_dibujo_fina" not in lv_:
        c["vesicula"] = {**(c.get("vesicula") or {}), "malla_dibujo_fina": True}
    lr_ = (local_cfg or {}).get("render") if isinstance((local_cfg or {}).get("render"), dict) else {}
    if "areolar" not in lr_:
        c["render"] = {**(c.get("render") or {}), "areolar": True}
    lp_ = (local_cfg or {}).get("peritoneo")
    lp_explicito = lp_ is not None and (not isinstance(lp_, dict) or "lamina_calot" in lp_)
    if not lp_explicito:
        c["peritoneo"] = {**(c.get("peritoneo") or {}), "lamina_calot": True}
