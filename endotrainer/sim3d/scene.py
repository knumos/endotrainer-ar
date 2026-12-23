"""Escena anatomica 3D (APROXIMADA) y malla tetraedrica de la grasa del paquete obturador / iliaco externo.
Solo numpy: se puede probar sin GPU. Unidades SI."""
import numpy as np

# cubo -> 5 tets, alternando orientacion por paridad para que las caras compartidas coincidan
_TA = [(0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6)]
_TB = [(0, 1, 2, 5), (0, 2, 3, 7), (0, 4, 5, 7), (2, 5, 6, 7), (0, 2, 5, 7)]
_CORN = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def seg_dist(p, a, b):
    """Distancia de puntos p (N,3) al segmento ab y parametro t."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1), t


def poly_dist(p, pts):
    pts = np.asarray(pts, float)
    return np.min([seg_dist(p, pts[i], pts[i + 1])[0] for i in range(len(pts) - 1)], axis=0)


def radios(st):
    """1.3.60: radio por punto de una estructura ("radii" opcional, como las capsulas del contexto) o el radio constante."""
    n = len(st["pts"])
    return np.asarray(st["radii"], float) if st.get("radii") is not None else np.full(n, float(st["radius"]))


def sdist_estructura(p, st):
    """1.3.60: distancia con signo de p (N,3) a la pared de una estructura de radio variable (cono por segmento:
    radio interpolado en el punto mas cercano del eje) -> (dist, punto del eje mas cercano, radio ahi)."""
    P = np.asarray(st["pts"], float); R = radios(st)
    best = None
    for i in range(len(P) - 1):
        d, t = seg_dist(p, P[i], P[i + 1]); r = R[i] + t * (R[i + 1] - R[i]); q = P[i] + t[:, None] * (P[i + 1] - P[i])
        if best is None:
            best = [d - r, q, r]
        else:
            m = (d - r) < best[0]
            best = [np.where(m, d - r, best[0]), np.where(m[:, None], q, best[1]), np.where(m, r, best[2])]
    return best


def _dist_poligono(x, y, poly):
    """Distancia con signo (positiva dentro) de (x, y) al poligono cerrado."""
    P = np.asarray(poly, float); x = np.asarray(x, float); y = np.asarray(y, float)
    d = np.full(np.shape(x), np.inf); dentro = np.zeros(np.shape(x), bool)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; ab = b - a
        t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / max(float(ab @ ab), 1e-18), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - t * ab[0], y - a[1] - t * ab[1]))
        cruza = ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / np.where(b[1] - a[1] == 0, 1e-18, b[1] - a[1]) + a[0])
        dentro ^= cruza
    return np.where(dentro, d, -d)


def _suave(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def grosor_huella(x, y, cfg):
    """1.3.60 (Anat P0-2, solo con el contexto encendido): grosor de la grasa con huella poligonal y rampa sin caras
    verticales. Centro t_centro_m; borde t_borde_m; rampa de ancho rampa_m desde el borde del poligono. Ademas:
    - cubrir: grasa >= techo + margen sobre las estructuras nombradas (coledoco/hepatico comun cubiertos);
    - bajo_vesicula: tejido areolar entre la vesicula y la placa (la zona CVS 2 necesita tets ahi).
    Fuera de todo, un suelo minimo (los tets que quedan casi planos los descarta el filtro de volumen)."""
    hu = cfg["fat_huella"]; W, H = cfg["field_m"]
    x = np.asarray(x, float); y = np.asarray(y, float)
    tc, tb, w = float(hu.get("t_centro_m", 0.0185)), float(hu.get("t_borde_m", 0.0015)), float(hu.get("rampa_m", 0.008))
    d = _dist_poligono(x, y, hu["poligono"])
    t = np.where(d >= 0, tb + (tc - tb) * _suave(d / w), 0.0)
    t = t * (1.0 + 0.02 * np.sin(7 * x / W + 3 * y / H))
    sts = {s["name"]: s for s in cfg.get("structures", [])}
    for cb in hu.get("cubrir", []):
        for nm, st in sts.items():
            if not nm.startswith(cb["prefijo"]):
                continue
            P = np.asarray(st["pts"], float); R = radios(st); m = float(cb.get("margen_m", 0.0025))
            pq = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
            for i in range(len(P) - 1):
                a, b = P[i].copy(), P[i + 1].copy(); a[2] = b[2] = 0.0
                dd, tt = seg_dist(pq, a, b)
                top = (P[i, 2] + tt * (P[i + 1, 2] - P[i, 2])) + (R[i] + tt * (R[i + 1] - R[i])) + m
                r0 = float(R[i]) + float(cb.get("ancho_m", 0.004))
                k = 1.0 - _suave((dd - r0) / float(cb.get("caida_m", 0.004)))
                t = np.maximum(t, (top * k).reshape(x.shape))
    bv = hu.get("bajo_vesicula")
    if bv:
        frac = float(bv.get("frac_radio", 0.7)); pq = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
        for nm, st in sts.items():
            if st.get("kind") != "vesicula":
                continue
            P = np.asarray(st["pts"], float); R = radios(st)
            for i in range(len(P) - 1):
                a, b = P[i].copy(), P[i + 1].copy(); a[2] = b[2] = 0.0
                dd, tt = seg_dist(pq, a, b)
                r = R[i] + tt * (R[i + 1] - R[i]); zc = P[i, 2] + tt * (P[i + 1, 2] - P[i, 2])
                fondo = zc - np.sqrt(np.maximum(r * r - dd * dd, 0.0))
                t = np.maximum(t, np.where(dd < frac * r, np.maximum(fondo, 0.0), 0.0).reshape(x.shape))
    return np.maximum(t, float(hu.get("t_suelo_m", 0.0004)))


def fat_top(x, y, cfg):
    """Superficie superior de la grasa: algo abombada sobre la fosa, mas fina en los bordes.
    1.3.45: espejo_datos "x"/"y" (revision de orientacion de Anat) refleja tambien esta superficie procedural, asi la
    escena entera es la imagen especular exacta de la de 1.3.44 (ganglios y estructuras a la misma profundidad bajo la grasa)."""
    if cfg.get("fat_huella"):              # 1.3.60: solo con el contexto encendido (contexto.aplicar)
        return grosor_huella(x, y, cfg)
    W, H = cfg["field_m"]; th = cfg["fat_thickness_m"]
    u, v = x / W, y / H
    e = cfg.get("espejo_datos")
    if e == "x":
        u = 1.0 - u
    elif e == "y":
        v = 1.0 - v
    return th * (0.75 + 0.25 * np.sin(np.pi * u) * np.sin(np.pi * v) + 0.05 * np.sin(7 * u + 3 * v))


class Scene:
    def __init__(self, cfg, preset="media"):
        self.cfg = cfg
        self._proy_solver = _on_flag((cfg.get("malla") or {}).get("proyeccion_solver", False))   # 1.3.74 (Phys P0-1), OFF
        # neo-Hookean estable en reposo (C_D = |F| - sqrt3, C_H = det F - 1): el reposo es equilibrio exacto. La forma
        # antigua (C_D=|F|, C_H=det F-1-mu/lambda) arrancaba en transitorio y con la pared rectal 10x mas rigida (TAMIS)
        # dejaba ~35 tets invertidos permanentes en media/alta/ultra (J -0,58/-0,41/-0,34).
        # Solo TAMIS lo activa: en la pelvis o el torax el reposo se hunde mas (>1 cm en la pelvis).
        self.rest_stable = bool(cfg.get("rest_stable", False))
        nx, ny, nz = cfg["presets"][preset]["grid"]
        self.spacing = float(max(cfg["field_m"][0] / nx, cfg["field_m"][1] / ny))
        self.preset = preset
        W, H = cfg["field_m"]
        ii, jj, kk = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
        x = ii / nx * W; y = jj / ny * H
        z = kk / nz * fat_top(x, y, cfg)
        self.X = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float64)
        vid = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
        tets, cube, cls = [], [], []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    c = [vid(i + a, j + b, k + d) for a, b, d in _CORN]
                    for t in (_TA if (i + j + k) % 2 == 0 else _TB):
                        tets.append([c[q] for q in t]); cube.append((i * ny + j) * nz + k)
                    cls.append((i % 2) * 4 + (j % 2) * 2 + (k % 2))
        T = np.array(tets, np.int64); cube = np.array(cube); self.cube_class = np.array(cls, np.int32)
        cent = self.X[T].mean(1)
        # huecos de las estructuras (vasos, nervio, ureter, ligamento): cuerpos cinematicos
        keep = np.ones(len(T), bool)
        self.structures = []
        near = np.zeros(len(T), np.int32)
        for s in cfg["structures"]:
            if s.get("radii") is not None:     # 1.3.60: radio variable (vesicula en pera del contexto)
                ds, _, rr = sdist_estructura(cent, s)
                keep &= ds > 0.05 * rr
                near += ds < 0.5 * self.spacing
                self.structures.append({**s, "pts": np.asarray(s["pts"], float), "radii": np.asarray(s["radii"], float)})
                continue
            d = poly_dist(cent, s["pts"])
            keep &= d > s["radius"] * 1.05
            near += d < s["radius"] + 0.5 * self.spacing
            self.structures.append({**s, "pts": np.asarray(s["pts"], float)})
        # grasa atrapada entre 2+ estructuras casi en contacto (hueco < media celda): el choque la aplasta y voltea tets
        keep &= near < 2
        T = T[keep]; cube = cube[keep]
        # proyectar a la superficie de cada estructura los vertices que quedaron dentro (pared lisa del hueco)
        proj = self._project_out()
        P = self.X[T]; nominal = np.prod(np.asarray(cfg["field_m"]) / np.array([nx, ny])) * cfg["fat_thickness_m"] / nz / 5
        vol = np.abs(np.linalg.det(np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]], -1))) / 6
        ok = vol > 0.15 * nominal * 0.75
        # astillas junto a las capsulas (mallas finas): calidad (6*sqrt2*V/l_rms^3) baja con vertices proyectados
        E = np.stack([P[:, a] - P[:, b] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], 1)
        lrms = np.sqrt((E ** 2).sum(2).mean(1)); qual = 6 * np.sqrt(2) * vol / np.maximum(lrms ** 3, 1e-18)
        ok &= ~((qual < cfg.get("min_tet_quality", 0.2)) & proj[T].any(1))
        # tets aplanados sobre una capsula (vertice proyectado + volumen pequeño): la grasa de encima los aplasta
        # al asentarse en el primer frame (hemicolectomia_der alta/ultra: J -1e-4 junto a la AMS/a. colica dcha.)
        ok &= ~((vol < cfg.get("min_proj_tet_vol", 0.0) * nominal) & proj[T].any(1))
        if self._proy_solver and cfg.get("fat_huella"):   # 1.3.74 (Phys P0-1, OFF): astillas de la grasa del contexto, proyectadas o no
            ok &= ~(qual < float((cfg.get("malla") or {}).get("calidad_astilla", 0.025)))
        T = T[ok]; cube = cube[ok]
        deg = np.bincount(T.ravel(), minlength=len(self.X))
        ok = (deg[T] >= 2).all(1)          # sin astillas colgando de un solo tet
        T = T[ok]; self.tet_cube = cube[ok].astype(np.int32)
        used = np.unique(T); remap = -np.ones(len(self.X), np.int64); remap[used] = np.arange(len(used))
        self.X = self.X[used]; self.T = remap[T].astype(np.int32)
        # orientar tets positivamente
        D = self._Ds(self.X)
        neg = np.linalg.det(D) < 0
        self.T[neg, 1], self.T[neg, 2] = self.T[neg, 2].copy(), self.T[neg, 1].copy()
        D = self._Ds(self.X)
        self.vol = np.linalg.det(D) / 6.0
        self.Dm_inv = np.linalg.inv(D)
        cent = self.X[self.T].mean(1)
        # materiales: 0 grasa, 1 ganglio
        self.mat = np.zeros(len(self.T), np.int32); self.node_of_tet = -np.ones(len(self.T), np.int32)
        nmin = int(cfg.get("min_node_tets", 20))
        for n, nd in enumerate(cfg["nodes"]):
            # solapamiento de volumen: centroide o >=2 vertices dentro de la esfera (no solo el centroide)
            dc = np.linalg.norm(cent - nd["c"], axis=1)
            nv = (np.linalg.norm(self.X[self.T] - np.asarray(nd["c"]), axis=2) < nd["r"]).sum(1)
            inside = ((dc < nd["r"]) | (nv >= 2)) & (self.node_of_tet < 0)
            if inside.sum() < nmin:   # mallas gruesas: los nmin tets mas cercanos (minimo de resolucion del ganglio)
                free = np.nonzero(self.node_of_tet < 0)[0]
                inside[free[np.argsort(dc[free])[:nmin]]] = True
            self.mat[inside] = 1; self.node_of_tet[inside] = n
        m = cfg["materials"]
        E = np.where(self.mat == 1, m["ganglio"]["E"], m["grasa"]["E"])
        nu = np.where(self.mat == 1, m["ganglio"]["nu"], m["grasa"]["nu"])
        rho = np.where(self.mat == 1, m["ganglio"]["rho"], m["grasa"]["rho"])
        # capas superficiales (p.ej. pared rectal en TAMIS): material >=2 en los tets a <depth de la superficie
        for ly in cfg.get("layers", []):
            ftop = fat_top(cent[:, 0], cent[:, 1], cfg); dep = ly["depth_m"]
            if ly.get("depth_celdas"):             # 1.3.68: espesor en celdas (peritoneo): max(depth_m, k * top / nz). Sin la clave = como antes
                dep = np.maximum(dep, float(ly["depth_celdas"]) * ftop / nz)
            sel = (self.mat == 0) & (cent[:, 2] > ftop - dep)
            self.mat[sel] = ly["mat"]; E = np.where(sel, ly["E"], E); nu = np.where(sel, ly["nu"], nu); rho = np.where(sel, ly["rho"], rho)
        # 1.3.60 F1 1.3 (Phys): rigidez por zona, E x mult en los tets cuyo centroide cae en la zona (AABB min/max o
        # esfera c/r; "mat" opcional: grasa | ganglio | capa). Lista vacia (defecto) = materiales de siempre.
        for z in cfg.get("zonas_rigidez") or []:
            ok_, msg_ = zona_rigidez_valida(z)        # 1.3.61 (Phys): mat desconocido o mult fuera de [0.1, 50] -> se ignora
            if not ok_:
                print("[aviso] zonas_rigidez:", msg_); continue
            E = np.where(zona_mask(cent, z, self.mat), E * float(z.get("mult", 1.0)), E)
        self.mu = E / (2 * (1 + nu)); self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mass = np.zeros(len(self.X))
        np.add.at(mass, self.T.ravel(), np.repeat(rho * self.vol / 4, 4))
        # suelo de masa: vertices con muy poco volumen (bordes de hueco/astillas) tenian w ~10x la mediana -> inversiones
        mass = np.maximum(mass, cfg.get("mass_floor_frac", 0.3) * np.median(mass)); self.mass = mass
        # fijos: capa inferior (adherida a la pared pelvica) y bordes laterales/caudales
        zb = self.X[:, 2] < 1e-9
        edge = (self.X[:, 0] < 1e-9) | (self.X[:, 0] > W - 1e-9) | (self.X[:, 1] < 1e-9) | (self.X[:, 1] > H - 1e-9)
        self.pinned = zb | (edge & ((self.X[:, 2] < 0.5 * cfg["fat_thickness_m"]) | bool(cfg.get("tubular"))))
        self.inv_mass = np.where(self.pinned, 0.0, 1.0 / np.maximum(mass, 1e-12))
        # 1.3.60 F1 1.2 (Phys): soporte local. soporte.on = false (defecto): sin home_k (como 1.3.58).
        so = cfg.get("soporte") or {}
        if str(so.get("on", False)).strip().lower() in ("1", "true", "on", "yes", "si", "sí"):
            self.tau_home = soporte_tau(self, cfg)
            sub = int(cfg["presets"][preset]["substeps"]); h = float(cfg.get("dt", 1 / 60)) / max(1, sub)
            self.home_k = (1.0 - np.exp(-h / self.tau_home)).astype(np.float32)
        # luz tubular (TAMIS): la pared se curva como un canal concavo hacia la optica (vista desde la luz rectal).
        # Isometrico en el eje x = cx (lesion); el reposo (Dm_inv, vol) se recalcula en la forma curvada.
        tub = cfg.get("tubular")
        if tub:
            self.X = bend_tubular(self.X, tub)
            for st in self.structures:   # densificar antes de doblar: la cuerda entre 3 puntos cortaba la grasa doblada
                P = st["pts"]; n = 16
                P = np.concatenate([P[i] + np.linspace(0, 1, n, endpoint=False)[:, None] * (P[i + 1] - P[i]) for i in range(len(P) - 1)] + [P[-1:]])
                st["pts"] = bend_tubular(P, tub)
            D = self._Ds(self.X); self.vol = np.linalg.det(D) / 6.0; self.Dm_inv = np.linalg.inv(D)
        # colores por bloque: cubos con la misma paridad (i%2,j%2,k%2) no comparten vertices -> 8 colores;
        # un hilo resuelve en serie los <=5 tets de su cubo (Gauss-Seidel paralelo, determinista)
        nc = len(self.cube_class)
        ct = -np.ones((nc, 5), np.int32); fill = np.zeros(nc, np.int32)
        for t, c in enumerate(self.tet_cube.tolist()):
            ct[c, fill[c]] = t; fill[c] += 1
        live = np.nonzero(fill > 0)[0]
        order = live[np.argsort(self.cube_class[live], kind="stable")]
        cnt = np.bincount(self.cube_class[order], minlength=8)
        self.blocks = {"cube_tets": ct[order], "starts": np.concatenate([[0], np.cumsum(cnt)]).astype(np.int32)}

    def _project_out(self):
        """Vertices dentro de una estructura -> a su superficie (pared lisa del hueco). Devuelve la mascara."""
        proj = np.zeros(len(self.X), bool)
        for st in self.structures:
            P = st["pts"]
            if st.get("radii") is not None and self._proy_solver:   # 1.3.74 (Phys P0-1, OFF): mismos subsegmentos y radio MEDIO que el solver
                segs = _subsegmentos_solver(st)
                for _ in range(2):
                    best = None
                    for a_, b_, r_ in segs:
                        d, t = seg_dist(self.X, a_, b_)
                        q = a_ + t[:, None] * (b_ - a_)
                        sd = d - r_
                        best = (sd, q, np.full(len(d), r_)) if best is None else (np.where(sd < best[0], sd, best[0]),
                                np.where((sd < best[0])[:, None], q, best[1]), np.where(sd < best[0], r_, best[2]))
                    inside = best[0] < 0
                    q, rr = best[1], best[2]
                    dirv = self.X[inside] - q[inside]; L = np.linalg.norm(dirv, axis=1, keepdims=True)
                    dirv = np.where(L > 1e-9, dirv / np.maximum(L, 1e-12), np.array([0, 0, 1.0]))
                    self.X[inside] = q[inside] + dirv * rr[inside][:, None] * float((self.cfg.get("malla") or {}).get("proyeccion_factor", 1.0))
                    proj |= inside
                continue
            if st.get("radii") is not None:    # 1.3.60: radio variable
                for _ in range(2):
                    ds, q, rr = sdist_estructura(self.X, st); inside = ds < 0
                    dirv = self.X[inside] - q[inside]; L = np.linalg.norm(dirv, axis=1, keepdims=True)
                    dirv = np.where(L > 1e-9, dirv / np.maximum(L, 1e-12), np.array([0, 0, 1.0]))
                    self.X[inside] = q[inside] + dirv * rr[inside][:, None]; proj |= inside
                continue
            for _ in range(2):
                best = None
                for i in range(len(P) - 1):
                    d, t = seg_dist(self.X, P[i], P[i + 1])
                    q = P[i] + t[:, None] * (P[i + 1] - P[i])
                    best = (d, q) if best is None else (np.where(d < best[0], d, best[0]), np.where((d < best[0])[:, None], q, best[1]))
                d, q = best; inside = d < st["radius"]
                dirv = self.X[inside] - q[inside]; L = np.linalg.norm(dirv, axis=1, keepdims=True)
                dirv = np.where(L > 1e-9, dirv / np.maximum(L, 1e-12), np.array([0, 0, 1.0]))
                self.X[inside] = q[inside] + dirv * st["radius"]; proj |= inside
        return proj

    def _Ds(self, X):
        P = X[self.T]
        return np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]], -1)

    @property
    def n_tets(self):
        return len(self.T)


SOPORTE_TAU_DEFECTO = {"fascia_hilio": 0.25, "grasa": 1.5, "bordes": 4.0}


ZONA_MATS = ("grasa", "ganglio", "capa")
ZONA_MULT = (0.1, 50.0)


def zona_rigidez_valida(z):
    """1.3.61 (revision de Phys de F1): (ok, mensaje). mat en grasa|ganglio|capa (o ausente); mult en [0.1, 50]."""
    if z.get("mat") is not None and z["mat"] not in ZONA_MATS:
        return False, f"mat {z['mat']!r} desconocido (grasa, ganglio o capa): zona ignorada"
    try:
        m = float(z.get("mult", 1.0))
    except (TypeError, ValueError):
        return False, f"mult {z.get('mult')!r} no numerico: zona ignorada"
    if not (ZONA_MULT[0] <= m <= ZONA_MULT[1]):
        return False, f"mult {m} fuera de [{ZONA_MULT[0]}, {ZONA_MULT[1]}]: zona ignorada"
    return True, ""


def zona_mask(cent, z, mat=None):
    """1.3.60: centroides dentro de la zona: AABB ("min"/"max", 2 o 3 componentes) o esfera ("c"/"r"); "mat" filtra."""
    cent = np.asarray(cent, float)
    if "c" in z:
        c = np.asarray(z["c"], float); m = np.linalg.norm(cent[:, :len(c)] - c, axis=1) <= float(z["r"])
    else:
        lo, hi = np.asarray(z["min"], float), np.asarray(z["max"], float); k = len(lo)
        m = np.all((cent[:, :k] >= lo) & (cent[:, :k] <= hi), axis=1)
    if z.get("mat") is not None and mat is not None:
        code = {"grasa": 0, "ganglio": 1}.get(z["mat"])
        m &= (mat == code) if code is not None else (mat >= 2)
    return m


def soporte_tau(sc, cfg):
    """1.3.60 F1 1.2: tau_home (s) por vertice. fascia_hilio: a <= r + 1,5 celdas de una estructura o en una capa
    (mat >= 2); bordes: a <= 1,5 celdas del borde del campo; grasa: el resto. Fijos: inf (no se usa)."""
    t = {**SOPORTE_TAU_DEFECTO, **((cfg.get("soporte") or {}).get("tau_home_s") or {})}
    X = sc.X; W, H = cfg["field_m"]; m = 1.5 * sc.spacing
    tau = np.full(len(X), float(t["grasa"]))
    edge = (X[:, 0] < m) | (X[:, 0] > W - m) | (X[:, 1] < m) | (X[:, 1] > H - m)
    tau[edge] = float(t["bordes"])
    near = np.zeros(len(X), bool)
    for st in sc.structures:
        if st.get("radii") is not None:
            near |= sdist_estructura(X, st)[0] <= m
        else:
            near |= poly_dist(X, st["pts"]) <= st["radius"] + m
    lay = np.zeros(len(X), bool); lay[np.unique(sc.T[sc.mat >= 2].ravel())] = True
    tau[near | lay] = float(t["fascia_hilio"])
    tau[sc.pinned] = np.inf
    return tau


def bend_tubular(X, tub):
    """(x,y,z) plano -> canal de radio R (centro de curvatura sobre la pared, eje paralelo a y)."""
    X = np.array(X, float); R = float(tub["lumen_r_m"]); cx = float(tub.get("axis_x_m", 0.05)); z0 = float(tub.get("surface_z_m", 0.0))
    phi = (X[:, 0] - cx) / R; rho = R + (z0 - X[:, 2])         # superficie (z=z0) a radio R, la grasa hacia fuera
    out = X.copy(); out[:, 0] = cx + rho * np.sin(phi); out[:, 2] = z0 + R - rho * np.cos(phi)
    return out


def color_tets(T, n_verts):
    """Coloreado voraz determinista: tets del mismo color no comparten vertices -> Gauss-Seidel paralelo sin carreras
    (resultado identico en GPU y CPU, independiente del orden de hilos)."""
    vmask = [0] * n_verts   # bitmask de colores usados por vertice (int de Python: sin limite)
    col = np.empty(len(T), np.int32)
    for t, tet in enumerate(T.tolist()):
        used = vmask[tet[0]] | vmask[tet[1]] | vmask[tet[2]] | vmask[tet[3]]
        c = 0
        while used >> c & 1:
            c += 1
        col[t] = c
        b = 1 << c
        for v in tet:
            vmask[v] |= b
    order = np.argsort(col, kind="stable")
    counts = np.bincount(col)
    starts = np.concatenate([[0], np.cumsum(counts)])
    return {"order": order.astype(np.int32), "starts": starts.astype(np.int32), "n": int(len(counts))}


def _on_flag(v):
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "on", "yes", "si", "sí")


def _subsegmentos_solver(st):
    """1.3.74 (Phys P0-1): la MISMA division en subsegmentos de radio medio que XPBDSolver (xpbd.py) usa para colisionar."""
    P = np.asarray(st["pts"], float); R = np.asarray(st["radii"], float); out = []
    for i in range(len(P) - 1):
        k = int(min(8, max(1, np.ceil(abs(R[i + 1] - R[i]) / 0.001))))
        for j in range(k):
            t0, t1 = j / k, (j + 1) / k
            out.append((P[i] + t0 * (P[i + 1] - P[i]), P[i] + t1 * (P[i + 1] - P[i]), R[i] + 0.5 * (t0 + t1) * (R[i + 1] - R[i])))
    return out
