"""1.3.51 (Bloque A, base para B y C): solver XPBD 1D de curvas (hilo de sutura, varillas empotradas, lazos).

SEPARADO de XPBDSolver (tejido tetraedrico en Taichi): NumPy puro, sin compilacion, determinista y barato para
60-120 nodos. 'Small steps' (Macklin 2019): 8-12 subpasos con una iteracion por subpaso dentro de dt = 1/60.

Restricciones:
  * distancia entre nodos consecutivos (compliance alpha_d; 0 = inextensible),
  * flexion como distancia i <-> i+2 (compliance alpha_b; mayor = mas flexible),
  * anclaje: w[i] = 0 (nodo cinematico; set_anchor mueve su posicion objetivo: varilla empotrada, aguja en el porta),
  * LRA ('long range attachments', Kim et al. 2012): ningun nodo libre se aleja de su ancla mas cercana mas que la
    longitud de arco en reposo entre ambos -> sin estiramiento acumulado en hilos largos colgando (desigualdad),
  * suelo opcional z >= z_suelo (friccion simple),
  * auto-colision hilo-hilo con hash espacial 3D de celda 2,5 * r_hilo (pares |i-j| >= 3 a menos de 2 r).
Gauss-Seidel por COLORES vectorizado: las aristas pares y las impares no comparten nodos (2 colores); la flexion
i,i+2 usa 4 colores. Asi cada color se resuelve en una sola operacion NumPy sin carreras.
Unidades: metros, segundos, kg."""
import numpy as np

DT = 1.0 / 60.0
SUBPASOS_MIN, SUBPASOS_MAX = 8, 12
NODOS_MIN, NODOS_MAX = 60, 120
CELDA_HASH_K = 2.5


class CurveXPBD:
    def __init__(self, points, r_hilo=0.00015, masa_total=0.0005, substeps=10, compliance_dist=0.0,
                 compliance_bend=1e-4, gravity=(0.0, 0.0, -9.81), damping=0.02, z_suelo=None, self_collision=True,
                 friccion=0.4, iters=2, lra=True):
        X = np.asarray(points, float).reshape(-1, 3)
        if not (2 <= len(X)):
            raise ValueError("la curva necesita >= 2 nodos")
        self.n = len(X)
        self.substeps = int(np.clip(int(substeps), SUBPASOS_MIN, SUBPASOS_MAX))
        self.x = X.copy(); self.v = np.zeros_like(X); self.xp = X.copy()
        self.w = np.full(self.n, self.n / max(float(masa_total), 1e-9))
        self.w_libre = self.w.copy()
        self.L = np.linalg.norm(X[1:] - X[:-1], axis=1)           # reposo de las aristas
        self.L2 = np.linalg.norm(X[2:] - X[:-2], axis=1)          # reposo de la flexion (i, i+2)
        self.r = float(r_hilo); self.a_d = float(compliance_dist); self.a_b = float(compliance_bend)
        self.g = np.asarray(gravity, float); self.damping = float(damping)
        self.z_suelo = z_suelo; self.self_collision = bool(self_collision); self.friccion = float(friccion)
        self.anchor = {}                                          # i -> posicion objetivo (w = 0)
        self.iters = max(1, int(iters)); self.lra = bool(lra)
        self.arc = np.concatenate([[0.0], np.cumsum(self.L)])     # longitud de arco en reposo por nodo
        e = np.arange(self.n - 1); b = np.arange(self.n - 2)
        self._e_col = [e[e % 2 == 0], e[e % 2 == 1]]
        self._b_col = [b[(b % 4) == k] for k in range(4)]
        self.colisiones = 0

    # --- anclajes
    def pin(self, i, pos=None):
        """Fija el nodo i (w = 0). pos = None: donde esta."""
        i = int(i) % self.n
        self.anchor[i] = self.x[i].copy() if pos is None else np.asarray(pos, float).copy()
        self.w[i] = 0.0; self.x[i] = self.anchor[i]; self.v[i] = 0.0

    def set_anchor(self, i, pos):
        i = int(i) % self.n
        if i not in self.anchor:
            self.pin(i, pos)
        self.anchor[i] = np.asarray(pos, float).copy()

    def unpin(self, i):
        i = int(i) % self.n
        self.anchor.pop(i, None); self.w[i] = self.w_libre[i]

    # --- metricas
    def length(self):
        return float(np.linalg.norm(self.x[1:] - self.x[:-1], axis=1).sum())

    def rest_length(self):
        return float(self.L.sum())

    def stretch(self):
        """Estiramiento por arista (1 = reposo)."""
        return np.linalg.norm(self.x[1:] - self.x[:-1], axis=1) / np.maximum(self.L, 1e-12)

    # --- restricciones
    def _solve_dist(self, idx_i, idx_j, rest, alpha_t, lam):
        xi, xj = self.x[idx_i], self.x[idx_j]
        d = xi - xj; ln = np.linalg.norm(d, axis=1); ok = ln > 1e-12
        n = np.zeros_like(d); n[ok] = d[ok] / ln[ok, None]
        C = ln - rest
        wi, wj = self.w[idx_i], self.w[idx_j]
        den = wi + wj + alpha_t
        dl = np.where(den > 0, (-C - alpha_t * lam) / np.maximum(den, 1e-30), 0.0)
        lam += dl
        self.x[idx_i] += (wi * dl)[:, None] * n
        self.x[idx_j] -= (wj * dl)[:, None] * n
        return lam

    def _lra(self):
        if not self.lra or not self.anchor:
            return
        idx = np.array(sorted(self.anchor)); free = np.nonzero(self.w > 0)[0]
        if not len(free):
            return
        k = np.abs(self.arc[free][:, None] - self.arc[idx][None]).argmin(1)     # ancla mas cercana por arco
        a = idx[k]; lim = np.abs(self.arc[free] - self.arc[a])
        d = self.x[free] - self.x[a]; ln = np.linalg.norm(d, axis=1)
        over = ln > lim
        if over.any():
            f = free[over]
            self.x[f] = self.x[a[over]] + d[over] * (lim[over] / ln[over])[:, None]

    def _floor(self):
        if self.z_suelo is None:
            return
        below = self.x[:, 2] < self.z_suelo
        if below.any():
            self.x[below, 2] = self.z_suelo
            dxy = self.x[below, :2] - self.xp[below, :2]                # friccion: frena el deslizamiento
            self.x[below, :2] -= dxy * self.friccion

    def step(self, dt=DT):
        h = float(dt) / self.substeps
        for i, p in self.anchor.items():
            self.w[i] = 0.0
        for _ in range(self.substeps):
            self.xp[:] = self.x
            free = self.w > 0
            self.v[free] += self.g * h
            if self.damping:
                self.v *= max(0.0, 1.0 - self.damping * h / DT)
            self.x[free] += self.v[free] * h
            for i, p in self.anchor.items():
                self.x[i] = p
            ad = self.a_d / (h * h); ab = self.a_b / (h * h)
            for _it in range(self.iters):
                for col in self._e_col:
                    if len(col):
                        self._solve_dist(col, col + 1, self.L[col], ad, np.zeros(len(col)))
                for col in self._b_col:
                    if len(col):
                        self._solve_dist(col, col + 2, self.L2[col], ab, np.zeros(len(col)))
            self._lra()
            self._floor()
            self.v = (self.x - self.xp) / h
        if self.self_collision:
            self.colisiones = self.resolve_self_collision()
        return self

    # --- auto-colision (hash espacial 3D)
    def cell_size(self):
        return CELDA_HASH_K * self.r

    def collision_pairs(self, x=None):
        """Pares (i, j), j >= i + 3, con |xi - xj| < 2 r usando un hash espacial de celda 2,5 r (27 vecinas)."""
        x = self.x if x is None else x
        cs = self.cell_size(); keys = np.floor(x / cs).astype(np.int64)
        grid = {}
        for i, k in enumerate(map(tuple, keys)):
            grid.setdefault(k, []).append(i)
        out = []; d2min = (2 * self.r) ** 2
        offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
        for i, k in enumerate(map(tuple, keys)):
            for o in offs:
                for j in grid.get((k[0] + o[0], k[1] + o[1], k[2] + o[2]), ()):
                    if j >= i + 3:
                        dv = x[i] - x[j]
                        if float(dv @ dv) < d2min:
                            out.append((i, j))
        return out

    def collision_pairs_brute(self, x=None):
        x = self.x if x is None else x
        out = []; d2min = (2 * self.r) ** 2
        for i in range(self.n):
            for j in range(i + 3, self.n):
                dv = x[i] - x[j]
                if float(dv @ dv) < d2min:
                    out.append((i, j))
        return out

    def resolve_self_collision(self, iters=2):
        tot = 0
        for _ in range(iters):
            pairs = self.collision_pairs()
            tot = max(tot, len(pairs))
            for i, j in pairs:
                d = self.x[i] - self.x[j]; ln = float(np.linalg.norm(d))
                wi, wj = self.w[i], self.w[j]
                if wi + wj <= 0:
                    continue
                n = d / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])
                pen = 2 * self.r - ln
                self.x[i] += n * pen * wi / (wi + wj); self.x[j] -= n * pen * wj / (wi + wj)
            if not pairs:
                break
        return tot


def straight_curve(p0, p1, n):
    """n nodos equiespaciados de p0 a p1."""
    t = np.linspace(0.0, 1.0, int(n))[:, None]
    return np.asarray(p0, float)[None] * (1 - t) + np.asarray(p1, float)[None] * t
