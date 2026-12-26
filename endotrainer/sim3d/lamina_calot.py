"""1.3.77 (P0-3, peritoneo.lamina_calot, OFF): lamina peritoneal deformable sobre el infundibulo y el triangulo de Calot.

Lamina propia en numpy (XPBD de tela: distancia + flexion), separada del solver de tetraedros: no escribe en el tejido
ni en la vesicula, asi que con la bandera encendida la fisica del tejido y de la vesicula sigue igual. Con la bandera
apagada no se crea nada (sin objeto, sin dibujo) y todo es identico a 1.3.76.

- Forma: rejilla sobre la superficie de la grasa del triangulo (reposo), un poco por encima.
- Uniones: borde hepatico (vertices del borde hacia el higado, fijos en su sitio de reposo sobre el lecho), borde
  vesicular (sigue a los vertices mas cercanos de la vesicula deformable) y uniones interiores a la grasa (siguen a los
  vertices de superficie de la grasa mientras esos vertices sigan vivos).
- Apertura: usa la ruta de diseccion existente. Cada tetraedro de grasa que desactiva la diseccion (tijera o maryland
  abriendo, diseccion roma cerrada -> abre, o energia) suma dosis a los vertices de la lamina cercanos; la traccion de
  la pinza real (agarre de grasa o de vesicula que se aleja de su ancla) multiplica la dosis. No hay gancho.
  Cuando la dosis de un vertice pasa el umbral se rompen sus uniones con la grasa y se abren sus aristas: la lamina se
  retrae hacia sus bordes y aparece la ventana.
- Islas: los trozos de lamina que ya no estan unidos a ninguna union viva se descartan (no se dibujan ni se simulan).
"""
import numpy as np

DEFECTO = {
    "on": False,
    "x0": 0.030, "x1": 0.066, "y0": 0.012, "y1": 0.050,
    "nx": 19, "ny": 20,
    "offset_m": 0.0006,
    "iteraciones": 4,
    "amortiguacion": 0.25,
    "flexion": 0.15,
    "union_rigidez": 0.35,
    "dosis_radio_m": 0.0045,
    "dosis_umbral": 3.0,
    "traccion_ref_m": 0.006,
    "traccion_ganancia": 1.5,
}


def _on(v):
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "on", "yes", "si", "sí")


def parametros(cfg):
    p = dict(DEFECTO)
    b = (cfg or {}).get("peritoneo")
    if isinstance(b, dict):
        p.update({k: v for k, v in b.items() if k in DEFECTO or k == "lamina_calot"})
    if "lamina_calot" in p:
        p["on"] = p.pop("lamina_calot")
    p["on"] = _on(p["on"])
    return p


def lamina_on(cfg):
    return parametros(cfg)["on"]


class LaminaCalot:
    def __init__(self, tissue, cfg):
        self.T = tissue
        self.p = p = parametros(cfg)
        nx, ny = int(p["nx"]), int(p["ny"])
        xs = np.linspace(float(p["x0"]), float(p["x1"]), nx)
        ys = np.linspace(float(p["y0"]), float(p["y1"]), ny)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        x = tissue.positions().astype(np.float64)
        sv = np.unique(tissue.surface())
        S = x[sv]
        z = np.empty(gx.size)
        for i, (a, b) in enumerate(zip(gx.ravel(), gy.ravel())):
            m = (np.abs(S[:, 0] - a) < 0.0025) & (np.abs(S[:, 1] - b) < 0.0025)
            z[i] = (S[m, 2].max() if m.any() else np.median(S[:, 2])) + float(p["offset_m"])
        X = np.stack([gx.ravel(), gy.ravel(), z], 1)
        self.n = n = len(X)
        self.nx, self.ny = nx, ny
        self.X0 = X.copy(); self.x = X.copy(); self.xp = X.copy(); self.v = np.zeros_like(X)
        vid = np.arange(n).reshape(nx, ny)
        tri = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                a, b, c, d = vid[i, j], vid[i + 1, j], vid[i, j + 1], vid[i + 1, j + 1]
                tri += [(a, b, d), (a, d, c)]
        self.F = np.array(tri, np.int64)
        E = set()
        for a, b, c in self.F:
            for u, w in ((a, b), (b, c), (c, a)):
                E.add((min(u, w), max(u, w)))
        # flexion: pares de vertices opuestos de triangulos vecinos
        opp = {}
        for a, b, c in self.F:
            for u, w, o in ((a, b, c), (b, c, a), (c, a, b)):
                opp.setdefault((min(u, w), max(u, w)), []).append(o)
        B = [tuple(v) for v in opp.values() if len(v) == 2]
        self.B = np.array(B, np.int64).reshape(-1, 2)
        self.E = np.array(sorted(E), np.int64)
        self.erest = np.linalg.norm(X[self.E[:, 0]] - X[self.E[:, 1]], axis=1)
        self.brest = np.linalg.norm(X[self.B[:, 0]] - X[self.B[:, 1]], axis=1) if len(self.B) else np.zeros(0)
        self.eon = np.ones(len(self.E), bool)
        deg = np.bincount(self.E.ravel(), minlength=n) + (np.bincount(self.B.ravel(), minlength=n) if len(self.B) else 0)
        self.wjac = 1.0 / np.maximum(deg, 1)          # Jacobi: reparte la correccion entre las restricciones del vertice
        self.von = np.ones(n, bool)
        self.dosis = np.zeros(n)
        # --- uniones
        # borde hepatico: i = 0 (x menor, hacia el hilio) fijo en reposo
        self.fijos = vid[0, :].copy()
        self.w = np.ones(n)
        self.w[self.fijos] = 0.0
        # borde vesicular: i = nx-1, sigue al vertice mas cercano de la vesicula
        ves = getattr(tissue, "vesicula", None)
        self.ves_idx = vid[-1, :].copy()
        self.ves_ref = None
        if ves is not None:
            vx = np.asarray(ves.x, np.float64)
            self.ves_ref = np.array([int(np.argmin(np.linalg.norm(vx - X[k], axis=1))) for k in self.ves_idx])
            self.ves_off = X[self.ves_idx] - vx[self.ves_ref]
        # uniones interiores a la grasa: cada 3 vertices interiores
        fat_v = []
        for i in range(2, nx - 2, 3):
            for j in range(2, ny - 1, 3):
                fat_v.append(int(vid[i, j]))
        self.fat_idx = np.array(fat_v, np.int64)
        self.fat_ref = np.array([int(sv[np.argmin(np.linalg.norm(S - X[k], axis=1))]) for k in self.fat_idx], np.int64)
        self.fat_off = X[self.fat_idx] - x[self.fat_ref]
        self.fat_on = np.ones(len(self.fat_idx), bool)
        self._act_prev = tissue.active.copy()
        self._fat_cent = None
        # soporte: altura de la grasa viva bajo cada vertice (se recalcula cuando cambia la topologia de la grasa)
        self._sv = sv
        self._topo = tissue.topo
        self._suelo = self._altura_grasa(x)
        self.abiertos = 0
        self.islas_descartadas = 0
        self.ver = 0
        self._F_draw = self.F.copy()

    def _altura_grasa(self, x):
        S = x[self._sv]
        vivo = np.ones(len(self._sv), bool)
        # un vertice de superficie sigue vivo si pertenece a algun tetraedro activo
        live = np.zeros(len(x), bool); live[self.T.scene.T[self.T.active].ravel()] = True
        vivo = live[self._sv]
        S = S[vivo]
        z = np.full(self.n, -1.0)
        if not len(S):
            return z
        for i in range(self.n):
            m = (np.abs(S[:, 0] - self.X0[i, 0]) < 0.0022) & (np.abs(S[:, 1] - self.X0[i, 1]) < 0.0022)
            if m.any():
                z[i] = S[m, 2].max()
        return z

    # ------------------------------------------------------------------ dosis
    def _traccion(self):
        T = self.T
        t = 0.0
        x = None
        for g in T.grab.values():
            if x is None:
                x = T.positions()
            idx = np.asarray(g["idx"], np.int64)
            if len(idx):
                t = max(t, float(np.linalg.norm(x[idx] - np.asarray(g["center"]), axis=1).mean()))
        ves = getattr(T, "vesicula", None)
        if ves is not None:
            for g in (getattr(ves, "grabs", {}) or {}).values():
                try:
                    idx = np.asarray(g.get("idx", []), np.int64)
                    if len(idx):
                        t = max(t, float(np.linalg.norm(np.asarray(ves.x)[idx] - np.asarray(ves.x0)[idx], axis=1).mean()))
                except Exception:
                    pass
        return t

    def _disecados(self):
        T = self.T
        nuevos = np.nonzero(self._act_prev & ~T.active & T.fat)[0]
        self._act_prev = T.active.copy()
        if not len(nuevos):
            return None
        if self._fat_cent is None or len(self._fat_cent) != len(T.active):
            self._fat_cent = T._centroids()
        return self._fat_cent[nuevos]

    def paso(self, dt):
        p = self.p
        cent = self._disecados()
        trac = self._traccion()
        mult = 1.0 + float(p["traccion_ganancia"]) * min(2.0, trac / max(float(p["traccion_ref_m"]), 1e-6))
        cambio = False
        if cent is not None:
            r = float(p["dosis_radio_m"])
            d = np.linalg.norm(self.X0[:, None, :] - cent[None, :, :], axis=2)
            self.dosis += (d < r).sum(1) * mult
            um = float(p["dosis_umbral"])
            abre = (self.dosis >= um) & self.von
            if abre.any():
                self.eon &= ~(abre[self.E[:, 0]] | abre[self.E[:, 1]])
                self.fat_on &= ~abre[self.fat_idx]
                self.von &= ~abre
                self.abiertos = int((~self.von).sum())
                cambio = True
        if self.T.topo != self._topo:
            self._topo = self.T.topo
            self._sv = np.unique(self.T.surface())
            self._suelo = self._altura_grasa(self.T.positions())
        self._solver(dt)
        if cambio or cent is not None:
            self._islas()
        self.ver += 1

    def _acum(self, idx, val):
        return np.stack([np.bincount(idx, val[:, k], self.n) for k in range(3)], 1)

    def _solver(self, dt):
        p = self.p
        h = float(dt)
        x = self.x
        self.xp = x.copy()
        libre = self.w > 0
        self.v[libre, 2] -= 0.3 * h                     # gravedad suave: la lamina cae sobre el tejido
        x[libre] += self.v[libre] * h
        it = int(p["iteraciones"])
        E = self.E[self.eon]; rest = self.erest[self.eon]
        ea, eb = E[:, 0], E[:, 1]
        ba, bb = (self.B[:, 0], self.B[:, 1]) if len(self.B) else (None, None)
        # lecturas de la fisica UNA vez por paso (en GPU, positions() sincroniza): la lamina solo lee
        xs = self.T.positions()
        on = self.fat_on & self.von[self.fat_idx]
        tgt_f = xs[self.fat_ref[on]] + self.fat_off[on] if on.any() else None
        ii_f = self.fat_idx[on]
        ves = getattr(self.T, "vesicula", None)
        tgt_v = np.asarray(ves.x, np.float64)[self.ves_ref] + self.ves_off if (ves is not None and self.ves_ref is not None) else None
        k = float(p["union_rigidez"])
        flex = float(p["flexion"])
        for _ in range(it):
            if len(E):
                d = x[eb] - x[ea]; L = np.sqrt((d * d).sum(1)) + 1e-12
                wa, wb = self.w[ea], self.w[eb]
                c = (L - rest) / np.maximum(wa + wb, 1e-12)
                corr = (d / L[:, None]) * c[:, None]
                x += self._acum(ea, corr * (wa * self.wjac[ea])[:, None])
                x -= self._acum(eb, corr * (wb * self.wjac[eb])[:, None])
            if ba is not None:
                d = x[bb] - x[ba]; L = np.sqrt((d * d).sum(1)) + 1e-12
                wa, wb = self.w[ba], self.w[bb]
                c = flex * (L - self.brest) / np.maximum(wa + wb, 1e-12)
                corr = (d / L[:, None]) * c[:, None]
                x += self._acum(ba, corr * (wa * self.wjac[ba])[:, None])
                x -= self._acum(bb, corr * (wb * self.wjac[bb])[:, None])
            x[self.fijos] = self.X0[self.fijos]
            if tgt_f is not None:
                x[ii_f] += k * (tgt_f - x[ii_f]) * (self.w[ii_f] > 0)[:, None]
            if tgt_v is not None:
                ii = self.ves_idx
                x[ii] += k * (tgt_v - x[ii]) * (self.w[ii] > 0)[:, None]
        self.x = x
        # no atravesar la grasa viva: la lamina descansa sobre ella
        bajo = (x[:, 2] < self._suelo + 0.0003) & (self._suelo > -0.5) & (self.w > 0)
        x[bajo, 2] = self._suelo[bajo] + 0.0003
        self.v = (x - self.xp) / h
        self.v *= (1.0 - float(p["amortiguacion"]))
        self.v[~libre] = 0.0

    def _islas(self):
        n = self.n
        padre = np.arange(n)

        def raiz(a):
            while padre[a] != a:
                padre[a] = padre[padre[a]]; a = padre[a]
            return a
        for (a, b), on in zip(self.E, self.eon):
            if on and self.von[a] and self.von[b]:
                ra, rb = raiz(a), raiz(b)
                if ra != rb:
                    padre[ra] = rb
        anclas = set()
        for k in self.fijos:
            if self.von[k]:
                anclas.add(raiz(k))
        for k in self.ves_idx:
            if self.von[k]:
                anclas.add(raiz(k))
        for k, on in zip(self.fat_idx, self.fat_on):
            if on and self.von[k]:
                anclas.add(raiz(k))
        keep = np.array([self.von[i] and raiz(i) in anclas for i in range(n)])
        perdidos = int((self.von & ~keep).sum())
        if perdidos:
            self.islas_descartadas += perdidos
            self.von &= keep
        F = self.F[self.von[self.F].all(1)]
        self._F_draw = F

    def caras(self):
        return self._F_draw
