"""1.3.77 (P0-1, vesicula.malla_dibujo_fina, OFF): subdivision SOLO DE DIBUJO de la vesicula deformable.

La fisica sigue en la icosfera de 642 vertices. Para dibujar, cada triangulo se parte en 4 (subdivision de Loop,
Charles Loop 1987): los vertices nuevos son combinaciones de los extremos de la arista y de los dos vertices opuestos,
y los vertices originales se relajan hacia sus vecinos. Resultado: 2562 vertices y 5120 caras, con silueta y brillos
mas suaves, sin tocar el solver. Como es una combinacion lineal fija, la malla de dibujo sigue exactamente a la fisica.
Las caras de una arista perforada siguen sin dibujarse (se ocultan sus 4 hijas). Con la bandera apagada no se crea
nada y el dibujo es el de 1.3.76.
"""
import math

import numpy as np


def _on(v):
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "on", "yes", "si", "sí")


def malla_fina_on(cfg):
    return _on(((cfg or {}).get("vesicula") or {}).get("malla_dibujo_fina", False))


def _topologia(F):
    F = np.asarray(F, np.int64)
    nf = len(F)
    edges = {}          # (p,q) -> [indice, opuesto1, opuesto2]
    idx = np.empty((nf, 3), np.int64)
    for f in range(nf):
        a, b, c = int(F[f, 0]), int(F[f, 1]), int(F[f, 2])
        for k, (p, q, o) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
            key = (p, q) if p < q else (q, p)
            e = edges.get(key)
            if e is None:
                e = [len(edges), o, -1]; edges[key] = e
            else:
                e[2] = o
            idx[f, k] = e[0]
    keys = [None] * len(edges)
    for key, e in edges.items():
        keys[e[0]] = (key, e[1], e[2])
    return idx, keys


class MallaFina:
    """Malla de dibujo subdividida (Loop). posiciones = S @ x, con S fija."""

    def __init__(self, F):
        self.F0 = np.asarray(F, np.int64)
        idx, keys = _topologia(self.F0)
        n0 = int(self.F0.max()) + 1
        self.n0 = n0; self.k = len(keys)
        nf = len(self.F0)
        # vertices nuevos (aristas)
        self.edge_w = []                      # por arista: lista (vertice, peso)
        for (p, q), o1, o2 in keys:
            if o1 >= 0 and o2 >= 0:
                self.edge_w.append(((p, 0.375), (q, 0.375), (o1, 0.125), (o2, 0.125)))
            else:
                self.edge_w.append(((p, 0.5), (q, 0.5)))
        # vertices originales
        nb = [set() for _ in range(n0)]
        for (p, q), _, _ in keys:
            nb[p].add(q); nb[q].add(p)
        self.vert_w = []
        for v in range(n0):
            nn = len(nb[v]); beta = (1.0 / nn) * (0.625 - (0.375 + 0.25 * math.cos(2.0 * math.pi / nn)) ** 2)
            self.vert_w.append([(v, 1.0 - nn * beta)] + [(u, beta) for u in sorted(nb[v])])
        F4 = np.empty((4 * nf, 3), np.int64)
        for f in range(nf):
            a, b, c = int(self.F0[f, 0]), int(self.F0[f, 1]), int(self.F0[f, 2])
            ab, bc, ca = n0 + idx[f, 0], n0 + idx[f, 1], n0 + idx[f, 2]
            F4[4 * f:4 * f + 4] = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        self.F4 = F4
        self.padre = np.repeat(np.arange(nf), 4)
        self.n = n0 + self.k

    def _matriz(self):
        """Indices y pesos fijos (n, m) para evaluar la combinacion lineal de forma vectorial."""
        filas = list(self.vert_w) + list(self.edge_w)
        m = max(len(w) for w in filas)
        I = np.zeros((len(filas), m), np.int64); W = np.zeros((len(filas), m), np.float64)
        for i, ws in enumerate(filas):
            for j, (u, w) in enumerate(ws):
                I[i, j] = u; W[i, j] = w
        self._I, self._W = I, W[..., None]

    def posiciones(self, x):
        if not hasattr(self, "_I"):
            self._matriz()
        x = np.asarray(x, np.float64)
        return (x[self._I] * self._W).sum(axis=1)

    def caras(self, fon=None):
        if fon is None:
            return self.F4
        return self.F4[np.asarray(fon, bool)[self.padre]]
