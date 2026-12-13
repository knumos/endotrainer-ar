"""1.3.51 (Bloque A): mapa de tension en tiempo real (feedback visual sustituto de la haptica).

solver.stretch[t] (por tetraedro, 1 = reposo; lo escribe XPBDSolver y Tissue3D._check_tear lo guarda en
tissue.last_stretch) -> estiramiento por vertice (maximo de sus tets activos) -> rampa suave neutro -> ambar -> rojo
mezclada sobre el color base del vertice (vcol). Umbrales: sim3d_gpu.tear.warn_stretch (ambar pleno) y
tear.stretch (rojo pleno); por debajo de 'inicio' (punto medio entre 1 y warn) no se toca el color.
Puro NumPy: el render solo sube b_col cuando el mapa cambia (y una vez mas para volver al color base)."""
import numpy as np

AMBAR = np.array([1.00, 0.70, 0.10], np.float32)
ROJO = np.array([0.95, 0.08, 0.05], np.float32)
MEZCLA_MAX = 0.85               # nunca tapa del todo la textura del tejido


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def vertex_stretch(stretch, tets, n_verts, active=None):
    """(m,) estiramiento por tet + (m,4) indices -> (n,) maximo por vertice (tets inactivos = 1)."""
    st = np.asarray(stretch, np.float32).reshape(-1).copy()
    if active is not None:
        st[~np.asarray(active, bool)] = 1.0
    out = np.ones(int(n_verts), np.float32)
    T = np.asarray(tets, np.int64).reshape(-1, 4)
    np.maximum.at(out, T.ravel(), np.repeat(st, 4))
    return out


def ramp(vs, warn=1.6, limit=2.0, start=None):
    """Estiramiento -> (peso de mezcla (n,), color de tension (n,3)): neutro -> ambar (warn) -> rojo (limit)."""
    start = 0.5 * (1.0 + warn) if start is None else float(start)
    a = smoothstep(start, warn, vs)                 # 0 -> 1 hasta el ambar
    r = smoothstep(warn, limit, vs)                 # ambar -> rojo
    col = AMBAR[None] * (1 - r[:, None]) + ROJO[None] * r[:, None]
    return (MEZCLA_MAX * a).astype(np.float32), col.astype(np.float32)


def tension_vcol(base, vs, warn=1.6, limit=2.0, start=None):
    """Color base (n,3) + estiramiento por vertice (n,) -> colores (n,3) float32."""
    base = np.asarray(base, np.float32).reshape(-1, 3)
    w, col = ramp(np.asarray(vs, np.float32).reshape(-1), warn, limit, start)
    return (base * (1 - w[:, None]) + col * w[:, None]).astype(np.float32)


class TensionMap:
    """Estado del mapa para el render: decide si hay que subir colores (cambio visible) y cuales."""

    def __init__(self, base, tets, warn=1.6, limit=2.0, enabled=True, quant=0.02):
        self.base = np.asarray(base, np.float32).reshape(-1, 3)
        self.tets = np.asarray(tets, np.int64).reshape(-1, 4)
        self.warn, self.limit, self.enabled = float(warn), float(limit), bool(enabled)
        self.quant = float(quant); self._key = None; self.updates = 0
        self.start = 0.5 * (1.0 + self.warn)

    def colors(self, stretch, active=None):
        """-> (n,3) colores o None si no hay que subir nada (sin cambio visible)."""
        if not self.enabled or stretch is None:
            return None
        vs = vertex_stretch(stretch, self.tets, len(self.base), active)
        hot = vs > self.start
        key = None if not hot.any() else (int(hot.sum()), int(np.round(float(vs[hot].sum()) / self.quant)))
        if key == self._key:
            return None
        self._key = key; self.updates += 1
        if key is None:
            return self.base.copy()             # vuelve al color base una vez
        return tension_vcol(self.base, vs, self.warn, self.limit, self.start)
