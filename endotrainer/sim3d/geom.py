"""Geometria comun de los motores 3D (sin dependencias del resto del paquete).

ray_triangles: Moller-Trumbore vectorizado. Antes vivia en bowel.py (anastomosis); desde 1.3.34 (perf 1.3) tambien
lo usa Tissue3D.surface_point. bowel.py lo reexporta con el mismo nombre (mismo objeto funcion)."""
import numpy as np


def ray_triangles(o, d, A, B, C):
    """Moller-Trumbore vectorizado: (t, indice) del primer impacto o (None, None)."""
    e1, e2 = B - A, C - A; pv = np.cross(d, e2); det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-14; inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    tv = o - A; u = (tv * pv).sum(1) * inv; qv = np.cross(tv, e1); v = (qv * d).sum(1) * inv
    t = (e2 * qv).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    if not hit.any():
        return None, None
    k = np.nonzero(hit)[0][np.argmin(t[hit])]
    return float(t[k]), int(k)
