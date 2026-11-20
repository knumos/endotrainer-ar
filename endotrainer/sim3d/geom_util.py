"""Utilidades geometricas pequenas compartidas por el render y el AO (1.3.37)."""
import numpy as np


def side_vector(axis, up=(0.0, 0.0, 1.0)):
    """Vector unitario perpendicular a `axis` (el eje de la pinza), el lado donde se abren las mordazas.
    cross(axis, up) cuando no es degenerado; si el eje es (casi) paralelo a `up` el producto vale 0 y las dos
    mordazas colapsaban sobre el eje: se usa un perpendicular de respaldo (X, o Y si el eje fuera paralelo a X)."""
    axis = np.asarray(axis, float)
    s = np.cross(axis, up); n = float(np.linalg.norm(s))
    if n > 1e-6:
        return s / n
    for alt in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        s = np.cross(axis, alt); n = float(np.linalg.norm(s))
        if n > 1e-6:
            return s / n
    return np.array([1.0, 0.0, 0.0])
