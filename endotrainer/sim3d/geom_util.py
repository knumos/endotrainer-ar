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


def check_faces(F, n, who="vertex_normals"):
    """Sec H4 (1.3.37) y fallback CPU (1.3.38): F debe ser (m, 3) de enteros con 0 <= F < n. Devuelve F como ndarray.
    ValueError con el prefijo `who` si no (un indice fuera de rango leeria/escribiria fuera del campo de posiciones)."""
    F = np.asarray(F)
    if F.size and (F.ndim != 2 or F.shape[1] != 3):
        raise ValueError(f"{who}: F con forma {F.shape}, se espera (m, 3)")
    if F.size and not np.issubdtype(F.dtype, np.integer):
        raise ValueError(f"{who}: F de tipo {F.dtype}, se esperan indices enteros")
    if F.size and (int(F.min()) < 0 or int(F.max()) >= n):
        raise ValueError(f"{who}: indices de F fuera de [0, {n}) (min {int(F.min())}, max {int(F.max())})")
    return F
