"""Modelo anatomico compartido: estructuras en coordenadas normalizadas, dibujo y distancia con la MISMA Transform.
Contenido clinico APROXIMADO / esquematico: pendiente de revision por el usuario."""
from dataclasses import dataclass, field
from typing import List, Tuple
import cv2
import numpy as np
from .geometry import dist_point_polyline

KIND_COLOR = {"arteria": "arteria", "vena": "vena", "nervio": "nervio", "ureter": "ureter", "bronquio": "bronquio", "ligamento": "ligamento", "nogo": "nogo",
              "ganglio": "objetivo", "margen": "objetivo", "zona": "peligro", "via": "trayectoria"}


@dataclass
class Structure:
    name: str
    kind: str                       # arteria | vena | nervio | ureter | bronquio | ganglio | margen | zona | via
    pts: List[Tuple[float, float]]  # normalizadas
    width: float = 0.05             # grosor (lineas) o radio (ganglio), en unidades normalizadas
    critical: bool = False          # no-go: halo rojo + alertas
    target: bool = False
    closed: bool = False
    label_t: float = 0.5            # posicion de la etiqueta a lo largo de la linea (0-1)
    label_off: Tuple[float, float] = (0.06, 0.0)
    color: str = None

    @property
    def col(self):
        return self.color or KIND_COLOR.get(self.kind, "objetivo")

    def px(self, T):
        return T.to_px_many(self.pts)

    def distance_px(self, p, T):
        """Distancia (px) desde p hasta el BORDE de la estructura (0 = dentro o tocando)."""
        P = self.px(T)
        if self.kind == "ganglio":
            return max(0.0, float(np.hypot(*(np.asarray(p) - P[0]))) - self.width * T.u)
        if self.kind == "zona":
            d = cv2.pointPolygonTest(P.astype(np.float32), (float(p[0]), float(p[1])), True)
            return max(0.0, -d)
        return max(0.0, dist_point_polyline(p, P, self.closed) - self.width * T.u / 2)

    def label_point(self, T):
        a = np.asarray(self.pts, float)
        if len(a) == 1:
            x, y = a[0]
        else:
            seg = np.hypot(*np.diff(a, axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)])
            t = self.label_t * cum[-1]; i = min(np.searchsorted(cum, t, "right") - 1, len(seg) - 1)
            f = (t - cum[i]) / (seg[i] or 1); x, y = a[i] + f * (a[i + 1] - a[i])
        return T.to_px(x + self.label_off[0], y + self.label_off[1])


def draw_structure(cv, st, level=0, show_label=True, emphasize=False, outline=True):
    """level: 0 normal, 1 aviso (amarillo), 2 critico (rojo)."""
    T = cv.T
    P = st.px(T).round().astype(np.int32)
    wpx = max(2, int(st.width * T.u))
    if st.kind == "ganglio":
        if st.critical:
            cv.struct_circle(tuple(P[0]), int(wpx * 1.6), "peligro")
        cv.struct_circle(tuple(P[0]), wpx, st.col)
        if outline:
            cv.circle_px(tuple(P[0]), wpx, "siguiente" if emphasize else "objetivo", 2)
    elif st.kind == "zona":
        cv.fill_poly(P, st.col)
        cv.polyline(P, st.col, 2, closed=True)
    elif st.kind in ("margen", "via"):
        cv.polyline(P, "siguiente" if emphasize else st.col, max(2, wpx / max(T.s, 1e-6)), closed=st.closed)
    else:
        if st.critical:
            cv.struct_line(P, int(wpx * 1.7), "peligro", st.closed)   # halo no-go
        cv.struct_line(P, wpx, st.col, st.closed)
    if level:
        col = "peligro" if level == 2 else "objetivo"
        if st.kind == "ganglio":
            cv.circle_px(tuple(P[0]), int(wpx * 1.8), col, 4)
        else:   # contorno de la banda de seguridad alrededor de la estructura (no tapa la estructura)
            m = np.zeros((T.h, T.w), np.uint8)
            if st.kind == "zona":
                cv2.fillPoly(m, [P], 255); m = cv2.dilate(m, np.ones((9, 9), np.uint8))
            else:
                cv2.polylines(m, [P], st.closed, 255, int(wpx * 2.0) + 8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                cv.polyline(c.reshape(-1, 2), col, 4 if level == 2 else 2, closed=True)
    if show_label:
        lx, ly = st.label_point(T)
        cv.text(st.name, (lx, ly), "peligro" if (st.critical and level == 2) else "texto", 14, True, "lm")
