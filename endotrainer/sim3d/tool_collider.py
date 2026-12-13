"""1.3.51 (Bloque A): ToolCollider unico por pinza + distancias geometricas puras (NumPy, sin Taichi).

Cada pinza (mano) se representa con UNA capsula conica truncada aproximada por dos radios:
    p_tip   punta (m)            r_tip    radio en la punta (mordaza, ~2.5 mm para 5 mm)
    p_shaft punto del vastago    r_shaft  radio del vastago
    jaw     ABIERTA | CERRADA | None
    axis    unitario punta -> vastago (hacia el trocar)
    hand    "izquierda" | "derecha"
    role    rol de instrumento elegido en el selector rapido (grasper, maryland, tijera, bipolar, monopolar, engrapadora,
            succion); NO cambia la pinza fisica, solo la semantica.

Utilidades: punto-segmento y segmento-segmento (Ericson, Real-Time Collision Detection 5.1.9, forma cerrada y
estable con segmentos degenerados). Base comun para colision pinza-pinza, pinza-vaso, pinza-esponja y, en los
Bloques B/C, hilo y anillos. Todo en metros."""
from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12
R_TIP_DEFECTO = 0.0025          # pinza de 5 mm
R_SHAFT_DEFECTO = 0.0025
LARGO_DEFECTO = 0.06            # tramo de vastago que cuenta para colision (6 cm desde la punta)


def point_segment(p, a, b):
    """-> (distancia, t en [0,1], punto mas cercano) de p al segmento a-b."""
    p = np.asarray(p, float); a = np.asarray(a, float); b = np.asarray(b, float)
    ab = b - a; L2 = float(ab @ ab)
    t = 0.0 if L2 < EPS else float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
    c = a + t * ab
    return float(np.linalg.norm(p - c)), t, c


def point_segment_dist(p, a, b):
    return point_segment(p, a, b)[0]


def points_segment_dist(P, a, b):
    """Vectorizado: (N,3) puntos -> (N,) distancias al segmento a-b."""
    P = np.asarray(P, float).reshape(-1, 3); a = np.asarray(a, float); b = np.asarray(b, float)
    ab = b - a; L2 = float(ab @ ab)
    t = np.zeros(len(P)) if L2 < EPS else np.clip((P - a) @ ab / L2, 0.0, 1.0)
    return np.linalg.norm(P - (a[None] + t[:, None] * ab[None]), axis=1)


def segment_segment(p1, q1, p2, q2):
    """Segmentos p1-q1 y p2-q2 -> (distancia, s, t, c1, c2) con c1 = p1 + s (q1-p1), c2 = p2 + t (q2-p2)."""
    p1, q1, p2, q2 = (np.asarray(v, float) for v in (p1, q1, p2, q2))
    d1 = q1 - p1; d2 = q2 - p2; r = p1 - p2
    a = float(d1 @ d1); e = float(d2 @ d2); f = float(d2 @ r)
    if a <= EPS and e <= EPS:
        s = t = 0.0
    elif a <= EPS:
        s = 0.0; t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= EPS:
            t = 0.0; s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(d1 @ d2); den = a * e - b * b
            s = float(np.clip((b * f - c * e) / den, 0.0, 1.0)) if den > EPS else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0; s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0; s = float(np.clip((b - c) / a, 0.0, 1.0))
    c1 = p1 + s * d1; c2 = p2 + t * d2
    return float(np.linalg.norm(c1 - c2)), s, float(t), c1, c2


def segment_segment_dist(p1, q1, p2, q2):
    return segment_segment(p1, q1, p2, q2)[0]


@dataclass
class ToolCollider:
    p_tip: np.ndarray
    p_shaft: np.ndarray
    r_tip: float = R_TIP_DEFECTO
    r_shaft: float = R_SHAFT_DEFECTO
    jaw: object = None
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    hand: str = ""
    role: str = "grasper"

    @classmethod
    def from_tool(cls, hand, tool, axis=None, role=None, r_tip=R_TIP_DEFECTO, r_shaft=R_SHAFT_DEFECTO, length=LARGO_DEFECTO):
        """tool = {"pos", "jaw", "role"?, "axis"?} (dict de pinza de Sim3D) -> ToolCollider (None sin punta)."""
        if not tool or tool.get("pos") is None:
            return None
        p = np.asarray(tool["pos"], float)
        ax = axis if axis is not None else tool.get("axis")
        ax = np.array([0.0, 0.0, 1.0]) if ax is None else np.asarray(ax, float)
        n = float(np.linalg.norm(ax)); ax = ax / n if n > EPS else np.array([0.0, 0.0, 1.0])
        return cls(p.copy(), p + ax * float(length), float(r_tip), float(r_shaft), tool.get("jaw"), ax, hand,
                   role or tool.get("role") or "grasper")

    # radio interpolado a lo largo de la capsula (t=0 punta, t=1 vastago)
    def radius_at(self, t):
        return float(self.r_tip + (self.r_shaft - self.r_tip) * float(np.clip(t, 0.0, 1.0)))

    def dist_point(self, p):
        """Distancia (superficie de la capsula -> punto); < 0 = punto dentro."""
        d, t, _ = point_segment(p, self.p_tip, self.p_shaft)
        return d - self.radius_at(t)

    def dist_segment(self, a, b, r=0.0):
        """Distancia de superficie a superficie con una capsula a-b de radio r (vaso, hilo, borde de anillo)."""
        d, s, _, _, _ = segment_segment(self.p_tip, self.p_shaft, a, b)
        return d - self.radius_at(s) - float(r)

    def dist_tool(self, other):
        """Distancia de superficie entre dos pinzas (< 0 = se interpenetran)."""
        d, s, t, _, _ = segment_segment(self.p_tip, self.p_shaft, other.p_tip, other.p_shaft)
        return d - self.radius_at(s) - other.radius_at(t)

    def tip_dist(self, other):
        """Distancia punta-punta (centro a centro) para la histeresis de colision de metricas_uniformes."""
        return float(np.linalg.norm(self.p_tip - other.p_tip))

    def closed(self):
        return self.jaw == "CERRADA"


def colliders_from_tools(tools, roles=None, axes=None):
    """{mano: tool} -> {mano: ToolCollider} (omite manos sin punta)."""
    out = {}
    for h, tl in (tools or {}).items():
        c = ToolCollider.from_tool(h, tl, axis=(axes or {}).get(h), role=(roles or {}).get(h))
        if c is not None:
            out[h] = c
    return out
