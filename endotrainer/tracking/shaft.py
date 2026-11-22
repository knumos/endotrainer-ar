"""Eje del instrumento real en la imagen (v1.3.22, SOLO VISUAL).

Sesion real 1.3.21 (9 nov 2026): los vastagos grises virtuales apuntaban siempre a trocares virtuales fijos
(virtual_scope.trocars_tools) y no a la pinza real (la derecha entra por el borde derecho; la virtual iba hacia abajo).
Aqui se estima por donde ENTRA en la imagen el vastago real: desde el pixel de la punta (centroide de la cinta) se
prueban rayos en todas las direcciones hasta el borde del frame y se puntua cada uno como "linea" (el centro del rayo
es mas oscuro, o mas claro, que sus DOS lados a la vez; un borde de la hoja o una sombra en escalon no puntua).
El mejor rayo da el pixel de entrada en el borde. Si la puntuacion es baja o ambigua se devuelve no fiable y la app
usa los trocares fijos como hasta 1.3.21. No toca la punta, las mordazas, los agarres ni la fisica.
Valores APROXIMADOS (medidos en frames sinteticos; revisar con la camara real)."""
import math
import numpy as np
import cv2

DEFAULT_SHAFT = {
    "enabled": True,          # tracking.shaft.enabled en config.yaml
    "polarity": "auto",       # dark (vastago negro) | bright (metalico) | auto (el que puntue mas)
    "work_px": 640,           # ancho de la imagen de trabajo (se reduce por rendimiento)
    "angle_step_deg": 3.0,
    "skip_frac": 0.04,        # se ignora el primer tramo (mordazas + cinta): fraccion de la altura
    "side_frac": 0.03,        # separacion centro-lado (fraccion de la altura); se prueban 1x y 2x
    "contrast": 12.0,         # niveles de gris (0-255) que el centro debe diferir de AMBOS lados
    "min_score": 0.55,        # fraccion minima de muestras del rayo que son "linea"
    "min_margin": 0.08,       # ventaja minima sobre el mejor rayo a > 25 grados (si no: ambiguo)
    "min_len_frac": 0.12,     # longitud minima del rayo hasta el borde (fraccion de la altura)
    "smoothing": 0.6,         # EMA del pixel de entrada entre frames
    "hold_frames": 10,        # frames que se conserva la ultima entrada fiable antes de volver al trocar fijo
}


def shaft_cfg(local=None):
    return {**DEFAULT_SHAFT, **(local or {})}


def _ray_len(p, u, w, h):
    """Distancia desde p (dentro del frame) hasta el borde en la direccion u."""
    ts = []
    for c, d, lim in ((p[0], u[0], w - 1), (p[1], u[1], h - 1)):
        if d > 1e-9:
            ts.append((lim - c) / d)
        elif d < -1e-9:
            ts.append(-c / d)
    return max(0.0, min(ts)) if ts else 0.0


def _ray_lens(tx, ty, u, w, h):
    """1.3.43 (de la 1.3.42 de Oswaldo): _ray_len vectorizado para todas las direcciones u (N, 2); mismo resultado."""
    ux, uy = u[:, 0], u[:, 1]
    inf = np.full(len(u), 1e9, np.float64)
    tx_hi = np.where(ux > 1e-9, (w - 1 - tx) / np.where(ux > 1e-9, ux, 1.0), inf)
    tx_lo = np.where(ux < -1e-9, -tx / np.where(ux < -1e-9, ux, -1.0), inf)
    ty_hi = np.where(uy > 1e-9, (h - 1 - ty) / np.where(uy > 1e-9, uy, 1.0), inf)
    ty_lo = np.where(uy < -1e-9, -ty / np.where(uy < -1e-9, uy, -1.0), inf)
    L = np.minimum(np.minimum(tx_hi, tx_lo), np.minimum(ty_hi, ty_lo))
    return np.where(L < 1e8, np.maximum(0.0, L), 0.0)


def _sample(img, xs, ys):
    h, w = img.shape[:2]
    xi = np.clip(np.rint(xs).astype(np.int32), 0, w - 1); yi = np.clip(np.rint(ys).astype(np.int32), 0, h - 1)
    return img[yi, xi].astype(np.float32)


def _score_angles(gray, tx, ty, angs, skip, o1, c, pols, step=1.5):
    """Puntuacion de "linea" de cada rayo (vectorizado: angulos x muestras). -> ({polaridad: (n,)}, longitudes (n,))."""
    h, w = gray.shape
    u = np.stack([np.cos(angs), np.sin(angs)], 1); n = np.stack([-u[:, 1], u[:, 0]], 1)
    L = _ray_lens(tx, ty, u, w, h)
    r = np.arange(skip, max(skip + step, float(L.max()) if len(L) else skip + step), step)
    valid = (r[None, :] < L[:, None]) & ((L - skip) >= c["min_len_frac"] * h)[:, None]
    xs = tx + r[None, :] * u[:, :1]; ys = ty + r[None, :] * u[:, 1:2]
    cen = _sample(gray, xs, ys)
    sides = []
    for k in (1.0, 2.0):
        dx, dy = n[:, :1] * o1 * k, n[:, 1:2] * o1 * k
        sides.append((_sample(gray, xs + dx, ys + dy), _sample(gray, xs - dx, ys - dy)))
    cnt = np.maximum(valid.sum(1), 1); out = {}
    for p in pols:
        hit = np.zeros(cen.shape, bool)
        for a_, b_ in sides:
            hit |= (cen < np.minimum(a_, b_) - c["contrast"]) if p == "dark" else (cen > np.maximum(a_, b_) + c["contrast"])
        out[p] = np.where(valid.any(1), (hit & valid).sum(1) / cnt, 0.0)
    return out, L


def estimate_entry(frame_bgr, tip_px, cfg=None, gray=None):
    """{"entry_px": (x, y) en el borde (coordenadas del frame), "angle_deg", "score", "margin", "polarity",
    "reliable": bool, "reason"} o None si no hay punta. gray: imagen de trabajo ya calculada (ver work_gray)."""
    c = shaft_cfg(cfg)
    if tip_px is None:
        return None
    H, W = frame_bgr.shape[:2]
    if gray is None:
        gray = work_gray(frame_bgr, c)
    s = gray.shape[1] / float(W); h, w = gray.shape
    tx, ty = float(tip_px[0]) * s, float(tip_px[1]) * s
    if not (0 <= tx < w and 0 <= ty < h):
        return {"entry_px": None, "angle_deg": None, "score": 0.0, "margin": 0.0, "polarity": None, "reliable": False, "reason": "punta fuera"}
    skip = c["skip_frac"] * h; o1 = max(2.0, c["side_frac"] * h)
    pol = c["polarity"]; pols = ("dark", "bright") if pol == "auto" else (pol,)
    coarse = np.radians(np.arange(0.0, 360.0, float(c["angle_step_deg"])))
    sc, L = _score_angles(gray, tx, ty, coarse, skip, o1, c, pols)
    best_p, best_i = max(((p, int(np.argmax(sc[p]))) for p in pols), key=lambda t: sc[t[0]][t[1]])
    a0 = coarse[best_i]; score_c = sc[best_p]
    # ambiguedad: mejor rayo de la misma polaridad a mas de 25 grados
    dif = np.abs((np.degrees(coarse - a0) + 180) % 360 - 180)
    far = score_c[dif > 25]
    # refinado fino alrededor del mejor (el error angular se multiplica por la distancia al borde)
    st = math.radians(float(c["angle_step_deg"]))
    fine = a0 + np.linspace(-st, st, 13)
    scf, Lf = _score_angles(gray, tx, ty, fine, skip, o1, c, (best_p,))
    f = scf[best_p]; top = np.flatnonzero(f >= f.max() - 1e-6)
    j = int(top[len(top) // 2])                          # centro de la meseta de maxima puntuacion
    a, Lb, score = float(fine[j]), float(Lf[j]), float(f[j]); p = best_p
    margin = score - (float(far.max()) if len(far) else 0.0)
    u = (math.cos(a), math.sin(a))
    entry = ((tx + Lb * u[0]) / s, (ty + Lb * u[1]) / s)
    entry = (float(np.clip(entry[0], 0, W - 1)), float(np.clip(entry[1], 0, H - 1)))
    reason = None
    if score < c["min_score"]:
        reason = f"linea débil ({score:.2f} < {c['min_score']:.2f})"
    elif margin < c["min_margin"]:
        reason = f"ambiguo (margen {margin:.2f})"
    return {"entry_px": entry, "angle_deg": round(math.degrees(a), 1), "score": round(score, 3), "margin": round(margin, 3),
            "polarity": p, "reliable": reason is None, "reason": reason}


def work_gray(frame_bgr, cfg=None):
    c = shaft_cfg(cfg)
    H, W = frame_bgr.shape[:2]; ww = int(min(W, c["work_px"])); hh = max(1, int(round(H * ww / float(W))))
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    if ww != W:
        g = cv2.resize(g, (ww, hh), interpolation=cv2.INTER_AREA)
    return cv2.blur(g, (3, 3))


def edge_name(px, w, h, tol=3.0):
    """Borde de la imagen en el que cae px (texto del HUD)."""
    if px is None:
        return "-"
    x, y = px; d = {"izq.": x, "der.": (w - 1) - x, "sup.": y, "inf.": (h - 1) - y}
    return min(d, key=d.get)


class ShaftEstimator:
    """Por mano: entrada suavizada (EMA), retencion breve y estadisticas para el informe."""

    def __init__(self, cfg=None):
        self.c = shaft_cfg(cfg)
        self.entry = {}; self.lost = {}; self.last = {}
        self.frames = {}; self.reliable_frames = {}; self.used_frames = {}

    def update(self, frame_bgr, tips_px):
        """tips_px {mano: (x, y) | None} -> {mano: entrada (x, y) usable o None (= trocar fijo)}."""
        out = {}
        if not self.c.get("enabled", True):
            return {k: None for k in tips_px}
        gray = work_gray(frame_bgr, self.c)
        for hand, tip in tips_px.items():
            if tip is None:
                continue
            est = estimate_entry(frame_bgr, tip, self.c, gray)
            self.last[hand] = est
            self.frames[hand] = self.frames.get(hand, 0) + 1
            if est is not None and est["reliable"]:
                self.reliable_frames[hand] = self.reliable_frames.get(hand, 0) + 1
                prev = self.entry.get(hand); e = np.asarray(est["entry_px"], float)
                if prev is not None and self.lost.get(hand, 0) <= self.c["hold_frames"] and np.linalg.norm(e - prev) < 0.25 * frame_bgr.shape[0]:
                    k = float(self.c["smoothing"]); e = k * prev + (1 - k) * e
                self.entry[hand] = e; self.lost[hand] = 0
            else:
                self.lost[hand] = self.lost.get(hand, 0) + 1
                if self.lost[hand] > self.c["hold_frames"]:
                    self.entry.pop(hand, None)
            e = self.entry.get(hand)
            out[hand] = None if e is None else (float(e[0]), float(e[1]))
            if out[hand] is not None:
                self.used_frames[hand] = self.used_frames.get(hand, 0) + 1
        return out

    def report(self):
        out = {"activado": bool(self.c.get("enabled", True)), "polaridad": self.c["polarity"], "por_mano": {}}
        for hand, n in self.frames.items():
            last = self.last.get(hand) or {}
            out["por_mano"][hand] = {"frames": n, "fiable_pct": round(100.0 * self.reliable_frames.get(hand, 0) / max(1, n), 1),
                                     "usado_pct": round(100.0 * self.used_frames.get(hand, 0) / max(1, n), 1),
                                     "ultimo_score": last.get("score"), "ultimo_motivo": last.get("reason")}
        return out
