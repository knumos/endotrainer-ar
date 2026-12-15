"""1.3.51 (Bloque A): cola unificada de efectos visuales cortos ('fx_events'), sustituto visual de la haptica.

Cada evento vive TTL = 0,15-0,35 s (acotado) y se dibuja como anillo/halo/particulas ligeras. La cola es pura
(NumPy + OpenCV opcional para dibujar): el render GL puede leer points() como GL_POINTS (pos, rgba, tamano) y la
capa 2D (drills / HUD) usa draw(img, proj, now). Los Bloques B (aguja/hilo) y C (anillos) empujan sus eventos aqui.

Tipos (kind):
    grasp_ok      pinzado correcto: anillo cian-azul que se expande de 4 a 8 mm
    needle_ok     aguja-superficie con angulo optimo respecto a la normal: anillo verde
    needle_bad    angulo suboptimo: anillo amarillo
    collision     choque pinza-pinza: halo rojo
    force         fuerza/tension excesiva: halo rojo
    mono          monopolar/hook: chispas + humo
    bipolar       bipolar/LigaSure: arco azul
    bleed         chorro pulsatil de sangrado arterial
    coag          coagulacion (destello blanco-amarillo)
    knot_ok       1.3.52: nudo/seminudo cerrado con buena tension (destello verde sobre el nudo)
    agarre        1.3.69 (grasp.marcador): anillo PERSISTENTE sobre el tejido en el punto de agarre; el color lo pone interaccion.marcador"""
import math

import numpy as np

TTL_MIN, TTL_MAX = 0.15, 0.35
MAX_EVENTS = 64

# rgba 0-1 y (r0_mm, r1_mm, ttl_s) por tipo
STYLE = {
    "grasp_ok":   ((0.10, 0.80, 1.00, 0.95), 4.0, 8.0, 0.30),
    "needle_ok":  ((0.20, 0.95, 0.30, 0.95), 3.0, 6.0, 0.25),
    "needle_bad": ((1.00, 0.85, 0.10, 0.95), 3.0, 6.0, 0.25),
    "collision":  ((1.00, 0.15, 0.10, 0.90), 5.0, 9.0, 0.25),
    "force":      ((1.00, 0.20, 0.10, 0.85), 6.0, 10.0, 0.30),
    "mono":       ((1.00, 0.90, 0.55, 0.95), 1.0, 5.0, 0.20),
    "bipolar":    ((0.35, 0.55, 1.00, 0.95), 2.0, 4.0, 0.20),
    "bleed":      ((0.70, 0.02, 0.02, 0.95), 1.5, 7.0, 0.35),
    "coag":       ((1.00, 0.95, 0.75, 0.95), 2.0, 6.0, 0.20),
    "knot_ok":    ((0.25, 1.00, 0.35, 1.00), 3.0, 11.0, 0.35),
    "agarre":     ((0.10, 0.80, 1.00, 0.95), 3.5, 3.5, 0.25),
}
ANGULO_OPTIMO_DEG = 20.0        # aguja vs normal: <= 20 deg = verde; mas = amarillo


def clamp_ttl(ttl):
    return float(min(TTL_MAX, max(TTL_MIN, float(ttl))))


class FxEvent:
    __slots__ = ("kind", "pos", "t0", "ttl", "rgba", "r0", "r1", "seed", "hand")

    def __init__(self, kind, pos, t0, ttl=None, rgba=None, r0_mm=None, r1_mm=None, hand=""):
        st = STYLE.get(kind, STYLE["collision"])
        self.kind = kind; self.pos = np.asarray(pos, float).reshape(3).copy(); self.t0 = float(t0)
        self.ttl = clamp_ttl(st[3] if ttl is None else ttl)
        self.rgba = tuple(rgba or st[0])
        self.r0 = float(st[1] if r0_mm is None else r0_mm) / 1000.0
        self.r1 = float(st[2] if r1_mm is None else r1_mm) / 1000.0
        self.seed = (hash((kind, round(self.t0, 4))) & 0xFFFF); self.hand = hand

    def age(self, now):
        return (float(now) - self.t0) / self.ttl

    def alive(self, now):
        return 0.0 <= self.age(now) < 1.0

    def radius(self, now):
        a = float(np.clip(self.age(now), 0.0, 1.0))
        return self.r0 + (self.r1 - self.r0) * (1.0 - (1.0 - a) ** 2)     # ease-out

    def alpha(self, now):
        return float(self.rgba[3]) * max(0.0, 1.0 - float(np.clip(self.age(now), 0.0, 1.0)))


class FxQueue:
    """Cola con TTL. push() limita la frecuencia por (tipo, mano) para no saturar (min_gap_s)."""

    def __init__(self, max_events=MAX_EVENTS, min_gap_s=0.08):
        self.events = []; self.max_events = int(max_events); self.min_gap_s = float(min_gap_s)
        self._last = {}; self.counts = {}
        self.version = 0

    def push(self, kind, pos, now, hand="", force=False, **kw):
        if pos is None:
            return None
        k = (kind, hand)
        if not force and now - self._last.get(k, -1e9) < self.min_gap_s:
            return None
        self._last[k] = float(now)
        ev = FxEvent(kind, pos, now, hand=hand, **kw)
        self.events.append(ev); self.counts[kind] = self.counts.get(kind, 0) + 1
        if len(self.events) > self.max_events:
            del self.events[:len(self.events) - self.max_events]
        self.version += 1
        return ev

    # azucar por tipo
    def grasp_ok(self, pos, now, hand=""):
        return self.push("grasp_ok", pos, now, hand)

    def needle(self, pos, now, angle_deg, hand=""):
        return self.push("needle_ok" if abs(float(angle_deg)) <= ANGULO_OPTIMO_DEG else "needle_bad", pos, now, hand)

    def knot(self, pos, now, hand=""):
        """1.3.52: destello verde sobre el nudo (siempre se emite: un nudo es un evento unico)."""
        return self.push("knot_ok", pos, now, hand, force=True)

    def collision(self, pos, now, hand=""):
        return self.push("collision", pos, now, hand)

    def force(self, pos, now, hand=""):
        return self.push("force", pos, now, hand)

    def energy(self, kind, pos, now, hand=""):
        """kind: mono | bipolar | coag."""
        return self.push(kind, pos, now, hand)

    def bleed(self, pos, now, hand=""):
        return self.push("bleed", pos, now, hand, force=False)

    def pump(self, now):
        """Quita los caducados; devuelve cuantos quedan."""
        n0 = len(self.events)
        self.events = [e for e in self.events if e.age(now) < 1.0]
        if len(self.events) != n0:
            self.version += 1
        return len(self.events)

    def active(self, now):
        return [e for e in self.events if e.alive(now)]

    def clear(self):
        self.events.clear(); self._last.clear(); self.version += 1

    def draw_key(self, now, fps_q=30):
        """Clave para cachear capas: cambia a ~fps_q Hz mientras haya efectos vivos; None si no hay ninguno."""
        act = self.active(now)
        return None if not act else (self.version, int(float(now) * fps_q))

    # --- datos para GL_POINTS: anillos muestreados + particulas
    def points(self, now, ring_n=20):
        """-> (pos (N,3) float32, rgba (N,4) float32, size_m (N,) float32) de todos los eventos vivos."""
        P, C, S = [], [], []
        for e in self.active(now):
            r = e.radius(now); a = e.alpha(now); col = (*e.rgba[:3], a)
            if e.kind in ("mono", "bleed", "coag"):
                rng = np.random.default_rng(e.seed + int(now * 60))
                n = 10 if e.kind != "bleed" else 14
                d = rng.normal(size=(n, 3)); d[:, 2] = np.abs(d[:, 2]) + (1.5 if e.kind == "bleed" else 0.5)
                d /= np.linalg.norm(d, axis=1, keepdims=True)
                if e.kind == "bleed":       # chorro pulsatil: el alcance late a ~1.2 Hz
                    r = r * (0.6 + 0.4 * abs(math.sin(math.pi * 1.2 * (now - e.t0) * 2)))
                P.append(e.pos[None] + d * r * rng.uniform(0.3, 1.0, (n, 1)))
                C.append(np.tile(col, (n, 1))); S.append(np.full(n, 0.0008))
            else:
                ang = np.linspace(0, 2 * np.pi, ring_n, endpoint=False)
                ring = np.stack([np.cos(ang), np.sin(ang), np.zeros(ring_n)], 1) * r
                P.append(e.pos[None] + ring); C.append(np.tile(col, (ring_n, 1)))
                S.append(np.full(ring_n, 0.0006 if e.kind not in ("force", "agarre") else 0.0010))
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        return (np.concatenate(P).astype(np.float32), np.concatenate(C).astype(np.float32), np.concatenate(S).astype(np.float32))

    # --- dibujo 2D (capa del drill / salida OpenCV / capa RGBA de GLFW)
    def draw(self, img, proj, now, rgba=False):
        """proj: (N,3) mundo -> ((N,2) px, (N,) px/m) o (None, None). BGR o RGBA (premultiplicado no requerido)."""
        import cv2
        n_drawn = 0
        for e in self.active(now):
            a = e.alpha(now)
            if a <= 0.02:
                continue
            col = tuple(int(255 * c) for c in e.rgba[:3])
            # RGBA premultiplicado (capa GLFW): rgb * a, a; BGR (OpenCV): opaco
            col = (int(col[0] * a), int(col[1] * a), int(col[2] * a), int(255 * a)) if rgba else (col[2], col[1], col[0])
            r = e.radius(now)
            if e.kind in ("mono", "bleed", "coag"):
                P, _, _ = self.points_of(e, now)
                px, _ = proj(P)
                if px is None:
                    continue
                for q in np.round(px).astype(int):
                    cv2.circle(img, (int(q[0]), int(q[1])), 2, col, -1, cv2.LINE_AA)
            else:
                ang = np.linspace(0, 2 * np.pi, 28, endpoint=False)
                P = e.pos[None] + np.stack([np.cos(ang), np.sin(ang), np.zeros(28)], 1) * r
                px, ppm = proj(P)
                if px is None:
                    continue
                th = 3 if e.kind in ("force", "collision", "agarre") else 2
                cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, col, th, cv2.LINE_AA)
            n_drawn += 1
        return n_drawn

    def points_of(self, e, now):
        q = FxQueue(); q.events = [e]
        return q.points(now)
