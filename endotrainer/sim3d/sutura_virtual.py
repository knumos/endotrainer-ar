"""1.3.52 (Bloque B): motor de sutura y nudo virtual SIN hilo fisico (aguja curva rigida + hilo XPBD 1D).

Inspirado en LAP Mentor Vaginal Cuff Suturing, LapSim Jejunojejunal Suturing y Da Vinci Knot Tying / Railroad Track,
adaptado a pinzas laparoscopicas RECTAS seguidas por camara (punta + mordaza ABIERTA/CERRADA, eje desde el trocar).

  CurvedNeedle   aguja curva rigida (1/2 circulo, radio 10-14 mm): pose (posicion del centro + orientacion R), tip_pos,
                 eye_pos. Una mano que CIERRA la mordaza cerca del cuerpo la agarra y la mueve/orienta solidariamente
                 con su eje (frame_from_axis + roll); si la otra mano cierra sobre ella se transfiere sin saltos (la pose
                 no cambia en el instante del cambio). reset() la devuelve a su soporte (Reset Needle).
  HiloVirtual    CurveXPBD (60-96 nodos) con el nodo 0 acoplado rigidamente al ojo de la aguja, auto-colision por rejilla
                 espacial 3D de celda 2,5 r_hilo (vecindad de 27 celdas, vectorizada), colision con las capsulas de
                 ambas pinzas (ToolCollider: el hilo se puede enrollar en el portaagujas) y cola amarilla (ultimo 15 %).
                 step() es una version vectorizada de CurveXPBD.step (mismas restricciones: distancia, flexion i/i+2 en
                 2 colores, anclajes w = 0, LRA, suelo) para que la logica del drill quede < 2 ms por frame.
  Herida         dos bordes paralelos con hueco (gap) por muestra; cada punto tensado aproxima los bordes (gaussiana).
  StitchTracker  objetivos amarillo -> verde: entrada (la punta cruza la superficie hacia abajo dentro del radio) con
                 anillo verde/amarillo segun el angulo con la normal (fx_events.needle), salida (cruza hacia arriba),
                 extraccion (aguja completa fuera) y tension (cuerda ojo-ancla / longitud en reposo >= umbral).
  KnotTracker    enrollamiento (winding) del lado de la aguja alrededor del eje del portaagujas CONTRARIO: >= 1 vuelta =
                 seminudo, >= 2 = nudo de cirujano; al tomar la cola amarilla con esa pinza y traccionar en direcciones
                 opuestas (>= 120 grados, 'en escuadra') por encima del umbral -> destello verde (fx 'knot_ok'), lanzada
                 registrada y cierre bloqueado. Si falta tension u oposicion: micro-guia 'Aprieta mas el nudo' /
                 'Tensa en escuadra'.
  Guias          flechas verdes curvas de pronacion/supinacion alrededor del vastago del portaagujas cuando el plano de
                 la aguja se aparta del plano optimo de ataque, y micro-guia textual por paso (ocultable con Hide UI).
Todo NumPy (OpenCV solo para dibujar). Unidades: metros, segundos. dt fijo = 1/60. Valores APROXIMADOS."""
import math
import unicodedata

import numpy as np

from .curve_xpbd import CELDA_HASH_K, DT, CurveXPBD, straight_curve

OPEN, CLOSED = "ABIERTA", "CERRADA"
HANDS = ("izquierda", "derecha")
NODOS_HILO_MIN, NODOS_HILO_MAX = 60, 96
COLA_FRAC = 0.15
R_AGUJA_MIN, R_AGUJA_MAX = 0.010, 0.014
R_HILO = 0.0002
AGARRE_AGUJA_M = 0.004          # mordaza cerrada a <= 4 mm del cuerpo de la aguja -> agarre
AGARRE_COLA_M = 0.004           # ... a <= 4 mm de un nodo de la cola -> toma la cola
R_ENROLLE_EXTRA_M = 0.004       # nodos a <= r_pinza + 4 mm del eje cuentan para el enrollamiento
TENSION_OK = 0.80               # cuerda / longitud en reposo para 'hilo tenso'
TENSION_EXCESIVA = 1.12         # cuerda / reposo > 1,12: los extremos se separan mas que el hilo (tension excesiva)
TRACCION_ACTIVA = 0.55          # por encima de esto se considera que esta traccionando (para la micro-guia)
ANG_ESCUADRA_DEG = 120.0
GIRO_UMBRAL_DEG = 25.0
GIRO_PASO_DEG = 15.0
TROCAR_DEF = {"izquierda": (0.0, -0.06, 0.11), "derecha": (0.10, -0.06, 0.11)}   # = virtual_scope.trocars_tools
COL_HILO = (235, 130, 20)       # BGR: azul
COL_COLA = (0, 240, 255)        # BGR: amarillo brillante
COL_AGUJA = (215, 215, 225)
COL_FLECHA = (60, 230, 60)
COL_OBJ_ACTIVO = (0, 235, 255)
COL_OBJ_OK = (80, 220, 80)
COL_OBJ_PEND = (110, 110, 110)

GUIA = {"agarra": "Toma la aguja con el portaagujas (cierra la mordaza sobre el cuerpo)",
        "pasa": "Pasa la aguja por el punto amarillo",
        "sal": "Saca la punta por el punto amarillo del borde opuesto",
        "extrae": "Extrae la aguja",
        "tensa_punto": "Tensa el hilo para aproximar los bordes",
        "envuelve": "Envuelve el hilo alrededor de la pinza",
        "cola": "Toma la cola amarilla y tensa en escuadra",
        "aprieta": "Aprieta más el nudo",
        "escuadra": "Tensa en escuadra",
        "suelta": "¡Nudo completado! Suelta la cola",
        "fin": "¡Listo!"}


# ------------------------------------------------------------------------------------------------ utilidades
def _unit(v, fb=(0.0, 0.0, 1.0)):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.asarray(fb, float)


def _cross(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def rodrigues(axis, ang):
    k = _unit(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def frame_from_axis(axis, roll=0.0):
    """Marco ortonormal de la pinza: z = eje (punta -> trocar); x de referencia estable; roll = giro sobre el eje."""
    z = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = _unit(ref - (ref @ z) * z); y = _cross(z, x)
    R = np.stack([x, y, z], 1)
    return rodrigues(z, float(roll)) @ R if roll else R


def tool_axis(hand, tl):
    """Eje de la pinza (unitario, punta -> trocar): tl['axis'] si viene (app3d) o hacia el trocar por defecto."""
    ax = tl.get("axis") if tl else None
    if ax is not None:
        return _unit(ax)
    return _unit(np.asarray(TROCAR_DEF.get(hand, (0.05, -0.05, 0.12)), float) - np.asarray(tl["pos"], float))


def ascii_txt(s):
    """Texto para cv2.putText (sin acentos ni signos de apertura)."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return s


def winding(points, a, b, r_max, s_margin=None):
    """Enrollamiento con signo (vueltas) de la polilinea 'points' alrededor del eje a -> b: suma de los incrementos
    de angulo (envueltos a [-pi, pi]) entre nodos consecutivos que estan a <= r_max del eje y dentro de su tramo."""
    P = np.asarray(points, float).reshape(-1, 3)
    a = np.asarray(a, float); b = np.asarray(b, float)
    u = _unit(b - a); L = float(np.linalg.norm(b - a)); m = r_max if s_margin is None else s_margin
    rel = P - a; s = rel @ u; rad = rel - s[:, None] * u; rr = np.linalg.norm(rad, axis=1)
    near = (rr <= r_max) & (s >= -m) & (s <= L + m)
    if near.sum() < 2:
        return 0.0
    e1 = _unit(_cross(u, [1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else _cross(u, [0.0, 1.0, 0.0])); e2 = _cross(u, e1)
    ang = np.arctan2(rad @ e2, rad @ e1)
    d = np.diff(ang); d = (d + np.pi) % (2 * np.pi) - np.pi
    pair = near[:-1] & near[1:]
    return float(d[pair].sum() / (2 * np.pi))


# ------------------------------------------------------------------------------------------------ aguja
class CurvedNeedle:
    def __init__(self, center, R=None, radius=0.012, arc_deg=180.0, z_suelo=None, grasp_r=AGARRE_AGUJA_M, n_arc=17):
        self.radius = float(np.clip(radius, R_AGUJA_MIN, R_AGUJA_MAX))
        self.arc = math.radians(float(arc_deg)); self.n_arc = int(n_arc)
        self.home = (np.asarray(center, float).copy(), np.eye(3) if R is None else np.asarray(R, float).copy())
        self.z_suelo = z_suelo; self.grasp_r = float(grasp_r)
        th = np.linspace(0.0, self.arc, self.n_arc)
        self._local = np.stack([self.radius * np.cos(th), self.radius * np.sin(th), np.zeros_like(th)], 1)
        self.resets = 0; self.transferencias = 0; self.agarres = 0
        self.reset(count=False)

    def reset(self, count=True):
        """Reset Needle: vuelve al soporte inicial, suelta y lista para agarrar."""
        self.p = self.home[0].copy(); self.R = self.home[1].copy()
        self.holder = None; self._grip = None; self._jaw_prev = {}; self.version = getattr(self, "version", 0) + 1
        if count:
            self.resets += 1

    # --- geometria
    @property
    def pose(self):
        return self.p.copy(), self.R.copy()

    def points(self):
        return self.p[None] + self._local @ self.R.T

    @property
    def eye_pos(self):
        return self.p + self.R @ self._local[0]

    @property
    def tip_pos(self):
        return self.p + self.R @ self._local[-1]

    @property
    def tip_dir(self):
        """Direccion de avance de la punta (tangente del arco en la punta)."""
        return _unit(self.R @ np.array([-math.sin(self.arc), math.cos(self.arc), 0.0]))

    @property
    def normal(self):
        """Normal del plano de la aguja."""
        return self.R[:, 2].copy()

    def dist_to(self, q):
        P = self.points(); A = P[:-1]; B = P[1:]; q = np.asarray(q, float)
        ab = B - A; L2 = np.maximum((ab * ab).sum(1), 1e-18)
        t = np.clip(((q[None] - A) * ab).sum(1) / L2, 0.0, 1.0)
        return float(np.min(np.linalg.norm(q[None] - (A + t[:, None] * ab), axis=1)))

    def in_tissue(self, z0, tol=0.0005):
        return bool((self.points()[:, 2] < z0 - tol).any())

    # --- agarre / transferencia
    def _grip_from(self, hand, pos, F):
        self._grip = (F.T @ self.R, F.T @ (self.p - np.asarray(pos, float)))
        if self.holder is not None and self.holder != hand:
            self.transferencias += 1
        else:
            self.agarres += 1
        self.holder = hand; self.version += 1

    def _follow(self, pos, F):
        Rrel, prel = self._grip
        self.R = F @ Rrel; self.p = np.asarray(pos, float) + F @ prel

    def pose_for(self, pos, F):
        """Pose (p, R) que tendria la aguja si la pinza que la sujeta estuviera en pos con marco F (None si suelta)."""
        if self._grip is None:
            return None
        Rrel, prel = self._grip
        return np.asarray(pos, float) + F @ prel, F @ Rrel

    def tip_for(self, pos, F):
        pr = self.pose_for(pos, F)
        return None if pr is None else pr[0] + pr[1] @ self._local[-1]

    def rotate_in_holder(self, deg):
        """Prona/supina la aguja en el portaagujas (giro sobre el eje de la pinza; emula el roll de la muneca)."""
        if self._grip is None:
            return False
        Rz = rodrigues([0.0, 0.0, 1.0], math.radians(deg))
        self._grip = (Rz @ self._grip[0], Rz @ self._grip[1]); self.version += 1
        return True

    def update(self, tools, z0=None, frames=None):
        """tools {mano: {'pos', 'jaw', 'axis'?, 'roll'?}} -> eventos [('agarre', mano) | ('transferencia', de, a) |
        ('suelta', mano)]. Solo el FLANCO de cierre agarra (cerrar sobre la aguja); abrir la mordaza la suelta.
        frames: marcos de pinza ya calculados (opcional)."""
        ev = []; given = frames or {}; frames = {}
        for h in HANDS:
            tl = tools.get(h)
            if not tl or tl.get("pos") is None:
                self._jaw_prev[h] = None; continue
            frames[h] = given[h] if h in given else frame_from_axis(tool_axis(h, tl), float(tl.get("roll") or 0.0))
            jaw = tl.get("jaw"); closing = jaw == CLOSED and self._jaw_prev.get(h) != CLOSED
            if closing and h != self.holder and self.dist_to(tl["pos"]) <= self.grasp_r:
                old = self.holder
                self._grip_from(h, tl["pos"], frames[h])
                ev.append(("transferencia", old, h) if old else ("agarre", h))
            self._jaw_prev[h] = jaw
        if self.holder is not None:
            tl = tools.get(self.holder)
            if not tl or tl.get("pos") is None or tl.get("jaw") != CLOSED:
                ev.append(("suelta", self.holder)); self.holder = None; self._grip = None; self.version += 1
            else:
                self._follow(tl["pos"], frames[self.holder])
        zs = self.z_suelo if z0 is None else z0
        if self.holder is None and zs is not None and not self.in_tissue(zs):
            zmin = float(self.points()[:, 2].min())          # suelta: cae despacio hasta apoyarse en el tejido
            if zmin > zs + 1e-4:
                self.p[2] -= min(0.002, zmin - zs)
        return ev


# ------------------------------------------------------------------------------------------------ hilo
class HiloVirtual(CurveXPBD):
    """CurveXPBD con paso vectorizado, colision con capsulas de pinza, rejilla espacial vectorizada y cola amarilla."""

    def __init__(self, points, r_hilo=R_HILO, z_suelo=None, compliance_bend=2e-4, damping=0.08, gravity=(0.0, 0.0, -9.81),
                 masa_total=0.0004, cola_frac=COLA_FRAC):
        P = np.asarray(points, float).reshape(-1, 3)
        if not (NODOS_HILO_MIN <= len(P) <= NODOS_HILO_MAX):
            raise ValueError(f"el hilo necesita {NODOS_HILO_MIN}-{NODOS_HILO_MAX} nodos")
        super().__init__(P, r_hilo=r_hilo, masa_total=masa_total, substeps=8, compliance_bend=compliance_bend,
                         gravity=gravity, damping=damping, z_suelo=z_suelo, self_collision=True, iters=1, lra=True)
        b = np.arange(self.n - 2)
        self._b_col2 = [b[(b % 4) < 2], b[(b % 4) >= 2]]       # flexion i,i+2 en 2 colores (sin nodos compartidos)
        self.cola_i0 = int(round((1.0 - float(cola_frac)) * (self.n - 1)))
        self.colliders = []; self.skip_tool = {}               # mano -> nodos que no chocan con esa pinza
        self.contactos_pinza = 0
        self.held = {}                                         # mano -> nodo agarrado (cola)
        self.sticky = {}                                       # nodo -> (mano, posicion local en el marco de la pinza)

    # --- friccion hilo-pinza (enrollado): los nodos que tocan la pinza contraria se quedan 'pegados' a su vastago
    def capture(self, collider, F, hand, i_max, cap=0.0003, max_n=24, i_min=4):
        """Nodos libres (i_min <= i < i_max) en contacto con la capsula -> anclados a la pinza (friccion de capstan)."""
        if len(self.sticky) >= max_n:
            return 0
        x = self.x; a = collider.p_tip; ab = collider.p_shaft - a; L2 = float(ab @ ab)
        t = np.zeros(self.n) if L2 < 1e-18 else np.clip((x - a) @ ab / L2, 0.0, 1.0)
        d = np.linalg.norm(x - (a[None] + t[:, None] * ab[None]), axis=1)
        rad = collider.r_tip + (collider.r_shaft - collider.r_tip) * t + self.r + cap
        idx = np.nonzero((d < rad) & (self.w > 0))[0]
        k = 0
        for i in idx:
            if i_min <= i < i_max and len(self.sticky) < max_n:
                self.sticky[int(i)] = (hand, F.T @ (x[i] - a)); self.pin(int(i)); k += 1
        return k

    def update_sticky(self, tips, frames):
        """Mueve los nodos pegados con su pinza; si la pinza desaparece, se sueltan."""
        for i, (h, loc) in list(self.sticky.items()):
            if h in tips and h in frames:
                self.set_anchor(i, tips[h] + frames[h] @ loc)
            else:
                self.sticky.pop(i); self.unpin(i)

    def release_sticky(self):
        for i in list(self.sticky):
            self.unpin(i)
        self.sticky.clear()

    # --- cola amarilla
    def cola_mask(self):
        return np.arange(self.n) >= self.cola_i0

    def colores(self):
        """Color BGR por nodo: azul y los ultimos ~15 % en amarillo brillante."""
        c = np.tile(np.array(COL_HILO, np.uint8), (self.n, 1)); c[self.cola_mask()] = COL_COLA
        return c

    def arc_rest(self, i, j):
        i, j = sorted((int(i), int(j)))
        return float(self.arc[j] - self.arc[i])

    def chord_ratio(self, i, j):
        L = self.arc_rest(i, j)
        return 0.0 if L < 1e-6 else float(np.linalg.norm(self.x[int(i)] - self.x[int(j)]) / L)

    def stretch_between(self, i, j):
        i, j = sorted((int(i), int(j)))
        L = self.arc_rest(i, j)
        return 1.0 if L < 1e-6 else float(np.linalg.norm(np.diff(self.x[i:j + 1], axis=0), axis=1).sum() / L)

    def lay_straight(self, i, j, p_i, p_j):
        """Recoloca los nodos i..j en linea recta (nudo que se cierra / relajacion tras un evento)."""
        i, j = int(i), int(j)
        if i == j:
            return
        k = abs(j - i) + 1; seg = straight_curve(p_i, p_j, k)
        idx = np.arange(i, j + 1) if j > i else np.arange(i, j - 1, -1)
        self.x[idx] = seg; self.v[idx] = 0.0; self.xp[idx] = seg

    # --- colisiones
    def collide_tools(self, colliders=None):
        cols = self.colliders if colliders is None else colliders
        x = self.x; n_hit = 0; free = self.w > 0
        for c in cols:
            a = c.p_tip; ab = c.p_shaft - a; L2 = float(ab @ ab)
            t = np.zeros(self.n) if L2 < 1e-18 else np.clip((x - a) @ ab / L2, 0.0, 1.0)
            cp = a[None] + t[:, None] * ab[None]; v = x - cp; d = np.linalg.norm(v, axis=1)
            rad = c.r_tip + (c.r_shaft - c.r_tip) * t + self.r
            m = (d < rad) & free
            sk = self.skip_tool.get(c.hand)
            if sk is not None and len(sk):
                m[sk] = False
            if m.any():
                dd = np.maximum(d[m], 1e-9)
                x[m] += v[m] * ((rad[m] - d[m]) / dd)[:, None]
                n_hit += int(m.sum())
        self.contactos_pinza = n_hit
        return n_hit

    def collision_pairs(self, x=None):
        """Rejilla espacial 3D de celda 2,5 r (vecindad de 27 celdas) vectorizada: pares j >= i + 3 a < 2 r."""
        x = self.x if x is None else x
        keys = np.floor(x / (CELDA_HASH_K * self.r)).astype(np.int64)
        vec = np.all(np.abs(keys[:, None, :] - keys[None, :, :]) <= 1, axis=2)
        iu = np.triu(vec, 3)
        if not iu.any():
            return []
        I, J = np.nonzero(iu)
        dv = x[I] - x[J]; ok = (dv * dv).sum(1) < (2 * self.r) ** 2
        return list(zip(I[ok].tolist(), J[ok].tolist()))

    # --- paso
    def _slices(self, k, o):
        """Colores de restricciones i <-> i+o como pares de SLICES (vistas, sin gather/scatter): stride k."""
        out = []
        for s in range(k):
            cnt = len(range(s, self.n - o, k))
            if cnt:
                out.append((slice(s, s + k * cnt, k), slice(s + o, s + o + k * cnt, k)))
        return out

    @staticmethod
    def _solve(x, cols):
        for (I, J, wi, wj, inv, rest) in cols:
            d = x[I] - x[J]; ln = np.sqrt(np.einsum("ij,ij->i", d, d) + 1e-24)
            d *= (inv * (rest / ln - 1.0))[:, None]
            x[I] += wi * d; x[J] -= wj * d

    def step(self, dt=DT):
        """Mismo esquema que CurveXPBD.step (small steps, Gauss-Seidel por colores: aristas en 2 colores, flexion
        i/i+2 en 4), pero cada color es un par de vistas (slices) y la flexion se resuelve una vez por paso -> la logica
        del drill cabe en < 2 ms por frame en NumPy."""
        h = float(dt) / self.substeps
        for i in self.anchor:
            self.w[i] = 0.0
        w = self.w; free = w > 0
        ai = np.fromiter(self.anchor.keys(), int, len(self.anchor)); ap = np.array([self.anchor[i] for i in ai]).reshape(-1, 3)
        ad = self.a_d / (h * h)
        if not hasattr(self, "_sl_e"):
            self._sl_e = self._slices(2, 1); self._sl_b = self._slices(4, 2)
        def colores(sls, alpha, rest):
            out = []
            for I, J in sls:
                wi, wj = w[I], w[J]; den = wi + wj + alpha
                out.append((I, J, wi[:, None], wj[:, None], np.where(den > 0, 1.0 / np.maximum(den, 1e-30), 0.0), rest[I]))
            return out
        E = colores(self._sl_e, ad, self.L)
        # flexion: rigidez baja del hilo -> una pasada de Gauss-Seidel (4 colores) por PASO con alpha / dt^2 (equivale
        # a la misma compliance) en lugar de por subpaso: la mitad de operaciones NumPy por frame
        Bc = colores(self._sl_b, self.a_b / (float(dt) * float(dt)), self.L2)
        lra = None
        if self.lra and len(ai) and free.any():
            fr = np.nonzero(free)[0]
            k = np.abs(self.arc[fr][:, None] - self.arc[ai][None]).argmin(1); a = ai[k]
            lra = (fr, a, np.abs(self.arc[fr] - self.arc[a]))
        gh = self.g[None] * h * free[:, None]
        damp = max(0.0, 1.0 - self.damping * h / DT) if self.damping else 1.0
        x = self.x; v = self.v; xp = x.copy()
        for s in range(self.substeps):
            xp[:] = x
            v += gh; v *= damp; x += v * h
            if len(ai):
                x[ai] = ap
            self._solve(x, E)
            if lra is not None and (s % 2 == 1):          # LRA en subpasos alternos (y siempre en el ultimo)
                fr, a, lim = lra
                d = x[fr] - x[a]; ln = np.sqrt(np.einsum("ij,ij->i", d, d)); over = ln > lim
                if over.any():
                    x[fr[over]] = x[a[over]] + d[over] * (lim[over] / ln[over])[:, None]
            if s == self.substeps - 1:
                self._solve(x, Bc)
            if s % 4 == 3 and self.colliders:
                self.collide_tools()
            if self.z_suelo is not None:
                below = x[:, 2] < self.z_suelo
                if below.any():
                    x[below, 2] = self.z_suelo
                    x[below, :2] -= (x[below, :2] - xp[below, :2]) * self.friccion
            np.subtract(x, xp, out=v); v /= h
            if len(ai):
                v[ai] = 0.0
        self.xp[:] = xp
        self._frame = getattr(self, "_frame", 0) + 1
        if self.self_collision and self._frame % 2 == 0:  # auto-colision a 30 Hz (el hilo se mueve < 1 r por frame)
            self.colisiones = self.resolve_self_collision(iters=1)
        return self


# ------------------------------------------------------------------------------------------------ herida
class Herida:
    """Dos bordes paralelos al segmento a -> b (plano z0) separados por gap(s); aproximar() los junta localmente."""

    def __init__(self, a, b, z0, gap_mm=6.0, puntos=4, mordida_mm=3.0, s0=0.2, s1=0.8, n_muestras=41, gap_min_mm=0.4):
        self.a = np.asarray(a, float)[:2]; self.b = np.asarray(b, float)[:2]; self.z0 = float(z0)
        self.t = _unit(np.r_[self.b - self.a, 0.0])[:2]; self.nrm = np.array([-self.t[1], self.t[0]])
        self.L = float(np.linalg.norm(self.b - self.a))
        self.s = np.linspace(0.0, 1.0, int(n_muestras)); self.gap0 = float(gap_mm) / 1000.0
        self.gap = np.full(len(self.s), self.gap0); self.gap_min = float(gap_min_mm) / 1000.0
        self.mordida = float(mordida_mm) / 1000.0
        self.s_pts = list(np.linspace(s0, s1, int(puntos))) if int(puntos) > 1 else [0.5]
        self._anim = []              # (s, frac, t0, dur)
        self.bloqueada = False
        self.version = 0

    def center(self, s):
        return self.a + (self.b - self.a) * float(s)

    def gap_at(self, s):
        return float(np.interp(float(s), self.s, self.gap))

    def gap_medio(self):
        return float(self.gap.mean())

    def gap_puntos(self):
        return float(np.mean([self.gap_at(s) for s in self.s_pts]))

    def target_xy(self, i, lado):
        """Objetivo del punto i: lado 0 = entrada (borde +n), 1 = salida (borde -n)."""
        s = self.s_pts[i]; g = self.gap_at(s)
        sg = 1.0 if lado == 0 else -1.0
        return self.center(s) + self.nrm * sg * (0.5 * g + self.mordida)

    def edges(self):
        C = self.a[None] + (self.b - self.a)[None] * self.s[:, None]
        e1 = C + self.nrm[None] * (0.5 * self.gap)[:, None]; e2 = C - self.nrm[None] * (0.5 * self.gap)[:, None]
        z = np.full((len(self.s), 1), self.z0)
        return np.concatenate([e1, z], 1), np.concatenate([e2, z], 1)

    def aproximar(self, i, frac, now=None, dur=0.5):
        """Junta los bordes alrededor del punto i (gaussiana de ancho = separacion entre puntos). Con now: animado."""
        s = self.s_pts[int(i)]
        if now is None:
            self._apply(s, frac)
        else:
            self._anim.append([s, float(frac), float(now), float(dur), 0.0])

    def _apply(self, s, frac):
        sig = 0.6 * (1.0 / max(1, len(self.s_pts))) if len(self.s_pts) > 1 else 0.35
        k = float(frac) * np.exp(-((self.s - s) / sig) ** 2)
        self.gap = np.maximum(self.gap_min, self.gap * (1.0 - k)); self.version += 1

    def update(self, now):
        keep = []
        for an in self._anim:
            s, frac, t0, dur, done = an
            p = float(np.clip((now - t0) / max(dur, 1e-6), 0.0, 1.0))
            # fraccion incremental para llegar a 'frac' al final de la animacion (1 - (1-frac)^p compuesto)
            target = 1.0 - (1.0 - frac) ** p; inc = 1.0 - (1.0 - target) / max(1e-9, (1.0 - done))
            if inc > 0:
                self._apply(s, inc); an[4] = target
            if p < 1.0:
                keep.append(an)
        self._anim = keep
        return bool(keep)

    def closed_frac(self):
        return float(1.0 - (self.gap_puntos() - self.gap_min) / max(self.gap0 - self.gap_min, 1e-9))


# ------------------------------------------------------------------------------------------------ paso por tejido
class StitchTracker:
    """Objetivos de una herida: [entrada_0, salida_0, entrada_1, ...]; estado por punto: pasar -> salir -> extraer ->
    tensar -> hecho."""

    def __init__(self, herida, r_obj_mm=3.0, tension_ok=TENSION_OK, aprox=0.75, z_tol=0.0):
        self.h = herida; self.r_obj = float(r_obj_mm) / 1000.0; self.tension_ok = float(tension_ok)
        self.aprox = float(aprox)
        n = len(herida.s_pts)
        self.ok = [[False, False] for _ in range(n)]
        self.angles = []; self.malos = 0
        self.i = 0; self.fase = "pasar"           # pasar | salir | extraer | tensar | fin
        self._tip_prev = None
        self.version = 0

    def n(self):
        return len(self.h.s_pts)

    def hechos(self):
        return sum(1 for i in range(self.n()) if self.ok[i][0] and self.ok[i][1] and (i < self.i or self.fase == "fin"))

    def active_target(self):
        if self.fase == "pasar":
            return self.i, 0
        if self.fase == "salir":
            return self.i, 1
        return None

    def update(self, now, needle, hilo=None, ancla_i=None, fxq=None, hand=""):
        """-> eventos: ('entrada', i, ang, ok) ('salida', i) ('fuera', i) ('extraida', i, xy) ('tensado', i)."""
        ev = []; z0 = self.h.z0
        tip = needle.tip_pos.copy(); prev = self._tip_prev; self._tip_prev = tip
        if self.fase == "fin" or prev is None:
            return ev
        if self.fase in ("pasar", "salir"):
            down = prev[2] >= z0 > tip[2]; up = prev[2] < z0 <= tip[2]
            if (down and self.fase == "pasar") or (up and self.fase == "salir"):
                f = (prev[2] - z0) / (prev[2] - tip[2]); q = prev + f * (tip - prev)
                lado = 0 if self.fase == "pasar" else 1
                txy = self.h.target_xy(self.i, lado); d = float(np.hypot(q[0] - txy[0], q[1] - txy[1]))
                if d <= self.r_obj:
                    self.ok[self.i][lado] = True; self.version += 1
                    if lado == 0:
                        ang = math.degrees(math.acos(float(np.clip(needle.tip_dir @ np.array([0.0, 0.0, -1.0]), -1, 1))))
                        self.angles.append(ang)
                        good = ang <= 20.0
                        self.malos += 0 if good else 1
                        if fxq is not None:
                            fxq.needle(np.array([txy[0], txy[1], z0]), now, ang, hand)
                        ev.append(("entrada", self.i, ang, good)); self.fase = "salir"
                    else:
                        if fxq is not None:
                            fxq.push("needle_ok", np.array([txy[0], txy[1], z0]), now, hand, force=True)
                        ev.append(("salida", self.i)); self.fase = "extraer"
                elif d <= 4 * self.r_obj:
                    ev.append(("fuera", self.i))
        elif self.fase == "extraer":
            if not needle.in_tissue(z0, tol=-0.0005):     # toda la aguja por encima de la superficie (+0,5 mm)
                xy = self.h.target_xy(self.i, 1)
                ev.append(("extraida", self.i, xy)); self.fase = "tensar"; self.version += 1
        elif self.fase == "tensar":
            if hilo is not None and ancla_i is not None and hilo.chord_ratio(0, ancla_i) >= self.tension_ok:
                self.h.aproximar(self.i, self.aprox, now)
                ev.append(("tensado", self.i)); self.version += 1
                self.i += 1; self.fase = "pasar" if self.i < self.n() else "fin"
        return ev


# ------------------------------------------------------------------------------------------------ nudo
class KnotTracker:
    """Lanzadas de nudo intracorporeo: envolver (winding alrededor de la pinza contraria) -> tomar la cola con esa
    pinza -> traccion opuesta por encima del umbral -> lanzada (seminudo 1 vuelta / nudo de cirujano 2 vueltas)."""

    def __init__(self, tension_ok=TENSION_OK, ang_min_deg=ANG_ESCUADRA_DEG, sostener_s=0.15, ventana_s=1.5):
        self.tension_ok = float(tension_ok); self.cos_max = math.cos(math.radians(float(ang_min_deg)))
        self.sostener_s = float(sostener_s); self.ventana_s = float(ventana_s)
        self.estado = "envolver"; self.vueltas = 0.0; self.vueltas_lazo = 0
        self.lanzadas = []; self.aviso = None; self.avisos = {"aprieta": 0, "escuadra": 0, "sin_vueltas": 0}
        self.bloqueado = False; self._ok_t = None; self._hist = []; self.tA = self.tB = 0.0; self.opuesta = False
        self.barrido = 0.0; self._ang_prev = None; self.winding_geom = 0.0
        self.version = 0

    @staticmethod
    def angle_around(p, a, b):
        """Angulo de p alrededor del eje a -> b (marco perpendicular estable)."""
        u = _unit(np.asarray(b, float) - np.asarray(a, float)); r = np.asarray(p, float) - np.asarray(a, float)
        r = r - (r @ u) * u
        e1 = _unit(_cross(u, [1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else _cross(u, [0.0, 1.0, 0.0])); e2 = _cross(u, e1)
        return math.atan2(float(r @ e2), float(r @ e1))

    def reset_barrido(self):
        self.barrido = 0.0; self._ang_prev = None

    def valor(self):
        return sum(2 if l["tipo"] == "cirujano" else 1 for l in self.lanzadas)

    def n_cirujano(self):
        return sum(1 for l in self.lanzadas if l["tipo"] == "cirujano")

    def n_seminudos(self):
        return sum(1 for l in self.lanzadas if l["tipo"] == "seminudo")

    def _set_aviso(self, k):
        if k != self.aviso:
            if k in self.avisos:
                self.avisos[k] += 1
            self.aviso = k; self.version += 1

    def update(self, now, hilo, needle, tools, colliders, ancla_i, knot_pt, fxq=None):
        """-> eventos [('lazo', vueltas) | ('nudo', tipo) | ('cola_suelta',) ]."""
        ev = []
        hA = needle.holder; hB = None if hA is None else ("derecha" if hA == "izquierda" else "izquierda")
        cB = colliders.get(hB) if hB else None
        # enrollamiento = max(winding geometrico de los segmentos del hilo alrededor del eje de la pinza contraria,
        # angulo barrido por el tramo que sale de la aguja alrededor de ese eje mientras el hilo esta en contacto con ella)
        if cB is not None:
            self.winding_geom = abs(winding(hilo.x[:ancla_i + 1], cB.p_tip, cB.p_shaft, max(cB.r_tip, cB.r_shaft) + R_ENROLLE_EXTRA_M))
            if any(h == hB for h, _ in hilo.sticky.values()) and self.estado == "envolver":
                ang = self.angle_around(hilo.x[0], cB.p_tip, cB.p_shaft)
                if self._ang_prev is not None:
                    self.barrido += (ang - self._ang_prev + math.pi) % (2 * math.pi) - math.pi
                self._ang_prev = ang
            else:
                self.reset_barrido()
        else:
            self.winding_geom = 0.0; self.reset_barrido()
        v = max(self.winding_geom, abs(self.barrido) / (2 * math.pi))
        self.vueltas = v
        self._hist = [(t, x) for t, x in self._hist if now - t <= self.ventana_s] + [(now, v)]
        tail_by = next((h for h, i in hilo.held.items() if i >= ancla_i), None)
        if self.estado == "envolver":
            if hB is not None and tail_by == hB:
                vmax = max(x for _, x in self._hist)
                if vmax >= 0.9:
                    self.vueltas_lazo = 2 if vmax >= 1.9 else 1
                    self.estado = "traccion"; self._ok_t = None; self.version += 1; ev.append(("lazo", self.vueltas_lazo))
                else:
                    self._set_aviso("sin_vueltas")
            else:
                self._set_aviso(None)
        elif self.estado == "traccion":
            if tail_by != hB or hA is None:
                self.estado = "envolver"; self._set_aviso(None); ev.append(("cola_suelta",))
                return ev
            node = hilo.held[hB]
            self.tA = hilo.chord_ratio(0, ancla_i); self.tB = hilo.chord_ratio(ancla_i, node)
            vA = (hilo.x[0] - knot_pt)[:2]; vB = (hilo.x[node] - knot_pt)[:2]
            nA, nB = float(np.linalg.norm(vA)), float(np.linalg.norm(vB))
            self.opuesta = nA > 1e-6 and nB > 1e-6 and float(vA @ vB) / (nA * nB) <= self.cos_max
            ok = self.opuesta and self.tA >= self.tension_ok and self.tB >= self.tension_ok
            if ok:
                self._set_aviso(None)
                if self._ok_t is None:
                    self._ok_t = now
                elif now - self._ok_t >= self.sostener_s - 1e-9:
                    tipo = "cirujano" if self.vueltas_lazo >= 2 else "seminudo"
                    self.lanzadas.append({"tipo": tipo, "vueltas": self.vueltas_lazo, "t": round(float(now), 2)})
                    self.bloqueado = True; self.estado = "soltar"; self._hist = []; self.version += 1
                    if fxq is not None:
                        fxq.knot(knot_pt, now, hB)
                    ev.append(("nudo", tipo))
            else:
                self._ok_t = None
                if max(self.tA, self.tB) >= TRACCION_ACTIVA:
                    self._set_aviso("escuadra" if not self.opuesta else "aprieta")
        elif self.estado == "soltar":
            if tail_by is None:
                self.estado = "envolver"; self._set_aviso(None); self._hist = []; self.reset_barrido()
        return ev


# ------------------------------------------------------------------------------------------------ guias
def giro_needed(needle, plano_normal, eje_pinza, umbral_deg=GIRO_UMBRAL_DEG):
    """Plano optimo de ataque: normal de la aguja paralela a 'plano_normal' (tangente de la herida). -> (desvio_deg,
    sentido) con sentido +1 = supinar, -1 = pronar, 0 = ya esta en el plano (desvio <= umbral)."""
    n = needle.normal; t = _unit(plano_normal); c = float(n @ t)
    dev = math.degrees(math.acos(min(1.0, abs(c))))
    if dev <= umbral_deg:
        return dev, 0
    tt = t if c >= 0 else -t
    s = float(_cross(n, tt) @ _unit(eje_pinza))
    return dev, (1 if s >= 0 else -1)


def arrow_points(tip, axis, sentido, r=0.006, off=0.015, arc_deg=240.0, n=24):
    """Flecha curva (mundo) alrededor del vastago: arco de 'arc_deg' en el plano perpendicular al eje a 'off' de la
    punta, recorrido en el sentido del giro (+1 supinar / -1 pronar). -> (arco (n,3), cabeza (3,3))."""
    a = _unit(axis); c = np.asarray(tip, float) + a * off
    e1 = _unit(_cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else _cross(a, [1.0, 0.0, 0.0])); e2 = _cross(a, e1)
    th = np.linspace(0.0, math.radians(arc_deg), n) * (1 if sentido >= 0 else -1)
    P = c[None] + r * (np.cos(th)[:, None] * e1[None] + np.sin(th)[:, None] * e2[None])
    end = P[-1]; tan = _unit(P[-1] - P[-2]); rad = _unit(end - c)
    head = np.array([end + tan * 0.0025, end - tan * 0.001 + rad * 0.0018, end - tan * 0.001 - rad * 0.0018])
    return P, head
