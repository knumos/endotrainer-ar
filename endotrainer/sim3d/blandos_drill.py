"""1.3.58: cuerpos BLANDOS de los drills de calentamiento (NumPy puro, sin Taichi ni compilacion).

Peticion de Oswaldo (13 dic 2026, tras probar la 1.3.57): en transferencia, clipaje y corte "no se siente interaccion" con
los objetos. Aqui viven los tres objetos deformables; la LOGICA de cada drill (agarre, pase, zonas, sectores, errores)
sigue en entrenamiento.py y estos cuerpos solo dan la respuesta visual/fisica:

  * BolaBlanda (transferencia/agarre): esfera de particulas (icosfera) con 'shape matching' (Muller 2005) + restriccion
    global de VOLUMEN (XPBD) -> al cerrar la pinza se aplasta entre dos planos de mordaza (proporcional al cierre), abomba
    hacia los lados, sigue a la punta y REBOTA (oscila) al soltarla; cae por gravedad sobre la almohadilla.
  * VasoBlando (clipaje): reutiliza CurveXPBD (1.3.51, el mismo solver de varillas/hilo de la sutura) con los extremos
    empotrados: se empuja con la punta CERRADA, se sujeta/tracciona con la pinza que no clipa, se pellizca bajo el clip
    mientras este se cierra y vuelve a su sitio con un retorno elastico (anclaje al tejido).
  * TelaCorte (corte): lamina de gasa (particulas + restricciones de distancia estructurales/cizalla/flexion, Jacobi
    vectorizado) clavada en las 4 esquinas sobre la almohadilla; la pinza la sujeta y la tensa; cada sector cortado de la
    linea ELIMINA las restricciones que lo cruzan, asi que la incision se abre de verdad bajo traccion.

Todos usan el paso fijo de la sesion (DT = 1/60 s, constante protegida; nunca se cambia) con subpasos internos y
'duermen' cuando nada los toca (coste ~0). Unidades: metros. Valores APROXIMADOS (visuales, no biomecanica validada)."""
import math

import numpy as np

from .curve_xpbd import CurveXPBD, straight_curve

DT = 1.0 / 60.0
GRAV = 9.81


def _unit(v, fb=(1.0, 0.0, 0.0)):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.asarray(fb, float)


LUZ = _unit([-0.35, -0.45, 1.0])
MEDIO = _unit(LUZ + np.array([0.0, 0.0, 1.0]))


# ------------------------------------------------------------------------------------------------ utilidades
def icosphere(sub=2):
    """(V (n,3) unitarios, F (m,3) caras con normal hacia FUERA)."""
    t = (1.0 + 5 ** 0.5) / 2.0
    V = [np.array(v, float) for v in ((-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t),
                                       (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1))]
    V = [v / np.linalg.norm(v) for v in V]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(int(sub)):
        cache = {}; F2 = []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]; V.append(m / np.linalg.norm(m)); cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    V = np.array(V); F = np.array(F, np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (n * V[F].mean(1)).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F


def punto_rayo(tl, z):
    """Punto a la altura z del RAYO de camara de la punta (app3d: tools[h]['rayo'] = (origen, direccion, punto)): se proyecta
    exactamente sobre la punta REAL en la imagen aunque la profundidad monocular falle. Sin rayo: (x, y) de la punta."""
    r = tl.get("rayo") if tl else None
    if r is not None:
        o, d = np.asarray(r[0], float), np.asarray(r[1], float)
        if abs(d[2]) > 1e-6:
            s = (float(z) - o[2]) / d[2]
            if s > 0:
                return o + s * d
    p = np.asarray(tl["pos"], float)
    return np.array([p[0], p[1], float(z)])


def eje_cierre(tl):
    """Direccion (horizontal) en la que se cierran las mordazas: perpendicular al eje de la pinza (tools[h]['axis'], si el
    drill lo pide) o, sin eje, al rayo de camara. APROXIMADO: no se mide el giro (roll) de la pinza."""
    z = np.array([0.0, 0.0, 1.0])
    for k in ("axis",):
        a = tl.get(k) if tl else None
        if a is not None:
            c = np.cross(np.asarray(a, float), z)
            if np.linalg.norm(c) > 1e-6:
                return _unit(c)
    r = tl.get("rayo") if tl else None
    if r is not None:
        c = np.cross(np.asarray(r[1], float), z)
        if np.linalg.norm(c) > 1e-6:
            return _unit(c)
    return np.array([1.0, 0.0, 0.0])


def _bgr(col, rgba):
    c = tuple(int(round(float(v))) for v in col)
    return (c[2], c[1], c[0], 255) if rgba else c


def sombra(img, pts_px, rgba, alpha=0.35):
    """Sombra SEMITRANSPARENTE (poligono en pixeles). En la capa RGBA premultiplicada: composicion 'over' de negro con alpha."""
    import cv2
    pts = np.round(np.asarray(pts_px, float)).astype(np.int32)
    if len(pts) < 3:
        return
    H, W = img.shape[:2]
    x0, y0 = np.maximum(pts.min(0), 0); x1, y1 = np.minimum(pts.max(0) + 2, (W, H))
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [(pts - np.array([x0, y0])).reshape(-1, 1, 2)], 255, cv2.LINE_AA)
    a = (m.astype(np.float32) / 255.0) * float(alpha)
    roi = img[y0:y1, x0:x1].astype(np.float32)
    if rgba and img.shape[2] == 4:
        roi[..., :3] *= (1.0 - a)[..., None]; roi[..., 3] = roi[..., 3] * (1.0 - a) + 255.0 * a
    else:
        roi *= (1.0 - a)[..., None]
    img[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def fill_shaded(img, tris_px, cols, rgba, q=6):
    """Triangulos (M,3,2) con color BGR por triangulo, agrupados por color cuantizado: un fillPoly por grupo (rapido)."""
    import cv2
    if len(tris_px) == 0:
        return
    P = np.round(np.asarray(tris_px, float)).astype(np.int32)
    C = np.clip(np.asarray(cols, float), 0, 255)
    k = (C // q).astype(np.int64)
    key = k[:, 0] * 4096 + k[:, 1] * 64 + k[:, 2]
    u, inv = np.unique(key, return_inverse=True)
    for gi in range(len(u)):
        sel = np.nonzero(inv == gi)[0]
        col = C[sel].mean(0)
        cv2.fillPoly(img, [P[s].reshape(-1, 1, 2) for s in sel], _bgr(col, rgba), cv2.LINE_8)


def fill_translucido(img, tris_px, cols, rgba, alpha, q=6):
    """fill_shaded SEMITRANSPARENTE (1.3.58): la capa del drill va encima de la camara sin oclusor, asi que una superficie
    grande (la gasa) opaca taparia la pinza REAL. Se pinta en un lienzo del recuadro y se compone 'over' con alpha
    (en la capa RGBA premultiplicada, color y alfa)."""
    import cv2
    if len(tris_px) == 0:
        return
    if alpha >= 0.999:
        return fill_shaded(img, tris_px, cols, rgba, q)
    P = np.asarray(tris_px, float)
    H, W = img.shape[:2]
    x0, y0 = np.maximum(np.floor(P.reshape(-1, 2).min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(P.reshape(-1, 2).max(0)).astype(int) + 2, (W, H))
    if x1 <= x0 or y1 <= y0:
        return
    lay = np.zeros((y1 - y0, x1 - x0, img.shape[2]), np.uint8)
    fill_shaded(lay, P - np.array([x0, y0]), cols, rgba, q)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(t - np.array([x0, y0])).astype(np.int32).reshape(-1, 1, 2) for t in P], 255, cv2.LINE_8)
    a = (m.astype(np.float32) / 255.0 * float(alpha))[..., None]
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip(lay.astype(np.float32) * a + roi * (1.0 - a) + 0.5, 0, 255).astype(np.uint8)


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _shade(n, base, amb=0.32, spec_k=0.45, spec_p=22):
    lam = np.clip(n @ LUZ, 0.0, 1.0); sp = np.clip(n @ MEDIO, 0.0, 1.0) ** spec_p
    return np.asarray(base, float)[None] * (amb + (1 - amb) * lam)[:, None] + 255.0 * spec_k * sp[:, None]


# ------------------------------------------------------------------------------------------------ pelota blanda
class BolaBlanda:
    """Pelota blanda (transferencia). held = (centro_objetivo (3,), eje_de_cierre (3,), cierre 0..1) mientras una pinza la
    lleva: el centro de masas sigue al objetivo (resorte rigido -> pequeno retraso y bamboleo), dos planos perpendiculares
    al eje de cierre la aplastan hasta compresion * diametro y el volumen se conserva (abomba hacia los lados). Libre: cae,
    se apoya en la almohadilla (z0) y un guiado horizontal suave la lleva a su xy logica (la del drill)."""
    SUB = 4

    def __init__(self, xy, z0, r=0.005, rigidez=0.22, amortiguacion=0.05, compresion=0.4, subdiv=2):
        V, F = icosphere(subdiv)
        self.r = float(r); self.z0 = float(z0)
        self.q = V * self.r; self.F = F
        self.k = float(np.clip(rigidez, 0.02, 1.0)); self.damp = float(np.clip(amortiguacion, 0.0, 0.5))
        self.comp = float(np.clip(compresion, 0.0, 0.7))
        self.V0 = self._vol(self.q)
        self.reset(xy)

    def reset(self, xy, drop=0.0):
        self.x = self.q + np.array([float(xy[0]), float(xy[1]), self.z0 + self.r + float(drop)])
        self.v = np.zeros_like(self.x); self.dormida = 0 if drop else 99
        self.aplaste = 0.0; self.sujeta = False

    def centro(self):
        return self.x.mean(0)

    def _vol(self, p):
        a, b, c = p[self.F[:, 0]], p[self.F[:, 1]], p[self.F[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def step(self, target_xy=None, held=None, n=1):
        """Avanza n pasos de DT. Devuelve True si se movio (False = dormida)."""
        com = self.centro()
        lejos = target_xy is not None and float(np.hypot(*(np.asarray(target_xy) - com[:2]))) > 2e-4
        if held is None and self.dormida >= 20 and not lejos:
            self.sujeta = False; self.aplaste = 0.0
            return False
        h = DT / self.SUB
        for _ in range(max(1, int(n)) * self.SUB):
            self._sub(h, target_xy, held)
        self.sujeta = held is not None
        vmax = float(np.abs(self.v).max())
        self.dormida = 0 if (held is not None or vmax > 4e-3 or lejos) else self.dormida + 1
        return True

    def _sub(self, h, target, held):
        xp = self.x
        v = self.v * (1.0 - self.damp)
        if held is None:
            v[:, 2] -= GRAV * h
        p = xp + v * h
        com = p.mean(0)
        if held is not None:
            c, a, f = held
            p += 0.5 * (np.asarray(c, float) - com)
        elif target is not None:
            d = np.asarray(target, float) - com[:2]
            p[:, :2] += 0.12 * d
        com = p.mean(0)                                            # shape matching (rotacion optima por SVD)
        A = (p - com).T @ self.q
        U, _, Vt = np.linalg.svd(A)
        if np.linalg.det(U @ Vt) < 0:
            U[:, -1] *= -1
        Rm = U @ Vt
        p += self.k * (com + self.q @ Rm.T - p)
        a_, b_, c_ = p[self.F[:, 0]], p[self.F[:, 1]], p[self.F[:, 2]]      # volumen global (XPBD, compliance 0)
        g = np.zeros_like(p)
        for idx, val in ((0, np.cross(b_, c_)), (1, np.cross(c_, a_)), (2, np.cross(a_, b_))):
            for ax in range(3):
                g[:, ax] += np.bincount(self.F[:, idx], val[:, ax], len(p))
        g /= 6.0
        V = float(np.einsum("ij,ij->i", a_, np.cross(b_, c_)).sum() / 6.0)
        den = float((g * g).sum())
        if den > 1e-24:
            p += 0.8 * ((self.V0 - V) / den) * g
        if held is not None:                                       # planos de las mordazas
            c, a, f = held
            fe = float(np.clip((f - 0.15) / 0.85, 0.0, 1.0))
            half = self.r * (1.0 - self.comp * fe)
            a = _unit(a); d = (p - np.asarray(c, float)) @ a
            ex = d - np.clip(d, -half, half)
            p -= ex[:, None] * a[None]
            self.aplaste = 1.0 - half / self.r
        zmin = float(p[:, 2].min())                                # almohadilla: casi todo se resuelve como cuerpo
        if zmin < self.z0:                                         # rigido (a escala de 5 mm la gravedad por vertice la
            p[:, 2] += 0.9 * (self.z0 - zmin)                      # aplastaria como un charco) + un 10 % de abollado
        low = p[:, 2] < self.z0                                    # + friccion
        if low.any():
            p[low, 2] = self.z0
            p[low, :2] = xp[low, :2] + (p[low, :2] - xp[low, :2]) * 0.5
        self.v = (p - xp) / h; self.x = p
        if held is None:
            ext = np.ptp(p, axis=0)
            self.aplaste = float(max(0.0, 1.0 - min(ext) / (2 * self.r)))

    def key(self):
        c = self.centro()
        return (int(round(c[0] / 3e-4)), int(round(c[1] / 3e-4)), int(round(c[2] / 3e-4)), int(round(self.aplaste * 50)),
                int(round(float(np.ptp(self.x, axis=0).max()) / 2e-4)), self.dormida >= 20)

    def draw(self, img, proj, rgba, base, borde, sel=None, z_sombra=None):
        import cv2
        X = self.x
        px, _ = proj(X)
        if px is None:
            return
        com = X.mean(0); zs = self.z0 if z_sombra is None else z_sombra
        hgt = com[2] - (self.z0 + self.r)
        a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        rs = self.r * (0.95 + min(0.5, max(0.0, hgt) / 0.04))
        S = np.stack([com[0] + rs * np.cos(a), com[1] + rs * np.sin(a), np.full(20, zs)], 1)
        ps, _ = proj(S)
        if ps is not None:
            sombra(img, ps, rgba, alpha=float(np.clip(0.42 - 6.0 * max(0.0, hgt), 0.14, 0.42)))
        F = self.F; P = px[F]
        area = _cross2(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        nrm = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-15)[:, None]
        ref = int(np.argmax(nrm[:, 2])); s = 1.0 if area[ref] >= 0 else -1.0
        vis = area * s > 0
        b = np.asarray(base, float)
        sq = float(np.clip(self.aplaste / max(self.comp, 1e-6), 0.0, 1.0)) if self.sujeta else 0.0
        b = b * (1 - 0.35 * sq) + np.array([20.0, 60.0, 235.0]) * 0.35 * sq     # mas intensa al apretarla
        cols = _shade(nrm[vis], b)
        fill_shaded(img, P[vis], cols, rgba)
        hull = cv2.convexHull(np.round(px).astype(np.int32))
        cv2.polylines(img, [hull], True, _bgr(sel if sel is not None else borde, rgba), 2 if sel is not None else 1, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------------ vaso blando
class VasoBlando:
    """Vaso (clipaje) sobre CurveXPBD con los dos extremos empotrados (2 nodos por lado). anclas: {mano: (nodo, pos)} =
    nodo sujeto por una pinza (agarre o clip cerrandose); empujes: [(xy, radio)] = puntas CERRADAS que lo apartan en el
    plano. Retorno elastico (anclaje al tejido) hacia la posicion de reposo; pellizco (0..1) por nodo bajo los clips."""

    def __init__(self, a_xy, b_xy, z0, r=0.0025, n=40, flexion=2e-4, retorno=0.05, distancia=2e-5):
        self.r = float(r); self.z0 = float(z0); self.zc = self.z0 + self.r; self.n = int(max(12, n))
        P = straight_curve([a_xy[0], a_xy[1], self.zc], [b_xy[0], b_xy[1], self.zc], self.n)
        self.cur = CurveXPBD(P, r_hilo=self.r, masa_total=0.003, substeps=8, compliance_dist=float(distancia),
                             compliance_bend=float(flexion), gravity=(0.0, 0.0, -GRAV), damping=0.12, z_suelo=self.zc,
                             self_collision=False, friccion=0.35, iters=1, lra=False)
        self.cur.substeps = 4                                      # instancia propia: 4 subpasos bastan para un tubo corto (coste /2)
        self.fijos = {0, 1, self.n - 2, self.n - 1}
        for i in self.fijos:
            self.cur.pin(i)
        self.rest = P.copy(); self.ret = float(np.clip(retorno, 0.0, 0.5))
        self.s = np.linspace(0.0, 1.0, self.n); self.L = float(np.linalg.norm(np.asarray(b_xy) - np.asarray(a_xy)))
        self.pinch = np.zeros(self.n); self._dyn = set(); self.dormido = 99

    def nodo_cercano(self, xy):
        d = np.hypot(self.cur.x[:, 0] - xy[0], self.cur.x[:, 1] - xy[1])
        k = int(np.argmin(d))
        return k, float(d[k])

    def cercano(self, xy):
        """(s 0..1 a lo largo del vaso en REPOSO, distancia en el plano al vaso DEFORMADO, nodo mas cercano)."""
        A = self.cur.x[:-1, :2]; B = self.cur.x[1:, :2]; AB = B - A
        t = np.clip(((np.asarray(xy, float)[None, :2] - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-18), 0.0, 1.0)
        P = A + AB * t[:, None]; d = np.linalg.norm(P - np.asarray(xy, float)[None, :2], axis=1)
        i = int(np.argmin(d)); s = (i + float(t[i])) / (self.n - 1)
        return s, float(d[i]), int(round(s * (self.n - 1)))

    def punto(self, s):
        u = float(np.clip(s, 0.0, 1.0)) * (self.n - 1); i = min(int(u), self.n - 2); f = u - i
        return self.cur.x[i] * (1 - f) + self.cur.x[i + 1] * f

    def tangente_s(self, s):
        return self.tangente(int(round(float(np.clip(s, 0.0, 1.0)) * (self.n - 1))))

    def tangente(self, k):
        i0, i1 = max(0, k - 1), min(self.n - 1, k + 1)
        return _unit((self.cur.x[i1] - self.cur.x[i0])[:2], (1.0, 0.0))

    def estiramiento(self):
        st = self.cur.stretch()
        return np.concatenate([[st[0]], 0.5 * (st[1:] + st[:-1]), [st[-1]]])

    def step(self, anclas=None, empujes=(), n=1):
        anclas = anclas or {}
        if not anclas and not empujes and self.dormido >= 30:
            return False
        want = {int(k) for k, _ in anclas.values()} - self.fijos
        for k in list(self._dyn - want):
            self.cur.unpin(k)
        self._dyn = want
        for k, pos in anclas.values():
            if int(k) not in self.fijos:
                self.cur.set_anchor(int(k), pos)
        for _ in range(max(1, int(n))):
            self.cur.step(DT)
            x = self.cur.x; free = self.cur.w > 0
            x[free, :2] += self.ret * (self.rest[free, :2] - x[free, :2])
            for q, rr in empujes:
                d = x[:, :2] - np.asarray(q, float)[None, :2]; dist = np.linalg.norm(d, axis=1)
                lim = float(rr) + self.r
                m = free & (dist < lim)
                if m.any():
                    nn = np.where(dist[m, None] > 1e-7, d[m] / np.maximum(dist[m, None], 1e-12), 0.0)
                    if not np.all(np.isfinite(nn)) or np.allclose(nn, 0):
                        t = self.tangente(int(np.nonzero(m)[0][0])); nn = np.tile([-t[1], t[0]], (int(m.sum()), 1))
                    x[m, :2] += nn * (lim - dist[m])[:, None]
        vmax = float(np.abs(self.cur.v).max()); dev = float(np.abs(self.cur.x - self.rest).max())
        self.dormido = 0 if (anclas or empujes or vmax > 2e-3) else self.dormido + 1
        if self.dormido >= 30 and dev < 2e-4:
            self.cur.x[:] = np.where((self.cur.w > 0)[:, None], self.rest, self.cur.x); self.cur.v[:] = 0
        return True

    def key(self):
        x = self.cur.x
        return (int(round(float(np.abs(x - self.rest).sum()) / 2e-4)), int(round(float(self.pinch.sum()) * 20)), self.dormido >= 30)

    def draw(self, img, proj, rgba, col, borde, alto=None):
        import cv2
        X = self.cur.x
        px, ppm = proj(X)
        if px is None:
            return None
        t = np.gradient(px, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        nn = np.stack([-t[:, 1], t[:, 0]], 1)
        st = self.estiramiento()
        if len(st) > 5:                                              # suavizado: el error local de GS no debe verse a rayas
            st = np.convolve(np.r_[st[:2], st, st[-2:]], np.ones(5) / 5.0, mode="valid")
        rr = self.r * (1.0 - 0.65 * np.clip(self.pinch, 0, 1)) / np.sqrt(np.maximum(st, 1.0) ** 0.5)
        rp = (rr * ppm)[:, None]
        G = X.copy(); G[:, 2] = self.z0                              # sombra en la almohadilla (desplazada si se levanta)
        pg, ppg = proj(G)
        if pg is not None:
            rg = (self.r * 1.15 * ppg)[:, None]
            sombra(img, np.vstack([pg + nn * rg, (pg - nn * rg)[::-1]]), rgba, alpha=0.28)
        poly = np.vstack([px + nn * rp, (px - nn * rp)[::-1]])
        cv2.fillPoly(img, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], _bgr(borde, rgba), cv2.LINE_AA)
        c = np.asarray(col, float); blanco = np.array([200.0, 190.0, 240.0])
        inner = 0.74
        for i in range(self.n - 1):                                  # cuerpo: palidece donde se estira
            e = float(np.clip((0.5 * (st[i] + st[i + 1]) - 1.06) / 0.3, 0.0, 1.0))
            cc = c * (1 - e) + blanco * e
            q = np.array([px[i] + nn[i] * rp[i] * inner, px[i + 1] + nn[i + 1] * rp[i + 1] * inner,
                          px[i + 1] - nn[i + 1] * rp[i + 1] * inner, px[i] - nn[i] * rp[i] * inner])
            cv2.fillPoly(img, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], _bgr(cc, rgba), cv2.LINE_AA)
        hl = px - nn * rp * 0.38                                     # brillo especular
        th = max(1, int(round(float(np.mean(rp)) * 0.28)))
        cv2.polylines(img, [np.round(hl).astype(np.int32).reshape(-1, 1, 2)], False, _bgr(c * 0.45 + 255 * 0.55, rgba), th, cv2.LINE_AA)
        return px


def dibujar_clip(img, proj, rgba, centro, tang_xy, largo, cierre, col, ancho=0.0007, ang_max_deg=24.0):
    """Clip de titanio en V atravesado sobre el vaso: patas que se cierran con 'cierre' (0 abierto .. 1 cerrado)."""
    import cv2
    T = np.array([tang_xy[0], tang_xy[1], 0.0]); T = _unit(T)
    N = np.array([-T[1], T[0], 0.0])
    th = math.radians(ang_max_deg) * (1.0 - float(np.clip(cierre, 0.0, 1.0)))
    c = np.asarray(centro, float)
    hinge = c - N * largo * 0.42
    pts = []
    for sg in (1.0, -1.0):
        base = hinge + T * sg * ancho / 2
        end = hinge + N * largo * math.cos(th) + T * sg * (ancho / 2 + largo * math.sin(th))
        pts += [base, end]
    px, ppm = proj(np.array(pts))
    if px is None:
        return
    w = max(2, int(round(0.0009 * float(np.mean(ppm)))))
    P = np.round(px).astype(np.int32)
    dark = tuple(0.35 * np.asarray(col, float)); light = tuple(np.minimum(255, np.asarray(col, float) * 0.4 + 160))
    for (i, j) in ((0, 1), (2, 3), (0, 2)):
        cv2.line(img, tuple(P[i]), tuple(P[j]), _bgr(dark, rgba), w + 2, cv2.LINE_AA)
    for (i, j) in ((0, 1), (2, 3), (0, 2)):
        cv2.line(img, tuple(P[i]), tuple(P[j]), _bgr(col, rgba), w, cv2.LINE_AA)
    for (i, j) in ((0, 1), (2, 3)):
        cv2.line(img, tuple(P[i]), tuple(P[j]), _bgr(light, rgba), 1, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------------ gasa (corte)
class TelaCorte:
    """Gasa clavada en las 4 esquinas. Particulas en rejilla (paso ~3,5 mm) + distancia estructural, cizalla y flexion
    (PBD Jacobi vectorizado con bincount, 3 subpasos x 2 iteraciones por DT). Cada arista que cruza la linea de corte en
    reposo sabe a que SECTOR pertenece; cortar el sector la desactiva (y sus triangulos): la incision se abre bajo tension.
    anclas: {mano: (nodos, offsets, objetivo)} = agarre de la pinza (el nodo mas cercano y su anillo, como un pellizco)."""
    SUB, ITERS = 3, 2

    def __init__(self, c_xy, R, ancho, alto, z0, ns, paso=0.0035):
        self.c = np.asarray(c_xy, float); self.R = float(R); self.z0 = float(z0); self.zc = self.z0 + 0.0004
        self.opacidad = 0.45                # gasa translucida: la pinza real se ve a traves (no hay oclusor en la capa)
        paso = float(np.clip(paso, 0.002, 0.008))
        nx = max(5, int(round(ancho / paso)) + 1); ny = max(5, int(round(alto / paso)) + 1)
        self.nx, self.ny = nx, ny
        xs = np.linspace(self.c[0] - ancho / 2, self.c[0] + ancho / 2, nx); ys = np.linspace(self.c[1] - alto / 2, self.c[1] + alto / 2, ny)
        gx, gy = np.meshgrid(xs, ys)
        self.rest = np.stack([gx.ravel(), gy.ravel(), np.full(nx * ny, self.zc)], 1)
        self.x = self.rest.copy(); self.v = np.zeros_like(self.x)
        self.x0, self.y0 = xs[0], ys[0]; self.dx, self.dy = xs[1] - xs[0], ys[1] - ys[0]
        idx = lambda i, j: j * nx + i
        E = []; K = []
        for j in range(ny):
            for i in range(nx):
                if i + 1 < nx: E.append((idx(i, j), idx(i + 1, j))); K.append(1.0)
                if j + 1 < ny: E.append((idx(i, j), idx(i, j + 1))); K.append(1.0)
                if i + 1 < nx and j + 1 < ny:
                    E.append((idx(i, j), idx(i + 1, j + 1))); K.append(0.6)
                    E.append((idx(i + 1, j), idx(i, j + 1))); K.append(0.6)
                if i + 2 < nx: E.append((idx(i, j), idx(i + 2, j))); K.append(0.15)
                if j + 2 < ny: E.append((idx(i, j), idx(i, j + 2))); K.append(0.15)
        E = np.array(E, np.int64); self.ei, self.ej = E[:, 0], E[:, 1]; self.k = np.array(K)
        self.struct = self.k == 1.0
        self.Lr = np.linalg.norm(self.rest[self.ej] - self.rest[self.ei], axis=1)
        emap = {(int(a), int(b)): e for e, (a, b) in enumerate(E)}
        emap.update({(int(b), int(a)): e for e, (a, b) in enumerate(E)})
        T = []; TE = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a, b, c, d = idx(i, j), idx(i + 1, j), idx(i, j + 1), idx(i + 1, j + 1)
                T.append((a, b, d)); TE.append((emap[(a, b)], emap[(b, d)], emap[(a, d)]))
                T.append((a, d, c)); TE.append((emap[(a, d)], emap[(d, c)], emap[(c, a)]))
        self.tri = np.array(T, np.int64); self.tri_e = np.array(TE, np.int64)
        rr = np.linalg.norm(self.rest[:, :2] - self.c, axis=1) - self.R            # sector de cada arista que cruza la linea
        ri, rj = rr[self.ei], rr[self.ej]
        cross_ = (ri * rj <= 0) & ~((ri == 0) & (rj == 0))
        tt = np.where(cross_, ri / np.where(np.abs(ri - rj) > 1e-12, ri - rj, 1.0), 0.0)
        pc = self.rest[self.ei, :2] + (self.rest[self.ej, :2] - self.rest[self.ei, :2]) * tt[:, None]
        ang = np.arctan2(pc[:, 1] - self.c[1], pc[:, 0] - self.c[0]) % (2 * np.pi)
        self.sector = np.where(cross_, (ang / (2 * np.pi) * int(ns)).astype(np.int64) % int(ns), -1)
        self.w = np.ones(nx * ny)
        corners = [idx(0, 0), idx(nx - 1, 0), idx(0, ny - 1), idx(nx - 1, ny - 1)]
        pins = set(corners) | {idx(1, 0), idx(0, 1), idx(nx - 2, 0), idx(nx - 1, 1), idx(0, ny - 2), idx(1, ny - 1),
                               idx(nx - 2, ny - 1), idx(nx - 1, ny - 2)}
        self.pins = np.array(sorted(pins)); self.w[self.pins] = 0.0
        self.esquinas = np.array(corners)
        self.alive = np.ones(len(E), bool); self.tri_alive = np.ones(len(self.tri), bool)
        b = [idx(i, 0) for i in range(nx)] + [idx(nx - 1, j) for j in range(1, ny)] + \
            [idx(i, ny - 1) for i in range(nx - 2, -1, -1)] + [idx(0, j) for j in range(ny - 2, 0, -1)]
        self.borde = np.array(b)
        self.dormida = 99; self.cortes = 0

    def dentro(self, xy, margen=0.0):
        return (self.x0 - margen <= xy[0] <= self.x0 + self.dx * (self.nx - 1) + margen and
                self.y0 - margen <= xy[1] <= self.y0 + self.dy * (self.ny - 1) + margen)

    def cortar(self, sectores):
        m = np.isin(self.sector, np.asarray(list(sectores), np.int64)) & (self.sector >= 0) & self.alive
        if m.any():
            self.alive[m] = False
            self.tri_alive = self.alive[self.tri_e].all(1)
            self.dormida = 0; self.cortes += int(m.sum())

    def nodo_cercano(self, xy):
        d = np.hypot(self.x[:, 0] - xy[0], self.x[:, 1] - xy[1]); k = int(np.argmin(d))
        return k, float(d[k])

    def anillo(self, k, radio=None):
        radio = 1.6 * max(self.dx, self.dy) if radio is None else radio
        d = np.linalg.norm(self.x[:, :2] - self.x[k, :2], axis=1)
        sel = np.nonzero(d <= radio)[0]
        return sel[self.w[sel] > 0] if len(sel) else np.array([k])

    def estiramiento_nodos(self):
        e = self.alive & self.struct
        ln = np.linalg.norm(self.x[self.ej[e]] - self.x[self.ei[e]], axis=1) / self.Lr[e]
        n = len(self.x)
        s = np.bincount(self.ei[e], ln, n) + np.bincount(self.ej[e], ln, n)
        c = np.bincount(self.ei[e], None, n) + np.bincount(self.ej[e], None, n)
        return np.where(c > 0, s / np.maximum(c, 1), 1.0)

    def step(self, anclas=None, n=1):
        anclas = anclas or {}
        if not anclas and self.dormida >= 40:
            return False
        h = DT / self.SUB; N = len(self.x)
        w = self.w.copy(); fix = []
        for nodes, offs, tgt in anclas.values():
            w[nodes] = 0.0; fix.append((nodes, np.asarray(tgt, float)[None] + offs))
        e = self.alive; ei, ej, L, k = self.ei[e], self.ej[e], self.Lr[e], self.k[e]
        wi, wj = w[ei], w[ej]; ws = wi + wj; ok = ws > 0
        cnt = np.maximum(np.bincount(ei[ok], None, N) + np.bincount(ej[ok], None, N), 1.0)
        for _ in range(max(1, int(n)) * self.SUB):
            xp = self.x
            v = self.v * 0.96; v[w > 0, 2] -= GRAV * h
            p = xp + v * h
            for nodes, tp in fix:
                p[nodes] = tp
            p[self.pins] = self.rest[self.pins]
            for _it in range(self.ITERS):
                d = p[ej] - p[ei]; ln = np.linalg.norm(d, axis=1)
                nrm = d / np.maximum(ln, 1e-12)[:, None]
                s = np.where(ok, k * (ln - L) / np.maximum(ws, 1e-12), 0.0)
                dpi = (wi * s)[:, None] * nrm; dpj = -(wj * s)[:, None] * nrm
                acc = np.empty_like(p)
                for ax in range(3):
                    acc[:, ax] = np.bincount(ei, dpi[:, ax], N) + np.bincount(ej, dpj[:, ax], N)
                p += 1.5 * acc / cnt[:, None]
                for nodes, tp in fix:
                    p[nodes] = tp
                p[self.pins] = self.rest[self.pins]
            low = p[:, 2] < self.zc
            if low.any():
                p[low, 2] = self.zc
                p[low, :2] = xp[low, :2] + (p[low, :2] - xp[low, :2]) * 0.3
            self.v = (p - xp) / h; self.x = p
        vmax = float(np.abs(self.v).max())
        self.dormida = 0 if (anclas or vmax > 2e-3) else self.dormida + 1
        return True

    def mapa(self, xy):
        """Puntos en coordenadas de REPOSO (M,2) -> su posicion en la gasa deformada (bilineal en la rejilla)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        u = np.clip((xy[:, 0] - self.x0) / self.dx, 0, self.nx - 1 - 1e-9); vv = np.clip((xy[:, 1] - self.y0) / self.dy, 0, self.ny - 1 - 1e-9)
        i = u.astype(int); j = vv.astype(int); fu = (u - i)[:, None]; fv = (vv - j)[:, None]
        X = self.x; nx = self.nx
        a = X[j * nx + i]; b = X[j * nx + i + 1]; c = X[(j + 1) * nx + i]; d = X[(j + 1) * nx + i + 1]
        return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv

    def key(self):
        return (int(round(float(np.abs(self.x - self.rest).sum()) / 3e-4)), int(self.alive.sum()), self.dormida >= 40)

    def draw(self, img, proj, rgba, base=(214.0, 226.0, 232.0)):
        import cv2
        X = self.x
        px, _ = proj(X)
        if px is None:
            return False
        G = X[self.borde].copy(); G[:, 2] = self.z0
        pg, _ = proj(G)
        lift = float(X[:, 2].max() - self.zc)
        if pg is not None and lift > 0.001:
            sombra(img, pg, rgba, alpha=float(np.clip(lift * 12, 0.05, 0.3)))
        T = self.tri; Pt = px[T]
        nrm = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-15)[:, None]
        nrm *= np.where(nrm[:, 2:3] < 0, -1.0, 1.0)
        st = self.estiramiento_nodos()[T].mean(1)
        e = np.clip((st - 1.0) / 0.12, 0.0, 1.0)[:, None]
        b = np.asarray(base, float)[None] * (1 - e) + np.array([[250.0, 238.0, 222.0]]) * e      # tensa: mas clara/brillante
        cols = b * (0.55 + 0.45 * np.clip(nrm @ LUZ, 0, 1))[:, None] / max(0.55 + 0.45 * float(LUZ[2]), 1e-6)
        dead = ~self.tri_alive
        fill_translucido(img, Pt[self.tri_alive], cols[self.tri_alive], rgba, self.opacidad, q=5)
        for t in np.nonzero(dead)[0]:                                 # hueco de la incision: se ve el fondo con algo de sombra
            sombra(img, Pt[t], rgba, alpha=0.22)
        cv2.polylines(img, [np.round(px[self.borde]).astype(np.int32).reshape(-1, 1, 2)], True, _bgr((150, 160, 165), rgba), 1, cv2.LINE_AA)
        for k in self.esquinas:                                       # pinzas de las esquinas
            cv2.circle(img, tuple(np.round(px[k]).astype(int)), 3, _bgr((90, 90, 95), rgba), -1, cv2.LINE_AA)
        return True
