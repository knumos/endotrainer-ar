"""1.3.59: dos ejercicios nuevos sobre la base de drills (entrenamiento.Drill, motor 'drill'), inspirados en LapSim.

  drill_recorrer_intestino  Recorrer intestino (LapSim «Handling Intestines»): asa intestinal BLANDA (CurveXPBD, el solver 1D
                            de la 1.3.51) tendida en serpentina sobre la almohadilla y unida a un MESENTERIO amarillo (resorte
                            hacia su sitio + longitud maxima de mesenterio). Banda amarilla de INICIO y banda verde de META a
                            'largo_objetivo_cm' (40 cm por defecto en residente) medidos sobre el intestino. Se recorre mano
                            sobre mano: cada agarre nuevo debe ir POR DELANTE del anterior y a <= 'paso_max_mm' (saltar tramos
                            = error), alternando las pinzas. Las asas soltadas caen con gravedad amortiguada. El informe da la
                            distancia REAL recorrida (cm) y el paso medio entre agarres.
  drill_cateter             Insercion de cateter (LapSim «Catheter Insertion»): conducto tubular tipo cistico (VasoBlando de la
                            1.3.58, extremos empotrados). 1) Incision con la TIJERA (tijeretazo real: ABRIR sobre el conducto
                            dentro de la zona marcada y CERRAR, como el corte de la 1.3.58). 2) Tomar el cateter (varilla
                            CurveXPBD fina), meter la punta por la incision y avanzarlo 'insercion_mm' dentro del conducto (se
                            mide con la longitud de cateter que queda fuera). 3) Fijarlo con un LAZO (endoloop): llevar el lazo
                            sobre el conducto, encima del tramo con cateter, y soltarlo: se cierra y fija el cateter.
Metricas uniformes como los drills de 1.3.51-1.3.53 (economia, colisiones, tension, salidas de campo). Sin pinza virtual: solo
se dibujan los objetos (intestino, conducto, cateter, lazo). Paso fijo DT = 1/60 s (constante protegida) con subpasos internos;
los cuerpos 'duermen' cuando nada los toca. Sin columnas CSV nuevas (los datos van en el informe JSON). Valores APROXIMADOS."""
import math

import numpy as np

from .blandos_drill import GRAV, VasoBlando, _bgr, fill_translucido, punto_rayo, sombra
from .curve_xpbd import CurveXPBD, straight_curve
from .drills_v1351 import _UniformMixin
from .entrenamiento import CLOSED, COL, HAND_TXT, HANDS, OPEN, Drill, _f, _truthy

DT = 1.0 / 60.0
COL_INTESTINO = (150, 165, 225)        # BGR rosado
COL_INTESTINO_BORDE = (90, 100, 165)
COL_MESENTERIO = (60, 200, 245)        # BGR amarillo graso
COL_INICIO = (0, 220, 255)             # banda amarilla
COL_META = (70, 210, 70)               # banda verde
COL_RECORRIDO = (120, 200, 255)
COL_CONDUCTO = (150, 200, 175)         # BGR verde palido (cistico)
COL_CONDUCTO_BORDE = (90, 140, 115)
COL_CATETER = (235, 235, 240)
COL_CATETER_MARCA = (200, 120, 40)
COL_LAZO = (170, 210, 230)
COL_INCISION = (40, 40, 120)


def _unit(v, fb=(1.0, 0.0, 0.0)):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.asarray(fb, float)


def _xy_tool(tl, z):
    """Punto de la punta a la altura z: el RAYO de camara de la punta real (1.3.56) si lo hay; si no, su (x, y)."""
    return punto_rayo(tl, z)


def serpentina(fx, fy, largo, r, margen=0.1):
    """Linea media en serpentina (N, 2) que cabe en el campo (fx x fy) con 'largo' metros de longitud total. Filas
    horizontales unidas por medias vueltas; las filas se reparten en altura y el radio de vuelta es la mitad del paso."""
    x0, x1 = margen * fx, (1 - margen) * fx
    y0, y1 = 0.14 * fy, 0.86 * fy
    for nf in range(2, 12):
        paso = (y1 - y0) / (nf - 1)
        if paso < 2.6 * r:
            break
        rv = paso / 2.0
        fila = (x1 - x0) - 2 * rv
        if nf * fila + (nf - 1) * math.pi * rv >= largo:
            break
    pts = []
    for i in range(nf):
        y = y0 + i * paso
        xa, xb = (x0 + rv, x1 - rv) if i % 2 == 0 else (x1 - rv, x0 + rv)
        pts.append(np.array([xa, y])); pts.append(np.array([xb, y]))
        if i < nf - 1:
            cx = xb; cy = y + rv; sg = 1.0 if i % 2 == 0 else -1.0
            for a in np.linspace(-math.pi / 2, math.pi / 2, 9)[1:-1]:
                pts.append(np.array([cx + sg * rv * math.cos(a), cy + rv * math.sin(a)]))
    P = np.array(pts)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1); arc = np.r_[0.0, np.cumsum(seg)]
    if arc[-1] < largo:                                   # no cabe: se usa todo lo que hay (largo efectivo menor)
        largo = float(arc[-1])
    return P, arc, float(largo)


def remuestrear(P, arc, largo, n):
    s = np.linspace(0.0, largo, n)
    return np.stack([np.interp(s, arc, P[:, 0]), np.interp(s, arc, P[:, 1])], 1)


# ------------------------------------------------------------------------------------------------ intestino blando
class IntestinoBlando:
    """Asa intestinal sobre CurveXPBD (sin nodos fijos): gravedad amortiguada y suelo (la almohadilla); el MESENTERIO es un
    resorte hacia la posicion de reposo (retorno) mas una longitud maxima (mesenterio_m) desde la raiz: el asa se puede
    levantar y desplazar pero vuelve a su sitio al soltarla. anclas {mano: (nodo, pos)} = pinzas que la sujetan."""

    def __init__(self, P2, z0, r=0.0035, retorno=0.03, mesenterio_m=0.025, flexion=5e-4, raiz_m=0.006):
        self.r = float(r); self.z0 = float(z0); self.zc = self.z0 + self.r
        P = np.c_[P2, np.full(len(P2), self.zc)]
        self.n = len(P)
        self.cur = CurveXPBD(P, r_hilo=self.r, masa_total=0.02, substeps=8, compliance_dist=1e-5, compliance_bend=float(flexion),
                             gravity=(0.0, 0.0, -GRAV), damping=0.10, z_suelo=self.zc, self_collision=False, friccion=0.3,
                             iters=1, lra=False)
        self.cur.substeps = 4                      # 4 subpasos bastan (coste /2), como VasoBlando
        self.rest = P.copy(); self.ret = float(np.clip(retorno, 0.0, 0.5)); self.mes = float(mesenterio_m)
        self.arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        self.L = float(self.arc[-1])
        t = np.gradient(P[:, :2], axis=0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
        self.nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        self.raiz = P[:, :2] + self.nrm * float(raiz_m)        # linea de insercion del mesenterio (en la almohadilla)
        self._dyn = set(); self.dormido = 99; self.tirantez = 0.0

    def cercano(self, xy):
        """(arco s en m sobre el asa en REPOSO, distancia en el plano al asa DEFORMADA, nodo)."""
        A = self.cur.x[:-1, :2]; B = self.cur.x[1:, :2]; AB = B - A
        q = np.asarray(xy, float)[:2]
        t = np.clip(((q[None] - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-18), 0.0, 1.0)
        Pp = A + AB * t[:, None]; d = np.linalg.norm(Pp - q[None], axis=1)
        i = int(np.argmin(d)); s = float(self.arc[i] + t[i] * (self.arc[i + 1] - self.arc[i]))
        return s, float(d[i]), int(i if t[i] < 0.5 else i + 1)

    def punto(self, s):
        return np.array([np.interp(s, self.arc, self.cur.x[:, k]) for k in range(3)])

    def tangente(self, s):
        i = int(np.clip(np.searchsorted(self.arc, s) - 1, 0, self.n - 2))
        return _unit((self.cur.x[i + 1] - self.cur.x[i])[:2], (1.0, 0.0))

    def step(self, anclas=None, n=1):
        anclas = anclas or {}
        if not anclas and self.dormido >= 30:
            return False
        want = {int(k) for k, _ in anclas.values()}
        for k in list(self._dyn - want):
            self.cur.unpin(k)
        self._dyn = want
        for k, pos in anclas.values():
            self.cur.set_anchor(int(k), pos)
        tir = 0.0
        for _ in range(max(1, int(n))):
            self.cur.step(DT)
            x = self.cur.x; free = self.cur.w > 0
            x[free] += self.ret * (self.rest[free] - x[free]) * np.array([1.0, 1.0, 0.35])   # mesenterio: vuelve a su sitio
            d = x[:, :2] - self.raiz; ln = np.linalg.norm(np.c_[d, x[:, 2] - self.z0], axis=1)
            over = free & (ln > self.mes)
            if over.any():                                                               # no se aleja mas que el mesenterio
                f = (self.mes / ln[over])[:, None]
                x[over, :2] = self.raiz[over] + d[over] * f; x[over, 2] = self.z0 + (x[over, 2] - self.z0) * f[:, 0]
            if anclas:
                tir = max(tir, float((ln[list(want)] / self.mes).max()) if want else 0.0)
        self.tirantez = tir
        vmax = float(np.abs(self.cur.v).max()); dev = float(np.abs(self.cur.x - self.rest).max())
        self.dormido = 0 if (anclas or vmax > 2e-3) else self.dormido + 1
        if self.dormido >= 30 and dev < 3e-4:
            self.cur.x[:] = self.rest; self.cur.v[:] = 0
        return True

    def key(self):
        return (int(round(float(np.abs(self.cur.x - self.rest).sum()) / 3e-4)), self.dormido >= 30)

    def draw(self, img, proj, rgba, tramos=(), alto=None):
        """Mesenterio (amarillo translucido, de la raiz al asa), sombra, cuerpo con brillo y bandas [(s0, s1, color)]."""
        import cv2
        X = self.cur.x
        px, ppm = proj(X)
        if px is None:
            return None
        G = np.c_[self.raiz, np.full(self.n, self.z0)]
        pg, _ = proj(G)
        if pg is not None:                                         # mesenterio: cuadrilateros raiz(i..i+1) -> asa(i..i+1)
            tris = []
            for i in range(self.n - 1):
                q = np.array([pg[i], pg[i + 1], px[i + 1], px[i]])
                tris += [q[[0, 1, 2]], q[[0, 2, 3]]]
            fill_translucido(img, np.array(tris), np.tile(np.asarray(COL_MESENTERIO, float), (len(tris), 1)), rgba, 0.55)
        Gs = X.copy(); Gs[:, 2] = self.z0
        ps, pps = proj(Gs)
        t = np.gradient(px, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        nn = np.stack([-t[:, 1], t[:, 0]], 1)
        if ps is not None:
            ts = np.gradient(ps, axis=0); ts /= np.maximum(np.linalg.norm(ts, axis=1), 1e-9)[:, None]
            ns = np.stack([-ts[:, 1], ts[:, 0]], 1); rs = (self.r * 1.1 * pps)[:, None]
            lev = np.clip((X[:, 2] - self.zc) / 0.01, 0, 1)
            if float(lev.max()) > 0.05:
                sombra(img, np.vstack([ps + ns * rs, (ps - ns * rs)[::-1]]), rgba, alpha=0.25)
        rp = (self.r * ppm)[:, None]
        poly = np.vstack([px + nn * rp, (px - nn * rp)[::-1]])
        cv2.fillPoly(img, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], _bgr(COL_INTESTINO_BORDE, rgba), cv2.LINE_AA)
        inner = np.vstack([px + nn * rp * 0.78, (px - nn * rp * 0.78)[::-1]])
        cv2.fillPoly(img, [np.round(inner).astype(np.int32).reshape(-1, 1, 2)], _bgr(COL_INTESTINO, rgba), cv2.LINE_AA)
        for s0, s1, col in tramos:                                  # bandas (inicio, meta, tramo recorrido)
            m = (self.arc >= s0) & (self.arc <= s1)
            idx = np.nonzero(m)[0]
            if len(idx) == 0:
                k = int(np.argmin(np.abs(self.arc - 0.5 * (s0 + s1)))); idx = np.array([max(0, k - 1), min(self.n - 1, k + 1)])
            elif len(idx) == 1:
                idx = np.array([max(0, idx[0] - 1), min(self.n - 1, idx[0] + 1)])
            q = np.vstack([px[idx] + nn[idx] * rp[idx] * 0.9, (px[idx] - nn[idx] * rp[idx] * 0.9)[::-1]])
            cv2.fillPoly(img, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], _bgr(col, rgba), cv2.LINE_AA)
        hl = px - nn * rp * 0.35
        th = max(1, int(round(float(np.mean(rp)) * 0.25)))
        cv2.polylines(img, [np.round(hl).astype(np.int32).reshape(-1, 1, 2)], False,
                      _bgr(np.asarray(COL_INTESTINO, float) * 0.4 + 150, rgba), th, cv2.LINE_AA)
        return px


class _Sub:
    """Proyeccion desplazada al recuadro (x0, y0): dibujar en una ROI con la misma camara."""

    def __init__(self, proj, x0, y0):
        self.proj, self.o = proj, np.array([x0, y0], float)

    def __call__(self, P):
        px, ppm = self.proj(P)
        return (None, None) if px is None else (px - self.o, ppm)


class RecorrerIntestinoDrill(_UniformMixin, Drill):
    """Recorrer intestino mano sobre mano desde la banda amarilla (INICIO) hasta la verde (META)."""
    usa_eje_pinza = True
    usa_hide_ui = True
    tension_a_metricas = True

    def _setup(self):
        p = self.p
        self.hide_ui = bool(self.__dict__.get("hide_ui", False))
        self.objetivo = float(np.clip(_f(p.get("largo_objetivo_cm"), 40.0), 10.0, 60.0)) / 100.0
        self.r = float(np.clip(_f(p.get("radio_intestino_mm"), 3.5), 2.0, 6.0)) / 1000.0
        self.paso_max = float(np.clip(_f(p.get("paso_max_mm"), 50.0), 15.0, 150.0)) / 1000.0
        self.tol = float(np.clip(_f(p.get("tolerancia_mm"), 4.0), 1.0, 12.0)) / 1000.0
        self.banda = float(np.clip(_f(p.get("banda_mm"), 10.0), 4.0, 30.0)) / 1000.0
        self.alternar = _truthy(p.get("alternar_obligatorio", False))
        self.gracia_suelta = float(np.clip(_f(p.get("gracia_suelta_s"), 0.6), 0.1, 5.0))
        self.suelta_error = _truthy(p.get("suelta_es_error", False))
        self.alt_max = float(np.clip(_f(p.get("altura_max_mm"), 25.0), 0.0, 60.0)) / 1000.0
        self.opacidad = float(np.clip(_f(p.get("intestino_opacidad"), 0.8), 0.2, 1.0))   # translucido: se ven las pinzas reales
        inicio = float(np.clip(_f(p.get("inicio_cm"), 3.0), 1.0, 10.0)) / 100.0
        largo = inicio + self.objetivo + 0.04
        P, arc, largo = serpentina(self.fx, self.fy, largo, self.r)
        n = int(np.clip(round(largo / 0.008), 24, 90))
        self.intestino = IntestinoBlando(remuestrear(P, arc, largo, n), self.z0, self.r,
                                         retorno=_f(p.get("mesenterio_retorno"), 0.03),
                                         mesenterio_m=float(np.clip(_f(p.get("mesenterio_mm"), 25.0), 8.0, 60.0)) / 1000.0)
        L = self.intestino.L
        self.s_ini = min(inicio, 0.3 * L)
        self.s_meta = min(self.s_ini + self.objetivo, L - 0.5 * self.banda)
        self.objetivo_real = self.s_meta - self.s_ini       # si el campo no da para todo el largo pedido
        self.agarre = {}                                   # mano -> {"k": nodo, "s": arco, "z": altura suavizada}
        self._jaw_prev = {}
        self.empezado = False; self.s_max = None; self.ultima_mano = None
        self.n_agarres = 0; self.pasos = []; self.saltos = 0; self.misma_mano = 0; self.sueltas = 0
        self._sin_agarre_t = None; self._suelta_contada = False
        self.traccion_eventos = 0; self.tension_excesiva = False; self._t_tension = -1e9

    # -- progreso
    def recorrido(self):
        return 0.0 if self.s_max is None else max(0.0, self.s_max - self.s_ini)

    def total(self):
        return 100

    def done(self):
        return int(math.floor(100.0 * min(1.0, self.recorrido() / max(self.objetivo_real, 1e-6))))

    def completed(self):
        return self.s_max is not None and self.s_max >= self.s_meta - 0.5 * self.banda

    def progress_label(self):
        return f"Recorrido {100 * self.recorrido():.1f}/{100 * self.objetivo_real:.0f} cm"

    def instruction(self):
        if not self.empezado:
            return "toma el intestino en la banda AMARILLA (inicio) y recórrelo mano sobre mano hasta la banda VERDE"
        sig = "la otra pinza" if self.ultima_mano in HANDS else "una pinza"
        return (f"mano sobre mano: toma con {sig} un poco más adelante (≤ {1000 * self.paso_max:.0f} mm) y suelta la de atrás · "
                f"{100 * self.recorrido():.1f}/{100 * self.objetivo_real:.0f} cm")

    # -- logica
    def _update(self, now, tools):
        I = self.intestino; ztol = float(self.p.get("z_tol_mm", 12)) / 1000.0
        for h in [h for h in self.agarre if h not in tools]:
            self.agarre.pop(h); self.version += 1
        for h, tl in tools.items():
            jaw = tl.get("jaw"); prev = self._jaw_prev.get(h)
            if jaw is not None:
                self._jaw_prev[h] = jaw
            if jaw == OPEN and h in self.agarre:
                self.agarre.pop(h); self.version += 1; continue
            if not (jaw == CLOSED and prev == OPEN) or h in self.agarre:
                continue
            low = (float(tl["pos"][2]) - self.z0) <= ztol
            q = _xy_tool(tl, I.zc)
            s, d, k = I.cercano(q[:2])
            if not low or d > self.r + self.tol:
                continue
            self._agarrar(h, s, k, now)
        self._suelta(now)

    def _agarrar(self, h, s, k, now):
        if not self.empezado:
            if abs(s - self.s_ini) > 0.5 * self.banda + self.tol:
                self._say("Empieza en la banda AMARILLA (inicio)", now)
                return
            self.empezado = True; self.s_max = s; self.ultima_mano = h
            self.agarre[h] = {"k": k, "s": s, "z": 0.0}; self.n_agarres += 1; self.version += 1
            return
        ds = s - self.s_max
        if ds > self.paso_max:
            self.saltos += 1
            self._error("salto", now, "Error: salto demasiado largo; toma el intestino más cerca de la otra pinza")
            return
        if self.ultima_mano == h and ds > 0.25 * self.paso_max and len(self.agarre) == 0:
            self.misma_mano += 1
            if self.alternar:
                self._error("misma_mano", now, "Error: alterna las pinzas (mano sobre mano)")
            else:
                self._say("Alterna las pinzas: mano sobre mano", now)
        self.agarre[h] = {"k": k, "s": s, "z": 0.0}; self.n_agarres += 1; self.version += 1
        if ds > 0:
            self.pasos.append(ds); self.s_max = s; self.prec.append(0.0)
        self.ultima_mano = h

    def _suelta(self, now):
        """Las dos pinzas sueltan el intestino a mitad del recorrido mas de gracia_suelta_s = 'suelta' (metrica; error si
        suelta_es_error). El asa cae (gravedad) pero el recorrido hecho se conserva."""
        if not self.empezado or self.t_fin is not None or self.completed():
            self._sin_agarre_t = None; return
        if self.agarre:
            self._sin_agarre_t = None; self._suelta_contada = False; return
        if self._sin_agarre_t is None:
            self._sin_agarre_t = now
        elif not self._suelta_contada and now - self._sin_agarre_t >= self.gracia_suelta:
            self._suelta_contada = True; self.sueltas += 1
            if self.suelta_es_error:
                self._error("intestino_suelto", now, "Error: soltaste el intestino con las dos pinzas")
            else:
                self._say("Mantén siempre una pinza en el intestino", now)

    @property
    def suelta_es_error(self):
        return self.suelta_error

    def _fisica(self, now, tools, n):
        I = self.intestino; anclas = {}
        for h, g in self.agarre.items():
            tl = tools.get(h)
            if not tl:
                continue
            hz = float(np.clip(float(tl["pos"][2]) - self.z0, 0.0, self.alt_max))
            g["z"] += 0.35 * (hz - g["z"])                         # altura monocular suavizada (ruidosa)
            anclas[h] = (g["k"], _xy_tool(tl, I.zc + g["z"]))
        moved = I.step(anclas, n)
        tens = bool(anclas) and I.tirantez >= 0.98
        if tens and not self.tension_excesiva and now - self._t_tension >= 2.0:
            self._t_tension = now; self.traccion_eventos += 1
            self._say("Cuidado: tracción excesiva del mesenterio", now, True)
        self.tension_excesiva = tens
        return moved

    def report(self):
        r = super().report()
        r.update(distancia_real_cm=round(100 * self.recorrido(), 1), distancia_objetivo_cm=round(100 * self.objetivo_real, 1),
                 largo_pedido_cm=round(100 * self.objetivo, 1), agarres=int(self.n_agarres),
                 paso_medio_mm=None if not self.pasos else round(1000 * float(np.mean(self.pasos)), 1),
                 saltos=int(self.saltos), misma_mano=int(self.misma_mano), sueltas=int(self.sueltas),
                 traccion_excesiva_eventos=int(self.traccion_eventos))
        return r

    def metricas_extra(self):
        return {}

    def _needs_tools(self):
        return False

    def _dyn_key(self):
        return (self.intestino.key(), tuple(sorted(self.agarre)), None if self.s_max is None else int(self.s_max * 1000), self.hide_ui)

    def draw(self, img, proj, rgba=False):
        """La capa del drill va encima de la camara SIN oclusor (1.3.58): el intestino es grande, asi que se compone
        translucido (intestino_opacidad 0,8) para no tapar las pinzas reales; solo se mezcla el recuadro que ocupa."""
        a = self.opacidad
        if a >= 0.999:
            return self._draw(img, proj, rgba)
        I = self.intestino
        px, _ = proj(np.vstack([I.cur.x, np.c_[I.raiz, np.full(I.n, self.z0)]]))
        if px is None:
            return None
        H, W = img.shape[:2]; m = 40
        x0, y0 = np.maximum(np.floor(px.min(0)).astype(int) - m, 0); x1, y1 = np.minimum(np.ceil(px.max(0)).astype(int) + m, (W, H))
        if x1 <= x0 or y1 <= y0:
            return None
        roi = img[y0:y1, x0:x1]; base = roi.copy()
        sub = _Sub(proj, x0, y0)
        self._draw(roi, sub, rgba)
        ch = np.any(roi != base, axis=2)
        roi[ch] = np.clip(roi[ch].astype(np.float32) * a + base[ch].astype(np.float32) * (1.0 - a) + 0.5, 0, 255).astype(np.uint8)
        return True

    def _draw(self, img, proj, rgba=False):
        I = self.intestino; hb = 0.5 * self.banda
        tramos = []
        if self.s_max is not None:
            tramos.append((self.s_ini, self.s_max, COL_RECORRIDO))
        tramos += [(self.s_ini - hb, self.s_ini + hb, COL_INICIO), (self.s_meta - hb, self.s_meta + hb, COL_META)]
        if I.draw(img, proj, rgba, tramos) is None:
            return
        for h, g in self.agarre.items():                      # punto sujeto (sin pinza virtual): anillo del color de la mano
            c = I.cur.x[g["k"]]
            self._ring3(img, proj, c, 1.5 * self.r, COL[h], rgba)
        if not self.hide_ui:
            self._etiqueta(img, proj, I.punto(self.s_ini), "INICIO", COL_INICIO, rgba)
            self._etiqueta(img, proj, I.punto(self.s_meta), "META", COL_META, rgba)
            if self.empezado and not self.completed() and self.s_max is not None:     # guia: siguiente zona de agarre
                a, b = self.s_max + 0.3 * self.paso_max, min(self.s_max + self.paso_max, I.L)
                for s in np.linspace(a, b, 4):
                    self._ring3(img, proj, I.punto(s), 1.25 * self.r, (230, 230, 230), rgba, th=1)

    def _ring3(self, img, proj, c, r, col, rgba, th=2):
        import cv2
        a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        P = np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(20, c[2] + self.r * 0.6)], 1)
        px, _ = proj(P)
        if px is not None:
            cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, self._c(col, rgba), th, cv2.LINE_AA)

    def _etiqueta(self, img, proj, c, txt, col, rgba):
        import cv2
        px, _ = proj(np.asarray(c, float)[None] + np.array([[0.0, -2.2 * self.r, 0.002]]))
        if px is None:
            return
        x, y = int(px[0, 0]), int(px[0, 1])
        (tw, th_), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(img, txt, (x - tw // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self._c((20, 20, 20), rgba), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (x - tw // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self._c(col, rgba), 1, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------------ cateter
class Cateter:
    """Cateter fino (CurveXPBD rigido a la flexion, libre sobre la almohadilla). Dentro del conducto los nodos del tramo
    insertado se colocan sobre la linea media del conducto (cinematicos): el cateter queda guiado por la luz."""

    def __init__(self, base_xy, dir_xy, z0, largo=0.07, r=0.0009, n=20):
        self.r = float(r); self.z0 = float(z0); self.zc = self.z0 + self.r
        b = np.array([base_xy[0], base_xy[1], self.zc]); dd = np.array([dir_xy[0], dir_xy[1], 0.0]); dd = _unit(dd)
        P = straight_curve(b, b + dd * largo, n)
        self.cur = CurveXPBD(P, r_hilo=self.r, masa_total=0.004, substeps=8, compliance_dist=0.0, compliance_bend=2e-7,
                             gravity=(0.0, 0.0, -GRAV), damping=0.15, z_suelo=self.zc, self_collision=False, friccion=0.15,
                             iters=2, lra=False)
        self.cur.substeps = 4
        self.n = n; self.arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; self.L = float(self.arc[-1])
        self.home = P.copy(); self._dyn = set(); self.dormido = 99

    @property
    def punta(self):
        return self.cur.x[-1]

    def cercano(self, xy):
        d = np.hypot(self.cur.x[:, 0] - xy[0], self.cur.x[:, 1] - xy[1])
        k = int(np.argmin(d))
        return k, float(d[k])

    def direccion(self, k):
        """Tangente (horizontal) del cateter en el nodo k, hacia la punta."""
        i0, i1 = max(0, k - 1), min(self.n - 1, k + 1)
        t = self.cur.x[i1] - self.cur.x[i0]; t[2] = 0.0
        return _unit(t)

    def step(self, anclas=None, dentro=None, n=1):
        """dentro = (puntos (m,3) de la linea media del conducto ya ocupada por el cateter, desde la punta) o None."""
        anclas = anclas or {}
        if not anclas and dentro is None and self.dormido >= 30:
            return False
        want = {int(k) for k, _ in anclas.values()}
        kin = set()
        if dentro is not None:
            kin = set(range(self.n - len(dentro), self.n))
        for k in list(self._dyn - want - kin):
            self.cur.unpin(k)
        for k, pos in anclas.values():
            self.cur.set_anchor(int(k), pos)
        if dentro is not None:
            for j, p in enumerate(dentro):
                self.cur.set_anchor(self.n - 1 - j, p)
        self._dyn = want | kin
        for _ in range(max(1, int(n))):
            self.cur.step(DT)
        vmax = float(np.abs(self.cur.v).max())
        self.dormido = 0 if (anclas or vmax > 2e-3) else self.dormido + 1
        return True

    def key(self):
        return int(round(float(np.abs(self.cur.x - self.home).sum()) / 3e-4))


class CateterDrill(_UniformMixin, Drill):
    """Incision con tijera en el conducto, insercion del cateter y fijacion con lazo."""
    usa_eje_pinza = True
    usa_hide_ui = True
    tension_a_metricas = True
    FASES = ("incision", "cateter", "lazo", "fin")

    def _setup(self):
        p = self.p
        self.hide_ui = bool(self.__dict__.get("hide_ui", False))
        self.a = self.xy(0.10, 0.42); self.b = self.xy(0.90, 0.42)
        self.r_c = float(np.clip(_f(p.get("radio_conducto_mm"), 3.0), 1.5, 6.0)) / 1000.0
        self.tol = float(np.clip(_f(p.get("tolerancia_mm"), 4.0), 1.0, 10.0)) / 1000.0
        self.zona_s = float(np.clip(_f(p.get("zona_incision"), 0.38), 0.15, 0.6))
        self.zona_w = float(np.clip(_f(p.get("ancho_zona_mm"), 10.0), 4.0, 30.0)) / 1000.0
        self.largo_inc = float(np.clip(_f(p.get("largo_incision_mm"), 3.0), 1.0, 8.0)) / 1000.0
        self.inser = float(np.clip(_f(p.get("insercion_mm"), 10.0), 3.0, 30.0)) / 1000.0
        self.mano_tijera = str(p.get("mano_tijera", "derecha")).strip().lower()
        self.alt_max = float(np.clip(_f(p.get("altura_max_mm"), 15.0), 0.0, 40.0)) / 1000.0
        self.est_max = float(np.clip(_f(p.get("conducto_estiramiento_max"), 1.35), 1.05, 3.0))
        self.conducto = VasoBlando(self.a, self.b, self.z0, self.r_c, n=30, flexion=_f(p.get("conducto_flexion"), 2e-4),
                                   retorno=_f(p.get("conducto_retorno"), 0.05))
        self.Lc = self.conducto.L
        self.cat = Cateter(self.xy(0.22, 0.80), (1.0, -0.05), self.z0, largo=float(np.clip(_f(p.get("largo_cateter_mm"), 60.0),
                                                                                        30.0, 90.0)) / 1000.0)
        self.r_lazo = float(np.clip(_f(p.get("radio_lazo_mm"), 6.0), 3.0, 12.0)) / 1000.0
        self.lazo_home = self.xy(0.78, 0.80)
        self.lazo = {"c": self.p3(self.lazo_home, 0.0005), "by": None, "puesto": None, "cierre": 0.0, "off": np.zeros(3)}
        self.fase = "incision"
        self.inc = None                  # {"s": fraccion, "prog": 0..1, "ok": bool}
        self._snip = {}; self._jaw_prev = {}
        self.cat_by = None; self.cat_k = None; self.cat_z = 0.0
        self.dentro = False; self.prof = 0.0; self.prof_max = 0.0
        self.duct_by = {}                # mano que sujeta el conducto -> {"k", "z"}
        self.tension_excesiva = False; self._t_tension = -1e9; self.estiramiento = 1.0
        self.tijeretazos = 0; self.t_fase = {}

    # -- progreso
    def total(self):
        return 3

    def done(self):
        return self.FASES.index(self.fase)

    def progress_label(self):
        return {"incision": "1/3 incisión", "cateter": f"2/3 catéter {1000 * self.prof:.0f}/{1000 * self.inser:.0f} mm",
                "lazo": "3/3 lazo", "fin": "Catéter fijado"}[self.fase]

    def es_tijera(self, h):
        roles = {k: (tl or {}).get("role") for k, tl in (self.tools or {}).items()}
        if roles.get(h) == "tijera":
            return True
        if any(r == "tijera" for k, r in roles.items() if k != h):
            return False
        m = self.mano_tijera
        if m in ("cualquiera", "ambas", "any"):
            return True
        return h == (m if m in HANDS else "derecha")

    def instruction(self):
        if self.fase == "incision":
            mt = self.mano_tijera if self.mano_tijera in HANDS else "derecha"
            return (f"incisión: con la tijera (pinza {HAND_TXT[mt]}) ÁBRELA sobre el conducto en la zona marcada y CIÉRRALA · "
                    "la otra pinza puede sujetar el conducto")
        if self.fase == "cateter":
            if self.dentro:
                return f"avanza el catéter dentro del conducto: {1000 * self.prof:.0f}/{1000 * self.inser:.0f} mm"
            return "toma el catéter cerca de la punta y mételo por la incisión, siguiendo el conducto"
        if self.fase == "lazo":
            return "toma el lazo, pásalo sobre el conducto ENCIMA del tramo con catéter y suéltalo para fijarlo"
        return "Completado"

    # -- geometria
    def _s_inc_m(self):
        return self.inc["s"] * self.Lc

    def _punto_s(self, s_m):
        return self.conducto.punto(float(np.clip(s_m / self.Lc, 0.0, 1.0)))

    def _dir_ins(self):
        return 1.0                       # el cateter avanza hacia el extremo 'b' (via biliar)

    def _linea_dentro(self, prof):
        """Puntos de la luz ocupados por el cateter (desde la PUNTA hacia la incision), separados como sus nodos."""
        if prof <= 1e-4:
            return None
        h = self.cat.L / (self.cat.n - 1); m = int(min(self.cat.n - 2, math.floor(prof / h) + 1))
        s0 = self._s_inc_m()
        return np.array([self._punto_s(s0 + self._dir_ins() * (prof - j * h)) for j in range(m)])

    # -- logica
    def _update(self, now, tools):
        ztol = float(self.p.get("z_tol_mm", 12)) / 1000.0
        V = self.conducto
        for h in [h for h in self.duct_by if h not in tools]:
            self.duct_by.pop(h)
        if self.cat_by is not None and self.cat_by not in tools:
            self.cat_by = None; self.version += 1
        if self.lazo["by"] is not None and self.lazo["by"] not in tools:
            self.lazo["by"] = None; self.version += 1
        for h, tl in tools.items():
            jaw = tl.get("jaw"); prev = self._jaw_prev.get(h)
            if jaw is not None:
                self._jaw_prev[h] = jaw
            low = (float(tl["pos"][2]) - self.z0) <= ztol
            q = _xy_tool(tl, V.zc)
            if self.fase == "incision" and self.es_tijera(h):
                self._tijera(h, tl, q, jaw, low, now)
                continue
            if jaw == OPEN:
                if h in self.duct_by:
                    self.duct_by.pop(h); self.version += 1
                if self.cat_by == h:
                    self.cat_by = None; self.version += 1
                if self.lazo["by"] == h:
                    self._soltar_lazo(now)
                continue
            if not (jaw == CLOSED and prev == OPEN) or not low:
                continue
            if h in self.duct_by or self.cat_by == h or self.lazo["by"] == h:
                continue
            kc, dc = self.cat.cercano(q[:2])
            dl = float(np.hypot(*(self.lazo["c"][:2] - q[:2]))) if self.lazo["puesto"] is None else 9.0
            s_, dv, kv = V.cercano(q[:2])
            if self.fase != "fin" and dc <= self.tol + self.cat.r and self.cat_by is None:
                self.cat_by = h; self.cat_k = kc; self.cat_z = 0.0; self.version += 1
                self.cat_dir = self.cat.direccion(kc)       # agarre rigido: el cateter conserva su orientacion en la mordaza
            elif self.fase in ("cateter", "lazo") and dl <= self.r_lazo + self.tol and self.lazo["by"] is None:
                self.lazo["by"] = h; self.lazo["off"] = self.lazo["c"] - np.array([q[0], q[1], self.lazo["c"][2]]); self.version += 1
            elif dv <= self.r_c + self.tol:
                self.duct_by[h] = {"k": kv, "z": 0.0}; self.version += 1
        if self.fase in ("cateter", "lazo"):
            self._cateter(now, tools)

    def _tijera(self, h, tl, q, jaw, low, now):
        """Tijeretazo real (1.3.58): ABRIR (cierre medido <= 0,35) con las hojas sobre el conducto y CERRAR; la incision crece
        con el cierre. Fuera de la zona marcada = error (hay que repetir dentro)."""
        st = self._snip.setdefault(h, {"armed": False, "s": None})
        V = self.conducto
        s_, d, _k = V.cercano(q[:2])
        on = low and d <= self.r_c + self.tol
        if jaw == OPEN and self.cierre_medido(h) <= 0.35:
            st.update(armed=True, s=None)
            return
        if not st["armed"]:
            return
        pr = float(np.clip((self.cierre(h) - 0.3) / 0.65, 0.0, 1.0))
        if st["s"] is None:
            if pr <= 0.0:
                return
            if not on:
                st["armed"] = False; return          # se cerro sin el conducto entre las hojas
            st["s"] = s_
            if abs(s_ - self.zona_s) * self.Lc > 0.5 * self.zona_w:
                st["armed"] = False; self.tijeretazos += 1
                self._error("incision_fuera", now, "Error: incisión fuera de la zona marcada")
                return
            self.inc = {"s": s_, "prog": 0.0}
        if self.inc is not None and pr > self.inc["prog"]:
            self.inc["prog"] = pr; self.version += 1
        if jaw == CLOSED and self.inc is not None and self.inc["prog"] >= 1.0 - 1e-9:
            st["armed"] = False; self.tijeretazos += 1
            self.fase = "cateter"; self.t_fase["incision"] = round(self.elapsed(), 1); self.version += 1
            self._say("Incisión hecha: ahora mete el catéter", now)

    def _cateter(self, now, tools):
        I = self._punto_s(self._s_inc_m())
        tip = self.cat.punta
        if not self.dentro:
            if self.cat_by is not None and float(np.hypot(*(tip[:2] - I[:2]))) <= self.r_c + 0.0025 and tip[2] - self.z0 <= 0.012:
                self.dentro = True; self.version += 1
            return
        if self.cat_by is not None:                    # profundidad = cateter entre la punta y la pinza - lo que queda fuera
            tl = tools.get(self.cat_by)
            if tl is not None:
                a_g = self.cat.L - float(self.cat.arc[self.cat_k])
                P = _xy_tool(tl, self.conducto.zc)
                fuera = float(np.linalg.norm(P - I))
                self.prof = float(np.clip(a_g - fuera, 0.0, min(a_g, 0.6 * self.Lc)))
                self.prof_max = max(self.prof_max, self.prof)
                if self.prof <= 0.0 and fuera > self.r_c + 0.004:
                    self.dentro = False; self.version += 1
        if self.fase == "cateter" and self.prof >= self.inser:
            self.fase = "lazo"; self.t_fase["cateter"] = round(self.elapsed(), 1); self.version += 1
            self._say("Catéter dentro: fíjalo con el lazo", now)
        elif self.fase == "lazo" and self.prof < 0.5 * self.inser:     # lo sacaste antes de fijarlo: hay que volver a meterlo
            self.fase = "cateter"; self.version += 1
            self._say("El catéter se salió: vuelve a meterlo", now, True)

    def _soltar_lazo(self, now):
        """Soltar el lazo: si rodea el conducto encima del tramo con cateter (y el cateter esta dentro) se cierra y lo fija;
        si rodea el conducto en otro sitio = error y vuelve a su sitio; si no rodea nada queda donde cae."""
        lz = self.lazo; lz["by"] = None; self.version += 1
        s_, d, _k = self.conducto.cercano(lz["c"][:2])
        if d > 0.8 * self.r_lazo:
            lz["c"] = np.array([lz["c"][0], lz["c"][1], self.z0 + 0.0005]); return
        if self.fase != "lazo":
            self._error("lazo_sin_cateter", now, "Error: primero mete el catéter")
            lz["c"] = self.p3(self.lazo_home, 0.0005); return
        s_m = s_ * self.Lc; s0 = self._s_inc_m()
        rel = (s_m - s0) * self._dir_ins()
        if 0.0015 <= rel <= self.prof - 0.001:
            lz["puesto"] = s_; lz["cierre"] = 0.0
            self.fase = "fin"; self.t_fase["lazo"] = round(self.elapsed(), 1)
            self.prec.append(abs(rel - 0.5 * self.prof))
        else:
            self._error("lazo_fuera", now, "Error: el lazo debe ir sobre el tramo del conducto con catéter")
            lz["c"] = self.p3(self.lazo_home, 0.0005)

    def _fisica(self, now, tools, n):
        V = self.conducto; ztol = float(self.p.get("z_tol_mm", 12)) / 1000.0
        anclas = {}
        for h, g in self.duct_by.items():
            tl = tools.get(h)
            if tl:
                hz = float(np.clip(float(tl["pos"][2]) - self.z0, 0.0, 0.01)); g["z"] += 0.35 * (hz - g["z"])
                anclas[h] = (g["k"], punto_rayo(tl, V.zc + g["z"]))
        empujes = []
        for h, tl in tools.items():
            if h not in self.duct_by and self.cat_by != h and self.lazo["by"] != h and tl.get("jaw") == CLOSED \
                    and (float(tl["pos"][2]) - self.z0) <= ztol and not (self.fase == "incision" and self.es_tijera(h)):
                empujes.append((punto_rayo(tl, V.zc)[:2], 0.0012))
        pin = np.zeros(V.n)
        if self.lazo["puesto"] is not None:
            self.lazo["cierre"] = min(1.0, self.lazo["cierre"] + n * DT / 0.4)
            ks = np.arange(V.n)
            pin = 0.35 * self.lazo["cierre"] * np.clip(1.0 - np.abs(ks - self.lazo["puesto"] * (V.n - 1)) / 1.2, 0.0, 1.0)
        V.pinch = pin
        moved = V.step(anclas, empujes, n)
        st = V.estiramiento(); self.estiramiento = float(np.max(st[1:-1])) if len(st) > 2 else 1.0
        tens = self.estiramiento > self.est_max
        if tens and not self.tension_excesiva and now - self._t_tension >= 2.0:
            self._t_tension = now; self._say("Cuidado: tensión excesiva sobre el conducto", now, True)
        self.tension_excesiva = tens
        ca = {}
        if self.cat_by is not None and self.cat_by in tools:
            tl = tools[self.cat_by]
            hz = float(np.clip(float(tl["pos"][2]) - self.z0, 0.0, self.alt_max)); self.cat_z += 0.35 * (hz - self.cat_z)
            pc = punto_rayo(tl, self.cat.zc + self.cat_z)
            ca[self.cat_by] = (self.cat_k, pc)
            # la mordaza fija la orientacion: el tramo hacia la punta (<= 25 mm) va recto en la direccion del agarre (cateter
            # semirrigido); con la punta dentro del conducto ese tramo lo guia la luz (nodos cinematicos de 'dentro')
            dir_ = getattr(self, "cat_dir", np.array([1.0, 0.0, 0.0]))
            n_in = 0 if not self.dentro or self.prof <= 1e-4 else len(self._linea_dentro(self.prof))
            a0 = float(self.cat.arc[self.cat_k])
            for j in range(self.cat_k + 1, self.cat.n - n_in):
                if self.cat.arc[j] - a0 > 0.025:
                    break
                ca[f"_r{j}"] = (j, pc + dir_ * (self.cat.arc[j] - a0))
        dentro = self._linea_dentro(self.prof) if self.dentro else None
        moved |= self.cat.step(ca, dentro, n)
        lz = self.lazo
        if lz["by"] is not None and lz["by"] in tools:
            tl = tools[lz["by"]]
            hz = float(np.clip(float(tl["pos"][2]) - self.z0, 0.0, self.alt_max))
            q = punto_rayo(tl, self.z0 + 0.0005 + hz)
            lz["c"] = np.array([q[0] + lz["off"][0], q[1] + lz["off"][1], q[2]]); moved = True
        elif lz["puesto"] is not None:
            lz["c"] = V.punto(lz["puesto"]) + np.array([0.0, 0.0, 0.0]); moved = moved or lz["cierre"] < 1.0
        return moved

    def report(self):
        r = super().report()
        r.update(fase=self.fase, incision_ok=self.inc is not None and self.fase != "incision", tijeretazos=int(self.tijeretazos),
                 insercion_mm=round(1000 * self.prof_max, 1), insercion_objetivo_mm=round(1000 * self.inser, 1),
                 cateter_fijado=self.fase == "fin", tiempos_fase_s=dict(self.t_fase))
        return r

    def metricas_extra(self):
        return {}

    def _needs_tools(self):
        return False

    def _dyn_key(self):
        lz = self.lazo
        return (self.conducto.key(), self.cat.key(), self.fase, int(self.prof * 2000), tuple(np.round(lz["c"] * 2000).astype(int)),
                int(lz["cierre"] * 20), None if self.inc is None else int(self.inc["prog"] * 20),
                tuple(sorted(self.duct_by)), self.cat_by, self.hide_ui,
                tuple((h, int(round(self.cierre(h) * 10))) for h in sorted(self._snip)))

    # -- dibujo
    def draw(self, img, proj, rgba=False):
        import cv2
        V = self.conducto
        if not self.hide_ui and self.fase == "incision":          # zona de incision (marcas amarillas a los lados)
            for sg in (-1.0, 1.0):
                s = (self.zona_s * self.Lc + sg * 0.5 * self.zona_w) / self.Lc
                c = V.punto(s); t = V.tangente_s(s); nrm = np.array([-t[1], t[0], 0.0])
                P = np.array([c + nrm * self.r_c * 2.2, c - nrm * self.r_c * 2.2])
                px, _ = proj(P)
                if px is not None:
                    cv2.line(img, tuple(np.round(px[0]).astype(int)), tuple(np.round(px[1]).astype(int)), self._c(COL["zona"], rgba), 2,
                             cv2.LINE_AA)
        if V.draw(img, proj, rgba, COL_CONDUCTO, COL_CONDUCTO_BORDE) is None:
            return
        if self.inc is not None:                                  # incision: hendidura que crece con el cierre de la tijera
            s = self.inc["s"]; c = V.punto(s) + np.array([0.0, 0.0, 0.9 * self.r_c]); t = V.tangente_s(s)
            T = np.array([t[0], t[1], 0.0]); half = 0.5 * self.largo_inc * max(0.15, self.inc["prog"])
            nrm = np.array([-t[1], t[0], 0.0]); w = 0.35 * self.r_c * (1.6 if self.fase != "incision" else 1.0)
            P = np.array([c - T * half, c + nrm * w, c + T * half, c - nrm * w])
            px, _ = proj(P)
            if px is not None:
                cv2.fillPoly(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], self._c(COL_INCISION, rgba), cv2.LINE_AA)
        self._draw_cateter(img, proj, rgba)
        self._draw_lazo(img, proj, rgba)
        for h, g in self.duct_by.items():
            c = V.cur.x[g["k"]]
            self._ring(img, proj, c + np.array([0, 0, self.r_c]), 1.6 * self.r_c, COL[h], rgba)

    def _draw_cateter(self, img, proj, rgba):
        import cv2
        X = self.cat.cur.x
        m = 0
        if self.dentro and self.prof > 1e-4:                      # tramo dentro del conducto: oculto (va por la luz)
            h = self.cat.L / (self.cat.n - 1); m = int(min(self.cat.n - 2, math.floor(self.prof / h) + 1))
        Xv = X[: self.cat.n - m + (1 if m else 0)]
        if len(Xv) < 2:
            return
        px, ppm = proj(Xv)
        if px is None:
            return
        th = max(2, int(round(2 * self.cat.r * float(np.mean(ppm)))))
        G = Xv.copy(); G[:, 2] = self.z0
        pg, _ = proj(G)
        if pg is not None and float((Xv[:, 2] - self.cat.zc).max()) > 0.002:
            cv2.polylines(img, [np.round(pg).astype(np.int32).reshape(-1, 1, 2)], False, self._c((60, 60, 60), rgba), th, cv2.LINE_AA)
        cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], False, self._c((120, 120, 130), rgba), th + 2, cv2.LINE_AA)
        cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], False, self._c(COL_CATETER, rgba), th, cv2.LINE_AA)
        if not m:
            cv2.circle(img, tuple(np.round(px[-1]).astype(int)), max(2, th // 2 + 1), self._c(COL_CATETER_MARCA, rgba), -1, cv2.LINE_AA)
        arcv = self.cat.arc[: len(Xv)]                            # marcas cada 5 mm desde la punta
        for mm in np.arange(0.005, self.cat.L, 0.005):
            s = self.cat.L - mm
            if s < arcv[0] or s > arcv[-1]:
                continue
            p = np.array([np.interp(s, arcv, px[:, k]) for k in range(2)])
            cv2.circle(img, tuple(np.round(p).astype(int)), max(1, th // 2), self._c(COL_CATETER_MARCA, rgba), -1, cv2.LINE_AA)
        if self.cat_by is not None:
            self._ring(img, proj, X[self.cat_k], 2.2 * self.cat.r + 0.001, COL[self.cat_by], rgba)

    def _draw_lazo(self, img, proj, rgba):
        import cv2
        lz = self.lazo
        if lz["puesto"] is not None:                              # lazo cerrado sobre el conducto (banda transversal)
            V = self.conducto; c = V.punto(lz["puesto"]); t = V.tangente_s(lz["puesto"]); nrm = np.array([-t[1], t[0], 0.0])
            rr = self.r_lazo + (1.05 * self.r_c - self.r_lazo) * lz["cierre"]
            P = np.array([c + nrm * rr + np.array([0, 0, self.r_c]), c - nrm * rr + np.array([0, 0, self.r_c])])
            px, ppm = proj(P)
            if px is not None:
                w = max(2, int(round(0.0012 * float(np.mean(ppm)))))
                cv2.line(img, tuple(np.round(px[0]).astype(int)), tuple(np.round(px[1]).astype(int)), self._c((90, 120, 140), rgba), w + 2, cv2.LINE_AA)
                cv2.line(img, tuple(np.round(px[0]).astype(int)), tuple(np.round(px[1]).astype(int)), self._c(COL_LAZO, rgba), w, cv2.LINE_AA)
            return
        c = lz["c"]; a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        P = np.stack([c[0] + self.r_lazo * np.cos(a), c[1] + self.r_lazo * np.sin(a), np.full(28, c[2] + 0.0006)], 1)
        tail = np.array([c + np.array([self.r_lazo, 0.0, 0.0006]), c + np.array([self.r_lazo + 0.016, 0.004, 0.0006])])
        px, ppm = proj(np.vstack([P, tail]))
        if px is None:
            return
        w = max(1, int(round(0.0008 * float(np.mean(ppm)))))
        if c[2] - self.z0 > 0.002:
            G = P.copy(); G[:, 2] = self.z0; pg, _ = proj(G)
            if pg is not None:
                cv2.polylines(img, [np.round(pg).astype(np.int32).reshape(-1, 1, 2)], True, self._c((60, 60, 60), rgba), w, cv2.LINE_AA)
        cv2.polylines(img, [np.round(px[:28]).astype(np.int32).reshape(-1, 1, 2)], True, self._c(COL_LAZO, rgba), w + 1, cv2.LINE_AA)
        cv2.line(img, tuple(np.round(px[28]).astype(int)), tuple(np.round(px[29]).astype(int)), self._c((200, 200, 205), rgba), w + 2, cv2.LINE_AA)
        if lz["by"] is not None:
            self._ring(img, proj, c, 0.6 * self.r_lazo, COL[lz["by"]], rgba, th=1)

    def _ring(self, img, proj, c, r, col, rgba, th=2):
        import cv2
        a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        P = np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(20, c[2])], 1)
        px, _ = proj(P)
        if px is not None:
            cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, self._c(col, rgba), th, cv2.LINE_AA)


CLASSES = {"drill_recorrer_intestino": RecorrerIntestinoDrill, "drill_cateter": CateterDrill}


# ------------------------------------------------------------------------------------------------ guiones (demo / tests)
def _runner(d, run_multi):
    idle = {"izquierda": d.p3(d.xy(0.06, 0.06), 0.03), "derecha": d.p3(d.xy(0.94, 0.06), 0.03)}
    st = {"izquierda": idle["izquierda"].copy(), "derecha": idle["derecha"].copy(), "j_izquierda": OPEN, "j_derecha": OPEN}

    def go(hand=None, pos=None, jaw=None, n=1, tag=None):
        p0 = st[hand].copy() if hand else None
        if jaw is not None and hand:
            st["j_" + hand] = jaw
        for k in range(n):
            if hand and pos is not None:
                st[hand] = p0 + (np.asarray(pos, float) - p0) * (k + 1) / n
            run_multi({h: (st[h].copy(), st["j_" + h], False) for h in HANDS}, 1, tag=tag if k == n - 1 else None)
    return go, st, idle


def demo_intestino(d, run_multi):
    """Guion: mano sobre mano desde INICIO hasta META con pasos de 0,6 x paso_max, levantando un poco el asa."""
    go, st, idle = _runner(d, run_multi)
    I = d.intestino; z = d.z0
    hands = ("izquierda", "derecha"); i = 0
    s = d.s_ini; paso = 0.6 * d.paso_max
    while True:
        h = hands[i % 2]; o = hands[(i + 1) % 2]
        q = I.rest[int(np.argmin(np.abs(I.arc - s)))].copy(); q[2] = z
        go(h, q + np.array([0, 0, 0.012]), OPEN, 12); go(h, q, None, 6); go(h, None, CLOSED, 3)
        go(h, q + np.array([0, 0, 0.006]), None, 6, tag="mitad" if abs(s - (d.s_ini + 0.5 * d.objetivo_real)) < 0.5 * paso else None)
        if i > 0:
            go(o, None, OPEN, 3); go(o, st[o] + np.array([0, 0, 0.012]), None, 6)
        if s >= d.s_meta - 1e-6:
            break
        s = min(s + paso, d.s_meta); i += 1
    go(n=10)
    for h in hands:
        go(h, None, OPEN, 3)
    go(n=30, tag="final")


def demo_cateter(d, run_multi):
    """Guion: IZQ sujeta el conducto, DER hace la incision (abrir -> cerrar), DER mete el cateter y DER fija con el lazo."""
    go, st, idle = _runner(d, run_multi)
    V = d.conducto; L_, R_ = "izquierda", "derecha"
    z = d.z0
    hold = V.punto(max(0.05, d.zona_s - 0.18)); hold[2] = z
    go(L_, hold + np.array([0, 0, 0.01]), OPEN, 15); go(L_, hold, None, 6); go(L_, None, CLOSED, 3)
    c = V.punto(d.zona_s); c[2] = z
    go(R_, c + np.array([0, 0, 0.012]), OPEN, 15); go(R_, c, None, 6); go(R_, None, OPEN, 3)
    go(R_, None, CLOSED, 14, tag="mitad")
    go(R_, None, OPEN, 3); go(R_, c + np.array([0, 0, 0.015]), None, 8)
    # cateter: tomar a 15 mm de la punta y llevar la punta a la incision siguiendo el conducto
    kc = int(np.argmin(np.abs(d.cat.arc - (d.cat.L - 0.015))))
    g = d.cat.cur.x[kc].copy(); g[2] = z
    go(R_, g + np.array([0, 0, 0.01]), OPEN, 15); go(R_, g, None, 6); go(R_, None, CLOSED, 3)
    I = d._punto_s(d._s_inc_m()); t = V.tangente_s(d.inc["s"]); T = np.array([t[0], t[1], 0.0])
    a_g = d.cat.L - float(d.cat.arc[kc])
    start = I - T * a_g; start[2] = z + 0.004
    go(R_, start, None, 30)
    for k in range(40):
        go(R_, I - T * (a_g - (d.inser + 0.003) * (k + 1) / 40) + np.array([0, 0, 0.002]), None, 1)
    go(R_, None, OPEN, 3); go(R_, st[R_] + np.array([0, 0, 0.012]), None, 8)
    # lazo: sobre el tramo con cateter
    lc = d.lazo["c"].copy(); lc[2] = z
    go(R_, lc + np.array([0, 0, 0.012]), OPEN, 15); go(R_, lc, None, 6); go(R_, None, CLOSED, 3)
    tgt = d._punto_s(d._s_inc_m() + 0.5 * d.prof); tgt[2] = z + 0.002
    go(R_, tgt - d.lazo["off"] * np.array([1, 1, 0]), None, 40, tag="lazo")
    go(R_, None, OPEN, 3); go(R_, st[R_] + np.array([0, 0, 0.015]), None, 10)
    go(L_, None, OPEN, 3)
    go(n=30, tag="final")


def demo(d, run_multi):
    if isinstance(d, RecorrerIntestinoDrill):
        demo_intestino(d, run_multi)
    elif isinstance(d, CateterDrill):
        demo_cateter(d, run_multi)
