"""1.3.64 Bloque D F4 (Phys, SPEC_BLOQUE_D.md §F4): engrapado sobre el tejido, vessel loop y contratraccion.

Todo APAGADO por defecto salvo contratraccion.on (solo metrica: no toca la fisica ni el dibujo). OFF = 1.3.63 bit a bit
(ni un objeto nuevo; solver.push no se escribe).

  * grapado.on: la engrapadora (rol 'engrapadora' del selector sobre el instrumento REAL; no se dibuja ningun
    instrumento) comprime el tejido de la banda del cartucho con solver.push (semantica intacta: desplazamiento por
    subpaso, cuasi-estatico) hacia el plano medio: g(t) = g_c + (g0 - g_c) e^(-t/tau), tau = compresion_s / 3,
    g_c 1,5 mm. Blanqueo del tejido proporcional a 1 - g/g0 (color de vertice, realista: palidez, no un color
    didactico). Espera antes de disparar: 10 s si la banda cruza un vaso (vascular), 15 s si solo hay tejido
    (parenquima). Disparar antes = rezumado proporcional a (1 - progreso). Al disparar se desactivan los tets entre
    las filas internas (brecha 2-3 mm) y queda la linea de grapas: 2 x 3 filas escalonadas a 1,2 mm, paso 1,5 mm,
    ancladas al tejido (se mueven con el).
  * vessel_loop.on (necesita vaso_proc.on: solo los vasos vivos se pueden levantar): CurveXPBD de 40 nodos y 15 cm,
    auto-colision y friccion 0,4. Se cierra cuando la punta con la mordaza cerrada pasa a <= 3 mm por debajo del vaso.
    Tension T = k (stretch - 1); el vaso se eleva hasta el equilibrio cuasi-estatico con su rigidez transversal; el
    lazo apoya en la cara opuesta a la traccion (no atraviesa el vaso).
  * contratraccion.on (metrica): T_plano = media del stretch de los tets entre el agarre y la punta con energia
    (o entre los dos agarres); contratraccion_pct = % del tiempo con energia en el rango 1,15-1,5. Con
    contratraccion.efecto (OFF) dentro del rango: radius_cautery x 1,3 y thermal_spread x 0,7.
Valores marcados APROXIMADO: docentes, no validados clinicamente."""
import math

import numpy as np

from .curve_xpbd import CurveXPBD

GRAPADO_DEFECTO = {"on": False, "g_c_mm": 1.5, "espera_s": {"vascular": 10.0, "parenquima": 15.0}, "brecha_mm": 2.5,
                   "filas_por_lado": 3, "sep_filas_mm": 1.2, "paso_mm": 1.5,
                   "banda_mm": 8.0, "kp_push": 0.25, "corona_mm": 1.0, "blanqueo_max": 0.6}
VESSEL_LOOP_DEFECTO = {"on": False, "nodos": 40, "largo_m": 0.15, "friccion": 0.4, "cierre_mm": 3.0,
                       "k_N": 2.0, "k_vaso_N_m": 40.0, "elev_max_mm": 15.0, "holgura": 0.02, "r_lazo_mm": 1.0,
                       "tramo_min_mm": 20.0}
CONTRATRACCION_DEFECTO = {"on": True, "rango": [1.15, 1.5], "radius_cautery_mult": 1.3, "thermal_spread_mult": 0.7,
                          "efecto": False, "radio_mm": 6.0}
COL_GRAPA_OSC = (70, 70, 78)          # BGR: titanio (sombra / brillo), no un color didactico
COL_GRAPA = (205, 205, 212)
COL_LAZO = (150, 86, 36)              # silicona azul de un vessel loop real
COL_LAZO_OSC = (80, 44, 18)
PALIDO = np.array([0.86, 0.79, 0.74], np.float32)   # tejido isquemico comprimido (palidez rosada)


def _on(v):
    return str(v).strip().lower() in ("1", "true", "on", "yes", "si", "sí")


def _p(cfg, key, defecto):
    d = dict(defecto); d.update({k: v for k, v in ((cfg or {}).get(key) or {}).items() if not str(k).startswith("_")})
    return d


def grapado_on(cfg):
    return _on(((cfg or {}).get("grapado") or {}).get("on", False))


def loop_on(cfg):
    return _on(((cfg or {}).get("vessel_loop") or {}).get("on", False))


def contra_on(cfg):
    return _on(((cfg or {}).get("contratraccion") or {}).get("on", CONTRATRACCION_DEFECTO["on"]))


def parametros(cfg):
    return _p(cfg, "grapado", GRAPADO_DEFECTO), _p(cfg, "vessel_loop", VESSEL_LOOP_DEFECTO), _p(cfg, "contratraccion", CONTRATRACCION_DEFECTO)


def g_t(t, g0, g_c, compresion_s):
    """Separacion de las mordazas (m) a los t s de cerrar: g_c + (g0 - g_c) e^(-t/tau), tau = compresion_s / 3."""
    if g0 <= g_c:
        return float(g0)
    tau = max(float(compresion_s), 1e-6) / 3.0
    return float(g_c + (g0 - g_c) * math.exp(-max(float(t), 0.0) / tau))


def _unit(v, fb=(1.0, 0.0, 0.0)):
    v = np.asarray(v, float); n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.asarray(fb, float)


def filas_grapas(a, b, brecha, filas, sep, paso):
    """Centros de las grapas: 'filas' filas por lado de la brecha (la interna a brecha/2 del corte), separadas 'sep',
    escalonadas medio paso en filas alternas. -> (P (m,3), lado (m,), fila (m,)), u, w."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    u = _unit(np.array([b[0] - a[0], b[1] - a[1], 0.0])); w = _unit(np.cross([0.0, 0.0, 1.0], u), fb=(0.0, 1.0, 0.0))
    L = float(np.linalg.norm((b - a)[:2])); P, lado, fila = [], [], []
    for sd in (1.0, -1.0):
        for k in range(int(filas)):
            off = sd * (0.5 * brecha + k * sep); s0 = 0.5 * paso + (0.5 * paso if k % 2 else 0.0)
            for s in np.arange(s0, L - 0.25 * paso, paso):
                P.append(a + u * s + w * off); lado.append(sd); fila.append(k)
    return np.asarray(P, float).reshape(-1, 3), np.asarray(lado), np.asarray(fila), u, w


ANCLA_K = 8          # 1.3.66: cada grapa se ancla a la media ponderada de K vertices de la cara comprimida


def anclar_grapas(P, x, vs, Tact, spacing):
    """1.3.66: ancla cada grapa (centro P sobre la recta de su fila) a la superficie comprimida que sigue VIVA tras la
    brecha: media ponderada (1/d en planta) de los K vertices de superficie mas cercanos con tets activos y en la capa
    superior local. Antes se anclaba al vertice mas alto a <= 0,75 espaciado, que podia ser un vertice suelto de la brecha
    o de otra estructura: las grapas se dispersaban hasta ~10 mm. Devuelve (idx (m,K), pesos (m,K), offset (m,3))."""
    live = np.zeros(len(x), bool); live[np.asarray(Tact).ravel()] = True
    cand = np.asarray(vs)[live[np.asarray(vs)]]
    if not len(cand):
        cand = np.asarray(vs)
    xc = x[cand].astype(float); m = len(P); K = min(ANCLA_K, len(cand))
    idx = np.zeros((m, ANCLA_K), np.int64); wk = np.zeros((m, ANCLA_K)); off = np.zeros((m, 3))
    for i, p in enumerate(np.asarray(P, float)):
        d = np.linalg.norm(xc[:, :2] - p[None, :2], axis=1)
        o = np.argsort(d)[:max(4 * K, 16)]
        ztop = xc[o, 2].max(); o = o[xc[o, 2] >= ztop - 0.6 * spacing][:K]      # capa superior (no la cara de abajo)
        ww = 1.0 / np.maximum(d[o], 0.25 * spacing); ww /= ww.sum()
        n = len(o); idx[i, :n] = cand[o]; idx[i, n:] = cand[o[0]]; wk[i, :n] = ww
        c = ww @ xc[o]
        off[i, :2] = p[:2] - c[:2]; off[i, 2] = 0.0003
    return idx, wk, off


def _apoyo_mordaza(C, u):
    """1.3.66: la cara comprimida entre las mordazas es plana: z de las grapas de un disparo = superficie cuadratica en el
    eje de la mordaza (s) y lineal en el lateral (l), ajustada por minimos cuadrados recortados sobre las anclas (descarta
    las que cayeron a la capa de abajo en la malla gruesa). Mantiene las filas rectas (desviacion <= 1 mm) y apoyadas."""
    u = np.asarray(u, float); w = _unit(np.cross([0.0, 0.0, 1.0], u), fb=(0.0, 1.0, 0.0))
    z = C[:, 2]
    if len(C) < 6:
        return z
    s = C @ u; l = C @ w; s = s - s.mean(); l = l - l.mean()
    A = np.stack([np.ones_like(s), s, l, s * s], 1); ok = np.ones(len(z), bool); coef = None
    for _ in range(4):
        coef = np.linalg.lstsq(A[ok], z[ok], rcond=None)[0]; r = np.abs(A @ coef - z)
        nuevo = r <= max(0.0008, 2.0 * float(np.median(r[ok])))
        if nuevo.sum() < 6 or (nuevo == ok).all():
            break
        ok = nuevo
    return A @ coef


class GrapadoProc:
    """Compresion, disparo y linea de grapas sobre un Tissue3D (solo con grapado.on)."""

    def __init__(self, tissue, cfg):
        self.t = tissue; self.p = parametros(cfg)[0]
        self.reset()

    def reset(self):
        n = len(self.t.scene.X)
        self.banda = None; self.idx = None; self.g0 = 0.0; self.g = 0.0; self.t0 = None; self.tipo = None
        self.blanqueo = np.zeros(n, np.float32); self.vis_version = 0; self._push_sucio = False
        self.disparos = []; self.grapas_v = np.zeros((0, ANCLA_K), np.int64); self.grapas_wk = np.zeros((0, ANCLA_K))
        self.grapas_off = np.zeros((0, 3)); self.grapas_u = np.zeros((0, 3)); self.grapas_fila = np.zeros(0, np.int64)
        self.grapas_disp = np.zeros(0, np.int64)
        self.tets_brecha = 0

    @property
    def g_c(self):
        return float(self.p["g_c_mm"]) / 1000.0

    def espera(self, tipo):
        return float(self.p["espera_s"]["vascular" if tipo == "vascular" else "parenquima"])

    def _banda_idx(self, a, b, x):
        a = np.asarray(a, float); b = np.asarray(b, float)
        u = _unit(np.array([b[0] - a[0], b[1] - a[1], 0.0])); w = _unit(np.cross([0.0, 0.0, 1.0], u), fb=(0.0, 1.0, 0.0))
        L = float(np.linalg.norm((b - a)[:2])); d = x - a[None]
        s = d @ u; l = d @ w; hw = 0.5 * float(self.p["banda_mm"]) / 1000.0
        wv = self.t.solver.w.to_numpy()
        return np.nonzero((s >= 0.0) & (s <= L) & (np.abs(l) <= hw) & (wv > 0))[0]

    def iniciar(self, a, b, now, tipo):
        x = self.t.positions(); idx = self._banda_idx(a, b, x)
        self.banda = (np.asarray(a, float).copy(), np.asarray(b, float).copy()); self.t0 = float(now); self.tipo = tipo
        self.idx = idx; self.z0 = x[idx, 2].astype(float).copy() if len(idx) else np.zeros(0)
        self.g0 = float(self.z0.max() - self.z0.min()) if len(idx) else 0.0
        self.zmid = float(0.5 * (self.z0.max() + self.z0.min())) if len(idx) else 0.0
        self.g = self.g0
        self.t._event("grapado_compresion", now, clase=tipo, particulas=int(len(idx)), g0_mm=round(1000 * self.g0, 2))

    def progreso(self, now):
        if self.t0 is None:
            return 0.0
        return float(min(1.0, (float(now) - self.t0) / max(self.espera(self.tipo), 1e-6)))

    def comprimir(self, now, compresion_s):
        """Escribe solver.push (por subpaso) hacia el plano medio con g(t). Antes del paso del solver."""
        if self.banda is None or self.idx is None or not len(self.idx):
            return
        sv = self.t.solver
        self.g = g_t(float(now) - self.t0, self.g0, self.g_c, compresion_s)
        f = self.g / self.g0 if self.g0 > 1e-9 else 1.0
        x = self.t.positions(); tgt = self.zmid + (self.z0 - self.zmid) * f
        push = np.zeros((len(x), 3), np.float32)
        push[self.idx, 2] = (tgt - x[self.idx, 2]) * float(self.p["kp_push"])      # por subpaso (semantica de solver.push)
        sv.push.from_numpy(push); self._push_sucio = True
        bl = np.float32(float(self.p["blanqueo_max"]) * (1.0 - f))
        if abs(float(bl) - float(self.blanqueo[self.idx].max(initial=0.0))) > 0.01:
            self.blanqueo[self.idx] = np.maximum(self.blanqueo[self.idx] * 0, bl); self.vis_version += 1

    def _limpiar_push(self):
        if self._push_sucio:
            self.t.solver.push.fill(0); self._push_sucio = False

    def cancelar(self, now):
        self._limpiar_push()
        if self.idx is not None and len(self.idx):
            self.blanqueo[self.idx] = 0.0; self.vis_version += 1
        self.banda = None; self.idx = None; self.t0 = None
        self.t._event("grapado_cancelado", now)

    def disparar(self, now, cartucho=None):
        """-> dict del disparo. Brecha entre las filas internas, grapas ancladas al tejido y rezumado si progreso < 1."""
        if self.banda is None:
            return None
        T = self.t; a, b = self.banda; p = self.p
        prog = self.progreso(now); espera = float(now) - self.t0
        self._limpiar_push()
        cent = T._centroids(); u = _unit(np.array([b[0] - a[0], b[1] - a[1], 0.0]))
        w = _unit(np.cross([0.0, 0.0, 1.0], u), fb=(0.0, 1.0, 0.0)); L = float(np.linalg.norm((b - a)[:2]))
        d = cent - a[None]; s = d @ u; l = d @ w
        hb = max(0.5 * float(p["brecha_mm"]) / 1000.0, 0.5 * float(T.scene.spacing))
        sel = np.nonzero(T.active & (s >= 0.0) & (s <= L) & (np.abs(l) < hb))[0]
        n = T._deactivate(sel); self.tets_brecha += int(n)
        P, lado, fila, u_, w_ = filas_grapas(a, b, float(p["brecha_mm"]) / 1000.0, int(p["filas_por_lado"]),
                                             float(p["sep_filas_mm"]) / 1000.0, float(p["paso_mm"]) / 1000.0)
        x = T.positions(); vs = T._surface_verts()
        if len(P) and len(vs):
            k, wk, off = anclar_grapas(P, x, vs, np.asarray(T.scene.T)[T.active], float(T.scene.spacing))
            self.grapas_v = np.concatenate([self.grapas_v, k]); self.grapas_wk = np.concatenate([self.grapas_wk, wk])
            self.grapas_off = np.concatenate([self.grapas_off, off])
            self.grapas_u = np.concatenate([self.grapas_u, np.repeat(u_[None], len(P), 0)])
            self.grapas_fila = np.concatenate([self.grapas_fila, ((lado > 0) * 10 + fila).astype(np.int64)])
            self.grapas_disp = np.concatenate([self.grapas_disp, np.full(len(P), len(self.disparos), np.int64)])
        limpio = prog >= 1.0
        mid = 0.5 * (a + b); mid = x[vs[int(np.argmin(np.linalg.norm(x[vs, :2] - mid[None, :2], axis=1)))]].astype(float) if len(vs) else mid
        dis = {"t": round(float(now), 2), "tipo": self.tipo, "espera_s": round(espera, 2), "progreso": round(prog, 3),
               "limpio": bool(limpio), "tets_brecha": int(n), "grapas": int(len(P)), "cartucho": cartucho,
               "g_final_mm": round(1000 * self.g, 2), "g0_mm": round(1000 * self.g0, 2)}
        if limpio:
            T._event("grapado_corte_limpio", now, clase=self.tipo, espera_s=dis["espera_s"])
        else:
            frac = 1.0 - prog; dis["rezumado"] = round(frac, 3)
            T.bleeds.append({"p": mid.copy(), "t0": float(now), "coag": None, "critica": False, "rezumado": float(frac),
                             "escala": float(math.sqrt(frac)),            # dibujo de 1.3.29 (area ~ 1 - progreso)
                             "fluido": {"tipo": "menor"}, "q_mult": float(frac)})   # API de fuentes de Phys (F3/F4)
            T._event("grapado_rezumado", now, clase=self.tipo, espera_s=dis["espera_s"], rezumado=dis["rezumado"])
            T._banner(f"DISPARO ANTES DE LA ESPERA ({espera:.0f}/{self.espera(self.tipo):.0f} s): REZUMA", now, 2.0)
        self._refrescar_charco(np.concatenate([P, [mid]]) if len(P) else np.asarray([mid]))
        self.disparos.append(dis); self.banda = None; self.idx = None; self.t0 = None; self.vis_version += 1
        return dis

    def _refrescar_charco(self, P):
        """Phys: tras grapar (cambia la topologia) recalcula las alturas del charco bajo la linea (_alturas(..., True))."""
        fl = getattr(self.t, "fluido", None)
        if fl is None:
            return
        ch = fl.charco
        cel = [ch.celda(p) for p in P if ch.dentro(p)]
        caja = ch.region(cel) if cel else None
        if caja is None:
            return
        i0, i1, j0, j1 = caja; ch.h[i0:i1 + 1, j0:j1 + 1] = np.inf
        fl._alturas(caja, True)

    def espera_media(self):
        return round(float(np.mean([d["espera_s"] for d in self.disparos])), 2) if self.disparos else 0.0

    def grapas_mundo(self):
        """(centros (m,3), direccion (m,3)) de las grapas con las posiciones actuales del tejido."""
        if not len(self.grapas_v):
            return np.zeros((0, 3)), np.zeros((0, 3))
        x = self.t.positions().astype(float)
        C = np.einsum("mk,mkd->md", self.grapas_wk, x[self.grapas_v]) + self.grapas_off
        for dsp in np.unique(self.grapas_disp):
            sel = np.nonzero(self.grapas_disp == dsp)[0]
            C[sel, 2] = _apoyo_mordaza(C[sel], self.grapas_u[sel[0]])
        return C, self.grapas_u

    def draw_key(self):
        return (len(self.grapas_v), self.vis_version, int(getattr(self.t, "topo", 0)))

    def draw(self, img, proj, rgba=False):
        import cv2
        P, U = self.grapas_mundo()
        if not len(P):
            return 0
        h = 0.5 * float(self.p["corona_mm"]) / 1000.0
        px, _ = proj(np.concatenate([P - U * h, P + U * h]))
        if px is None:
            return 0
        q = np.round(px).astype(np.int32); m = len(P)
        c1 = COL_GRAPA_OSC if not rgba else (COL_GRAPA_OSC[2], COL_GRAPA_OSC[1], COL_GRAPA_OSC[0], 255)
        c2 = COL_GRAPA if not rgba else (COL_GRAPA[2], COL_GRAPA[1], COL_GRAPA[0], 255)
        for i in range(m):
            cv2.line(img, tuple(int(v) for v in q[i]), tuple(int(v) for v in q[m + i]), c1, 3, cv2.LINE_AA)
        for i in range(m):
            cv2.line(img, tuple(int(v) for v in q[i]), tuple(int(v) for v in q[m + i]), c2, 1, cv2.LINE_AA)
        return m

    def report(self):
        return {"disparos": list(self.disparos), "espera_media_s": self.espera_media(), "tets_brecha": int(self.tets_brecha),
                "grapas": int(len(self.grapas_v)), "g_c_mm": float(self.p["g_c_mm"]),
                "espera_s": dict(self.p["espera_s"])}


def blanquear(col, w):
    """Color de vertice (n,3) + peso de blanqueo (n,) -> palidez del tejido comprimido (sin colores didacticos)."""
    w = np.asarray(w, np.float32)[:, None]
    return (np.asarray(col, np.float32) * (1.0 - w) + PALIDO[None] * w).astype(np.float32)


class VesselLoop:
    """Vessel loop alrededor de un vaso vivo (vaso_proc). Un lazo por sesion (el primero que se cierra)."""

    def __init__(self, tissue, cfg):
        self.t = tissue; self.p = parametros(cfg)[1]
        self.reset()

    def reset(self):
        self.estado = "libre"; self.curva = None; self.j = None; self.k = None; self.mano = None
        self.x0k = None; self.T = 0.0; self.elev = 0.0; self.elev_max = 0.0; self.L0 = 0.0; self._post = 0
        self.cierres = 0; self.version = 0

    def _vasos(self):
        vp = self.t.vasos_proc
        return [] if vp is None else list(zip(vp.curvas, vp.vasos))

    def _cerca(self, p):
        """-> (j, nodo k, punto q del eje, d) del vaso vivo mas cercano a p."""
        best = None
        for j, (c, v) in enumerate(self._vasos()):
            A = c.x[:-1]; B = c.x[1:]; AB = B - A; L2 = np.einsum("ij,ij->i", AB, AB)
            tt = np.clip(np.einsum("ij,ij->i", p[None] - A, AB) / np.maximum(L2, 1e-12), 0, 1)
            Q = A + tt[:, None] * AB; d = np.linalg.norm(Q - p[None], axis=1); e = int(np.argmin(d))
            k = e if tt[e] < 0.5 else e + 1
            if best is None or d[e] < best[3]:
                best = (j, k, Q[e], float(d[e]))
        return best

    def update(self, now, tools, dt):
        vp = self.t.vasos_proc
        if vp is None:
            return
        if self.estado == "libre":
            for h, tl in sorted((tools or {}).items()):
                p = tl.get("pos")
                if p is None or tl.get("jaw") != "CERRADA" or tl.get("role") in ("engrapadora", "succion"):
                    continue
                p = np.asarray(p, float); c = self._cerca(p)
                if c is None:
                    continue
                j, k, q, d = c; r = float(vp.vasos[j].segs[0].r0)
                if d <= r + float(self.p["cierre_mm"]) / 1000.0 and p[2] < q[2]:
                    self._cerrar(h, j, k, q, p, now)
                    break
            return
        c, v = self._vasos()[self.j]
        tl = (tools or {}).get(self.mano) or {}
        p = tl.get("pos")
        if self.estado == "cerrado" and (p is None or tl.get("jaw") != "CERRADA"):
            self.estado = "suelto"; c.unpin(self.k); self._post = 60; self.T = 0.0; self.version += 1
            self.t._event("vessel_loop_suelto", now, vaso=v.name)
        if self.estado == "cerrado":
            self._traccion(np.asarray(p, float), c, v, dt)
        if self._post > 0 or self.estado == "cerrado":
            c.step(dt); self._post = max(0, self._post - 1)

    def _cerrar(self, h, j, k, q, p, now):
        vp = self.t.vasos_proc; c = vp.curvas[j]; v = vp.vasos[j]; r = float(v.segs[0].r0)
        self.estado = "cerrado"; self.j = j; self.k = int(k); self.mano = h; self.x0k = c.x[self.k].copy(); self.cierres += 1
        u = _unit(p - q, fb=(0.0, 0.0, -1.0))
        self.L0 = max(float(np.linalg.norm(p - q)) + r, float(self.p["tramo_min_mm"]) / 1000.0) * (1.0 + float(self.p["holgura"]))
        n = int(self.p["nodos"]); m = n // 2
        tg = _unit(c.x[min(self.k + 1, c.n - 1)] - c.x[max(self.k - 1, 0)]); sd = _unit(np.cross(tg, u), fb=(1.0, 0.0, 0.0))
        cA = q - u * r + sd * r * 0.6; cB = q - u * r - sd * r * 0.6
        legA = np.linspace(p, cA, m); legB = np.linspace(cB, p, n - m)
        P_ = np.concatenate([legA, legB]); le = float(np.linalg.norm(P_[1:] - P_[:-1], axis=1).min())
        rl = min(float(self.p["r_lazo_mm"]) / 1000.0, 0.4 * max(le, 1e-5))
        self.curva = CurveXPBD(np.concatenate([legA, legB]), r_hilo=rl, masa_total=0.001, compliance_dist=1e-6,
                               compliance_bend=1e-2, gravity=(0.0, 0.0, 0.0), damping=0.2, self_collision=True,
                               friccion=float(self.p["friccion"]), lra=False)
        f = self.L0 / max(float(np.linalg.norm(p - cA)), 1e-6)       # reposo de cada pierna = L0 (holgura incluida)
        w0 = float(self.curva.L[m - 1]); self.curva.L = self.curva.L * f; self.curva.L[m - 1] = w0; self.curva.L2 = self.curva.L2 * f
        for i_ in (0, m - 1, m, n - 1):
            self.curva.pin(i_)
        self.version += 1
        self.t._event("vessel_loop_cerrado", now, vaso=v.name, mano=h)

    def _traccion(self, p, c, v, dt):
        """Equilibrio cuasi-estatico: k_N ((D - e)/L0 - 1) = k_vaso e, e = elevacion del vaso hacia la punta."""
        r = float(v.segs[0].r0); q0 = self.x0k
        D = float(np.linalg.norm(p - q0)); u = _unit(p - q0, fb=(0.0, 0.0, 1.0))
        kN = float(self.p["k_N"]); kv = float(self.p["k_vaso_N_m"]); L0 = self.L0
        e = kN * (D / L0 - 1.0) / (kv + kN / L0) if D > L0 else 0.0
        e = float(np.clip(e, 0.0, float(self.p["elev_max_mm"]) / 1000.0))
        q = q0 + u * e; c.set_anchor(self.k, q)
        self.elev = float(np.linalg.norm(c.x[self.k] - q0)); self.elev_max = max(self.elev_max, e)
        tg = _unit(c.x[min(self.k + 1, c.n - 1)] - c.x[max(self.k - 1, 0)]); sd = _unit(np.cross(tg, u), fb=(1.0, 0.0, 0.0))
        cv = self.curva; n = cv.n; m = n // 2
        cv.set_anchor(0, p); cv.set_anchor(n - 1, p)
        cv.set_anchor(m - 1, q - u * r + sd * r * 0.6); cv.set_anchor(m, q - u * r - sd * r * 0.6)
        cv.step(dt)
        st = float(np.mean(cv.stretch()))
        self.T = float(kN * max(0.0, st - 1.0))

    def contacto(self):
        """Punto medio de apoyo del lazo sobre el vaso (cara opuesta a la traccion)."""
        if self.curva is None:
            return None
        m = self.curva.n // 2
        return 0.5 * (self.curva.x[m - 1] + self.curva.x[m])

    def draw_key(self):
        return (self.estado, self.version, None if self.curva is None else round(float(self.curva.x[0].sum()), 4), round(self.elev, 4))

    def draw(self, img, proj, rgba=False):
        import cv2
        if self.curva is None:
            return 0
        px, _ = proj(self.curva.x)
        if px is None:
            return 0
        q = np.round(px).astype(np.int32).reshape(-1, 1, 2)
        c1 = COL_LAZO_OSC if not rgba else (COL_LAZO_OSC[2], COL_LAZO_OSC[1], COL_LAZO_OSC[0], 255)
        c2 = COL_LAZO if not rgba else (COL_LAZO[2], COL_LAZO[1], COL_LAZO[0], 255)
        cv2.polylines(img, [q], False, c1, 5, cv2.LINE_AA); cv2.polylines(img, [q], False, c2, 3, cv2.LINE_AA)
        return 1

    def report(self):
        nombre = None if self.j is None else self._vasos()[self.j][1].name
        return {"estado": self.estado, "vaso": nombre, "cierres": int(self.cierres), "tension_N": round(self.T, 3),
                "elevacion_mm": round(1000 * self.elev, 2), "elevacion_max_mm": round(1000 * self.elev_max, 2),
                "largo_m": float(self.p["largo_m"]), "nodos": int(self.p["nodos"])}


def t_plano(stretch, cent, active, a, b, radio):
    """Media del stretch de los tets activos cuyo centroide esta a <= radio (en planta, xy: el plano del tejido) del
    segmento a-b (None si ninguno)."""
    a = np.asarray(a, float)[:2]; b = np.asarray(b, float)[:2]; ab = b - a; L2 = float(ab @ ab); C = np.asarray(cent)[:, :2]
    tt = np.clip(((C - a[None]) @ ab) / max(L2, 1e-12), 0.0, 1.0)
    d = np.linalg.norm(C - (a[None] + tt[:, None] * ab[None]), axis=1)
    m = (d <= radio) & np.asarray(active, bool)
    return float(np.mean(np.asarray(stretch)[m])) if m.any() else None


class Contratraccion:
    """Metrica de contratraccion (solo lee el estado del tejido)."""

    def __init__(self, cfg):
        self.p = parametros(cfg)[2]; self.reset()

    def reset(self):
        self.n_total = 0; self.n_ok = 0; self.t_plano = None; self.en_rango = False

    @property
    def efecto(self):
        return _on(self.p.get("efecto", False))

    def update(self, tissue, tools):
        en = [(h, np.asarray(tl["pos"], float)) for h, tl in sorted((tools or {}).items())
              if tl.get("pos") is not None and tl.get("cautery") and h not in tissue.grab]
        self.en_rango = False
        if not en:
            return
        T = None; st = getattr(tissue, "last_stretch", None)
        if tissue.grab and st is not None and len(st) == tissue.scene.n_tets:
            x = tissue.positions(); cent = tissue._centroids(); r = max(float(self.p["radio_mm"]) / 1000.0, 0.75 * float(tissue.scene.spacing))
            G = [x[g["idx"]].mean(0) for _, g in sorted(tissue.grab.items())]
            vals = [t_plano(st, cent, tissue.active, g, p, r) for g in G for _, p in en]
            if len(G) == 2:
                vals.append(t_plano(st, cent, tissue.active, G[0], G[1], r))
            vals = [v for v in vals if v is not None]
            T = float(np.mean(vals)) if vals else None
        self.t_plano = T; lo, hi = (float(q) for q in self.p["rango"])
        self.en_rango = T is not None and lo <= T <= hi
        self.n_total += 1; self.n_ok += int(self.en_rango)

    def pct(self):
        return round(100.0 * self.n_ok / self.n_total, 1) if self.n_total else 0.0

    def report(self):
        return {"contratraccion_pct": self.pct(), "muestras": int(self.n_total), "rango": list(self.p["rango"]),
                "efecto": bool(self.efecto), "t_plano_ultimo": None if self.t_plano is None else round(self.t_plano, 3)}
