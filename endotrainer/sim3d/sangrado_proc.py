"""1.3.62 Bloque D F3 (Phys, SPEC_BLOQUE_D.md §F3): sangrado con control, succion e irrigacion. APAGADO por defecto
(sangrado_proc.on y succion.on en false: ningun objeto nuevo, fisica de la 1.3.61 bit a bit).

  * Caudal Q = Q_ref (r / r_ref)^4 (Q_ref 1,5 ml/s a r_ref 2 mm, tope 3 ml/s). Arterial pulsatil
    q = Q (0,45 + 0,55 max(0, sin 2 pi f t)) a sangrado.pulso_lpm 75; chorro con Gotas.emitir (v 0,5-0,9 m/s).
    PULSO_HZ de vessel_energy (1,2 Hz) se deja para los drills (OFF bit a bit); aqui manda pulso_lpm.
  * Fuentes = tissue.bleeds (desgarros de 1.3.29 y cortes sin sellar de los vasos vivos de F2): arteria -> arterial
    (r = radio del vaso), vena -> venoso, conducto (cistico) -> bilis (sin sangre); desgarro: tipo_visual (menor 0,5 mm,
    venoso 1 mm, arterial = radio de la arteria critica mas cercana).
  * Charco: CharcoMundo (rejilla 72^2 del heightmap) con dos canales, sangre (a) y agua de irrigacion (a_w), que fluyen
    juntos (mismo nivel h + a + a_w, el flujo lleva la fraccion de la celda de origen); ml <-> m^3 con sangrado.escala_vis.
    Sin absorcion: la masa se conserva (emitido = charco + gotas en vuelo + aspirado + fuera del campo).
  * Control: mordaza CERRADA (cualquier instrumento salvo la canula) a <= 5 mm -> caudal x 0,1 (filtro de 0,1 s);
    venoso/menor coagula a los 20 s (o con energia, como siempre); arterial solo con bipolar CERRADA + energia hasta
    SELLADO_OK (T_SELLO x 0,95; en los vasos vivos lo hace VesselEnergyModel con control_estricto). No hay rol de clip
    en los procedimientos (el bipolar hace de clip, como en F2).
  * Succion/irrigacion (succion.on): rol 'succion' del selector de instrumentos (i / I). Mordaza CERRADA = aspira
    8 ml/s en r <= 6 mm (y el humo a <= 15 mm); pedal (espacio / clic derecho) = irriga (agua clara, gotas + canal a_w).
    La canula no agarra ni da energia. Nunca se dibuja un instrumento: solo cambia el liquido y el tejido.
Valores marcados APROXIMADO: radios de menor/venoso, irrigacion 10 ml/s, alcance de la succion 10 mm, humo 15 mm."""
import math
import zlib

import numpy as np

from .sangre_vis import SANGRADO_VIS, CharcoMundo, Gotas, tipo_visual
from .vessel_energy import SELLADO_OK, T_SELLO

SANGRADO_PROC_DEFECTO = {"on": False}
SANGRADO_DEFECTO = {"q_ref_ml_s": 1.5, "r_ref_mm": 2.0, "q_max_ml_s": 3.0, "pulso_lpm": 75.0, "pulso_base": 0.45,
                    "pulso_amp": 0.55, "chorro_v_m_s": [0.5, 0.9], "escala_vis": 1.0, "presion_radio_mm": 5.0,
                    "presion_factor": 0.1, "presion_tau_s": 0.1, "venoso_coag_s": 20.0, "r_menor_mm": 0.5,
                    "r_venoso_mm": 1.0, "gotas_s": 60.0}
SUCCION_DEFECTO = {"on": False, "tasa_ml_s": 8.0, "radio_mm": 6.0, "alcance_mm": 10.0, "irrigacion_ml_s": 10.0,
                   "humo_radio_mm": 15.0, "gotas_agua_s": 40.0}
G = 72
ML_M3 = 1e-6
SANGRE = ("arterial", "venoso", "menor")


def _on(v):
    return str(v).strip().lower() in ("1", "true", "on", "yes", "si", "sí")


def sangrado_on(cfg):
    return _on((cfg.get("sangrado_proc") or {}).get("on", False))


def succion_on(cfg):
    return _on((cfg.get("succion") or {}).get("on", False))


def activo(cfg):
    return sangrado_on(cfg) or succion_on(cfg)


def parametros(cfg):
    s = {**SANGRADO_DEFECTO, **(cfg.get("sangrado") or {})}
    su = {**SUCCION_DEFECTO, **(cfg.get("succion") or {})}
    v0, v1 = (list(s["chorro_v_m_s"]) + [0.9])[:2]
    s["chorro_v_m_s"] = [float(np.clip(min(v0, v1), 0.5, 0.9)), float(np.clip(max(v0, v1), 0.5, 0.9))]
    s["escala_vis"] = float(max(1e-3, float(s["escala_vis"])))
    return s, su


def caudal(r_m, s=SANGRADO_DEFECTO):
    """Q (ml/s) = Q_ref (r / r_ref)^4, tope q_max."""
    q = float(s["q_ref_ml_s"]) * (float(r_m) * 1000.0 / float(s["r_ref_mm"])) ** 4
    return float(min(q, float(s["q_max_ml_s"])))


def pulso(Q, t, s=SANGRADO_DEFECTO):
    """q = Q (base + amp max(0, sin 2 pi f t)), f = pulso_lpm / 60."""
    f = float(s["pulso_lpm"]) / 60.0
    return float(Q) * (float(s["pulso_base"]) + float(s["pulso_amp"]) * max(0.0, math.sin(2 * math.pi * f * float(t))))


class CharcoMezcla(CharcoMundo):
    """CharcoMundo con canal de agua (aw). Sin absorcion (lambda 0): conserva la masa de los dos canales."""

    def __init__(self, g, field, cfg):
        super().__init__(g, field, {**cfg, "lambda_s": 0.0})
        self.aw = np.zeros((self.g, self.g)); self.version = 0

    def verter(self, ix, iy, vol_m3, agua=False):
        (self.aw if agua else self.a)[ix, iy] += vol_m3 / self.area; self.version += 1

    def vol_sangre(self):
        return float(self.a.sum() * self.area)

    def vol_agua(self):
        return float(self.aw.sum() * self.area)

    def region(self, extra=(), margen=2):
        a0 = self.a
        self.a = a0 + self.aw
        try:
            return super().region(extra, margen)
        finally:
            self.a = a0

    ITER = 12                                         # sub-iteraciones de nivelado por paso (la sangre se nivela en < 1 s)

    def paso(self, dt):
        for _ in range(self.ITER):
            self._paso1(dt)

    def _paso1(self, dt):
        A = self.a + self.aw
        m = A > 0
        if not m.any():
            return
        I = np.nonzero(m.any(1))[0]; J = np.nonzero(m.any(0))[0]; g = self.g
        i0, i1, j0, j1 = max(0, I[0] - 1), min(g - 1, I[-1] + 1), max(0, J[0] - 1), min(g - 1, J[-1] + 1)
        a = self.a[i0:i1 + 1, j0:j1 + 1]; w = self.aw[i0:i1 + 1, j0:j1 + 1]; h = self.h[i0:i1 + 1, j0:j1 + 1]
        P = np.full((i1 - i0 + 3, j1 - j0 + 3), np.inf)
        with np.errstate(invalid="ignore"):
            P[:] = np.pad(self.h, 1, constant_values=np.inf)[i0:i1 + 3, j0:j1 + 3]
            P[1:-1, 1:-1] = np.where(np.isfinite(h), h + a + w, np.inf)
            k = float(self.cfg["k_flujo"]); S = P[1:-1, 1:-1]
            nb = (P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:])
            fin = np.isfinite(S)
            q = [np.where(fin & np.isfinite(n), k * np.maximum(0.0, S - n), 0.0) for n in nb]
        tot = q[0] + q[1] + q[2] + q[3]; At = a + w
        mov = np.maximum(At - float(self.cfg.get("retencion_m", 0.0)), 0.0)
        esc = np.where(tot > mov, mov / np.maximum(tot, 1e-300), 1.0)
        fb = np.where(At > 0, a / np.maximum(At, 1e-300), 0.0)
        for arr, fr in ((a, fb), (w, 1.0 - fb)):
            qq = [x * esc * fr for x in q]
            arr -= qq[0] + qq[1] + qq[2] + qq[3]
            arr[:-1, :] += qq[0][1:, :]; arr[1:, :] += qq[1][:-1, :]; arr[:, :-1] += qq[2][:, 1:]; arr[:, 1:] += qq[3][:, :-1]
            np.maximum(arr, 0.0, out=arr)
        self.version += 1

    def retirar(self, p, r, vol_max_m3):
        """Aspira hasta vol_max de las celdas a <= r de p (xy), sangre y agua en proporcion. -> (m3 sangre, m3 agua)."""
        g = self.g; cw, chh = self.W / g, self.H / g
        i0, i1 = max(0, int((p[0] - r) / cw)), min(g - 1, int((p[0] + r) / cw))
        j0, j1 = max(0, int((p[1] - r) / chh)), min(g - 1, int((p[1] + r) / chh))
        if i0 > i1 or j0 > j1:
            return 0.0, 0.0
        II, JJ = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        d = np.hypot((II + 0.5) * cw - p[0], (JJ + 0.5) * chh - p[1]); m = d <= r
        if not m.any():
            return 0.0, 0.0
        a = self.a[i0:i1 + 1, j0:j1 + 1]; w = self.aw[i0:i1 + 1, j0:j1 + 1]
        disp = float((a[m] + w[m]).sum() * self.area)
        if disp <= 0:
            return 0.0, 0.0
        f = min(1.0, vol_max_m3 / disp)
        vb = float(a[m].sum() * self.area * f); vw = float(w[m].sum() * self.area * f)
        a[m] *= (1.0 - f); w[m] *= (1.0 - f); self.version += 1
        return vb, vw

    def nivel(self, ix, iy):
        h = self.h[ix, iy]
        return (h if np.isfinite(h) else 0.0) + self.a[ix, iy] + self.aw[ix, iy]

    def textura4(self):
        """(g, g, 4) float32 [iy, ix]: (sangre m, nivel h+a+aw, agua m, 0)."""
        fin = np.isfinite(self.h)
        lvl = np.where(fin, self.h + self.a + self.aw, 0.0)
        z = np.zeros_like(lvl)
        return np.ascontiguousarray(np.stack([np.where(fin, self.a, 0.0), lvl, np.where(fin, self.aw, 0.0), z], -1)
                                    .transpose(1, 0, 2), np.float32)


class FluidoProc:
    """Sangre + agua del procedimiento. preparar(tools) al empezar Tissue3D.step (solo con succion.on) y
    update(now, dt) tras el solver. Determinista dado (tools, now)."""

    def __init__(self, tissue, cfg):
        self.t = tissue; self.s, self.su = parametros(cfg)
        self.sangra = sangrado_on(cfg); self.succ = succion_on(cfg)
        self.W, self.H = map(float, tissue.cfg["field_m"])
        ccfg = dict(SANGRADO_VIS)
        self.charco = CharcoMezcla(G, (self.W, self.H), ccfg)
        self.gotas = Gotas(256, ccfg); self.agua = Gotas(192, ccfg)
        self.esc = ML_M3 * float(self.s["escala_vis"])               # ml -> m^3 en la rejilla
        self.fuentes = []; self.acc = 0.0; self.fila = 0; self._tools = {}; self._cmd = {}
        self.emitido_ml = 0.0; self.irrigado_ml = 0.0
        self.succion_b_ml = 0.0; self.succion_w_ml = 0.0; self.fuera_b_ml = 0.0; self.fuera_w_ml = 0.0
        self.humo_aspirado = 0; self.aspirando = {}; self.irrigando = {}; self.t_prev = None

    # --- instrumentos
    def preparar(self, tools):
        """La canula (rol succion) no agarra ni da energia: jaw ABIERTA y sin cautery para el resto del paso."""
        self._tools = tools or {}; self._cmd = {}
        if not self.succ or not tools:
            return tools
        out = {}
        for h, tl in tools.items():
            if tl.get("role") == "succion" and tl.get("pos") is not None:
                self._cmd[h] = (np.asarray(tl["pos"], float), tl.get("jaw") == "CERRADA", bool(tl.get("cautery")))
                tl = {**tl, "jaw": "ABIERTA", "cautery": False}
            out[h] = tl
        return out

    # --- fuentes
    def _nueva(self, b, x):
        sts = self.t.scene.structures; s = self.s
        if b.get("vaso") is not None:
            st = next((q for q in sts if q["name"] == b["vaso"]), {})
            kind = str(st.get("kind", "")); r = float(st.get("radius", 0.001))
            tipo = "arterial" if "arter" in kind else ("venoso" if "ven" in kind else "bilis")
            vi = None
        else:
            tipo = tipo_visual(self.t, b)
            if tipo == "arterial":
                name, _ = self.t.nearest_critical(b["p"])
                r = float(next((q.get("radius", 0.001) for q in sts if q["name"] == name), 0.001))
            else:
                r = float(s["r_menor_mm" if tipo == "menor" else "r_venoso_mm"]) / 1000.0
            F = self.t.surface(); vs = np.unique(np.asarray(F).ravel()) if len(F) else np.arange(len(x))
            vi = int(vs[int(np.argmin(np.linalg.norm(x[vs] - np.asarray(b["p"], float), axis=1)))])
        ov = b.get("fluido")                                  # 1.3.64 API de fuentes (F4): {"tipo": "venoso"|"arterial"|"menor"|"bilis", "r_mm": x}
        if isinstance(ov, dict):
            tipo = ov.get("tipo", tipo); r = float(ov["r_mm"]) / 1000.0 if "r_mm" in ov else r
        if self.sangra:
            b["tipo_proc"] = tipo                            # 1.3.64: solo con sangrado_proc.on (si no, el monopolar sigue coagulando)
        Q = caudal(r, s) if tipo in SANGRE else 0.0
        if tipo in SANGRE and self.sangra:
            self.t._event("sangrado_proc", self.t.t, clase=tipo, q_ml_s=round(Q, 3), r_mm=round(r * 1000, 2),
                          **({"estructura": b["vaso"]} if b.get("vaso") else {}))
        return {"b": b, "tipo": tipo, "r": r, "Q": Q, "vi": vi, "k": 1.0, "sello": 0.0, "ml": 0.0, "q": 0.0,
                "stop": None, "como": None}

    def _pos(self, f, x):
        return x[f["vi"]].astype(float) if f["vi"] is not None else np.asarray(f["b"]["p"], float)

    def _parar(self, f, now, como):
        f["stop"] = float(now); f["como"] = como; f["q"] = 0.0
        if f["b"].get("coag") is None:
            f["b"]["coag"] = float(now)
        self.t._event("sangrado_detenido", now, clase=f["tipo"], como=como, ml=round(f["ml"], 2),
                      control_s=round(float(now) - float(f["b"]["t0"]), 2))

    def _flujo(self, f, p, now, dt):
        s = self.s; b = f["b"]
        if f["stop"] is not None or f["tipo"] not in SANGRE or not self.sangra:
            return 0.0
        if b.get("coag") is not None:                       # energia (venoso/menor) o vaso vivo sellado (F2)
            self._parar(f, b["coag"], "vaso_sellado" if b.get("vaso") else "coagulacion"); return 0.0
        if f["tipo"] != "arterial" and now - float(b["t0"]) >= float(s["venoso_coag_s"]):
            self._parar(f, now, "coagulo_espontaneo"); return 0.0
        rp = float(s["presion_radio_mm"]) / 1000.0; pres = False; sell = False
        for h, tl in self._tools.items():
            q = tl.get("pos")
            if q is None or tl.get("role") == "succion" or tl.get("jaw") != "CERRADA":
                continue
            d = float(np.linalg.norm(np.asarray(q, float) - p))
            if d <= rp:
                pres = True
                if (f["tipo"] == "arterial" and b.get("vaso") is None and tl.get("role") == "bipolar" and tl.get("cautery")):
                    f["sello"] += dt; sell = True; f["sello_t"] = float(now)
                    if f["sello"] >= T_SELLO.get(tl.get("modo_energia") or "Max", 1.0) * SELLADO_OK:
                        self._parar(f, now, "bipolar"); return 0.0
        if not sell and f["sello"] > 0.0 and now - f.get("sello_t", now) > float(s.get("sello_reinicio_s", 0.3)):
            f["sello"] = 0.0                                # 1.3.64 (Phys): el sellado exige contacto continuo (no se acumula a trozos)
        tgt = float(s["presion_factor"]) if pres else 1.0
        f["k"] += (tgt - f["k"]) * (1.0 - math.exp(-dt / max(1e-3, float(s["presion_tau_s"]))))
        q = pulso(f["Q"], now - float(b["t0"]), s) if f["tipo"] == "arterial" else f["Q"]
        return q * f["k"] * float(b.get("q_mult", 1.0))      # 1.3.64: F4 (rezumado de grapas, etc.) escala el caudal desde fuera

    # --- alturas (heightmap exacto, como SangradoVis)
    def _altura(self, P):
        out = np.full(len(P), np.nan)
        ok = (P[:, 0] >= 0) & (P[:, 0] < self.W) & (P[:, 1] >= 0) & (P[:, 1] < self.H)
        if ok.any():
            ix = (P[ok, 0] / self.W * G).astype(int); iy = (P[ok, 1] / self.H * G).astype(int)
            hz = self.charco.h[ix, iy].copy(); nf = ~np.isfinite(hz)
            if nf.any():
                hc = self.t.height_cells(ix[nf], iy[nf], G); hz[nf] = np.where(hc < 0, 0.0, hc)
            out[ok] = hz
        return out

    def _fijar(self, caja, hz):
        """Alturas de la caja; una celda sin tejido (-1) rodeada de tejido es un hueco del heightmap (artefacto de un
        tet suelto, o una grieta de una celda): toma el minimo de sus vecinas con tejido si tiene >= 3; si no = fondo (0)."""
        hz = np.asarray(hz, float).copy(); neg = hz <= 1e-6          # sin tejido (-1) o en el fondo (0)
        if neg.any():
            P = np.pad(np.where(neg, np.inf, hz), 1, constant_values=np.inf)
            nb = np.minimum.reduce([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])
            cnt = sum((np.isfinite(x)).astype(int) for x in (P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]))
            fill = neg & (cnt >= 3)
            hz[fill] = nb[fill]; hz[neg & ~fill] = 0.0
        self.charco.fijar_alturas(caja, hz)

    def _alturas(self, caja, refrescar):
        i0, i1, j0, j1 = caja; ch = self.charco
        sub = ch.h[i0:i1 + 1, j0:j1 + 1]; nf = ~np.isfinite(sub)
        if nf.any():
            I = np.nonzero(nf.any(1))[0]; J = np.nonzero(nf.any(0))[0]
            b = (i0 + I[0], i0 + I[-1], j0 + J[0], j0 + J[-1])
            II, JJ = np.meshgrid(np.arange(b[0], b[1] + 1), np.arange(b[2], b[3] + 1), indexing="ij")
            self._fijar(b, self.t.height_cells(II, JJ, G))
        if refrescar:
            r0 = i0 + self.fila % (i1 - i0 + 1)
            II, JJ = np.meshgrid(np.arange(r0, r0 + 1), np.arange(j0, j1 + 1), indexing="ij")
            self._fijar((r0, r0, j0, j1), self.t.height_cells(II, JJ, G))
            self.fila = (r0 + 1 - i0) % (i1 - i0 + 1)

    def _verter(self, p, vol_m3, agua):
        if self.charco.dentro(p):
            self.charco.verter(*self.charco.celda(p), vol_m3, agua=agua)
        elif agua:
            self.fuera_w_ml += vol_m3 / self.esc
        else:
            self.fuera_b_ml += vol_m3 / self.esc

    def _emitir_agua(self, p, n, vol, seed):
        n = int(min(n, self.agua.cap - len(self.agua.d)))
        if n <= 0:
            return
        rng = np.random.default_rng(seed)
        v = np.stack([rng.normal(0, 0.03, n), rng.normal(0, 0.03, n), rng.uniform(-0.45, -0.25, n)], 1)
        p0 = np.asarray(p, float) + rng.normal(0, 0.0004, (n, 3))
        self.agua.d = np.concatenate([self.agua.d, np.concatenate([p0, v, np.zeros((n, 1))], 1)])
        self.agua.vol = np.concatenate([self.agua.vol, np.full(n, vol)])

    # --- ciclo
    def update(self, now, dt):
        t = self.t; now = float(now); dt = float(np.clip(dt, 0.0, 0.1))
        x = t.positions()
        while len(self.fuentes) < len(t.bleeds):
            self.fuentes.append(self._nueva(t.bleeds[len(self.fuentes)], x))
        celdas = []
        for i, f in enumerate(self.fuentes):
            p = self._pos(f, x)
            q = self._flujo(f, p, now, dt); f["q"] = q
            if q <= 0:
                continue
            ml = q * dt; f["ml"] += ml; self.emitido_ml += ml; vol = ml * self.esc
            if self.charco.dentro(p):
                celdas.append(self.charco.celda(p))
            if f["tipo"] == "arterial":
                rate = float(self.s["gotas_s"]) * q / max(f["Q"], 1e-9)
                f["gacc"] = f.get("gacc", 0.0) + rate * dt        # 1.3.64 (Phys): acumulador (antes int(rate dt + 0.5): dependia del fps)
                n = int(f["gacc"]); f["gacc"] -= n
                if n > 0:
                    nl = len(self.gotas.d)
                    self.gotas.emitir(p, "arterial", n, vol / n, zlib.crc32(f"p{i}:{round(now * 1000)}".encode()))
                    lo, hi = self.s["chorro_v_m_s"]
                    if len(self.gotas.d) > nl:
                        vz = self.gotas.d[nl:, 5]
                        if str(self.s.get("chorro_pulso", False)).strip().lower() in ("1", "true", "on", "yes"):
                            fase = float(np.clip((q / max(f["Q"], 1e-9) - float(self.s["pulso_base"])) / max(float(self.s["pulso_amp"]), 1e-9), 0.0, 1.0))
                            u = np.clip((vz - 0.5) / 0.4, 0.0, 1.0)             # dispersion de la propia gota
                            vz = lo + (hi - lo) * (0.6 * fase + 0.4 * u)        # sistole = chorro alto, diastole = bajo
                        self.gotas.d[nl:, 5] = np.clip(vz, lo, hi)
                    vol -= float(self.gotas.vol[nl:].sum())
            if vol > 1e-18:
                self._verter(p, vol, False)
        self.aspirando, self.irrigando = {}, {}
        for h, (p, asp, irr) in sorted(self._cmd.items()):
            if asp:
                self.aspirando[h] = p
                if self.charco.dentro(p):
                    ix, iy = self.charco.celda(p)
                    if p[2] - self.charco.nivel(ix, iy) <= float(self.su["alcance_mm"]) / 1000.0:
                        vb, vw = self.charco.retirar(p, float(self.su["radio_mm"]) / 1000.0, float(self.su["tasa_ml_s"]) * dt * self.esc)
                        self.succion_b_ml += vb / self.esc; self.succion_w_ml += vw / self.esc
                if len(t.smoke):
                    k = np.linalg.norm(t.smoke[:, :3] - p, axis=1) > float(self.su["humo_radio_mm"]) / 1000.0
                    self.humo_aspirado += int((~k).sum()); t.smoke = t.smoke[k]
            if irr:
                self.irrigando[h] = p
                ml = float(self.su["irrigacion_ml_s"]) * dt; self.irrigado_ml += ml
                n = max(1, int(float(self.su["gotas_agua_s"]) * dt + 0.5))
                nl = len(self.agua.d)
                self._emitir_agua(p, n, ml * self.esc / n, zlib.crc32(f"w{h}:{round(now * 1000)}".encode()))
                rest = ml * self.esc - float(self.agua.vol[nl:].sum())
                if rest > 1e-18:
                    self._verter(p, rest, True)
                if self.charco.dentro(p):
                    celdas.append(self.charco.celda(p))
        for gs, agua in ((self.gotas, False), (self.agua, True)):
            caen, vols = gs.paso(dt, self._altura)
            for q_, v_ in zip(caen, vols):
                self._verter(q_, v_, agua)
        caja = self.charco.region(celdas)
        c = SANGRADO_VIS
        if caja is not None:
            self._alturas(caja, self.acc + dt >= c["dt_charco_s"])
            self.acc += dt; k = 0
            while self.acc >= c["dt_charco_s"] and k < c["max_subpasos"]:
                self.charco.paso(c["dt_charco_s"]); self.acc -= c["dt_charco_s"]; k += 1
            self.acc = min(self.acc, c["dt_charco_s"])

    # --- metricas
    def control_s(self):
        now = self.t.t
        return float(sum((f["stop"] if f["stop"] is not None else now) - float(f["b"]["t0"])
                         for f in self.fuentes if f["tipo"] in SANGRE and f["ml"] > 0))

    def balance(self):
        """ml de sangre y de agua: emitido frente a (charco + en vuelo + aspirado + fuera)."""
        e = self.esc
        b = (self.charco.vol_sangre() + float(self.gotas.vol.sum())) / e + self.succion_b_ml + self.fuera_b_ml
        w = (self.charco.vol_agua() + float(self.agua.vol.sum())) / e + self.succion_w_ml + self.fuera_w_ml
        return {"sangre_emitida_ml": self.emitido_ml, "sangre_contada_ml": b, "agua_irrigada_ml": self.irrigado_ml, "agua_contada_ml": w}

    def report(self):
        bal = self.balance()
        return {"sangrado_proc": self.sangra, "succion": self.succ,
                "sangre_ml": round(self.emitido_ml, 2), "sangrado_control_s": round(self.control_s(), 2),
                "succion_ml": round(self.succion_b_ml + self.succion_w_ml, 2), "succion_sangre_ml": round(self.succion_b_ml, 2),
                "irrigacion_ml": round(self.irrigado_ml, 2), "charco_sangre_ml": round(self.charco.vol_sangre() / self.esc, 2),
                "charco_agua_ml": round(self.charco.vol_agua() / self.esc, 2), "humo_aspirado": int(self.humo_aspirado),
                "balance": {k: round(v, 3) for k, v in bal.items()},
                "fuentes": [{"tipo": f["tipo"], "r_mm": round(f["r"] * 1000, 2), "Q_ml_s": round(f["Q"], 3), "ml": round(f["ml"], 2),
                             "t0": round(float(f["b"]["t0"]), 2), "detenido": None if f["stop"] is None else round(f["stop"], 2),
                             "como": f["como"], **({"estructura": f["b"]["vaso"]} if f["b"].get("vaso") else {})}
                            for f in self.fuentes]}
