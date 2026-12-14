"""1.3.61 Bloque D F2 (Phys, SPEC_BLOQUE_D.md §F2): VASOS VIVOS. Sellado, corte y retroceso de los cabos.

Con sim3d_gpu.vaso_proc.on (OFF por defecto; OFF = 1.3.60 bit a bit, ni un objeto nuevo):
  * Cada estructura ligable (ligate y no critica; en la colecistectomia: conducto cistico y A. cistica) es una curva
    CurveXPBD (vaso.nodos nodos, extremos con pin) con PRETENSION: reposo L = L0 / lambda (vaso.prestretch 1.2,
    rango 1.1-1.5). Sus nodos se escriben cada frame en solver.sa/sb/sr (ns fijo: la estructura se remuestrea a
    vaso.nodos puntos al construir la escena).
  * Cortar = enmascarar la arista: los dos cabos se retraen ~(1 - 1/lambda) L_cabo con vaso.damping 0.15 (amortiguado
    por frame, como CurveXPBD). La arista cortada deja radio 1e-5 en el solver (sin capsula).
  * Sellado/corte: VesselEnergyModel.update (1.3.51) con los roles de app3d.instr (bipolar = sello, T_SELLO 1.0/1.5 s,
    APLANAMIENTO 0.55, SELLADO_OK 0.95; tijera = corte; monopolar), con un constructor desde polilinea (VesselPoly).
    Corte entre sellos separados >= 6 mm = corte limpio; sin sellar = sangrado arterial (va a tissue.bleeds y se
    coagula como siempre). La compuerta CVS queda intacta: un corte limpio sin CVS cuenta como ligadura antes de CVS.
  * Zonas de clip/corte de Anat (P1, spec_col_lapmentor.md §3d), solo con el contexto encendido e invisibles:
    clasifican cada sello y cada corte por longitud de arco desde pts[0] (mm). No hay rol de clip: el sello bipolar
    hace de clip.
Valores APROXIMADOS (docentes, no validados clinicamente)."""
import math

import numpy as np

from .curve_xpbd import CurveXPBD
from .tool_collider import point_segment
from .vessel_energy import SELLADO_OK, Vessel, VesselEnergyModel, VesselSegment

VASO_PROC_DEFECTO = {"on": False, "legacy": True}
VASO_DEFECTO = {"prestretch": 1.2, "damping": 0.15, "nodos": 10, "compliance": 2.5, "masa_efectiva_kg": 0.03,
                "sub_seg": 4, "separacion_corte_mm": 6.0}
PRESTRETCH_MIN, PRESTRETCH_MAX = 1.1, 1.5
R_CORTADO = 1e-5


def vaso_proc_on(cfg):
    return bool((cfg.get("vaso_proc") or {}).get("on", False))


def parametros(cfg):
    p = {**VASO_DEFECTO, **(cfg.get("vaso") or {})}
    p["prestretch"] = float(np.clip(float(p["prestretch"]), PRESTRETCH_MIN, PRESTRETCH_MAX))
    p["nodos"] = int(max(3, int(p["nodos"])))
    return p


def remuestrear(pts, n):
    """Polilinea -> n puntos equiespaciados en longitud de arco (mismos extremos)."""
    P = np.asarray(pts, float)
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(P[1:] - P[:-1], axis=1))])
    u = np.linspace(0.0, d[-1], int(n))
    return np.stack([np.interp(u, d, P[:, k]) for k in range(3)], axis=1)


def radios_por_arco(pts, radii, n):
    """Radios de la polilinea original (uno por punto) -> n nodos equiespaciados en arco (mismo criterio que remuestrear)."""
    P = np.asarray(pts, float); R = np.asarray(radii, float)
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(P[1:] - P[:-1], axis=1))])
    return np.interp(np.linspace(0.0, d[-1], int(n)), d, R)


def ligables(cfg):
    return [s for s in cfg.get("structures", []) if s.get("ligate") and not s.get("critical")]


def preparar_cfg(cfg):
    """vaso_proc ON: copia de cfg con las estructuras ligables remuestreadas a vaso.nodos puntos (radio constante)."""
    if not vaso_proc_on(cfg):
        return cfg
    n = parametros(cfg)["nodos"]
    sts = []
    for s in cfg.get("structures", []):
        if s.get("ligate") and not s.get("critical"):
            s = {**s, "pts": [list(map(float, q)) for q in remuestrear(s["pts"], n)], "pts_orig": s["pts"]}
            if s.get("radii") is not None:      # 1.3.63 (Phys): radio por nodo interpolado por longitud de arco
                rn = radios_por_arco(s["pts_orig"], s["radii"], n)
                s["radius"] = float(np.mean(rn)); s["radios_nodo"] = [float(q) for q in rn]; s.pop("radii")
        sts.append(s)
    return {**cfg, "structures": sts}


class VasoCurva(CurveXPBD):
    """CurveXPBD con aristas cortadas (mascara): la arista k y las flexiones (k-1, k+1) que la cruzan no se resuelven."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cut = np.zeros(self.n - 1, bool); self.lam = 1.0

    def stretch(self):
        """1.3.63 (Phys): estiramiento por arista respecto a la longitud ORIGINAL (L*lambda): el reposo pretensado lee 1,0."""
        return super().stretch() / max(float(self.lam), 1e-9)

    def _solve_dist(self, idx_i, idx_j, rest, alpha_t, lam):
        if self.cut.any() and len(idx_i):
            bad = self.cut[idx_i] if int(idx_j[0] - idx_i[0]) == 1 else (self.cut[idx_i] | self.cut[idx_i + 1])
            if bad.any():
                m = ~bad
                idx_i, idx_j, rest, lam = idx_i[m], idx_j[m], rest[m], lam[m]
                if not len(idx_i):
                    return lam
        return super()._solve_dist(idx_i, idx_j, rest, alpha_t, lam)


class VesselPoly(Vessel):
    """Vessel (1.3.51) desde una polilinea: 'sub' VesselSegment por arista de la curva. s (m) = longitud de arco EN
    REPOSO (geometria original) desde pts[0]: las zonas no se desplazan al retraerse los cabos."""

    def __init__(self, name, pts, r0, sub=4, arterial=True, biliar=False):
        P = np.asarray(pts, float)
        self.name, self.arterial, self.sub = name, bool(arterial), max(1, int(sub))
        self.biliar = bool(biliar)                   # 1.3.63 (Anat): corte sin clipar = fuga biliar
        self.length = float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum())
        self.a, self.b = P[0].copy(), P[-1].copy()
        rn = np.broadcast_to(np.asarray(r0, float), (len(P),))      # 1.3.63: escalar o radio por nodo
        tt = (np.arange(self.sub) + 0.5) / self.sub
        rs = [float(rn[e] + q * (rn[e + 1] - rn[e])) for e in range(len(P) - 1) for q in tt]
        self.segs = [VesselSegment(np.zeros(3), np.zeros(3), r_, r_) for r_ in rs]
        self.update_nodes(P)

    def update_nodes(self, X):
        """1.3.63 (Phys): vectorizado (mismos valores: X[e] + t (X[e+1] - X[e]))."""
        X = np.asarray(X, float)
        t = np.linspace(0.0, 1.0, self.sub + 1)
        D = X[1:] - X[:-1]
        P0 = (X[:-1, None, :] + t[None, :-1, None] * D[:, None, :]).reshape(-1, 3)
        P1 = (X[:-1, None, :] + t[None, 1:, None] * D[:, None, :]).reshape(-1, 3)
        self._P0, self._P1 = P0, P1
        for sg, a, b in zip(self.segs, P0, P1):
            sg.p0 = a; sg.p1 = b

    def edge_of(self, k):
        return int(k) // self.sub

    def locate(self, p):
        """1.3.63 (Phys): vectorizado con numpy (misma formula que point_segment; empate -> el primero)."""
        ok = np.array([not sg.cut for sg in self.segs])
        if not ok.any():
            return 1e9, 0.0, 0
        p = np.asarray(p, float); A = self._P0; AB = self._P1 - A
        L2 = np.einsum("ij,ij->i", AB, AB)
        t = np.where(L2 < 1e-12, 0.0, np.clip(np.einsum("ij,ij->i", p - A, AB) / np.maximum(L2, 1e-300), 0.0, 1.0))
        d = np.linalg.norm(p - (A + t[:, None] * AB), axis=1)
        d = np.where(ok, d, np.inf); k = int(np.argmin(d))
        return float(d[k]), (k + float(t[k])) * self.seg_len(), k


def _zonas_de(nombre, zonas):
    for k, z in (zonas or {}).items():
        if not k.startswith("_") and nombre.startswith(k):
            return z
    return None


def clasificar_ext(a_mm, b_mm, zonas):
    """1.3.63 (Anat): sello/clip [a, b] mm -> 'prohibida' si TOCA la zona prohibida; si no, la zona de su centro."""
    pr = (zonas or {}).get("prohibida")
    if pr is not None and a_mm <= float(pr[1]) and b_mm >= float(pr[0]):
        return "prohibida"
    return clasificar(0.5 * (a_mm + b_mm), zonas)


def clasificar(s_mm, zonas):
    """mm de arco -> nombre de zona de Anat (prohibida/proximal1/proximal2/corte/distal) o 'fuera'."""
    for nom, (a, b) in (zonas or {}).items():
        if not nom.startswith("_") and a <= s_mm <= b:
            return nom
    return "fuera"


class VasosProc:
    """Estado de los vasos vivos de un Tissue3D (solo con vaso_proc.on)."""

    def __init__(self, tissue, cfg):
        self.t = tissue; self.cfg = cfg; self.p = parametros(cfg)
        lam = self.p["prestretch"]; self.lam = lam
        self.legacy = bool((cfg.get("vaso_proc") or {}).get("legacy", True))
        sts = tissue.scene.structures
        self.idx = [i for i, s in enumerate(sts) if s.get("ligate") and not s.get("critical")]
        self.curvas, self.vasos, self.zonas, self.map = [], [], [], []
        seg_ini = getattr(tissue.solver, "seg_ini", None) or {}
        for i in self.idx:
            s = sts[i]; P = np.asarray(s["pts"], float)
            c = VasoCurva(P, masa_total=float(self.p["masa_efectiva_kg"]), compliance_dist=float(self.p["compliance"]),
                          compliance_bend=10.0, gravity=(0.0, 0.0, 0.0), damping=float(self.p["damping"]),
                          self_collision=False, lra=False)
            c.L = c.L / lam; c.L2 = c.L2 / lam
            c.pin(0); c.pin(c.n - 1)
            self.curvas.append(c)
            rr = s.get("radios_nodo"); r0_ = np.asarray(rr, float) if rr is not None and len(rr) == len(P) else float(s["radius"])
            self.vasos.append(VesselPoly(s["name"], P, r0_, self.p["sub_seg"], arterial=s.get("kind") == "arteria",
                                         biliar=s.get("kind") == "biliar"))
            c.lam = lam                              # 1.3.63 (Phys): stretch() normalizado por lambda (reposo = 1,0)
            self.zonas.append(_zonas_de(s["name"], cfg.get("vaso_zonas")))
            self.map.append(seg_ini.get(i))          # (inicio, n) en solver.sa/sb/sr
        z0 = float(np.mean([v.a[2] for v in self.vasos] + [v.b[2] for v in self.vasos])) if self.vasos else 0.0
        mp = {"separacion_sellos_mm": float(self.p["separacion_corte_mm"]), "z_tol_mm": 25.0,
              "ancho_clip_mm": float((cfg.get("clip") or {}).get("ancho_mm", 2.0))}
        from .sangrado_proc import sangrado_on
        if sangrado_on(cfg):                         # 1.3.62 F3: el arterial solo se controla con bipolar hasta SELLADO_OK
            mp["control_estricto"] = True
        self.model = VesselEnergyModel(self.vasos, z0, p=mp)
        self._ev = 0; self._bleed_map = []          # [(Bleed del modelo, dict de tissue.bleeds)]
        self._sellos = [set() for _ in self.vasos]
        self.sellados = 0; self.sellos_prohibida = 0; self.cortes = []; self.sellos = []
        self.clips_n = 0; self.sellos_energia_conducto = 0; self._clip_ev = 0   # 1.3.63 (Anat): sin puntuacion
        self.version = 0; self._r = np.array([float(sts[i]["radius"]) for i in self.idx])
        self._sa0 = None

    # --- ciclo (antes de paso_solver)
    def update(self, now, tools, dt):
        now = float(now); tl = {}
        for h, t_ in (tools or {}).items():
            if t_.get("pos") is not None:
                tl[h] = t_
        for c, v in zip(self.curvas, self.vasos):
            v.update_nodes(c.x)
        self.model.update(now, tl)
        self._sync_cortes()
        self._eventos(now)
        self._sync_sangrado(now)
        self._sellos_nuevos(now)
        for c in self.curvas:
            if c.cut.any() and getattr(c, "_quietos", 0) < 10:     # 1.3.62 (Phys): el cabo asentado deja de integrarse
                x_ = c.x.copy(); c.step(dt)
                c._quietos = getattr(c, "_quietos", 0) + 1 if float(np.abs(c.x - x_).max()) < 2e-6 else 0
        self._escribir_solver()

    def _sync_cortes(self):
        for c, v in zip(self.curvas, self.vasos):
            for k, sg in enumerate(v.segs):
                e = v.edge_of(k)
                if sg.cut and not c.cut[e]:
                    c.cut[e] = True; self.version += 1; c._quietos = 0

    def _vaso(self, nombre):
        for j, v in enumerate(self.vasos):
            if v.name == nombre:
                return j
        return None

    def _eventos(self, now):
        t = self.t
        for ev in self.model.eventos[self._ev:]:
            j = self._vaso(ev.get("vaso")); tipo = ev["tipo"]
            zona = clasificar(ev.get("s_mm", -1), self.zonas[j]) if (j is not None and self.zonas[j]) else None
            extra = {"zona": zona} if zona else {}
            if tipo == "clip" and j is not None:
                self._clip(j, ev, now); continue
            if tipo in ("corte_limpio", "sangrado_arterial", "fuga_biliar"):
                prox = self.proximales(j) if j is not None else 0     # 1.3.63 (Anat): solo se registra (sin puntuacion)
                self.cortes.append({"vaso": ev.get("vaso"), "s_mm": ev.get("s_mm"), "limpio": tipo == "corte_limpio",
                                    "proximales": prox, "proximales_ok": prox >= 2, "fuga": tipo == "fuga_biliar",
                                    "biliar": bool(j is not None and getattr(self.vasos[j], "biliar", False)), **extra})
                extra = {**extra, "proximales": prox}
            if tipo == "corte_limpio":
                t._event("vaso_corte_limpio", now, estructura=ev.get("vaso"), s_mm=ev.get("s_mm"), como=ev.get("como"), **extra)
                nom = ev.get("vaso")
                if nom not in t.vasos_ligados:
                    if t.cvs_ok(now):
                        t.vasos_ligados[nom] = round(now, 2)
                        t._event("vaso_ligado", now, estructura=nom, como="vaso_proc")
                        t._banner(f"VASO SELLADO Y CORTADO: {nom}", now)
                    else:
                        t._cvs_block(nom, now)
            elif tipo == "sangrado_arterial":
                t._event("vaso_sangrado_arterial", now, estructura=ev.get("vaso"), s_mm=ev.get("s_mm"), como=ev.get("como"), **extra)
                t._banner(f"CORTE SIN SELLAR: SANGRADO ARTERIAL ({ev.get('vaso')})", now, 2.5)
            elif tipo == "fuga_biliar":
                t._event("vaso_fuga_biliar", now, estructura=ev.get("vaso"), s_mm=ev.get("s_mm"), como=ev.get("como"), **extra)
                t._banner(f"CORTE SIN CLIPAR: FUGA BILIAR ({ev.get('vaso')})", now, 2.5)
            elif tipo == "lesion_vaso":
                t._event("vaso_lesion", now, estructura=ev.get("vaso"), como=ev.get("como"))
            elif tipo == "sangrado_controlado":
                t._event("vaso_sangrado_controlado", now, estructura=ev.get("vaso"))
        self._ev = len(self.model.eventos)

    def _sync_sangrado(self, now):
        known = {id(b) for b, _ in self._bleed_map}
        for b in self.model.bleeds:
            if id(b) not in known:
                d = {"p": b.pos.copy(), "t0": float(b.t0), "coag": None, "critica": False, "vaso": b.vessel.name}
                self.t.bleeds.append(d); self._bleed_map.append((b, d))
        for b, d in self._bleed_map:
            if b.controlled_t is not None and d["coag"] is None:
                d["coag"] = float(b.controlled_t)
            elif d["coag"] is not None and b.controlled_t is None:      # coagulado por el tejido (cauterio)
                b.controlled_t = float(d["coag"]); sg = b.vessel.segs[b.k]
                sg.sealed = 1.0; sg.charred = max(sg.charred, 0.3); sg.flatten(); self.version += 1

    def _clip(self, j, ev, now):
        v = self.vasos[j]; z = self.zonas[j]
        zona = clasificar_ext(ev["a_mm"], ev["b_mm"], z) if z else None
        self.clips_n += 1
        self.sellos.append({"vaso": v.name, "s_mm": ev["s_mm"], "a_mm": ev["a_mm"], "b_mm": ev["b_mm"], "como": "clip",
                            "biliar": bool(getattr(v, "biliar", False)), **({"zona": zona} if zona else {})})
        self.t._event("vaso_clip", now, estructura=v.name, s_mm=ev["s_mm"], a_mm=ev["a_mm"], b_mm=ev["b_mm"],
                      **({"zona": zona} if zona else {}))
        if zona == "prohibida":
            self.sellos_prohibida += 1
            self.t._event("sello_zona_prohibida", now, estructura=v.name, s_mm=ev["s_mm"], como="clip")
        self.version += 1

    def proximales(self, j):
        """Clips/sellos del vaso j en proximal1/proximal2 (registro para Oswaldo; no puntua)."""
        nom = self.vasos[j].name
        return sum(1 for s in self.sellos if s["vaso"] == nom and s.get("zona") in ("proximal1", "proximal2"))

    def _sellos_nuevos(self, now):
        """Sellos de energia nuevos. 1.3.63 (Phys): un tramo sellado que SOLAPA uno ya contado (crece o se funde) no
        es nuevo; (Anat): zona por extension (toca la prohibida -> prohibida) y los tramos solo de clip no son sellos."""
        for j, v in enumerate(self.vasos):
            L = v.seg_len()
            for a, b in v.seal_zones():
                key = (round(a, 4), round(b, 4))
                sol = {q for q in self._sellos[j] if q[0] <= key[1] + 1e-6 and key[0] <= q[1] + 1e-6}
                if sol:
                    self._sellos[j] = (self._sellos[j] - sol) | {key}; continue
                self._sellos[j].add(key)
                segs = v.segs[int(round(a / L)):int(round(b / L))]
                if segs and all(sg.clip for sg in segs):
                    continue                              # clip (ya registrado por el evento clip)
                self.sellados += 1
                s_mm = round(500.0 * (a + b), 1); a_mm = round(1000.0 * a, 2); b_mm = round(1000.0 * b, 2)
                zona = clasificar_ext(a_mm, b_mm, self.zonas[j]) if self.zonas[j] else None
                self.sellos.append({"vaso": v.name, "s_mm": s_mm, "a_mm": a_mm, "b_mm": b_mm, "como": "energia",
                                    "biliar": bool(getattr(v, "biliar", False)), **({"zona": zona} if zona else {})})
                self.t._event("vaso_sellado", now, estructura=v.name, s_mm=s_mm, **({"zona": zona} if zona else {}))
                if getattr(v, "biliar", False):       # 1.3.63 (Anat): energia en el conducto cistico (registro, sin puntuacion)
                    self.sellos_energia_conducto += 1
                    self.t._event("sello_energia_conducto", now, estructura=v.name, s_mm=s_mm)
                if zona == "prohibida":
                    self.sellos_prohibida += 1
                    self.t._event("sello_zona_prohibida", now, estructura=v.name, s_mm=s_mm)

    # --- solver (ns fijo)
    def segmentos_solver(self):
        """[(inicio, A (n,3), B (n,3), R (n,))] de cada vaso: aristas de la curva; arista cortada = radio 1e-5."""
        out = []
        for c, v, m, r0 in zip(self.curvas, self.vasos, self.map, self._r):
            if m is None:
                continue
            ini, n = m
            if n != c.n - 1:
                continue
            R = np.full(n, r0, np.float64)
            for e in range(n):
                rc = [sg.r_curr for sg in v.segs[e * v.sub:(e + 1) * v.sub]]
                R[e] = float(np.mean(rc))
            R[c.cut] = R_CORTADO
            out.append((ini, c.x[:-1].copy(), c.x[1:].copy(), R))
        return out

    def _escribir_solver(self):
        sv = self.t.solver; segs = self.segmentos_solver()
        if not segs or not hasattr(sv, "sa"):
            return
        if self._sa0 is None:
            self._sa0 = (sv.sa.to_numpy(), sv.sb.to_numpy(), sv.sr.to_numpy())
        A, B, R = (q.copy() for q in self._sa0)
        for ini, a, b, r in segs:
            A[ini:ini + len(a)] = a; B[ini:ini + len(b)] = b; R[ini:ini + len(r)] = r
        key = (A.tobytes(), B.tobytes(), R.tobytes())
        if getattr(self, "_last_key", None) == key:
            return
        self._last_key = key
        sv.sa.from_numpy(A.astype(np.float32)); sv.sb.from_numpy(B.astype(np.float32)); sv.sr.from_numpy(R.astype(np.float32))

    # --- render
    def piezas(self, i_struct):
        """Trozos continuos (sin aristas cortadas) del vaso de la estructura i:
        [(pts (k,3), radios (k,), colores VesselSegment.color() (k,3), peso del sello max(sealed, charred) (k,))]."""
        if i_struct not in self.idx:
            return None
        j = self.idx.index(i_struct); c = self.curvas[j]; v = self.vasos[j]
        rn = np.zeros(c.n); cn = np.zeros((c.n, 3)); sn = np.zeros(c.n); w = np.zeros(c.n)
        for k, sg in enumerate(v.segs):
            e = v.edge_of(k); f = (k % v.sub + 0.5) / v.sub
            for node, wt in ((e, 1.0 - f), (e + 1, f)):
                rn[node] += wt * sg.r_curr; cn[node] += wt * sg.color(); w[node] += wt
                sn[node] += wt * (sg.charred if sg.clip else max(sg.sealed, sg.charred))
        rn /= np.maximum(w, 1e-9); cn /= np.maximum(w, 1e-9)[:, None]; sn /= np.maximum(w, 1e-9)
        out = []; st = 0
        for e in range(c.n - 1):
            if c.cut[e]:
                if e > st:
                    out.append((c.x[st:e + 1].copy(), rn[st:e + 1].copy(), cn[st:e + 1].copy(), sn[st:e + 1].copy()))
                st = e + 1
        if c.n - 1 > st:
            out.append((c.x[st:].copy(), rn[st:].copy(), cn[st:].copy(), sn[st:].copy()))
        return out

    def clips_de(self, i_struct):
        """1.3.63: [(pos, dir, r)] de los clips del vaso de la estructura i (posicion actual del tramo clipado)."""
        if i_struct not in self.idx:
            return []
        j = self.idx.index(i_struct); v = self.vasos[j]; c = self.curvas[j]; out = []
        for cp in self.model.clips:
            if cp["vaso"] != v.name:
                continue
            e = v.edge_of(cp["k"]); f = (cp["k"] % v.sub + 0.5) / v.sub
            p = c.x[e] + f * (c.x[e + 1] - c.x[e]); d = c.x[e + 1] - c.x[e]
            out.append((p.astype(np.float32), (d / max(float(np.linalg.norm(d)), 1e-12)).astype(np.float32),
                        np.float32(v.segs[cp["k"]].r0)))
        return out

    def estado_gl(self, structures, max_seg):
        """segA/segB (como shader_realista.segmentos, con las aristas vivas de los vasos) y segS = (sealed, charred,
        r/r0, cut) por capsula. Devuelve (nseg, A, B, S)."""
        A = np.zeros((max_seg, 4), np.float32); B = np.zeros((max_seg, 4), np.float32); B[:, 3] = -99.0
        S = np.zeros((max_seg, 4), np.float32); S[:, 2] = 1.0
        k = 0
        for i, s in enumerate(structures):
            if i in self.idx:
                j = self.idx.index(i); c = self.curvas[j]; v = self.vasos[j]
                for e in range(c.n - 1):
                    if k >= max_seg:
                        break
                    sg = v.segs[e * v.sub:(e + 1) * v.sub]
                    A[k, :3] = c.x[e]; B[k, :3] = c.x[e + 1]; B[k, 3] = float(i)
                    A[k, 3] = 0.0 if c.cut[e] else float(np.mean([q.r_curr for q in sg]))
                    S[k] = (max((0.0 if q.clip else q.sealed) for q in sg), max(q.charred for q in sg),
                            float(np.mean([q.r_curr / max(q.r0, 1e-9) for q in sg])), 1.0 if c.cut[e] else 0.0)
                    k += 1
                continue
            p = np.asarray(s["pts"], float); rr = s.get("radii", s.get("radios_nodo"))
            for jj, (a, b) in enumerate(zip(p[:-1], p[1:])):
                if k >= max_seg:
                    break
                r_ = float(s["radius"]) if rr is None else 0.5 * (float(rr[jj]) + float(rr[jj + 1]))
                A[k, :3] = a; A[k, 3] = r_; B[k, :3] = b; B[k, 3] = float(i); k += 1
        return k, A, B, S

    def report(self):
        m = self.model
        return {"sellados_bipolares": int(self.sellados), "cortes_limpios": int(m.cortes_limpios),
                "cortes_sangrantes_proc": int(m.cortes_sangrantes), "lesiones": int(m.lesiones),
                "sangrado_ml": round(m.pool_ml(), 2), "sellos_zona_prohibida": int(self.sellos_prohibida),
                "fugas_biliares": int(m.fugas_biliares), "clips": int(self.clips_n), "sellos_energia_conducto": int(self.sellos_energia_conducto),
                "prestretch": self.lam, "legacy": self.legacy,
                "sellos": list(self.sellos), "cortes": list(self.cortes),
                "vasos": [{"nombre": v.name, "dividido": v.is_divided(), "sellado_max": round(max(s.sealed for s in v.segs), 2),
                           "retraccion_mm": round(1000.0 * self.retraccion(j), 2),
                           "estiramiento_max": round(float(self.curvas[j].stretch().max()), 3)} for j, v in enumerate(self.vasos)]}

    def retraccion(self, j):
        """Acortamiento (m) de la cuerda nodo-pin de los cabos respecto al reposo pretensado (0 sin corte)."""
        c = self.curvas[j]
        if not c.cut.any():
            return 0.0
        P0 = np.asarray(self.t.scene.structures[self.idx[j]]["pts"], float)
        return float(np.linalg.norm(c.x - P0, axis=1).max())
