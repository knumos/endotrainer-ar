"""Solver XPBD de tejido blando tetraedrico en Taichi (GPU/CPU).
Material neo-Hookeano estable como dos restricciones por tet (Macklin & Muller 2021): desviadora C_D=||F||_F
(compliance 1/(mu V)) e hidrostatica C_H=det F - (1+mu/lambda) (compliance 1/(lambda V)).
'Small steps' (Macklin 2019): muchos subpasos con 1 iteracion. Gauss-Seidel paralelo por bloques: 8 colores de
cubos que no comparten vertices; cada hilo resuelve en serie los tets de su cubo -> sin carreras ni atomicos,
determinista, 3 lanzamientos de kernel por subpaso. Colisiones con vasos/nervio/ureter (capsulas cinematicas) y con la punta del instrumento."""
import os
import numpy as np
import taichi as ti


def _on(v):
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "on", "yes", "si", "sí")


def home_k(tau, h):
    """1.3.60 F1 1.2: atraccion por subpaso a la forma de reposo, k_sub = 1 - exp(-h / tau_home) (tau inf -> 0)."""
    tau = np.asarray(tau, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(np.isfinite(tau) & (tau > 0), 1.0 - np.exp(-float(h) / np.where(tau > 0, tau, 1.0)), 0.0)
    return k.astype(np.float32)


def _propagar(lab, Ta, n):
    """Etiqueta minima por componente conexa de los tets Ta (propagacion + salto de punteros)."""
    if len(Ta):
        for _ in range(n):
            m = lab[Ta].min(1); new = lab.copy(); np.minimum.at(new, Ta.ravel(), np.repeat(m, 4))
            new = new[new]
            if np.array_equal(new, lab):
                break
            lab = new
    return lab

_XH_CACHE = {}                                   # 1.3.63 (Phys): asentar_home -> xh (por hash de la entrada)


def _xh_disco_dir():
    """1.3.65: carpeta de la cache en disco del reposo asentado (ENDOTRAINER_CACHE; por defecto la cache del usuario)."""
    import os
    d = os.environ.get("ENDOTRAINER_CACHE")
    if not d:
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        d = os.path.join(base, "endotrainer", "xh")
    return d


def _xh_disco_leer(key):
    import os
    if os.environ.get("ENDOTRAINER_XH_DISCO", "1") == "0":
        return None
    try:
        p = os.path.join(_xh_disco_dir(), key + ".npy")
        return np.load(p) if os.path.exists(p) else None
    except Exception:                                    # cache corrupta o sin permiso: se recalcula
        return None


def _xh_disco_escribir(key, arr):
    import os
    if os.environ.get("ENDOTRAINER_XH_DISCO", "1") == "0":
        return
    try:
        d = _xh_disco_dir(); os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, key + ".%d.tmp.npy" % os.getpid()); np.save(tmp, np.asarray(arr, np.float32)); os.replace(tmp, os.path.join(d, key + ".npy"))
        fs = sorted((os.path.getmtime(os.path.join(d, f)), f) for f in os.listdir(d) if f.endswith(".npy"))
        for _, f in fs[:-32]:                            # como mucho 32 entradas
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
    except Exception:
        pass

@ti.data_oriented
class XPBDSolver:
    def __init__(self, scene, cfg, csr=None):
        self.scene, self.cfg = scene, cfg
        n, m = len(scene.X), scene.n_tets
        self.n, self.m = n, m
        # variante 'rest-stable' (C_D = ||F|| - sqrt3, C_H = J - 1): sin deriva en reposo con pocas iteraciones (tubos rigidos)
        self.rs = bool(getattr(scene, "rest_stable", False))
        self.x = ti.Vector.field(3, ti.f32, n); self.xp = ti.Vector.field(3, ti.f32, n)
        self.v = ti.Vector.field(3, ti.f32, n); self.x0 = ti.Vector.field(3, ti.f32, n)
        self.w = ti.field(ti.f32, n); self.w0 = ti.field(ti.f32, n)
        self.grab = ti.field(ti.i32, n); self.goff = ti.Vector.field(3, ti.f32, n)
        self.push = ti.Vector.field(3, ti.f32, n)
        self.home = ti.field(ti.f32, n)   # atraccion suave a la forma de reposo por subpaso (soporte de mesenterio/puntos de apoyo)
        self.home.from_numpy(np.asarray(getattr(scene, "home_k", np.zeros(n)), np.float32))   # desplazamiento externo por subpaso (p.ej. tension del hilo)
        # 1.3.60 Bloque D F1 (Phys). 1.1 amortiguamiento XPBD por restriccion (Macklin et al. 2016, ec. 26):
        # dl = (-C - gamma grad C.(x - x_prev)) / ((1 + gamma) sum w|grad C|^2 + alpha~), gamma = tau_d / h.
        # amort.on = false (defecto): ti.static elimina el termino y el kernel es el de 1.3.58 bit a bit.
        am = cfg.get("amort") or {}
        self.amort_on = _on(am.get("on", False))
        self.amort_tau = float(min(0.01, max(0.002, float(am.get("tau_s", 0.004)))))
        # 1.3.60 F1b (Phys): RETORNO GUIADO tras soltar (cfg "retorno"). Las particulas soltadas no vuelven solas en ~1 frame:
        # siguen cinematicamente x(t) = x0 + (x_soltar - x0) e^(-t/tau) (como si siguieran agarradas, sin pinza) hasta que el
        # resto del desplazamiento es < fin_frac; el tejido vecino las sigue de forma cuasi estatica (sin rebote ni undershoot).
        rt = cfg.get("retorno") or {}
        self.rel_on = _on(rt.get("on", False))
        # 1.3.74 (Phys P0-2): corregir tets invertidos en la restriccion hidrostatica (J acotado a max(J, -0,2) y, si J < 0,
        # gradiente del volumen con signo). OFF: ti.static lo elimina y el kernel es el de 1.3.73 bit a bit.
        self.desinv_on = _on((cfg.get("malla") or {}).get("desinvertir", False))
        # 1.3.74 (Phys P1-3): tear.medida = "lambda_max" (OFF: "frob" = ||F||_F / sqrt3, bit a bit). Umbrales de tear/grasp en
        # lambda_max: APROXIMADO (ver README 1.3.74).
        self.lmax_on = str((cfg.get("tear") or {}).get("medida", "frob")).strip().lower() in ("lambda_max", "lmax")
        self.rel_tau = float(min(0.4, max(0.05, float(rt.get("tau_s", 0.12)))))
        self.rel_fin = float(min(0.1, max(0.002, float(rt.get("fin_frac", 0.012)))))
        self._rel_age = None
        k_rel = n if self.rel_on else 1          # apagado: campos de 1 elemento (no se leen: rp = 0)
        self.rpin = ti.field(ti.i32, k_rel); self.rd = ti.Vector.field(3, ti.f32, k_rel); self.rtg = ti.Vector.field(3, ti.f32, k_rel); self.rfac = ti.field(ti.f32, 2)
        # 1.2 soporte local (scene.tau_home por vertice; home_k = 1 - exp(-h / tau) se recalcula si cambia h)
        tau = getattr(scene, "tau_home", None)
        self._home_tau = np.asarray(tau, np.float64) if tau is not None else None
        self._home_h = None
        # 1.3.61 (revision de Phys de F1): ancla de home = reposo ASENTADO (xh, asentar_home) y no x0 (~0,4 mm por encima);
        # mascara: los vertices sin tets o desconectados de los fijos tras _deactivate no vuelven (home_k = 0).
        # Soporte apagado: xh ES x0 (mismo campo) y el kernel no cambia.
        self.home_mask = np.ones(n, np.float32)
        self.xh = ti.Vector.field(3, ti.f32, n) if self._home_tau is not None else self.x0
        self.tet = ti.Vector.field(4, ti.i32, m); self.Dmi = ti.Matrix.field(3, 3, ti.f32, m)
        self.vol = ti.field(ti.f32, m); self.mu = ti.field(ti.f32, m); self.lam = ti.field(ti.f32, m)
        self.active = ti.field(ti.i32, m); self.stretch = ti.field(ti.f32, m)
        segs = [((-9.0, -9.0, -9.0), (-9.0, -9.0, -8.9), 1e-5)]   # segmento ficticio: campo nunca vacio
        self.seg_ini = {}                      # 1.3.61 (vaso_proc): indice de estructura -> (primer segmento, n)
        for si_, st in enumerate(scene.structures):
            n0_ = len(segs)
            if st.get("radii") is not None:    # 1.3.60: radio variable -> sub-segmentos de radio medio (<= 1 mm de salto)
                P = np.asarray(st["pts"], float); R = np.asarray(st["radii"], float)
                for i in range(len(P) - 1):
                    k = int(min(8, max(1, np.ceil(abs(R[i + 1] - R[i]) / 0.001))))
                    for j in range(k):
                        t0, t1 = j / k, (j + 1) / k
                        segs.append((P[i] + t0 * (P[i + 1] - P[i]), P[i] + t1 * (P[i + 1] - P[i]), R[i] + 0.5 * (t0 + t1) * (R[i + 1] - R[i])))
                self.seg_ini[si_] = (n0_, len(segs) - n0_)
                continue
            for i in range(len(st["pts"]) - 1):
                segs.append((st["pts"][i], st["pts"][i + 1], st["radius"]))
            self.seg_ini[si_] = (n0_, len(segs) - n0_)
        self.ns = len(segs)
        self.sa = ti.Vector.field(3, ti.f32, self.ns); self.sb = ti.Vector.field(3, ti.f32, self.ns)
        self.sr = ti.field(ti.f32, self.ns)
        self.sa.from_numpy(np.array([q[0] for q in segs], np.float32)); self.sb.from_numpy(np.array([q[1] for q in segs], np.float32))
        self.sr.from_numpy(np.array([q[2] for q in segs], np.float32))
        # 1.3.43 fisica_perf.colision_csr (OFF por defecto, pendiente de revision EndoPhys): lista CSR vertice ->
        # segmentos cercanos a su posicion de REPOSO. Ver _collide_csr (mismo resultado que la fuerza bruta).
        if csr is None:
            from .fisica_perf import fp_on
            csr = fp_on(cfg, "colision_csr")
        self.csr = bool(csr)
        if self.csr:
            self._build_vseg(scene.X.astype(np.float32), segs)
        self.tip = ti.Vector.field(3, ti.f32, 2); self.tip_prev = ti.Vector.field(3, ti.f32, 2)
        self.tip_r = ti.field(ti.f32, 2)
        B = scene.blocks
        self.cube_tets = ti.Vector.field(5, ti.i32, len(B["cube_tets"])); self.cube_tets.from_numpy(np.ascontiguousarray(B["cube_tets"], np.int32))
        self.cs = ti.field(ti.i32, 9); self.cs.from_numpy(np.ascontiguousarray(B["starts"], np.int32))
        self.tet.from_numpy(scene.T.astype(np.int32)); self.Dmi.from_numpy(scene.Dm_inv.astype(np.float32))
        self.vol.from_numpy(scene.vol.astype(np.float32)); self.mu.from_numpy(scene.mu.astype(np.float32))
        self.lam.from_numpy(scene.lam.astype(np.float32))
        self.x0.from_numpy(scene.X.astype(np.float32))
        self.w0.from_numpy(scene.inv_mass.astype(np.float32))
        self.reset()

    CSR_MARGIN = 0.045            # m: bola alrededor de x0[i] dentro de la cual basta la lista CSR

    def _build_vseg(self, X0, segs):
        """CSR vertice -> segmentos con dist(x0_i, segmento) <= r + CSR_MARGIN + 1 mm (orden de segmento creciente)."""
        n = len(X0)
        sa = np.array([q[0] for q in segs], np.float64); sb = np.array([q[1] for q in segs], np.float64)
        sr = np.array([q[2] for q in segs], np.float64); X = X0.astype(np.float64)
        near = np.zeros((n, len(segs)), bool)
        for k in range(len(segs)):
            ab = sb[k] - sa[k]; ab2 = max(float(ab @ ab), 1e-12)
            t_ = np.clip(((X - sa[k]) @ ab) / ab2, 0.0, 1.0)
            d_ = np.linalg.norm(X - (sa[k] + t_[:, None] * ab), axis=1)
            near[:, k] = d_ <= sr[k] + self.CSR_MARGIN + 1e-3
        counts = near.sum(1).astype(np.int32)
        starts = np.zeros(n + 1, np.int32); starts[1:] = np.cumsum(counts)
        ids = np.nonzero(near)[1].astype(np.int32)          # fila a fila: orden de segmento creciente
        self.vseg_start = ti.field(ti.i32, n + 1); self.vseg_start.from_numpy(starts)
        self.vseg_ids = ti.field(ti.i32, max(1, len(ids)))
        if len(ids):
            self.vseg_ids.from_numpy(ids)
        self.vseg_pairs = int(len(ids))

    def reset(self):
        self.x.copy_from(self.x0); self.xp.copy_from(self.x0); self.v.fill(0)
        self.w.copy_from(self.w0); self.grab.fill(0); self.goff.fill(0); self.push.fill(0)
        self.active.fill(1); self.stretch.fill(1.0)
        if self.rel_on:
            self.rpin.fill(0); self.rd.fill(0); self.rtg.fill(0); self.rfac.fill(0.0)
        if self._home_tau is not None:
            self.xh.copy_from(self.x0)
            if not np.all(self.home_mask == 1.0):
                self.home_mask = np.ones(self.n, np.float32); self._home_h = None
        self._rel_age = None
        self.tip.fill(-10.0); self.tip_prev.fill(-10.0); self.tip_r.fill(0.0)
        # D (puntas_args): copia en el host de las puntas escritas (evita leerlas de la GPU en cada paso)
        self._h_tip = np.full((2, 3), -10.0, np.float32); self._h_prev = np.full((2, 3), -10.0, np.float32)
        self._h_r = np.zeros(2, np.float32)
        self._owners = [None, None]

    def _perf_flags(self):
        """fisica-perf C (kernel_subpaso) y D (puntas_args), leidos una vez de cfg['fisica_perf']."""
        f = self.__dict__.get("_fp")
        if f is None:
            from .fisica_perf import fp_on
            f = self._fp = (fp_on(self.cfg, "kernel_subpaso"), fp_on(self.cfg, "puntas_args"))
        return f

    # ---------------------------------------------------------------- kernels
    @ti.kernel
    def _predict(self, dt: ti.f32, g: ti.f32, damp: ti.f32, a: ti.f32):
        for i in range(self.n):
            self.xp[i] = self.x[i]
            if self.grab[i] >= 0 and self.grab[i] > 0:
                h = self.grab[i] - 1
                self.x[i] = self.tip_prev[h] * (1 - a) + self.tip[h] * a + self.goff[i]
            elif self.w[i] > 0:
                rp = 0
                if ti.static(self.rel_on):
                    rp = self.rpin[i]
                if rp > 0:
                    self.x[i] = self.rtg[i] + self.rd[i] * (self.rfac[0] * (1 - a) + self.rfac[1] * a)
                else:
                    self.v[i] = self.v[i] * damp + ti.Vector([0.0, 0.0, g]) * dt
                    self.x[i] += self.v[i] * dt

    @ti.func
    def _lambda_max(self, F):
        """1.3.74 (Phys P1-3): raiz del autovalor mayor de F^T F (metodo trigonometrico para 3x3 simetrica)."""
        C = F.transpose() @ F
        q = C.trace() / 3.0
        A = C - q * ti.Matrix.identity(ti.f32, 3)
        p2 = (A[0, 0] ** 2 + A[1, 1] ** 2 + A[2, 2] ** 2 + 2.0 * (A[0, 1] ** 2 + A[0, 2] ** 2 + A[1, 2] ** 2)) / 6.0
        p = ti.sqrt(ti.max(p2, 1e-20))
        detB = (A / p).determinant()
        phi = ti.acos(ti.min(1.0, ti.max(-1.0, detB / 2.0))) / 3.0
        return ti.sqrt(ti.max(q + 2.0 * p * ti.cos(phi), 0.0))

    @ti.func
    def _project(self, t, dt2):
        idx = self.tet[t]
        x0, x1, x2, x3 = self.x[idx[0]], self.x[idx[1]], self.x[idx[2]], self.x[idx[3]]
        w0 = self.w[idx[0]] * ti.cast(self.grab[idx[0]] == 0, ti.f32)
        w1 = self.w[idx[1]] * ti.cast(self.grab[idx[1]] == 0, ti.f32)
        w2 = self.w[idx[2]] * ti.cast(self.grab[idx[2]] == 0, ti.f32)
        w3 = self.w[idx[3]] * ti.cast(self.grab[idx[3]] == 0, ti.f32)
        V = self.vol[t]; Dmi = self.Dmi[t]
        for c in ti.static(range(2)):
            Ds = ti.Matrix.cols([x1 - x0, x2 - x0, x3 - x0])
            F = Ds @ Dmi
            C = 0.0; dF = ti.Matrix.zero(ti.f32, 3, 3); alpha = 0.0
            if ti.static(c == 0):
                r = ti.sqrt((F.transpose() @ F).trace())
                C = r - (1.7320508 if ti.static(self.rs) else 0.0); dF = F / ti.max(r, 1e-6); alpha = 1.0 / (self.mu[t] * V * dt2)
                self.stretch[t] = r / 1.7320508
                if ti.static(self.lmax_on):     # 1.3.74 (Phys P1-3, OFF): estiramiento principal maximo (solo traccion)
                    self.stretch[t] = self._lambda_max(F)
            else:
                f0 = ti.Vector([F[0, 0], F[1, 0], F[2, 0]]); f1 = ti.Vector([F[0, 1], F[1, 1], F[2, 1]])
                f2 = ti.Vector([F[0, 2], F[1, 2], F[2, 2]])
                J = F.determinant()
                if ti.static(self.desinv_on):
                    C = ti.max(J, -0.2) - 1.0 - (0.0 if ti.static(self.rs) else self.mu[t] / self.lam[t])
                else:
                    C = J - 1.0 - (0.0 if ti.static(self.rs) else self.mu[t] / self.lam[t])
                dF = ti.Matrix.cols([f1.cross(f2), f2.cross(f0), f0.cross(f1)])
                alpha = 1.0 / (self.lam[t] * V * dt2)
            H = dF @ Dmi.transpose()
            g1 = ti.Vector([H[0, 0], H[1, 0], H[2, 0]]); g2 = ti.Vector([H[0, 1], H[1, 1], H[2, 1]])
            g3 = ti.Vector([H[0, 2], H[1, 2], H[2, 2]]); g0 = -(g1 + g2 + g3)
            if ti.static(self.amort_on):
                gam = self.amort_tau / ti.sqrt(dt2)
                sw = w0 * g0.norm_sqr() + w1 * g1.norm_sqr() + w2 * g2.norm_sqr() + w3 * g3.norm_sqr()
                den = (1.0 + gam) * sw + alpha
                if den > 1e-12:
                    gv = (g0.dot(x0 - self.xp[idx[0]]) + g1.dot(x1 - self.xp[idx[1]]) + g2.dot(x2 - self.xp[idx[2]])
                          + g3.dot(x3 - self.xp[idx[3]]))
                    dl = (-C - gam * gv) / den
                    x0 += w0 * dl * g0; x1 += w1 * dl * g1; x2 += w2 * dl * g2; x3 += w3 * dl * g3
            else:
                den = w0 * g0.norm_sqr() + w1 * g1.norm_sqr() + w2 * g2.norm_sqr() + w3 * g3.norm_sqr() + alpha
                if den > 1e-12:
                    dl = -C / den
                    x0 += w0 * dl * g0; x1 += w1 * dl * g1; x2 += w2 * dl * g2; x3 += w3 * dl * g3
        self.x[idx[0]] = x0; self.x[idx[1]] = x1; self.x[idx[2]] = x2; self.x[idx[3]] = x3

    @ti.kernel
    def _solve(self, dt2: ti.f32):
        for c in ti.static(range(8)):
            for k in range(self.cs[c], self.cs[c + 1]):
                ct = self.cube_tets[k]
                for q in range(5):
                    t = ct[q]
                    if t >= 0:
                        if self.active[t] == 1:
                            self._project(t, dt2)

    @ti.func
    def _seg_push(self, p, s):
        sa, sb = self.sa[s], self.sb[s]
        ab = sb - sa
        tt = ti.min(1.0, ti.max(0.0, (p - sa).dot(ab) / ab.norm_sqr()))
        q = sa + tt * ab; d = p - q; L = d.norm(); r = self.sr[s]
        if L < r:
            p = q + d / ti.max(L, 1e-7) * r
        return p

    @ti.func
    def _collide_csr(self, i, p):
        """1.3.43 colision_csr: solo los segmentos de la lista de i mientras p (y cada p intermedio) este a
        <= CSR_MARGIN de x0[i]: por la desigualdad triangular un segmento fuera de la lista queda a > r + 1 mm y no
        mueve p, asi que el resultado es el de la fuerza bruta (mismas operaciones en el mismo orden). Si p sale de
        la bola se repite con TODOS los segmentos desde el p inicial."""
        p0 = p; m2 = self.CSR_MARGIN * self.CSR_MARGIN
        ok = (p - self.x0[i]).norm_sqr() <= m2
        if ok:
            for k in range(self.vseg_start[i], self.vseg_start[i + 1]):
                p = self._seg_push(p, self.vseg_ids[k])
                if (p - self.x0[i]).norm_sqr() > m2:
                    ok = False
        if not ok:
            p = p0
            for s in range(self.ns):
                p = self._seg_push(p, s)
        return p

    @ti.kernel
    def _collide_update(self, dt: ti.f32, a: ti.f32):
        for i in range(self.n):
            rp = 0
            if ti.static(self.rel_on):
                rp = self.rpin[i]
            if self.w[i] > 0 and self.grab[i] == 0 and rp == 0:
                p = self.x[i] + self.push[i]
                p += (self.xh[i] - p) * self.home[i]
                if ti.static(self.csr):
                    p = self._collide_csr(i, p)
                else:
                    for s in range(self.ns):
                        sa, sb = self.sa[s], self.sb[s]
                        ab = sb - sa
                        tt = ti.min(1.0, ti.max(0.0, (p - sa).dot(ab) / ab.norm_sqr()))
                        q = sa + tt * ab; d = p - q; L = d.norm(); r = self.sr[s]
                        if L < r:
                            p = q + d / ti.max(L, 1e-7) * r
                for h in range(2):
                    if self.tip_r[h] > 0:
                        th = self.tip_prev[h] * (1.0 - a) + self.tip[h] * a
                        d = p - th; L = d.norm()
                        if L < self.tip_r[h]:
                            p = th + d / ti.max(L, 1e-7) * self.tip_r[h]
                if p[2] < 0.0:
                    p[2] = 0.0
                self.x[i] = p
                self.v[i] = (self.x[i] - self.push[i] - self.xp[i]) / dt   # el empuje del hilo es cuasi-estatico: no inyecta inercia
            else:
                self.v[i] = ti.Vector([0.0, 0.0, 0.0])
                if ti.static(self.rel_on):
                    if rp > 0:      # retorno guiado: la trayectoria manda sobre la proyeccion de este subpaso
                        self.x[i] = self.rtg[i] + self.rd[i] * (self.rfac[0] * (1 - a) + self.rfac[1] * a)

    # ------------------------------------------- fisica-perf C/D (los kernels de arriba quedan intactos)
    # C: mismas operaciones en el mismo orden que _predict/_solve/_collide_update, pero en UN kernel por subpaso
    # (bucles de nivel superior: Taichi los ejecuta en orden con barrera entre ellos). D: _set_tips.
    @ti.func
    def _pred_i(self, i, dt, g, damp, a, q0, q1, t0, t1):
        self.xp[i] = self.x[i]
        if self.grab[i] >= 0 and self.grab[i] > 0:
            q, t = q0, t0
            if self.grab[i] - 1 == 1:
                q, t = q1, t1
            self.x[i] = q * (1 - a) + t * a + self.goff[i]
        elif self.w[i] > 0:
            rp = 0
            if ti.static(self.rel_on):
                rp = self.rpin[i]
            if rp > 0:
                self.x[i] = self.rtg[i] + self.rd[i] * (self.rfac[0] * (1 - a) + self.rfac[1] * a)
            else:
                self.v[i] = self.v[i] * damp + ti.Vector([0.0, 0.0, g]) * dt
                self.x[i] += self.v[i] * dt

    @ti.func
    def _coll_i(self, i, dt, a, q0, q1, t0, t1, r0, r1):
        rp = 0
        if ti.static(self.rel_on):
            rp = self.rpin[i]
        if self.w[i] > 0 and self.grab[i] == 0 and rp == 0:
            p = self.x[i] + self.push[i]
            p += (self.xh[i] - p) * self.home[i]
            if ti.static(self.csr):
                p = self._collide_csr(i, p)
            else:
                for s in range(self.ns):
                    sa, sb = self.sa[s], self.sb[s]
                    ab = sb - sa
                    tt = ti.min(1.0, ti.max(0.0, (p - sa).dot(ab) / ab.norm_sqr()))
                    q = sa + tt * ab; d = p - q; L = d.norm(); r = self.sr[s]
                    if L < r:
                        p = q + d / ti.max(L, 1e-7) * r
            for h in ti.static(range(2)):
                rh = r0 if ti.static(h == 0) else r1
                if rh > 0:
                    th = (q0 if ti.static(h == 0) else q1) * (1.0 - a) + (t0 if ti.static(h == 0) else t1) * a
                    d = p - th; L = d.norm()
                    if L < rh:
                        p = th + d / ti.max(L, 1e-7) * rh
            if p[2] < 0.0:
                p[2] = 0.0
            self.x[i] = p
            self.v[i] = (self.x[i] - self.push[i] - self.xp[i]) / dt
        else:
            self.v[i] = ti.Vector([0.0, 0.0, 0.0])
            if ti.static(self.rel_on):
                if rp > 0:
                    self.x[i] = self.rtg[i] + self.rd[i] * (self.rfac[0] * (1 - a) + self.rfac[1] * a)

    @ti.kernel
    def _set_tips(self, q00: ti.f32, q01: ti.f32, q02: ti.f32, q10: ti.f32, q11: ti.f32, q12: ti.f32,
                  t00: ti.f32, t01: ti.f32, t02: ti.f32, t10: ti.f32, t11: ti.f32, t12: ti.f32, r0: ti.f32, r1: ti.f32):
        """D: tip_prev/tip/tip_r en UNA llamada con argumentos escalares (~1 us/arg; un vec3 cuesta ~20 us en
        Taichi 1.7) en vez de to_numpy + 3 from_numpy por paso. Los campos quedan con los mismos valores f32."""
        self.tip_prev[0] = ti.Vector([q00, q01, q02]); self.tip_prev[1] = ti.Vector([q10, q11, q12])
        self.tip[0] = ti.Vector([t00, t01, t02]); self.tip[1] = ti.Vector([t10, t11, t12])
        self.tip_r[0] = r0; self.tip_r[1] = r1

    @ti.kernel
    def _substep(self, dt: ti.f32, dt2: ti.f32, g: ti.f32, damp: ti.f32, a: ti.f32):
        """C: predict + 8 colores + colisiones en UN kernel por subpaso (puntas leidas de los campos)."""
        for i in range(self.n):
            self._pred_i(i, dt, g, damp, a, self.tip_prev[0], self.tip_prev[1], self.tip[0], self.tip[1])
        for c in ti.static(range(8)):
            for k in range(self.cs[c], self.cs[c + 1]):
                ct = self.cube_tets[k]
                for q in range(5):
                    t = ct[q]
                    if t >= 0:
                        if self.active[t] == 1:
                            self._project(t, dt2)
        for i in range(self.n):
            self._coll_i(i, dt, a, self.tip_prev[0], self.tip_prev[1], self.tip[0], self.tip[1], self.tip_r[0],
                         self.tip_r[1])

    # ---------------------------------------------------------------- API
    def step(self, dt, substeps, tips=None, tip_radius=None, owners=None, sync=True):
        """tips: lista de 2 posiciones 3D (o None) de las puntas en este frame.
        owners: mano de cada ranura (opcional). Si una ranura cambia de dueno (p. ej. la izquierda pasa a la ranura 0
        al perderse la derecha) no se interpola desde la punta del dueno anterior: tip_prev = tip (sin barrido)."""
        fused, args = self._perf_flags()
        tp = self._h_tip.copy() if args else self.tip.to_numpy(); tips = tips or [None, None]
        cur = np.array([t if t is not None else (-10, -10, -10) for t in tips], np.float32)
        for k in range(2):
            if tips[k] is not None and (tp[k, 0] < -5.0 or (owners is not None and owners[k] != self._owners[k])):
                tp[k] = cur[k]
        if owners is not None:
            self._owners = [owners[k] if tips[k] is not None else None for k in range(2)]
        rr = np.array([(tip_radius or [0, 0])[k] if tips[k] is not None else 0 for k in range(2)], np.float32)
        if args:          # D: estado en el host (sin leer de la GPU) + una subida con argumentos escalares
            self._h_prev, self._h_tip, self._h_r = tp, cur, rr
            self._set_tips(*(float(v) for v in tp.ravel()), *(float(v) for v in cur.ravel()), float(rr[0]), float(rr[1]))
        else:
            self.tip_prev.from_numpy(tp); self.tip.from_numpy(cur)
            self.tip_r.from_numpy(rr)
        h = dt / substeps
        rel_end = self.rel_on and self._rel_age is not None and self._rel_tick(dt)
        if self._home_tau is not None and h != self._home_h:      # 1.3.60 F1 1.2: k_sub = 1 - exp(-h / tau_home)
            self.home.from_numpy(home_k(self._home_tau, h) * self.home_mask); self._home_h = h
        g, damp = float(self.cfg["gravity"]), float(self.cfg["damping"]) ** (1.0 / substeps * 10)
        for s in range(substeps):
            a = (s + 1) / substeps
            if fused:
                self._substep(h, h * h, g, damp, a)
            else:
                self._predict(h, g, damp, a)
                self._solve(h * h)
                self._collide_update(h, a)
        # CUDA/Vulkan lanzan kernels asincronos: sin sync, sim_ms solo medía el lanzamiento y la calidad adaptativa
        # (_adapt) no veia el coste real en GPU. Las posiciones se leen justo despues (render), asi que no se pierde solape.
        # fisica-perf E (solape_gpu): sync=False; el tejido sincroniza al leer (fisica_perf.sync_fisica).
        if rel_end:                        # el ultimo frame guiado ya se ejecuto: se sueltan con v = 0
            self.soltar_clear()
        if sync:
            ti.sync()

    def positions(self):
        return self.x.to_numpy()

    # ------------------------------------------- 1.3.61 (revision de Phys de F1): soporte local
    def asentar_home(self, substeps, frames=60, dt=1 / 60):
        """Asienta el tejido y usa ese reposo como ancla de home (xh). Solo con soporte.
        1.3.74 (Phys P1-4): el comentario decia "sin home", pero home SI actua: step() recalcula home en el primer cuadro
        (_home_h es None tras reset). Se asienta CON home; el comportamiento no cambia (el xh entra en la cache y los tests)."""
        if self._home_tau is None:
            return
        import hashlib
        hk = self.home.to_numpy()
        # 1.3.63 (Phys): cache del reposo asentado por estado de entrada (~1,9 s por reset): mismo resultado bit a bit
        import json as _json
        h_ = hashlib.sha1(repr((int(substeps), int(frames), float(dt))).encode())
        if os.environ.get("ENDOTRAINER_XH_CLAVE_ANCHA") == "1":
            h_.update(_json.dumps(self.cfg, sort_keys=True, default=str).encode())     # clave antigua (todo cfg)
        else:
            # 1.3.74 (Phys): solo lo que influye en el asentado. El solver lee de cfg gravity, damping, amort, retorno, malla y
            # fisica_perf; soporte fija home (tau y mascara, que se hashea abajo). Textos, colores, render, HUD o perfiles ya no
            # invalidan la cache. Mismo xh bit a bit (solo cambia la clave).
            h_.update(_json.dumps({k_: self.cfg.get(k_) for k_ in ("gravity", "damping", "amort", "retorno", "malla",
                                                                    "fisica_perf", "soporte")},
                                  sort_keys=True, default=str).encode())
            h_.update(np.ascontiguousarray(self.home.to_numpy()).tobytes())
            h_.update(repr((bool(self.rs), bool(self.csr))).encode())
        for f_ in (self.x, self.v, self.w, self.tet, self.mu, self.lam, self.active, self.sa, self.sb, self.sr):
            h_.update(np.ascontiguousarray(f_.to_numpy()).tobytes())
        key = h_.hexdigest(); hit = _XH_CACHE.get(key)
        if hit is None:                                  # 1.3.65: cache en DISCO (otro proceso / siguiente arranque)
            hit = _xh_disco_leer(key)
            if hit is not None:
                _XH_CACHE[key] = hit
        if hit is not None:
            self.x.from_numpy(hit); self.xh.from_numpy(hit); self.xp.from_numpy(hit); self.v.fill(0)
            self._home_h = None
            return
        self.home.fill(0.0)
        for _ in range(int(frames)):
            self.step(dt, substeps)
        self.xh.copy_from(self.x); self.xp.copy_from(self.x); self.v.fill(0)
        self.home.from_numpy(hk); self._home_h = None   # se recalcula con el h real del primer paso (como sin asentar)
        if len(_XH_CACHE) > 8:
            _XH_CACHE.pop(next(iter(_XH_CACHE)))
        _XH_CACHE[key] = self.x.to_numpy().copy()
        _xh_disco_escribir(key, _XH_CACHE[key])

    def _hd_csr(self, T):
        """1.3.71: CSR vertice -> tets de TODOS los tets (una vez por malla) para la comprobacion local de home_desconectar."""
        c = self.__dict__.get("_hd_csr_c")
        if c is None or c[0] != (id(T), len(T)):
            flat = np.asarray(T).ravel(); tet = np.repeat(np.arange(len(T)), 4)
            order = np.argsort(flat, kind="stable")
            start = np.searchsorted(flat[order], np.arange(self.n + 1))
            c = self._hd_csr_c = ((id(T), len(T)), tet[order], start)
        return c[1], c[2]

    def _hd_conexos(self, T, act, targets, presupuesto=30000):
        """1.3.71: True si todos los vertices 'targets' siguen conectados entre si por tets activos (BFS por frentes desde el primero);
        False si el frente se agota sin encontrarlos (se partio); None si pasa del presupuesto de vertices (el llamador hace el camino exacto)."""
        vt, start = self._hd_csr(T)
        seen = np.zeros(self.n, bool); tg = np.zeros(self.n, bool); tg[targets] = True
        front = np.asarray(targets[:1], np.int64); seen[front] = True
        left = int(len(np.unique(targets))) - 1; visto = 1
        while left > 0 and len(front):
            a = start[front]; ln = start[front + 1] - a
            tot = int(ln.sum())
            if tot == 0:
                break
            idx = np.arange(tot) - np.repeat(np.cumsum(ln) - ln, ln) + np.repeat(a, ln)
            te = vt[idx]; te = te[act[te]]
            vs = np.unique(T[te].ravel()); vs = vs[~seen[vs]]
            seen[vs] = True; left -= int(tg[vs].sum()); visto += len(vs)
            if visto > presupuesto:
                return None
            front = vs
        return left <= 0

    def home_desconectar(self, T, active, local=False):
        """Tras _deactivate: home_k = 0 en los vertices sin tets activos o en componentes sin ningun vertice fijo.
        1.3.71 local=True (fisica_perf.home_local, OFF): si solo se desactivaron tets y los vertices vivos de esos tets siguen conectados
        entre si (BFS local), ninguna componente se partio y la PARTICION no cambia: se evita la re-etiquetacion completa (_propagar, ~60-90 ms
        en ultra). La mascara y el resultado son los mismos (test bit a bit); si no se puede afirmar, se usa el camino de siempre."""
        if self._home_tau is None:
            return 0
        n = self.n; act = np.asarray(active, bool); T = np.asarray(T); Ta = T[act]
        prev = getattr(self, "_hd_prev", None)
        if prev is not None and len(prev[0]) == len(act) and np.array_equal(prev[0], act):
            return prev[1]                             # 1.3.63 (Phys): sin cambios desde la ultima llamada
        live = np.zeros(n, bool); live[Ta.ravel()] = True
        if prev is not None and len(prev[0]) == len(act) and not (act & ~prev[0]).any():
            # 1.3.63 (Phys): INCREMENTAL. Solo se desactivaron tets: solo pueden partirse las componentes que tocan;
            # se re-etiquetan esas (subgrafo) y el resto conserva su etiqueta.
            lab = prev[2].copy(); D = T[prev[0] & ~act]
            hecho = False
            if local:                                  # 1.3.71 (OFF): sin particion nueva no se re-etiqueta
                dv = np.unique(D.ravel()); tv = dv[live[dv]]; hecho = True
                for L_ in np.unique(lab[tv]):
                    g_ = tv[lab[tv] == L_]
                    if len(g_) > 1 and self._hd_conexos(T, act, g_) is not True:
                        hecho = False; break
                if hecho:
                    dead = dv[~live[dv]]; lab[dead] = dead
                    self.hd_local = getattr(self, "hd_local", 0) + 1
            if not hecho:
                afect = np.isin(lab, np.unique(lab[D.ravel()]))
                sub = Ta[afect[Ta].any(1)]
                lab[afect] = np.nonzero(afect)[0]
                lab = _propagar(lab, sub, n)
        else:
            lab = _propagar(np.arange(n), Ta, n)
        fijo = (self.w0.to_numpy() == 0) & live
        ok = live & np.isin(lab, np.unique(lab[fijo]))
        mask = ok.astype(np.float32)
        if not np.array_equal(mask, self.home_mask):
            self.home_mask = mask; self._home_h = None   # se recalcula home en el proximo paso
            self.home.from_numpy(self.home.to_numpy() * mask)
        res = int((~ok & live).sum())
        self._hd_prev = (act.copy(), res, lab)
        return res

    # ------------------------------------------- 1.3.60 F1b: retorno guiado tras soltar
    def soltar_ramp(self, idx, target):
        """Al SOLTAR el agarre (no tras un desgarro): las particulas idx vuelven a 'target' (su posicion ANTES de agarrar,
        no x0: el reposo asentado difiere de x0 en ~0,4 mm) con e^(-t/tau)."""
        if not self.rel_on or len(idx) == 0:
            return
        idx = np.asarray(idx, np.int64)
        pin = self.rpin.to_numpy(); rd = self.rd.to_numpy(); rtg = self.rtg.to_numpy()
        if self._rel_age is not None:      # 1.3.62 (Phys): las que ya volvian se re-basan al factor actual (sin salto)
            rd[pin > 0] *= float(np.exp(-self._rel_age / self.rel_tau))
        pin[idx] = 1; rtg[idx] = np.asarray(target, np.float32); rd[idx] = self.x.to_numpy()[idx] - rtg[idx]
        self.rpin.from_numpy(pin); self.rd.from_numpy(rd.astype(np.float32)); self.rtg.from_numpy(rtg.astype(np.float32))
        self.rfac[0] = 1.0; self.rfac[1] = 1.0; self._rel_age = 0.0

    def soltar_clear(self, sel=None):
        """Al agarrar de nuevo (o reset): se cancela el retorno guiado. 1.3.63 (Phys): con sel solo se sueltan esas
        particulas (las demas siguen volviendo); si no queda ninguna guiada, se cancela todo."""
        if self.rel_on and self._rel_age is not None:
            if sel is not None:
                pin = self.rpin.to_numpy(); pin[np.asarray(sel, np.int64)] = 0
                if pin.any():
                    self.rpin.from_numpy(pin); return
            self.rpin.fill(0); self.rfac[0] = 0.0; self.rfac[1] = 0.0; self._rel_age = None

    def _rel_tick(self, dt):
        """Factor al inicio y al final del frame; al bajar de fin_frac este es el ultimo frame guiado (se sueltan despues)."""
        prev = float(np.exp(-self._rel_age / self.rel_tau)); self._rel_age += dt
        now = float(np.exp(-self._rel_age / self.rel_tau)); self.rfac[0] = prev; self.rfac[1] = now
        return now <= self.rel_fin

    # ------------------------------------------- 1.2 (normales_kernel): normales por vertice en la GPU
    # Misma definicion que render_gl.vertex_normals (v1.3.33): suma de los productos cruz (no normalizados) de las caras
    # que tocan el vertice y normalizacion con max(|n|, 1e-12). Gather por vertice con CSR vertice->caras: cada hilo
    # escribe SOLO su vertice (sin atomicos ni carreras) y suma sus caras en el orden de aparicion en F (el mismo orden
    # que np.bincount). Lee self.x directamente: no hay to_numpy de posiciones extra para esto.
    def _nrm_alloc(self):
        if self.__dict__.get("_nrm_ok"):
            return
        arch = str(ti.lang.impl.current_cfg().arch).split(".")[-1].lower()
        self._nrm_f64 = arch.startswith(("x64", "arm64", "cuda"))      # Vulkan/Metal: f64 no garantizado -> f32
        self._nrm_dt = ti.f64 if self._nrm_f64 else ti.f32
        cap = 4 * max(1, self.m)                    # caras de borde <= 4 por tet (cota dura)
        self.nF = ti.Vector.field(3, ti.i32, cap); self.nInc = ti.field(ti.i32, 3 * cap)
        self.nStart = ti.field(ti.i32, self.n + 1); self.nrm = ti.Vector.field(3, ti.f32, self.n)
        self._nrm_cap = cap; self._nrm_Fref = None; self._nrm_Fkey = None; self._nrm_ok = True

    def _nrm_topology(self, F):
        """CSR vertice -> caras (host, solo si cambia el CONTENIDO de F). Sec H4: valida 0 <= F < n antes de convertir
        a int32 (el kernel no comprueba limites: un indice fuera de rango leeria/escribiria fuera de self.x)."""
        from .geom_util import check_faces
        F = check_faces(F, self.n, "normales_kernel")
        F = np.ascontiguousarray(F, np.int32).reshape(-1, 3)
        if len(F) > self._nrm_cap:
            raise ValueError(f"normales_kernel: {len(F)} caras > cota {self._nrm_cap}")
        idx = F.ravel(); order = np.argsort(idx, kind="stable").astype(np.int32)   # estable = orden de bincount
        start = np.zeros(self.n + 1, np.int32); np.cumsum(np.bincount(idx, minlength=self.n), out=start[1:])
        fb = np.zeros((self._nrm_cap, 3), np.int32); fb[:len(F)] = F
        ib = np.zeros(3 * self._nrm_cap, np.int32); ib[:len(order)] = order // 3
        self.nF.from_numpy(fb); self.nInc.from_numpy(ib); self.nStart.from_numpy(start)

    @ti.kernel
    def _normals_k(self):
        for i in range(self.n):
            acc = ti.Vector.zero(self._nrm_dt, 3)
            for k in range(self.nStart[i], self.nStart[i + 1]):
                f = self.nF[self.nInc[k]]
                a = self.x[f[0]]
                e1 = self.x[f[1]] - a; e2 = self.x[f[2]] - a
                cr = ti.Vector([e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]])
                acc += ti.cast(cr, self._nrm_dt)
            v = ti.cast(acc, ti.f32)
            L = ti.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            self.nrm[i] = v / ti.max(L, 1e-12)

    def vertex_normals(self, F):
        """(n,3) float32: normales de las posiciones ACTUALES del solver (self.x) para la superficie F."""
        self._nrm_alloc()
        k = self._nrm_Fkey; Fa = np.asarray(F)
        if k is None or k.shape != Fa.shape or not np.array_equal(k, Fa):   # Sec H4: cache por CONTENIDO, no identidad
            self._nrm_topology(Fa); self._nrm_Fkey = Fa.copy()
        self._nrm_Fref = F
        self._normals_k()
        return self.nrm.to_numpy()
