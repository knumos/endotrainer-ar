"""Opcion D, F1: sangrado VISIBLE (solo dibujo). Mancha adherida en espacio de REPOSO + charco libre en una rejilla del
MUNDO sobre el heightmap del tejido + gotas balisticas. numpy, sin fluido (ni SPH ni Navier-Stokes).

Diseno: /workspace/endophys/runs/render_d_diseno_20261111.md (F1). Flag render_d.sangrado: off (defecto) | auto | on.
La LOGICA de la propuesta proposals/sangrado_visible.md (lesion vascular, compresion, puntuacion) NO esta aqui (necesita
el OK de Oswaldo): las fuentes son los desgarros que ya existen (Tissue3D.bleeds) y su coagulacion con el pedal.
Nada de este modulo cambia la fisica, los eventos ni la puntuacion: solo LEE positions(), surface(), scene.X,
height_cells() (alturas exactas del heightmap, F0-c) y t.bleeds.

TODO ES APROXIMADO (criterio visual/didactico, sin cita): colores, tasas (unidades didacticas mm^3/s, NO mL reales),
k y lambda del charco, pulso 75 lpm, balistica de las gotas, kappa y t_coagulo. Unica referencia: la DIRECCION
arterial mas roja / venosa mas oscura se debe a la absorcion de oxi- frente a desoxihemoglobina (Prahl, OMLC,
https://omlc.org/spectra/hemoglobin/ , comprobado 11/11/2026); los RGB NO salen de ahi.

Tipos visuales (sin cambiar el evento ni la puntuacion): desgarro no critico -> 'menor' (rezuma, sin gotas); desgarro
critico junto a una arteria -> 'arterial' (gotas con pulso); junto a otra estructura critica -> 'venoso' (goteo)."""
import zlib

import numpy as np

SANGRADO_VIS = {                                    # TODO APROXIMADO (ver docstring)
    "c_arterial": (0.55, 0.03, 0.03), "c_venosa": (0.30, 0.01, 0.02), "c_coagulo": (0.18, 0.02, 0.02),
    "kappa": 3.0, "t_coagulo_s": 60.0,
    "tasa_mm3_s": {"menor": 3.0, "venoso": 20.0, "arterial": 60.0},       # al charco (unidades didacticas)
    "gotas_s": {"menor": 0.0, "venoso": 20.0, "arterial": 60.0},          # emision de gotas (propuesta §3)
    "mancha_s": {"menor": 0.35, "venoso": 0.6, "arterial": 0.9},          # cantidad/s en el centro de la mancha
    "pulso_hz": 75.0 / 60.0,
    "k_flujo": 0.2, "lambda_s": 0.02, "retencion_m": 2e-4, "dt_charco_s": 1.0 / 15.0, "max_subpasos": 2, "mancha_cada_s": 0.1,
    "filas_por_frame": 1, "pelicula_min_m": 1e-7, "charco_umbral_m": 5e-5, "charco_ref_m": 4e-4,
    "gota_vida_s": 2.0, "gota_arrastre": 0.98, "g_m_s2": 9.81,
}
_ART = {"menor": 0.0, "venoso": 0.0, "arterial": 1.0}


def resolucion(tier, preset):
    """Lado de la textura de la mancha y cap de gotas por tier/preset (§5 del diseno)."""
    p = preset if preset in ("baja", "media", "alta", "ultra") else "baja"
    if tier in ("integrada", "software"):
        return 128, 128
    if tier == "modesta":
        return (128 if p == "baja" else 256), 256
    return (512 if p in ("alta", "ultra") else 256), 256


class ManchaReposo:
    """Textura N x N (filas = v = y/H de reposo, columnas = u = x/W) con 3 canales: cantidad (0..3, sin unidades),
    tiempo del ultimo deposito (s, para coagulado: edad = t - canal G en el shader) y fraccion arterial (0..1)."""

    def __init__(self, n):
        self.n = int(n); self.data = np.zeros((self.n, self.n, 3), np.float32); self.sucio = None

    def depositar(self, uv, sigma_px, cantidad, t, art):
        if cantidad <= 0:
            return
        n = self.n; cx, cy = float(uv[0]) * n - 0.5, float(uv[1]) * n - 0.5; r = int(np.ceil(3 * sigma_px)) + 1
        x0, x1 = max(0, int(cx) - r), min(n, int(cx) + r + 2); y0, y1 = max(0, int(cy) - r), min(n, int(cy) + r + 2)
        if x0 >= x1 or y0 >= y1:
            return
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        g = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma_px ** 2)).astype(np.float32) * np.float32(cantidad)
        blk = self.data[y0:y1, x0:x1]
        old = blk[..., 0].copy(); new = np.minimum(old + g, 3.0); add = new - old
        w = add > 1e-4
        blk[..., 2] = np.where(w, (blk[..., 2] * old + np.float32(art) * add) / np.maximum(new, 1e-9), blk[..., 2])
        blk[..., 1] = np.where(w, np.float32(t), blk[..., 1]); blk[..., 0] = new
        s = self.sucio
        self.sucio = (x0, y0, x1, y1) if s is None else (min(s[0], x0), min(s[1], y0), max(s[2], x1), max(s[3], y1))

    def lavar(self, uv, sigma_px, frac):
        """1.3.62 F3: la irrigacion arrastra la mancha (cantidad x (1 - frac g), g gaussiana)."""
        n = self.n; cx, cy = float(uv[0]) * n - 0.5, float(uv[1]) * n - 0.5; r = int(np.ceil(3 * sigma_px)) + 1
        x0, x1 = max(0, int(cx) - r), min(n, int(cx) + r + 2); y0, y1 = max(0, int(cy) - r), min(n, int(cy) + r + 2)
        if x0 >= x1 or y0 >= y1 or frac <= 0:
            return
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        g = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma_px ** 2)).astype(np.float32)
        self.data[y0:y1, x0:x1, 0] *= (1.0 - np.float32(frac) * g)
        s = self.sucio
        self.sucio = (x0, y0, x1, y1) if s is None else (min(s[0], x0), min(s[1], y0), max(s[2], x1), max(s[3], y1))

    def tomar_sucio(self):
        """(x, y, w, h, bytes) del rectangulo cambiado desde la ultima subida, o None."""
        s = self.sucio; self.sucio = None
        if s is None:
            return None
        x0, y0, x1, y1 = s
        return x0, y0, x1 - x0, y1 - y0, np.ascontiguousarray(self.data[y0:y1, x0:x1]).tobytes()


class CharcoMundo:
    """Charco en la rejilla g x g del heightmap (celda [ix, iy] = x/W, y/H). a = profundidad de liquido (m).
    Flujo cuesta abajo a 4 vecinos q = k*max(0, (h+a)_c - (h+a)_n), limitado a lo que hay en la celda: conserva la
    masa (salvo la absorcion lambda). Celdas sin altura conocida (inf) y el borde de la rejilla son paredes."""

    def __init__(self, g, field, cfg=SANGRADO_VIS):
        self.g = int(g); self.W, self.H = float(field[0]), float(field[1]); self.cfg = cfg
        self.area = (self.W / self.g) * (self.H / self.g)
        self.a = np.zeros((self.g, self.g)); self.h = np.full((self.g, self.g), np.inf)
        self.acc = 0.0

    def celda(self, p):
        ix = int(np.clip(int(p[0] / self.W * self.g), 0, self.g - 1)); iy = int(np.clip(int(p[1] / self.H * self.g), 0, self.g - 1))
        return ix, iy

    def dentro(self, p):
        return 0 <= p[0] < self.W and 0 <= p[1] < self.H

    def verter(self, ix, iy, vol_m3):
        if np.isfinite(self.h[ix, iy]):
            self.a[ix, iy] += vol_m3 / self.area
        else:                                   # celda aun sin altura: se guarda igual (se rellena al refrescar)
            self.a[ix, iy] += vol_m3 / self.area

    def volumen(self):
        return float(self.a.sum() * self.area)

    def region(self, extra=(), margen=2):
        """Caja (i0, i1, j0, j1) con liquido + celdas extra (fuentes) + margen."""
        m = self.a > 1e-12
        I = list(np.nonzero(m.any(1))[0]); J = list(np.nonzero(m.any(0))[0])
        for ix, iy in extra:
            I.append(ix); J.append(iy)
        if not I:
            return None
        g = self.g
        return max(0, min(I) - margen), min(g - 1, max(I) + margen), max(0, min(J) - margen), min(g - 1, max(J) + margen)

    def fijar_alturas(self, caja, hz):
        """hz: alturas (heightmap, -1 = sin tejido -> 0, fondo) de la caja. Las celdas nunca medidas son pared (inf)."""
        i0, i1, j0, j1 = caja
        self.h[i0:i1 + 1, j0:j1 + 1] = np.where(hz < 0, 0.0, hz)

    def paso(self, dt):
        """Un paso explicito. Solo se calcula la caja de celdas con liquido + 1 (fuera de ella q = 0 exactamente:
        el flujo sale de celdas con a > 0 y llega a vecinas), mismo resultado que en toda la rejilla."""
        m = self.a > 0
        if not m.any():
            return
        I = np.nonzero(m.any(1))[0]; J = np.nonzero(m.any(0))[0]; g = self.g
        i0, i1, j0, j1 = max(0, I[0] - 1), min(g - 1, I[-1] + 1), max(0, J[0] - 1), min(g - 1, J[-1] + 1)
        a = self.a[i0:i1 + 1, j0:j1 + 1]; h = self.h[i0:i1 + 1, j0:j1 + 1]
        # vecinos fuera de la caja: pared si es el borde de la rejilla; si no, celda seca (a = 0) con su altura
        P = np.full((i1 - i0 + 3, j1 - j0 + 3), np.inf)
        with np.errstate(invalid="ignore"):
            hp = np.pad(self.h, 1, constant_values=np.inf)[i0:i1 + 3, j0:j1 + 3]
            P[:] = hp
            P[1:-1, 1:-1] = np.where(np.isfinite(h), h + a, np.inf)
            self._paso(a, P, dt)

    def _paso(self, a, P, dt):
        k = float(self.cfg["k_flujo"])
        S = P[1:-1, 1:-1]
        nb = (P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:])     # -x, +x, -y, +y
        fin = np.isfinite(S)
        q = [np.where(fin & np.isfinite(n), k * np.maximum(0.0, S - n), 0.0) for n in nb]
        tot = q[0] + q[1] + q[2] + q[3]
        # retencion (pelicula que moja y no corre, APROXIMADO): solo fluye lo que pasa de retencion_m; sin ella un
        # charco en terreno casi plano se extenderia por todo el campo en una pelicula infinitesimal
        mov = np.maximum(a - float(self.cfg.get("retencion_m", 0.0)), 0.0)
        esc = np.where(tot > mov, mov / np.maximum(tot, 1e-300), 1.0)
        q = [x * esc for x in q]
        a -= q[0] + q[1] + q[2] + q[3]
        a[:-1, :] += q[0][1:, :]; a[1:, :] += q[1][:-1, :]; a[:, :-1] += q[2][:, 1:]; a[:, 1:] += q[3][:, :-1]
        lam = float(self.cfg["lambda_s"])
        if lam > 0:                             # absorcion; la pelicula < pelicula_min_m se absorbe del todo (charco acotado)
            a *= np.exp(-lam * dt)
            a[a < float(self.cfg["pelicula_min_m"])] = 0.0
        np.maximum(a, 0.0, out=a)

    def textura(self):
        """(g, g, 2) float32 en orden [iy, ix]: (profundidad, nivel h+a); celdas sin altura: (0, 0)."""
        fin = np.isfinite(self.h)
        lvl = np.where(fin, self.h + self.a, 0.0)
        return np.ascontiguousarray(np.stack([np.where(fin, self.a, 0.0), lvl], -1).transpose(1, 0, 2), np.float32)


class Gotas:
    """Gotas balisticas (N x 7: x, y, z, vx, vy, vz, edad) con cap; cada gota lleva un volumen que suma al charco."""

    def __init__(self, cap, cfg=SANGRADO_VIS):
        self.cap = int(cap); self.cfg = cfg; self.d = np.zeros((0, 7)); self.vol = np.zeros(0)

    def emitir(self, p, tipo, n, vol_gota, seed):
        n = int(min(n, self.cap - len(self.d)))
        if n <= 0:
            return
        rng = np.random.default_rng(seed)
        if tipo == "arterial":                      # chorro hacia la optica (z+) en cono
            v = np.stack([rng.normal(0, 0.06, n), rng.normal(0, 0.06, n), rng.uniform(0.5, 0.9, n)], 1)   # chorro de 1-4 cm (APROXIMADO)
        else:                                       # goteo lento
            v = np.stack([rng.normal(0, 0.02, n), rng.normal(0, 0.02, n), rng.uniform(0.0, 0.05, n)], 1)
        p0 = np.asarray(p, float) + np.array([0.0, 0.0, 0.001])      # brota 1 mm sobre la superficie
        new = np.concatenate([np.repeat(p0[None], n, 0) + rng.normal(0, 0.0005, (n, 3)), v, np.zeros((n, 1))], 1)
        self.d = np.concatenate([self.d, new]); self.vol = np.concatenate([self.vol, np.full(n, vol_gota)])

    def paso(self, dt, altura):
        """altura(P) -> z del tejido bajo cada gota (nan si fuera). Devuelve (posiciones, volumenes) de las que caen."""
        if not len(self.d):
            return np.zeros((0, 3)), np.zeros(0)
        d = self.d; c = self.cfg
        n = max(1, int(np.ceil(dt * 120)))      # subpasos <= 1/120 s (a 15 fps un paso de 1/15 s mataba el chorro al salir)
        h = dt / n
        for _ in range(n):
            d[:, 5] -= c["g_m_s2"] * h
            d[:, 3:6] *= c["gota_arrastre"] ** (h * 60.0)
            d[:, 0:3] += d[:, 3:6] * h
        d[:, 6] += dt
        hz = altura(d[:, 0:3])
        # solo cae al bajar: la celda (maximo de la celda) puede quedar sobre el punto de salida
        cae = (np.isfinite(hz) & (d[:, 2] <= hz) & (d[:, 5] < 0)) | (d[:, 6] > c["gota_vida_s"]) | ~np.isfinite(hz)
        out = (d[cae, 0:3].copy(), self.vol[cae].copy())
        self.d = d[~cae]; self.vol = self.vol[~cae]
        return out


def tipo_visual(tissue, b):
    """Desgarro -> 'menor' | 'venoso' | 'arterial' (solo aspecto; el evento y la puntuacion no cambian)."""
    if not b.get("critica"):
        return "menor"
    name, _ = tissue.nearest_critical(b["p"])
    kind = next((s.get("kind", "") for s in tissue.scene.structures if s["name"] == name), "")
    return "arterial" if "arter" in str(kind) else "venoso"


class SangradoVis:
    """Estado visual del sangrado de un tejido (Tissue3D). actualizar() una vez por frame tras subir posiciones."""

    def __init__(self, tissue, n_tex=256, drops_max=256, cfg=SANGRADO_VIS, proc=None):
        self.t = tissue; self.cfg = cfg; self.proc = proc
        self.W, self.H = map(float, tissue.cfg["field_m"])
        self.mancha = ManchaReposo(n_tex); self.charco = CharcoMundo(72, (self.W, self.H), cfg); self.gotas = Gotas(drops_max, cfg)
        if proc is not None:                         # 1.3.62 F3: charco y gotas del modelo fisico (FluidoProc)
            self.charco = proc.charco; self.gotas = proc.gotas; self._pv = -1
        self.fuentes = []                            # por indice de t.bleeds: {vi, uv, tipo}
        self.t_ini = None; self.t_prev = None; self.fila = 0; self.charco_cambio = True; self.acc_mancha = 0.0
        X = np.asarray(tissue.scene.X, float)
        self.uv = np.clip(X[:, :2] / np.array([self.W, self.H]), 0.0, 1.0)

    def reset(self):
        self.__init__(self.t, self.mancha.n, self.gotas.cap, self.cfg, self.proc)

    def _registrar(self, x):
        F = self.t.surface(); vs = np.unique(np.asarray(F).ravel()) if len(F) else np.arange(len(x))
        for b in self.t.bleeds[len(self.fuentes):]:
            vi = int(vs[int(np.argmin(np.linalg.norm(x[vs] - np.asarray(b["p"], float), axis=1)))])
            self.fuentes.append({"vi": vi, "uv": self.uv[vi].copy(), "tipo": tipo_visual(self.t, b)})

    def _altura(self, P):
        """z del tejido bajo cada punto: altura del charco ya medida o, si no, heightmap exacto (F0-c); nan fuera."""
        out = np.full(len(P), np.nan); g = 72
        ok = (P[:, 0] >= 0) & (P[:, 0] < self.W) & (P[:, 1] >= 0) & (P[:, 1] < self.H)
        if ok.any():
            ix = (P[ok, 0] / self.W * g).astype(int); iy = (P[ok, 1] / self.H * g).astype(int)
            hz = self.charco.h[ix, iy].copy(); nf = ~np.isfinite(hz)
            if nf.any():
                hc = self.t.height_cells(ix[nf], iy[nf], g); hz[nf] = np.where(hc < 0, 0.0, hc)
            out[ok] = hz
        return out

    def _alturas_charco(self, caja, refrescar=True):
        """Celdas de la caja sin altura: ya (su caja); ademas, filas_por_frame filas de la caja por frame (rotando):
        el terreno del charco se refresca a trozos, coste por frame acotado (alturas exactas del heightmap, F0-c)."""
        i0, i1, j0, j1 = caja; ch = self.charco
        sub = ch.h[i0:i1 + 1, j0:j1 + 1]; nf = ~np.isfinite(sub)
        if nf.any():
            I = np.nonzero(nf.any(1))[0]; J = np.nonzero(nf.any(0))[0]
            b = (i0 + I[0], i0 + I[-1], j0 + J[0], j0 + J[-1])
            II, JJ = np.meshgrid(np.arange(b[0], b[1] + 1), np.arange(b[2], b[3] + 1), indexing="ij")
            ch.fijar_alturas(b, self.t.height_cells(II, JJ, 72))
        nfil = int(self.cfg["filas_por_frame"])
        if nfil > 0 and refrescar:
            r0 = i0 + self.fila % (i1 - i0 + 1); r1 = min(i1, r0 + nfil - 1)
            II, JJ = np.meshgrid(np.arange(r0, r1 + 1), np.arange(j0, j1 + 1), indexing="ij")
            ch.fijar_alturas((r0, r1, j0, j1), self.t.height_cells(II, JJ, 72))
            self.fila = (r1 + 1 - i0) % (i1 - i0 + 1)

    def _actualizar_proc(self, x, now):
        """1.3.62 F3: solo la mancha (fuentes que sangran de verdad, cantidad ~ caudal) y su lavado con la irrigacion;
        el charco y las gotas son los de FluidoProc (fisica, masa conservada)."""
        c = self.cfg; t = self.t; pr = self.proc
        if self.t_ini is None or now < (self.t_prev or now):
            self.t_ini = now; self.t_prev = now
        dt = float(np.clip(now - self.t_prev, 0.0, 0.1)); self.t_prev = now
        trel = now - self.t_ini
        if len(t.bleeds) > len(self.fuentes):
            self._registrar(x)
        self.acc_mancha += dt
        if self.acc_mancha >= c["mancha_cada_s"] - 1e-9:
            bc = t.cfg["bleed"]
            for b, f, fp in zip(t.bleeds, self.fuentes, pr.fuentes):
                if fp["q"] <= 0 or fp["vi"] is None and fp["tipo"] == "bilis":
                    continue
                gr = min(1.0, max(0.0, now - b["t0"]) / bc["grow_s"])
                sig_px = max(0.8, 0.45 * bc["radius_m"] * (0.3 + 0.7 * gr) / self.W * self.mancha.n)
                k = min(1.5, 0.35 + fp["q"] / max(fp["Q"], 1e-9))
                tipo = fp["tipo"] if fp["tipo"] in _ART else "venoso"
                self.mancha.depositar(f["uv"], sig_px, c["mancha_s"][tipo] * k * self.acc_mancha, trel, _ART[tipo])
            for p in pr.irrigando.values():
                if self.charco.dentro(p):
                    uv = np.clip(np.asarray(p[:2], float) / np.array([self.W, self.H]), 0, 1)
                    self.mancha.lavar(uv, max(1.0, 0.008 / self.W * self.mancha.n), 1.0 - np.exp(-0.8 * self.acc_mancha))
            self.acc_mancha = 0.0
        if pr.charco.version != self._pv:
            self._pv = pr.charco.version; self.charco_cambio = True
        return trel

    def actualizar(self, x, now):
        """x: positions() del frame (float32), now: tiempo del render (s). Determinista dado (x, now, t.bleeds)."""
        if self.proc is not None:
            return self._actualizar_proc(x, now)
        c = self.cfg; t = self.t
        if self.t_ini is None or len(t.bleeds) < len(self.fuentes) or now < (self.t_prev or now):
            self.reset(); self.t_ini = now; self.t_prev = now
        dt = float(np.clip(now - self.t_prev, 0.0, 0.1)); self.t_prev = now
        trel = now - self.t_ini
        if len(t.bleeds) > len(self.fuentes):
            self._registrar(x)
        bc = t.cfg["bleed"]; activas = []
        self.acc_mancha += dt
        dep = self.acc_mancha >= c["mancha_cada_s"] - 1e-9         # mancha a 10 Hz con el dt acumulado (misma cantidad)
        for i, (b, f) in enumerate(zip(t.bleeds, self.fuentes)):
            if b["coag"] is not None:
                continue
            if dep:
                gr = min(1.0, max(0.0, now - b["t0"]) / bc["grow_s"])
                sig_m = 0.45 * bc["radius_m"] * (0.3 + 0.7 * gr)
                sig_px = max(0.8, sig_m / self.W * self.mancha.n)
                self.mancha.depositar(f["uv"], sig_px, c["mancha_s"][f["tipo"]] * self.acc_mancha, trel, _ART[f["tipo"]])
            activas.append((i, f, x[f["vi"]].astype(float)))
        if dep:
            self.acc_mancha = 0.0
        # fuentes -> charco (directo) o gotas (que suman al caer)
        for i, f, p in activas:
            vol = c["tasa_mm3_s"][f["tipo"]] * 1e-9 * dt
            if f["tipo"] == "arterial":
                vol *= 1.0 + np.sin(2 * np.pi * c["pulso_hz"] * now)       # media = nominal
            rate = c["gotas_s"][f["tipo"]]
            if rate > 0 and vol > 0:
                pul = (1.0 + np.sin(2 * np.pi * c["pulso_hz"] * now)) if f["tipo"] == "arterial" else 1.0
                n = int(rate * pul * dt + 0.5)
                if n > 0:
                    seed = zlib.crc32(f"{i}:{round(now * 1000)}".encode())
                    self.gotas.emitir(p, f["tipo"], n, vol / n, seed)
                    vol = 0.0
            if vol > 0 and self.charco.dentro(p):
                self.charco.verter(*self.charco.celda(p), vol)
        caen, vols = self.gotas.paso(dt, self._altura)
        for q, v in zip(caen, vols):
            if self.charco.dentro(q):
                self.charco.verter(*self.charco.celda(q), v)
        # alturas del charco (exactas) cada alturas_cada_s, solo en la caja con liquido o fuentes
        fuentes_c = [self.charco.celda(p) for _, _, p in activas if self.charco.dentro(p)]
        caja = self.charco.region(fuentes_c)
        if caja is not None:
            self._alturas_charco(caja, self.charco.acc + dt >= c["dt_charco_s"])   # filas: 1 por paso del charco (15 Hz)
            self.charco.acc += dt; k = 0
            while self.charco.acc >= c["dt_charco_s"] and k < c["max_subpasos"]:
                self.charco.paso(c["dt_charco_s"]); self.charco.acc -= c["dt_charco_s"]; k += 1
            self.charco.acc = min(self.charco.acc, c["dt_charco_s"])
            self.charco_cambio = self.charco_cambio or k > 0          # se sube a la GPU solo si dio un paso
        return trel

    def estado(self):
        return {"fuentes": len(self.fuentes), "activas": sum(b["coag"] is None for b in self.t.bleeds[:len(self.fuentes)]),
                "tipos": [f["tipo"] for f in self.fuentes], "charco_mm3": round(self.charco.volumen() * 1e9, 2),
                "gotas": int(len(self.gotas.d)), "textura": self.mancha.n, "gotas_max": self.gotas.cap}


# ------------------------------------------------------------------ GLSL (solo con el efecto ON; OFF = shaders de 1.3.29)
# Anclas exactas en VS_MESH / FS_MESH (un test las fija: si alguien edita el shader, falla el test y no la inyeccion).
A_VS_IN = "in float blood;"
A_VS_MAIN = "vb = blood;"
A_FS_IN = "in float vb;"
A_FS_BASE = "base = mix(base, vec3(0.42, 0.02, 0.03), clamp(vb, 0.0, 1.0));            // sangre"
A_FS_ROUGH = "float a = rough * rough * (1.0 - 0.5 * vb);"
A_FS_SPEC = "float spec = D * F * ndl * wet * 0.25;"
A_PTS_OUT = "o = vec4(vec3(0.85, 0.85, 0.82), a); }"


def _glsl_vec(c):
    return "vec3(%.3f, %.3f, %.3f)" % tuple(c)


def inject_vs(vs):
    assert vs.count(A_VS_IN) == 1 and vs.count(A_VS_MAIN) == 1
    return vs.replace(A_VS_IN, A_VS_IN + " in vec3 ruv; out vec3 vr;").replace(A_VS_MAIN, A_VS_MAIN + " vr = ruv;")


def inject_fs(fs, cfg=SANGRADO_VIS):
    """Capa de sangre tras la linea de sangre por vertice (H_BASE): mancha en uv de reposo (vr.xy, vr.z = peso de cara
    'hacia arriba' en reposo) + charco por wp.xy del mundo; lamina humeda (rugosidad x0,45, especular x1,4)."""
    for a in (A_FS_IN, A_FS_BASE, A_FS_ROUGH, A_FS_SPEC):
        assert fs.count(a) == 1, a
    head = (A_FS_IN + " in vec3 vr;\nuniform sampler2D bl_st; uniform sampler2D bl_pool; uniform float bl_on; uniform float bl_t;"
            " uniform vec2 bl_field;")
    body = (A_FS_BASE + "\n  float blw = 0.0;\n  if (bl_on > 0.5) {\n"
            "    vec3 s = texture(bl_st, vr.xy).rgb; float m = (1.0 - exp(-%.3f * s.r)) * clamp(vr.z, 0.0, 1.0);\n"
            "    float age = clamp((bl_t - s.g) / %.3f, 0.0, 1.0);\n"
            "    vec3 cb = mix(mix(%s, %s, s.b), %s, age);\n"
            "    base = mix(base, cb, m); blw = m * (1.0 - age);\n"
            "    vec2 pa = texture(bl_pool, wp.xy / bl_field).rg;\n"
            "    if (pa.r > %.6f && wp.z <= pa.g + 0.0003 && wp.z >= pa.g - pa.r - 0.001 && n.z > 0.35) {   // solo caras que miran arriba (no paredes)\n"
            "      float pm = clamp((pa.r - %.6f) / %.6f, 0.0, 1.0);\n"
            "      base = mix(base, mix(%s, %s, 0.25), pm); n = normalize(mix(n, vec3(0.0, 0.0, 1.0), pm)); blw = max(blw, pm);\n"
            "    }\n  }") % (cfg["kappa"], cfg["t_coagulo_s"], _glsl_vec(cfg["c_venosa"]), _glsl_vec(cfg["c_arterial"]),
                          _glsl_vec(cfg["c_coagulo"]), cfg["charco_umbral_m"], cfg["charco_umbral_m"], cfg["charco_ref_m"],
                          _glsl_vec(cfg["c_venosa"]), _glsl_vec(cfg["c_arterial"]))
    return (fs.replace(A_FS_IN, head).replace(A_FS_BASE, body)
              .replace(A_FS_ROUGH, A_FS_ROUGH + " a *= mix(1.0, 0.45, blw);")
              .replace(A_FS_SPEC, A_FS_SPEC + " spec *= mix(1.0, 1.4, blw);"))


def fs_gotas(fs_pts, cfg=SANGRADO_VIS, color=None, k=4.0, amax=1.0):
    """Programa APARTE para las gotas (FS_PTS del humo intacto): misma forma de punto, color de sangre (o el dado)."""
    assert fs_pts.count(A_PTS_OUT) == 1
    c = cfg["c_arterial"] if color is None else color
    return fs_pts.replace(A_PTS_OUT, "o = vec4(%s, min(%.3f, a * %.3f)); }" % (_glsl_vec(c), amax, k))


# 1.3.62 F3: charco fisico (FluidoProc) con dos canales. Sangre por Beer-Lambert: la hemoglobina absorbe mucho mas
# verde/azul que rojo (Prahl, OMLC), asi una pelicula fina tine de rojo el tejido y 1 mm ya es casi opaco (rojo muy
# oscuro). Coeficientes por mm APROXIMADOS (criterio visual, no espectros medidos). El agua no absorbe: moja (rugosidad
# baja, especular alta) y oscurece un poco el tejido; diluye la sangre solo porque la extiende (misma cantidad).
# gotas del modelo fisico: esfera pequena sombreada (difusa + brillo especular), tamano constante en pantalla
VS_GOTA = """#version 330
uniform mat4 mvp; uniform float scale; in vec3 pos; in float age; out float va;
void main(){ vec4 c = mvp * vec4(pos, 1.0); gl_Position = c; va = age; gl_PointSize = max(1.5, scale / max(c.w, 0.01)); }"""
FS_GOTA = """#version 330
uniform float life; uniform vec3 dcol; uniform float dalpha; in float va; out vec4 o;
void main(){ vec2 q = gl_PointCoord * 2.0 - 1.0; float r = dot(q, q); if (r > 1.0) discard;
  vec3 n = vec3(q.x, -q.y, sqrt(1.0 - r)); vec3 L = normalize(vec3(-0.3, 0.4, 0.85));
  float df = 0.30 + 0.70 * max(dot(n, L), 0.0); float sp = pow(max(dot(reflect(-L, n), vec3(0.0, 0.0, 1.0)), 0.0), 48.0);
  float a = dalpha * (1.0 - 0.5 * clamp(va / life, 0.0, 1.0)) * (1.0 - smoothstep(0.85, 1.0, r));
  o = vec4(dcol * df + vec3(0.9) * sp, max(a, sp * 0.85 * (1.0 - r))); }"""
C_GOTA_SANGRE = (0.34, 0.015, 0.02)
SIGMA_SANGRE_MM = (1.6, 22.0, 18.0)
C_SANGRE_CUERPO = (0.085, 0.0055, 0.0075)
GOTA_AGUA = (0.80, 0.84, 0.86)


def inject_fs_proc(fs, cfg=SANGRADO_VIS):
    """Como inject_fs (misma mancha) pero el charco lee bl_pool RGBA = (sangre m, nivel, agua m, 0)."""
    for a in (A_FS_IN, A_FS_BASE, A_FS_ROUGH, A_FS_SPEC):
        assert fs.count(a) == 1, a
    head = (A_FS_IN + " in vec3 vr;\nuniform sampler2D bl_st; uniform sampler2D bl_pool; uniform float bl_on; uniform float bl_t;"
            " uniform vec2 bl_field; uniform float bl_pool_on;")
    body = (A_FS_BASE + "\n  float blw = 0.0;\n  if (bl_on > 0.5) {\n"
            "    vec3 s = texture(bl_st, vr.xy).rgb; float m = (1.0 - exp(-%.3f * s.r)) * clamp(vr.z, 0.0, 1.0);\n"
            "    float age = clamp((bl_t - s.g) / %.3f, 0.0, 1.0);\n"
            "    vec3 cb = mix(mix(%s, %s, s.b), %s, age);\n"
            "    base = mix(base, cb * 0.6, m); blw = m * (1.0 - age);\n"
            "    vec4 pa = texture(bl_pool, wp.xy / bl_field); float dep = pa.r + pa.b;\n"
            "    if (bl_pool_on > 0.5 && dep > %.6f && wp.z <= pa.g + 0.0003 && wp.z >= pa.g - dep - 0.001 && n.z > 0.35) {   // caras que miran arriba\n"
            "      float pm = clamp((dep - %.6f) / %.6f, 0.0, 1.0);\n"
            "      vec3 T = exp(-vec3(%.3f, %.3f, %.3f) * 2000.0 * pa.r);          // ida y vuelta por la capa de sangre\n"
            "      vec3 wet = base * mix(1.0, 0.82, clamp(pa.b / 0.0004, 0.0, 1.0));   // tejido mojado (agua)\n"
            "      base = mix(base, wet * T + %s * (1.0 - T), smoothstep(0.0, 1.0, pm * 3.0));\n"
            "      n = normalize(mix(n, vec3(0.0, 0.0, 1.0), pm)); blw = max(blw, pm);\n"
            "    }\n  }") % (cfg["kappa"], cfg["t_coagulo_s"], _glsl_vec(cfg["c_venosa"]), _glsl_vec(cfg["c_arterial"]),
                          _glsl_vec(cfg["c_coagulo"]), cfg["charco_umbral_m"] * 0.2, cfg["charco_umbral_m"] * 0.2, cfg["charco_ref_m"],
                          SIGMA_SANGRE_MM[0], SIGMA_SANGRE_MM[1], SIGMA_SANGRE_MM[2], _glsl_vec(C_SANGRE_CUERPO))
    return (fs.replace(A_FS_IN, head).replace(A_FS_BASE, body)
              .replace(A_FS_ROUGH, A_FS_ROUGH + " a *= mix(1.0, 0.22, blw);")
              .replace(A_FS_SPEC, A_FS_SPEC + " spec *= mix(1.0, 2.6, blw);"))


def ruv_reposo(X, F, field):
    """Atributo por vertice (u, v, peso_arriba): uv = xy de reposo / field_m; peso 0 en caras laterales/inferiores de
    reposo (normal z < 0,3) para que la mancha no atraviese la losa (alli queda la sangre por vertice de 1.3.29)."""
    X = np.asarray(X, float); F = np.asarray(F)
    uv = np.clip(X[:, :2] / np.asarray(field, float), 0.0, 1.0)
    up = np.zeros(len(X))
    if len(F):
        nrm = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        vn = np.zeros((len(X), 3))
        for d in range(3):
            vn[:, d] = np.bincount(F.ravel(), weights=np.repeat(nrm[:, d], 3), minlength=len(X))
        nz = vn[:, 2] / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)
        up = np.clip((nz - 0.3) / 0.3, 0.0, 1.0)
    return np.ascontiguousarray(np.column_stack([uv, up]), np.float32)
