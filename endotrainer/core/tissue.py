"""Tejido 2D del modo 6 (v0.6): malla elastica PBD (restricciones de distancia resueltas por Jacobi, deterministas)
sobre la capa de grasa. Pinza CERRADA sobre grasa = agarre + traccion; al abrir, el tejido vuelve (muelle a reposo).
Traccion excesiva = desgarro (se arranca un paquete de grasa) + sangrado menor. Los ganglios se mueven con su paquete de
grasa; vasos y nervios quedan fijos. Mismo algoritmo, mismo orden de operaciones que TissueSim en web/src/core.js.
Parametros APROXIMADOS en shared/endotrainer_data.json -> tissue."""
import math
import numpy as np
from endotrainer.core.geometry import MODEL_XM, MODEL_YM
from endotrainer.core.grasp import CLOSED


class TissueSim:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        sp = float(cfg["spacing"])
        while True:
            nx, ny = int(round(2 * MODEL_XM / sp)) + 1, int(round(2 * MODEL_YM / sp)) + 1
            if nx * ny <= cfg["max_nodes"]:
                break
            sp *= 1.1
        self.nx, self.ny = nx, ny
        self.sx, self.sy = 2 * MODEL_XM / (nx - 1), 2 * MODEL_YM / (ny - 1)
        xs = [-MODEL_XM + i * self.sx for i in range(nx)]
        ys = [-MODEL_YM + j * self.sy for j in range(ny)]
        self.rest = np.array([[x, y] for y in ys for x in xs], np.float64)
        E = []
        for j in range(ny):
            for i in range(nx):
                k = j * nx + i
                if i + 1 < nx: E.append((k, k + 1))
                if j + 1 < ny: E.append((k, k + nx))
                if i + 1 < nx and j + 1 < ny: E.append((k, k + nx + 1)); E.append((k + 1, k + nx))
        self.E = np.array(E, np.int64)
        self.L0 = np.linalg.norm(self.rest[self.E[:, 1]] - self.rest[self.E[:, 0]], axis=1)
        self.deg = np.bincount(self.E.ravel(), minlength=len(self.rest)).astype(np.float64)
        self.reset()

    def reset(self):
        self.x = self.rest.copy(); self.xp = self.rest.copy()
        self.grab = {}; self.prev_state = {}
        self.grabs = 0; self.tears = []; self.max_traction = 0.0; self.bleeds = []
        self.banner = None; self.banner_until = -1e9; self.last_now = 0.0

    @property
    def n_nodes(self):
        return len(self.rest)

    def disp_at(self, x, y):
        fx = min(max((x + MODEL_XM) / self.sx, 0.0), self.nx - 1.000001)
        fy = min(max((y + MODEL_YM) / self.sy, 0.0), self.ny - 1.000001)
        i, j = int(fx), int(fy); a, b = fx - i, fy - j
        k = j * self.nx + i
        D = self.x - self.rest
        d = (D[k] * (1 - a) * (1 - b) + D[k + 1] * a * (1 - b) + D[k + self.nx] * (1 - a) * b + D[k + self.nx + 1] * a * b)
        return float(d[0]), float(d[1])

    def traction(self, hand, tip):
        g = self.grab.get(hand)
        return 0.0 if g is None or tip is None else math.hypot(tip[0] - g["tip0"][0], tip[1] - g["tip0"][1])

    def step(self, ntips, states, fat_at, now, vessel_dist=None):
        """ntips: {mano: (x, y) normalizado | None}; states: {mano: ABIERTA|CERRADA|None}; fat_at(x, y) -> bool;
        vessel_dist(x, y) -> (distancia normalizada, nombre) al vaso mas cercano. Devuelve eventos de desgarro nuevos."""
        c = self.cfg; self.last_now = now; ev = []
        for h in sorted(set(ntips) | set(states) | set(self.grab)):
            tip, s = ntips.get(h), states.get(h)
            if s != CLOSED or tip is None:
                self.grab.pop(h, None)
            elif self.prev_state.get(h) != CLOSED and h not in self.grab and self._fat_near(tip, fat_at):
                d = np.hypot(self.x[:, 0] - tip[0], self.x[:, 1] - tip[1])
                idx = np.nonzero(d <= c["grab_radius"])[0]
                if len(idx):
                    self.grab[h] = {"idx": idx, "off": self.x[idx] - np.array(tip), "tip0": (float(tip[0]), float(tip[1])), "t": now}
                    self.grabs += 1
            self.prev_state[h] = s
        v = (self.x - self.xp) * c["damping"]
        self.xp = self.x.copy()
        self.x = self.x + v
        self.x = self.x + (self.rest - self.x) * c["home_k"]
        i, j = self.E[:, 0], self.E[:, 1]
        for _ in range(int(c["iterations"])):
            self._pin(ntips)
            d = self.x[j] - self.x[i]
            L = np.hypot(d[:, 0], d[:, 1])
            k = np.where(L > 1e-12, (L - self.L0) / np.maximum(L, 1e-12) * 0.5 * c["stiffness"], 0.0)[:, None] * d
            corr = np.zeros_like(self.x)
            np.add.at(corr, i, k); np.add.at(corr, j, -k)
            self.x = self.x + corr / self.deg[:, None]
        self._pin(ntips)
        for h in sorted(self.grab):
            tr = self.traction(h, ntips[h]); self.max_traction = max(self.max_traction, tr)
            if tr > c["tear_traction"]:
                t0 = self.grab.pop(h)["tip0"]
                near = vessel_dist(*t0) if vessel_dist else (1e9, None)
                e = {"t": round(now, 2), "mano": h, "x": round(t0[0], 4), "y": round(t0[1], 4), "traccion": round(tr, 3),
                     "sangrado": "menor", "cerca_de_vaso": near[1] if near[0] <= c["bleed_near_vessel"] else None}
                self.tears.append(e); ev.append(e); self.bleeds.append((t0, now))
                self.banner = "DESGARRO DE GRASA: sangrado menor" + (f" junto a {e['cerca_de_vaso']}" if e["cerca_de_vaso"] else "")
                self.banner_until = now + c["banner_s"]
        if now > self.banner_until:
            self.banner = None
        return ev

    def _fat_near(self, tip, fat_at):
        """Hay grasa bajo la pinza: punta o anillo a grab_radius (al acercarse ABIERTA la punta ya despejo su disco)."""
        r = self.cfg["grab_radius"]
        return fat_at(tip[0], tip[1]) or any(fat_at(tip[0] + r * math.cos(a * math.pi / 4), tip[1] + r * math.sin(a * math.pi / 4)) for a in range(8))

    def _pin(self, ntips):
        for h, g in self.grab.items():
            t = ntips[h]
            self.x[g["idx"]] = g["off"] + np.array(t)

    def strained_edges(self, min_strain=0.06, full=0.5):
        """Aristas estiradas > min_strain (fraccion), con intensidad 0..1 (1 = strain >= full). Solo para dibujo."""
        d = self.x[self.E[:, 1]] - self.x[self.E[:, 0]]
        sN = np.hypot(d[:, 0], d[:, 1]) / self.L0 - 1.0
        sel = np.nonzero(sN > min_strain)[0]
        return self.E[sel].tolist(), np.clip(sN[sel] / full, 0, 1).tolist()

    def max_disp(self):
        D = self.x - self.rest
        return float(np.hypot(D[:, 0], D[:, 1]).max())

    def report(self):
        return {"agarres_grasa": self.grabs, "traccion_max": round(self.max_traction, 3), "desgarros": len(self.tears),
                "sangrados_menores": len(self.bleeds), "eventos_desgarro": list(self.tears),
                "malla_nodos": self.n_nodes, "umbral_desgarro": self.cfg["tear_traction"]}
