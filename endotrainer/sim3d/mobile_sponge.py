"""1.3.51 (Bloque A): ESPONJA MOVIL de sutura (Mobile Suture Sponge). Logica pura (NumPy).

Cuerpo rigido plano de 3 GDL sobre la mesa: (pos_xy, yaw) con (vel_xy, omega). 4 subpasos por dt (1/60).
Friccion de Coulomb con stick-slip: mientras la fuerza tangencial aplicada (y el par) no supere mu_s * N la esponja
queda PEGADA (vel = 0); al superarla desliza con mu_k = 0,75 mu_s opuesta a la velocidad hasta volver a pegarse.

Contacto pinza-esponja: una punta dentro de la huella y a <= z_tol de la cara superior empuja con una fuerza de
arrastre k_arrastre * (v_punta - v_esponja_en_el_punto) mas una presion normal fija (aumenta N). Una pinza CERRADA
en el BORDE de la esponja (borde_agarre) la SUJETA (contratraccion): el punto agarrado sigue a esa pinza (resorte rigido); si esa pinza esta
quieta la esponja no se mueve aunque la otra mano empuje la aguja. Sin contratraccion la esponja se desplaza y rota.

Malla deformable ligera: nodos base (w = 0) que siguen (pos_xy, yaw) EXACTAMENTE y nodos superiores con resorte a su
base + hundimiento bajo la punta (visual). Valores APROXIMADOS."""
import math

import numpy as np

G = 9.81
SUBPASOS = 4
DT = 1.0 / 60.0


def rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


class MobileSponge:
    def __init__(self, center_xy, size_xy=(0.05, 0.035), height=0.008, z_base=0.0, mass=0.03, mu_s=0.6, mu_k=None,
                 k_arrastre=20.0, presion_N=0.3, k_agarre=60.0, z_tol=0.012, grid=(9, 7), borde_agarre=0.006):
        self.pos = np.asarray(center_xy, float).copy(); self.yaw = 0.0
        self.vel = np.zeros(2); self.omega = 0.0
        self.pos0 = self.pos.copy(); self.yaw0 = 0.0
        self.w, self.h = float(size_xy[0]), float(size_xy[1]); self.height = float(height); self.z_base = float(z_base)
        self.m = float(mass); self.I = self.m * (self.w ** 2 + self.h ** 2) / 12.0
        self.mu_s = float(mu_s); self.mu_k = 0.75 * self.mu_s if mu_k is None else float(mu_k)
        self.edge = float(borde_agarre)                              # franja del borde donde una pinza CERRADA la sujeta
        self.k_drag = float(k_arrastre); self.press = float(presion_N); self.k_hold = float(k_agarre); self.z_tol = float(z_tol)
        self.r_eff = 0.5 * math.sqrt(self.w * self.h) * 0.6          # radio efectivo del par de friccion
        nx, ny = grid
        u, v = np.meshgrid(np.linspace(-self.w / 2, self.w / 2, nx), np.linspace(-self.h / 2, self.h / 2, ny))
        self.local = np.stack([u.ravel(), v.ravel()], 1)            # nodos en coordenadas de la esponja
        self.base_w = np.zeros(len(self.local))                     # w = 0: cinematicos (siguen pos, yaw)
        self.top = np.concatenate([self.base_nodes(), np.full((len(self.local), 1), self.top_z())], 1)
        self.holds = {}                                              # mano -> punto local agarrado
        self._prev_tip = {}; self.slipping = False; self.stick_frames = 0; self.slip_frames = 0
        self.desplazamiento_max = 0.0; self.giro_max = 0.0

    # --- geometria
    def top_z(self):
        return self.z_base + self.height

    def to_local(self, xy):
        return rot(self.yaw).T @ (np.asarray(xy, float)[:2] - self.pos)

    def to_world(self, uv):
        return self.pos + rot(self.yaw) @ np.asarray(uv, float)

    def inside(self, xy, margin=0.0):
        q = self.to_local(xy)
        return abs(q[0]) <= self.w / 2 + margin and abs(q[1]) <= self.h / 2 + margin

    def base_nodes(self):
        """Nodos base (w = 0) en el mundo: siguen (pos, yaw) exactamente."""
        return self.pos[None] + self.local @ rot(self.yaw).T

    def corners(self):
        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array([self.w / 2, self.h / 2])
        return self.pos[None] + c @ rot(self.yaw).T

    def near_edge(self, xy):
        """Punto de la huella a <= borde_agarre del borde (la esponja se agarra por el borde)."""
        q = self.to_local(xy)
        return min(self.w / 2 - abs(q[0]), self.h / 2 - abs(q[1])) <= self.edge

    def contact(self, tip):
        return tip is not None and self.inside(tip[:2]) and (float(tip[2]) - self.top_z()) <= self.z_tol

    def displacement(self):
        return float(np.linalg.norm(self.pos - self.pos0)), abs(math.degrees(self.yaw - self.yaw0))

    # --- dinamica
    def step(self, tools, dt=DT, dt_vel=None):
        """tools {mano: {pos, jaw}}; dt del integrador (1/60 fijo en la app); dt_vel = tiempo real entre frames para
        estimar la velocidad de la punta (None = dt). Devuelve dict de estado del paso."""
        dt = float(dt); h = dt / SUBPASOS
        dv = dt if dt_vel is None else min(max(float(dt_vel), 1.0 / 240.0), 0.3)
        tips = {}
        for hd, tl in (tools or {}).items():
            if tl and tl.get("pos") is not None:
                tips[hd] = (np.asarray(tl["pos"], float), tl.get("jaw"))
        # agarres (contratraccion): CERRADA dentro de la huella -> sujeta el punto local; ABIERTA o fuera -> suelta
        for hd in list(self.holds):
            if hd not in tips or tips[hd][1] != "CERRADA":
                self.holds.pop(hd)
        for hd, (p, jaw) in tips.items():
            if jaw == "CERRADA" and hd not in self.holds and self.contact(p) and self.near_edge(p[:2]):
                self.holds[hd] = self.to_local(p[:2])
        vt = {}
        for hd, (p, _) in tips.items():
            q = self._prev_tip.get(hd)
            vt[hd] = np.zeros(2) if q is None else (p[:2] - q[:2]) / dv
            if np.linalg.norm(vt[hd]) > 1.5:          # salto del seguimiento: sin impulso
                vt[hd] = np.zeros(2)
        self._prev_tip = {hd: p.copy() for hd, (p, _) in tips.items()}
        slip_any = False
        for _ in range(SUBPASOS):
            F = np.zeros(2); tau = 0.0; N = self.m * G
            if self.holds:
                # sujeta: el punto agarrado sigue a la pinza (resorte rigido criticamente amortiguado) -> sin friccion libre
                for hd, uv in self.holds.items():
                    p = tips[hd][0][:2]
                    r = rot(self.yaw) @ uv; cp = self.pos + r
                    v_cp = self.vel + self.omega * np.array([-r[1], r[0]])
                    f = self.k_hold * (p - cp) - 2.0 * math.sqrt(self.k_hold * self.m) * v_cp
                    F += f; tau += cross2(r, f)
                self.vel += F / self.m * h; self.omega += tau / self.I * h
                self.omega *= 0.8                    # el agarre de una sola pinza amortigua el giro
                self.pos += self.vel * h; self.yaw += self.omega * h
                continue
            for hd, (p, jaw) in tips.items():
                if not self.contact(p):
                    continue
                r = p[:2] - self.pos
                v_cp = self.vel + self.omega * np.array([-r[1], r[0]])
                f = self.k_drag * (vt[hd] - v_cp)
                F += f; tau += cross2(r, f); N += self.press
            fs = self.mu_s * N; fk = self.mu_k * N
            speed = float(np.linalg.norm(self.vel))
            if speed < 1e-5 and abs(self.omega) < 1e-4:
                # PEGADA: solo se mueve si se vence la friccion estatica (fuerza o par)
                if np.linalg.norm(F) <= fs and abs(tau) <= fs * self.r_eff:
                    self.vel[:] = 0.0; self.omega = 0.0
                    continue
            slip_any = True
            fric = -fk * self.vel / speed if speed > 1e-9 else -fk * F / max(np.linalg.norm(F), 1e-12)
            tfr = -fk * self.r_eff * (np.sign(self.omega) if abs(self.omega) > 1e-9 else np.sign(tau))
            v_new = self.vel + (F + fric) / self.m * h
            if speed > 1e-9 and float(v_new @ self.vel) < 0:      # la friccion no invierte el movimiento: se pega
                v_new[:] = 0.0
            w_new = self.omega + (tau + tfr) / self.I * h
            if abs(self.omega) > 1e-9 and w_new * self.omega < 0:
                w_new = 0.0
            self.vel = v_new; self.omega = w_new
            self.pos += self.vel * h; self.yaw += self.omega * h
        self.slipping = slip_any or bool(self.holds and np.linalg.norm(self.vel) > 1e-4)
        if self.slipping:
            self.slip_frames += 1
        else:
            self.stick_frames += 1
        d, g = self.displacement()
        self.desplazamiento_max = max(self.desplazamiento_max, d); self.giro_max = max(self.giro_max, g)
        self._update_mesh(tips)
        return {"slip": self.slipping, "held": bool(self.holds), "desplazamiento_m": d, "giro_deg": g}

    def _update_mesh(self, tips):
        """Nodos base exactos (w = 0) + capa superior con resorte a la base y hundimiento bajo la punta."""
        base = self.base_nodes(); tz = self.top_z()
        tgt = np.concatenate([base, np.full((len(base), 1), tz)], 1)
        for _hd, (p, _j) in tips.items():
            if self.contact(p):
                d = np.linalg.norm(tgt[:, :2] - p[None, :2], axis=1)
                dent = np.clip(tz - float(p[2]), 0.0, self.height * 0.6)
                tgt[:, 2] -= dent * np.exp(-(d / 0.006) ** 2)
        self.top = self.top + 0.5 * (tgt - self.top)
        self.top[:, :2] = tgt[:, :2]
