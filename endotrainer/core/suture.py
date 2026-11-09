"""Seguimiento del hilo de sutura (modo 1, v0.7). Logica pura y determinista (= SutureMonitor en web/src/core.js):
recibe los pixeles de hilo ya segmentados (coords normalizadas) y decide cuando el hilo ha pasado por el punto numerado
esperado; mide espaciado entre cruces y estima la tension por la flecha (sag) del hilo entre cruces consecutivos.
LIMITES: proyeccion 2D de una camara; la 'tension' es una estimacion visual, no una fuerza. Umbrales APROXIMADOS."""
import math
import numpy as np


def needle_points(n):
    """Puntos de aguja del modo 1 en coords normalizadas (misma curva que el dibujo)."""
    ref = [(i / 360.0, int(40 * math.sin(i * 0.03)) / 360.0) for i in range(-150, 151, 10)]
    return [ref[k] for k in np.linspace(0, len(ref) - 1, n).round().astype(int)]


def percentile(v, q):
    """Percentil con interpolacion lineal (= numpy 'linear'), reimplementado igual en JS."""
    a = sorted(float(x) for x in v)
    if not a:
        return None
    r = q / 100.0 * (len(a) - 1); i = int(math.floor(r)); f = r - i
    return a[i] if i + 1 >= len(a) else a[i] + (a[i + 1] - a[i]) * f


def tension_label(sag, cfg):
    if sag is None:
        return "sin datos"
    return "tensa" if sag < cfg["sag_tight"] else ("adecuada" if sag < cfg["sag_loose"] else "floja")


class SutureMonitor:
    def __init__(self, cfg, n_points):
        self.cfg = dict(cfg); self.n = int(n_points); self.planned = needle_points(self.n)
        self.reset()

    def reset(self):
        self.done = {}            # indice -> registro
        self.cur = None; self.absent = 0; self.present = 0; self.armed = False
        self.last_count = 0; self.last_feedback = ""

    def sag(self, pts, a, b):
        """Flecha relativa del hilo entre los cruces a y b. Recorre el hilo desde a hacia b (paso <= sag_walk_step,
        avanzando siempre en la proyeccion sobre la cuerda) para no confundir la cola del hilo con el tramo cosido."""
        c = self.cfg
        vx, vy = b[0] - a[0], b[1] - a[1]; L = math.hypot(vx, vy)
        if L < 1e-6 or len(pts) == 0:
            return None
        px, py = pts[:, 0] - a[0], pts[:, 1] - a[1]
        t = (px * vx + py * vy) / (L * L)
        perp = np.abs(px * vy - py * vx) / L
        r = c["sag_walk_step"]
        d0 = np.hypot(px, py)
        cur = int(np.argmin(d0))
        if d0[cur] > c["tolerance"]:
            return None
        path = [cur]
        for _ in range(int(4 / r)):
            if math.hypot(pts[cur, 0] - b[0], pts[cur, 1] - b[1]) <= c["tolerance"] * 0.5:
                break
            dn = np.hypot(pts[:, 0] - pts[cur, 0], pts[:, 1] - pts[cur, 1])
            ok = (t > t[cur]) & (t <= 1.0 + (c["tolerance"] * 0.5) / L) & (perp <= c["sag_corridor"] * L)
            cand = np.nonzero((dn <= r) & ok)[0]
            if len(cand) == 0:           # pequeno hueco (marcador/instrumento tapando el hilo): salto de hasta gap_factor*paso
                cand = np.nonzero((dn <= r * c.get("sag_gap_factor", 3)) & ok)[0]
            if len(cand) == 0:
                return None              # hilo no continuo entre los dos puntos
            cur = int(cand[np.argmax(t[cand])]); path.append(cur)
        else:
            return None
        sel = [k for k in path if c["sag_t_range"][0] < t[k] < c["sag_t_range"][1]]
        if len(sel) < 3:
            return None
        return percentile(perp[sel], c["sag_percentile"]) / L

    def update(self, pts, step, now):
        """pts: array Nx2 normalizado (pixeles de hilo). step: punto esperado (indice). Devuelve el registro si se completa."""
        c = self.cfg
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if step != self.cur:
            self.cur, self.absent, self.present, self.armed = step, 0, 0, False
        if step is None or step >= self.n or step in self.done:
            return None
        P = self.planned[step]
        near = np.hypot(pts[:, 0] - P[0], pts[:, 1] - P[1]) <= c["tolerance"] if len(pts) else np.zeros(0, bool)
        cnt = int(near.sum()); self.last_count = cnt
        if cnt < c["min_pixels"]:
            self.absent += 1; self.present = 0
            if self.absent >= c["arm_frames"]:
                self.armed = True
            return None
        self.absent = 0
        if not self.armed:
            return None
        self.present += 1
        if self.present < c["confirm_frames"]:
            return None
        cross = (float(pts[near, 0].mean()), float(pts[near, 1].mean()))
        off = math.hypot(cross[0] - P[0], cross[1] - P[1])
        rec = {"punto": step + 1, "t": round(now, 2), "cruce": [round(cross[0], 4), round(cross[1], 4)],
               "desviacion": round(off, 4), "centrado": off <= c["centered_fraction"] * c["tolerance"],
               "espaciado": None, "espaciado_plan": None, "espaciado_ok": None, "tension_sag": None, "tension": "sin datos"}
        prev = self.done.get(step - 1)
        if prev is not None:
            q = prev["_cross"]; Q = self.planned[step - 1]
            sp, spp = math.hypot(cross[0] - q[0], cross[1] - q[1]), math.hypot(P[0] - Q[0], P[1] - Q[1])
            sg = self.sag(pts, q, cross)
            rec.update({"espaciado": round(sp, 4), "espaciado_plan": round(spp, 4),
                        "espaciado_ok": abs(sp - spp) <= c["spacing_tolerance"] * spp,
                        "tension_sag": None if sg is None else round(sg, 4), "tension": tension_label(sg, c)})
        rec["_cross"] = cross
        self.done[step] = rec
        self.last_feedback = self.feedback(rec)
        self.present = 0; self.armed = False
        return rec

    @staticmethod
    def feedback(r):
        s = f"Punto {r['punto']}: " + ("centrado" if r["centrado"] else f"desviado {r['desviacion']:.3f}")
        if r["espaciado"] is not None:
            s += f" · espaciado {r['espaciado']:.3f} (plan {r['espaciado_plan']:.3f}) " + ("OK" if r["espaciado_ok"] else "IRREGULAR")
            s += f" · tensión {r['tension']}"
        return s

    def report(self):
        recs = [{k: v for k, v in self.done[i].items() if not k.startswith("_")} for i in sorted(self.done)]
        sp = [r["espaciado"] for r in recs if r["espaciado"] is not None]
        mean = sum(sp) / len(sp) if sp else None
        cv = (math.sqrt(sum((x - mean) ** 2 for x in sp) / len(sp)) / mean) if sp and mean else None
        tens = {}
        for r in recs:
            if r["espaciado"] is not None:
                tens[r["tension"]] = tens.get(r["tension"], 0) + 1
        return {"puntos_hechos": len(recs), "puntos_total": self.n, "por_punto": recs,
                "espaciado_medio": None if mean is None else round(mean, 4),
                "espaciado_cv": None if cv is None else round(cv, 3), "tension": tens,
                "limites": "Estimacion 2D aproximada: la tension es la flecha visual del hilo, no una fuerza."}


def demo_thread(planned, k, demo):
    """Polilinea (normalizada) del hilo sintetico tras pasar por los puntos 0..k (k=-1: solo la cola inicial).
    Misma funcion en web/src/core.js (sutureDemoThread)."""
    cr = [(planned[i][0] + demo["offsets"][i][0], planned[i][1] + demo["offsets"][i][1]) for i in range(k + 1)]
    start = (planned[0][0] - 0.15, planned[0][1] - 0.2)
    out = [start]
    prev = start
    for i, c in enumerate(cr):
        sag = 0.05 if i == 0 else demo["sags"][i - 1]
        vx, vy = c[0] - prev[0], c[1] - prev[1]; L = math.hypot(vx, vy)
        nx, ny = (-vy / L, vx / L) if L > 0 else (0.0, 0.0)
        n = int(demo["samples"])
        for s in range(1, n + 1):
            t = s / n; b = 4 * t * (1 - t) * sag * L
            out.append((prev[0] + vx * t + nx * b, prev[1] + vy * t + ny * b))
        prev = c
    out.append((prev[0], prev[1] + demo["tail"]))
    return out


def densify(poly, step=0.004):
    """Puntos densos a lo largo de la polilinea (sustituto de pixeles segmentados en pruebas de paridad)."""
    pts = []
    for (ax, ay), (bx, by) in zip(poly[:-1], poly[1:]):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(math.ceil(L / step)))
        pts += [(ax + (bx - ax) * j / n, ay + (by - ay) * j / n) for j in range(n)]
    pts.append(tuple(poly[-1]))
    return pts
