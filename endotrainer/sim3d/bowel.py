"""Anastomosis manual 3D: dos cabos intestinales como cuerpos blandos tubulares (XPBD, misma GPU/CPU que la pelvis),
aguja curva rigida y sutura como cable con tension REAL calculada de su elongacion (EA del monofilamento) que pasa
sin friccion por los puntos de anclaje y tira de la pared (acoplamiento bidireccional). Metricas por punto:
profundidad (transmural / superficial / pared posterior), distancia al borde, separacion, desviacion del plan,
tension (N) y aposicion de los bordes. Valores APROXIMADOS para entrenamiento."""
import os
import time
import numpy as np
from .scene import _TA, _TB, _CORN
from .xpbd import XPBDSolver
from .fisica_perf import paso_solver, sync_fisica
from .timers import timers_cfg, event_dt
from .geom import ray_triangles  # noqa: F401  (1.3.34: movido a geom.py; mismo objeto)

OPEN, CLOSED = "ABIERTA", "CERRADA"
_FACES = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]


def _blocks(tet_cube, cube_class):
    nc = len(cube_class)
    ct = -np.ones((nc, 5), np.int32); fill = np.zeros(nc, np.int32)
    for t, c in enumerate(tet_cube.tolist()):
        ct[c, fill[c]] = t; fill[c] += 1
    live = np.nonzero(fill > 0)[0]
    order = live[np.argsort(cube_class[live], kind="stable")]
    cnt = np.bincount(cube_class[order], minlength=8)
    return {"cube_tets": ct[order], "starts": np.concatenate([[0], np.cumsum(cnt)]).astype(np.int32)}


class TubeScene:
    """Dos cabos (tubo 0 a la izquierda, tubo 1 a la derecha) enfrentados por su borde de corte sobre el eje x."""

    def __init__(self, cfg, preset="media"):
        a = cfg["anastomosis"]; self.cfg = cfg; self.preset = preset
        na, nl, nr = a["presets"][preset]["grid"]
        assert na % 2 == 0, "na debe ser par (coloreado periodico)"
        seg = a["segments"][a.get("segment", "delgado")]; self.segment = a.get("segment", "delgado")
        ro, wall, L, gap = seg["r_out"], seg["wall"], a["length"], a["gap"]
        ri = ro - wall; cx, yc, zc = a["center"][0], a["center"][1], ro
        self.ro, self.ri, self.wall, self.axis_yz = ro, ri, wall, np.array([yc, zc])
        X, T, cube, cls, tube_v, jv, kv, th = [], [], [], [], [], [], [], []
        off = 0; ncube = 0
        self.edge_x = []
        for s in (0, 1):
            x_edge = cx - gap / 2 if s == 0 else cx + gap / 2
            x_far = x_edge - L if s == 0 else x_edge + L
            self.edge_x.append(x_edge)
            for i in range(na):
                for j in range(nl + 1):
                    for k in range(nr + 1):
                        t = 2 * np.pi * i / na; r = ri + wall * k / nr
                        xx = x_far + (x_edge - x_far) * j / nl
                        X.append((xx, yc + r * np.cos(t), zc + r * np.sin(t))); tube_v.append(s); jv.append(j); kv.append(k); th.append(t)
            vid = lambda i, j, k: off + ((i % na) * (nl + 1) + j) * (nr + 1) + k
            for i in range(na):
                for j in range(nl):
                    for k in range(nr):
                        c = [vid(i + p, j + q, k + d) for p, q, d in _CORN]
                        for tt in (_TA if (i + j + k) % 2 == 0 else _TB):
                            T.append([c[q] for q in tt]); cube.append(ncube)
                        cls.append((i % 2) * 4 + (j % 2) * 2 + (k % 2)); ncube += 1
            off = len(X)
        self.X = np.array(X, float); T = np.array(T, np.int64)
        self.tube_of_v = np.array(tube_v); self.j_of_v = np.array(jv); self.k_of_v = np.array(kv); self.theta_of_v = np.array(th)
        self.nl, self.nr, self.na = nl, nr, na
        D = self._Ds(T); neg = np.linalg.det(D) < 0
        T[neg, 1], T[neg, 2] = T[neg, 2].copy(), T[neg, 1].copy()
        self.T = T.astype(np.int32); D = self._Ds(self.T)
        self.vol = np.linalg.det(D) / 6.0; self.Dm_inv = np.linalg.inv(D)
        self.tet_cube = np.array(cube, np.int32); self.cube_class = np.array(cls, np.int32)
        self.mat = np.zeros(len(self.T), np.int32); self.node_of_tet = -np.ones(len(self.T), np.int32)
        m = seg.get("material", a["material"]); E, nu, rho = m["E"], m["nu"], m["rho"]
        self.mu = np.full(len(self.T), E / (2 * (1 + nu))); self.lam = np.full(len(self.T), E * nu / ((1 + nu) * (1 - 2 * nu)))
        mass = np.zeros(len(self.X)); np.add.at(mass, self.T.ravel(), np.repeat(rho * self.vol / 4, 4)); self.mass = mass
        self.pinned = self.j_of_v <= a.get("pinned_rings", 1) - 1          # extremos lejanos sujetos (pinzas de campo)
        self.inv_mass = np.where(self.pinned, 0.0, 1.0 / np.maximum(mass, 1e-12))
        self.blocks = _blocks(self.tet_cube, self.cube_class)
        self.structures = []; self.rest_stable = True
        # soporte (mesenterio + puntos de apoyo): mayor lejos del borde, debil en la boca para que el hilo la mueva
        u = self.j_of_v / nl
        self.home_k = (a["home_far"] * (1 - u) + a["home_edge"] * u).astype(np.float32)
        self.spacing = float(max(2 * np.pi * ro / na, L / nl))

    def _Ds(self, T):
        P = self.X[T]
        return np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]], -1)

    @property
    def n_tets(self):
        return len(self.T)




class Anastomosis3D:
    procedure = "anastomosis"; procedural = 0.0

    def __init__(self, cfg, preset="media"):
        self.cfg = cfg; self.a = cfg["anastomosis"]; self.timers = timers_cfg(cfg)
        t0 = time.perf_counter()
        self.scene = TubeScene(cfg, preset)
        self.solver = XPBDSolver(self.scene, {**cfg, "gravity": cfg["gravity"] * self.a["gravity_scale"]})
        self.build_s = time.perf_counter() - t0
        self.substeps = int(self.a["presets"][preset]["substeps"])
        self.active = np.ones(self.scene.n_tets, bool); self.topo = 0; self._surf = None
        sc = self.scene
        # plan: n puntos en la cara visible (superior) de cada cabo, a 'edge_mm' del borde
        p = self.a["plan"]; ths = np.radians(p["theta_deg"])
        self.theta_mes = np.radians(self.a["mesentery"]["theta_deg"])
        self.plan = []
        for th in ths:
            pts = []
            for s in (0, 1):
                x = sc.edge_x[s] + (-1 if s == 0 else 1) * p["edge_m"]
                pts.append(np.array([x, sc.axis_yz[0] + sc.ro * np.cos(th), sc.axis_yz[1] + sc.ro * np.sin(th)]))
            self.plan.append({"theta": float(th), "A": pts[0], "B": pts[1]})
        self.reset()

    # ------------------------------------------------------------------ estado
    def reset(self):
        self.solver.x0.from_numpy(self.scene.X.astype(np.float32)); self._x0_shift = 0.0
        self.solver.home.from_numpy(np.asarray(self.scene.home_k, np.float32)); self.__dict__.pop("_w_close", None)
        self.solver.reset(); self.t = 0.0; self._pos = None
        self.grab = {}; self.sim_ms = []; self.events = []; self.banner = None; self.banner_until = 0.0
        self.smoke = np.zeros((0, 7), np.float32); self.alert_levels = {}; self.jaw = {}
        self.anchors = []          # [{v: vertices (k,), w: pesos, tube, entry, depth, ...}]
        self.stitches = []         # puntos completos (pares A,B)
        self.cur = None            # pasada en curso {tube, entry, n, depth, t0, hand}
        self.pending_A = None
        self.rest_len = None; self.tension = 0.0; self.max_tension = 0.0
        self.needle_tip = None; self.needle_free = None    # extremo libre del hilo (aguja)
        self.cheese = 0; self.back_wall = 0; self.shallow = 0; self.wrong_side = 0
        self.grasps = 0; self.pulling = {}; self.thread_broken = False; self.pull_max = 0.0; self.pull_plane = None
        self.knot = None; self._dt = 1 / 60; self._t_last = None

    def positions(self):
        if self._pos is None:
            sync_fisica(self)
            self._pos = self.solver.positions()
        return self._pos

    def surface(self):
        if self._surf is None:
            T = self.scene.T
            F = np.concatenate([T[:, list(f)] for f in _FACES]); opp = np.concatenate([T[:, k] for k in range(4)])
            _, inv, cnt = np.unique(np.sort(F, axis=1), axis=0, return_inverse=True, return_counts=True)
            b = cnt[inv.ravel()] == 1; F, opp = F[b], opp[b]
            X = self.scene.X; n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
            flip = (n * (X[opp] - X[F[:, 0]])).sum(1) > 0; F[flip] = F[flip][:, [0, 2, 1]]
            self._surf = F.astype(np.int32)
        return self._surf

    def vertex_colors(self):
        k = self.scene.k_of_v / max(self.scene.nr, 1)
        ser = np.array(self.a["colors"]["serosa"], np.float32); muc = np.array(self.a["colors"]["mucosa"], np.float32)
        C = self.a["colors"]
        if "cartilago" in C:      # bronquio: anillos cartilaginosos (cara anterior/lateral) y pared membranosa posterior
            th = np.mod(self.scene.theta_of_v, 2 * np.pi)
            memb = np.abs(np.angle(np.exp(1j * (th - np.radians(C.get("membranosa_centro_deg", 180)))))) < np.radians(C.get("membranosa_arco_deg", 110)) / 2
            ring = (self.scene.j_of_v // max(int(C.get("anillo_paso_j", 2)), 1)) % 2 == 0
            out = np.where(memb[:, None], np.array(C["membranosa"], np.float32)[None],
                           np.where(ring[:, None], np.array(C["cartilago"], np.float32)[None], ser[None]))
            ser = out
        c = muc[None] * (1 - k[:, None]) + (ser if ser.ndim == 2 else ser[None]) * k[:, None]
        cut = self.scene.j_of_v == self.scene.nl          # borde de corte: rojo vivo
        c[cut] = np.array(self.a["colors"]["corte"], np.float32)
        return c.astype(np.float32)

    def bleed_weights(self, x, now):
        return np.zeros(len(x), np.float32)

    def surface_point(self, o, d):
        x = self.positions(); F = self.surface()
        t, k = ray_triangles(np.asarray(o, float), np.asarray(d, float) / np.linalg.norm(d), x[F[:, 0]], x[F[:, 1]], x[F[:, 2]])
        return None if t is None else np.asarray(o) + t * np.asarray(d) / np.linalg.norm(d)

    def tool_from_ray(self, hand, o, d):
        """Punta 3D: impacto en la serosa; si no hay impacto (o se tira del hilo), plano de trabajo en el aire."""
        d = np.asarray(d, float) / np.linalg.norm(d)
        if self.cur is not None and self.cur["hand"] == hand:
            return self.cur["entry"].copy()
        if hand != self.a["needle_hand"] and self.anchors:
            # traccion del hilo: plano frente a la optica que pasa por el ultimo anclaje
            if self.pull_plane is None:
                self.pull_plane = (self._anchor_pos(self.anchors[-1]), -d.copy())
            q, nrm = self.pull_plane; den = float(d @ nrm)
            if abs(den) > 1e-9:
                s_ = float((q - o) @ nrm) / den
                if s_ > 0:
                    return o + s_ * d
        p = self.surface_point(o, d)
        if p is not None:
            return p
        z = self.a["air_z"]
        s = (z - o[2]) / d[2] if abs(d[2]) > 1e-9 else -1
        return o + s * d if s > 0 else p

    def _banner(self, text, now, dur=2.0):
        self.banner, self.banner_until = text, now + dur

    def _event(self, kind, now, **kw):
        self.events.append({"t": round(now, 2), "tipo": kind, **kw})

    # ------------------------------------------------------------------ geometria del cabo
    def _local(self, p):
        """(tubo, distancia al borde (m), radio desde el eje, angulo) de un punto."""
        sc = self.scene
        yz = np.asarray(p[1:]) - sc.axis_yz; r = float(np.linalg.norm(yz)); th = float(np.arctan2(yz[1], yz[0]))
        s = 0 if p[0] < 0.5 * (sc.edge_x[0] + sc.edge_x[1]) else 1
        de = (sc.edge_x[0] - p[0]) if s == 0 else (p[0] - sc.edge_x[1])
        return s, float(de), r, th

    def _anchor_vertices(self, p, tube):
        x = self.positions(); sc = self.scene
        cand = np.nonzero(sc.tube_of_v == tube)[0]
        d = np.linalg.norm(x[cand] - p, axis=1); o = np.argsort(d)[:8]
        w = 1.0 / np.maximum(d[o], 1e-4); return cand[o], w / w.sum()

    # ------------------------------------------------------------------ paso
    def _slots(self, tools):
        items = sorted(tools.items())[:2]
        out, used = [], set()
        for hand, tl in items:
            g = self.grab.get(hand)
            if g is not None and g.get("h") in (0, 1) and g["h"] not in used:
                out.append((g["h"], (hand, tl))); used.add(g["h"])
        free = [k for k in (0, 1) if k not in used]
        for hand, tl in items:
            if not any(o[1][0] == hand for o in out):
                out.append((free.pop(0), (hand, tl)))
        return sorted(out, key=lambda o: o[0])

    def step(self, dt, tools, now=None):
        now = self.t + dt if now is None else now; self.t = now
        dt_ev = event_dt(self.timers, dt, now, self._t_last); self._t_last = now; self._dt = dt_ev   # aguja y nudo
        a = self.a
        tips = [None, None]; tr = [0.0, 0.0]; owners = [None, None]
        # mano sin tracking (ausente o sin pos): se suelta lo que sujetaba (como Tissue3D.step); sin traccion fantasma
        activas = {h_ for h_, t_ in (tools or {}).items() if t_ and t_.get("pos") is not None}
        for h_ in list(self.pulling):
            if h_ not in activas:
                if self.pulling.get(h_) and h_ != self.a["needle_hand"]:
                    self.pull_plane = None
                self.pulling[h_] = False
                self.alert_levels.pop(h_, None)
                if h_ in self.jaw:
                    self.jaw[h_] = OPEN
        for h_ in [k_ for k_ in self.alert_levels if k_ not in activas]:
            self.alert_levels.pop(h_, None)
        if self.cur is not None and self.cur.get("hand") not in activas:
            self.cur = None
        for h, (hand, tl) in self._slots(tools):
            p, jaw = tl.get("pos"), tl.get("jaw"); prev = self.jaw.get(hand); owners[h] = hand
            if p is None:
                self.jaw[hand] = jaw; continue
            p = np.asarray(p, float)
            if prev == OPEN and jaw == CLOSED:
                self.grasps += 1
                s, de, r, th = self._local(p)
                if hand != self.a["needle_hand"]:
                    self.pulling[hand] = True     # la otra pinza sujeta y tracciona el hilo
                elif r > self.scene.ro - max(0.0015, 0.15 * self.scene.ro) and r < self.scene.ro + 0.003 and 0.0005 < de < self.a["max_edge_m"]:
                    n = np.array([0.0, np.cos(th), np.sin(th)])
                    self.cur = {"hand": hand, "tube": s, "entry": p.copy(), "n": n, "depth": 0.0, "t0": now, "de": de, "theta": th}
                else:
                    if os.environ.get("ENDO_DEBUG"): print("MISS", round(r, 4), round(self.scene.ro, 4), round(de, 4), round(float(th), 2))
                    self._banner(f"Porta: clava la aguja en {a.get('entry_surface', 'la serosa')} a 3-5 mm del borde", now, 1.0)
            if self.cur is not None and self.cur["hand"] == hand:
                if jaw == CLOSED:
                    self.cur["depth"] = min(a["max_depth_m"], self.cur["depth"] + a["drive_mps"] * dt_ev)
                    self.needle_tip = self.cur["entry"] - self.cur["n"] * self.cur["depth"]
                    if self.cur["depth"] > self.scene.wall + a["back_wall_m"] and not self.cur.get("bw"):
                        self.cur["bw"] = True; self.back_wall += 1
                        self._event("pared_posterior", now, cabo="AB"[self.cur["tube"]])
                        self._banner("¡AGUJA EN LA PARED POSTERIOR! (riesgo de cerrar la luz)", now)
                    self.alert_levels[hand] = (2 if self.cur.get("bw") else (1 if self.cur["depth"] > self.scene.wall else 0), "pared posterior", max(0.0, self.scene.wall + a["back_wall_m"] - self.cur["depth"]))
                else:
                    self._finish_pass(now)
            elif jaw == CLOSED and self.pulling.get(hand):
                if self.anchors and self.knot is None:
                    self.needle_free = p.copy()
                self.alert_levels[hand] = (0, "", 1.0)
            else:
                self.pulling[hand] = False
                if hand != self.a["needle_hand"]:
                    self.pull_plane = None
                self.alert_levels[hand] = (0, "", 1.0)
                tips[h] = p; tr[h] = 0.001
            self.jaw[hand] = jaw
        self._thread_forces(now)
        self._knot_close()
        paso_solver(self, dt, tips, tr, owners)          # sim_ms (con solape_gpu: al sincronizar)
        if now > self.banner_until:
            self.banner = None

    def _finish_pass(self, now):
        c = self.cur; self.cur = None; a = self.a
        if c["depth"] < 0.4 * self.scene.wall:
            self._banner("Pasada abortada (no entró en la pared)", now, 1.2); return
        v, w = self._anchor_vertices(c["entry"], c["tube"])
        trans = c["depth"] >= self.scene.wall * a["transmural_frac"]
        if not trans:
            self.shallow += 1; self._banner("PUNTO SUPERFICIAL (no transmural)", now, 1.5)
        if self.pending_A is None:
            self.pending_A = {"v": v, "w": w, **c, "transmural": trans}
            self.anchors.append(self.pending_A)
        else:
            if c["tube"] == self.pending_A["tube"]:
                self.wrong_side += 1; self._banner("Pasa el punto por el OTRO cabo", now, 1.5)
            B = {"v": v, "w": w, **c, "transmural": trans}; self.anchors.append(B)
            A = self.pending_A; self.pending_A = None
            k = len(self.stitches); pl = self.plan[min(k, len(self.plan) - 1)]
            dev = 0.5 * (np.linalg.norm(A["entry"] - pl["A"]) + np.linalg.norm(B["entry"] - pl["B"]))
            sp = None
            if self.stitches:
                q = self.stitches[-1]; sp = float(abs(self._ang(A["theta"], q["A"]["theta"])) * self.scene.ro)
            st = {"A": A, "B": B, "t": now, "desviacion_m": float(dev), "separacion_m": sp, "tension_N": None}
            if self.stitches and self.stitches[-1]["tension_N"] is None:   # tension maxima al tirar tras ese punto
                self.stitches[-1]["tension_N"] = round(self.pull_max, 3)
            self.pull_max = 0.0
            self.stitches.append(st)
            self._event("punto", now, n=k + 1, transmural=bool(A["transmural"] and B["transmural"]),
                        borde_mm=[round(A["de"] * 1000, 1), round(B["de"] * 1000, 1)], desviacion_mm=round(dev * 1000, 1))
            self._banner(f"Punto {k + 1} completado", now, 1.0)
        # longitud en reposo del cable: se añade el tramo nuevo con su geometria actual (mantiene la tension previa)
        self.rest_len = 0.0 if self.rest_len is None else self.rest_len + self._last_seg_len()
        self.needle_free = c["entry"] + c["n"] * 0.004
        self.needle_tip = None

    def tie_knot(self, now, throws=None):
        """Nudo final (p.ej. de cirujano 2-1-1): el primer lazo se cierra hasta la tension objetivo aproximando los
        bordes; si el primer lazo es simple, desliza al soltar. Seguro con >= secure_throws lazos. APROXIMADO."""
        k = self.a["knot"]
        if self.knot is not None or len(self.stitches) < 1 or self.pending_A is not None or self.cur is not None:
            self._banner("Nudo: completa antes un punto (A y B)", now, 1.2); return False
        throws = list(throws or k["default_throws"])
        self.__dict__.pop("_w_close", None)
        self.knot = {"throws": throws, "phase": "cierre", "t0": now, "aposicion_antes_mm": round(self.apposition_mm(), 2)}
        self.pulling = {}
        self._event("nudo_inicio", now, lazos=throws)
        self._banner("Nudo de cirujano: primer lazo doble, cerrando..." if throws[0] >= 2 else "Nudo: primer lazo simple", now, 1.5)
        return True

    def _knot_update(self, T, L, L0, now):
        k = self.a["knot"]; kn = self.knot
        if kn["phase"] == "cierre":
            if T < k["target_N"] and now - kn["t0"] < 6.0:
                self.rest_len = max(0.0, self.rest_len - k["cinch_mps"] * self._dt)
            else:
                kn["phase"] = "bloqueado"; kn["tension_cierre_N"] = round(T, 3)
                if kn["throws"][0] < 2:      # primer lazo simple: desliza antes del segundo lazo
                    self.rest_len += max(0.0, L - L0) * (1 - k["single_first_slip_frac"])
                    self._event("nudo_deslizado", now); self._banner("EL PRIMER LAZO SIMPLE HA DESLIZADO (usa lazo doble)", now, 2.0)
                # el nudo fija los bordes: objetivo de cierre = separacion actual - residual (menos si el 1er lazo deslizo)
                frac = k.get("close_frac", 0.9) * (1 - k["single_first_slip_frac"] if kn["throws"][0] < 2 else 1.0)
                kn["cierre_obj_m"] = max(0.0, (self.apposition_mm() / 1000 - k.get("residual_m", 0.0005)) * frac)
                kn["t_lock"] = now; kn["separacion_en_puntos_antes_mm"] = self.stitch_gap_mm()
                seg = len(kn["throws"]) >= k["secure_throws"]
                kn["seguro"] = bool(seg); kn["aposicion_despues_mm"] = round(self.apposition_mm(), 2)
                self._event("nudo", now, lazos=kn["throws"], seguro=seg, tension_N=round(T, 2))
                self._banner(("Nudo seguro " if seg else "NUDO INSEGURO ") + "-".join(map(str, kn["throws"])), now, 1.5)

    def _knot_close(self):
        """Aproximacion de bordes tras el nudo: la forma de reposo (x0, a la que tira el soporte home_k) de cada cabo se
        desplaza hacia la linea de sutura, con peso axial (0 en el extremo sujeto, 1 en el borde) y angular (maximo en
        los puntos dados). Rampa de ~1 s para estabilidad. APROXIMADO (cierre geometrico, no friccion del nudo)."""
        kn = self.knot
        if not kn or "cierre_obj_m" not in kn or not self.stitches:
            return
        k = self.a["knot"]; ramp = min(1.0, (self.t - kn["t_lock"]) / k.get("close_s", 1.0))
        c = kn["cierre_obj_m"] * ramp
        if abs(c - self._x0_shift) < 2e-5:
            return
        sc = self.scene
        if not hasattr(self, "_w_close"):
            th = np.array([st["A"]["theta"] for st in self.stitches] + [st["B"]["theta"] for st in self.stitches])
            d = np.abs((sc.theta_of_v[:, None] - th[None] + np.pi) % (2 * np.pi) - np.pi).min(1)
            w_th = np.maximum(k.get("close_floor", 0.35), np.exp(-(d / k.get("close_sigma_rad", 0.6)) ** 2))
            w_ax = (sc.j_of_v / sc.nl) ** 2
            sign = np.where(sc.tube_of_v == 0, 1.0, -1.0)
            self._w_close = (sign * w_th * w_ax)[:, None] * np.array([[1.0, 0, 0]])
            # el nudo sujeta los bordes: soporte mas rigido cerca de los puntos (pin suave)
            wpin = (w_th * w_ax ** 2).astype(np.float32)
            self.solver.home.from_numpy(np.maximum(sc.home_k, k.get("pin_home", 0.05) * wpin).astype(np.float32))
        X0 = sc.X + self._w_close * (c / 2)
        self.solver.x0.from_numpy(X0.astype(np.float32)); self._x0_shift = c

    def _anchor_pos(self, an, x=None):
        x = self.positions() if x is None else x
        return (x[an["v"]] * an["w"][:, None]).sum(0)

    def _path_points(self, x=None, include_tail=True):
        P = [self._anchor_pos(an, x) for an in self.anchors]
        if include_tail and self.needle_free is not None and P:
            P.append(self.needle_free)
        return P

    def _path_len(self, include_tail=True):
        P = self._path_points(include_tail=include_tail)
        return float(sum(np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1)))

    def _last_seg_len(self):
        P = self._path_points(include_tail=False)
        return float(np.linalg.norm(P[-1] - P[-2])) if len(P) >= 2 else 0.0

    def _thread_forces(self, now):
        """Tension uniforme del cable (sin friccion en los anclajes): T = EA * max(0, L - L0) / L0, tope de rotura.
        Fuerza sobre cada anclaje = T (u_prev + u_next) -> desplazamiento por subpaso con la rigidez local de la pared."""
        a = self.a; x = self.positions(); push = np.zeros_like(x)
        if self.rest_len is None or len(self.anchors) < 1 or self.needle_free is None:
            self.tension = 0.0; self.T_s = 0.0; self.solver.push.from_numpy(push.astype(np.float32)); return
        if self.knot is not None:            # el hilo queda anudado en el ultimo anclaje (sin cola libre)
            self.needle_free = self._anchor_pos(self.anchors[-1], x)
        P = self._path_points(x)
        L = float(sum(np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1)))
        L0 = self.rest_len + a["slack_m"]
        T = a["EA_N"] * max(0.0, L - L0) / L0
        if self.knot is not None:
            self._knot_update(T, L, L0, now)
            L0 = self.rest_len + a["slack_m"]; T = a["EA_N"] * max(0.0, L - L0) / L0
        if T > a["pullthrough_N"]:     # la pared cede antes que el hilo: lo corta hasta el limite (cheese-wiring)
            self.rest_len += (L - L0) * (1 - a["pullthrough_N"] / T); T = a["pullthrough_N"]
        if T > a["thread_break_N"] and not self.thread_broken:   # solo si pullthrough_N > rotura del hilo (p.ej. 5-0)
            self.thread_broken = True; self._event("rotura_hilo", now, tension_N=round(T, 2))
            self._banner("HILO ROTO", now, 2.0)
        self.tension = T; self.max_tension = max(self.max_tension, T); self.pull_max = max(self.pull_max, T)
        if T > a["cheese_N"]:
            if now - getattr(self, "_last_cheese", -9) > 2.0:
                self.cheese += 1; self._last_cheese = now
                self._event("desgarro_punto", now, tension_N=round(T, 2))
                self._banner(f"TENSIÓN EXCESIVA {T:.1f} N: el punto corta la pared", now, 1.5)
        k_wall = a["k_local_Npm"]
        # acoplamiento explicito estabilizado: la fuerza aplicada a la pared es la tension filtrada (relajacion)
        self.T_s = getattr(self, "T_s", 0.0) + a["tension_relax"] * (T - getattr(self, "T_s", 0.0)); Ts = self.T_s
        for i, an in enumerate(self.anchors):
            f = np.zeros(3)
            for j in (i - 1, i + 1):
                if 0 <= j < len(P):
                    u = P[j] - P[i]; n = np.linalg.norm(u)
                    if n > 1e-9:
                        f += u / n
            # desplazamiento por subpaso tal que, frente al soporte (home_k), el equilibrio sea ~T/k_pared
            disp = Ts * f / k_wall
            push[an["v"]] += (an["w"] * len(an["v"]) * self.scene.home_k[an["v"]])[:, None] * disp[None]
        self.solver.push.from_numpy(push.astype(np.float32))

    def _ang(self, th, ref):
        """Diferencia angular con signo (rad) en [-pi, pi)."""
        return float((th - ref + np.pi) % (2 * np.pi) - np.pi)

    def mesenteric_closed(self):
        tol = np.radians(self.a["mesentery"]["closed_tol_deg"])
        return any(abs(self._ang(st["A"]["theta"], self.theta_mes)) < tol and abs(self._ang(st["B"]["theta"], self.theta_mes)) < tol
                   for st in self.stitches)

    def _mesentery_mesh(self, x):
        sc = self.scene; m = self.a["mesentery"]
        if not hasattr(self, "_mes_ids"):
            i_mes = int(round(self.theta_mes / (2 * np.pi) * sc.na)) % sc.na
            self._mes_ids = [
                [int(np.nonzero((sc.tube_of_v == s) & (sc.j_of_v == j) & (sc.k_of_v == sc.nr) &
                                (np.abs(sc.theta_of_v - 2 * np.pi * i_mes / sc.na) < 1e-6))[0][0]) for j in range(sc.nl + 1)]
                for s in (0, 1)
            ]
        out = []
        col = np.array(m["color"], np.float32)
        for s in (0, 1):
            ids = self._mes_ids[s]
            top = x[ids]
            d = np.array([0, np.cos(self.theta_mes), 0.0]) * m["width_m"]
            bot = top + d; bot[:, 2] = 0.0005
            V = np.concatenate([top, bot]).astype(np.float32); n = len(top)
            F = np.array([[j, j + 1, n + j] for j in range(n - 1)] + [[j + 1, n + j + 1, n + j] for j in range(n - 1)], np.int32)
            F2 = np.concatenate([F, F[:, ::-1]])     # doble cara
            from .render_gl import vertex_normals
            N = vertex_normals(V, F)
            out.append((V, N, np.tile(col, (len(V), 1)), F2))
            # vasos rectos (APROXIMADO): arcadas que llegan al borde mesenterico
            from .render_gl import tube_mesh
            for j in range(1, n - 1, 2):
                Vv, Nv, Fv = tube_mesh([bot[j] * 0.6 + top[j] * 0.4, top[j]], 0.00035, 6, 2)
                out.append((Vv, Nv, np.tile(np.array(m["vessel_color"], np.float32), (len(Vv), 1)), Fv))
        return out

    # ------------------------------------------------------------------ render extra
    def extra_meshes(self):
        from .render_gl import tube_mesh, sphere_mesh
        out = []; x = self.positions()
        if self.a["mesentery"].get("enabled", True):
            out += self._mesentery_mesh(x)
        thread = np.array(self.a["colors"]["hilo"], np.float32)
        P = self._path_points(x)
        if len(P) >= 2:
            pts = [P[0]]
            for i in range(len(P) - 1):
                sag = 0.0 if self.tension > 0.05 else 0.002
                m = 0.5 * (P[i] + P[i + 1]) + np.array([0, 0, -sag])
                pts += [m, P[i + 1]]
            V, N, F = tube_mesh(pts, 0.00025, 6, 3); out.append((V, N, np.tile(thread, (len(V), 1)), F))
        tip = self.needle_tip if self.needle_tip is not None else self.needle_free
        if tip is not None:
            ang = np.linspace(0, np.pi * 0.95, 14); r = self.a["needle_r"]
            n = self.cur["n"] if self.cur is not None else np.array([0, 0, 1.0])
            side = np.cross(n, [1.0, 0, 0]); side /= max(np.linalg.norm(side), 1e-9)
            c = tip + n * r
            arc = [c - n * r * np.cos(t) + side * r * np.sin(t) for t in ang]
            V, N, F = tube_mesh(arc, 0.00045, 8, 2); out.append((V, N, np.tile(np.array([0.78, 0.8, 0.84], np.float32), (len(V), 1)), F))
        k = len(self.stitches)
        for i, pl in enumerate(self.plan):
            col = np.array((0.15, 0.85, 0.35) if i < k else ((0.95, 0.1, 0.85) if i == k else (0.95, 0.85, 0.1)), np.float32)
            for q in ("A", "B"):
                if i == k and q == "A" and self.pending_A is not None:
                    continue
                V, N, F = sphere_mesh(pl[q] + np.array([0, 0, 0.0004]), 0.0007, 8); out.append((V, N, np.tile(col, (len(V), 1)), F))
        return out

    # ------------------------------------------------------------------ metricas
    def cleared_pct(self):
        return 0.0

    def hud_lines(self):
        k = len(self.stitches); n = len(self.plan)
        nxt = "A (izq.)" if self.pending_A is None else "B (dcho.)"
        s = [f"Anastomosis 3D · puntos {k}/{n} · siguiente: cabo {nxt}",
             f"Tensión del hilo {self.tension:.2f} N (máx {self.max_tension:.2f}) · aposición {self.apposition_mm():.1f} mm"]
        if self.cur is not None:
            s.append(f"Aguja: {self.cur['depth'] * 1000:.1f} mm (pared {self.scene.wall * 1000:.1f} mm) · borde {self.cur['de'] * 1000:.1f} mm")
        lab = self.a["mesentery"].get("label", "Borde mesentérico")
        s.append(f"{lab}: " + ("cerrado" if self.mesenteric_closed() else "SIN CERRAR (zona de riesgo de fuga)") + f" · segmento {self.scene.segment}, pared {self.scene.wall * 1000:.1f} mm")
        s.append(f"superficiales {self.shallow} · pared post. {self.back_wall} · cortes por tensión {self.cheese}")
        if self.knot:
            g = self.stitch_gap_mm()
            s.append(f"Nudo {'-'.join(map(str, self.knot['throws']))}: {self.knot['phase']}"
                     + ("" if "seguro" not in self.knot else (" · SEGURO" if self.knot["seguro"] else " · INSEGURO"))
                     + ("" if g is None else f" · bordes en los puntos {g:.1f} mm"))
        return s

    def apposition_mm(self):
        """Separacion media entre los bordes de corte en la cara superior (mm)."""
        x = self.positions(); sc = self.scene
        top = (sc.j_of_v == sc.nl) & (np.sin(sc.theta_of_v) > 0.3) & (sc.k_of_v == sc.nr)
        a = x[top & (sc.tube_of_v == 0)][:, 0].mean(); b = x[top & (sc.tube_of_v == 1)][:, 0].mean()
        return float((b - a) * 1000)

    def stitch_gap_mm(self):
        """Separacion media de los bordes (mm) justo en los angulos de los puntos dados (lo que cierra el nudo)."""
        if not self.stitches:
            return None
        x = self.positions(); sc = self.scene; g = []
        for st in self.stitches:
            d = np.abs((sc.theta_of_v - st["A"]["theta"] + np.pi) % (2 * np.pi) - np.pi)
            m = (sc.j_of_v == sc.nl) & (sc.k_of_v == sc.nr) & (d < 0.2)
            if (m & (sc.tube_of_v == 0)).any() and (m & (sc.tube_of_v == 1)).any():
                g.append(x[m & (sc.tube_of_v == 1)][:, 0].mean() - x[m & (sc.tube_of_v == 0)][:, 0].mean())
        return round(float(np.mean(g)) * 1000, 2) if g else None

    def classify(self, T):
        a = self.a
        return "floja" if T < a["tension_lo_N"] else ("tensa" if T > a["tension_hi_N"] else "adecuada")

    def report(self):
        ms = np.array(self.sim_ms[-600:]) if self.sim_ms else np.zeros(1)
        per = []
        for i, st in enumerate(self.stitches):
            T = st["tension_N"] if st["tension_N"] is not None else round(self.pull_max, 3)
            per.append({"n": i + 1, "profundidad_mm": [round(st["A"]["depth"] * 1000, 1), round(st["B"]["depth"] * 1000, 1)],
                        "transmural": bool(st["A"]["transmural"] and st["B"]["transmural"]),
                        "pared_posterior": bool(st["A"].get("bw") or st["B"].get("bw")),
                        "borde_mm": [round(st["A"]["de"] * 1000, 1), round(st["B"]["de"] * 1000, 1)],
                        "separacion_mm": None if st["separacion_m"] is None else round(st["separacion_m"] * 1000, 1),
                        "desviacion_mm": round(st["desviacion_m"] * 1000, 1), "tension_N": T, "tension": self.classify(T)})
        seps = [p["separacion_mm"] for p in per if p["separacion_mm"] is not None]
        return {"procedimiento": "anastomosis_3d", "preset": self.scene.preset, "tets": int(self.scene.n_tets),
                "vertices": int(len(self.scene.X)), "subpasos": self.substeps, "puntos": len(per), "plan": len(self.plan),
                "por_punto": per, "tension_final_N": round(self.tension, 3), "tension_max_N": round(self.max_tension, 3),
                "aposicion_mm": round(self.apposition_mm(), 2),
                "separacion_cv": round(float(np.std(seps) / np.mean(seps)), 3) if len(seps) >= 2 else None,
                "segmento": self.scene.segment, "pared_mm": round(self.scene.wall * 1000, 1),
                "borde_mesenterico_cerrado": bool(self.mesenteric_closed()),
                "hilo_roto": self.thread_broken, "superficiales": self.shallow, "pared_posterior": self.back_wall, "cortes_por_tension": self.cheese,
                "cabo_equivocado": self.wrong_side,
                "nudo": None if self.knot is None else {**{k: v for k, v in self.knot.items() if k not in ("t0", "t_lock", "cierre_obj_m")},
                                                        **({"aposicion_despues_mm": round(self.apposition_mm(), 2), "separacion_en_puntos_mm": self.stitch_gap_mm()} if "t_lock" in self.knot else {})}, "sim_ms_medio": round(float(ms.mean()), 2),
                "sim_ms_p95": round(float(np.percentile(ms, 95)), 2), "eventos": self.events[-50:]}
