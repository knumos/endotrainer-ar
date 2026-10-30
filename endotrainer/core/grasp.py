"""Estado de la pinza (ABIERTA / CERRADA) por mano a partir de la apertura de las mordazas, con histeresis.
Metricas: agarres, tiempo cerrada y 'pinza sobre estructura critica' (cerrar con la punta dentro de la zona critica).
Apertura en unidades normalizadas (1.0 = media altura del campo). Umbrales APROXIMADOS (shared JSON / calibracion)."""

OPEN, CLOSED = "ABIERTA", "CERRADA"


class GraspMonitor:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.thr = {}          # mano -> (cierre, apertura) tras calibrar
        self.reset()

    def reset(self):
        self.state, self.opening = {}, {}
        self.grasps, self.closed_time = {}, {}
        self.critical, self.per_structure, self.events = 0, {}, []
        self.banner, self.banner_until, self._last = None, -1e9, None

    def thresholds(self, hand):
        return self.thr.get(hand, (self.cfg["close_threshold"], self.cfg["open_threshold"]))

    def calibrate(self, closed, opened):
        """closed/opened: {mano: apertura}. Devuelve {mano: (cierre, apertura)} o lanza ValueError."""
        out = {}
        for h, c in closed.items():
            o = opened.get(h)
            if c is None or o is None or o - c < self.cfg["calib_min_span"]:
                continue
            out[h] = (c + self.cfg["calib_close_frac"] * (o - c), c + self.cfg["calib_open_frac"] * (o - c))
        if not out:
            raise ValueError("Calibracion de pinza fallida: no se vio la diferencia abierta/cerrada")
        self.thr.update(out)
        return out

    def update(self, openings, tips, structures, T, now):
        """openings: {mano: apertura normalizada | None (sin dato)}. Devuelve lista de eventos de este frame."""
        dt = 0.0 if self._last is None else max(0.0, now - self._last)
        self._last = now
        ev = []
        for hand, o in openings.items():
            prev = self.state.get(hand)
            self.opening[hand] = o
            if o is None:
                self.state[hand] = None
                continue
            c_thr, o_thr = self.thresholds(hand)
            if prev is None:
                new = CLOSED if o < (c_thr + o_thr) / 2 else OPEN
            elif prev == OPEN and o < c_thr:
                new = CLOSED
            elif prev == CLOSED and o > o_thr:
                new = OPEN
            else:
                new = prev
            if prev == CLOSED and new == CLOSED:
                self.closed_time[hand] = self.closed_time.get(hand, 0.0) + dt
            if prev == OPEN and new == CLOSED:          # agarre (no cuenta al re-detectar ya cerrada)
                self.grasps[hand] = self.grasps.get(hand, 0) + 1
                p = tips.get(hand)
                hit = None
                if p is not None and T is not None and structures:   # 3D llama con T=None, sin estructuras 2D
                    lim = self.cfg["critical_distance"] * T.u
                    best = min(((s.distance_px(p, T), s.name) for s in structures if s.critical), key=lambda b: b[0], default=None)  # empate: la primera (igual que JS)
                    if best is not None and best[0] <= lim:
                        hit = best[1]
                if hit:
                    self.critical += 1
                    self.per_structure[hit] = self.per_structure.get(hit, 0) + 1
                    self.banner, self.banner_until = f"PINZA SOBRE ESTRUCTURA CRÍTICA: {hit}", now + self.cfg["banner_s"]
                e = {"t": round(now, 2), "mano": hand, "estructura_critica": hit}
                self.events.append(e); ev.append(e)
            self.state[hand] = new
        if now > self.banner_until:
            self.banner = None
        return ev

    def report(self):
        return {"agarres_por_mano": dict(self.grasps),
                "tiempo_cerrada_s": {k: round(v, 1) for k, v in self.closed_time.items()},
                "pinza_sobre_critica_total": self.critical, "pinza_sobre_critica_por_estructura": dict(self.per_structure),
                "umbrales_calibrados": {k: [round(a, 4), round(b, 4)] for k, (a, b) in self.thr.items()}}
