"""Estado de la pinza (ABIERTA / CERRADA) por mano a partir de la apertura de las mordazas, con histeresis.
Metricas: agarres, tiempo cerrada y 'pinza sobre estructura critica' (cerrar con la punta dentro de la zona critica).
Apertura en unidades normalizadas (1.0 = media altura del campo). Umbrales APROXIMADOS (shared JSON / calibracion).
Antirrebote temporal (close_debounce_s, APROXIMADO 0.08 s): el cierre se confirma tras ese tiempo sin reabrir (> umbral de apertura).
Oclusion (occlusion_hold_s, APROXIMADO, tope 0.3 s): si se pierde el marcador con la pinza CERRADA, se mantiene CERRADA
como mucho ese tiempo y luego pasa a None (sin dato) -> el tejido se suelta; nunca queda pegado. 0 = comportamiento v1.3.0."""

OPEN, CLOSED = "ABIERTA", "CERRADA"
DEBOUNCE_S = 0.08          # APROXIMADO (antirrebote de cierre)
OCCLUSION_HOLD_S = 0.3     # APROXIMADO; tambien es el tope maximo permitido


class GraspMonitor:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.thr = {}          # mano -> (cierre, apertura) tras calibrar (o desde config.yaml grasp.por_mano)
        self.avisos = []
        c_, o_ = float(self.cfg["close_threshold"]), float(self.cfg["open_threshold"])
        if c_ >= o_:           # umbrales al reves (copiados invertidos a config.yaml): la pinza leeria ABIERTA/CERRADA al reves
            self.cfg["close_threshold"], self.cfg["open_threshold"] = min(c_, o_), max(c_, o_)
            if c_ == o_:
                self.cfg["open_threshold"] = c_ * 1.5 + 1e-6
            self.avisos.append(f"grasp: close_threshold ({c_}) >= open_threshold ({o_}); se usan ordenados")
        pm = self.cfg.get("por_mano")
        if isinstance(pm, dict):
            for hand, pair in pm.items():
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    try:
                        lo, hi = float(pair[0]), float(pair[1])
                    except (TypeError, ValueError):
                        continue
                    if lo >= hi:
                        lo, hi = min(lo, hi), max(lo, hi)
                        if lo == hi:
                            hi = lo * 1.5 + 1e-6
                        self.avisos.append(f"grasp.por_mano.{hand}: invertidos; se usan ordenados")
                    self.thr[str(hand)] = (lo, hi)
        self.debounce = max(0.0, float(self.cfg.get("close_debounce_s", DEBOUNCE_S)))
        self.hold_s = min(OCCLUSION_HOLD_S, max(0.0, float(self.cfg.get("occlusion_hold_s", OCCLUSION_HOLD_S))))
        self.reset()

    def reset(self):
        self.state, self.opening = {}, {}
        self.grasps, self.closed_time = {}, {}
        self.critical, self.per_structure, self.events = 0, {}, []
        self.banner, self.banner_until, self._last = None, -1e9, None
        self._pending, self._lost_t0, self.holding = {}, {}, {}

    def thresholds(self, hand):
        return self.thr.get(hand, (self.cfg["close_threshold"], self.cfg["open_threshold"]))

    def inverted_hands(self, closed, opened):
        """Manos cuya apertura con la pinza CERRADA supera a la ABIERTA en >= calib_min_span (calibracion invertida:
        cintas mal colocadas o pasos al reves). calibrate() las descarta; esto solo lo detecta para avisar."""
        span = float(self.cfg.get("calib_min_span", 0.0))
        return sorted(h for h, c in closed.items() if c is not None and opened.get(h) is not None and c - opened[h] >= span)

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

    def update(self, openings, tips, structures, T, now, held=None, stale=None):
        """openings: {mano: apertura normalizada | None (sin dato)}. Devuelve lista de eventos de este frame.
        held (1.3.24): manos cuya apertura es DESCONOCIDA este frame (falta la 2a cinta pero la mano se ve): se conserva
        el estado tal cual y no se toca el antirrebote (ni se inicia ni se cancela). None = como 1.3.23.
        stale (prototipo jaw_robust): manos cuya posicion la RETIENE el tracker (marcador no visto este frame). CERRADA:
        el tope de oclusion (occlusion_hold_s) cuenta desde el primer frame sin marcador; ABIERTA: sin cambios.
        None o vacio = 1.3.24 identico."""
        dt = 0.0 if self._last is None else max(0.0, now - self._last)
        self._last = now
        ev = []
        held = held or (); stale = stale or ()
        for hand, o in openings.items():
            prev = self.state.get(hand)
            if hand in stale:
                self._pending.pop(hand, None); self.opening[hand] = None
                if prev == CLOSED:
                    t0 = self._lost_t0.setdefault(hand, now)
                    if self.hold_s > 0 and now - t0 < self.hold_s:
                        self.holding[hand] = True; self.closed_time[hand] = self.closed_time.get(hand, 0.0) + dt
                    else:
                        self.state[hand] = None; self.holding[hand] = False
                elif prev == OPEN:
                    self._lost_t0.setdefault(hand, now)
                continue                                  # sin dato nuevo: nunca se cierra con una posicion retenida
            if hand in held and o is not None and prev is not None:
                self._lost_t0.pop(hand, None); self.holding[hand] = False
                if prev == CLOSED:
                    self.closed_time[hand] = self.closed_time.get(hand, 0.0) + dt
                continue                                  # sin dato nuevo: ni estado ni antirrebote cambian
            self.opening[hand] = o
            if o is None:
                self._pending.pop(hand, None)
                t0 = self._lost_t0.setdefault(hand, now)
                if prev == CLOSED and self.hold_s > 0 and now - t0 < self.hold_s:
                    self.holding[hand] = True        # oclusion breve: se mantiene el agarre
                    self.closed_time[hand] = self.closed_time.get(hand, 0.0) + dt
                else:
                    self.state[hand] = None; self.holding[hand] = False
                continue
            self._lost_t0.pop(hand, None); self.holding[hand] = False
            c_thr, o_thr = self.thresholds(hand)
            if prev is None:
                new = CLOSED if o < (c_thr + o_thr) / 2 else OPEN
            elif prev == OPEN and (o < c_thr or hand in self._pending):
                if o > o_thr:
                    self._pending.pop(hand, None); new = OPEN
                else:
                    t0 = self._pending.setdefault(hand, now)
                    new = CLOSED if now - t0 >= self.debounce - 1e-9 else OPEN
                    if new == CLOSED:
                        self._pending.pop(hand, None)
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
