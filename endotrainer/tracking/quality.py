"""Metricas de calidad del tracking para el informe de sesion (1.3.26). Solo lectura: no cambia la deteccion ni el agarre.

Por mano (frames con tracking de color activo):
- cinta_detectada_pct: frames con la mano detectada (blob propio, no posicion retenida).
- blobs_pct {"2", "1", "0"}: dos cintas separadas / un blob / ningun blob.
- cambios_estado_por_min: cambios ABIERTA <-> CERRADA de GraspMonitor por minuto.
- cierres_sospechosos: pasos a CERRADA en un frame sin dos cintas ni fusion (blob unico ambiguo: agotada, sin_referencia,
  retenida o mano retenida) = candidatos a falso cierre.
- cierres_breves: CERRADA que se reabre en < breve_s (0,3 s): otro sintoma de falso cierre.
- retenciones: eventos (no frames) de apertura retenida por falta de la 2a cinta; retenciones_agotadas: las que pasaron a
  agotada; oclusiones: eventos de posicion retenida (marcador no visto).
Global: aruco_marcadores_medio y aruco_3_o_mas_pct (frames con hoja AR), y fps_proceso medio."""

BREVE_S = 0.3


class TrackingQuality:
    def __init__(self, breve_s=BREVE_S):
        self.breve_s = float(breve_s)
        self.reset()

    def reset(self):
        self.h = {}; self.t0 = None; self.t_last = None; self.frames = 0
        self.aruco_n = 0; self.aruco_sum = 0; self.aruco_ge3 = 0

    def _hand(self, k):
        return self.h.setdefault(k, {"n": 0, "det": 0, "b2": 0, "b1": 0, "b0": 0, "flips": 0, "sosp": 0, "breves": 0,
                                     "ret": 0, "ret_ag": 0, "ocl": 0, "_st": None, "_mode": None, "_closed_t": None,
                                     "_lost": False})

    def update(self, tracker, grasp, now, aruco_seen=None):
        """Llamar una vez por frame procesado, despues de GraspMonitor.update."""
        if tracker is None:
            return
        if self.t0 is None:
            self.t0 = now
        self.t_last = now; self.frames += 1
        if aruco_seen is not None:
            self.aruco_n += 1; self.aruco_sum += int(aruco_seen); self.aruco_ge3 += int(aruco_seen) >= 3
        blobs = getattr(tracker, "jaw_blobs", {}) or {}; modes = getattr(tracker, "jaw_mode", {}) or {}
        for k in getattr(tracker, "markers", {}):
            d = self._hand(k); d["n"] += 1
            nb = blobs.get(k); md = modes.get(k)
            lost = nb is None
            if nb == 2:
                d["b2"] += 1
            elif nb == 1:
                d["b1"] += 1
            else:
                d["b0"] += 1
            if not lost:
                d["det"] += 1
            if lost and not d["_lost"] and (getattr(tracker, "state", {}) or {}).get(k) is not None:
                d["ocl"] += 1
            d["_lost"] = lost
            if md == "retenida" and d["_mode"] != "retenida":
                d["ret"] += 1
            if md == "agotada" and d["_mode"] == "retenida":
                d["ret_ag"] += 1
            st = grasp.state.get(k) if grasp is not None else None
            prev = d["_st"]
            if prev is not None and st is not None and st != prev:
                d["flips"] += 1
                if st == "CERRADA":
                    d["_closed_t"] = now
                    if md not in ("dos", "fusion"):
                        d["sosp"] += 1
                elif d["_closed_t"] is not None and now - d["_closed_t"] < self.breve_s:
                    d["breves"] += 1
            if st is not None:
                d["_st"] = st
            d["_mode"] = md

    def report(self, stages=None):
        dur = 0.0 if self.t0 is None else max(0.0, self.t_last - self.t0)
        mins = dur / 60.0
        out = {"frames": self.frames, "duracion_s": round(dur, 1),
               "fps_proceso": None if dur <= 0 else round((self.frames - 1) / dur, 1), "por_mano": {}}
        for k, d in self.h.items():
            n = max(1, d["n"]); pct = lambda v: round(100.0 * v / n, 1)
            out["por_mano"][k] = {"cinta_detectada_pct": pct(d["det"]),
                                  "blobs_pct": {"2": pct(d["b2"]), "1": pct(d["b1"]), "0": pct(d["b0"])},
                                  "cambios_estado": d["flips"],
                                  "cambios_estado_por_min": None if mins <= 0 else round(d["flips"] / mins, 1),
                                  "cierres_sospechosos": d["sosp"], "cierres_breves": d["breves"],
                                  "retenciones": d["ret"], "retenciones_agotadas": d["ret_ag"], "oclusiones": d["ocl"]}
        if self.aruco_n:
            out["aruco_marcadores_medio"] = round(self.aruco_sum / self.aruco_n, 2)
            out["aruco_3_o_mas_pct"] = round(100.0 * self.aruco_ge3 / self.aruco_n, 1)
        if stages:
            out["etapas_ms"] = stages
        return out
