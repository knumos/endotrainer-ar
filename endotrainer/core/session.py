"""Resumen de sesion: JSON por defecto; PNG solo con autorizacion explicita."""
import json, os, time
from datetime import datetime
import cv2
import numpy as np
from .storage import private_dir, private_open, private_png


class Session:
    def __init__(self):
        self.reset()

    def reset(self):
        self.t0 = None; self.mode_time = {}; self.path = {}; self._last = None

    def tick(self, mode_name, now):
        if self.t0 is None:
            self.t0 = now
        if self._last is not None:
            self.mode_time[mode_name] = self.mode_time.get(mode_name, 0.0) + (now - self._last)
        self._last = now

    def add_path(self, hand, d):
        self.path[hand] = self.path.get(hand, 0.0) + d

    def report(self, st, alerts, now=None):
        now = now if now is not None else (self._last if self._last is not None else time.time())
        t0 = self.t0 if self.t0 is not None else now
        ov = st.modes.get(st.mode)
        d6 = st.modes.get(6)
        return {
            "version": __import__("endotrainer").__version__, "plataforma": "python", "fecha": datetime.now().isoformat(timespec="seconds"),
            "modo_final": ov.name if ov else "Sin overlay", "duracion_s": round(now - t0, 1),
            "tiempo_por_modo_s": {k: round(v, 1) for k, v in self.mode_time.items()},
            "invasiones_total": alerts.invasions, "invasiones_por_estructura": dict(alerts.per_structure),
            "colisiones_instrumentos": alerts.collisions,
            "recorrido_por_mano_unidades": {k: round(v, 2) for k, v in self.path.items()},
            "nota_recorrido": "unidades normalizadas (1.0 = media altura del campo); independiente de la resolución",
            "diseccion": d6.metrics(now) if d6 else None,
            "pinza": st.grasp.report() if hasattr(st, "grasp") else None,
            "sutura": st.suture.report() if hasattr(st, "suture") else None,
            "bisel_deg": st.bevel, "horizonte_bloqueado": st.horizon_lock,
            **({"grabacion": st.recorder.report()} if getattr(st, "recorder", None) is not None and st.recorder.enabled else {}),
            **({"calidad_tracking": st.tq.report()} if getattr(st, "tq", None) is not None and getattr(st, "tracker", None) is not None else {}),
        }

    def save(self, st, alerts, frame=None, outdir="sessions", *, with_image=False):
        if with_image and frame is None:
            raise ValueError("A frame is required for an explicitly requested image")
        private_dir(outdir)
        rep = self.report(st, alerts)
        base = os.path.join(outdir, datetime.now().strftime("session_%Y%m%d_%H%M%S_%f"))
        stem = base
        for n in range(100):
            cand = base if n == 0 else f"{base}_{n}"
            try:
                with private_open(cand + ".json") as f:
                    json.dump(rep, f, ensure_ascii=False, indent=2)
                stem = cand
                break
            except FileExistsError:
                if n == 99:
                    raise
        if with_image:
            private_png(stem + ".png", summary_image(frame, rep, st))
        print("Sesion guardada:", stem + (".json /.png" if with_image else ".json (sin imagen)"))
        return stem, rep



def summary_image(frame, rep, st):
    from .drawing import Canvas
    h, w = frame.shape[:2]
    panel = np.full((h, int(w * 0.42), 3), 25, np.uint8)
    img = np.hstack([frame, panel])
    cv = Canvas(img, use_pil=st.use_pil)
    x, y, s = w + cv.sc(20), cv.sc(24), cv.sc
    lines = [("RESUMEN DE SESIÓN", 22, True), (rep["fecha"], 14, False), ("", 8, False),
             (f"Modo final: {rep['modo_final']}", 16, True), (f"Duración: {rep['duracion_s']} s", 16, False),
             (f"Invasiones: {rep['invasiones_total']}", 16, True)]
    lines += [(f"   · {k}: {v}", 14, False) for k, v in rep["invasiones_por_estructura"].items()]
    lines += [(f"Choques de instrumentos: {rep['colisiones_instrumentos']}", 16, True)]
    lines += [(f"Recorrido {k}: {v}", 15, False) for k, v in rep["recorrido_por_mano_unidades"].items()]
    if rep.get("pinza"):
        g = rep["pinza"]
        lines += [(f"Agarres: " + (", ".join(f"{k} {v}" for k, v in g["agarres_por_mano"].items()) or "0"), 15, False),
                  (f"Pinza sobre estructura crítica: {g['pinza_sobre_critica_total']}", 15, True)]
    if rep.get("sutura") and rep["sutura"]["puntos_hechos"]:
        u = rep["sutura"]
        lines += [(f"Sutura: {u['puntos_hechos']}/{u['puntos_total']} puntos · espaciado CV {u['espaciado_cv']}", 15, True),
                  ("Tensión: " + (", ".join(f"{k} {v}" for k, v in u["tension"].items()) or "-"), 15, False)]
    if rep["diseccion"]:
        d = rep["diseccion"]
        lines += [("", 8, False), ("Disección linfática", 16, True),
                  (f"Zona objetivo despejada: {d['zona_objetivo_despejada_pct']} %", 15, False),
                  (f"Ganglios expuestos: {d['ganglios_expuestos']}/{d['ganglios_total']}", 15, False),
                  (f"Tiempo: {d['tiempo_s']} s", 15, False)]
    for t, sz, b in lines:
        cv.text(t, (x, y), "texto", sz, b, "lt"); y += s(sz + 12)
    return cv.compose()
