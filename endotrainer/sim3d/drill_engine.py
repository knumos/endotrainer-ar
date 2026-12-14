"""Motor 'drill' (1.3.46): almohadilla plana de Tissue3D SIN física (no se llama al solver) + lógica del drill
(entrenamiento.py). Las puntas se proyectan sobre la superficie como en los procedimientos (surface_point/depth_point),
así que el seguimiento por cámara y el ratón funcionan igual. Coste por frame: la lógica del drill (Python, <0,1 ms)
en lugar de los subpasos XPBD -> nunca más lento que un procedimiento."""
import time

import numpy as np

from . import entrenamiento as ent
from .tissue import Tissue3D


class DrillTissue(Tissue3D):
    es_drill = True

    def __init__(self, cfg, preset, drill_id, tier=None):
        self.drill_id = drill_id
        self.drill = None
        super().__init__(cfg, preset)
        X = np.asarray(self.scene.X, float)
        fx, fy = (cfg.get("field_m") or [0.1, 0.07])[:2]
        top = X[:, 2].max()
        self.z0 = float(top)                       # superficie de la almohadilla (z de la cara superior)
        self.drill = ent.make_drill(drill_id, tier or ent.TIERS[0], (fx, fy), self.z0)
        self.contexto_drill = {}                   # récord, reto, etc. (lo rellena app3d al conocer al alumno)
        self.fis_ms = []                           # 1.3.58: cuerpos blandos (pelota, vaso, gasa), medidos APARTE de la logica

    # -- ciclo
    def reset(self):
        super().reset()
        if getattr(self, "drill", None) is not None:
            self.drill.reset()

    def set_tier(self, tier):
        """Cambia la dificultad (al conocer al alumno: progresión adaptativa). Reinicia el drill."""
        if tier not in ent.TIERS or self.drill is None or tier == self.drill.tier:
            return
        self.drill = ent.make_drill(self.drill_id, tier, (self.drill.fx, self.drill.fy), self.z0)

    def step(self, dt, tools, now=None):
        t0 = time.perf_counter()
        self.t = (self.t + dt) if now is None else float(now)
        self.grab = {}                             # nunca hay agarre de tejido: la ficha la lleva el drill
        if self.drill is not None:
            self.drill.update(self.t, tools or {})
            self.banner = self.drill.banner(self.t)
        self.sim_ms.append((time.perf_counter() - t0) * 1000.0)
        if len(self.sim_ms) > 1200:
            del self.sim_ms[:600]
        if self.drill is not None and hasattr(self.drill, "fisica"):
            t1 = time.perf_counter()
            try:
                if self.drill.fisica(self.t):
                    self.fis_ms.append((time.perf_counter() - t1) * 1000.0)
            except Exception as e:  # noqa  (la fisica visual nunca debe tumbar la sesion)
                if not getattr(self, "_fis_err", False):
                    print("[aviso] fisica del drill:", repr(e)); self._fis_err = True
            if len(self.fis_ms) > 1200:
                del self.fis_ms[:600]

    # -- HUD / informe
    def hud_lines(self):
        extra = []
        b = self.contexto_drill.get("record")
        if b:
            extra.append(f"Récord: {b['puntuacion']}/100" + (f" · mejor tiempo {b['tiempo_s']:.1f} s" if b.get("tiempo_s") else "")
                         + f" · {b['estrellas']}★")
        r = self.contexto_drill.get("reto")
        if r and r.get("drill") == self.drill_id:
            extra.append(r["texto"] + (" · CUMPLIDO" if r.get("cumplido") else ""))
        if self.contexto_drill.get("aviso"):
            extra.insert(0, self.contexto_drill["aviso"])      # 1.3.47: dificultad forzada bloqueada
        return self.drill.hud_lines(extra)

    def report(self):
        ms = np.array(self.sim_ms[-600:]) if self.sim_ms else np.zeros(1)
        return {**self.drill.report(), "preset": self.scene.preset, "tets": int(self.scene.n_tets),
                "logica_ms_medio": round(float(ms.mean()), 3), "logica_ms_p95": round(float(np.percentile(ms, 95)), 3),
                "subpasos": 0, "sim_ms_medio": round(float(ms.mean()), 3), "sim_ms_p95": round(float(np.percentile(ms, 95)), 3),
                **self._fis_report()}

    def _fis_report(self):
        """1.3.58: coste de los cuerpos blandos (solo frames en que se movieron; dormidos = 0)."""
        f = np.array(self.fis_ms[-600:]) if self.fis_ms else np.zeros(1)
        return {"fisica_blanda_ms_medio": round(float(f.mean()), 3), "fisica_blanda_ms_p95": round(float(np.percentile(f, 95)), 3),
                "fisica_blanda_frames": int(len(self.fis_ms))}
