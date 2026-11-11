"""Temporizadores de EVENTOS en tiempo real (1.3.26, sim3d_gpu.timers). No toca el dt del solver XPBD.

Hasta 1.3.24 Sim3D.frame pasaba dt = 1/60 fijo y varios contadores acumulaban ese dt por frame: a N fps reales iban
N/60 veces mas lentos que el reloj (medido 10 nov 2026: la ligadura de 0,3 s tardaba 1,70 s a 10 fps y nunca terminaba
a <= 8,3 fps porque el hueco entre frames superaba 0,12 s). Con tiempo_real=true esos contadores usan el tiempo real
entre pasos (now - now anterior) con un tope por paso max_frame_s.

tiempo_real: false = comportamiento de 1.3.24 identico.
max_frame_s 0,15 (APROXIMADO): >= periodo de frame a 8 fps (0,125 s) con margen para jitter, asi a 8-12 fps el tiempo
contado es el real; y < 0,3 s, asi un solo frame largo nunca completa una ligadura (hacen falta >= 2 pasos con energia).
ligadura_hueco_max_s 0,3 (APROXIMADO): hueco maximo entre dos pasos CONSECUTIVOS con energia sobre el mismo pediculo.
La interrupcion real (un paso sin energia/contacto o sin punta) reinicia siempre, a cualquier fps; el hueco solo cubre
pasos que no llegaron (p. ej. camara congelada)."""

TIMERS_DEFAULT = {"tiempo_real": True, "max_frame_s": 0.15, "ligadura_hueco_max_s": 0.3}
LEGACY_LIGATION_CAP_S = 1 / 30      # 1.3.24: tope por frame de la ligadura
LEGACY_LIGATION_GAP_S = 0.12        # 1.3.24: hueco maximo entre llamadas


def timers_cfg(cfg):
    """cfg (proc_cfg) -> dict completo de sim3d_gpu.timers (claves ausentes = TIMERS_DEFAULT)."""
    t = (cfg or {}).get("timers") or {}
    out = dict(TIMERS_DEFAULT)
    for k, v in t.items():
        if k in out and v is not None:
            out[k] = type(TIMERS_DEFAULT[k])(v)
    return out


def event_dt(tc, dt, now, t_prev):
    """dt para temporizadores de eventos. OFF: dt (el del solver, 1/60 en la app). ON: now - t_prev con tope
    max_frame_s; primer paso (o reloj reiniciado hacia atras): dt con el mismo tope."""
    if not tc["tiempo_real"]:
        return dt
    real = dt if t_prev is None or now < t_prev else now - t_prev
    return min(max(float(real), 0.0), float(tc["max_frame_s"]))
