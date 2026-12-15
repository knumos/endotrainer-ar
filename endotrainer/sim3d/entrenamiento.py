"""Calentamiento tipo FLS en 3D/AR (drills) + progresión adaptativa + mecánicas de juego + datos del panel (1.3.46).

Inspirado en el entrenamiento por etapas de simuladores comerciales (p. ej. Laptitude): ejercicios cortos con las
pinzas REALES seguidas por cámara (cintas de color + estimación de mordaza ABIERTA/CERRADA), sin sensores nuevos.

Todo es APROXIMADO y orientativo: la puntuación imita la fórmula FLS (tiempo de corte − tiempo − penalización por
error) pero NO está validada contra FLS y no es una métrica clínica. Los datos salen solo de lo medido en la sesión
(tiempo, errores detectados, recorrido de las puntas); no se inventa nada.

Este módulo es Python puro (sin taichi ni ventana): lo usan app3d (motor 'drill'), menu (tarjetas y panel) y tests.
Los parámetros por drill y dificultad viven en shared/endotrainer_data.json -> sim3d_gpu.entrenamiento.
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import random
from datetime import date, datetime, timedelta

import numpy as np

from endotrainer import shared

from .textsafe import clean_alumno

TIERS = ("estudiante", "residente", "cirujano")
TIER_TXT = {"estudiante": "Estudiante", "residente": "Residente", "cirujano": "Cirujano"}
HANDS = ("izquierda", "derecha")
HAND_TXT = {"izquierda": "IZQUIERDA (cian)", "derecha": "DERECHA (verde)"}
OPEN, CLOSED = "ABIERTA", "CERRADA"
CSV_NAME = "entrenamiento.csv"
COLUMNS = ["fecha", "alumno", "drill", "dificultad", "completado", "tiempo_s", "errores", "puntuacion", "estrellas",
           "objetivos", "objetivos_total", "recorrido_izq_mm", "recorrido_der_mm", "recorrido_total_mm", "precision_mm",
           "detalle_errores", "version",
           # 1.3.51: metricas uniformes AL FINAL (los entrenamiento.csv antiguos se actualizan sin descolocar columnas)
           "economia_izq_cm", "economia_der_cm", "colisiones_pinzas", "tension_excesiva_eventos", "tension_excesiva_s",
           "fuera_campo_eventos", "fuera_campo_s", "penalizacion_uniforme",
           # 1.3.53: Bloque C (dianas, anillos, flexion excesiva, anatomia AR, grapados), tambien AL FINAL
           "dianas_limpias", "anillos_colocados", "flexion_excesiva_eventos", "anatomia_aciertos", "anatomia_errores",
           "grapados",
           # 1.3.62: Bloque D (orden de la spec de Phys), tambien AL FINAL
           "sangre_ml", "sangrado_control_s", "sellados_bipolares", "cortes_sangrantes_proc", "grapado_espera_s",
           "contratraccion_pct", "succion_ml", "vesicula_perforaciones"]
NOTA = ("Calentamiento APROXIMADO: puntuación orientativa estilo FLS (no validada); tiempo, errores y recorrido medidos "
        "con el seguimiento por cámara (cintas de color, sin sensores).")

# Colores BGR (OpenCV). En la capa RGBA de la salida GLFW se invierten (ver Drill._c).
COL = {"izquierda": (255, 230, 0), "derecha": (40, 220, 40), "neutro": (200, 200, 200), "ok": (80, 210, 80),
       "error": (40, 40, 235), "ficha": (30, 140, 255), "ficha_borde": (10, 70, 160), "diana": (0, 215, 255),
       "vaso": (90, 80, 200), "vaso_borde": (50, 40, 140), "zona": (0, 220, 255), "clip": (215, 215, 220),
       "linea": (0, 215, 255), "cortado": (80, 210, 80), "sombra": (25, 25, 25)}


# ------------------------------------------------------------------------------------------------ configuración
_DEFAULT = {
    "orden": ["drill_posicion", "drill_agarre", "drill_transferencia", "drill_clipaje", "drill_corte", "drill_energia", "drill_esponja",
              "drill_nudo_virtual", "drill_sutura_continua", "drill_needle_targeting", "drill_ring_tower",
              "drill_recorrer_intestino", "drill_cateter"],
    "progresion": {"subir_sesiones": 2, "subir_estrellas": 2, "bajar_sesiones": 3, "bloqueo_obligatorio": True,
                   "instructor_desbloqueo": True, "libres": [], "desbloqueo_estrellas": 2},
    "puntuacion": {"estrellas_2": 60, "estrellas_3": 85, "max_incompleto": 40},
    "recorrido": {"min_paso_mm": 0.5, "max_paso_mm": 30.0},
}


_LOCAL = {}          # config.yaml -> entrenamiento (1.3.47); ver set_local()


def _deep(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _deep(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def set_local(local):
    """Aplica el bloque `entrenamiento:` de config.yaml (1.3.47) sobre el del JSON compartido. Claves:
    puntuacion {estrellas_2, estrellas_3, max_incompleto} · progresion {bloqueo_obligatorio, instructor_desbloqueo,
    libres [alumnos], subir_sesiones, subir_estrellas, bajar_sesiones, desbloqueo_estrellas} · corte {acepta:
    [mordaza, energia]} · drills {id: {comun|tiers: {...}}}. Valores no válidos se ignoran con aviso (nunca falla el
    arranque). set_local(None) vuelve a los valores del JSON."""
    global _LOCAL
    _LOCAL = _clean_local(local) if isinstance(local, dict) else {}
    return _LOCAL


def _num(v, lo, hi):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if lo <= f <= hi else None


def _clean_local(local):
    out = {}; avisos = []
    pu = local.get("puntuacion")
    if isinstance(pu, dict):
        d = {}
        for k in ("estrellas_2", "estrellas_3", "max_incompleto"):
            if k in pu:
                v = _num(pu[k], 0, 100)
                if v is None:
                    avisos.append(f"puntuacion.{k}={pu[k]!r} (0-100)")
                else:
                    d[k] = v
        e2 = d.get("estrellas_2", float(_base()["puntuacion"]["estrellas_2"]))
        e3 = d.get("estrellas_3", float(_base()["puntuacion"]["estrellas_3"]))
        if e2 >= e3:
            avisos.append(f"estrellas_2 ({e2:g}) debe ser menor que estrellas_3 ({e3:g}): se usan los valores por defecto")
            d.pop("estrellas_2", None); d.pop("estrellas_3", None)
        if d:
            out["puntuacion"] = d
    pr = local.get("progresion")
    if isinstance(pr, dict):
        d = {}
        for k in ("bloqueo_obligatorio", "instructor_desbloqueo"):
            if k in pr:
                d[k] = _truthy(pr[k])
        if "sin_bloqueo" in pr:              # 1.3.51: drills abiertos sin la estrella del anterior
            sb = pr["sin_bloqueo"]
            sb = [sb] if isinstance(sb, str) else (sb if isinstance(sb, (list, tuple)) else [])
            d["sin_bloqueo"] = [str(x).strip() for x in sb if str(x).strip().startswith("drill_")]
        if "libres" in pr:
            lv = pr["libres"]
            lv = [lv] if isinstance(lv, str) else (lv if isinstance(lv, (list, tuple)) else [])
            d["libres"] = [clean_alumno(str(x)) for x in lv if clean_alumno(str(x))]
        for k, lo, hi in (("subir_sesiones", 1, 20), ("subir_estrellas", 1, 3), ("bajar_sesiones", 1, 20), ("desbloqueo_estrellas", 1, 3)):
            if k in pr:
                v = _num(pr[k], lo, hi)
                if v is None:
                    avisos.append(f"progresion.{k}={pr[k]!r} ({lo}-{hi})")
                else:
                    d[k] = int(v)
        if d:
            out["progresion"] = d
    co = local.get("corte")
    if isinstance(co, dict) and "acepta" in co:
        ac = co["acepta"]; ac = [ac] if isinstance(ac, str) else (ac if isinstance(ac, (list, tuple)) else [])
        ac = [str(x).strip().lower() for x in ac]
        ac = [{"cerrada": "mordaza", "jaw": "mordaza"}.get(x, x) for x in ac]
        if ac and all(x in ("mordaza", "energia") for x in ac):
            out.setdefault("drills", {}).setdefault("drill_corte", {}).setdefault("comun", {})["acepta"] = sorted(set(ac))
        else:
            avisos.append(f"corte.acepta={co['acepta']!r} (usa mordaza y/o energia)")
    dr = local.get("drills")
    if isinstance(dr, dict):
        out["drills"] = _deep(out.get("drills", {}), {k: v for k, v in dr.items() if isinstance(v, dict)})
    for a_ in avisos:
        print("[aviso] config.yaml entrenamiento:", a_)
    return out


def _truthy(v):
    if isinstance(v, str):
        return v.strip().lower() in ("on", "true", "1", "yes", "si", "sí")
    return bool(v)


def _base():
    g = shared.data().get("sim3d_gpu", {}).get("entrenamiento", {}) or {}
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _DEFAULT.items()}
    for k, v in g.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def cfg():
    """sim3d_gpu.entrenamiento del JSON compartido + config.yaml (entrenamiento:) + valores por defecto."""
    return _deep(_base(), _LOCAL) if _LOCAL else _base()


def drill_ids():
    """Drills jugables (orden de desbloqueo)."""
    c = cfg(); d = c.get("drills", {})
    return [i for i in c["orden"] if i in d]


def is_drill(pid):
    return pid in drill_ids()


def meta(drill):
    """{key, title, corto, habilidad, descripcion, tiers{...}} del drill."""
    return cfg().get("drills", {}).get(drill, {})


def params(drill, tier):
    m = meta(drill); t = tier if tier in TIERS else TIERS[0]
    return {**(m.get("comun") or {}), **((m.get("tiers") or {}).get(t) or {})}


def fuera():
    """Ejercicios del análisis que NO se implementan como drill (id -> motivo)."""
    return dict(cfg().get("fuera", {}))


def menu_keys():
    return {d: meta(d).get("key", "-") for d in drill_ids()}


# ------------------------------------------------------------------------------------------------ utilidades
def _f(v, default=None):
    """Número de una celda CSV (coma decimal) o default."""
    try:
        s = str(v).strip().replace(",", ".")
        if s.startswith("'"):
            s = s[1:]
        return float(s) if s not in ("", "None") else default
    except (TypeError, ValueError):
        return default


def stars_for(score, completed, errors, sc=None):
    """1★ completado · 2★ puntuación ≥ estrellas_2 · 3★ puntuación ≥ estrellas_3 y sin errores."""
    sc = sc or cfg()["puntuacion"]
    if not completed:
        return 0
    if score >= float(sc["estrellas_3"]) and int(errors) == 0:
        return 3
    if score >= float(sc["estrellas_2"]):
        return 2
    return 1


def fls_score(t, errors, t_cut, penal_s, completed, frac_done, max_incompleto=40):
    """Puntuación orientativa 0-100 estilo FLS: 100·(t_corte − t − penal·errores)/t_corte si se completa (mínimo 10);
    sin completar: max_incompleto·fracción hecha. APROXIMADO (no validada)."""
    if not completed:
        return int(round(max(0.0, min(1.0, frac_done)) * max_incompleto))
    t_cut = max(1.0, float(t_cut))
    raw = (t_cut - float(t) - float(penal_s) * int(errors)) / t_cut
    return int(round(max(10.0, min(100.0, 100.0 * raw))))


def bar_state(pct, ok_at, mid_frac=0.5):
    """Mismo criterio que app3d.bar_state (copiado para no importar el motor 3D desde este módulo puro)."""
    pct = float(pct)
    return "ok" if pct >= ok_at else ("mid" if pct >= mid_frac * ok_at else "low")


def _seed(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12], 16)


# ------------------------------------------------------------------------------------------------ drills
class Drill:
    """Base: reloj (empieza al ver la primera pinza), errores, recorrido de puntas, precisión, mensajes."""
    id = ""

    def __init__(self, drill_id, tier, field, z0):
        self.id = drill_id
        self.tier = tier if tier in TIERS else TIERS[0]
        self.p = params(drill_id, self.tier)
        self.fx, self.fy = float(field[0]), float(field[1])
        self.z0 = float(z0)
        rc = cfg()["recorrido"]
        self._min_step = float(rc["min_paso_mm"]) / 1000.0; self._max_step = float(rc["max_paso_mm"]) / 1000.0
        self.reset()

    # -- estado común
    def reset(self):
        self.t0 = None; self.t = 0.0; self.t_fin = None
        self.errors = 0; self.err_kind = {}
        self.path = {h: 0.0 for h in HANDS}; self._last = {}
        self.prec = []
        self.msg, self.msg_until, self.msg_err = None, -1.0, False
        self.tools = {}
        self.version = 0          # sube con cada cambio visible (clave de la capa GL)
        self._cierre = {}; self._t_cierre = None; self._t_fis = None     # 1.3.58: cierre mostrado por mano + reloj de la fisica
        self._setup()

    def _setup(self):
        pass

    def xy(self, u, v):
        return np.array([u * self.fx, v * self.fy], float)

    def p3(self, xy, dz=0.0):
        return np.array([xy[0], xy[1], self.z0 + dz], float)

    def _error(self, kind, now, text):
        self.errors += 1; self.err_kind[kind] = self.err_kind.get(kind, 0) + 1
        self._say(text, now, True)

    def _say(self, text, now, err=False):
        self.msg, self.msg_until, self.msg_err = text, now + (1.6 if err else 1.0), err
        self.version += 1

    def near(self, pos, xy, r_m):
        """Punta dentro del círculo (plano) y a <= z_tol de la superficie (APROXIMADO: profundidad estimada)."""
        if pos is None:
            return False
        ztol = float(self.p.get("z_tol_mm", 12)) / 1000.0
        return float(np.hypot(pos[0] - xy[0], pos[1] - xy[1])) <= r_m and (pos[2] - self.z0) <= ztol

    @staticmethod
    def dist_xy(pos, xy):
        return float(np.hypot(pos[0] - xy[0], pos[1] - xy[1]))

    def _track_path(self, tools):
        for h in HANDS:
            tl = tools.get(h)
            p = None if not tl or tl.get("pos") is None else np.asarray(tl["pos"], float)
            if p is None:
                self._last.pop(h, None); continue
            q = self._last.get(h)
            if q is not None:
                d = float(np.linalg.norm(p - q))
                if d < self._min_step:
                    continue               # temblor del seguimiento: no se suma ni se mueve la referencia
                if d <= self._max_step:
                    self.path[h] += d
            self._last[h] = p

    def update(self, now, tools):
        tools = {h: tl for h, tl in (tools or {}).items() if tl and tl.get("pos") is not None}
        self.tools = tools
        self._tick_cierre(now, tools)
        if self.t0 is None:
            if not tools:
                return
            self.t0 = now
        self.t = now
        if self.t_fin is not None:
            return
        self._track_path(tools)
        self._update(now, tools)
        if self.completed():
            self.t_fin = now; self.version += 1
            self._say(f"¡Completado en {self.elapsed():.1f} s!", now)

    def _update(self, now, tools):
        raise NotImplementedError

    # -- 1.3.58: cierre CONTINUO de la mordaza (0 abierta .. 1 cerrada) y fisica de los objetos blandos
    def _tick_cierre(self, now, tools):
        """Cierre mostrado por mano. Objetivo: tools[h]['cierre'] (app3d: apertura medida entre los umbrales calibrados) o, sin
        el (raton, guion, grabaciones antiguas), 1/0 segun CERRADA/ABIERTA; coherente con el estado (CERRADA >= 0,65; ABIERTA
        <= 0,65). Se limita a recorrer 0->1 en rampa_cierre_s (0,15 s): el clip, la tijera y la pelota se ven CERRARSE."""
        dt = 0.0 if self._t_cierre is None else min(0.1, max(0.0, now - self._t_cierre))
        self._t_cierre = now
        ramp = max(1e-3, float(self.p.get("rampa_cierre_s", 0.15)))
        self._cierre_obj = {}
        for h in list(self._cierre):
            if h not in tools:
                self._cierre.pop(h)
        for h, tl in tools.items():
            jaw = tl.get("jaw"); c = tl.get("cierre")
            if c is None:
                tgt = 1.0 if jaw == CLOSED else (0.0 if jaw == OPEN else self._cierre.get(h, 0.0))
            else:
                tgt = float(np.clip(c, 0.0, 1.0))
                if jaw == CLOSED:
                    tgt = max(tgt, 0.65)
                elif jaw == OPEN:
                    tgt = min(tgt, 0.65)
            self._cierre_obj[h] = tgt
            cur = self._cierre.get(h)
            if cur is None:
                self._cierre[h] = tgt
            else:
                stp = dt / ramp
                self._cierre[h] = cur + float(np.clip(tgt - cur, -stp, stp))

    def cierre(self, h):
        return float(self._cierre.get(h, 0.0))

    def cierre_medido(self, h):
        """Objetivo SIN rampa (lo que mide el seguimiento este frame): para decidir 'abierta de verdad' sin el retraso visual."""
        return float((getattr(self, "_cierre_obj", None) or {}).get(h, self.cierre(h)))

    def fisica(self, now):
        """1.3.58: avanza los cuerpos blandos (DrillTissue.step la llama DESPUES de la logica y la mide aparte). Pasos fijos de
        DT = 1/60 s (constante protegida): 1 por llamada, 2-3 si el frame real tardo mas (camara a 30 fps), nunca mas de 3."""
        n = 1 if self._t_fis is None else int(np.clip(round((now - self._t_fis) * 60.0), 1, 3))
        if self._t_fis is not None and now <= self._t_fis:
            n = 1
        self._t_fis = now
        return self._fisica(now, self.tools or {}, n)

    def _fisica(self, now, tools, n):
        return False

    # -- resultado
    def elapsed(self):
        if self.t0 is None:
            return 0.0
        return max(0.0, (self.t_fin if self.t_fin is not None else self.t) - self.t0)

    def total(self):
        return 1

    def done(self):
        return 0

    def completed(self):
        return self.done() >= self.total()

    def instruction(self):
        return ""

    def score(self):
        sc = cfg()["puntuacion"]
        return fls_score(self.elapsed(), self.errors, self.p.get("t_corte_s", 120), self.p.get("penal_error_s", 5),
                         self.t_fin is not None, self.done() / max(1, self.total()), sc.get("max_incompleto", 40))

    def stars(self):
        return stars_for(self.score(), self.t_fin is not None, self.errors)

    def report(self):
        tot = self.path["izquierda"] + self.path["derecha"]
        return {"drill": self.id, "titulo": meta(self.id).get("title", self.id), "dificultad": self.tier,
                "completado": self.t_fin is not None, "tiempo_s": round(self.elapsed(), 1),
                "t_corte_s": self.p.get("t_corte_s"), "errores": int(self.errors), "errores_detalle": dict(self.err_kind),
                "objetivos": int(self.done()), "objetivos_total": int(self.total()),
                "recorrido_mm": {"izquierda": round(1000 * self.path["izquierda"], 1),
                                 "derecha": round(1000 * self.path["derecha"], 1), "total": round(1000 * tot, 1)},
                "precision_mm": None if not self.prec else round(1000 * float(np.mean(self.prec)), 1),
                "puntuacion": self.score(), "estrellas": self.stars(), "parametros": dict(self.p), "nota": NOTA}

    # -- HUD
    def progress_label(self):
        return f"Objetivos {self.done()}/{self.total()}"

    def hud_lines(self, extra=None):
        n, tot = self.done(), max(1, self.total())
        pct = 100.0 * n / tot
        t_cut = float(self.p.get("t_corte_s", 120)); el = self.elapsed()
        tpct = 100.0 * max(0.0, 1.0 - el / t_cut)
        lines = []
        if self.t_fin is not None:
            s = self.stars()
            lines.append(f"Fase: COMPLETADO en {el:.1f} s · {'★' * s}{'☆' * (3 - s)} · puntuación {self.score()}/100 · q = resumen · r = repetir")
        elif self.t0 is None:
            lines.append("Fase: muestra una pinza a la cámara para empezar (el reloj arranca al verla)")
        else:
            lines.append("Fase: " + self.instruction())
        lines.append(("bars", "", [(self.progress_label(), pct, bar_state(pct, 100)),
                                   (f"Tiempo {el:.0f}/{t_cut:.0f} s", tpct, bar_state(tpct, 40)),
                                   (f"Errores {self.errors}", 100.0 if self.errors == 0 else max(0.0, 100.0 - 25 * self.errors),
                                    "ok" if self.errors == 0 else ("mid" if self.errors <= 2 else "low"))]))
        if extra:
            lines += list(extra)
        return lines

    def banner(self, now):
        return self.msg if (self.msg and now <= self.msg_until) else None

    def draw_key(self):
        """Clave de la capa GL: cambia solo si cambia algo visible (estado o pinzas a ±1 mm)."""
        q = tuple((h, tuple(int(round(v * 1000)) for v in tl["pos"]), tl.get("jaw")) for h, tl in sorted(self.tools.items()))
        return (self.id, self.version, self._dyn_key(), q if self._needs_tools() else None)

    def _needs_tools(self):
        return False

    def _dyn_key(self):
        return None

    # -- dibujo (proj: (N,3) mundo -> ((N,2) píxeles de pantalla, (N,) píxeles por metro))
    @staticmethod
    def _c(col, rgba):
        return (col[2], col[1], col[0], 255) if rgba else col

    def _disk(self, img, proj, xy, r, col, rgba, fill=True, thick=2, dz=0.0, n=28):
        import cv2
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        P = np.stack([xy[0] + r * np.cos(a), xy[1] + r * np.sin(a), np.full(n, self.z0 + dz)], 1)
        px, _ = proj(P)
        if px is None:
            return
        pts = np.round(px).astype(np.int32).reshape(-1, 1, 2)
        if fill:
            cv2.fillPoly(img, [pts], self._c(col, rgba), cv2.LINE_AA)
        else:
            cv2.polylines(img, [pts], True, self._c(col, rgba), thick, cv2.LINE_AA)

    def _label(self, img, proj, xy, text, col, rgba, dz=0.0, scale=0.5):
        import cv2
        px, _ = proj(self.p3(xy, dz)[None])
        if px is None:
            return
        x, y = int(px[0, 0]), int(px[0, 1])
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.putText(img, text, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, self._c(col, rgba), 1, cv2.LINE_AA)

    def _ficha(self, img, proj, xy, r, rgba, dz=0.0, sel=False):
        """Ficha (anillo/cilindro bajo) con sombra en la superficie si va levantada."""
        if dz > 0.002:
            self._disk(img, proj, xy, r * 0.9, COL["sombra"], rgba)
        self._disk(img, proj, xy, r, COL["ficha_borde"], rgba, dz=dz)
        self._disk(img, proj, xy, r * 0.78, COL["ficha"], rgba, dz=dz + 0.0005)
        self._disk(img, proj, xy, r * 0.3, COL["ficha_borde"], rgba, dz=dz + 0.0006)
        if sel:
            self._disk(img, proj, xy, r * 1.25, COL["diana"], rgba, fill=False, dz=dz)

    def draw(self, img, proj, rgba=False):
        pass


class Posicion(Drill):
    """Puntería/coordinación ojo-mano: tocar objetivos en orden; desde residente, cada objetivo pide una mano
    concreta (bimanual alterno) y hay distractores rojos. Error = tocar un distractor o el objetivo con la mano
    equivocada. Toque = punta dentro del radio y cerca de la superficie, mantenido 'permanencia_s'."""

    def _setup(self):
        p = self.p; rng = random.Random(_seed(self.id, self.tier))
        n, nd = int(p.get("objetivos", 6)), int(p.get("distractores", 0))
        self.r = float(p.get("radio_mm", 7)) / 1000.0
        pts = []
        tries = 0
        while len(pts) < n + nd and tries < 5000:
            tries += 1
            c = self.xy(rng.uniform(0.1, 0.9), rng.uniform(0.12, 0.88))
            if all(np.hypot(*(c - q)) > max(2.6 * self.r, 2 * self.r + 0.006) for q in pts):
                pts.append(c)
        self.targets = pts[:n]; self.distract = pts[n:]
        alt = bool(p.get("alterna_manos", False))
        self.hand_req = [HANDS[i % 2] if alt else None for i in range(len(self.targets))]
        self.i = 0; self._hold = {}; self._in_bad = set()

    def total(self):
        return len(self.targets)

    def done(self):
        return self.i

    def instruction(self):
        h = self.hand_req[self.i] if self.i < len(self.hand_req) else None
        return f"toca el objetivo {self.i + 1}/{self.total()}" + (f" con la pinza {HAND_TXT[h]}" if h else " con cualquier pinza") \
            + (" · evita los rojos" if self.distract else "")

    def _update(self, now, tools):
        hold = float(self.p.get("permanencia_s", 0.3))
        tgt = self.targets[self.i] if self.i < len(self.targets) else None
        for h, tl in tools.items():
            pos = tl["pos"]
            for j, q in enumerate(self.distract):            # distractor: 1 error por entrada
                k = (h, "d", j)
                if self.near(pos, q, self.r):
                    if k not in self._in_bad:
                        self._in_bad.add(k); self._error("distractor", now, "Error: tocaste un objetivo rojo")
                else:
                    self._in_bad.discard(k)
            if tgt is None:
                continue
            k = (h, "t", self.i)
            if self.near(pos, tgt, self.r):
                req = self.hand_req[self.i]
                if req and h != req:
                    if k not in self._in_bad:
                        self._in_bad.add(k); self._error("mano_equivocada", now, f"Error: este objetivo es con la pinza {req.upper()}")
                    continue
                t_in = self._hold.setdefault(h, now)
                if now - t_in >= hold:
                    self.prec.append(self.dist_xy(pos, tgt))
                    self.i += 1; self._hold.clear(); self.version += 1
                    if self.i < self.total():
                        self._say(f"¡Bien! {self.i}/{self.total()}", now)
                    tgt = self.targets[self.i] if self.i < len(self.targets) else None
            else:
                self._hold.pop(h, None); self._in_bad.discard(k)

    def _dyn_key(self):
        return tuple(sorted(self._hold))

    def draw(self, img, proj, rgba=False):
        for q in self.distract:
            self._disk(img, proj, q, self.r, COL["error"], rgba)
            self._label(img, proj, q, "x", (255, 255, 255), rgba)
        for j, q in enumerate(self.targets):
            if j < self.i:
                self._disk(img, proj, q, self.r * 0.6, COL["ok"], rgba)
            elif j == self.i:
                col = COL.get(self.hand_req[j] or "neutro") if self.hand_req[j] else COL["diana"]
                self._disk(img, proj, q, self.r * 1.35, col, rgba, fill=False, thick=2)
                self._disk(img, proj, q, self.r, col, rgba)
                if self._hold:
                    self._disk(img, proj, q, self.r * 0.55, (255, 255, 255), rgba)
                self._label(img, proj, q, str(j + 1), (20, 20, 20), rgba)
            else:
                self._disk(img, proj, q, self.r, COL["neutro"], rgba, fill=False, thick=1)
                self._label(img, proj, q, str(j + 1), COL["neutro"], rgba, scale=0.4)


def _grid(n, rng, u0, u1, v0=0.15, v1=0.85):
    """Posiciones (u, v) en 1 columna (n <= 3) o 2 columnas: sin solaparse en el campo de 100 x 70 mm."""
    cols = 1 if n <= 3 else 2; rows = -(-n // cols)
    us = [(u0 + u1) / 2] if cols == 1 else [u0, u1]
    out = []
    for i in range(n):
        c, r = i % cols, i // cols
        out.append((us[c] + 0.01 * rng.uniform(-1, 1), v0 + (v1 - v0) * (r + 0.5) / rows))
    return out


class _Carry(Drill):
    grab_from_other = True
    usa_eje_pinza = True               # 1.3.58: app3d anade tools[h]['axis'] -> direccion en que las mordazas aplastan la pelota
    """Base de agarre: CERRAR la mordaza (ABIERTA -> CERRADA) cerca de una ficha la toma; ABRIR la suelta.
    1.3.58: la ficha se dibuja como una PELOTA BLANDA (blandos_drill.BolaBlanda; drills.<id>.comun.bola: false = ficha plana
    de la 1.3.57). La pelota es solo respuesta visual/fisica: agarre, pase, caidas y dianas siguen la MISMA logica (banco)."""

    def _setup_carry(self, starts, goals):
        self.rg = float(self.p.get("radio_agarre_mm", 8)) / 1000.0
        self.rd = float(self.p.get("radio_diana_mm", 12)) / 1000.0
        self.rf = float(self.p.get("radio_ficha_mm", 4.5)) / 1000.0
        self.obj = [{"xy": s.copy(), "home": s.copy(), "state": "libre", "by": None, "hands": set(), "goal": None, "dz": 0.0}
                    for s in starts]
        self.goals = goals; self.goal_used = [False] * len(goals)
        self._prev_jaw = {}
        # 1.3.56: soltar exige ABIERTA sostenida soltar_s (un parpadeo ABIERTA de 1-5 frames del seguimiento ya no tira la ficha;
        # caso real 13 dic 2026, transferencia: ABIERTA de 0,08 s en plena toma -> "caida")
        self.soltar_s = float(self.p.get("soltar_s", 0.12)); self._open_since = {}
        p = self.p
        self.bola_on = _truthy(p.get("bola", True))
        self.r_bola = float(np.clip(_f(p.get("bola_radio_mm"), 5.0), 2.0, 12.0)) / 1000.0
        self.bola_alt = float(np.clip(_f(p.get("bola_altura_max_mm"), 20.0), 0.0, 60.0)) / 1000.0
        self.bolas = []
        if self.bola_on:
            from .blandos_drill import BolaBlanda
            self.bolas = [BolaBlanda(o["xy"], self.z0, self.r_bola, rigidez=_f(p.get("bola_rigidez"), 0.22),
                                     amortiguacion=_f(p.get("bola_amortiguacion"), 0.05), compresion=_f(p.get("bola_compresion"), 0.4))
                          for o in self.obj]

    def _needs_tools(self):
        return any(o["state"] == "llevada" for o in self.obj)

    def _dyn_key(self):
        st = tuple(o["state"] for o in self.obj)
        return st if not self.bolas else (st, tuple(b.key() for b in self.bolas))

    def _fisica(self, now, tools, n):
        """1.3.58: pelota llevada = centro en el RAYO de la punta (se proyecta sobre la pinza real) a la altura estimada
        (limitada a bola_altura_max_mm), aplastada entre las mordazas segun el cierre; libre = cae y se apoya en su xy."""
        if not self.bolas:
            return False
        from .blandos_drill import eje_cierre, punto_rayo
        moved = False
        for o, b in zip(self.obj, self.bolas):
            held = None
            if o["state"] == "llevada" and o["by"] in tools:
                tl = tools[o["by"]]
                hz = float(np.clip(float(tl["pos"][2]) - self.z0, 0.0, self.bola_alt))
                c = punto_rayo(tl, self.z0 + self.r_bola + hz)
                held = (c, eje_cierre(tl), self.cierre(o["by"]))
            elif float(np.hypot(*(b.centro()[:2] - o["xy"]))) > 0.02:
                b.reset(o["xy"], drop=0.006)                     # vuelve a su sitio (error) o recolocada: cae desde 6 mm
            moved |= b.step(o["xy"], held, n)
        return moved

    def tools_rayo(self):
        return any(tl.get("rayo") is not None for tl in (self.tools or {}).values())

    def held_by(self, h):
        return next((o for o in self.obj if o["state"] == "llevada" and o["by"] == h), None)

    def _try_grab(self, h, pos, now):
        best, bd = None, None
        for o in self.obj:
            if o["state"] == "en_diana":
                continue
            if o["state"] == "llevada" and o["by"] == h:
                continue
            if o["state"] in ("llevada", "cayendo") and not self.grab_from_other:
                continue                       # 1.3.56: Transferencia decide el pase (cercania en la imagen, un sentido)
            d = self.dist_xy(pos, o["xy"])
            ztol = float(self.p.get("z_tol_mm", 12)) / 1000.0 + o["dz"]
            if d <= self.rg and (pos[2] - self.z0) <= ztol and (bd is None or d < bd):
                best, bd = o, d
        if best is None:
            return None
        if best["state"] == "llevada":            # se la quita a la otra pinza = transferencia
            self._on_transfer(best, best["by"], h, now)
        best["state"] = "llevada"; best["by"] = h; best["hands"].add(h); self.version += 1
        return best

    def _on_transfer(self, o, src, dst, now):
        pass

    def _goal_at(self, xy):
        for j, g in enumerate(self.goals):
            if not self.goal_used[j] and self.dist_xy(np.r_[xy, 0.0], g) <= self.rd:
                return j
        return None

    def _drop(self, o, now):
        raise NotImplementedError

    def _update(self, now, tools):
        for h, tl in tools.items():
            pos, jaw = tl["pos"], tl.get("jaw")
            prev = self._prev_jaw.get(h)
            o = self.held_by(h)
            if jaw == OPEN:
                self._open_since.setdefault(h, now)
            else:
                self._open_since.pop(h, None)
            if o is not None:
                if jaw == OPEN and now - self._open_since.get(h, now) >= self.soltar_s - 1e-9:   # soltar (ABIERTA sostenida)
                    o["state"] = "libre"; o["by"] = None; o["dz"] = 0.0; o["_last_by"] = h; self.version += 1
                    self._drop(o, now)
                elif jaw != OPEN:
                    o["xy"] = np.array([pos[0], pos[1]]); o["dz"] = max(0.0, float(pos[2] - self.z0))
            elif jaw == CLOSED and prev == OPEN:     # cierre nuevo: intenta tomar
                self._try_grab(h, pos, now)
            if jaw is not None:
                self._prev_jaw[h] = jaw
        for h in [h for h in HANDS if h not in tools]:   # pinza perdida con ficha: se cae (error)
            o = self.held_by(h)
            if o is not None:
                o["state"] = "libre"; o["by"] = None; o["dz"] = 0.0; self.version += 1
                self._prev_jaw.pop(h, None); self._open_since.pop(h, None)
                self._drop(o, now, lost=True)

    def done(self):
        return sum(o["state"] == "en_diana" for o in self.obj)

    def total(self):
        return len(self.obj)

    def draw(self, img, proj, rgba=False):
        for j, g in enumerate(self.goals):
            self._disk(img, proj, g, self.rd, COL["ok"] if self.goal_used[j] else COL["diana"], rgba, fill=False, thick=2)
        if self.bolas:                                       # 1.3.58: pelotas blandas (lejanas primero, la llevada encima)
            order = sorted(range(len(self.obj)), key=lambda i: (self.obj[i]["state"] == "llevada", self.bolas[i].centro()[2]))
            for i in order:
                o = self.obj[i]
                self.bolas[i].draw(img, proj, rgba, COL["ficha"], COL["ficha_borde"],
                                   sel=COL["diana"] if o["state"] == "llevada" else (COL["ok"] if o["state"] == "en_diana" else None))
            return
        for o in self.obj:
            if o["state"] != "llevada":
                self._ficha(img, proj, o["xy"], self.rf, rgba)
        for o in self.obj:
            if o["state"] == "llevada":
                # 1.3.56: XY ya es donde el rayo de la punta toca la almohadilla (app3d, xy_superficie_drills): dibujada a altura 0
                # queda bajo la punta en la imagen. Con la altura estimada (dz) se proyectaba lejos (13 dic: sobre un ArUco).
                self._ficha(img, proj, o["xy"], self.rf, rgba, dz=0.0 if self.tools_rayo() else o["dz"], sel=True)


class Agarre(_Carry):
    """Agarre y colocación (una mano): llevar cada ficha a una diana libre. Error = soltarla fuera de una diana
    (vuelve a su sitio) o perder la pinza de vista con la ficha."""

    def _setup(self):
        rng = random.Random(_seed(self.id, self.tier)); n = int(self.p.get("fichas", 3))
        starts = [self.xy(u, v) for u, v in _grid(n, rng, 0.14, 0.32)]
        goals = [self.xy(u, v) for u, v in _grid(n, rng, 0.68, 0.88)]
        self._setup_carry(starts, goals)

    def instruction(self):
        if any(o["state"] == "llevada" for o in self.obj):
            return "lleva la ficha a una diana amarilla y ABRE la pinza encima"
        return f"cierra la pinza sobre una ficha naranja (ABIERTA -> CERRADA) · {self.done()}/{self.total()} colocadas"

    def _drop(self, o, now, lost=False):
        j = self._goal_at(o["xy"])
        if j is not None and not lost:
            self.prec.append(self.dist_xy(np.r_[o["xy"], 0.0], self.goals[j]))
            self.goal_used[j] = True; o["state"] = "en_diana"; o["xy"] = self.goals[j].copy()
            if self.done() < self.total():
                self._say(f"¡Colocada! {self.done()}/{self.total()}", now)
        else:
            o["xy"] = o["home"].copy()
            self._error("caida", now, "Error: ficha " + ("perdida de vista" if lost else "soltada fuera de la diana") + " (vuelve a su sitio)")


class Transferencia(_Carry):
    """Transferencia bimanual (adaptación del peg transfer FLS): tomar la ficha con la IZQUIERDA en la zona cian,
    pasarla a la DERECHA en el aire (la derecha la cierra) y dejarla en una diana de la zona verde.
    Errores: caída fuera de diana, dejarla sin transferir (vuelve) o tomarla con la mano equivocada."""

    def _setup(self):
        rng = random.Random(_seed(self.id, self.tier)); n = int(self.p.get("fichas", 3))
        starts = [self.xy(u, v) for u, v in _grid(n, rng, 0.12, 0.3)]
        goals = [self.xy(u, v) for u, v in _grid(n, rng, 0.68, 0.88)]
        self._setup_carry(starts, goals)
        self.transfers = 0
        self.grab_from_other = False

    def instruction(self):
        o = next((o for o in self.obj if o["state"] == "llevada"), None)
        if o is None:
            return f"toma una ficha con la pinza {HAND_TXT['izquierda']} · {self.done()}/{self.total()} colocadas"
        if o["by"] == "izquierda":
            return f"pásala a la pinza {HAND_TXT['derecha']}: ciérrala sobre la ficha y después abre la izquierda"
        return "déjala en una diana de la zona verde (abre la pinza derecha encima)"

    def _handoff_dist(self, h, pos, o):
        """1.3.56: distancia de la punta receptora h a la ficha que lleva la otra pinza. Con el rayo de camara de las dos
        puntas (app3d: tools[h]['rayo'] = (origen, direccion, punto)) = distancia del punto de la otra punta al RAYO de h
        (cercania en la IMAGEN): no depende de la profundidad monocular, que en el aire fallaba decenas de mm (13 dic 2026:
        dz de la derecha +14..+66 mm sobre la ficha, 8 de 8 intentos de pase rechazados). Sin rayo: distancia en el plano."""
        tl = (self.tools or {}).get(h) or {}
        if o["state"] == "cayendo":             # recien soltada: el punto de la punta que la llevaba
            pt = o.get("src_pt")
        else:
            src = (self.tools or {}).get(o["by"]) or {}
            pt = None if src.get("rayo") is None else src["rayo"][2]
        if tl.get("rayo") is not None and pt is not None:
            ro, rd, _ = tl["rayo"]; q = np.asarray(pt, float) - np.asarray(ro, float); rd = np.asarray(rd, float)
            return float(np.linalg.norm(q - (q @ rd) * rd)), True
        return self.dist_xy(pos, o["xy"]), False

    def _try_grab(self, h, pos, now):
        rt = float(self.p.get("radio_transferencia_mm", 25)) / 1000.0
        best, bd = None, None
        for o_ in self.obj:                     # pase en el aire: la otra pinza la lleva (o la acaba de soltar: 'cayendo')
            if h in o_["hands"]:                # pase en un solo sentido (sin rebote a la pinza que la entrego)
                continue
            if (o_["state"] == "llevada" and o_["by"] not in (None, h)) or (o_["state"] == "cayendo" and o_.get("src") != h):
                d_, _ = self._handoff_dist(h, pos, o_)
                if d_ <= rt and (bd is None or d_ < bd):
                    best, bd = o_, d_
        if best is not None:
            self._on_transfer(best, best["by"] or best.get("src"), h, now)
            best["state"] = "llevada"; best["by"] = h; best["hands"].add(h); self.version += 1
            return best
        o = super()._try_grab(h, pos, now)
        if o is not None and h == "derecha" and o["hands"] == {"derecha"}:
            o["state"] = "libre"; o["by"] = None; o["hands"] = set(); self.version += 1
            self._error("mano_equivocada", now, "Error: tómala primero con la IZQUIERDA y pásala a la derecha")
            return None
        return o

    def _on_transfer(self, o, src, dst, now):
        self.transfers += 1
        self._say("¡Transferencia!", now)
        o["state"] = "libre"            # la otra pinza ya no la lleva (aunque siga cerrada)

    def _drop(self, o, now, lost=False):
        j = self._goal_at(o["xy"]); src = o.pop("_last_by", None)
        g_s = float(self.p.get("gracia_pase_s", 0.35))
        if j is None and not lost and src is not None and g_s > 0 and len(o["hands"]) == 1:
            # 1.3.56: soltada en el aire con UNA sola pinza: 'cayendo' gracia_pase_s; si la otra pinza la cierra encima en ese
            # tiempo es una transferencia (13 dic 2026: la izquierda abrio 0,13 s ANTES de que la derecha cerrara a 9 mm)
            o["state"] = "cayendo"; o["t_caida"] = now; o["src"] = src
            tl = (self.tools or {}).get(src) or {}
            o["src_pt"] = None if tl.get("rayo") is None else np.asarray(tl["rayo"][2], float).copy()
            return
        self._drop_final(o, now, lost, j)

    def _update(self, now, tools):
        super()._update(now, tools)
        g_s = float(self.p.get("gracia_pase_s", 0.35))
        for o in self.obj:
            if o["state"] == "cayendo" and now - o.get("t_caida", now) >= g_s - 1e-9:
                o["state"] = "libre"; o["by"] = None; self.version += 1
                self._drop_final(o, now, False, self._goal_at(o["xy"]))

    def _drop_final(self, o, now, lost, j):
        if j is not None and not lost and o["hands"] >= {"izquierda", "derecha"}:
            self.prec.append(self.dist_xy(np.r_[o["xy"], 0.0], self.goals[j]))
            self.goal_used[j] = True; o["state"] = "en_diana"; o["xy"] = self.goals[j].copy()
            if self.done() < self.total():
                self._say(f"¡Colocada! {self.done()}/{self.total()}", now)
            return
        o["xy"] = o["home"].copy(); o["hands"] = set()
        if j is not None and not lost:
            self._error("sin_transferencia", now, "Error: sin pasar de una pinza a la otra (vuelve a su sitio)")
        else:
            self._error("caida", now, "Error: ficha " + ("perdida de vista" if lost else "caída fuera de la diana") + " (vuelve a su sitio)")

    def draw(self, img, proj, rgba=False):
        import cv2
        for (u0, u1), col in (((0.04, 0.38), COL["izquierda"]), ((0.6, 0.96), COL["derecha"])):   # zonas de salida y llegada
            P = np.array([self.p3(self.xy(u0, 0.06)), self.p3(self.xy(u1, 0.06)), self.p3(self.xy(u1, 0.94)), self.p3(self.xy(u0, 0.94))])
            px, _ = proj(P)
            if px is not None:
                cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, self._c(col, rgba), 1, cv2.LINE_AA)
        super().draw(img, proj, rgba)


class Clipaje(Drill):
    """Aplicación de clips: cerrar la pinza (aplicador) sobre el vaso dentro de cada zona amarilla y mantenerla
    cerrada 'cierre_s'. Clip fuera de zona o sobre una zona ya clipada = error. Hay que abrir antes del siguiente.
    APROXIMADO: el clip se coloca donde está la punta (no hay detección del ángulo del aplicador).
    1.3.58 (vaso_blando, por defecto): el vaso es una varilla XPBD (blandos_drill.VasoBlando) empotrada en los extremos:
      * la pinza que NO aplica (mano_clip: derecha por defecto; papeles fijos, una pinza sola no cambia de papel) lo SUJETA al
        cerrarse sobre él y lo levanta/tracciona; cualquier punta CERRADA lo empuja; abierta lo rodea sin moverlo;
      * el aplicador abierto junto al vaso muestra el clip abierto en la punta; al cerrar, el clip se cierra con el cierre
        de la mordaza, atrapa el vaso (lo arrastra) y lo pellizca; queda PUESTO tras cierre_s y solo donde están las
        mordazas (punto del vaso deformado bajo la punta); el clip sigue al vaso después."""
    usa_eje_pinza = True
    tension_a_metricas = True          # vaso estirado de más -> métricas uniformes (tension_excesiva)

    def _setup(self):
        p = self.p
        self.a = self.xy(0.12, 0.5); self.b = self.xy(0.88, 0.5)
        self.r_v = float(p.get("radio_vaso_mm", 2.5)) / 1000.0
        self.tol = float(p.get("tolerancia_vaso_mm", 4)) / 1000.0
        self.zw = float(p.get("ancho_zona_mm", 10)) / 1000.0
        self.zones = [float(s) for s in p.get("zonas", [0.3, 0.7])]   # fracción a lo largo del vaso
        self.zone_ok = [False] * len(self.zones)
        self.clips = []                     # (s, ok)
        self._closed_at = {}; self._armed = {}
        self.mano_clip = str(p.get("mano_clip", "derecha")).strip().lower()
        self.clip_largo = float(np.clip(_f(p.get("clip_largo_mm"), 9.0), 4.0, 20.0)) / 1000.0
        self.vaso_alt = float(np.clip(_f(p.get("vaso_altura_max_mm"), 10.0), 0.0, 30.0)) / 1000.0
        self.est_max = float(np.clip(_f(p.get("vaso_estiramiento_max"), 1.35), 1.05, 3.0))
        self.vaso = None
        if _truthy(p.get("vaso_blando", True)):
            from .blandos_drill import VasoBlando
            self.vaso = VasoBlando(self.a, self.b, self.z0, self.r_v, n=int(np.clip(_f(p.get("vaso_nodos"), 30), 16, 60)),
                                   flexion=_f(p.get("vaso_flexion"), 2e-4), retorno=_f(p.get("vaso_retorno"), 0.05))
        self._seen = set(); self._jaw_prev = {}
        self._forma = {}                    # mano aplicadora -> nodo del vaso entre sus mordazas (clip abierto / cerrándose)
        self._agarre = {}                   # mano que sujeta el vaso -> {"k": nodo, "z": altura suavizada}
        self.tension_excesiva = False; self._t_tension = -1e9; self.estiramiento = 1.0

    def total(self):
        return len(self.zones)

    def done(self):
        return sum(self.zone_ok)

    def aplicador(self, h):
        """Mano que aplica clips: mano_clip (derecha por defecto, como el rol 'maryland' de la mano dominante; 'cualquiera' =
        las dos aplican y ninguna sujeta el vaso, como en la 1.3.57). Fija: una pinza sola nunca cambia de papel (si la
        izquierda aparece antes que la derecha no pone clips al intentar sujetar el vaso)."""
        m = self.mano_clip
        if m in ("cualquiera", "ambas", "any"):
            return True
        return h == (m if m in HANDS else "derecha")

    def instruction(self):
        if any(self._closed_at.values()):
            return "mantén el aplicador CERRADO: el clip se está cerrando sobre el vaso…"
        if self._agarre:
            return "vaso sujeto: traccióna con suavidad y aplica el clip en la zona amarilla con el aplicador"
        txt = f"cierra la pinza sobre el vaso dentro de una zona amarilla · {self.done()}/{self.total()} clips · abre entre clips"
        if self.vaso is not None and self.mano_clip in HANDS:
            otra = "izquierda" if self.mano_clip == "derecha" else "derecha"
            txt = f"clips con la pinza {HAND_TXT[self.mano_clip]} (la {HAND_TXT[otra]} sujeta o aparta el vaso) · " + txt
        return txt

    def _proj_s(self, pos):
        ab = self.b - self.a; L = float(np.linalg.norm(ab))
        s = float(np.dot(pos[:2] - self.a, ab) / (L * L))
        d = float(np.linalg.norm(self.a + max(0, min(1, s)) * ab - pos[:2]))
        return s, d, L

    def _locate(self, pos):
        """(s, distancia, longitud, nodo): sobre el vaso DEFORMADO (1.3.58) o sobre la recta a-b (vaso_blando: false)."""
        if self.vaso is None:
            s, d, L = self._proj_s(pos)
            return s, d, L, None
        s, d, k = self.vaso.cercano(pos[:2])
        return s, d, self.vaso.L, k

    def _update(self, now, tools):
        hold = float(self.p.get("cierre_s", 0.4))
        ztol = float(self.p.get("z_tol_mm", 12)) / 1000.0
        self._seen |= set(tools)
        for dct in (self._forma, self._agarre):
            for h in [h for h in dct if h not in tools]:
                dct.pop(h)
        for h, tl in tools.items():
            pos, jaw = tl["pos"], tl.get("jaw")
            prev = self._jaw_prev.get(h)
            if jaw is not None:
                self._jaw_prev[h] = jaw
            s, d, L, k = self._locate(pos)
            low = (pos[2] - self.z0) <= ztol
            if not self.aplicador(h):            # 1.3.58: pinza de agarre (sujeta/tracciona el vaso)
                self._forma.pop(h, None); self._closed_at.pop(h, None)
                if self.vaso is not None:
                    if jaw == CLOSED and prev == OPEN and low and d <= self.tol + self.r_v and h not in self._agarre:
                        self._agarre[h] = {"k": k, "z": 0.0}; self.version += 1
                    elif jaw == OPEN and h in self._agarre:
                        self._agarre.pop(h); self.version += 1
                continue
            self._agarre.pop(h, None)
            if jaw == OPEN:
                self._armed[h] = True; self._closed_at.pop(h, None)
                if k is not None and low and d <= 1.6 * self.tol:
                    self._forma[h] = k            # mordazas abiertas a los lados del vaso: el clip abierto se ve en la punta
                else:
                    self._forma.pop(h, None)
                continue
            if jaw != CLOSED or not self._armed.get(h, True):
                if jaw == CLOSED:
                    self._forma.pop(h, None)
                continue
            if not ((self.vaso is not None or 0 <= s <= 1) and d <= self.tol and low):
                self._closed_at.pop(h, None); self._forma.pop(h, None); continue
            kf = self._forma.get(h, k)
            if kf is not None:
                self._forma[h] = kf
            t_in = self._closed_at.setdefault(h, now)
            if now - t_in < hold:
                continue
            self._armed[h] = False; self._closed_at.pop(h, None); self._forma.pop(h, None)
            if kf is not None:                    # el clip queda donde están las mordazas (nodo atrapado, vaso deformado)
                s = float(self.vaso.s[kf])
            zi = next((i for i, z in enumerate(self.zones) if abs(s - z) * L <= self.zw / 2), None)
            if zi is not None and not self.zone_ok[zi]:
                self.zone_ok[zi] = True; self.clips.append((s, True)); self.prec.append(abs(s - self.zones[zi]) * L)
                if self.done() < self.total():
                    self._say(f"¡Clip correcto! {self.done()}/{self.total()}", now)
            else:
                self.clips.append((s, False))
                self._error("clip_fuera_de_zona" if zi is None else "clip_repetido", now,
                            "Error: clip fuera de la zona marcada" if zi is None else "Error: esa zona ya tenía clip")
            self.version += 1

    def _fisica(self, now, tools, n):
        """1.3.58: anclas (agarre / clip cerrándose), empujes (puntas CERRADAS) y pellizco bajo los clips."""
        if self.vaso is None:
            return False
        from .blandos_drill import punto_rayo
        V = self.vaso; ztol = float(self.p.get("z_tol_mm", 12)) / 1000.0
        anclas = {}; empujes = []
        for h, tl in tools.items():
            pos = tl["pos"]; low = (float(pos[2]) - self.z0) <= ztol
            hz = float(np.clip(float(pos[2]) - self.z0, 0.0, self.vaso_alt))
            if h in self._agarre:
                g = self._agarre[h]; g["z"] += 0.35 * (hz - g["z"])        # altura monocular suavizada (ruidosa)
                anclas[h] = (g["k"], punto_rayo(tl, V.zc + g["z"]))
            elif h in self._forma and self.cierre(h) > 0.25 and low:
                anclas[h] = (self._forma[h], punto_rayo(tl, V.zc))
            elif tl.get("jaw") == CLOSED and low:
                empujes.append((punto_rayo(tl, V.zc)[:2], 0.0015))
        pin = np.zeros(V.n)
        ks = np.arange(V.n)
        for s, _ok in self.clips:
            pin = np.maximum(pin, 0.8 * np.clip(1.0 - np.abs(ks - s * (V.n - 1)) / 1.2, 0.0, 1.0))
        for h, k in self._forma.items():
            cz = float(np.clip((self.cierre(h) - 0.3) / 0.7, 0.0, 1.0)) * 0.8
            pin = np.maximum(pin, cz * np.clip(1.0 - np.abs(ks - k) / 1.2, 0.0, 1.0))
        V.pinch = pin
        moved = V.step(anclas, empujes, n)
        st = V.estiramiento()
        st = np.convolve(st, np.ones(3) / 3.0, mode="same") if len(st) > 3 else st
        self.estiramiento = float(np.max(st[1:-1])) if len(st) > 2 else 1.0
        tens = self.estiramiento > self.est_max
        if tens and not self.tension_excesiva and now - self._t_tension >= 2.0:
            self._t_tension = now; self._say("Cuidado: tensión excesiva sobre el vaso", now, True)
        self.tension_excesiva = tens
        return moved

    def _dyn_key(self):
        if self.vaso is None:
            return tuple(sorted(self._closed_at))
        return (tuple(sorted(self._closed_at)), self.vaso.key(),
                tuple((h, k, int(round(self.cierre(h) * 20))) for h, k in sorted(self._forma.items())), tuple(sorted(self._agarre)))

    def _zonas(self, img, proj, rgba):
        import cv2
        ab = self.b - self.a; L = float(np.linalg.norm(ab)); u = ab / L; nrm = np.array([-u[1], u[0]])
        for i, z in enumerate(self.zones):                      # zonas
            c = self.a + z * ab
            P = np.array([self.p3(c - u * self.zw / 2 - nrm * self.r_v * 2.6), self.p3(c + u * self.zw / 2 - nrm * self.r_v * 2.6),
                          self.p3(c + u * self.zw / 2 + nrm * self.r_v * 2.6), self.p3(c - u * self.zw / 2 + nrm * self.r_v * 2.6)])
            px, _ = proj(P)
            if px is not None:
                cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True,
                              self._c(COL["ok"] if self.zone_ok[i] else COL["zona"], rgba), 2, cv2.LINE_AA)
        return ab, nrm

    def draw(self, img, proj, rgba=False):
        if self.vaso is not None:                               # 1.3.58: vaso blando + clips que se cierran con la mordaza
            from .blandos_drill import dibujar_clip
            self._zonas(img, proj, rgba)
            V = self.vaso
            if V.draw(img, proj, rgba, COL["vaso"], COL["vaso_borde"]) is None:
                return
            for s, ok in self.clips:
                c = V.punto(s) + np.array([0.0, 0.0, 0.9 * V.r])
                dibujar_clip(img, proj, rgba, c, V.tangente_s(s), self.clip_largo, 1.0, COL["clip"] if ok else COL["error"])
            for h, k in self._forma.items():
                c = V.cur.x[k] + np.array([0.0, 0.0, 0.9 * V.r])
                dibujar_clip(img, proj, rgba, c, V.tangente(k), self.clip_largo, self.cierre(h), (235, 235, 240))
            return
        import cv2
        ab, nrm = self._zonas(img, proj, rgba)
        n = 24                                                 # vaso (tubo): contorno y relleno
        s = np.linspace(0, 1, n)
        top = np.array([self.p3(self.a + t * ab + nrm * self.r_v, 0.001) for t in s])
        bot = np.array([self.p3(self.a + t * ab - nrm * self.r_v, 0.001) for t in s])
        px1, _ = proj(top); px2, _ = proj(bot)
        if px1 is not None and px2 is not None:
            poly = np.round(np.vstack([px1, px2[::-1]])).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(img, [poly], self._c(COL["vaso"], rgba), cv2.LINE_AA)
            cv2.polylines(img, [poly], True, self._c(COL["vaso_borde"], rgba), 1, cv2.LINE_AA)
        for sc, ok in self.clips:                              # clips
            c = self.a + sc * ab
            P = np.array([self.p3(c - nrm * self.r_v * 1.8, 0.002), self.p3(c + nrm * self.r_v * 1.8, 0.002)])
            px, ppm = proj(P)
            if px is not None:
                th = max(2, int(round(0.0012 * float(np.mean(ppm)))))
                cv2.line(img, tuple(np.round(px[0]).astype(int)), tuple(np.round(px[1]).astype(int)),
                         self._c(COL["clip"] if ok else COL["error"], rgba), th, cv2.LINE_AA)


class Corte(Drill):
    """Corte de forma (adaptación del pattern cutting FLS): recorrer el círculo marcado con la pinza CERRADA
    (tijera) o con energía (pedal/espacio). Cada sector recorrido dentro de la banda cuenta; cortar fuera de la
    banda (desviación) = error. Termina al cubrir 'cobertura_pct' del círculo.
    1.3.58 (modo_mordaza: tijera, por defecto): el círculo está dibujado sobre una GASA blanda (blandos_drill.TelaCorte)
    clavada en las esquinas. La TIJERA (mano_tijera: derecha; con una sola pinza a la vista, esa) solo corta con un
    tijeretazo real: ABRIR (cierre <= 0,35) con las hojas sobre la gasa y CERRAR; la incisión crece con el cierre de la
    mordaza (largo_corte_mm por tijeretazo, centrada donde estaban las hojas) y abre la gasa. Cerrada y arrastrada NO corta.
    La otra pinza sujeta y tensa la gasa al cerrarse sobre ella. modo_mordaza: barrido = comportamiento 1.3.57.
    La energía (espacio/pedal) sigue cortando de forma continua al recorrer la línea."""
    usa_eje_pinza = True
    tension_a_metricas = True

    def _setup(self):
        p = self.p
        self.c = self.xy(0.5, 0.5)
        self.R = float(p.get("radio_mm", 20)) / 1000.0
        self.band = float(p.get("banda_mm", 3)) / 1000.0
        self.ns = int(p.get("sectores", 36))
        self.cut = [False] * self.ns
        self._out = {}; self._last_dev = {}
        self.dev = []                        # puntos de desviación (xy)
        self.modo = str(p.get("modo_mordaza", "tijera")).strip().lower()
        if self.modo not in ("tijera", "barrido"):
            self.modo = "tijera"
        self.mano_tijera = str(p.get("mano_tijera", "derecha")).strip().lower()
        self.largo = float(np.clip(_f(p.get("largo_corte_mm"), 5.0), 1.0, 20.0)) / 1000.0
        self.tela_alt = float(np.clip(_f(p.get("tela_altura_max_mm"), 15.0), 0.0, 40.0)) / 1000.0
        self.tela_est_max = float(np.clip(_f(p.get("tela_estiramiento_max"), 1.3), 1.05, 3.0))
        self.exige_traccion = _truthy(p.get("exige_traccion", False))
        self.tela = None
        if _truthy(p.get("tela", True)):
            from .blandos_drill import TelaCorte
            side = 2 * self.R + 0.02
            self.tela = TelaCorte(self.c, self.R, min(side, 0.86 * self.fx), min(side, 0.92 * self.fy), self.z0, self.ns,
                                  paso=float(np.clip(_f(p.get("tela_paso_mm"), 3.5), 2.0, 8.0)) / 1000.0)
            self.tela.opacidad = float(np.clip(_f(p.get("tela_opacidad"), 0.45), 0.1, 1.0))   # translucida: se ve la pinza real
        self._snip = {}; self.snips = 0; self.inc = {}; self._prev = {}
        self._agarre = {}; self._jaw_prev = {}; self._seen = set(); self._t_hint = -1e9
        self.tension_excesiva = False

    def total(self):
        return 100

    def done(self):
        return int(math.floor(100.0 * sum(self.cut) / self.ns))

    def completed(self):
        return 100.0 * sum(self.cut) / self.ns >= float(self.p.get("cobertura_pct", 95))

    def progress_label(self):
        return f"Cortado {self.done()} %"

    def instruction(self):
        ac = self.p.get("acepta") or ("mordaza", "energia")
        if self.modo == "tijera" and "mordaza" in ac:
            mt = self.mano_tijera if self.mano_tijera in HANDS else None
            how = (f"tijera = pinza {HAND_TXT[mt]}: " if mt else "") + "ÁBRELA con las hojas sobre la línea y CIÉRRALA (cada cierre corta)"
            if "energia" in ac:
                how += " o recórrela con energía (espacio)"
            if self.tela is not None and mt:
                how += " · la otra pinza sujeta y tensa la gasa"
            return f"{how} · {self.done()} % cortado"
        how = ("la pinza CERRADA (o energía: espacio)" if len(ac) > 1 else
               ("la pinza CERRADA" if "mordaza" in ac else "ENERGÍA (espacio/pedal)"))
        return f"recorre el círculo con {how} dentro de la banda · {self.done()} % cortado"

    def es_tijera(self, h):
        roles = {k: (tl or {}).get("role") for k, tl in (self.tools or {}).items()}
        if roles.get(h) == "tijera":
            return True
        if any(r == "tijera" for k, r in roles.items() if k != h):
            return False
        m = self.mano_tijera
        if m in ("cualquiera", "ambas", "any"):
            return True
        return h == (m if m in HANDS else "derecha")

    def _barrido(self, h, pos, now, low):
        """Corte continuo por la banda (energía; o mordaza CERRADA en modo_mordaza: barrido, como la 1.3.57)."""
        if not low:
            self._out.pop(h, None); return
        d = self.dist_xy(pos, self.c)
        off = abs(d - self.R)
        if off <= self.band:
            ang = math.atan2(pos[1] - self.c[1], pos[0] - self.c[0]) % (2 * math.pi)
            k = int(ang / (2 * math.pi) * self.ns) % self.ns
            if not self.cut[k]:
                self.cut[k] = True; self.version += 1; self.prec.append(off)
                if self.tela is not None:
                    self.tela.cortar([k])
            self._out.pop(h, None)
        elif off <= self.band + float(self.p.get("margen_desvio_mm", 8)) / 1000.0:
            if not self._out.get(h) and now - self._last_dev.get(h, -1e9) >= 1.0:   # 1 s de gracia (temblor en el borde)
                self._out[h] = True; self._last_dev[h] = now; self.dev.append(np.array([pos[0], pos[1]]))
                self._error("desviacion", now, "Error: corte fuera de la línea")
        else:
            self._out.pop(h, None)

    def _update(self, now, tools):
        ac = self.p.get("acepta") or ("mordaza", "energia")
        ztol = float(self.p.get("z_tol_mm", 12)) / 1000.0
        self._seen |= set(tools)
        for dct in (self._agarre, self._snip, self.inc, self._prev):
            for h in [h for h in dct if h not in tools]:
                dct.pop(h)
        for h, tl in tools.items():
            pos = tl["pos"]; jaw = tl.get("jaw"); prev = self._jaw_prev.get(h)
            if jaw is not None:
                self._jaw_prev[h] = jaw
            low = (pos[2] - self.z0) <= ztol
            energia = bool(tl.get("cautery")) and "energia" in ac
            if energia or (self.modo == "barrido" and jaw == CLOSED and "mordaza" in ac):
                self._prev.pop(h, None)
                self._barrido(h, pos, now, low)
                continue
            self._out.pop(h, None)
            if self.modo == "barrido" or "mordaza" not in ac:
                continue
            if not self.es_tijera(h):            # 1.3.58: pinza de agarre: sujeta y tensa la gasa
                self._prev.pop(h, None)
                if self.tela is not None:
                    if jaw == CLOSED and prev == OPEN and low and self.tela.dentro(pos[:2]) and h not in self._agarre:
                        k, _ = self.tela.nodo_cercano(pos[:2]); ring = self.tela.anillo(k)
                        if len(ring):
                            self._agarre[h] = {"nodes": ring, "offs": self.tela.x[ring] - self.tela.x[k], "z": 0.0}; self.version += 1
                    elif jaw == OPEN and h in self._agarre:
                        self._agarre.pop(h); self.version += 1
                continue
            self._tijera(h, pos, jaw, now, low)

    def _sectores_en(self, a, half):
        cen = (np.arange(self.ns) + 0.5) * 2 * np.pi / self.ns
        dd = np.abs((cen - a + np.pi) % (2 * np.pi) - np.pi)
        return [int(k) for k in np.nonzero(dd <= half + 1e-9)[0]]

    def _tijera(self, h, pos, jaw, now, low):
        st = self._snip.setdefault(h, {"armed": False, "prog": 0.0, "a": None, "dev": False})
        cz = self.cierre(h)
        d = self.dist_xy(pos, self.c); off = abs(d - self.R)
        ang = math.atan2(pos[1] - self.c[1], pos[0] - self.c[0]) % (2 * math.pi)
        marg = float(self.p.get("margen_desvio_mm", 8)) / 1000.0
        on_mat = low and (self.tela is None or self.tela.dentro(pos[:2]))
        if jaw == OPEN and self.cierre_medido(h) <= 0.35:   # hojas ABIERTAS (medido, sin rampa): arma el siguiente tijeretazo
            if st["prog"] > 0:
                self.inc.pop(h, None)
            st.update(armed=True, prog=0.0, a=None, dev=False)
            if on_mat and off <= self.band + marg:
                k_ = int(round(ang * self.R / 0.0005))
                if self._prev.get(h) != k_:
                    self.version += 1
                self._prev[h] = k_
            elif self._prev.pop(h, None) is not None:
                self.version += 1
            return
        if self._prev.pop(h, None) is not None:
            self.version += 1
        if not st["armed"]:
            if jaw == CLOSED and on_mat and off <= self.band + marg and now - self._t_hint >= 3.0 and not self.completed():
                self._t_hint = now
                self._say("La tijera CERRADA no corta: ábrela sobre la línea y ciérrala", now)
            return
        pr = float(np.clip((cz - 0.3) / 0.65, 0.0, 1.0))
        if st["a"] is None:
            if pr <= 0.0:
                return
            if not on_mat or off > self.band + marg:  # se cerró sin material entre las hojas: tijeretazo en vacío
                st["armed"] = False; return
            if self.exige_traccion and not self._agarre:
                st["armed"] = False
                self._say("Sujeta y tensa la gasa con la otra pinza antes de cortar", now); return
            st["a"] = ang; st["dev"] = off > self.band
            if st["dev"]:
                self.dev.append(np.array([pos[0], pos[1]]))
                if now - self._last_dev.get(h, -1e9) >= 1.0:
                    self._last_dev[h] = now
                    self._error("desviacion", now, "Error: corte fuera de la línea")
        if pr > st["prog"] + 1e-9:
            st["prog"] = pr
            if not st["dev"]:
                new = [k for k in self._sectores_en(st["a"], (self.largo / 2.0) / self.R * pr) if not self.cut[k]]
                for k in new:
                    self.cut[k] = True; self.prec.append(off)
                if new and self.tela is not None:
                    self.tela.cortar(new)
            self.inc[h] = (st["a"], pr, st["dev"])
            self.version += 1
        if jaw == CLOSED and st["prog"] >= 1.0 - 1e-9:
            self.snips += 1; st["armed"] = False; st["prog"] = 0.0; self.inc.pop(h, None); self.version += 1

    def _fisica(self, now, tools, n):
        if self.tela is None:
            return False
        from .blandos_drill import punto_rayo
        anclas = {}
        for h, g in self._agarre.items():
            tl = tools.get(h)
            if not tl:
                continue
            hz = float(np.clip(float(tl["pos"][2]) - self.z0, 0.0, self.tela_alt))
            g["z"] += 0.35 * (hz - g["z"])
            anclas[h] = (g["nodes"], g["offs"], punto_rayo(tl, self.tela.zc + g["z"]))
        moved = self.tela.step(anclas, n)
        self.tension_excesiva = bool(anclas) and float(self.tela.estiramiento_nodos().max()) > self.tela_est_max
        return moved

    def _dyn_key(self):
        if self.tela is None and self.modo == "barrido":
            return None
        return (None if self.tela is None else self.tela.key(),
                tuple(sorted((h, int(round(a * 200)), int(round(p * 20)), dv) for h, (a, p, dv) in self.inc.items())),
                tuple(sorted(self._prev.items())))

    def report(self):
        r = super().report()
        r["modo_mordaza"] = self.modo; r["cortes_tijera"] = int(self.snips)
        return r

    def _arco(self, img, proj, rgba, a0, a1, col, th, rr=None):
        import cv2
        rr = self.R if rr is None else rr
        m = max(2, int(abs(a1 - a0) / (2 * np.pi) * 144) + 2)
        a = np.linspace(a0, a1, m)
        xy = np.stack([self.c[0] + rr * np.cos(a), self.c[1] + rr * np.sin(a)], 1)
        P = self.tela.mapa(xy) if self.tela is not None else np.c_[xy, np.full(m, self.z0)]
        P = P + np.array([0.0, 0.0, 0.0003])
        px, ppm = proj(P)
        if px is None:
            return None
        cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], False, self._c(col, rgba), th, cv2.LINE_AA)
        return ppm

    def draw(self, img, proj, rgba=False):
        if self.tela is not None:                               # 1.3.58: gasa blanda con la línea deformándose con ella
            if not self.tela.draw(img, proj, rgba):
                return
            for rr in (self.R - self.band, self.R + self.band):
                self._arco(img, proj, rgba, 0.0, 2 * np.pi, COL["linea"], 1, rr)
            ppm = self._arco(img, proj, rgba, 0.0, 2 * np.pi, COL["neutro"], 1)
            th = 2 if ppm is None else max(2, int(round(0.0011 * float(np.mean(ppm)))))
            w = 2 * np.pi / self.ns
            for k in range(self.ns):
                if self.cut[k]:
                    self._arco(img, proj, rgba, k * w, (k + 1) * w, (40, 30, 90), th)
            for h, (a, pr, dv) in self.inc.items():           # incisión en curso: crece con el cierre de la tijera
                half = (self.largo / 2.0) / self.R * pr
                self._arco(img, proj, rgba, a - half, a + half, COL["error"] if dv else (0, 120, 255), th + 1)
            for h, kq in self._prev.items():                  # tijera ABIERTA sobre la línea: dónde cortarán las hojas
                a = kq * 0.0005 / self.R; half = (self.largo / 2.0) / self.R
                self._arco(img, proj, rgba, a - half, a + half, (0, 230, 255), 1)
            for q in self.dev[-30:]:
                self._disk(img, proj, q, 0.0012, COL["error"], rgba, dz=0.0006)
            return
        import cv2
        n = 96
        a = np.linspace(0, 2 * np.pi, n + 1)
        for rr in (self.R - self.band, self.R + self.band):
            P = np.stack([self.c[0] + rr * np.cos(a), self.c[1] + rr * np.sin(a), np.full(n + 1, self.z0)], 1)
            px, _ = proj(P)
            if px is not None:
                cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], False, self._c(COL["linea"], rgba), 1, cv2.LINE_AA)
        P = np.stack([self.c[0] + self.R * np.cos(a), self.c[1] + self.R * np.sin(a), np.full(n + 1, self.z0)], 1)
        px, ppm = proj(P)
        if px is not None:
            th = max(2, int(round(0.0015 * float(np.mean(ppm)))))
            for k in range(self.ns):
                i0 = int(k * n / self.ns); i1 = int((k + 1) * n / self.ns)
                seg = np.round(px[i0:i1 + 1]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [seg], False, self._c(COL["cortado"] if self.cut[k] else COL["neutro"], rgba),
                              th if self.cut[k] else 1, cv2.LINE_AA)
        for q in self.dev[-30:]:
            self._disk(img, proj, q, 0.0012, COL["error"], rgba)


_CLASSES = {"drill_posicion": Posicion, "drill_agarre": Agarre, "drill_transferencia": Transferencia,
            "drill_clipaje": Clipaje, "drill_corte": Corte}


def _classes():
    """1.3.51: drills nuevos (drills_v1351: energia y esponja movil) registrados sin import circular.
    1.3.52: + drills_v1352 (nudo virtual y sutura continua con aguja curva e hilo virtual).
    1.3.53: + drills_v1353 (Needle Targeting y Ring Tower Transfer).
    1.3.59: + drills_v1359 (Recorrer intestino y Insercion de cateter)."""
    from .drills_v1351 import CLASSES
    from .drills_v1352 import CLASSES as CLASSES_1352
    from .drills_v1353 import CLASSES as CLASSES_1353
    from .drills_v1359 import CLASSES as CLASSES_1359
    return {**_CLASSES, **CLASSES, **CLASSES_1352, **CLASSES_1353, **CLASSES_1359}


def make_drill(drill_id, tier, field, z0):
    cl = _classes()
    if drill_id not in cl:
        raise ValueError(f"drill desconocido: {drill_id}")
    return cl[drill_id](drill_id, tier, field, z0)


# ------------------------------------------------------------------------------------------------ CSV
def csv_path(sessions_dir):
    return os.path.join(sessions_dir or "sessions", CSV_NAME)


def _read(path):
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter=";"))
    except (OSError, UnicodeDecodeError, csv.Error):
        return []


def read_csv(path):
    """Filas de entrenamiento.csv como dicts (ausente o ilegible -> []). 1.3.47: al final van las filas de
    desbloqueo del instructor (entrenamiento_desbloqueos.csv, marcadas con _grant) para que todas las funciones de
    progresión las vean; _rows() las salta, así que no cuentan como sesiones."""
    rows = _read(path)
    if path:
        for g in _read(grants_path(os.path.dirname(path))):
            rows.append({**g, "_grant": "1"})
    return rows


GRANTS_NAME = "entrenamiento_desbloqueos.csv"
GRANT_COLUMNS = ["fecha", "alumno", "accion", "nota"]


def grants_path(sessions_dir):
    return os.path.join(sessions_dir or "sessions", GRANTS_NAME)


def set_libre(sessions_dir, alumno, libre=True, nota="instructor (Mi progreso > Instructor)"):
    """El instructor deja a un alumno «libre» (todos los drills abiertos y dificultad forzada sin tope) o le quita
    el permiso. Se guarda como una fila nueva (historial, gana la última). Respeta progresion.instructor_desbloqueo.
    Devuelve (ok, mensaje)."""
    name = clean_alumno(alumno or "")
    if not name:
        return False, "Elige un alumno con nombre"
    if not cfg()["progresion"].get("instructor_desbloqueo", True):
        return False, "El desbloqueo por instructor está desactivado (config.yaml: entrenamiento.progresion.instructor_desbloqueo)"
    from endotrainer.core.storage import private_dir, private_open
    from .scoring import _fmt
    p = grants_path(sessions_dir)
    private_dir(os.path.dirname(p) or ".")
    new = not os.path.exists(p)
    with private_open(p, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(GRANT_COLUMNS)
        w.writerow([_fmt(v) for v in (datetime.now().strftime("%Y-%m-%d %H:%M"), name, "libre" if libre else "revocar", nota)])
    return True, f"{name}: " + ("LIBRE (drills y dificultad sin bloqueo)" if libre else "vuelve al bloqueo normal")


def is_libre(history, alumno):
    """¿Alumno libre? Por config.yaml (progresion.libres) o por el último desbloqueo/revocación del instructor.
    Sin bloqueo obligatorio todos son libres de hecho (ver gate)."""
    name = clean_alumno(alumno or "")
    if not name:
        return False
    if name in [clean_alumno(x) for x in cfg()["progresion"].get("libres", [])]:
        return True
    st = False
    for r in history or []:
        if r.get("_grant") and clean_alumno(r.get("alumno") or "") == name:
            st = r.get("accion") == "libre"
    return st


def mandatory():
    return bool(cfg()["progresion"].get("bloqueo_obligatorio", True))


def row_from_report(rep, alumno="", version="", fecha=None):
    """Fila del CSV a partir de Drill.report() (alumno con clean_alumno: mismo guard que progreso.csv)."""
    rec = rep.get("recorrido_mm") or {}
    det = ",".join(f"{k}:{v}" for k, v in sorted((rep.get("errores_detalle") or {}).items()))
    return {"fecha": fecha or datetime.now().strftime("%Y-%m-%d %H:%M"), "alumno": clean_alumno(alumno or ""),
            "drill": rep.get("drill", ""), "dificultad": rep.get("dificultad", ""),
            "completado": "si" if rep.get("completado") else "no", "tiempo_s": float(rep.get("tiempo_s") or 0.0),
            "errores": int(rep.get("errores") or 0), "puntuacion": int(rep.get("puntuacion") or 0),
            "estrellas": int(rep.get("estrellas") or 0), "objetivos": int(rep.get("objetivos") or 0),
            "objetivos_total": int(rep.get("objetivos_total") or 0),
            "recorrido_izq_mm": float(rec.get("izquierda") or 0.0), "recorrido_der_mm": float(rec.get("derecha") or 0.0),
            "recorrido_total_mm": float(rec.get("total") or 0.0),
            "precision_mm": "" if rep.get("precision_mm") is None else float(rep["precision_mm"]),
            "detalle_errores": det, "version": version, **_fila_uniforme(rep)}


def _fila_uniforme(rep):
    """1.3.51: columnas de metricas uniformes (vacias si el informe no las trae)."""
    from .metricas_uniformes import fila
    return fila(rep.get("metricas_uniformes") or {})


def append_csv(row, path):
    """Añade una fila (cabecera la primera vez; ';', BOM UTF-8, coma decimal y guard anti-fórmula de scoring._fmt)."""
    from endotrainer.core.storage import private_dir, private_open
    from .scoring import _fmt, _header, _is_numeric_cell
    private_dir(os.path.dirname(path) or ".")
    new = not os.path.exists(path)
    cols = COLUMNS
    if not new:                       # 1.3.51: cabecera antigua = prefijo de COLUMNS -> se actualiza (filas viejas intactas)
        old = _header(path)
        if old and old != COLUMNS:
            if COLUMNS[:len(old)] == old:
                with open(path, encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.reader(f, delimiter=";"))[1:]
                tmp = path + ".nuevo"
                if os.path.exists(tmp):
                    os.unlink(tmp)
                with private_open(tmp, "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f, delimiter=";"); w.writerow(COLUMNS)
                    for r in rows:
                        w.writerow([c if _is_numeric_cell(c) else _fmt(c) for c in r + [""] * (len(COLUMNS) - len(r))])
                os.replace(tmp, path)
            else:
                cols = old
    with private_open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(COLUMNS)
        w.writerow([_fmt(row.get(c, "")) for c in cols])
    return path


# ------------------------------------------------------------------------------------------------ progresión
def _rows(history, alumno=None, drill=None):
    name = clean_alumno(alumno or "")
    out = []
    for r in history or []:
        if r.get("_grant"):
            continue                 # filas de desbloqueo del instructor (no son sesiones)
        if name and clean_alumno(r.get("alumno") or "") != name:
            continue
        if drill and r.get("drill") != drill:
            continue
        out.append(r)
    return out


def _stars(r):
    return int(_f(r.get("estrellas"), 0) or 0)


def tier_for(history, alumno, drill):
    """Dificultad adaptativa de un alumno en un drill, recorriendo su historial en orden:
    sube tras 'subir_sesiones' sesiones SEGUIDAS en su dificultad con ≥ 'subir_estrellas' estrellas;
    baja tras 'bajar_sesiones' seguidas sin completar o con 0 estrellas. Empieza en estudiante."""
    pr = cfg()["progresion"]
    up_n, up_s, dn_n = int(pr["subir_sesiones"]), int(pr["subir_estrellas"]), int(pr["bajar_sesiones"])
    i = 0; good = bad = 0
    for r in _rows(history, alumno, drill):
        if r.get("dificultad") != TIERS[i]:
            continue                                        # sesión forzada en otra dificultad: no cuenta
        s = _stars(r)
        if s >= up_s and r.get("completado") == "si":
            good += 1; bad = 0
        elif s == 0:
            bad += 1; good = 0
        else:
            good = bad = 0
        if good >= up_n and i < len(TIERS) - 1:
            i += 1; good = bad = 0
        elif bad >= dn_n and i > 0:
            i -= 1; good = bad = 0
    return TIERS[i]


def tier_progress(history, alumno, drill):
    """(dificultad, racha buena actual, sesiones necesarias) para el texto 'k/N para subir'."""
    pr = cfg()["progresion"]; up_n, up_s = int(pr["subir_sesiones"]), int(pr["subir_estrellas"])
    t = tier_for(history, alumno, drill)
    k = 0
    for r in reversed(_rows(history, alumno, drill)):
        if r.get("dificultad") != t:
            break
        if _stars(r) >= up_s and r.get("completado") == "si":
            k += 1
        else:
            break
    return t, min(k, up_n), up_n


def unlocked(history, alumno, drill):
    """Criterio de progresión: es el primero o el anterior tiene alguna sesión con ≥ desbloqueo_estrellas (cualquier
    dificultad). Es el criterio, no el bloqueo: ver gate()."""
    ids = drill_ids()
    if drill not in ids or ids.index(drill) == 0:
        return True
    if drill in (cfg()["progresion"].get("sin_bloqueo") or []):   # 1.3.51: ejercicios nuevos abiertos (energia, esponja)
        return True
    need = int(cfg()["progresion"]["desbloqueo_estrellas"])
    prev = ids[ids.index(drill) - 1]
    return any(_stars(r) >= need for r in _rows(history, alumno, prev))


def gate(history, alumno, drill):
    """¿Puede el alumno abrir este drill? -> (ok, motivo). 1.3.47: el bloqueo es OBLIGATORIO por defecto
    (progresion.bloqueo_obligatorio: true); lo salta un alumno «libre» (instructor o progresion.libres) o
    bloqueo_obligatorio: false (vuelve a solo recomendar)."""
    if not mandatory() or unlocked(history, alumno, drill):
        return True, ""
    if is_libre(history, alumno):
        return True, ""
    ids = drill_ids(); prev = meta(ids[ids.index(drill) - 1]).get("title", "el anterior")
    need = int(cfg()["progresion"]["desbloqueo_estrellas"])
    return False, f"BLOQUEADO: consigue ≥{need}★ en «{prev}» (o que el instructor lo desbloquee: P → 3 Instructor → L)"


def cap_tier(history, alumno, drill, wanted):
    """Dificultad que se puede usar cuando se FUERZA una (--dificultad / config dificultad_drill): con bloqueo
    obligatorio nunca por encima de la ganada, salvo alumno libre. Las inferiores siempre valen.
    -> (dificultad, aviso o '')."""
    earned = tier_for(history, alumno, drill)
    if wanted not in TIERS:
        return earned, ""
    if TIERS.index(wanted) <= TIERS.index(earned) or not mandatory() or is_libre(history, alumno):
        return wanted, ""
    return earned, (f"Dificultad {TIER_TXT[wanted]} BLOQUEADA para {clean_alumno(alumno or '') or 'este alumno'} en este drill "
                    f"(aún no cumple la progresión): se usa {TIER_TXT[earned]}")


def next_tier_info(history, alumno, drill):
    """Estado del siguiente nivel de dificultad: {'siguiente', 'bloqueado', 'texto'} (para Habilidades)."""
    t, k, need = tier_progress(history, alumno, drill)
    if t == TIERS[-1]:
        return {"siguiente": None, "bloqueado": False, "texto": "Dificultad máxima"}
    nxt = TIERS[TIERS.index(t) + 1]
    st = int(cfg()["progresion"]["subir_estrellas"])
    libre = is_libre(history, alumno)
    txt = f"{TIER_TXT[nxt]}: " + ("libre (instructor)" if libre and mandatory() else
                                   f"bloqueado · faltan {need - k} ses. con ≥{st}★ ({k}/{need})")
    return {"siguiente": nxt, "bloqueado": mandatory() and not libre, "texto": txt}


def best(history, alumno, drill, tier=None):
    """Récord personal: {'puntuacion', 'tiempo_s', 'estrellas'} (tiempo solo de sesiones completadas)."""
    rows = [r for r in _rows(history, alumno, drill) if tier is None or r.get("dificultad") == tier]
    if not rows:
        return None
    sc = max(int(_f(r.get("puntuacion"), 0) or 0) for r in rows)
    ts = [_f(r.get("tiempo_s")) for r in rows if r.get("completado") == "si" and _f(r.get("tiempo_s")) is not None]
    return {"puntuacion": sc, "tiempo_s": min(ts) if ts else None, "estrellas": max(_stars(r) for r in rows), "n": len(rows)}


def _day(r):
    try:
        return datetime.strptime((r.get("fecha") or "")[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def streak(history, alumno, today=None, extra_days=()):
    """Racha de días seguidos con al menos un drill (o sesión de procedimiento en extra_days).
    Devuelve (días, activa): activa si el último día es hoy o ayer."""
    today = today or date.today()
    days = {d for d in (_day(r) for r in _rows(history, alumno)) if d}
    days |= {d for d in extra_days if d}
    if not days:
        return 0, False
    last = max(days)
    if last < today - timedelta(days=1):
        return 0, False
    n, d = 0, last
    while d in days:
        n += 1; d -= timedelta(days=1)
    return n, True


RETOS = (("estrellas", "consigue ≥2 estrellas en {t}"), ("sin_errores", "completa {t} sin errores"),
         ("record", "supera tu récord de puntuación en {t}"))


def daily_challenge(history, alumno, today=None):
    """Reto del día: determinista con (fecha, alumno), entre los drills desbloqueados. Devuelve dict con
    {drill, tipo, texto, cumplido}. 'record' solo si ya hay récord previo (si no, pasa a 'estrellas')."""
    today = today or date.today()
    ids = [d for d in drill_ids() if unlocked(history, alumno, d)] or drill_ids()[:1]
    if not ids:
        return None
    s = _seed("reto", today.isoformat(), clean_alumno(alumno or ""))
    d = ids[s % len(ids)]; tipo, txt = RETOS[(s // 7) % len(RETOS)]
    prev = [r for r in _rows(history, alumno, d) if _day(r) and _day(r) < today]
    if tipo == "record" and not prev:
        tipo, txt = RETOS[0]
    hoy = [r for r in _rows(history, alumno, d) if _day(r) == today]
    best_prev = max((int(_f(r.get("puntuacion"), 0) or 0) for r in prev), default=None)
    ok = any(_challenge_ok(tipo, r, best_prev) for r in hoy)
    return {"drill": d, "tipo": tipo, "texto": "Reto del día: " + txt.format(t=meta(d).get("title", d)), "cumplido": ok,
            "fecha": today.isoformat()}


def _challenge_ok(tipo, r, best_prev):
    if r.get("completado") != "si":
        return False
    if tipo == "estrellas":
        return _stars(r) >= 2
    if tipo == "sin_errores":
        return int(_f(r.get("errores"), 1) or 0) == 0
    if tipo == "record":
        return best_prev is not None and int(_f(r.get("puntuacion"), 0) or 0) > best_prev
    return False


MEDALLAS = (
    ("primer_drill", "Primer calentamiento", "completa cualquier drill"),
    ("tres_estrellas", "Tres estrellas", "3★ en cualquier drill"),
    ("todos", "Circuito completo", "completa todos los drills"),     # 1.3.71: medals() pone el numero real (drill_ids())
    ("ambidiestro", "Ambidiestro", "2★ o más en transferencia bimanual"),
    ("pulso", "Pulso firme", "5 drills seguidos sin errores"),
    ("racha3", "Constancia", "racha de 3 días"),
    ("racha7", "Disciplina", "racha de 7 días"),
    ("cirujano", "Nivel cirujano", "llega a 'cirujano' en un drill"),
)


def medals(history, alumno, today=None):
    """Medallas (logros) calculadas del historial: [(id, nombre, descripción, conseguida)]."""
    rows = _rows(history, alumno)
    comp = [r for r in rows if r.get("completado") == "si"]
    got = set()
    if comp:
        got.add("primer_drill")
    if any(_stars(r) >= 3 for r in rows):
        got.add("tres_estrellas")
    if set(drill_ids()) and set(drill_ids()) <= {r.get("drill") for r in comp}:
        got.add("todos")
    if any(r.get("drill") == "drill_transferencia" and _stars(r) >= 2 for r in rows):
        got.add("ambidiestro")
    run = 0
    for r in rows:
        run = run + 1 if (r.get("completado") == "si" and int(_f(r.get("errores"), 1) or 0) == 0) else 0
        if run >= 5:
            got.add("pulso")
    # racha máxima histórica (no solo la actual)
    days = sorted({d for d in (_day(r) for r in rows) if d})
    mx = cur = 0; prev = None
    for d in days:
        cur = cur + 1 if (prev and d - prev == timedelta(days=1)) else 1
        mx = max(mx, cur); prev = d
    if mx >= 3:
        got.add("racha3")
    if mx >= 7:
        got.add("racha7")
    if any(tier_for(history, alumno, d) == "cirujano" for d in drill_ids()):
        got.add("cirujano")
    n_ = len(drill_ids())
    return [(mid, name, (f"completa los {n_} drills" if mid == "todos" and n_ else desc), mid in got) for mid, name, desc in MEDALLAS]


def rank(history, alumno):
    """Rango global (adaptativo) del alumno en el calentamiento: la dificultad MÍNIMA alcanzada en todos los drills
    (estudiante hasta que todos estén en residente, etc.)."""
    ids = drill_ids()
    if not ids:
        return TIERS[0]
    return TIERS[min(TIERS.index(tier_for(history, alumno, d)) for d in ids)]


def next_drill(history, alumno, current=None):
    """Siguiente recomendado: el primer drill del orden sin 2★ en su dificultad actual; si todos, el de menor
    puntuación media reciente. current se recomienda de nuevo si aún no tiene 2★."""
    ids = drill_ids()
    need = int(cfg()["progresion"]["desbloqueo_estrellas"])
    for d in ids:
        t = tier_for(history, alumno, d)
        if not any(_stars(r) >= need and r.get("dificultad") == t for r in _rows(history, alumno, d)):
            return d
    sc = {d: np.mean([_f(r.get("puntuacion"), 0) for r in _rows(history, alumno, d)[-5:]] or [0]) for d in ids}
    return min(ids, key=lambda d: sc[d]) if ids else None


def summarize(rep, history, alumno="", version="", today=None):
    """Resumen de fin de drill (tarjeta + CSV): fila, récord, dificultad (antes/después), reto, medallas nuevas,
    siguiente recomendado. history = filas ANTERIORES (sin esta sesión)."""
    today = today or date.today()
    row = row_from_report(rep, alumno, version, fecha=None)
    d = row["drill"]; name = row["alumno"]
    prev_best = best(history, name, d)
    after = list(history) + [row]
    tier_before = tier_for(history, name, d); tier_after = tier_for(after, name, d)
    _, k, need = tier_progress(after, name, d)
    med_b = {m[0] for m in medals(history, name, today) if m[3]}
    med_a = [m for m in medals(after, name, today) if m[3] and m[0] not in med_b]
    reto_b = daily_challenge(history, name, today); reto_a = daily_challenge(after, name, today)
    rec = row["puntuacion"] > (prev_best["puntuacion"] if prev_best else -1) and row["completado"] == "si"
    trec = (row["completado"] == "si" and prev_best is not None and prev_best.get("tiempo_s") is not None
            and row["tiempo_s"] < prev_best["tiempo_s"])
    nxt = next_drill(after, name, d)
    ss, act = streak(after, name, today)
    lines = []
    if tier_after != tier_before:
        lines.append(("¡Sube" if TIERS.index(tier_after) > TIERS.index(tier_before) else "Baja")
                     + f" la dificultad de este drill: {TIER_TXT[tier_before]} -> {TIER_TXT[tier_after]}")
    else:
        lines.append(f"Dificultad {TIER_TXT[tier_after]}: {k}/{need} sesiones seguidas con ≥2★ para subir"
                     if tier_after != TIERS[-1] else "Dificultad máxima (Cirujano): busca 3★ sin errores")
    tips = _tips(rep)
    return {"_tipo": "entrenamiento", "procedimiento": d, "_titulo": meta(d).get("title", d), "fila": row,
            "puntuacion": row["puntuacion"], "estrellas": row["estrellas"], "completado": row["completado"] == "si",
            "tiempo_s": row["tiempo_s"], "errores": row["errores"], "dificultad": row["dificultad"],
            "dificultad_siguiente": tier_after, "nuevo_record": bool(rec and prev_best is not None),
            "nuevo_record_tiempo": bool(trec), "primer_registro": prev_best is None,
            "record_anterior": prev_best, "medallas_nuevas": [m[1] for m in med_a],
            "reto": reto_a, "reto_recien_cumplido": bool(reto_a and reto_a["cumplido"] and not (reto_b and reto_b["cumplido"])
                                                        and reto_a["drill"] == (reto_b or {}).get("drill")),
            "racha_dias": ss if act else 0, "lineas": lines, "consejos": tips,
            "siguiente_recomendado_id": nxt or "", "siguiente_recomendado":
                ("Siguiente recomendado: " + meta(nxt).get("title", nxt) + f" (menú {meta(nxt).get('key', '-')})") if nxt else "",
            "recorrido_total_mm": row["recorrido_total_mm"], "precision_mm": row["precision_mm"], "nota": NOTA}


def _tips(rep):
    """Consejos solo a partir de lo medido (errores por tipo, tiempo vs corte, recorrido por objetivo)."""
    out = []; ek = rep.get("errores_detalle") or {}
    if not rep.get("completado"):
        out.append("No se completó: prioriza terminar el ejercicio antes que la velocidad.")
    if ek.get("caida"):
        out.append(f"{ek['caida']} caída(s): cierra bien la pinza y no la abras hasta estar sobre la diana.")
    if ek.get("mano_equivocada"):
        out.append(f"{ek['mano_equivocada']} vez/veces con la mano equivocada: fíjate en el color del objetivo (cian = izquierda, verde = derecha).")
    if ek.get("sin_transferencia"):
        out.append("Pasa la ficha de la izquierda a la derecha en el aire antes de dejarla.")
    if ek.get("clip_fuera_de_zona") or ek.get("clip_repetido"):
        out.append("Clips: centra la punta en la zona amarilla antes de cerrar y abre entre clips.")
    if ek.get("desviacion"):
        out.append(f"{ek['desviacion']} desviación(es): avanza más despacio y mantén la punta sobre la línea.")
    if ek.get("distractor"):
        out.append("Evita los objetivos rojos: planifica la trayectoria antes de mover.")
    t, tc = rep.get("tiempo_s") or 0, rep.get("t_corte_s") or 0
    if rep.get("completado") and tc and t > 0.8 * tc:
        out.append(f"Tiempo {t:.0f} s cerca del corte ({tc:.0f} s): busca movimientos más directos.")
    rt, n = (rep.get("recorrido_mm") or {}).get("total") or 0, rep.get("objetivos") or 0
    if rt and n:
        out.append(f"Recorrido de las puntas: {rt / 1000:.2f} m ({rt / n:.0f} mm por objetivo; menos = más económico).")
    if not out:
        out.append("Sin errores: repite para bajar el tiempo o pasa al siguiente drill.")
    return out[:4]


# ------------------------------------------------------------------------------------------------ panel
SKILLS = (("drill_posicion", "Precisión"), ("drill_agarre", "Agarre"), ("drill_transferencia", "Bimanual"),
          ("drill_clipaje", "Clipaje"), ("drill_corte", "Corte"), ("drill_energia", "Energía"), ("drill_esponja", "Esponja"),
          ("drill_nudo_virtual", "Nudo"), ("drill_sutura_continua", "Sutura"), ("drill_needle_targeting", "Dianas"),
          ("drill_ring_tower", "Anillos"), ("drill_recorrer_intestino", "Intestino"), ("drill_cateter", "Catéter"))


def skills_data(history, alumno, proc_history=None, limit=20, today=None):
    """Panel 'Habilidades' de un alumno: rango, racha, reto, medallas y por drill: dificultad, k/N para subir,
    récord, últimas puntuaciones (curva), tiempos y recorrido. proc_history (progreso.csv) añade la curva de
    procedimientos y cuenta para la racha."""
    today = today or date.today()
    pdays = [_day(r) for r in (proc_history or []) if not alumno or clean_alumno(r.get("alumno") or "") == clean_alumno(alumno)]
    ss, act = streak(history, alumno, today, extra_days=pdays)
    per = []
    for d, lab in SKILLS:
        if d not in drill_ids():
            continue
        rows = _rows(history, alumno, d)
        t, k, need = tier_progress(history, alumno, d)
        per.append({"drill": d, "habilidad": lab, "titulo": meta(d).get("title", d), "dificultad": t, "racha": k, "need": need,
                    "n": len(rows), "best": best(history, alumno, d), "desbloqueado": unlocked(history, alumno, d),
                    "abierto": gate(history, alumno, d)[0], "motivo_bloqueo": gate(history, alumno, d)[1],
                    "siguiente_nivel": next_tier_info(history, alumno, d),
                    "scores": [int(_f(r.get("puntuacion"), 0) or 0) for r in rows][-limit:],
                    "tiempos": [_f(r.get("tiempo_s"), 0.0) for r in rows if r.get("completado") == "si"][-limit:],
                    "recorrido": [_f(r.get("recorrido_total_mm"), 0.0) for r in rows if r.get("completado") == "si"][-limit:],
                    "estrellas": _stars(rows[-1]) if rows else 0})
    from .niveles import filter_history
    ph = filter_history(proc_history or [], alumno)
    proc_scores = [_f(r.get("puntuacion")) for r in ph if _f(r.get("puntuacion")) is not None][-limit:]
    return {"alumno": clean_alumno(alumno or "") or "(sin nombre)", "rango": rank(history, alumno), "racha": ss if act else 0,
            "libre": is_libre(history, alumno), "bloqueo_obligatorio": mandatory(),
            "reto": daily_challenge(history, alumno, today), "medallas": medals(history, alumno, today), "drills": per,
            "procedimientos": proc_scores, "n": len(_rows(history, alumno)), "nota": NOTA}


def instructor_data(history, proc_history=None, limit=5):
    """Comparativa para el instructor: una fila por alumno (todos los del CSV) con rango, sesiones, última fecha,
    y por drill la media de las últimas 'limit' puntuaciones (None si no hay). Solo datos registrados."""
    names = []
    for r in list(history or []) + list(proc_history or []):
        n = clean_alumno(r.get("alumno") or "")      # (incluye alumnos que solo tienen un desbloqueo del instructor)
        if n and n not in names:
            names.append(n)
    out = []
    for n in names:
        rows = _rows(history, n)
        ph = [r for r in (proc_history or []) if clean_alumno(r.get("alumno") or "") == n]
        per = {}
        for d in drill_ids():
            sc = [_f(r.get("puntuacion"), 0) for r in _rows(history, n, d)][-limit:]
            per[d] = None if not sc else round(float(np.mean(sc)), 1)
        ps = [_f(r.get("puntuacion")) for r in ph if _f(r.get("puntuacion")) is not None][-limit:]
        fechas = [(r.get("fecha") or "")[:10] for r in rows + ph if r.get("fecha")]
        need = int(cfg()["progresion"]["desbloqueo_estrellas"])
        ok2 = sum(any(_stars(r) >= need for r in _rows(history, n, d)) for d in drill_ids())
        out.append({"alumno": n, "rango": rank(history, n), "drills": per, "n_drills": len(rows), "n_proc": len(ph),
                    "tiers": {d: tier_for(history, n, d) for d in drill_ids()}, "drills_ok": ok2, "drills_total": len(drill_ids()),
                    "abiertos": sum(gate(history, n, d)[0] for d in drill_ids()), "libre": is_libre(history, n),
                    "racha": streak(history, n, extra_days=[_day(r) for r in ph])[0],
                    "proc_media": None if not ps else round(float(np.mean(ps)), 1),
                    "ultima": max(fechas) if fechas else "", "estrellas": sum(_stars(r) for r in rows)})
    out.sort(key=lambda e: (-TIERS.index(e["rango"]), -(e["estrellas"])))
    return out
