"""1.3.70 (Oswaldo, 14 dic 2026 18:21-18:23): perfil de uso real de la colecistectomia con el contexto encendido.

Todo lo de este modulo se enciende POR DEFECTO solo con el contexto de la colecistectomia (shared/sim3d_contexto.json ->
contexto_cfg.perfil_170_contexto_defecto); con el contexto apagado el simulador es identico al de la 1.3.69 (golden).
Una clave EXPLICITA de config.yaml siempre gana al defecto. El interruptor general es config.yaml `perfil_170: off`.

Piezas:
  * DEFECTOS_CONTEXTO_170: vaso_proc + clip, grasp.slip, proxy de contacto, sombra con la altura de los organos.
  * ProxyContacto: la punta del instrumento (p_raw, lo que ve la camara) no atraviesa estructuras criticas ni los organos solidos/huecos
    del contexto; p_tool = p_raw empujada hacia afuera (desliza tangencial, penetracion elastica limitada). Agarre, diseccion y
    energia usan p_tool; las metricas de presion usan |p_raw - p_tool|. NO dibuja instrumento.
  * DepthSnap: ajuste de profundidad a la superficie con histeresis (entra a snap_mm, se queda hasta snap_hold_mm).
  * JawAuto: calibracion automatica de mordazas (primeros segundos y adaptacion lenta). La calibracion manual (tecla c) gana.
  * tracking_defecto / avisos_config: defectos de seguimiento (One Euro, jaw_scale_norm, vision_worker, glfw) y aviso de claves de
    config.yaml que los fijan al valor viejo.
"""
import math
import time
from collections import deque

import numpy as np

# --------------------------------------------------------------------------------------------- defectos del contexto
DEFECTOS_CONTEXTO_170 = {
    "vaso_proc": {"on": True, "legacy": False},
    "clip": {"on": True},
    "grasp": {"slip": True},
    "proxy": {"on": True},
    "sombra": {"contexto_altura": True},
}

DEF_PROXY = {"on": False, "criticas": True, "organos": True, "clases": ["solido", "hueca"],
             "elastico_criticas_mm": 0.5, "elastico_organos_mm": 2.5, "radio_punta_mm": 0.6, "max_empuje_mm": 25.0}

DEF_DEPTH = {"snap_histeresis": False, "snap_hold_mm": 9.0, "snap_soltar_frames": 6}

DEF_JAW_AUTO = {"enabled": True, "warmup_s": 6.0, "min_muestras": 40, "ventana": 900, "cada_s": 0.5, "adapt": 0.02,
                "q_cierre": 0.10, "q_apertura": 0.90, "guardar_cada_s": 30.0, "sobre_manual": False, "cambio_min": 0.03}

ONE_EURO_170 = {"min_cutoff": 1.0, "beta": 0.05, "d_cutoff": 1.0, "min_cutoff_apertura": 6.0, "beta_apertura": 0.0}


def _on(v, default=False):
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() in ("on", "1", "true", "si", "sí", "yes")
    return bool(v)


def perfil_on(local_cfg, procedure):
    """True si el perfil 1.3.70 se aplica: contexto pedido y disponible para el procedimiento, flag del JSON y sin 'perfil_170: off'."""
    from endotrainer.sim3d import contexto as _cx
    lc = local_cfg or {}
    if not (_cx.pedido(lc) and _cx.disponible(procedure)):
        return False
    if not _cx.datos().get("contexto_cfg", {}).get("perfil_170_contexto_defecto", False):
        return False
    return _on(lc.get("perfil_170"), True)


def tracking_defecto(t, on):
    """tracking de config.yaml + defectos 1.3.70 para las claves AUSENTES (on = perfil_on). Devuelve una copia; sin perfil = t intacto."""
    t = dict(t or {})
    if not on:
        return t
    if "jaw_scale_norm" not in t:
        t["jaw_scale_norm"] = True
    if "vision_worker" not in t:
        t["vision_worker"] = True
    if "one_euro" not in t:
        t["one_euro"] = dict(ONE_EURO_170)
    d = dict(t.get("depth") or {})
    for k, v in (("snap_histeresis", True),):
        if k not in d:
            d[k] = v
    t["depth"] = d
    if "jaw_auto" not in t:
        t["jaw_auto"] = {"enabled": True}
    return t


def local_defecto(local_cfg, on):
    """config.yaml efectivo del perfil: tracking con los defectos 1.3.70 para las claves ausentes y display.backend glfw si no hay clave.
    Copia superficial (el dict original no se muta); sin perfil = el mismo objeto."""
    if not on:
        return local_cfg
    lc = dict(local_cfg or {})
    lc["tracking"] = tracking_defecto(lc.get("tracking"), True)
    d = dict(lc.get("display") or {})
    d.setdefault("backend", "glfw")
    lc["display"] = d
    return lc


def display_defecto(local_cfg, on):
    """backend de salida por defecto: glfw con el perfil (la ventana cae a OpenCV si glfw falla), opencv sin el."""
    d = (local_cfg or {}).get("display") or {}
    v = d.get("backend")
    if v is not None:
        return str(v)
    return "glfw" if on else "opencv"


def avisos_config(local_cfg, on):
    """Lineas de aviso: claves de config.yaml que fijan el valor viejo e impiden un defecto 1.3.70 (no se toca el archivo)."""
    if not on:
        return []
    lc = local_cfg or {}; t = lc.get("tracking") or {}; out = []
    if str((lc.get("display") or {}).get("backend", "")).strip().lower() == "opencv":
        out.append("display.backend: opencv fija la salida en OpenCV (defecto 1.3.70: glfw). Borra la linea o pon glfw")
    vw = t.get("vision_worker")
    if vw is not None and not _on(vw, True):
        out.append("tracking.vision_worker: false deja la vision en el hilo principal (defecto 1.3.70: on). Borra la linea o pon true")
    if t.get("jaw_scale_norm") is not None and not _on(t.get("jaw_scale_norm"), True):
        out.append("tracking.jaw_scale_norm: false usa aperturas por unidad (defecto 1.3.70: true). Borra la linea o pon true y recalibra con c")
    if "smoothing" in t and "one_euro" not in t:
        out.append("tracking.smoothing se ignora con One Euro (defecto 1.3.70); one_euro: {min_cutoff, beta} lo ajusta")
    return out


# --------------------------------------------------------------------------------------------- proxy de contacto
class ProxyContacto:
    """p_raw -> p_tool. Sin estado entre frames (proyeccion): desliza tangencial por construccion y suelta al alejarse."""

    def __init__(self, cfg=None):
        c = {**DEF_PROXY, **(cfg or {})}
        self.on = _on(c["on"]); self.criticas = _on(c["criticas"], True); self.organos = _on(c["organos"], True)
        self.clases = tuple(c["clases"]) if isinstance(c["clases"], (list, tuple)) else (str(c["clases"]),)
        self.e_crit = float(c["elastico_criticas_mm"]) * 1e-3; self.e_org = float(c["elastico_organos_mm"]) * 1e-3
        self.r_tip = float(c["radio_punta_mm"]) * 1e-3; self.max_push = float(c["max_empuje_mm"]) * 1e-3
        self._crit = None; self._idx = None
        self.frames_activo = 0; self.frames_criticas = 0; self.frames_organos = 0; self.empuje_max = 0.0; self.empuje_suma = 0.0
        self.empuje_ult = {}; self.ms_sum = 0.0; self.ms_n = 0

    # -- criticas
    def _push_crit(self, T, p):
        if self._crit is None:
            self._crit = {s["name"] for s in T.scene.structures if s.get("critical")}
        hit = False
        for name, rad, A, AB, AB3, den in T._dist_prep():
            if name not in self._crit:
                continue
            PA = p - A
            t = np.clip((PA * AB).sum(1) / den, 0.0, 1.0)
            q = A + t[:, None] * AB
            dv = p - q; dist = np.sqrt((dv * dv).sum(1)); i = int(np.argmin(dist))
            dmin = float(rad) + self.r_tip - self.e_crit
            if dist[i] < dmin:
                n = dv[i] / dist[i] if dist[i] > 1e-9 else np.array([0.0, 0.0, 1.0])
                p = q[i] + n * dmin; hit = True
        return p, hit

    # -- organos del contexto (SDF con signo, <0 dentro)
    def _push_org(self, T, p):
        cc = getattr(T, "ctx_contacto", None)
        if cc is None or not getattr(cc, "gc", None):
            return p, False
        if self._idx is None:
            cl = list(getattr(cc, "clases", None) or [])
            self._idx = [k for k, c in enumerate(cl) if c in self.clases]
        if not self._idx:
            return p, False
        hit = False; lim = float((getattr(cc, "c", None) or {}).get("radio_punta_m", self.r_tip)) - self.e_org   # mismo radio que el contacto del contexto
        for _ in range(3):
            d = np.asarray(cc.gc.sdf(p[None]))[0]
            dk = d[self._idx]; j = int(np.argmin(dk))
            if dk[j] >= lim:
                break
            k = self._idx[j]; h = 5e-4
            g = np.array([(np.asarray(cc.gc.sdf((p + e * h)[None]))[0][k] - d[k]) / h for e in np.eye(3)])
            gn = float(np.linalg.norm(g))
            if gn < 1e-9:
                break
            p = p + (g / gn) * (lim - dk[j] + 1e-5); hit = True
        return p, hit

    def aplicar(self, T, tools):
        """tools ({mano: dict} de Tissue3D.step) -> mismo dict con 'pos' = p_tool y 'pos_raw' = p_raw donde hubo contacto."""
        if not self.on or not tools:
            return tools
        t0 = time.perf_counter(); out = {}; act = False
        for hand, tl in tools.items():
            p0 = tl.get("pos")
            if p0 is None or tl.get("proxy") is False or self._agarrando(T, hand):
                out[hand] = tl; continue
            p0 = np.asarray(p0, float); p = p0; hc = ho = False
            if self.criticas:
                p, hc = self._push_crit(T, p)
            if self.organos:
                p, ho = self._push_org(T, p)
            if hc or ho:
                push = float(np.linalg.norm(p - p0))
                if push <= self.max_push:
                    tl = dict(tl); tl["pos_raw"] = p0; tl["pos"] = p; act = True
                    self.empuje_max = max(self.empuje_max, push); self.empuje_suma += push
                    self.frames_criticas += int(hc); self.frames_organos += int(ho)
                    self.empuje_ult[str(hand)] = push
            out[hand] = tl
        if act:
            self.frames_activo += 1
        self.ms_sum += (time.perf_counter() - t0) * 1e3; self.ms_n += 1
        return out

    @staticmethod
    def _agarrando(T, hand):
        """Una mano que sostiene tejido conserva su posicion (no se altera la dinamica del agarre)."""
        if hand in getattr(T, "grab", {}):
            return True
        v = getattr(T, "vesicula", None)
        try:
            return bool(v is not None and v.tiene_agarre(hand))
        except Exception:
            return False

    def report(self):
        n = max(1, self.frames_activo)
        return {"frames_activo": self.frames_activo, "frames_criticas": self.frames_criticas, "frames_organos": self.frames_organos,
                "empuje_max_mm": round(self.empuje_max * 1e3, 2), "empuje_medio_mm": round(self.empuje_suma / n * 1e3, 2),
                "ms_medio": round(self.ms_sum / max(1, self.ms_n), 3)}


# --------------------------------------------------------------------------------------------- profundidad con histeresis
class DepthSnap:
    """Ajuste a la superficie con histeresis por mano. dist = distancia a lo largo del rayo; ds = distancia a la superficie.
    Entra al snap cuando dist >= ds - snap_m; ya en contacto se queda hasta que dist < ds - hold_m durante 'soltar' frames."""

    def __init__(self, cfg=None):
        c = {**DEF_DEPTH, **(cfg or {})}
        self.hold_m = float(c["snap_hold_mm"]) * 1e-3; self.soltar = max(1, int(c["snap_soltar_frames"]))
        self.st = {}; self.cambios = 0

    def olvidar(self, hand=None):
        if hand is None:
            self.st.clear()
        else:
            self.st.pop(hand, None)

    def punto(self, hand, o, d, dist, surf, snap_m):
        """-> (punto 3D, en_contacto). dist None = sin profundidad medida (snap, como depth_point)."""
        o = np.asarray(o, float); d = np.asarray(d, float); surf = np.asarray(surf, float)
        ds = float(np.dot(surf - o, d))
        s = self.st.get(hand) or {"c": False, "libre": 0}
        if dist is None:
            self.st[hand] = {"c": True, "libre": 0}
            return surf, True
        dist = float(dist)
        if not s["c"]:
            if dist >= ds - snap_m:
                s = {"c": True, "libre": 0}; self.cambios += 1
        else:
            if dist >= ds - max(self.hold_m, snap_m):
                s["libre"] = 0
            else:
                s["libre"] += 1
                if s["libre"] >= self.soltar:
                    s = {"c": False, "libre": 0}; self.cambios += 1
        self.st[hand] = s
        return (surf if s["c"] else o + d * dist), s["c"]


# --------------------------------------------------------------------------------------------- calibracion auto de mordazas
class JawAuto:
    """Aperturas observadas (dos mordazas visibles) por mano -> umbrales (cierre, apertura) = c + frac*(o - c), con c/o = cuantiles
    bajo/alto de una ventana larga. Primer ajuste al terminar el calentamiento (warmup_s de observacion); despues adaptacion lenta
    (adapt por tick). La calibracion manual (c) gana: esa mano no se toca (salvo sobre_manual)."""

    def __init__(self, cfg=None, scale_norm=False, close_frac=0.35, open_frac=0.65, min_span=0.02):
        c = dict(DEF_JAW_AUTO)
        for k, v in (cfg or {}).items():
            if k in c and v is not None:
                c[k] = _on(v) if isinstance(DEF_JAW_AUTO[k], bool) else float(v)
        self.c = c; self.enabled = bool(c["enabled"]); self.scale_norm = bool(scale_norm)
        self.cf = float(close_frac); self.of = float(open_frac); self.min_span = float(min_span)
        self.win = {}; self.obs_s = {}; self.last_t = {}; self.manual = set(); self.estado = {}
        self.thr = {}; self.n_ajustes = {}; self.next_tick = 0.0; self.sucio = False; self.ult = {}; self.eventos = []
        self.obs = {}

    def marcar_manual(self, hand):
        self.manual.add(hand); self.estado[hand] = "manual"

    def desmarcar_manual(self, hand):
        self.manual.discard(hand)

    def cargar(self, hand, thr):
        """Umbrales auto persistidos: punto de partida (el calentamiento los corrige)."""
        self.thr[hand] = (float(thr[0]), float(thr[1])); self.estado[hand] = "cargado"

    def add(self, hand, opening, now):
        if not self.enabled or opening is None or not (opening == opening) or opening <= 0:
            return
        w = self.win.setdefault(hand, deque(maxlen=int(self.c["ventana"])))
        w.append(float(opening))
        lt = self.last_t.get(hand)
        self.obs_s[hand] = self.obs_s.get(hand, 0.0) + (0.0 if lt is None else min(0.25, max(0.0, now - lt)))
        self.last_t[hand] = now

    def _q(self, w, q):
        a = sorted(w); return a[min(len(a) - 1, max(0, int(round(q * (len(a) - 1)))))]

    def propuesta(self, hand):
        w = self.win.get(hand)
        if not w or len(w) < int(self.c["min_muestras"]):
            return None
        o = self._q(w, self.c["q_apertura"]); cl = self._q(w, self.c["q_cierre"])
        c = min(cl, 1.0) if self.scale_norm else min(cl, 0.5 * o)       # scale_norm: cintas tocandose = ~1.0
        if o - c < self.min_span:
            return None
        self.obs[hand] = (round(c, 4), round(o, 4))
        return (c + self.cf * (o - c), c + self.of * (o - c))

    def tick(self, now, grasp):
        """Aplica/actualiza umbrales en grasp.thr. Devuelve lista de manos cambiadas."""
        if not self.enabled or now < self.next_tick:
            return []
        self.next_tick = now + float(self.c["cada_s"]); cambios = []
        for hand in list(self.win):
            if hand in self.manual and not _on(self.c["sobre_manual"]):
                self.estado[hand] = "manual"; continue
            if self.obs_s.get(hand, 0.0) < float(self.c["warmup_s"]):
                self.estado.setdefault(hand, "calentando"); continue
            pr = self.propuesta(hand)
            if pr is None:
                self.estado[hand] = "sin_rango"; continue
            cur = self.thr.get(hand) if self.estado.get(hand) in ("ok",) else None
            if cur is None:                                    # primer ajuste tras el calentamiento: se toma la propuesta entera
                new = pr
            else:
                a = float(self.c["adapt"]); new = (cur[0] + a * (pr[0] - cur[0]), cur[1] + a * (pr[1] - cur[1]))
            if new[0] >= new[1] * 0.95:
                self.estado[hand] = "sin_rango"; continue
            old = grasp.thresholds(hand)
            rel = max(abs(new[0] - old[0]) / max(abs(old[0]), 1e-6), abs(new[1] - old[1]) / max(abs(old[1]), 1e-6))
            self.estado[hand] = "ok"; self.thr[hand] = new
            if cur is None or rel >= float(self.c["cambio_min"]):
                grasp.thr[hand] = (round(new[0], 4), round(new[1], 4))
                if getattr(grasp, "open_eff", None):
                    grasp.open_eff.pop(hand, None)
                self.n_ajustes[hand] = self.n_ajustes.get(hand, 0) + 1; self.sucio = True; cambios.append(hand)
                if cur is None:
                    self.eventos.append((now, hand, new))
        return cambios

    def report(self):
        return {h: {"estado": self.estado.get(h, "sin_datos"), "umbrales": [round(x, 4) for x in (self.thr.get(h) or ())] or None,
                    "observado": list(self.obs.get(h) or ()) or None, "muestras": len(self.win.get(h) or ()),
                    "obs_s": round(self.obs_s.get(h, 0.0), 1), "ajustes": self.n_ajustes.get(h, 0), "manual": h in self.manual}
                for h in sorted(set(self.win) | set(self.estado))}
