"""1.3.68 (Anat P1/P2, spec_col_lapmentor.md 3a, 3c, 3f y 4): practica de la colecistectomia. TODO apagado por defecto (Tissue3D.p1 = None:
ningun objeto, ninguna llamada; apagado = 1.3.67 bit a bit). Se enciende con contexto_cfg.anat_p1 / config.yaml contexto_anat y solo
con el contexto de la colecistectomia encendido (contexto.aplicar deja el resultado en cfg["contexto_cfg"]["anat_p1_efectivo"]).

  * modo_tarea (P2, 3c): arranca con la CVS hecha: retira la grasa de las zonas CVS (anterior, posterior, tercio inferior) al crear la
    escena; la compuerta CVS se cumple en el primer paso y solo se practica clipar y cortar. Los instrumentos y el resto siguen igual.
  * alerta_traccion (P1, 3a): con la vesicula deformable (vesicula.on) mide hacia donde lleva el alumno el infundibulo (Hartmann). Lateral-caudal
    (+x, +y) abre el triangulo; craneal/medial lo cierra y alinea el cistico con el coledoco (error clasico): evento traccion_cierra_triangulo
    (sin puntos). El cartel solo aparece con contexto_ayuda (no hay ayuda didactica por defecto).
  * lecho (P2, 3f y 4): metricas de la diseccion del lecho (porcentaje de uniones rotas, orden retrogrado cuello->fondo = correlacion de
    Spearman entre u y el instante de rotura), evento lecho_disecado al >= 95 %, y tras CORTAR el cistico se sueltan los anclajes del cuello
    (anclas 4 y 5 del lado de la pieza): la vesicula gira con la traccion y queda sujeta por el lecho y el fondo.
Valores APROXIMADOS (criterio docente)."""
import numpy as np

DEFECTO = {"traccion_min_mm": 6.0, "traccion_cos_cierra": -0.2, "traccion_cos_abre": 0.2, "traccion_cierra_s": 1.0, "traccion_cooldown_s": 8.0,
           "lecho_completo_pct": 95.0, "infundibulo_u": 0.5}
ABRE = np.array([0.70710678, 0.70710678])          # lateral (+x) y caudal (+y): abre el triangulo hepatocistico


def _on(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "on", "yes", "si", "sí")
    return bool(v)


def activo(cfg):
    """Banderas de practica P1 encendidas (dict) o {} si ninguna aplica."""
    fl = ((cfg or {}).get("contexto_cfg") or {}).get("anat_p1_efectivo") or {}
    if not (cfg or {}).get("contexto_activo"):
        return {}
    return {k: True for k in ("modo_tarea", "alerta_traccion", "lecho") if _on(fl.get(k, False))}


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() < 1e-9 or rb.std() < 1e-9:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


class PracticaP1:
    def __init__(self, T, fl):
        self.T = T; self.fl = fl
        cc = T.cfg.get("contexto_cfg") or {}
        self.p = {**DEFECTO, **(cc.get("practica_p1") or {})}
        self.ayuda = _on(cc.get("ayuda_didactica", False))
        self.tarea = bool(fl.get("modo_tarea")); self.n_prelimpio = 0
        self.cierra_s = self.abre_s = self._cierra_t = 0.0; self._ev_t = -1e9; self.n_alertas = 0; self.cos_ult = None; self.desp_mm = 0.0
        self.lecho_ev = False; self.cuello_lib = False
        if self.tarea:
            self._preparar_tarea()

    # ---------------------------------------------------------------- modo tarea
    def _preparar_tarea(self):
        T = self.T
        m = np.zeros(len(T.active), bool)
        for _lab, mk, cvs, _hud in T.mob_zones:
            if cvs:
                m |= mk
        idx = np.nonzero(m & T.active)[0]
        self.n_prelimpio = int(len(idx))
        T._deactivate(idx)
        T._event("modo_tarea", 0.0, tets_retirados=self.n_prelimpio)

    # ---------------------------------------------------------------- paso
    def update(self, now, tools, dt):
        v = getattr(self.T, "vesicula", None)
        if v is None:
            return
        if self.fl.get("alerta_traccion"):
            self._traccion(v, now, dt)
        if self.fl.get("lecho"):
            self._lecho(v, now)

    def _traccion(self, v, now, dt):
        p = self.p; d = None
        for hand, g in v.grabs.items():
            idx = g["idx"]
            if float(np.mean(v.u[idx])) < float(p["infundibulo_u"]):         # agarre del infundibulo (no del fondo)
                d = (v.x[idx].mean(0) - v.x0[idx].mean(0))[:2].astype(float); break
        if d is None:
            self._cierra_t = 0.0; self.cos_ult = None; return
        mag = float(np.linalg.norm(d)); self.desp_mm = mag * 1000.0
        if mag < float(p["traccion_min_mm"]) * 1e-3:
            self._cierra_t = 0.0; return
        cs = float(d @ ABRE / mag); self.cos_ult = cs
        if cs < float(p["traccion_cos_cierra"]):
            self._cierra_t += dt; self.cierra_s += dt
        else:
            self._cierra_t = 0.0
            if cs > float(p["traccion_cos_abre"]):
                self.abre_s += dt
        if self._cierra_t >= float(p["traccion_cierra_s"]) and now - self._ev_t >= float(p["traccion_cooldown_s"]):
            self._ev_t = now; self.n_alertas += 1
            self.T._event("traccion_cierra_triangulo", now, cos=round(cs, 2), desplazamiento_mm=round(mag * 1000, 1))
            if self.ayuda:
                self.T._banner("TRACCIÓN: lleva el infundíbulo a lateral-caudal para abrir el triángulo", now, 2.5)

    def lecho_pct(self, v):
        n0 = max(1, int(v.n_uniones0))
        return 100.0 * (n0 - int((v.aon > 0).sum())) / n0

    def _cistico_cortado(self):
        T = self.T
        if any(str(k).startswith("Conducto cístico") for k in (getattr(T, "vasos_ligados", None) or {})):
            return True
        vp = getattr(T, "vasos_proc", None)
        if vp is not None:
            return any(str(c.get("vaso", "")).startswith("Conducto cístico") and c.get("limpio") for c in (vp.report().get("cortes") or []))
        return False

    def _lecho(self, v, now):
        pct = self.lecho_pct(v)
        if pct >= float(self.p["lecho_completo_pct"]) and not self.lecho_ev:
            self.lecho_ev = True
            self.T._event("lecho_disecado", now, pct=round(pct, 1), orden_retrogrado=self.orden_retrogrado(v))
        if not self.cuello_lib and self._cistico_cortado():
            self.cuello_lib = True; v.liberar_cuello(now)

    def orden_retrogrado(self, v):
        """Spearman entre la posicion u (cuello 0 -> fondo 1) y el instante de rotura: +1 = diseccion retrograda, -1 = del fondo al cuello."""
        rot = v.att_rot_t >= 0
        r = spearman(v.u[rot], v.att_rot_t[rot])
        return None if r is None else round(r, 2)

    # ---------------------------------------------------------------- informe / CSV
    def report(self):
        out = {}
        v = getattr(self.T, "vesicula", None)
        if self.tarea:
            out["tarea"] = {"tets_retirados": self.n_prelimpio}
        if self.fl.get("alerta_traccion"):
            out["traccion_infundibulo"] = {"cierra_s": round(self.cierra_s, 2), "abre_s": round(self.abre_s, 2), "alertas": int(self.n_alertas)}
        if self.fl.get("lecho") and v is not None:
            out["lecho"] = {"disecado_pct": round(self.lecho_pct(v), 1), "orden_retrogrado": self.orden_retrogrado(v), "cuello_liberado": bool(self.cuello_lib)}
        return out

    def csv(self):
        """Columnas nuevas (al final del CSV): solo las de las banderas encendidas."""
        ex = {}
        v = getattr(self.T, "vesicula", None)
        if self.fl.get("alerta_traccion"):
            ex["p1_traccion_cierra_s"] = round(self.cierra_s, 2); ex["p1_traccion_alertas"] = int(self.n_alertas)
        if self.fl.get("lecho") and v is not None:
            ex["p1_lecho_pct"] = round(self.lecho_pct(v), 1)
        return ex
