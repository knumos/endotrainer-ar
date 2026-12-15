"""1.3.72 (sesion en vivo del 15 dic 2026, Oswaldo: 'al movilizar la vesicula no se mueve la via biliar'): ACOPLE DE LA TRACCION.
TODO APAGADO por defecto (Tissue3D.acople = None: ningun objeto, ninguna llamada; apagado = 1.3.71 bit a bit). Solo el perfil opt-in
perfil_172 (config.yaml perfil_172: on, con el contexto de la colecistectomia) enciende las banderas de sim3d_gpu.vesicula:

  * acople_cistico   el extremo del conducto cistico del lado de la vesicula (nodo con pin de la curva viva de vaso_proc) sigue cada cuadro el
                     desplazamiento del centroide del cuello/infundibulo; el extremo del coledoco sigue fijo. La PRETENSION que ya tiene la curva
                     (vaso.prestretch 1.2) la rectifica: la traccion lateral endereza el cistico. El cuello se libera en parte (vesicula.py:
                     correa cuello_correa_mm desde el reposo y cuello_alpha_acople mas blando). Requiere vesicula.on y vaso_proc.on.
                     La estructura del cistico (scene.structures[i]['pts']) pasa a ser la curva viva: distancias, exposicion y contacto la usan.
  * calot_arrastre   objetivos SUAVES y acotados para la grasa del triangulo hepatocistico: el reposo de home (solver.xh, el soporte que ya
                     existe; no se toca solver.push) de los vertices de grasa a < calot_radio_mm del cistico se desplaza con el nodo mas cercano
                     (peso lineal con la distancia x calot_ganancia, tope calot_max_mm). Sin soporte (tau_home) no hace nada.
  * tienda_coledoco  con anat_p1.alerta_traccion: si el cistico pasa de tienda_stretch (longitud total / reposo; 1,0 en reposo)
                     durante tienda_s, aviso 'TIENDA DEL COLEDOCO' (evento traccion_tienda_coledoco, sin puntos).
  Coste: la curva (10 nodos) se integra con acople_subpasos (3) solo si el ancla se mueve mas de acople_umbral_mm (0,05 mm).
  * fondo_semifijo   (vesicula.py) con anat_p1.fondo_fijo: el fondo sigue sujeto (cinematico) pero un agarre del fondo lo puede llevar hasta
                     fondo_craneal_mm hacia craneal (-y) y fondo_correa_mm en las demas direcciones; queda donde se deja.
Valores APROXIMADOS (criterio docente). No se dibuja ningun instrumento: el unico feedback es el tejido."""
import numpy as np

DEFECTO = {"acople_cistico": False, "cuello_correa_mm": 7.0, "cuello_alpha_acople": 300.0, "acople_subpasos": 3, "acople_umbral_mm": 0.05,
           "calot_arrastre": False, "calot_radio_mm": 10.0, "calot_ganancia": 0.8, "calot_max_mm": 6.0, "calot_umbral_mm": 0.2,
           "tienda_coledoco": False, "tienda_stretch": 1.30, "tienda_s": 0.5, "tienda_cooldown_s": 6.0,
           "fondo_semifijo": False, "fondo_craneal_mm": 20.0, "fondo_correa_mm": 3.0, "fondo_dir_craneal": [0.0, -1.0, 0.0]}
PREFIJO_CISTICO = "Conducto cístico"
# lo que enciende el perfil opt-in perfil_172 (encima de perfil_171; una clave explicita de config.yaml manda)
DEFECTOS_PERFIL_172 = {"vesicula": {"acople_cistico": True, "calot_arrastre": True, "tienda_coledoco": True, "fondo_semifijo": True}}


def _on(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "on", "yes", "si", "sí")
    return bool(v)


def activo(T):
    """True si alguna bandera de acople aplica (vesicula y vasos vivos presentes)."""
    v = getattr(T, "vesicula", None); vp = getattr(T, "vasos_proc", None)
    if v is None or vp is None:
        return False
    return _on(v.p.get("acople_cistico", False))


def seg_dist(P, A, B):
    """Distancia de cada punto P (m,3) a la polilinea de segmentos A->B (k,3) y el indice del nodo mas cercano (0..k)."""
    ab = B - A; l2 = np.maximum((ab * ab).sum(1), 1e-18)
    t = np.clip(((P[:, None, :] - A[None]) * ab[None]).sum(2) / l2[None], 0.0, 1.0)
    Q = A[None] + t[..., None] * ab[None]
    d = np.linalg.norm(P[:, None, :] - Q, axis=2)
    k = d.argmin(1); tt = t[np.arange(len(P)), k]
    return d[np.arange(len(P)), k], np.where(tt < 0.5, k, k + 1)


class AcopleCistico:
    def __init__(self, T):
        self.T = T; v = T.vesicula; vp = T.vasos_proc
        self.p = p = {**DEFECTO, **{k: v.p[k] for k in DEFECTO if k in v.p}}
        sts = T.scene.structures
        self.j = next((j for j, i in enumerate(vp.idx) if str(sts[i]["name"]).startswith(PREFIJO_CISTICO)), None)
        if self.j is None:
            raise ValueError("sin conducto cistico vivo")
        self.i_struct = vp.idx[self.j]; c = vp.curvas[self.j]
        self.c0 = v.x0[v.cuello].mean(0).astype(float)
        d0 = np.linalg.norm(c.x[0] - self.c0); d1 = np.linalg.norm(c.x[-1] - self.c0)
        self.k = c.n - 1 if d1 <= d0 else 0                   # nodo del lado de la vesicula (el otro, el del coledoco, sigue fijo)
        self.pin0 = np.asarray(c.anchor.get(self.k, c.x[self.k]), float).copy()
        self.x_rest = c.x.copy(); self.desp_max_mm = 0.0; self.rect = []
        self.cuerda0 = float(np.linalg.norm(c.x[-1] - c.x[0])); self.arco0 = float(np.linalg.norm(np.diff(c.x, axis=0), axis=1).sum())
        self._pts_ult = None
        # tienda del coledoco
        self.tienda = _on(p["tienda_coledoco"]); self._tienda_t = 0.0; self._tienda_ev = -1e9; self.n_tienda = 0; self.tienda_s = 0.0
        self.stretch_max = 1.0; self.stretch_arista_max = 1.0
        # arrastre del Calot (objetivos suaves de home)
        self.calot = None; self.calot_desp_mm = 0.0; self.calot_desp_max_mm = 0.0
        sv = T.solver
        if _on(p["calot_arrastre"]) and getattr(sv, "_home_tau", None) is not None:
            X0 = np.asarray(T.scene.X, float); Tt = T.scene.T
            vf = np.zeros(len(X0), bool); vf[Tt[T.fat].ravel()] = True
            idx = np.nonzero(vf)[0]
            d, kn = seg_dist(X0[idx], self.x_rest[:-1], self.x_rest[1:])
            R = float(p["calot_radio_mm"]) * 1e-3
            m = d < R
            self.calot = {"idx": idx[m], "kn": kn[m], "w": (1.0 - d[m] / R) * float(p["calot_ganancia"]), "xh0": None, "ult": None, "sv": None}

    # ------------------------------------------------------------ antes de la vesicula: el cistico sigue al cuello del cuadro anterior
    def cistico(self, now, dt):
        T = self.T; v = T.vesicula; vp = T.vasos_proc; c = vp.curvas[self.j]
        if not v.non.any():                                     # cuello liberado (cistico cortado): el cabo ya no se arrastra
            return
        dn = v.x[v.cuello].mean(0).astype(float) - self.c0
        tgt = self.pin0 + dn
        um = float(self.p["acople_umbral_mm"]) * 1e-3
        mueve = float(np.linalg.norm(tgt - c.anchor[self.k])) > um if self.k in c.anchor else True
        if mueve or c.cut.any():                                # el ancla solo se mueve con cambios > acople_umbral_mm (coste ~0 en reposo)
            c.set_anchor(self.k, tgt); c._ac_quietos = 0
        if not c.cut.any() and getattr(c, "_ac_quietos", 0) < 10:   # los cortados ya los integra vaso_proc
            x_ = c.x.copy(); ss = c.substeps
            c.substeps = max(1, min(ss, int(self.p["acople_subpasos"])))      # 10 nodos: 3 subpasos bastan (~1 ms)
            try:
                c.step(dt)
            finally:
                c.substeps = ss
            c._ac_quietos = getattr(c, "_ac_quietos", 0) + 1 if float(np.abs(c.x - x_).max()) < 2e-6 else 0
        self.desp_max_mm = max(self.desp_max_mm, float(np.linalg.norm(dn)) * 1000.0)
        if self._pts_ult is None or float(np.abs(c.x - self._pts_ult).max()) > 2e-4:
            self._pts_ult = c.x.copy()
            T.scene.structures[self.i_struct]["pts"] = c.x.copy()      # distancias/contacto con el cistico VIVO (se rehace _dist_prep)
            vp._escribir_solver()

    def estiramiento_total(self):
        """longitud actual / longitud de reposo del cistico (1,0 = reposo; la tienda del coledoco usa este, no el de una arista)."""
        c = self.T.vasos_proc.curvas[self.j]
        return float(np.linalg.norm(np.diff(c.x, axis=0), axis=1).sum()) / max(self.arco0, 1e-9)

    def rectitud(self):
        """cuerda / arco del cistico (1,0 = recto)."""
        c = self.T.vasos_proc.curvas[self.j]
        arco = float(np.linalg.norm(np.diff(c.x, axis=0), axis=1).sum())
        return float(np.linalg.norm(c.x[-1] - c.x[0])) / max(arco, 1e-9)

    # ------------------------------------------------------------ despues de la vesicula: Calot y tienda
    def update(self, now, dt):
        T = self.T; c = T.vasos_proc.curvas[self.j]
        st = self.estiramiento_total(); self.stretch_max = max(self.stretch_max, st)
        self.stretch_arista_max = max(self.stretch_arista_max, float(c.stretch().max()))
        if self.calot is not None:
            self._calot(c)
        if self.tienda and getattr(T, "p1", None) is not None and T.p1.fl.get("alerta_traccion"):
            p = self.p
            if st > float(p["tienda_stretch"]):
                self._tienda_t += dt; self.tienda_s += dt
            else:
                self._tienda_t = 0.0
            if self._tienda_t >= float(p["tienda_s"]) and now - self._tienda_ev >= float(p["tienda_cooldown_s"]):
                self._tienda_ev = now; self.n_tienda += 1
                T._event("traccion_tienda_coledoco", now, estiramiento=round(st, 2))
                T._banner("TRACCIÓN EXCESIVA: TIENDA DEL COLÉDOCO", now, 2.0)

    def _calot(self, c):
        C = self.calot; sv = self.T.solver
        if C["sv"] is not sv or C["xh0"] is None:
            C["sv"] = sv; C["xh0"] = sv.xh.to_numpy().astype(np.float64); C["ult"] = None
        D = (c.x - self.x_rest)[C["kn"]] * C["w"][:, None]
        n = np.linalg.norm(D, axis=1); mx = float(self.p["calot_max_mm"]) * 1e-3
        D = D * np.minimum(1.0, mx / np.maximum(n, 1e-12))[:, None]
        if C["ult"] is not None and float(np.abs(D - C["ult"]).max()) < float(self.p["calot_umbral_mm"]) * 1e-3:
            return
        C["ult"] = D
        xh = C["xh0"].copy(); xh[C["idx"]] += D
        sv.xh.from_numpy(xh.astype(np.float32))
        nn = np.linalg.norm(D, axis=1)
        self.calot_desp_mm = float(nn.mean()) * 1000.0 if len(nn) else 0.0
        self.calot_desp_max_mm = max(self.calot_desp_max_mm, self.calot_desp_mm)

    def report(self):
        out = {"cistico_desp_max_mm": round(self.desp_max_mm, 1), "cistico_rectitud": round(self.rectitud(), 3),
               "cistico_rectitud0": round(self.cuerda0 / max(self.arco0, 1e-9), 3), "cistico_estiramiento_max": round(self.stretch_max, 3),
               "cistico_estiramiento_arista_max": round(self.stretch_arista_max, 3)}
        if self.calot is not None:
            out["calot_vertices"] = int(len(self.calot["idx"])); out["calot_desp_medio_max_mm"] = round(self.calot_desp_max_mm, 2)
        if self.tienda:
            out["tienda_coledoco"] = {"avisos": int(self.n_tienda), "s": round(self.tienda_s, 2)}
        return out
