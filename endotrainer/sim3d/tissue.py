"""Capa de interaccion sobre el solver XPBD: agarre con la pinza (estado de mordazas), traccion, desgarro por
estiramiento real del tet, disección roma con pinza abierta y energia (cauterio), sangrado y coagulacion, humo,
alertas 3D de proximidad, exposicion de ganglios, metricas e informe. Valores APROXIMADOS."""
import time
import numpy as np
from .scene import Scene, poly_dist
from .xpbd import XPBDSolver
from .fisica_perf import paso_solver, sync_fisica
from .timers import timers_cfg, event_dt, LEGACY_LIGATION_CAP_S, LEGACY_LIGATION_GAP_S
from . import interaccion as IT                     # 1.3.69: banderas de interaccion (apagadas = 1.3.68 bit a bit)

OPEN, CLOSED = "ABIERTA", "CERRADA"


def _lift_pausa(gc):
    """1.3.62 (Phys): grasp.lift_pausa_aviso (ON por defecto desde la 1.3.64, aprobado por Oswaldo). ON: la rampa de lift_m avanza solo mientras el estiramiento
    junto al agarre es <= tear.warn_stretch (el auto-levantado no lleva el tejido al desgarro sin que el usuario se mueva)."""
    return str(gc.get("lift_pausa_aviso", True)).strip().lower() in ("1", "true", "on", "yes", "si", "sí")


def _zones(spec):
    """G6: `mobilization` / `keep_fat` aceptan una zona (dict, forma antigua) o una lista de zonas etiquetadas."""
    if not spec:
        return []
    return [spec] if isinstance(spec, dict) else list(spec)


def _line_side(c, ln):
    """Máscara de los centroides al lado `craneal` (y menor) o `caudal` (y mayor) de la recta a-b en el plano (x, y),
    con un margen opcional en y (m). Sirve, p. ej., para la línea R4U (surco de Rouvière - base del S4)."""
    (ax, ay), (bx, by) = ln["a"], ln["b"]
    x = c[:, 0]
    if ln.get("recortar"):      # EndoPhys 11/11: fuera de [a, b] la frontera sigue en horizontal (y del extremo), no la recta prolongada
        x = np.clip(x, min(ax, bx), max(ax, bx))
    dx = bx - ax
    yl = ay + (x - ax) * ((by - ay) / dx if abs(dx) > 1e-12 else 0.0)    # a.x == b.x: sin pendiente (antes ZeroDivisionError)
    m = float(ln.get("margen_m", 0.0))
    return c[:, 1] <= yl - m if ln.get("lado", "craneal") == "craneal" else c[:, 1] >= yl + m
_FACES = [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)]   # caras exteriores (tet orientado det>0)


def _humo_soft(cfg):
    from .render_f6 import humo_soft_on
    return humo_soft_on(cfg)


class Tissue3D:
    contexto = ctx_contacto = None             # 1.3.44 (solo con el contexto encendido)
    vesicula = None                            # 1.3.67 F5 (solo con vesicula.on)
    acople = None                              # 1.3.72 (solo con vesicula.acople_cistico, perfil_172)

    def __init__(self, cfg, preset="media", substeps=None):
        from . import vaso_proc as VP              # 1.3.61 F2: OFF -> cfg intacto (mismo objeto)
        cfg = VP.preparar_cfg(cfg)
        self.cfg = cfg; self.timers = timers_cfg(cfg)
        t0 = time.perf_counter()
        self.scene = Scene(cfg, preset)
        self.solver = XPBDSolver(self.scene, cfg)
        self.ligatable = [s for s in self.scene.structures if s.get("ligate") and not s.get("critical")]
        self.build_s = time.perf_counter() - t0
        self.substeps = int(substeps or cfg["presets"][preset]["substeps"])
        sc = self.scene
        self.cent0 = sc.X[sc.T].mean(1)
        self.fat = sc.mat != 1                      # retirable: grasa y capas (pared); los ganglios/lesion no
        self.procedural = float(cfg.get("procedural_tex", 1.0))
        self.node_cols = []
        for n, nd in enumerate(cfg["nodes"]):
            c = np.asarray(nd["c"]); r = nd["r"]
            rr = max(r * 1.6, 0.75 * self.scene.spacing)
            col = self.fat & (np.linalg.norm(self.cent0[:, :2] - c[:2], axis=1) < rr) & (self.cent0[:, 2] > c[2])
            if col.sum() < 3:
                col = self.fat & (np.linalg.norm(self.cent0 - c, axis=1) < rr * 1.6) & (self.cent0[:, 2] > c[2] - r)
            if col.sum() < 3:   # malla muy gruesa: la grasa mas cercana por encima
                cand = np.nonzero(self.fat & (self.cent0[:, 2] > c[2] - r))[0]
                col = np.zeros(len(self.fat), bool); col[cand[np.argsort(np.linalg.norm(self.cent0[cand] - c, axis=1))[:3]]] = True
            self.node_cols.append(np.nonzero(col)[0])
        zone = cfg.get("mobilization")
        self.mobilization_tets = np.zeros(len(self.fat), bool)
        # G6: zonas de movilización etiquetadas (lista). Con una sola zona en dict la máscara es la de siempre.
        multi = isinstance(zone, list)
        self.mob_zones = [(z.get("label", f"zona {i + 1}"), self._zone_mask(z, fallback=multi), bool(z.get("cvs")), z.get("hud"))
                          for i, z in enumerate(_zones(zone))]
        for _, m, _, _ in self.mob_zones:
            self.mobilization_tets |= m
        # G7: zonas de grasa a preservar (limpiarlas penaliza; no bloquea)
        self.keep_zones = [(z.get("label", f"grasa a preservar {i + 1}"), self._zone_mask(z, fallback=False))
                           for i, z in enumerate(_zones(cfg.get("keep_fat")))]
        # 1.3.44: organos de contexto (solo con --contexto on: cfg["contexto_activo"]); apagado = ni un objeto nuevo
        self.contexto = self.ctx_contacto = None
        if cfg.get("contexto_activo") and cfg.get("contexto"):
            from .contexto import Contexto
            from .contexto_contacto import ContactoContexto
            self.contexto = Contexto(cfg, preset)
            self.ctx_contacto = ContactoContexto(self.contexto, cfg, self._event, self._banner)
        self.reset()

    def _zone_mask(self, z, fallback=True):
        """Tets de grasa con el centroide en la AABB [min, max] (y al lado pedido de `linea`, si la hay).
        fallback: malla muy gruesa (preset test) con <3 tets -> los 3 de grasa más cercanos al centro (como los ganglios)."""
        c = self.cent0; lo, hi = np.asarray(z["min"], float), np.asarray(z["max"], float)
        side = _line_side(c, z["linea"]) if z.get("linea") else np.ones(len(c), bool)
        m = self.fat & side & np.all((c >= lo) & (c <= hi), axis=1)
        if fallback and m.sum() < 3:
            ctr = (lo + hi) / 2; ctr[2] = min(ctr[2], float(c[self.fat, 2].max()))
            cand = np.nonzero(self.fat & side & ~m)[0]
            # EndoPhys (col 11/11): el respaldo no toma tets cuyo centroide esté a < difusión térmica (3 mm) de una crítica
            # (preset test: el respaldo cogía un tet a 0,56 mm de la placa y el cirujano ideal invadía)
            crit = [s for s in self.scene.structures if s.get("critical")]
            if crit and len(cand):
                dc = np.min([poly_dist(c[cand], s["pts"]) - s["radius"] for s in crit], axis=0)
                safe = cand[dc >= float(self.cfg["clear"]["thermal_spread_m"])]
                if len(safe) >= 3 - int(m.sum()):
                    cand = safe
            m = m.copy(); m[cand[np.argsort(np.linalg.norm(c[cand] - ctr, axis=1))[:3 - int(m.sum())]]] = True
        return m

    # ------------------------------------------------------------------ estado
    def reset(self):
        self.solver.reset()
        self.solver.asentar_home(self.substeps)          # 1.3.61 (Phys): ancla de home = reposo asentado (solo soporte)
        self.active = np.ones(self.scene.n_tets, bool)
        self.topo = 0; self._surf = None; self._surf_verts = None; self._pos = None
        self.jaw = {}; self.grab = {}           # mano -> dict(idx, t0, center)
        self._intent = {}; self.roma = None; self.blando_sueltas = 0; self.intenciones_canceladas = 0     # 1.3.69 (solo con banderas)
        self._cierre_t = {}                       # 1.3.71: momento del ultimo cierre por mano (solo vesicula.agarre_reintento_s)
        self.bleeds = []; self.smoke = np.zeros((0, 7), np.float32)   # x,y,z,vx,vy,vz,edad
        self.events = []; self.banner, self.banner_until = None, -1.0
        self.grasps, self.tears, self.tears_critical, self.thermal, self.contacts = 0, 0, 0, 0, 0
        self.thermal_tipo = {}                  # 1.3.45: energia_cerca_critica por tipo de critica (peso por tipo)
        self.max_stretch, self.cleared_fat, self.cautery_s = 1.0, 0, 0.0
        self.alert_levels, self.invasions, self._inside, self._last_alert = {}, 0, set(), {}
        self._last_clear = {}; self.t = 0.0; self.sim_ms = []; self._t_last = None
        self.exposed_at = {}
        self.vasos_ligados = {}; self._ligation_hold = {}
        self.vasos_proc = None
        from . import vaso_proc as VP              # 1.3.61 F2 (OFF por defecto: ningun objeto nuevo)
        if VP.vaso_proc_on(self.cfg):
            self.vasos_proc = VP.VasosProc(self, self.cfg)
        self.proxy = None                          # 1.3.70 (OFF por defecto: ningun objeto nuevo)
        _px = self.cfg.get("proxy")
        if isinstance(_px, dict) and _px.get("on"):
            from .v170 import ProxyContacto
            self.proxy = ProxyContacto(_px)
        self.fluido = None
        from . import sangrado_proc as SP          # 1.3.62 F3 (OFF por defecto: ningun objeto nuevo)
        if SP.activo(self.cfg):
            self.fluido = SP.FluidoProc(self, self.cfg)
        self.grapado = self.vloop = self.contra = None
        from . import grapado_proc as GP           # 1.3.64 F4: grapado/vessel_loop OFF (ningun objeto); contratraccion = metrica
        if GP.grapado_on(self.cfg):
            self.grapado = GP.GrapadoProc(self, self.cfg)
        if GP.loop_on(self.cfg) and self.vasos_proc is not None:
            self.vloop = GP.VesselLoop(self, self.cfg)
        if GP.contra_on(self.cfg):
            self.contra = GP.Contratraccion(self.cfg)
        self.vesicula = None
        self.lamina = None                         # 1.3.77 (peritoneo.lamina_calot, OFF)
        from . import vesicula as VS               # 1.3.67 F5: vesicula deformable (OFF por defecto: ningun objeto ni kernel)
        if VS.vesicula_on(self.cfg):
            try:
                self.vesicula = VS.Vesicula(self, self.cfg)
            except ValueError as e:                # procedimiento sin cadena 'vesicula'
                print("[aviso] vesicula.on ignorado:", e)
        self.cvs_at = None; self.cvs_blocked = 0; self._last_cvs_block = {}          # G5
        self.keep_fat_hits = 0; self._last_keep = {}                                  # G7
        self._reloj_sim = str((self.cfg.get("tear") or {}).get("reloj_sim", False)).strip().lower() in ("1", "true", "on", "yes", "si", "sí")
        self.p1 = None
        from . import practica_p1 as P1                # 1.3.68 (Anat P1/P2): modo tarea, alerta de traccion, lecho (OFF: ningun objeto)
        _fl1 = P1.activo(self.cfg)
        if _fl1:
            self.p1 = P1.PracticaP1(self, _fl1)
        self.acople = None
        from . import acople_cistico as AC             # 1.3.72 (OFF por defecto: ningun objeto ni llamada)
        if AC.activo(self):
            try:
                self.acople = AC.AcopleCistico(self)
            except ValueError as e:
                print("[aviso] vesicula.acople_cistico ignorado:", e)
        from . import lamina_calot as LC               # 1.3.77 (OFF por defecto: ningun objeto ni llamada)
        if LC.lamina_on(self.cfg) and self.vesicula is not None:
            try:
                self.lamina = LC.LaminaCalot(self, self.cfg)
            except Exception as e:                     # noqa
                print("[aviso] peritoneo.lamina_calot ignorado:", e)
        if getattr(self, "ctx_contacto", None) is not None:
            self.ctx_contacto.reset()
        ex = self.cfg.get("excision")
        self.ex = None if not ex else {"marked": set(), "full": set(), "margin_min": None, "close": 0, "deep": 0, "freed_t": None, "_last": -9.0}

    def _deactivate(self, tets):
        tets = np.asarray(tets, np.int64)
        tets = tets[self.active[tets]]
        if len(tets) == 0:
            return 0
        self.active[tets] = False
        self.solver.active.from_numpy(self.active.astype(np.int32))
        live = np.zeros(len(self.scene.X), bool); live[self.scene.T[self.active].ravel()] = True
        w = self.solver.w.to_numpy(); w[~live] = 0.0; self.solver.w.from_numpy(w)
        self.topo += 1; self._surf = None; self._surf_verts = None
        self.solver.home_desconectar(self.scene.T, self.active, local=self._home_local_on())     # 1.3.61 (Phys): cabos sueltos sin home
        return len(tets)

    def calentar(self):
        """1.3.64 (Phys): pre-calienta lo que el primer agarre / primera diseccion compilaria o construiria en pleno juego
        (kernels de from_numpy de active, w, grab, goff, sa/sb/sr; frontera rapida; centroides). No cambia el estado."""
        sv = self.solver
        for f in (sv.active, sv.w, sv.grab, sv.goff, sv.sa, sv.sb, sv.sr):
            f.from_numpy(f.to_numpy())
        self.surface(); self._surface_verts(); self._centroids()

    def _surface_verts(self):
        """1.3.42: vertices unicos de la superficie cacheados por topologia (evita np.unique en cada agarre/diseccion)."""
        sv = self._surf_verts
        if sv is None or sv[0] != self.topo:
            sv = self._surf_verts = (self.topo, np.unique(self.surface()))
        return sv[1]

    # ------------------------------------------------------------------ geometria
    def positions(self):
        if self._pos is None:
            sync_fisica(self)
            self._pos = self.solver.positions()
        return self._pos

    def _centroids(self):
        """Centroides de todos los tets con las posiciones de este paso; cache por identidad de positions()
        (antes se recalculaban por mano en _check_tear y en _clear_and_energy: ~10 ms cada vez en ultra, CPU)."""
        x = self.positions(); c = getattr(self, "_cent", None)
        if c is not None and c[0] is x:
            return c[1]
        cent = x[self.scene.T].mean(1); self._cent = (x, cent)
        return cent

    def surface(self):
        """(caras Fx3, vertices vivos) de la frontera de los tets activos; cache por version de topologia."""
        if self._surf is None and self._surf_rapida_on():
            self._surf = self._surface_rapida()
        if self._surf is None:
            T = self.scene.T[self.active]
            F = np.concatenate([T[:, list(f)] for f in _FACES])
            opp = np.concatenate([T[:, k] for k in range(4)])
            key = np.sort(F, axis=1)
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            b = cnt[inv.ravel()] == 1
            F, opp = F[b], opp[b]
            X = self.scene.X                     # orientar hacia fuera (lejos del 4o vertice) en reposo
            n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
            flip = (n * (X[opp] - X[F[:, 0]])).sum(1) > 0
            F[flip] = F[flip][:, [0, 2, 1]]
            self._surf = F.astype(np.int32)
        return self._surf

    # ------------------------------------------------------------------ F0-d: frontera rapida tras cada desgarro
    # surface() rehacia np.unique(axis=0) sobre las 4 caras de TODOS los tets activos en cada cambio de topologia
    # (~47-50 ms en el box, ~150-180 ms en el Ryzen 5 2500U de Oswaldo: los picos de cpu_sombra, primer usuario del
    # frame). Las caras de todos los tets (orden cara-mayor como el original), su orientacion (depende solo de X en
    # reposo) y un id entero por cara sin orientar se calculan UNA vez; cada reconstruccion es un bincount de los ids de
    # los tets activos + una mascara. Mismas caras, mismo orden, misma orientacion -> mismo array (test bit a bit).
    # Kill switch: render_d.superficie_rapida: off vuelve al np.unique de v1.3.29.
    def _surf_rapida_on(self):
        rd = self.cfg.get("render_d") or {}
        v = rd.get("superficie_rapida", True) if isinstance(rd, dict) else True
        return not (v is False or str(v).strip().lower() in ("off", "false", "0", "no"))

    def _surface_prep(self):
        pre = getattr(self, "_surf_pre", None)
        if pre is None:
            T = self.scene.T; nT = len(T)
            F = np.concatenate([T[:, list(f)] for f in _FACES])
            opp = np.concatenate([T[:, k] for k in range(4)])
            X = self.scene.X
            n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
            flip = (n * (X[opp] - X[F[:, 0]])).sum(1) > 0
            F[flip] = F[flip][:, [0, 2, 1]]
            key = np.sort(F, axis=1).astype(np.int64); nv = np.int64(len(X))
            _, fid = np.unique((key[:, 0] * nv + key[:, 1]) * nv + key[:, 2], return_inverse=True)
            pre = self._surf_pre = (F.astype(np.int32), fid.ravel().astype(np.int64), np.tile(np.arange(nT), 4), int(fid.max()) + 1)
        return pre

    def _surface_rapida(self):
        F, fid, tet, nk = self._surface_prep()
        act = self.active[tet]
        cnt = np.bincount(fid[act], minlength=nk)
        return np.ascontiguousarray(F[act & (cnt[fid] == 1)])

    def _surface_ref(self):
        """Camino de v1.3.29 (np.unique axis=0), para tests y el kill switch."""
        old = self._surf; self._surf = None
        try:
            rd = self.cfg.get("render_d"); self.cfg["render_d"] = {**(rd if isinstance(rd, dict) else {}), "superficie_rapida": "off"}
            return self.surface()
        finally:
            if rd is None:
                self.cfg.pop("render_d", None)
            else:
                self.cfg["render_d"] = rd
            self._surf = old

    def _heightmap(self, g=72):
        """Altura maxima de la superficie por celda (g x g). Cache por posiciones (cambian en cada paso) y topologia:
        con dos pinzas se construia dos veces por frame (~2-5 ms cada una en CPU)."""
        x = self.positions(); c = getattr(self, "_hm", None)
        if c is not None and c[0] is x and c[1] == self.topo:
            return c[2]
        F = self.surface()
        # se rasterizan los triangulos de superficie (muestras baricentricas): los huecos de diseccion quedan abiertos
        # tambien en mallas gruesas (antes: maximo por vertice -> el borde "tapaba" el hueco)
        bc = np.array([(a, b, 1 - a - b) for a in np.linspace(0, 1, 5) for b in np.linspace(0, 1, 5) if a + b <= 1.0001])
        # matmul (BLAS) en vez de einsum sin optimizar: mismo resultado, ~10x mas rapido (ultra: 14,4 -> 1,5 ms en CPU del box)
        T3 = x[F]; P = np.matmul(bc, T3).reshape(-1, 3)
        W, H = self.cfg["field_m"]
        ix = np.clip((P[:, 0] / W * g).astype(int), 0, g - 1); iy = np.clip((P[:, 1] / H * g).astype(int), 0, g - 1)
        hm = np.full((g, g), -1.0); np.maximum.at(hm, (ix, iy), P[:, 2])
        for _ in range(8):   # mallas gruesas: rellenar celdas vacias con el maximo de las vecinas
            e = hm < 0
            if not e.any():
                break
            pad = np.pad(hm, 1, constant_values=-1.0)
            nb = np.max([pad[1 + a:g + 1 + a, 1 + b:g + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], axis=0)
            hm[e] = nb[e]
        self._hm = (x, self.topo, hm)
        return hm

    # ------------------------------------------------------------------ F0-c: alturas por celda sin heightmap completo
    # El heightmap completo (rasterizar ~15 muestras x todos los triangulos + 8 pasadas de relleno) se reconstruia tras
    # cada paso solo para leer la celda bajo cada punta (sombra analitica) y las celdas del rayo de las puntas.
    # height_cells() da EXACTAMENTE el mismo valor que _heightmap()[ix, iy] calculando solo una subrejilla: el relleno
    # de huecos es una dilatacion 3x3 de a lo sumo HM_FILL_IT pasadas, asi que una celda solo depende de las de
    # distancia <= HM_FILL_IT; con un margen HM_FILL_IT+1 el error del borde artificial nunca llega a la caja pedida.
    # Mismas muestras (np.matmul por triangulo, mismas bc), mismo maximo y mismo relleno -> mismo float.
    # Kill switch: render_d.sombra_celdas: off (config.yaml) vuelve al heightmap completo. Opcion D, F0-c.
    HM_G = 72
    HM_FILL_IT = 8

    def _celdas_on(self):
        rd = self.cfg.get("render_d") or {}
        v = rd.get("sombra_celdas", True) if isinstance(rd, dict) else True
        return not (v is False or str(v).strip().lower() in ("off", "false", "0", "no"))

    @staticmethod
    def _hm_bc():
        bc = Tissue3D.__dict__.get("_BC")
        if bc is None:
            bc = np.array([(a, b, 1 - a - b) for a in np.linspace(0, 1, 5) for b in np.linspace(0, 1, 5) if a + b <= 1.0001])
            Tissue3D._BC = bc
        return bc

    def _hm_raster(self, x, a0, a1, b0, b1, g):
        """Rasterizado (maximo de las muestras, sin relleno) de la caja [a0..a1] x [b0..b1] de _heightmap(): solo los
        triangulos que pueden caer en ella, mismas muestras y mismo calculo de celda."""
        F = self.surface(); W, H = self.cfg["field_m"]
        vc = getattr(self, "_hm_vc", None)
        # caja de celdas de cada triangulo (una vez por paso). 1.3.34: la cache tambien depende de F (antes solo de
        # posiciones y topologia: si surface() devolvia otra malla en el mismo paso, sel tenia el tamano de la vieja)
        if vc is None or vc[0] is not x or vc[1] != self.topo or len(vc[2]) != len(F) or vc[6] is not F:
            vx = np.clip((x[:, 0] / W * g).astype(int), 0, g - 1); vy = np.clip((x[:, 1] / H * g).astype(int), 0, g - 1)
            ft = getattr(self, "_hm_ft", None)
            if ft is None or ft[0] is not F:
                ft = self._hm_ft = (F, np.ascontiguousarray(F.T))
            a, b = vx[ft[1]], vy[ft[1]]          # (3, nF): min/max por columnas (~10x mas rapido que .min(1))
            vc = self._hm_vc = (x, self.topo, np.minimum(np.minimum(a[0], a[1]), a[2]), np.maximum(np.maximum(a[0], a[1]), a[2]),
                                np.minimum(np.minimum(b[0], b[1]), b[2]), np.maximum(np.maximum(b[0], b[1]), b[2]), F)
        _, _, fx0, fx1, fy0, fy1, _ = vc
        # muestra baricentrica: su celda esta entre las de sus vertices (+-1 por redondeo)
        sel = (fx1 >= a0 - 1) & (fx0 <= a1 + 1) & (fy1 >= b0 - 1) & (fy0 <= b1 + 1)
        T3 = x[F[sel]]; P = np.matmul(self._hm_bc(), T3).reshape(-1, 3)
        ix = np.clip((P[:, 0] / W * g).astype(int), 0, g - 1); iy = np.clip((P[:, 1] / H * g).astype(int), 0, g - 1)
        m = (ix >= a0) & (ix <= a1) & (iy >= b0) & (iy <= b1)
        hm = np.full((a1 - a0 + 1, b1 - b0 + 1), -1.0); np.maximum.at(hm, (ix[m] - a0, iy[m] - b0), P[m, 2])
        return hm

    def _hm_sub(self, x, i0, i1, j0, j1, g):
        """Subrejilla exacta: valores de _heightmap() en la caja [i0..i1] x [j0..j1] (inclusive).
        1) solo la caja: si ninguna celda quedo vacia, el relleno no la toca (solo cambia celdas vacias) -> exacto ya.
        2) si hay huecos: caja + margen HM_FILL_IT+1 y el mismo relleno 3x3 (el borde artificial no llega a la caja)."""
        hm = self._hm_raster(x, i0, i1, j0, j1, g)
        if (hm >= 0).all():
            return hm
        R = self.HM_FILL_IT + 1
        a0, a1, b0, b1 = max(0, i0 - R), min(g - 1, i1 + R), max(0, j0 - R), min(g - 1, j1 + R)
        hm = self._hm_raster(x, a0, a1, b0, b1, g); n0, n1 = hm.shape
        pad = np.full((n0 + 2, n1 + 2), -1.0); nb = np.empty((n0, n1))
        for _ in range(self.HM_FILL_IT):   # mismo relleno que _heightmap (bordes reales de la rejilla = -1 igual)
            e = hm < 0
            if not e.any():
                break
            pad[1:-1, 1:-1] = hm           # maximo 3x3 con np.maximum encadenado: el max es exacto (sin NaN) -> mismos floats
            np.maximum(pad[:-2, :-2], pad[:-2, 1:-1], out=nb)
            for a_, b_ in ((0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
                np.maximum(nb, pad[a_:a_ + n0, b_:b_ + n1], out=nb)
            if not (nb[e] >= 0).any():      # ninguna celda vacia se llena: las pasadas siguientes tampoco cambian nada
                break
            hm[e] = nb[e]
        return hm[i0 - a0:i1 - a0 + 1, j0 - b0:j1 - b0 + 1]

    def height_cells(self, ix, iy, g=72):
        """Alturas de _heightmap(g)[ix, iy] (arrays de indices validos) sin construir el mapa completo; cache por paso."""
        ix = np.asarray(ix, int); iy = np.asarray(iy, int)
        x = self.positions(); c = getattr(self, "_hm", None)
        if (c is not None and c[0] is x and c[1] == self.topo and c[2].shape[0] == g) or not self._celdas_on():
            return self._heightmap(g)[ix, iy]
        k = getattr(self, "_hmk", None)
        if k is None or k[0] is not x or k[1] != self.topo or k[2].shape[0] != g:
            k = self._hmk = (x, self.topo, np.full((g, g), np.nan))
        known = k[2]
        miss = np.isnan(known[ix, iy])
        if miss.any():
            i0, i1, j0, j1 = int(ix[miss].min()), int(ix[miss].max()), int(iy[miss].min()), int(iy[miss].max())
            known[i0:i1 + 1, j0:j1 + 1] = self._hm_sub(x, i0, i1, j0, j1, g)
        return known[ix, iy]

    # ------------------------------------------------------------------ 1.3.34 (perf 1.3)
    # POR DEFECTO surface_point sigue siendo el heightfield de v1.3.33 (mismo punto bit a bit; agarre, profundidad y
    # tests de referencia dependen de ese punto exacto); la marcha solo calcula los pasos que pueden decidir el
    # resultado (_surface_point_celdas). EXPERIMENTAL (fisica_perf.ray_mt: on, OFF por defecto): surface_point =
    # interseccion rayo-triangulo (Moller-Trumbore, geom.ray_triangles, el mismo de anastomosis) contra
    # los triangulos de superficie, con prefiltro AABB: el rayo se recorta a la franja z [zmin, zmax] del tejido y solo
    # se prueban los triangulos cuya caja toca la caja de ese tramo (cajas por paso de fisica, una vez). Sustituye al
    # heightfield 72x72 + marcha de 0,5 mm (v1.3.33): el punto es la superficie real (sin el cuantizado de 0,5 mm ni la
    # altura maxima por celda); diferencia tipica < 1 mm (ver tests/test_surface_point_mt.py). Sin impacto: el mismo
    # suelo z < 0 que antes (primer paso de 0,5 mm bajo z = 0) o None.
    RAY_STEP = 0.0005

    def _home_local_on(self):
        v = self.__dict__.get("_homeloc")
        if v is None:
            from .fisica_perf import fp_on
            v = self._homeloc = fp_on(self.cfg, "home_local")      # 1.3.71 (OFF)
        return v

    def _ray_mt_on(self):
        v = self.__dict__.get("_raymt")
        if v is None:
            from .fisica_perf import fp_on
            v = self._raymt = fp_on(self.cfg, "ray_mt")
        return v

    def _tri_boxes(self):
        """Cajas xy de los triangulos de superficie (min/max por columnas de F.T, sin reunir A/B/C de todos) y franja z
        del tejido; cache por posiciones (cambian cada paso: las dos puntas comparten) y topologia."""
        x = self.positions(); c = self.__dict__.get("_tbx")
        if c is not None and c[0] is x and c[1] == self.topo:
            return c[2]
        F = self.surface(); ft = self.__dict__.get("_tbx_ft")
        if ft is None or ft[0] is not F:
            ft = self._tbx_ft = (F, np.ascontiguousarray(F.T))
        bx = []
        for k in (0, 1):
            a = x[:, k][ft[1]]
            bx += [np.minimum(np.minimum(a[0], a[1]), a[2]), np.maximum(np.maximum(a[0], a[1]), a[2])]
        z = x[:, 2]
        v = (F, *bx, float(z.min()) if len(z) else 0.0, float(z.max()) if len(z) else -1.0)
        self._tbx = (x, self.topo, v)
        return v

    def _surface_point_mt(self, origin, direction, max_t=1.0):
        o = np.asarray(origin, float); d = np.asarray(direction, float); d = d / np.linalg.norm(d)
        step = self.RAY_STEP; n = int(max_t / step)
        # suelo (igual que el heightfield): primer paso k con z < 0, si cae dentro de los n pasos
        k_floor = None
        if o[2] < 0:
            k_floor = 0
        elif d[2] < 0:
            kf = int(np.floor(-o[2] / d[2] / step)) + 1
            while kf > 0 and o[2] + d[2] * ((kf - 1) * step) < 0:   # redondeo: primer k con z < 0 exacto
                kf -= 1
            while o[2] + d[2] * (kf * step) >= 0:
                kf += 1
            k_floor = kf if kf < n else None
        t_end = (n - 1) * step if k_floor is None else k_floor * step
        F, lox, hix, loy, hiy, zmin, zmax = self._tri_boxes()
        hit_t = None
        if len(F) and t_end > 0:
            # tramo del rayo dentro de la franja z del tejido (+1e-6 m)
            t0, t1 = 0.0, t_end
            if abs(d[2]) > 1e-12:
                ta, tb = (zmin - 1e-6 - o[2]) / d[2], (zmax + 1e-6 - o[2]) / d[2]
                t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
            elif not (zmin - 1e-6 <= o[2] <= zmax + 1e-6):
                t1 = -1.0
            if t1 >= t0:
                p0, p1 = o + d * t0, o + d * t1
                blo = np.minimum(p0, p1) - 1e-6; bhi = np.maximum(p0, p1) + 1e-6
                sel = np.nonzero((hix >= blo[0]) & (lox <= bhi[0]) & (hiy >= blo[1]) & (loy <= bhi[1]))[0]
                if len(sel):
                    from .geom import ray_triangles
                    x = self.positions(); Fs = F[sel]
                    t, _ = ray_triangles(o, d, x[Fs[:, 0]], x[Fs[:, 1]], x[Fs[:, 2]])
                    if t is not None and t <= t_end:
                        hit_t = t
        if hit_t is not None:
            return o + d * hit_t
        if k_floor is not None:
            return o + d * (k_floor * step)
        return None

    def surface_point(self, origin, direction, max_t=1.0):
        """Rayo -> primer punto de la superficie (heightfield 72x72 + marcha de 0,5 mm, mismo punto que v1.3.33).
        None si no corta. fisica_perf.ray_mt: on (EXPERIMENTAL, off por defecto) usa la interseccion exacta con la malla."""
        if self._ray_mt_on():
            return self._surface_point_mt(origin, direction, max_t)
        return self._surface_point_hf(origin, direction, max_t)

    def _surface_point_hf(self, origin, direction, max_t=1.0):
        """Camino de v1.3.33 (fisica_perf.ray_mt: off y referencia de los tests): heightfield 72x72 de la superficie
        + marcha de 0,5 mm. None si no corta."""
        x = self.positions(); c = getattr(self, "_hm", None)
        if self._celdas_on() and not (c is not None and c[0] is x and c[1] == self.topo):
            return self._surface_point_celdas(origin, direction, max_t)
        hm = self._heightmap()
        W, H = self.cfg["field_m"]; g = hm.shape[0]
        o = np.asarray(origin, float); d = np.asarray(direction, float); d = d / np.linalg.norm(d)
        step = 0.0005
        # mismo recorrido que el bucle de pasos de 0.5 mm, vectorizado (primer k que toca superficie o z < 0)
        k = np.arange(int(max_t / step)); P = o[None] + d[None] * (k * step)[:, None]
        inside = (P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)
        hz = np.full(len(k), -1.0)
        hz[inside] = hm[(P[inside, 0] / W * g).astype(int), (P[inside, 1] / H * g).astype(int)]
        hit = (inside & (hz >= 0) & (P[:, 2] <= hz)) | (P[:, 2] < 0)
        i = int(np.argmax(hit))
        return P[i] if hit[i] else None

    def _surface_point_celdas(self, origin, direction, max_t=1.0, chunk=32):
        """Igual que _surface_point_hf (mismo punto, bit a bit) evaluando solo las celdas que el rayo puede tocar, en orden
        y por tramos, hasta el primer impacto. Un paso por encima de la z maxima del tejido nunca impacta (hz <= z max
        de las muestras; margen 1e-6 m) y fuera del campo solo cuenta z < 0, como en el original."""
        W, H = self.cfg["field_m"]; g = self.HM_G
        o = np.asarray(origin, float); d = np.asarray(direction, float); d = d / np.linalg.norm(d)
        step = 0.0005
        n = int(max_t / step)
        zmax = float(np.max(self.positions()[:, 2])) + 1e-6
        # 1.3.34 (perf 1.3): solo los pasos que pueden decidir el resultado. Con zmax > 0, un paso con z > zmax ni
        # impacta (hz <= zmax) ni es z < 0; y tras el primer z < 0 ya no se mira nada. Se calculan solo los k del
        # tramo [k0, k1) (+-3 pasos de margen); cada P[k] es la misma expresion que antes -> mismo punto, bit a bit.
        k0, k1 = 0, n
        if zmax > 0:
            if d[2] < 0:
                k0 = min(n, max(0, int(np.floor((zmax - o[2]) / (d[2] * step))) - 3)) if o[2] > zmax else 0
                k1 = min(n, max(0, int(np.ceil(-o[2] / (d[2] * step))) + 3))
            elif o[2] > zmax:                  # sube o en horizontal por encima del tejido: nunca impacta ni baja de 0
                return None
        k = np.arange(k0, k1); P = o[None] + d[None] * (k * step)[:, None]
        if k1 < n and not (len(P) and P[-1, 2] < 0):   # margen insuficiente (no deberia pasar): camino completo
            k = np.arange(n); P = o[None] + d[None] * (k * step)[:, None]
        inside = (P[:, 0] >= 0) & (P[:, 0] < W) & (P[:, 1] >= 0) & (P[:, 1] < H)
        neg = P[:, 2] < 0
        i_neg = int(np.argmax(neg)) if neg.any() else len(k)
        cand = np.nonzero(inside[:i_neg] & (P[:i_neg, 2] <= zmax))[0]
        for s0 in range(0, len(cand), chunk):
            idx = cand[s0:s0 + chunk]
            hz = self.height_cells((P[idx, 0] / W * g).astype(int), (P[idx, 1] / H * g).astype(int), g)
            hit = (hz >= 0) & (P[idx, 2] <= hz)
            if hit.any():
                return P[idx[int(np.argmax(hit))]]
        return P[i_neg] if i_neg < len(k) else None

    def structure_distances(self, p):
        """{nombre: distancia (m) de p a la pared de la estructura}"""
        if self._dist_vec_on():
            return self._structure_distances_vec(p)
        p = np.asarray(p, float)[None]
        return {s["name"]: float(poly_dist(p, s["pts"])[0] - s["radius"]) for s in self.scene.structures}

    def _dist_vec_on(self):
        v = self.__dict__.get("_dvec")
        if v is None:
            from .fisica_perf import fp_on
            v = self._dvec = fp_on(self.cfg, "dist_vec")
        return v

    def _dist_prep(self):
        """G: por estructura, A (S,3), AB (S,3) y denominadores con la MISMA expresion escalar que seg_dist.
        Se rehace si cambia algun s['pts'] (no ocurre tras construir la escena, pero no se asume)."""
        key = tuple(id(s["pts"]) for s in self.scene.structures)
        pre = self.__dict__.get("_dpre")
        if pre is None or pre[0] != key:
            items = []
            for s in self.scene.structures:
                P = np.asarray(s["pts"], float)
                A = np.ascontiguousarray(P[:-1]); AB = np.ascontiguousarray(P[1:] - P[:-1])
                den = np.array([max(float(AB[i] @ AB[i]), 1e-12) for i in range(len(AB))])
                items.append((s["name"], s["radius"], A, AB, AB[:, :, None], den))
            pre = self._dpre = (key, items)
        return pre[1]

    def _structure_distances_vec(self, p):
        """G (dist_vec): todos los segmentos de cada estructura a la vez. Mismas operaciones IEEE que poly_dist/
        seg_dist: el producto escalar va por matmul apilado ((S,1,3) @ (S,3,1)), que numpy resuelve con el mismo
        nucleo que el (1,3) @ (3,) de seg_dist (comprobado bit a bit en la caja; einsum o sum(1) NO coinciden)."""
        p = np.asarray(p, float)[None]
        out = {}
        for name, rad, A, AB, AB3, den in self._dist_prep():
            PA = p - A
            t = np.clip(np.matmul(PA[:, None, :], AB3)[:, 0, 0] / den, 0, 1)
            d = np.linalg.norm(p - (A + t[:, None] * AB), axis=1)
            out[name] = float(np.min(d) - rad)
        return out

    def nearest_critical(self, p):
        d = {s["name"]: v for s, v in zip(self.scene.structures, self.structure_distances(p).values()) if s.get("critical")}
        if not d:
            return None, 1e9
        k = min(d, key=d.get); return k, d[k]

    def _criticals_within(self, p, r):
        """Nombres de las críticas con la pared a < r de p (más cercana primero); para el evento con alertas_por_mano."""
        d = [(v, s["name"]) for s, v in zip(self.scene.structures, self.structure_distances(p).values()) if s.get("critical") and v < r]
        return [n for _, n in sorted(d)]

    # ------------------------------------------------------------------ paso
    def step(self, dt, tools, now=None):
        """tools: {mano: {"pos": xyz punta (m) o None, "jaw": ABIERTA|CERRADA|None, "cautery": bool}}"""
        now = self.t + dt if now is None else now
        self.t = now
        self._dt_paso = float(dt)
        self._t_sim = getattr(self, "_t_sim", 0.0) + float(dt)     # 1.3.74 (Phys P1-1): reloj de simulacion
        tdt = event_dt(self.timers, dt, now, self._t_last); self._t_last = now   # temporizadores de eventos (no el solver)
        cfg = self.cfg; gc = cfg["grasp"]
        if self.fluido is not None:                     # 1.3.62 F3: la canula (rol succion) no agarra ni da energia
            tools = self.fluido.preparar(tools)
        if self.proxy is not None:                      # 1.3.70: p_tool = p_raw empujada fuera de criticas/organos (agarre, diseccion y energia usan p_tool)
            tools = self.proxy.aplicar(self, tools)
        if self.grapado is not None:                    # 1.3.64 F4: la engrapadora comprime (GrapadoProc), no agarra ni diseca
            tools = {h: ({**tl, "pos": None} if tl.get("role") == "engrapadora" else tl) for h, tl in tools.items()}
        x = self.positions()
        tips = [None, None]; tr = [0.0, 0.0]; owners = [None, None]
        for h, (hand, tl) in self._slots(tools):
            p, jaw = tl.get("pos"), tl.get("jaw"); owners[h] = hand
            prev = self.jaw.get(hand)
            if p is not None:
                p = np.asarray(p, float)
                rs_ = self.vesicula.reintento_s() if self.vesicula is not None else 0.0
                if rs_ > 0.0:                          # 1.3.71 (OFF): ventana corta para agarrar la vesicula mientras sigues cerrando
                    if prev == OPEN and jaw == CLOSED:
                        self._cierre_t[hand] = now
                    elif prev == CLOSED and jaw == CLOSED and hand not in self.grab and not self.vesicula.tiene_agarre(hand) \
                            and now - self._cierre_t.get(hand, -1e9) <= rs_ and self.vesicula.try_grasp(hand, p, now):
                        self._intent.pop(hand, None)
                if prev == OPEN and jaw == CLOSED and not (self.vesicula is not None and self.vesicula.try_grasp(hand, p, now)):
                    if IT.flag(gc, "intencion"):               # 1.3.69: agarra solo si la mordaza sigue cerrada intencion_s
                        self._intent[hand] = {"t0": now, "p": p.copy()}
                    elif IT.es_blando(gc, tl):
                        self._try_grasp(hand, h, p, x, now, blando=True)
                    else:
                        self._try_grasp(hand, h, p, x, now)        # 1.3.67 F5: la vesicula (fondo / Hartmann) agarra primero
                if self._intent and hand in self._intent:
                    IT.intencion_paso(self, hand, h, p, jaw, now, x, IT.es_blando(gc, tl))
                if jaw == OPEN and self.vesicula is not None and self.vesicula.tiene_agarre(hand):
                    self.vesicula.soltar(hand)
                if jaw == OPEN and hand in self.grab:
                    self._release(hand)
                if hand in self.grab:
                    g = self.grab[hand]
                    if _lift_pausa(gc):         # 1.3.62 (Phys, OFF): el auto-levantado se pausa con traccion > warn_stretch
                        if g.get("m", 1.0) <= cfg["tear"]["warn_stretch"]:
                            g["lift_a"] = min(1.0, g.get("lift_a", 0.0) + dt / gc["lift_time"])
                        a = g.get("lift_a", 0.0)
                    else:
                        a = min(1.0, (now - g["t0"]) / gc["lift_time"])
                    tips[h] = p + np.array([0, 0, gc["lift_m"] * a]) - g["anchor"] + g["center"]
                    if IT.flag(gc, "correa"):         # 1.3.69: el objetivo del agarre avanza como mucho correa_mm por paso
                        tips[h] = IT.correa(g, tips[h], gc, g.get("m", 1.0), cfg["tear"]["warn_stretch"])
                else:
                    tips[h] = p; tr[h] = 0.0012   # la punta empuja el tejido (radio de mordaza)
                if self.vasos_proc is None or self.vasos_proc.legacy:      # 1.3.61: vaso_proc.legacy
                    self._ligate(hand, p, bool(tl.get("cautery")), now, tdt)
                th0 = self.thermal
                self._clear_and_energy(hand, p, jaw, bool(tl.get("cautery")), now, dt, tl)
                pr_ = p if tl.get("pos_raw") is None else np.asarray(tl["pos_raw"], float)   # 1.3.70: alertas y contacto del contexto (puntaje) miden la punta CRUDA
                self._alerts(hand, pr_, now)
                if self.ctx_contacto is not None:
                    self._contexto(hand, pr_, bool(tl.get("cautery")), now, self.thermal > th0)
            else:
                if self.ctx_contacto is not None:
                    self.ctx_contacto.salir(hand)
                if hand in self.grab:
                    self._release(hand)
                self._intent.pop(hand, None)
            self.jaw[hand] = jaw if p is not None else None
        for hand in list(self.jaw):
            if hand not in tools:
                self._intent.pop(hand, None)
                if self.ctx_contacto is not None:
                    self.ctx_contacto.salir(hand)
                if hand in self.grab:
                    self._release(hand)
                self.jaw[hand] = None
        for hand in list(self._ligation_hold):
            if hand not in tools or tools[hand].get("pos") is None:
                self._ligation_hold.pop(hand, None)
        if self.vloop is not None:                      # 1.3.64 F4: vessel loop (mueve el vaso vivo antes de escribir sa/sb)
            self.vloop.update(now, tools, dt)
        if self.acople is not None:                     # 1.3.72 (OFF): el cistico sigue al cuello (cuadro anterior)
            self.acople.cistico(now, dt)
        if self.vasos_proc is not None:                 # 1.3.61 F2: vasos vivos (escribe sa/sb/sr antes del solver)
            self.vasos_proc.update(now, tools, dt)
        if self.vesicula is not None:                   # 1.3.67 F5: vesicula (lee sa/sb/sr despues de los vasos vivos)
            self.vesicula.update(now, tools, dt)
        if self.acople is not None:                     # 1.3.72 (OFF): grasa del Calot y tienda del coledoco
            self.acople.update(now, dt)
        if self.p1 is not None:                         # 1.3.68: practica P1 (lee la vesicula y los vasos)
            self.p1.update(now, tools, dt)
        paso_solver(self, dt, tips, tr, owners)          # sim_ms (con solape_gpu: al sincronizar)
        if self.lamina is not None:                     # 1.3.77 (OFF): lamina peritoneal; solo lee tejido y vesicula
            self.lamina.paso(dt)
        if self.grab:
            self._check_tear(now)
        if self.contra is not None:                     # 1.3.64 F4: metrica de contratraccion (solo lee)
            self.contra.update(self, tools)
        self._smoke_step(tdt)
        if self.fluido is not None:                     # 1.3.62 F3: sangre, charco, succion e irrigacion
            self.fluido.update(now, dt)
        self._exposure(now)
        if self.cfg.get("cvs_gate") and self.cvs_at is None:
            self.cvs_ok(now)
        if now > self.banner_until:
            self.banner = None

    def _slots(self, tools):
        """[(ranura del solver, (mano, tool))] para como mucho 2 manos.
        Una mano que esta agarrando conserva la ranura con la que agarro (sus particulas tienen grab = h + 1);
        las demas ocupan las ranuras libres en orden alfabetico (= asignacion de siempre si no hay conflicto).
        Antes la ranura era el orden alfabetico de las manos PRESENTES: si la izquierda agarraba sola (0) y
        entraba la derecha, la derecha pasaba a 0 y el tejido agarrado seguia a la punta derecha."""
        items = sorted(tools.items())[:2]
        out, used = [], set()
        for hand, tl in items:
            g = self.grab.get(hand)
            if g is not None and g.get("h") in (0, 1) and g["h"] not in used:
                out.append((g["h"], (hand, tl))); used.add(g["h"])
        free = [k for k in (0, 1) if k not in used]
        for hand, tl in items:
            if not any(o[1][0] == hand for o in out):
                out.append((free.pop(0), (hand, tl)))
        return sorted(out, key=lambda o: o[0])

    def _try_grasp(self, hand, h, p, x, now, blando=False):
        gc = self.cfg["grasp"]
        if blando:                       # 1.3.69: agarre suave del Maryland (menos particulas)
            gc = IT.gc_blando(gc)
        vs = self._surface_verts(); d = np.linalg.norm(x[vs] - p, axis=1)
        sel = vs[np.argsort(d)[:gc["max_particles"]]]; sel = sel[np.linalg.norm(x[sel] - p, axis=1) < max(gc["radius"], 0.75 * self.scene.spacing)]
        w = self.solver.w.to_numpy(); sel = sel[w[sel] > 0]
        if len(sel) == 0:
            return
        self.grasps += 1
        if getattr(self.solver, "rel_on", False):
            self.solver.soltar_clear(sel)            # 1.3.63 (Phys): solo las del nuevo agarre
        grab = self.solver.grab.to_numpy(); goff = self.solver.goff.to_numpy()
        center = x[sel].mean(0)
        grab[sel] = h + 1; goff[sel] = x[sel] - center
        self.solver.grab.from_numpy(grab); self.solver.goff.from_numpy(goff.astype(np.float32))
        self.grab[hand] = {"pre": dict(zip(sel.tolist(), x[sel].copy())), "idx": sel, "t0": now, "center": center, "anchor": p.copy(), "h": h}
        if blando:
            self.grab[hand]["blando"] = True
        if getattr(self, "fx", None) is not None:
            self.fx.grasp_ok(center, now, hand)   # 1.3.51: anillo cian-azul de pinzado correcto
        name, dist = self.nearest_critical(center)
        if dist < self.cfg["tear"]["near_structure_m"]:
            self._event("agarre_sobre_critica", now, estructura=name, dist_mm=round(dist * 1000, 1))
            self._banner(f"PINZA SOBRE ESTRUCTURA CRÍTICA: {name}", now)

    def _release(self, hand, boost=True):
        g = self.grab.pop(hand)
        grab = self.solver.grab.to_numpy(); grab[g["idx"]] = 0; self.solver.grab.from_numpy(grab)
        if boost and getattr(self.solver, "rel_on", False):      # 1.3.60 F1b: retorno viscoelastico (no tras desgarro)
            self.solver.soltar_ramp(g["idx"], [g["pre"][int(i)] for i in g["idx"]])

    def _check_tear(self, now):
        sync_fisica(self)
        tc = self.cfg["tear"]
        st = self.solver.stretch.to_numpy(); st[~self.active] = 1.0
        self.last_stretch = st                 # 1.3.51: mapa de tension (render) y metricas uniformes
        x = self.positions()
        for hand, g in list(self.grab.items()):
            c = x[g["idx"]].mean(0)
            cand = g.get("cand_tear")
            if cand is None:                    # 1.3.63 (Phys): tets a <= 4r + margen, una vez al agarrar
                cent = self._centroids()
                cand = np.nonzero(np.linalg.norm(cent - c, axis=1) < 4 * tc["radius"] + 0.02)[0]; g["cand_tear"] = cand
            cc = x[self.scene.T[cand]].mean(1)
            nc = np.linalg.norm(cc - c, axis=1) < 4 * tc["radius"]
            m = float(st[cand[nc]].max()) if nc.any() else 1.0
            if tc.get("stretch_capa") and nc.any():          # 1.3.68 (OFF): la lamina (mat >= 2) se desgarra con un stretch menor
                sel_ = cand[nc]; lay_ = self.scene.mat[sel_] >= 2
                if lay_.any():
                    s_ = st[sel_]
                    s_ = np.where(lay_, 1.0 + (s_ - 1.0) * (float(tc["stretch"]) - 1.0) / max(1e-6, float(tc["stretch_capa"]) - 1.0), s_)
                    m = float(s_.max())
            g["m"] = m                          # 1.3.62: ultimo estiramiento junto al agarre (lift_pausa_aviso)
            self.max_stretch = max(self.max_stretch, m)
            fx = getattr(self, "fx", None)
            if fx is not None and IT.flag(self.cfg["grasp"], "marcador"):    # 1.3.69: anillo persistente sobre el tejido (color = estiramiento previsto)
                IT.marcador(fx, g, c, m, now, hand, self.cfg["grasp"], tc)
            if g.get("blando") and IT.blando_suelta(self, hand, g, m, now):  # 1.3.69: el Maryland suelta en vez de desgarrar
                continue
            if fx is not None and m > tc["warn_stretch"]:
                fx.force(c, now, hand)          # 1.3.51: halo rojo de traccion excesiva
            if m > tc["warn_stretch"] and m <= tc["stretch"] and self.banner is None:
                self._banner("TRACCIÓN EXCESIVA", now, 0.6)
            tnow = self._t_sim if self._reloj_sim else now          # 1.3.74 (Phys P1-1, OFF): tiempo de simulacion
            if m > tc["stretch"]:
                g.setdefault("over_t0", tnow)
            else:
                g.pop("over_t0", None)
            if m > tc["stretch"] and tnow - g["over_t0"] >= tc.get("hold_s", 0.15):
                near = np.zeros(len(st), bool); near[cand[nc]] = True
                self._tear_at(hand, g, m, st, near, self._centroids(), now)
                continue
            self._slip(hand, g, m, x, now)

    def _slip(self, hand, g, m, x, now):
        """1.3.60 F1 1.4 (Phys): agarre que RESBALA. Con grasp.slip ON, si el estiramiento cerca del agarre supera
        grasp.slip_stretch (1,65 desde la 1.3.64; antes 1,45) durante grasp.slip_s (0,3 s) se sueltan las slip_frac (30 %) particulas agarradas mas
        lejanas del centro y salta fx.force. El desgarro (tear.*) no cambia: se evalua antes y tiene prioridad."""
        gc = self.cfg["grasp"]
        if not str(gc.get("slip", False)).strip().lower() in ("1", "true", "on", "yes", "si", "sí"):
            return
        tnow = self._t_sim if getattr(self, "_reloj_sim", False) else now     # 1.3.74 (Phys P1-1, OFF)
        if m > float(gc.get("slip_stretch", 1.65)):
            g.setdefault("slip_t0", tnow)
        else:
            g.pop("slip_t0", None); return
        if tnow - g["slip_t0"] < float(gc.get("slip_s", 0.3)):
            return
        g.pop("slip_t0", None)
        idx = g["idx"]; c = x[idx].mean(0)
        k = int(round(float(gc.get("slip_frac", 0.3)) * len(idx)))
        k = max(1, min(len(idx), k))
        far = idx[np.argsort(-np.linalg.norm(x[idx] - c, axis=1), kind="stable")[:k]]
        self.slips = getattr(self, "slips", 0) + 1
        fx = getattr(self, "fx", None)
        if fx is not None:
            fx.force(c, now, hand)
        self._event("resbalon", now, estiramiento=round(m, 2), soltadas=int(k))
        if k >= len(idx):
            self._release(hand); return
        grab = self.solver.grab.to_numpy(); grab[far] = 0; self.solver.grab.from_numpy(grab)
        if getattr(self.solver, "rel_on", False):
            self.solver.soltar_ramp(far, [g["pre"][int(i)] for i in far])
        g["idx"] = np.setdiff1d(idx, far)

    def _tear_at(self, hand, g, m, st, near, cent, now):
        tc = self.cfg["tear"]
        k = int(np.argmax(np.where(near, st, 0)))
        rip = np.nonzero(self.active & (np.linalg.norm(cent - cent[k], axis=1) < tc["radius"]) & self.fat)[0]
        self._deactivate(rip); self._release(hand, boost=False)
        self.tears += 1
        name, dist = self.nearest_critical(cent[k])
        crit = dist < tc["near_structure_m"]
        self.tears_critical += int(crit)
        self.bleeds.append({"p": cent[k].copy(), "t0": now, "coag": None, "critica": crit})
        self._event("desgarro", now, estiramiento=round(m, 2), estructura_cercana=name,
                    dist_estructura_mm=round(dist * 1000, 1), cerca_estructura_critica=crit)
        self._banner("DESGARRO" + (f" JUNTO A {name.upper()}" if crit else "") + " · SANGRADO", now, 2.5)

    def _ligate(self, hand, p, cautery, now, dt):
        """APROXIMADO: contacto sostenido de energía, no clips ni sección real.
        Independiente del intervalo de retirada de grasa; nunca suma dos manos.
        Una pérdida de contacto/energía o hueco >120 ms reinicia el tiempo.
        """
        if not self.ligatable:
            return
        target = None
        if cautery and hand not in self.grab and self.nearest_critical(p)[1] >= self.cfg["clear"]["thermal_spread_m"]:
            distances = self.structure_distances(p)
            candidates = [s for s in self.ligatable
                          if s["name"] not in self.vasos_ligados and distances[s["name"]] <= 0.0015]
            if candidates:
                target = min(candidates, key=lambda s: abs(distances[s["name"]]))["name"]
        prev = self._ligation_hold.pop(hand, None)
        if target is None:
            return
        tc = getattr(self, "timers", None) or timers_cfg(self.cfg)
        if tc["tiempo_real"]:
            # 1.3.26: cuenta el tiempo REAL observado con energia sobre el pediculo, entre el primer y el ultimo paso con
            # contacto: cada paso consecutivo suma (now - paso anterior) con tope max_frame_s; el primer paso suma 0.
            # Reinicia: un paso sin energia/contacto o sin punta (prev ya no existe) o un hueco > ligadura_hueco_max_s.
            gap = now - prev[2] if prev else None
            if prev and prev[0] == target and 0 < gap <= float(tc["ligadura_hueco_max_s"]):
                held = prev[1] + min(gap, float(tc["max_frame_s"]))
            else:
                held = 0.0
        else:                   # 1.3.24 identico
            held = min(max(float(dt), 0.0), LEGACY_LIGATION_CAP_S)  # un frame largo nunca completa la ligadura
            if prev and prev[0] == target and 0 < now - prev[2] <= LEGACY_LIGATION_GAP_S:
                held += prev[1]
        if held >= 0.3 - 1e-9:
            if not self.cvs_ok(now):          # G5: sin CVS la ligadura NO se ejecuta y cuenta como error de seguridad
                self._cvs_block(target, now)
                return
            self.vasos_ligados[target] = round(now, 2)
            self._event("vaso_ligado", now, estructura=target)
            self._banner(f"PEDÍCULO LIGADO (APROXIMADO): {target}", now)
        else:
            self._ligation_hold[hand] = (target, held, now)

    # ------------------------------------------------------------------ G5 compuerta CVS / G7 grasa a preservar
    def cvs_zone_pcts(self):
        zs = [z for z in self.mob_zones if z[2]] or self.mob_zones
        return {lab: 100.0 * float((~self.active & m).sum()) / max(1, int(m.sum())) for lab, m, _, _ in zs}

    def cvs_ok(self, now=None):
        """True si no hay compuerta (cvs_gate) o si TODAS las zonas marcadas cvs llegan a min_pct (por defecto 90 %)."""
        g = self.cfg.get("cvs_gate")
        if not g or self.cvs_at is not None:
            return True
        if all(v >= float(g.get("min_pct", 90)) for v in self.cvs_zone_pcts().values()):
            self.cvs_at = round(self.t if now is None else now, 2)
            self._event("cvs_lograda", self.cvs_at)
            self._banner("VISIÓN CRÍTICA DE SEGURIDAD LOGRADA: ya puedes ligar cístico y A. cística", self.cvs_at, 2.5)
            return True
        return False

    def _cvs_block(self, target, now):
        g = self.cfg["cvs_gate"]
        if now - self._last_cvs_block.get(target, -1e9) >= float(g.get("cooldown_s", 2.0)):
            self._last_cvs_block[target] = now; self.cvs_blocked += 1
            self._event("ligadura_antes_de_CVS", now, estructura=target,
                        zonas_pct={k: round(v, 1) for k, v in self.cvs_zone_pcts().items()})
        self._banner(f"SIN VISIÓN CRÍTICA DE SEGURIDAD: NO SE LIGA {target.upper()} (error de seguridad)", now, 2.5)

    def _keep_fat(self, sel, now):
        for lab, m in self.keep_zones:
            k = int(m[sel].sum())
            if k and now - self._last_keep.get(lab, -1e9) >= 1.0:      # 1 aviso/s por zona
                self._last_keep[lab] = now; self.keep_fat_hits += 1
                self._event("grasa_preservar_disecada", now, zona=lab, tets=k)
                self._banner(f"GRASA A PRESERVAR: {lab}", now, 1.5)

    def keep_fat_pcts(self):
        return {lab: round(100.0 * float((~self.active & m).sum()) / max(1, int(m.sum())), 1) for lab, m in self.keep_zones}

    def _clear_and_energy(self, hand, p, jaw, cautery, now, dt, tl=None):
        cc = self.cfg["clear"]
        if not cautery and IT.flag(cc, "diseccion_roma", IT.DEF_CLEAR):     # 1.3.69: solo con el gesto cerrada -> abre (el cauterio no cambia)
            IT.roma_paso(self, hand, p, jaw, tl, now)
            return
        if hand in self.grab or not (cautery or jaw == OPEN):
            return
        if now - self._last_clear.get(hand, -1e9) < cc["interval_s"]:
            return
        x = self.positions(); vs = self._surface_verts()
        if np.min(np.linalg.norm(x[vs] - p, axis=1)) > max(0.002, 0.75 * self.scene.spacing):
            return                                  # la punta no toca el tejido
        self._last_clear[hand] = now
        r = max(cc["radius_cautery"] if cautery else cc["radius_open"], 0.55 * self.scene.spacing)
        ts = cc["thermal_spread_m"]; ct = self.__dict__.get("contra")
        if cautery and ct is not None and ct.efecto and ct.en_rango:     # 1.3.64 F4: contratraccion.efecto (OFF)
            r = max(cc["radius_cautery"] * float(ct.p["radius_cautery_mult"]), 0.55 * self.scene.spacing)
            ts = ts * float(ct.p["thermal_spread_mult"])
        cent = self._centroids()
        sel = np.nonzero(self.active & self.fat & (np.linalg.norm(cent - p, axis=1) < r))[0]
        n = self._deactivate(sel); self.cleared_fat += n
        if self.keep_zones and n:
            self._keep_fat(sel, now)
        if self.ex is not None and n:
            self._excision(sel, now, p)
        name, dist = self.nearest_critical(p)
        if cautery:
            self.cautery_s += cc["interval_s"]
            self._emit_smoke(p, 12)
            for b in self.bleeds:
                if b["coag"] is None and np.linalg.norm(b["p"] - p) < self.cfg["bleed"]["radius_m"] and b.get("tipo_proc") != "arterial":
                    b["coag"] = now; self._event("coagulacion", now)
            per_hand = bool(self.cfg.get("alertas_por_mano", True))     # 1.3.29: por mano en todos los modos (false = 1.3.28)
            ka = ("energia", hand) if per_hand else ("energia", name)
            if dist < ts and now - self._last_alert.get(ka, -1e9) > 1.0:
                self.thermal += 1; self._last_alert[ka] = now    # 1 aviso/s por mano (o por estructura con alertas_por_mano: false)
                kind = next((s.get("kind", "") for s in self.scene.structures if s["name"] == name), "")
                self.thermal_tipo[kind] = self.thermal_tipo.get(kind, 0) + 1
                extra = {"estructuras": self._criticals_within(p, ts)} if per_hand else {}
                self._event("energia_cerca_critica", now, estructura=name, dist_mm=round(dist * 1000, 1), **extra)
                self._banner(f"ENERGÍA A {dist * 1000:.1f} mm DE {name.upper()} (difusión térmica)", now)
        elif dist < 0.001:
            self.contacts += 1

    def _excision(self, sel, now, tip):
        """TAMIS: margen lateral respecto al borde de la lesion, anillo marcado/espesor completo por sectores, margen profundo."""
        ex = self.cfg["excision"]; S = self.ex; les = self.cfg["nodes"][0]
        c = np.asarray(les["c"]); r = les["r"]; P = self.cent0[sel]
        rho = np.linalg.norm(P[:, :2] - c[:2], axis=1) - r
        # margen = punto de contacto 3D del cauterio (coord. del modelo) al borde de la lesion en el plano mucoso:
        # no depende de la optica 0/30 grados ni del horizonte (test TestMargen30)
        m = float(np.linalg.norm(np.asarray(tip)[:2] - c[:2]) - r)
        S["margin_min"] = m if S["margin_min"] is None else min(S["margin_min"], m)
        if m < ex["margin_m"] - 0.002 and now - S["_last"] > 1.0:
            S["close"] += 1; S["_last"] = now
            self._event("margen_insuficiente", now, margen_mm=round(m * 1000, 1))
            self._banner(f"MARGEN {m * 1000:.0f} mm < 10 mm (riesgo de margen afecto)", now, 1.5)
        ang = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]); k = ((ang + np.pi) / (2 * np.pi) * ex["sectors"]).astype(int) % ex["sectors"]
        ring = np.abs(rho - ex["margin_m"]) < max(ex["ring_w_m"] / 2, 0.6 * self.scene.spacing)   # tolerancia de malla
        mat = self.scene.mat[sel]
        S["marked"].update(k[ring].tolist()); S["full"].update(k[ring & (mat == 0)].tolist())
        under = (rho < 0) & (mat == 0) & ((c[2] - r) - P[:, 2] < ex["deep_margin_m"])
        if under.any():
            S["deep"] += 1; self._event("margen_profundo_insuficiente", now)
        if S["freed_t"] is None and len(S["full"]) == ex["sectors"]:
            S["freed_t"] = round(now, 1); self._event("pieza_liberada", now); self._banner("PIEZA LIBERADA (espesor completo, anillo completo)", now, 2.0)

    def excision_report(self):
        if self.ex is None:
            return None
        S = self.ex; n = self.cfg["excision"]["sectors"]
        return {"anillo_marcado_pct": round(100 * len(S["marked"]) / n, 1), "espesor_completo_pct": round(100 * len(S["full"]) / n, 1),
                "margen_lateral_min_mm": None if S["margin_min"] is None else round(S["margin_min"] * 1000, 1),
                "avisos_margen": S["close"], "margen_profundo_insuficiente": S["deep"], "pieza_liberada_s": S["freed_t"]}

    def _alerts(self, hand, p, now):
        a = self.cfg_alert()
        name, dist = self.nearest_critical(p)
        lvl = 2 if dist < a["crit_m"] else (1 if dist < a["warn_m"] else 0)
        self.alert_levels[hand] = (lvl, name, dist)
        # EndoPhys (col 11/11) `alertas_por_mano`, por defecto en TODOS los modos desde 1.3.29: un episodio por mano mientras
        # la punta siga a < crit_m de ALGUNA crítica. Con false, una por estructura (1.3.28): en un cruce estrecho
        # (colédoco/A. hepática dcha. +0,9 mm) la crítica más cercana alterna con el ruido de tracking y una sola posición
        # contaba 2 invasiones.
        per_hand = bool(self.cfg.get("alertas_por_mano", True))
        key = (hand, "*") if per_hand else (hand, name)
        if lvl == 2:
            if key not in self._inside and now - self._last_alert.get(key, -1e9) > a["cooldown_s"]:
                self.invasions += 1; self._last_alert[key] = now
                extra = {"estructuras": self._criticals_within(p, a["crit_m"])} if per_hand else {}
                self._event("invasion_zona_critica", now, mano=hand, estructura=name, dist_mm=round(dist * 1000, 1), **extra)
            self._inside.add(key)
        else:
            self._inside.discard(key)

    def _contexto(self, hand, p, cautery, now, termico):
        """1.3.44: contacto con los organos de contexto. Precedencia: si en este instante manda una regla de las
        criticas (invasion nivel 2, o energia a < difusion termica de una critica), el evento de contexto se registra
        como suprimido y no puntua."""
        lvl, _, dist = self.alert_levels.get(hand, (0, "", 1.0))
        sup = None
        if lvl >= 2:
            sup = "invasion_zona_critica"
        elif termico or (cautery and dist < float(self.cfg["clear"]["thermal_spread_m"])):
            sup = "energia_cerca_critica"
        self.ctx_contacto.evaluar(hand, p, cautery, now, sup)

    def cfg_alert(self):
        return self.cfg.get("alerts", {"warn_m": 0.005, "crit_m": 0.002, "cooldown_s": 1.5})

    def _emit_smoke(self, p, n):
        rng = np.random.default_rng(int(self.t * 1000) & 0xffff)   # determinista dado el tiempo
        s = np.zeros((n, 7), np.float32)
        s[:, :3] = p + rng.normal(0, 0.0008, (n, 3)); s[:, 3:5] = rng.normal(0, 0.004, (n, 2)); s[:, 5] = 0.012 + rng.random(n) * 0.01
        self.smoke = np.concatenate([self.smoke, s])[-self.cfg["smoke"]["max"]:]

    def _smoke_step(self, dt):
        hs = self.__dict__.get("_humo_soft")
        if hs is None:
            hs = self._humo_soft = _humo_soft(self.cfg)
        if len(self.smoke) and hs:
            from .render_f6 import paso_humo                 # 1.3.66 F6: flotacion (solo con render.f6.humo_soft)
            paso_humo(self.smoke, dt, self.cfg)
        if len(self.smoke):
            self.smoke[:, :3] += self.smoke[:, 3:6] * dt; self.smoke[:, 3:5] *= 0.98; self.smoke[:, 6] += dt
            self.smoke = self.smoke[self.smoke[:, 6] < self.cfg["smoke"]["life_s"]]

    def _exposure(self, now):
        for n, nd in enumerate(self.cfg["nodes"]):
            e = self.node_exposure(n)
            if e >= self.cfg["node_exposed_fraction"] and nd["name"] not in self.exposed_at:
                self.exposed_at[nd["name"]] = round(now, 1)
                self._event("ganglio_expuesto", now, ganglio=nd["name"])

    def node_exposure(self, n):
        col = self.node_cols[n]
        return 1.0 if len(col) == 0 else float((~self.active[col]).mean())

    def bleed_weights(self, x, now):
        """Peso de sangre por vertice (0..1) para el render."""
        w = np.zeros(len(x), np.float32)
        bc = self.cfg["bleed"]
        for b in self.bleeds:
            t_end = b["coag"] if b["coag"] is not None else now
            g = min(1.0, (t_end - b["t0"]) / bc["grow_s"])
            r = bc["radius_m"] * (0.3 + 0.7 * g)
            if "escala" in b:                   # 1.3.64 F4: rezumado de un grapado (proporcional a 1 - progreso)
                r *= float(b["escala"])
            d = np.linalg.norm((x - b["p"]) * np.array([1, 1, 2.5]), axis=1)
            w = np.maximum(w, np.clip(1.2 - d / r, 0, 1))
        return w

    def _event(self, kind, now, **kw):
        self.events.append({"t": round(now, 2), "tipo": kind, **kw})

    def _banner(self, text, now, dur=2.0):
        self.banner, self.banner_until = text, now + dur

    # ------------------------------------------------------------------ metricas
    def cleared_pct(self):
        return 100.0 * (~self.active & self.fat).sum() / max(1, self.fat.sum())

    def mobilization_pct(self):
        if len(self.mob_zones) > 1:          # G6: la zona más atrasada (todas deben llegar al umbral)
            return min(self.zone_pcts().values())
        zone = self.mobilization_tets
        return 100.0 * (~self.active & zone).sum() / max(1, zone.sum())

    def zone_pcts(self):
        return {lab: 100.0 * float((~self.active & m).sum()) / max(1, int(m.sum())) for lab, m, _, _ in self.mob_zones}

    def hemi_status(self):
        """Fases orientativas, no bloqueo de la interacción; sólo con zona definida."""
        if not self.cfg.get("mobilization"):
            return None
        total = sum(bool(s.get("ligate")) and not s.get("critical") for s in self.scene.structures)
        nodes_done = all(self.node_exposure(i) >= self.cfg["node_exposed_fraction"] for i in range(len(self.cfg["nodes"])))
        mob = self.mobilization_pct()
        nxt = self.cfg.get("next_anastomosis") or None        # G1: opcional (p. ej. apendicectomía: sin reconstrucción)
        final = "anastomosis (modo siguiente)" if nxt else self.cfg.get("final_phase_label", "completo")
        # G4: orden de fases configurable (phase_order); por defecto el de siempre: control vascular -> ganglios -> movilización
        order = self.cfg.get("phase_order") or ["control_vascular", "ganglios", "movilizacion"]
        labels = {"control_vascular": "control vascular", "ganglios": self.cfg.get("fase_ganglios", "D2"), "movilizacion": "movilización",
                  **(self.cfg.get("phase_labels") or {})}
        pending = {"control_vascular": len(self.vasos_ligados) < total, "ganglios": not nodes_done, "movilizacion": mob < 90}
        phase = next((labels[k] for k in order if pending.get(k)), final)
        out = {"fase": phase, "completo": len(self.vasos_ligados) == total and nodes_done and mob >= 90,
               "pediculos": len(self.vasos_ligados), "total": total, "movilizacion_pct": round(float(mob), 1),
               "siguiente": nxt}
        if len(self.mob_zones) > 1:                            # G6: % por zona (solo si hay varias)
            out["zonas"] = {lab: round(v, 1) for lab, v in self.zone_pcts().items()}
            out["zonas_hud"] = {(h or lab.split(" (")[0]): round(100.0 * float((~self.active & m).sum()) / max(1, int(m.sum())), 1)
                                for lab, m, _, h in self.mob_zones}
        if self.cfg.get("cvs_gate"):                           # G5
            out["cvs"] = {"lograda": self.cvs_ok(), "t": self.cvs_at, "min_pct": float(self.cfg["cvs_gate"].get("min_pct", 90)),
                          "zonas": {lab: round(v, 1) for lab, v in self.cvs_zone_pcts().items()}, "bloqueos": self.cvs_blocked}
        return out

    def interaccion_on(self):
        gc = self.cfg.get("grasp") or {}; cc = self.cfg.get("clear") or {}
        return any(IT.flag(gc, k) for k in ("correa", "marcador", "intencion", "blando_maryland")) or IT.flag(cc, "diseccion_roma", IT.DEF_CLEAR)

    def interaccion_report(self):
        R = self.roma
        return {"agarres_correa_limitados": int(sum(g.get("lim", 0) > 0 for g in self.grab.values())),
                "blando_sueltas": int(self.blando_sueltas), "intenciones_canceladas": int(self.intenciones_canceladas),
                "diseccion_roma_aperturas": 0 if R is None else int(R.aperturas), "diseccion_roma_tuneles": 0 if R is None else int(R.tuneles)}

    def report(self):
        ms = np.array(self.sim_ms[-600:]) if self.sim_ms else np.zeros(1)
        return {"preset": self.scene.preset, "tets": int(self.scene.n_tets), "vertices": int(len(self.scene.X)),
                "subpasos": self.substeps, "agarres": self.grasps, "desgarros": self.tears,
                "desgarros_junto_a_critica": self.tears_critical, "energia_cerca_critica": self.thermal,
                **({"energia_cerca_critica_por_tipo": dict(self.thermal_tipo)} if self.cfg.get("energia_cerca_critica_pesos") else {}),
                "invasiones_zona_critica": self.invasions, "contactos_estructura": self.contacts,
                "estiramiento_max": round(float(self.max_stretch), 3), "grasa_retirada_pct": round(float(self.cleared_pct()), 1),
                "tiempo_energia_s": round(self.cautery_s, 1),
                "sangrados": len(self.bleeds), "sangrados_coagulados": sum(b["coag"] is not None for b in self.bleeds),
                "vasos_ligados": dict(self.vasos_ligados),
                "pediculos_total": sum(bool(s.get("ligate")) and not s.get("critical") for s in self.scene.structures),
                "ganglios_expuestos": dict(self.exposed_at),
                "exposicion_ganglios": {nd["name"]: round(self.node_exposure(i), 2) for i, nd in enumerate(self.cfg["nodes"])},
                "sim_ms_medio": round(float(ms.mean()), 2), "sim_ms_p95": round(float(np.percentile(ms, 95)), 2),
                **({"movilizacion_pct": round(float(self.mobilization_pct()), 1), "fases_hemicolectomia": self.hemi_status()} if self.cfg.get("mobilization") else {}),
                **({"escision": self.excision_report()} if self.ex is not None else {}),
                **({"movilizacion_zonas": {lab: round(v, 1) for lab, v in self.zone_pcts().items()}} if len(self.mob_zones) > 1 else {}),
                **({"cvs": {"lograda": self.cvs_ok(), "t": self.cvs_at}, "ligaduras_antes_de_cvs": self.cvs_blocked}
                   if self.cfg.get("cvs_gate") else {}),
                **({"grasa_preservar_avisos": self.keep_fat_hits, "grasa_preservar_retirada_pct": self.keep_fat_pcts()}
                   if self.keep_zones else {}),
                **({"contexto": self.ctx_contacto.report()} if getattr(self, "ctx_contacto", None) is not None else {}),
                **({"vasos_proc": self.vasos_proc.report()} if getattr(self, "vasos_proc", None) is not None else {}),
                **({"fluido": self.fluido.report()} if getattr(self, "fluido", None) is not None else {}),
                **({"grapado_proc": self.grapado.report()} if getattr(self, "grapado", None) is not None else {}),
                **({"vessel_loop": self.vloop.report()} if getattr(self, "vloop", None) is not None else {}),
                **({"contratraccion": self.contra.report()} if getattr(self, "contra", None) is not None and self.contra.n_total else {}),
                **({"vesicula": {"perforaciones": int(self.vesicula.perforaciones)}}
                   if getattr(self, "vesicula", None) is not None else {}),                 # 1.3.67 F5 (solo con vesicula.on)
                **({"practica_p1": self.p1.report()} if getattr(self, "p1", None) is not None else {}),   # 1.3.68 (solo con banderas)
                **({"interaccion": self.interaccion_report()} if self.interaccion_on() else {}),            # 1.3.69 (solo con banderas)
                **({"proxy": self.proxy.report()} if getattr(self, "proxy", None) is not None else {}),     # 1.3.70 (solo con proxy.on)
                **({"acople_172": self.acople.report()} if getattr(self, "acople", None) is not None else {}),  # 1.3.72 (solo con perfil_172)
                "eventos": self.events[-50:]}
