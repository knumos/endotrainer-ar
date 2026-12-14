"""Registro AR con 4 marcadores ArUco (cv2.aruco) + camara virtual de laparoscopio de 30 grados (fallback).
Hoja: marcadores en las esquinas de un rectangulo sheet_mm centrado; el campo quirurgico (field_m) se centra
en la hoja. Mundo = coordenadas del tejido (m): x a lo largo del campo, y lateral->medial, z hacia la camara."""
import math
import numpy as np
import cv2


def intrinsics(w, h, hfov_deg=70.0, calib=None):
    if calib is not None:
        return np.asarray(calib["K"], float), np.asarray(calib.get("dist", [0, 0, 0, 0, 0]), float)
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(5)


GIROS_HOJA = (0.0, 90.0, 180.0, 270.0)


def hoja_giro_deg(cfg):
    """1.3.45: giro (grados: 0, 90, 180 o 270) del campo respecto a la hoja ArUco. Con 0 (por defecto, todos los modos
    hasta 1.3.44) el borde de la hoja de los ID 0-1 (arriba en la imagen) es +y del mundo y el de los ID 3-2 (ID 3 ->
    ID 2, a la derecha) es +x. Con g, las coordenadas de la HOJA (derecha, arriba, respecto al centro del campo) son las
    del mundo giradas +g grados: 180 -> pantalla (-x, -y) (colecistectomia: craneal arriba, derecha del paciente a la
    izquierda); 90 -> pantalla derecha = -y, arriba = +x (pelvis, revision de Anat 1.3.45). Otro valor: ValueError."""
    g = float(cfg.get("hoja_giro_deg", 0) or 0) % 360.0
    if g not in GIROS_HOJA:
        raise ValueError(f"hoja_giro_deg debe ser 0, 90, 180 o 270 (es {g})")
    return g


def giro_hoja_a_campo(g):
    """Matriz 2x2 que lleva un vector de la HOJA (derecha, arriba) al MUNDO: rotacion de -g grados (exacta en 90s)."""
    c, s = {0.0: (1, 0), 90.0: (0, 1), 180.0: (-1, 0), 270.0: (0, -1)}[float(g) % 360.0]
    return np.array([[c, s], [-s, c]], float)


def girar_campo(P, cfg):
    """Lleva puntos (..., 3) colocados en el marco de la HOJA (centrado en el centro del campo) al mundo: giro de la hoja
    alrededor del centro del campo (eje z). 180: x -> W - x, y -> H - y (involucion); 90/270: un cuarto de vuelta."""
    P = np.array(P, float)
    g = hoja_giro_deg(cfg)
    if g != 0.0:
        W, H = cfg["field_m"]; c = np.array([W / 2, H / 2])
        P[..., :2] = (P[..., :2] - c) @ giro_hoja_a_campo(g).T + c
    return P


def sheet_object_points(cfg):
    """{id: (4,3) esquinas TL,TR,BR,BL en coordenadas del mundo (m)}. 1.3.45: con hoja_giro_deg 180 toda la hoja
    (centros y esquinas) se gira media vuelta alrededor del centro del campo."""
    a = cfg["aruco"]; sx, sy = np.asarray(a["sheet_mm"]) / 1000.0; m = a["marker_mm"] / 1000.0
    W, H = cfg["field_m"]; ox, oy = W / 2, H / 2
    centers = {a["ids"][0]: (-sx / 2, sy / 2), a["ids"][1]: (sx / 2, sy / 2), a["ids"][2]: (sx / 2, -sy / 2), a["ids"][3]: (-sx / 2, -sy / 2)}
    out = {}
    for i, (cx, cy) in centers.items():
        c = np.array([cx + ox, cy + oy, 0.0])
        out[i] = girar_campo(np.array([c + (-m / 2, m / 2, 0), c + (m / 2, m / 2, 0), c + (m / 2, -m / 2, 0), c + (-m / 2, -m / 2, 0)]), cfg)
    return out


MAX_REPROJ_PX = 20.0         # APROXIMADO: hoja bien colocada 0.5-7 px (sesion real 9 nov 2026: 6.5 px sin calibrar); IDs cambiados >100 px
DETECT_HALF_FROM_PX = 960    # desde este ancho la hoja se detecta a media resolucion (rendimiento; collar off)
ROTATION_WARN_DEG = 45.0
# 1.3.22: minimo de marcadores para ACTUALIZAR la pose (aruco.min_markers). Sesion real 1.3.21: faltaba el ID 0 y las
# mordazas tapaban el ID 1; con 2 (o 1) marcadores la pose se recalculaba y bailaba. Con menos se conserva la ultima
# pose buena (se sigue informando "n/4"). 2 = comportamiento de 1.3.21 con 2 marcadores; 1 = exactamente 1.3.21.
# 1.3.48 (sesion real LOQ, 10 dic 2026: "2/4 - pose retenida (<3 marcadores)" en 1667 de 4167 frames: las manos tapan
# marcadores y la pose quedaba CONGELADA mientras la hoja/camara se movian). Con 2 marcadores visibles (>= 2 y < min_markers)
# la pose ya no se congela: se REFINA desde la pose anterior (solvePnP iterativo con suposicion inicial) y solo se acepta si
# pasa tres guardas (reproyeccion, giro y traslacion maximos por frame); si no, se retiene como antes. Con 1 marcador, o
# sin una pose vigente, se retiene siempre. Se suaviza mas que con 3-4 marcadores. aruco.dos_marcadores: "retener" = 1.3.47.
DOS_MARCADORES = "refinar"
DOS_MAX_REPROJ_PX = 4.0
DOS_MAX_GIRO_DEG = 4.0
DOS_MAX_TRASLACION_MM = 15.0
DOS_SUAVIZADO = 0.7
# 1.3.49 (Phys): con 2 marcadores las guardas por frame dejaban una deriva ACUMULADA tipo bisagra (cada frame <= 4 grados
# respecto al anterior). Ahora tambien se comparan con un ANCLA: la ultima pose resuelta con >= min_markers marcadores.
# aruco.dos_max_giro_ancla_deg / dos_max_traslacion_ancla_mm (por defecto los mismos limites que por frame).
DOS_MAX_GIRO_ANCLA_DEG = 4.0
DOS_MAX_TRASLACION_ANCLA_MM = 15.0
MIN_MARKERS = 3     # el eje x del campo (trocar izq. -> der.) debe verse de izquierda a derecha en la imagen


def sheet_rotation_deg(rvec, tvec, K, centre, giro_deg=0.0):
    """Angulo (grados, -180..180) con el que se ve en la imagen el eje +x DE LA HOJA (ID 3 -> ID 2) en su centro.
    0 = hoja bien orientada (ID 0 arriba-izq. ... 3 abajo-izq. vistos desde la camara del cirujano); +-180 = hoja girada
    media vuelta. 1.3.45: el +x de la hoja es, en el campo, el vector girado por hoja_giro_deg (180: -x; 90: -y)."""
    v = giro_hoja_a_campo(giro_deg) @ np.array([0.02, 0.0])
    ex = (float(v[0]), float(v[1]), 0.0)
    pts = np.array([centre, centre + ex], np.float64)
    pr, _ = cv2.projectPoints(pts, rvec, tvec, K, None)
    d = pr.reshape(-1, 2)[1] - pr.reshape(-1, 2)[0]
    return float(math.degrees(math.atan2(-d[1], d[0])))


class ArucoRegistrar:
    def __init__(self, cfg, K, dist, smoothing=0.6, hold_frames=10):
        a = cfg["aruco"]
        self.dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a["dict"]))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(self.dic, params)
        self.obj = sheet_object_points(cfg)
        self.K, self.dist = K, dist
        self.k, self.hold = smoothing, hold_frames
        self.max_reproj = float(a.get("max_reproj_px", MAX_REPROJ_PX))
        self.min_markers = max(1, min(4, int(a.get("min_markers", MIN_MARKERS))))
        self.held = False; self.held_frames = 0      # frames con 1..min_markers-1 marcadores (pose anterior conservada)
        # 1.3.48: seguimiento con 2 marcadores (refinado desde la pose anterior + guardas)
        self.dos_modo = str(a.get("dos_marcadores", DOS_MARCADORES)).lower()
        self.dos_max_reproj = float(a.get("dos_max_reproj_px", DOS_MAX_REPROJ_PX))
        self.dos_max_giro = float(a.get("dos_max_giro_deg", DOS_MAX_GIRO_DEG))
        self.dos_max_tras = float(a.get("dos_max_traslacion_mm", DOS_MAX_TRASLACION_MM)) / 1000.0
        self.dos_k = float(a.get("dos_suavizado", DOS_SUAVIZADO))
        self.dos_ancla_giro = float(a.get("dos_max_giro_ancla_deg", DOS_MAX_GIRO_ANCLA_DEG))
        self.dos_ancla_tras = float(a.get("dos_max_traslacion_ancla_mm", DOS_MAX_TRASLACION_ANCLA_MM)) / 1000.0
        self._anchor_rvec = self._anchor_tvec = None   # 1.3.49: ultima pose con >= min_markers (ancla de _refine_dos)
        self.refine_rejected_ancla = 0
        self.last_full = None    # 1.3.49: (rvec, tvec, reproj, n_seen) crudo del solvePnP completo aceptado ESTE frame
        self.refined = False; self.refined_frames = 0; self.refine_rejected = 0; self.last_refine = None
        self.full_res = False       # True si el collar (marcadores de 3 mm) necesita la deteccion a resolucion completa
        self.detect_min_w = int(a.get("detect_half_from_px", DETECT_HALF_FROM_PX))
        W, H = cfg["field_m"]; self._centre = np.array([W / 2, H / 2, 0.0]); self.giro = hoja_giro_deg(cfg)
        self.rvec = self.tvec = None; self.lost = 999; self.n_seen = 0; self.reproj = None
        self.warning = None; self.rotation_deg = None; self.rejected = 0; self.accepted = 0; self.last_rejected_reproj = None

    def detect(self, frame):
        """(corners, ids) de los marcadores del diccionario (media resolucion desde 960 px si el collar esta off)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not self.full_res and gray.shape[1] >= self.detect_min_w:
            # hoja de 25 mm: se detecta a media resolucion (~4x menos pixeles) y las esquinas se refinan a resolucion completa
            small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
            corners, ids, _ = self.det.detectMarkers(small)
            if ids is not None:
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
                corners = tuple(cv2.cornerSubPix(gray, ((c.reshape(-1, 2) + 0.5) * 2.0 - 0.5).astype(np.float32), (5, 5), (-1, -1), crit).reshape(1, 4, 2)
                                for c in corners)
        else:
            corners, ids, _ = self.det.detectMarkers(gray)
        return corners, ids

    def update(self, frame):
        corners, ids = self.detect(frame)
        self.last = (corners, ids)          # reutilizado por CollarTracker (mismo diccionario, sin 2a deteccion)
        self.n_seen = 0; self.last_full = None
        if ids is not None:
            O, I = [], []
            for c, i in zip(corners, ids.ravel()):
                if int(i) in self.obj:
                    O.append(self.obj[int(i)]); I.append(c.reshape(4, 2)); self.n_seen += 1
            self.held = False; self.refined = False
            if O and self.n_seen < self.min_markers:
                if self.n_seen >= 2 and self.dos_modo == "refinar" and self.ok() and self._refine_dos(O, I):
                    return True
                # pocos marcadores: no se recalcula la pose (2 marcadores casi alineados la giraban); se conserva la ultima
                self.held_frames += 1
                if self.ok():                    # solo una pose vigente (nunca se revive una pose caducada)
                    self.held = True; self.lost = 0
                    return True
                self.lost += 1
                return False
            if O:
                O = np.concatenate(O).astype(np.float64); I = np.concatenate(I).astype(np.float64)
                flag = cv2.SOLVEPNP_ITERATIVE if self.n_seen >= 2 else cv2.SOLVEPNP_IPPE
                ok, r, t = cv2.solvePnP(O, I, self.K, self.dist, flags=flag)
                if ok:
                    pr, _ = cv2.projectPoints(O, r, t, self.K, self.dist)
                    rep = float(np.sqrt(((pr.reshape(-1, 2) - I) ** 2).sum(1).mean()))
                    if rep > self.max_reproj:
                        # IDs en esquinas equivocadas (o hoja doblada): pose incoherente -> se descarta y se conserva la anterior
                        self.rejected += 1; self.last_rejected_reproj = rep
                        self.warning = f"Hoja ArUco mal colocada: IDs en esquinas equivocadas ({rep:.0f} px > {self.max_reproj:.0f} px)"
                        self.lost += 1
                        return self.rvec is not None
                    self.reproj = rep; self.accepted += 1
                    self.rotation_deg = sheet_rotation_deg(r, t, self.K, self._centre, self.giro)
                    self.warning = (None if abs(self.rotation_deg) <= ROTATION_WARN_DEG else
                                    f"Hoja ArUco girada ~{abs(round(self.rotation_deg / 90.0)) * 90:.0f}°: ID 0 arriba-izq., 1 arriba-der., 2 abajo-der., 3 abajo-izq. (vista de la cámara)")
                    if self.n_seen >= self.min_markers:          # 1.3.49: ancla para el seguimiento con 2 marcadores
                        self._anchor_rvec, self._anchor_tvec = r.copy(), t.copy()
                    self.last_full = (r.copy(), t.copy(), rep, self.n_seen)
                    if self.rvec is None or self.lost > self.hold:
                        self.rvec, self.tvec = r, t
                    else:
                        Rp, _ = cv2.Rodrigues(self.rvec); Rn, _ = cv2.Rodrigues(r)
                        Rm = self.k * Rp + (1 - self.k) * Rn; U, _, Vt = np.linalg.svd(Rm)
                        self.rvec = cv2.Rodrigues(U @ Vt)[0]; self.tvec = self.k * self.tvec + (1 - self.k) * t
                    self.lost = 0
                    return True
        self.held = False
        self.lost += 1
        if self.n_seen == 0:
            self.warning = None          # sin marcadores de la hoja no hay nada que avisar sobre su colocacion
        return self.ok()

    def _refine_dos(self, O, I):
        """Pose con 2 marcadores refinada desde la anterior. True si pasa las guardas (y se aplica); False = retener."""
        Oc = np.concatenate(O).astype(np.float64); Ic = np.concatenate(I).astype(np.float64)
        ok, r, t = cv2.solvePnP(Oc, Ic, self.K, self.dist, self.rvec.copy(), self.tvec.copy(), True, cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            self.refine_rejected += 1; return False
        pr, _ = cv2.projectPoints(Oc, r, t, self.K, self.dist)
        rep = float(np.sqrt(((pr.reshape(-1, 2) - Ic) ** 2).sum(1).mean()))
        Rp, _ = cv2.Rodrigues(self.rvec); Rn, _ = cv2.Rodrigues(r)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(Rp.T @ Rn)) - 1.0) / 2.0))))
        dt = float(np.linalg.norm(np.ravel(t) - np.ravel(self.tvec)))
        ang_a, dt_a = self._anchor_delta(Rn, t)
        self.last_refine = {"reproj_px": rep, "giro_deg": ang, "traslacion_mm": dt * 1000.0,
                            "giro_ancla_deg": ang_a, "traslacion_ancla_mm": None if dt_a is None else dt_a * 1000.0}
        if not (np.isfinite(rep) and rep <= self.dos_max_reproj and ang <= self.dos_max_giro and dt <= self.dos_max_tras):
            self.refine_rejected += 1; return False
        if ang_a is None or ang_a > self.dos_ancla_giro or dt_a > self.dos_ancla_tras:
            # 1.3.49: deriva acumulada respecto a la ultima pose con >= min_markers (o sin ancla): se retiene
            self.refine_rejected += 1; self.refine_rejected_ancla += 1; return False
        Rm = self.dos_k * Rp + (1 - self.dos_k) * Rn; U, _, Vt = np.linalg.svd(Rm)
        self.rvec = cv2.Rodrigues(U @ Vt)[0]; self.tvec = self.dos_k * self.tvec + (1 - self.dos_k) * t
        self.reproj = rep; self.lost = 0; self.refined = True; self.refined_frames += 1; self.held = False
        self.rotation_deg = sheet_rotation_deg(self.rvec, self.tvec, self.K, self._centre, self.giro)
        return True

    def _anchor_delta(self, Rn, t):
        """(giro en grados, traslacion en m) de la pose candidata respecto al ancla; (None, None) sin ancla."""
        if self._anchor_rvec is None:
            return None, None
        Ra, _ = cv2.Rodrigues(self._anchor_rvec)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(Ra.T @ Rn)) - 1.0) / 2.0))))
        return ang, float(np.linalg.norm(np.ravel(t) - np.ravel(self._anchor_tvec)))

    def ok(self):
        return self.rvec is not None and self.lost <= self.hold

    def pose(self):
        R, _ = cv2.Rodrigues(self.rvec)
        return R, self.tvec.ravel()


# 1.3.49 (Phys): pose CONGELADA durante los 4 toques de la alineacion de la calibracion guiada. Al tocar un marcador la
# pinza tapa esquinas (n_seen < 2) y la pose en vivo se retenia/caducaba justo cuando se mide la punta. Se fija la pose con
# varios frames estables con los 4 marcadores (rotacion: media cordal por SVD; traslacion: mediana) y se usa durante los
# toques. Guarda anti-movimiento: con >= 2 marcadores visibles se mide su reproyeccion contra la pose congelada; si supera
# move_px durante move_frames frames seguidos, se avisa (se movio la hoja o la camara) y se vuelve a congelar en cuanto se
# vean otra vez los 4 marcadores estables.
FREEZE_FRAMES = 8           # frames con los 4 marcadores (5-10)
FREEZE_MAX_DT_MM = 3.0      # dispersion maxima de la traslacion dentro de la ventana
FREEZE_MAX_DEG = 1.5        # ... y del giro
FREEZE_MOVE_PX = 13.0       # reproyeccion (px) que indica que la hoja/camara se movio (12-15)
FREEZE_MOVE_FRAMES = 6      # frames seguidos por encima (5-8)


def mean_rotation(Rs):
    """Media cordal de matrices de rotacion (proyeccion SVD de la suma a SO(3))."""
    M = np.sum(np.asarray(Rs, float), axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    return R


def rot_angle_deg(Ra, Rb):
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(np.asarray(Ra).T @ np.asarray(Rb))) - 1.0) / 2.0))))


class FrozenPose:
    def __init__(self, obj, K, dist=None, n_frames=FREEZE_FRAMES, max_reproj=MAX_REPROJ_PX, move_px=FREEZE_MOVE_PX,
                 move_frames=FREEZE_MOVE_FRAMES, max_dt_mm=FREEZE_MAX_DT_MM, max_deg=FREEZE_MAX_DEG):
        self.obj, self.K, self.dist = obj, K, dist
        self.n = max(2, int(n_frames)); self.max_reproj = float(max_reproj)
        self.move_px = float(move_px); self.move_frames = max(1, int(move_frames))
        self.max_dt = float(max_dt_mm) / 1000.0; self.max_deg = float(max_deg)
        self.freezes = 0; self.moves = 0
        self.reset()

    def reset(self):
        self.buf = []; self.R = self.t = self.rvec = None; self.frozen = False; self.moved = False
        self.bad = 0; self.last_err = None

    def feed(self, rvec, tvec, n_seen, reproj, lock=False):
        """Un frame. rvec/tvec = solvePnP CRUDO con n_seen marcadores (None si no hubo). lock=True (toques): una pose
        congelada no se refresca. True si la pose (re)queda congelada en este frame."""
        good = (rvec is not None and tvec is not None and int(n_seen or 0) >= 4 and reproj is not None
                and float(reproj) <= self.max_reproj)
        if not good:
            self.buf = []                       # frames estables CONSECUTIVOS
            return False
        if self.frozen and lock:
            return False
        R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
        self.buf.append((R, np.ravel(np.asarray(tvec, float)).copy()))
        if len(self.buf) > self.n:
            self.buf.pop(0)
        if len(self.buf) < self.n:
            return False
        Rs = [b[0] for b in self.buf]; ts = np.array([b[1] for b in self.buf])
        Rm = mean_rotation(Rs); tm = np.median(ts, axis=0)
        if (float(np.max(np.linalg.norm(ts - tm, axis=1))) > self.max_dt
                or max(rot_angle_deg(Rm, R_) for R_ in Rs) > self.max_deg):
            self.buf.pop(0)                     # aun se mueve: se espera a una ventana estable
            return False
        new = not self.frozen
        self.R, self.t = Rm, tm; self.rvec = cv2.Rodrigues(Rm)[0]
        self.frozen = True; self.moved = False; self.bad = 0
        if new:
            self.freezes += 1
        return True

    def reproj_error(self, corners, ids):
        """Error RMS (px) de los marcadores visibles de la hoja contra la pose congelada; None con < 2 marcadores."""
        if not self.frozen or ids is None:
            return None
        O, I = [], []
        for c, i in zip(corners, np.ravel(ids)):
            if int(i) in self.obj:
                O.append(self.obj[int(i)]); I.append(np.asarray(c, float).reshape(4, 2))
        if len(O) < 2:
            return None
        O = np.concatenate(O).astype(np.float64); I = np.concatenate(I).astype(np.float64)
        pr, _ = cv2.projectPoints(O, self.rvec, self.t.reshape(3, 1), self.K, self.dist)
        return float(np.sqrt(((pr.reshape(-1, 2) - I) ** 2).sum(1).mean()))

    def check(self, corners, ids):
        """Guarda anti-movimiento. Devuelve el error (px) o None. Si se movio: moved=True y se descongela."""
        err = self.reproj_error(corners, ids)
        self.last_err = err
        if err is None:
            return None                         # con < 2 marcadores no hay con que comparar: se conserva
        self.bad = self.bad + 1 if err > self.move_px else 0
        if self.bad >= self.move_frames:
            self.moves += 1
            self.frozen = False; self.moved = True; self.buf = []; self.bad = 0
            self.R = self.t = self.rvec = None
        return err

    def pose(self):
        return (self.R, self.t) if self.frozen else None

    def origin(self):
        """Centro optico de la camara en el mundo (o = -R^T t) con la pose congelada, o None."""
        if not self.frozen:
            return None
        return -self.R.T @ self.t


class VirtualScope:
    """Laparoscopio virtual de 30 grados: trocar fijo, eje del vastago, rotacion de la optica (phi, cable de luz)
    y del cabezal de camara (roll, horizonte), avance/retroceso (zoom)."""
    def __init__(self, cfg):
        v = cfg["virtual_scope"]
        self.trocar = np.asarray(v["trocar"], float); self.aim = np.asarray(v["aim"], float)
        self.optic = math.radians(v["optic_deg"]); self.phi = math.radians(v["phi_deg"]); self.roll = math.radians(v["roll_deg"])
        self.advance = self.advance0 = float(v.get("avance_m", 0.0))   # 1.3.61 (Anat): avance por el eje del trocar

    def pose(self):
        d0 = self.aim - self.trocar; d0 /= np.linalg.norm(d0)
        u0 = np.cross(d0, [1.0, 0, 0]); u0 /= np.linalg.norm(u0); v0 = np.cross(d0, u0)
        tilt = math.cos(self.phi) * u0 + math.sin(self.phi) * v0
        z = math.cos(self.optic) * d0 + math.sin(self.optic) * tilt; z /= np.linalg.norm(z)
        up = np.array([0, 0, 1.0]) - z * z[2]
        if np.linalg.norm(up) < 1e-6:
            up = np.array([0, 1.0, 0])
        up /= np.linalg.norm(up)
        y = -up; x = np.cross(y, z)
        c, s = math.cos(self.roll), math.sin(self.roll)
        x, y = c * x + s * y, -s * x + c * y
        R = np.stack([x, y, z])
        eye = self.trocar + d0 * self.advance
        return R, -R @ eye


def pixel_ray(px, K, R, t):
    """Pixel -> (origen, direccion) en el mundo."""
    d_cam = np.linalg.inv(K) @ np.array([px[0], px[1], 1.0])
    o = -R.T @ np.ravel(t); d = R.T @ d_cam
    return o, d / np.linalg.norm(d)


def display_to_source(px, w, h, k1):
    """Mismo mapeo que el shader de postproceso (pantalla distorsionada -> imagen de origen)."""
    cx, cy = px[0] / w * 2 - 1, 1 - px[1] / h * 2
    asp = w / h; r2 = (cx * cx * asp * asp + cy * cy) / (asp * asp)
    dx, dy = cx * (1 + k1 * r2), cy * (1 + k1 * r2)
    return ((dx + 1) / 2 * w, (1 - dy) / 2 * h)


def make_sheet(cfg, path_png, path_pdf=None, dpi=300):
    """Hoja imprimible A4 apaisada (escala 100%): 4 ArUco en las esquinas + contorno del campo."""
    a = cfg["aruco"]; dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a["dict"]))
    mm = lambda v: int(round(v / 25.4 * dpi))
    W, H = 297, 210
    img = np.full((mm(H), mm(W)), 255, np.uint8)
    sx, sy = a["sheet_mm"]; m = a["marker_mm"]
    cx0, cy0 = W / 2, H / 2
    pos = {a["ids"][0]: (-sx / 2, -sy / 2), a["ids"][1]: (sx / 2, -sy / 2), a["ids"][2]: (sx / 2, sy / 2), a["ids"][3]: (-sx / 2, sy / 2)}
    for i, (dx, dy) in pos.items():   # en la imagen y crece hacia abajo (= -y del mundo)
        mk = cv2.aruco.generateImageMarker(dic, int(i), mm(m))
        x0, y0 = mm(cx0 + dx - m / 2), mm(cy0 + dy - m / 2)
        img[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]] = mk
        cv2.putText(img, f"id {i}", (x0, y0 - mm(2)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    fw, fh = np.asarray(cfg["field_m"]) * 1000
    if hoja_giro_deg(cfg) in (90.0, 270.0):        # 1.3.45: campo girado un cuarto de vuelta sobre la hoja
        fw, fh = fh, fw
    cv2.rectangle(img, (mm(cx0 - fw / 2), mm(cy0 - fh / 2)), (mm(cx0 + fw / 2), mm(cy0 + fh / 2)), 150, 3)
    cv2.putText(img, "Campo 3D (craneal <-  x  -> caudal)  |  imprimir al 100%, sin ajustar a pagina", (mm(76), mm(H - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, 60, 2)
    cv2.putText(img, f"ArUco {a['dict']} lado {m} mm, centros a {sx}x{sy} mm. Comprueba con una regla.", (mm(76), mm(H - 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, 60, 2)
    cv2.imwrite(path_png, img)
    if path_pdf:
        from PIL import Image
        Image.fromarray(img).save(path_pdf, resolution=dpi)
    return img


# ---------------------------------------------------------------------- collar ArUco 360° en las pinzas (APROXIMADO)
COLLAR_DEFAULT = {"ids": {"izquierda": [4, 5, 6, 7], "derecha": [8, 9, 10, 11]}, "marker_mm": 3.0, "diameter_mm": 5.0,
                  "gap_mm": None}


def collar_cfg(cfg_aruco=None, local=None):
    """Config del collar; nunca reutiliza los IDs de la hoja (0-3)."""
    c = {**COLLAR_DEFAULT, **(local or {})}
    c["ids"] = {k: [int(i) for i in v] for k, v in (c.get("ids") or COLLAR_DEFAULT["ids"]).items()}
    sheet = set((cfg_aruco or {}).get("ids", [0, 1, 2, 3]))
    for k, v in c["ids"].items():
        if sheet & set(v):
            raise ValueError(f"collar {k}: IDs {sorted(sheet & set(v))} chocan con la hoja del suelo")
    return c


class CollarTracker:
    """Detecta los marcadores del collar de cada pinza y estima su pose (solvePnP IPPE por marcador).
    Por mano elige el marcador mas frontal (normal hacia la camara) y, a igualdad, el de menor reproyeccion."""

    def __init__(self, cfg, K, dist, collar=None):
        a = cfg["aruco"]
        self.dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a["dict"]))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(self.dic, params)
        self.c = collar_cfg(a, collar); self.K, self.dist = K, dist
        self.hand_of = {i: h for h, ids in self.c["ids"].items() for i in ids}
        s = self.c["marker_mm"] / 2000.0
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
        self.seen = {}

    def detect(self, frame=None, corners=None, ids=None):
        """{mano: {id, px, dist_m, tvec, frontal, reproj}} solo para IDs del collar (la hoja 0-3 se ignora)."""
        if corners is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            corners, ids, _ = self.det.detectMarkers(gray)
        out = {}
        if ids is None:
            self.seen = out; return out
        for c, i in zip(corners, np.ravel(ids)):
            h = self.hand_of.get(int(i))
            if h is None:
                continue
            I = c.reshape(4, 2).astype(np.float64)
            ok, r, t = cv2.solvePnP(self.obj, I, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            pr, _ = cv2.projectPoints(self.obj, r, t, self.K, self.dist)
            rep = float(np.sqrt(((pr.reshape(-1, 2) - I) ** 2).sum(1).mean()))
            R, _ = cv2.Rodrigues(r); t = t.ravel()
            frontal = float(-R[:, 2] @ (t / np.linalg.norm(t)))     # 1 = de cara a la optica
            # eje del vastago: DETRAS del marcador (lejos de la optica), a un radio. La normal z del marcador apunta a la
            # camara (frontal = -z . t > 0), asi que se resta (hasta 1.3.19 se sumaba: eje 2*r mas cerca de la optica)
            centre = t - R[:, 2] * (self.c["diameter_mm"] / 2000.0)
            side = float(np.mean(np.linalg.norm(I - np.roll(I, -1, axis=0), axis=1)))
            cand = {"id": int(i), "px": tuple(I.mean(0)), "dist_m": float(np.linalg.norm(centre)), "tvec": centre,
                    "frontal": frontal, "reproj": rep, "side_px": side}
            best = out.get(h)
            if best is None or (round(frontal, 2), -rep) > (round(best["frontal"], 2), -best["reproj"]):
                out[h] = cand
        self.seen = out
        return out


def make_collar(cfg, path_png, path_pdf=None, dpi=600, collar=None):
    """Tira imprimible (A4 apaisada, 100%): un collar por pinza, 4 marcadores a 90° directamente sobre el vastago de 5 mm."""
    a = cfg["aruco"]; c = collar_cfg(a, collar); dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a["dict"]))
    mm = lambda v: int(round(v / 25.4 * dpi))
    W, H = 297, 210; m = c["marker_mm"]; circ = math.pi * c["diameter_mm"]; n = 4
    gap = c["gap_mm"] if c["gap_mm"] else circ / n - m
    img = np.full((mm(H), mm(W)), 255, np.uint8)
    hblock = m + 8
    for row, (hand, ids) in enumerate(c["ids"].items()):
        y0 = 40 + row * 60; x0 = 40
        label = "IZQUIERDA (cian)" if hand == "izquierda" else "DERECHA (verde)"
        cv2.putText(img, f"Pinza {label}: IDs {ids[0]}-{ids[-1]}", (mm(x0), mm(y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 0, 5)
        # contorno de corte: circunferencia + 8 mm de solapa para pegar
        cv2.rectangle(img, (mm(x0), mm(y0)), (mm(x0 + circ + 8), mm(y0 + hblock)), 120, 3)
        cv2.line(img, (mm(x0 + circ), mm(y0)), (mm(x0 + circ), mm(y0 + hblock)), 170, 2)
        cv2.putText(img, "solapa", (mm(x0 + circ + 0.5), mm(y0 + hblock / 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 120, 2)
        for k, i in enumerate(ids[:n]):
            mk = cv2.aruco.generateImageMarker(dic, int(i), mm(m))
            xm, ym = mm(x0 + gap / 2 + k * (m + gap)), mm(y0 + 4)
            img[ym:ym + mk.shape[0], xm:xm + mk.shape[1]] = mk
            cv2.putText(img, str(i), (xm, mm(y0 + hblock - 0.8)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 60, 2)
    for j, t in enumerate([f"Imprimir al 100% (sin ajustar a pagina), papel mate. Lado del marcador {m:g} mm: comprueba con una regla.",
                           f"Recorta cada tira y enrollala DIRECTAMENTE sobre el vastago de {c['diameter_mm']:g} mm, cerca de la punta (sin cilindro aparte).",
                           f"Circunferencia {circ:.1f} mm (linea gris); pega la solapa por debajo y fijala con cinta. Suelo: IDs 0-3, sin cambios.",
                           "Las marcas de color siguen indicando apertura/cierre; sin ID del collar, vuelve a color y profundidad por tamano.",
                           f"ArUco {a['dict']} - APROXIMADO, sin offset a la punta. Marcadores pequenos: buena luz y enfoque."]):
        cv2.putText(img, t, (mm(20), mm(H - 42 + j * 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.7, 60, 3)
    cv2.imwrite(path_png, img)
    if path_pdf:
        from PIL import Image
        Image.fromarray(img).save(path_pdf, resolution=dpi)
    return img
