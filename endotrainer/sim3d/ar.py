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


def sheet_object_points(cfg):
    """{id: (4,3) esquinas TL,TR,BR,BL en coordenadas del mundo (m)}"""
    a = cfg["aruco"]; sx, sy = np.asarray(a["sheet_mm"]) / 1000.0; m = a["marker_mm"] / 1000.0
    W, H = cfg["field_m"]; ox, oy = W / 2, H / 2
    centers = {a["ids"][0]: (-sx / 2, sy / 2), a["ids"][1]: (sx / 2, sy / 2), a["ids"][2]: (sx / 2, -sy / 2), a["ids"][3]: (-sx / 2, -sy / 2)}
    out = {}
    for i, (cx, cy) in centers.items():
        c = np.array([cx + ox, cy + oy, 0.0])
        out[i] = np.array([c + (-m / 2, m / 2, 0), c + (m / 2, m / 2, 0), c + (m / 2, -m / 2, 0), c + (-m / 2, -m / 2, 0)])
    return out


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
        self.rvec = self.tvec = None; self.lost = 999; self.n_seen = 0; self.reproj = None

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        self.n_seen = 0
        if ids is not None:
            O, I = [], []
            for c, i in zip(corners, ids.ravel()):
                if int(i) in self.obj:
                    O.append(self.obj[int(i)]); I.append(c.reshape(4, 2)); self.n_seen += 1
            if O:
                O = np.concatenate(O).astype(np.float64); I = np.concatenate(I).astype(np.float64)
                flag = cv2.SOLVEPNP_ITERATIVE if self.n_seen >= 2 else cv2.SOLVEPNP_IPPE
                ok, r, t = cv2.solvePnP(O, I, self.K, self.dist, flags=flag)
                if ok:
                    pr, _ = cv2.projectPoints(O, r, t, self.K, self.dist)
                    self.reproj = float(np.sqrt(((pr.reshape(-1, 2) - I) ** 2).sum(1).mean()))
                    if self.rvec is None or self.lost > self.hold:
                        self.rvec, self.tvec = r, t
                    else:
                        Rp, _ = cv2.Rodrigues(self.rvec); Rn, _ = cv2.Rodrigues(r)
                        Rm = self.k * Rp + (1 - self.k) * Rn; U, _, Vt = np.linalg.svd(Rm)
                        self.rvec = cv2.Rodrigues(U @ Vt)[0]; self.tvec = self.k * self.tvec + (1 - self.k) * t
                    self.lost = 0
                    return True
        self.lost += 1
        return self.ok()

    def ok(self):
        return self.rvec is not None and self.lost <= self.hold

    def pose(self):
        R, _ = cv2.Rodrigues(self.rvec)
        return R, self.tvec.ravel()


class VirtualScope:
    """Laparoscopio virtual de 30 grados: trocar fijo, eje del vastago, rotacion de la optica (phi, cable de luz)
    y del cabezal de camara (roll, horizonte), avance/retroceso (zoom)."""
    def __init__(self, cfg):
        v = cfg["virtual_scope"]
        self.trocar = np.asarray(v["trocar"], float); self.aim = np.asarray(v["aim"], float)
        self.optic = math.radians(v["optic_deg"]); self.phi = math.radians(v["phi_deg"]); self.roll = math.radians(v["roll_deg"])
        self.advance = 0.0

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
