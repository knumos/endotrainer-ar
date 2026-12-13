"""1.3.53 (Bloque C): modo de IDENTIFICACION ANATOMICA con overlays AR sobre la malla 3D (inspirado en LAP Mentor
Inguinal Hernia: 'toca la estructura con la pinza roma y se ilumina un area verde semitransparente pegada al relieve').

  * Zonas criticas definidas en coordenadas normalizadas del campo (u, v en 0..1) como linea (estructura tubular:
    ureter, vasos), triangulo (triangulo de Doom / del dolor) o circulo (vejiga, hilio), o tomadas de las estructuras
    reales del procedimiento (sim3d_gpu.procedures.*.structures: ureter, vasos iliacos/mesentericos, hilio pulmonar).
  * El PARCHE de cada zona son los triangulos de la superficie de la malla 3D (tejido del procedimiento o, en los
    drills, un relieve sintetico) cuyo centroide cae dentro de la zona: el overlay se dibuja con las posiciones
    ACTUALES de esos vertices, asi que queda pegado al relieve aunque el tejido se deforme.
  * Al tocar una zona con la pinza ROMA (rol 'grasper' del selector rapido) se ilumina su parche en VERDE
    semitransparente, la etiqueta anatomica aparece en el HUD/overlay y se registra acierto (zona pedida) o error
    (otra zona). Modo 'quiz' (por defecto: pide las zonas del preset en orden) o 'explorar' (solo ilumina).
  * Presets: 'pelvis_recto', 'vats', 'inguinal'. Tecla A = activar/desactivar, D = siguiente preset.
Valores APROXIMADOS (esquema pedagogico, no anatomia de un paciente)."""
import math

import numpy as np

KEYS_ANATOMIA = {"toggle": "A", "preset": "D"}
ROL_ROMA = "grasper"
CONTACTO_MM = 4.0
PERMANENCIA_S = 0.20
BRILLO_S = 1.2
COL_VERDE = (80, 230, 80)        # BGR
COL_ERROR = (40, 40, 235)
COL_HECHA = (110, 200, 110)

# id -> etiqueta, tipo y geometria normalizada (u, v en 0..1 del campo); radio en mm para lineas/circulos
ZONAS = {
    "ureter": {"label": "Uréter", "tipo": "linea", "pts": [(0.30, 0.04), (0.36, 0.40), (0.40, 0.70), (0.44, 0.96)], "radio_mm": 4.0},
    "vasos_iliacos": {"label": "Vasos ilíacos", "tipo": "linea", "pts": [(0.62, 0.02), (0.68, 0.50), (0.74, 0.98)], "radio_mm": 6.0},
    "vasos_mesentericos": {"label": "Vasos mesentéricos", "tipo": "linea", "pts": [(0.50, 0.06), (0.52, 0.30), (0.56, 0.55)], "radio_mm": 5.0},
    "hilio_pulmonar": {"label": "Hilio pulmonar", "tipo": "circulo", "pts": [(0.50, 0.50)], "radio_mm": 10.0},
    "arteria_pulmonar": {"label": "Arteria pulmonar", "tipo": "linea", "pts": [(0.30, 0.25), (0.45, 0.42)], "radio_mm": 4.5},
    "nervio_frenico": {"label": "Nervio frénico", "tipo": "linea", "pts": [(0.75, 0.05), (0.78, 0.50), (0.80, 0.95)], "radio_mm": 3.0},
    "vejiga": {"label": "Vejiga urinaria", "tipo": "circulo", "pts": [(0.18, 0.72)], "radio_mm": 11.0},
    "triangulo_doom": {"label": "Triángulo de Doom", "tipo": "triangulo", "pts": [(0.50, 0.42), (0.40, 0.92), (0.56, 0.92)]},
    "triangulo_pain": {"label": "Triángulo del dolor", "tipo": "triangulo", "pts": [(0.54, 0.42), (0.62, 0.92), (0.82, 0.78)]},
}
PRESETS = {"pelvis_recto": ["ureter", "vasos_iliacos", "vasos_mesentericos"],
           "vats": ["hilio_pulmonar", "arteria_pulmonar", "nervio_frenico"],
           "inguinal": ["vejiga", "triangulo_doom", "triangulo_pain"]}
ORDEN_PRESETS = ("pelvis_recto", "vats", "inguinal")
# estructura del procedimiento -> zona (palabras clave en el nombre, sin acentos, minusculas)
CLAVES = {"ureter": ("ureter",), "vasos_iliacos": ("iliaca", "iliaco"), "vasos_mesentericos": ("mesenterica",),
          "hilio_pulmonar": ("bronquio principal", "hilio"), "arteria_pulmonar": ("arteria pulmonar",),
          "nervio_frenico": ("frenico",), "vejiga": ("vejiga",)}


def _ascii(s):
    import unicodedata
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")


def preset_para(procedimiento):
    p = (procedimiento or "").lower()
    if any(k in p for k in ("vats", "uniportal", "toracica", "ivor_toracica")):
        return "vats"
    if any(k in p for k in ("pelvis", "resection", "colorrectal", "hemicolectomia", "tamis", "anastomosis_colon")):
        return "pelvis_recto"
    return "inguinal"


def _seg_dist(P, A, B):
    """(N,2) puntos -> (N,) distancia a la polilinea con vertices A[i] -> B[i]."""
    P = np.asarray(P, float); out = np.full(len(P), np.inf)
    for a, b in zip(A, B):
        ab = b - a; L2 = max(float(ab @ ab), 1e-18)
        t = np.clip(((P - a) @ ab) / L2, 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return out


class Zona:
    def __init__(self, zid, label, tipo, pts_xy, radio=0.0):
        self.id = zid; self.label = label; self.tipo = tipo
        self.pts = np.asarray(pts_xy, float).reshape(-1, 2); self.radio = float(radio)
        self.tris = np.zeros(0, np.int64); self.verts = np.zeros(0, np.int64)

    def contains(self, xy):
        """(N,2) -> (N,) bool: el punto cae dentro de la zona (vista en planta)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if self.tipo == "linea":
            return _seg_dist(xy, self.pts[:-1], self.pts[1:]) <= self.radio
        if self.tipo == "circulo":
            return np.linalg.norm(xy - self.pts[0][None], axis=1) <= self.radio
        a, b, c = self.pts[:3]

        def side(p, q, r):
            return (p[:, 0] - r[0]) * (q[1] - r[1]) - (q[0] - r[0]) * (p[:, 1] - r[1])
        d1 = side(xy, a, b); d2 = side(xy, b, c); d3 = side(xy, c, a)
        neg = (d1 < 0) | (d2 < 0) | (d3 < 0); pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        return ~(neg & pos)

    def centro(self):
        return self.pts.mean(0)


def zonas_preset(preset, field, structures=None):
    """Zonas del preset escaladas al campo (m). structures (procedimiento) sustituye la geometria por la real."""
    W, H = float(field[0]), float(field[1]); out = []
    for zid in PRESETS.get(preset, PRESETS["inguinal"]):
        z = ZONAS[zid]
        pts = [(u * W, v * H) for u, v in z["pts"]]; r = float(z.get("radio_mm", 0.0)) / 1000.0
        for s in structures or ():
            nm = _ascii(s.get("name", "")).lower()
            if any(k in nm for k in CLAVES.get(zid, ())) and len(s.get("pts", [])) >= 1:
                P = np.asarray(s["pts"], float)
                if len(P) >= 2 and z["tipo"] == "linea":
                    pts = [tuple(p[:2]) for p in P]; r = float(s.get("radius", 0.003)) + 0.003
                elif z["tipo"] == "circulo":
                    pts = [tuple(P[:, :2].mean(0))]
                break
        out.append(Zona(zid, z["label"], z["tipo"], pts, r))
    return out


def relieve_sintetico(field, z0, nx=36, ny=26, amp=0.003, zonas=()):
    """Malla de superficie (verts, tris) sobre el campo con relieve suave (para drills / sin malla de tejido); las
    estructuras tubulares levantan un poco el relieve (como vasos bajo el peritoneo)."""
    W, H = float(field[0]), float(field[1])
    xs = np.linspace(0, W, nx); ys = np.linspace(0, H, ny)
    X, Y = np.meshgrid(xs, ys)
    Z = z0 + amp * (0.5 * np.sin(2 * np.pi * X / W * 1.5) * np.cos(2 * np.pi * Y / H) + 0.3 * np.sin(2 * np.pi * Y / H * 2.0))
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    for zn in zonas:
        if zn.tipo == "linea":
            d = _seg_dist(V[:, :2], zn.pts[:-1], zn.pts[1:])
            V[:, 2] += 0.002 * np.exp(-0.5 * (d / max(zn.radio, 1e-4)) ** 2)
    idx = np.arange(nx * ny).reshape(ny, nx)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, 1:].ravel(); d = idx[1:, :-1].ravel()
    T = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return V, T.astype(np.int64)


class AnatomiaAR:
    def __init__(self, preset="inguinal", field=(0.1, 0.07), z0=0.0, structures=None, modo="quiz", cfg=None):
        c = dict(cfg or {})
        self.field = (float(field[0]), float(field[1])); self.z0 = float(z0); self.structures = list(structures or [])
        self.modo = modo if modo in ("quiz", "explorar") else "quiz"
        self.contacto = float(c.get("contacto_mm", CONTACTO_MM)) / 1000.0
        self.permanencia = float(c.get("permanencia_s", PERMANENCIA_S))
        self.activo = True
        self._mesh_fn = None; self.V = None; self.T = None; self._sint = True
        self.set_preset(preset)

    # --- configuracion
    def set_preset(self, preset):
        self.preset = preset if preset in PRESETS else "inguinal"
        self.zonas = zonas_preset(self.preset, self.field, self.structures)
        if self._sint or self.V is None:
            V, T = relieve_sintetico(self.field, self.z0, zonas=self.zonas)
            self._set_mesh(V, T, sint=True)
        else:
            self._build_patches()
        self.reset_quiz()
        return self.preset

    def next_preset(self):
        return self.set_preset(ORDEN_PRESETS[(ORDEN_PRESETS.index(self.preset) + 1) % len(ORDEN_PRESETS)])

    def set_mesh(self, V, T):
        """Malla 3D real (vertices (N,3), triangulos de superficie (M,3))."""
        self._set_mesh(V, T, sint=False)

    def _set_mesh(self, V, T, sint):
        self.V = np.asarray(V, float); self.T = np.asarray(T, np.int64).reshape(-1, 3); self._sint = bool(sint)
        self._build_patches()

    def _build_patches(self):
        V, T = self.V, self.T
        C = V[T].mean(1)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-18)
        up = nz > 0.3                                               # caras que miran a la optica (+z)
        # solo la capa visible: por zona, los triangulos cercanos a la altura maxima local
        e = np.linalg.norm(V[T[:, 1]] - V[T[:, 0]], axis=1)
        self.edge = float(np.median(e)) if len(e) else 0.002
        for z in self.zonas:
            m = z.contains(C[:, :2]) & up
            idx = np.nonzero(m)[0]
            if len(idx):
                zc = C[idx, 2]; top = float(np.percentile(zc, 95))
                idx = idx[zc >= top - max(0.006, 3 * self.edge)]
            z.tris = idx; z.verts = np.unique(T[idx].ravel()) if len(idx) else np.zeros(0, np.int64)
        self.version = getattr(self, "version", 0) + 1

    def reset_quiz(self):
        self.i = 0; self.aciertos = 0; self.errores = 0; self.detalle = []; self.brillo = {}; self.err_flash = {}
        self.tocando = {}; self._dwell = {}; self.mensaje = ""; self.version = getattr(self, "version", 0) + 1
        self.hechas = set()

    def objetivo(self):
        if self.modo != "quiz" or self.i >= len(self.zonas):
            return None
        return self.zonas[self.i]

    def completo(self):
        return self.modo == "quiz" and self.i >= len(self.zonas)

    # --- contacto
    def zona_en(self, p, V=None):
        """Zona que toca la punta p (o None): dentro de la zona en planta y a <= contacto (+ arista) del parche."""
        V = self.V if V is None else V
        p = np.asarray(p, float); best = None
        for z in self.zonas:
            if not len(z.verts) or not bool(z.contains(p[None, :2])[0]):
                continue
            d = float(np.min(np.linalg.norm(V[z.verts] - p[None], axis=1)))
            if d <= self.contacto + self.edge and (best is None or d < best[0]):
                best = (d, z)
        return None if best is None else best[1]

    def update(self, now, tools, V=None):
        """tools {mano: {'pos', 'role'?}}; V = posiciones actuales de la malla (None: las ultimas). -> eventos."""
        if V is not None:
            self.V = np.asarray(V, float)
        ev = []
        if not self.activo:
            return ev
        now = float(now)
        for h, tl in (tools or {}).items():
            if not tl or tl.get("pos") is None:
                self._dwell.pop(h, None); self.tocando.pop(h, None); continue
            if (tl.get("role") or ROL_ROMA) != ROL_ROMA:
                self._dwell.pop(h, None); self.tocando.pop(h, None); continue
            z = self.zona_en(tl["pos"])
            prev = self.tocando.get(h)
            if z is None:
                self._dwell.pop(h, None)
                if prev is not None:
                    self.tocando.pop(h, None); self.version += 1
                continue
            if prev != z.id:
                self.tocando[h] = z.id; self._dwell[h] = (z.id, now, False); self.version += 1
            zid, t0, done = self._dwell.get(h, (z.id, now, False))
            if done or now - t0 < self.permanencia:
                if not done:
                    self.brillo[z.id] = now + BRILLO_S
                continue
            self._dwell[h] = (zid, t0, True)
            self.brillo[z.id] = now + BRILLO_S; self.version += 1
            obj = self.objetivo()
            if obj is None:
                self.mensaje = z.label; ev.append(("explorar", z.id))
            elif z.id == obj.id:
                self.aciertos += 1; self.i += 1; self.hechas.add(z.id)
                self.detalle.append({"t": round(now, 2), "pedida": obj.id, "tocada": z.id, "ok": True})
                nxt = self.objetivo()
                self.mensaje = f"Correcto: {z.label}" + (f" · ahora: {nxt.label}" if nxt else " · ¡identificación completa!")
                ev.append(("acierto", z.id))
            elif z.id not in self.hechas:
                self.errores += 1; self.err_flash[z.id] = now + BRILLO_S
                self.detalle.append({"t": round(now, 2), "pedida": obj.id, "tocada": z.id, "ok": False})
                self.mensaje = f"Eso es {z.label}: busca {obj.label}"
                ev.append(("error", z.id))
        return ev

    # --- informe
    def report(self):
        return {"preset": self.preset, "modo": self.modo, "zonas": [z.id for z in self.zonas], "aciertos": int(self.aciertos),
                "errores": int(self.errores), "completo": bool(self.completo()), "detalle": list(self.detalle),
                "malla": "sintetica" if self._sint else "tejido"}

    def draw_key(self, now):
        lit = tuple(sorted(k for k, t in self.brillo.items() if t > now)) + tuple(sorted(k for k, t in self.err_flash.items() if t > now))
        q = None
        if lit and self.V is not None:
            q = tuple(int(round(float(self.V[z.verts, 2].mean()) * 2000)) for z in self.zonas if len(z.verts) and z.id in lit)
        return (self.activo, self.preset, self.version, lit, q, self.i)

    def lit(self, now):
        return {z.id for z in self.zonas if self.brillo.get(z.id, -1) > now or z.id in self.tocando.values()}

    # --- dibujo
    @staticmethod
    def _c(col, rgba):
        return (col[2], col[1], col[0], 255) if rgba else col

    def draw(self, img, proj, now, rgba=False):
        """Parches verdes semitransparentes pegados al relieve (posiciones actuales), etiqueta y objetivo."""
        if not self.activo or self.V is None:
            return 0
        import cv2
        H, W = img.shape[:2]; n = 0
        lit = self.lit(now)
        for z in self.zonas:
            err = self.err_flash.get(z.id, -1) > now
            if not len(z.tris) or not (z.id in lit or err or z.id in self.hechas):
                continue
            P = self.V[self.T[z.tris]].reshape(-1, 3)
            px, _ = proj(P + np.array([0.0, 0.0, 0.0003]))
            if px is None:
                continue
            polys = np.round(px).astype(np.int32).reshape(-1, 3, 2)
            x, y, ww, hh = cv2.boundingRect(polys.reshape(-1, 1, 2))
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + ww + 1), min(H, y + hh + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            col = COL_ERROR if err else (COL_VERDE if z.id in lit else COL_HECHA)
            alpha = 0.45 if (z.id in lit or err) else 0.18
            roi = img[y0:y1, x0:x1]; over = roi.copy()
            cv2.fillPoly(over, list((polys - np.array([[x0, y0]])).reshape(-1, 3, 1, 2)), self._c(col, rgba))
            cv2.addWeighted(over, alpha, roi, 1.0 - alpha, 0, dst=roi)
            if z.id in lit or err:
                c = self.V[z.verts].mean(0)
                pc, _ = proj(c[None] + np.array([[0.0, 0.0, 0.002]]))
                if pc is not None:
                    txt = _ascii(z.label); k = max(0.6, min(1.6, H / 720.0))
                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, 1)
                    tx, ty = int(pc[0, 0]) - tw // 2, int(pc[0, 1]) - int(8 * k)
                    cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), self._c((25, 25, 25), rgba), -1)
                    cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * k, self._c(col, rgba), 1, cv2.LINE_AA)
            n += 1
        return n

    def hud_text(self):
        obj = self.objetivo()
        base = f"Anatomía AR ({self.preset}) · {self.aciertos} aciertos / {self.errores} errores"
        if obj is not None:
            base += f" · Toca con la pinza roma: {obj.label}"
        elif self.completo():
            base += " · ¡completa!"
        if self.mensaje:
            base += f" · {self.mensaje}"
        return base + "  (A salir, D preset)"

    def draw_hud(self, img, rgba=False):
        if not self.activo:
            return 0
        import cv2
        H, W = img.shape[:2]; k = max(0.6, min(1.6, H / 720.0))
        txt = _ascii(self.hud_text())
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, 1)
        x0 = (W - tw) // 2; y0 = int(H * 0.10)
        cv2.rectangle(img, (x0 - int(6 * k), y0 - th - int(6 * k)), (x0 + tw + int(6 * k), y0 + int(6 * k)), self._c((25, 45, 25), rgba), -1)
        cv2.putText(img, txt, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, self._c((150, 255, 150), rgba), 1, cv2.LINE_AA)
        return 1
