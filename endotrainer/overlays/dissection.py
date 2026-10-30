"""Modo 6: diseccion linfatica interactiva. Una capa de grasa virtual cubre el campo pelvico; donde pasa la punta
(radio de diseccion configurable) la grasa se retira y aparecen ganglios, vasos y nervio. Anatomia APROXIMADA.
La mascara vive en el espacio del MODELO (normalizado) y se proyecta con la misma Transform que el dibujo."""
import time
import cv2
import numpy as np
from endotrainer.core.anatomy import draw_structure
from endotrainer.core.drawing import bgr
from endotrainer.core.geometry import MODEL_XM, MODEL_YM
from .base import Overlay
from .lymphadenectomy import pelvic_anatomy

G = 200.0   # px de mascara por unidad normalizada


class Dissection(Overlay):
    name, title = "Disección linfática", "DISECCIÓN LINFÁTICA INTERACTIVA"
    legend = [("grasa", "Grasa a retirar (pasa la punta)"), ("objetivo", "Zona objetivo / ganglios"),
              ("arteria", "Arteria"), ("vena", "Vena"), ("nervio", "Nervio"), ("peligro", "Halo rojo: no-go (alerta)")]
    steps = ["Retira la grasa de la fosa obturatriz (contorno amarillo) con pases cortos.",
             "Expón los ganglios sin tocar el nervio obturador ni los vasos ilíacos.",
             "Completa ≥ 90 % de la zona objetivo con 0 invasiones."]
    FIELD = [(-1.15, -0.85), (0.85, -0.85), (0.85, 0.80), (-1.15, 0.80)]
    TARGET = [(-0.25, -0.45), (0.55, -0.45), (0.60, 0.45), (-0.45, 0.45)]

    def build_anatomy(self):
        return pelvic_anatomy()

    def reset(self):
        H, W = int(2 * MODEL_YM * G), int(2 * MODEL_XM * G)
        self.fat = np.zeros((H, W), np.uint8)
        cv2.fillPoly(self.fat, [self._poly(self.FIELD)], 255)
        self.target = np.zeros_like(self.fat); cv2.fillPoly(self.target, [self._poly(self.TARGET)], 255)
        self.target_px = max(1, int((self.target > 0).sum()))
        self.t0 = None; self.t_last = None
        # textura de grasa (lobulillos) fija
        rng = np.random.default_rng(7)
        tex = np.zeros((H, W, 3), np.uint8); tex[:] = bgr("grasa")
        for _ in range(900):
            c = (int(rng.integers(0, W)), int(rng.integers(0, H)))
            cv2.circle(tex, c, int(rng.integers(6, 18)), tuple(int(v * rng.uniform(0.8, 1.05)) for v in bgr("grasa")), -1)
        self.tex = cv2.GaussianBlur(tex, (9, 9), 0)

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.radius = float(self.cfg.get("dissection_radius", 0.06))
        self.fat_alpha = float(self.cfg.get("fat_opacity", 0.75))
        self.show_hidden = bool(self.cfg.get("show_hidden_outline", False))
        self.reset()

    def _poly(self, pts):
        return np.array([((x + MODEL_XM) * G, (y + MODEL_YM) * G) for x, y in pts], np.int32)

    def update(self, tips, T, now):
        r = max(1, int(self.radius * G))
        for p in tips.values():
            if p is None:
                continue
            x, y = T.to_norm(*p)
            mx, my = int((x + MODEL_XM) * G), int((y + MODEL_YM) * G)
            if 0 <= mx < self.fat.shape[1] and 0 <= my < self.fat.shape[0] and self.fat[my, mx]:
                if self.t0 is None:
                    self.t0 = now
                self.t_last = now
            cv2.circle(self.fat, (mx, my), r, 0, -1)

    def exposure(self, st):
        """Fraccion visible (sin grasa) de una estructura, muestreada en el espacio del modelo."""
        m = np.zeros_like(self.fat)
        P = self._poly(st.pts)
        if st.kind == "ganglio":
            cv2.circle(m, tuple(P[0]), max(1, int(st.width * G)), 255, -1)
        else:
            cv2.polylines(m, [P], False, 255, max(1, int(st.width * G)))
        n = (m > 0).sum()
        return 1.0 if n == 0 else 1.0 - float(((m > 0) & (self.fat > 0)).sum()) / n

    def metrics(self, now=None):
        cleared = 1.0 - float(((self.target > 0) & (self.fat > 0)).sum()) / self.target_px
        nodes = [s for s in self.anatomy if s.kind == "ganglio"]
        exposed = sum(1 for s in nodes if self.exposure(s) >= 0.6)
        t = 0.0 if self.t0 is None else ((now or time.time()) - self.t0)
        return {"zona_objetivo_despejada_pct": round(100 * cleared, 1), "ganglios_expuestos": exposed,
                "ganglios_total": len(nodes), "tiempo_s": round(t, 1)}

    def labels_visible(self, st):
        return self.exposure(st) > 0.3

    def draw(self, cv, step):
        T = cv.T
        tgt = T.to_px_many(self.TARGET).round().astype(np.int32)

        def fat_layer(frame):
            A = T.model_to_display_matrix(G)
            m = cv2.warpAffine(self.fat, A, (cv.w, cv.h), flags=cv2.INTER_LINEAR)
            tex = cv2.warpAffine(self.tex, A, (cv.w, cv.h), flags=cv2.INTER_LINEAR)
            a = (m.astype(np.float32) / 255.0 * self.fat_alpha)[..., None]
            frame[:] = (frame * (1 - a) + tex * a).astype(np.uint8)
        cv.post_fill.append(fat_layer)
        cv.polyline(tgt, "objetivo", 2, closed=True)
        if self.show_hidden:
            for st in self.anatomy:
                if st.critical:
                    cv.polyline(st.px(T).round().astype(np.int32), "peligro", 1)
