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
from endotrainer import shared
from endotrainer.core.tissue import TissueSim

_D = shared.data()["dissection"]
G = float(_D["grid_px_per_unit"])   # px de mascara por unidad normalizada


class Dissection(Overlay):
    mode_id = 6
    FIELD = [tuple(p) for p in _D["field"]]
    TARGET = [tuple(p) for p in _D["target"]]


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
        if getattr(self, "tissue", None) is not None:
            self.tissue.reset()
        for s in getattr(self, "anatomy", []):
            if hasattr(s, "rest_pts"):
                s.pts = list(s.rest_pts)

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.radius = float(self.cfg.get("dissection_radius", _D["radius"]))
        self.fat_alpha = float(self.cfg.get("fat_opacity", _D["fat_opacity"]))
        self.show_hidden = bool(self.cfg.get("show_hidden_outline", False))
        tc = shared.data().get("tissue", {})
        self.tissue = TissueSim(tc) if tc.get("enabled", False) and self.cfg.get("tissue", True) else None
        self.reset()
        for s in self.anatomy:
            s.rest_pts = list(s.pts)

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

    def fat_at(self, x, y):
        mx, my = int((x + MODEL_XM) * G), int((y + MODEL_YM) * G)
        return 0 <= mx < self.fat.shape[1] and 0 <= my < self.fat.shape[0] and bool(self.fat[my, mx])

    def clear_disk(self, x, y, radius):
        cv2.circle(self.fat, (int((x + MODEL_XM) * G), int((y + MODEL_YM) * G)), max(1, int(radius * G)), 0, -1)

    def update_grasp(self, tips, utips, grasp, T, now):
        """tips: todas las puntas (px); utips: las que pueden retirar grasa (segun require_jaw)."""
        self.update(utips, T, now)
        if self.tissue is None:
            return []
        ntips = {k: (T.to_norm(*p) if p is not None else None) for k, p in tips.items()}
        vessels = [s for s in self.anatomy if s.kind in ("arteria", "vena")]

        def vessel_dist(x, y):
            p = T.to_px_f(x, y)
            best = min(((s.distance_px(p, T) / T.u, s.name) for s in vessels), default=(1e9, None))
            return best
        ev = self.tissue.step(ntips, dict(grasp.state), self.fat_at, now, vessel_dist)
        for e in ev:   # el desgarro arranca el paquete de grasa traccionado
            self.clear_disk(e["x"], e["y"], self.tissue.cfg["tear_clear_radius"])
            if self.t0 is None:
                self.t0 = now
        for s in self.anatomy:   # ganglios se mueven con su paquete de grasa; vasos/nervios fijos
            if s.kind == "ganglio":
                s.pts = [(x + dx, y + dy) for (x, y) in s.rest_pts for dx, dy in [self.tissue.disp_at(x, y)]]
        return ev

    def banner(self, now):
        t = self.tissue
        if t is None:
            return None
        if t.banner:
            return ("peligro", t.banner)
        for h, g in t.grab.items():
            return ("objetivo", f"Tracción {h}: {t.traction(h, self._last_ntip(h)):.2f} / {t.cfg['tear_traction']}") if self._last_ntip(h) and t.traction(h, self._last_ntip(h)) > t.cfg["warn_traction"] else None
        return None

    def _last_ntip(self, h):
        g = self.tissue.grab.get(h)
        return None if g is None else tuple(self.tissue.x[g["idx"][0]] - g["off"][0])

    def exposure(self, st):
        """Fraccion visible (sin grasa) de una estructura, muestreada en el espacio del modelo."""
        m = np.zeros_like(self.fat)
        P = self._poly(getattr(st, "rest_pts", st.pts))
        if st.kind == "ganglio":
            cv2.circle(m, tuple(P[0]), max(1, int(st.width * G)), 255, -1)
        else:
            cv2.polylines(m, [P], False, 255, max(1, int(st.width * G)))
        n = (m > 0).sum()
        return 1.0 if n == 0 else 1.0 - float(((m > 0) & (self.fat > 0)).sum()) / n

    def metrics(self, now=None):
        cleared = 1.0 - float(((self.target > 0) & (self.fat > 0)).sum()) / self.target_px
        nodes = [s for s in self.anatomy if s.kind == "ganglio"]
        exposed = sum(1 for s in nodes if self.exposure(s) >= _D["node_exposed_fraction"])
        t = 0.0 if self.t0 is None else ((now or time.time()) - self.t0)
        return {"zona_objetivo_despejada_pct": round(100 * cleared, 1), "ganglios_expuestos": exposed,
                "ganglios_total": len(nodes), "tiempo_s": round(t, 1),
                **({"tejido": self.tissue.report()} if self.tissue is not None else {})}

    def labels_visible(self, st):
        return self.exposure(st) > _D["label_visible_fraction"]

    def draw(self, cv, step):
        T = cv.T
        tgt = T.to_px_many(self.TARGET).round().astype(np.int32)

        def fat_layer(frame):
            A = T.model_to_display_matrix(G)
            fat, tex = self.deformed()
            m = cv2.warpAffine(fat, A, (cv.w, cv.h), flags=cv2.INTER_LINEAR)
            tex = cv2.warpAffine(tex, A, (cv.w, cv.h), flags=cv2.INTER_LINEAR)
            a = (m.astype(np.float32) / 255.0 * self.fat_alpha)[..., None]
            frame[:] = (frame * (1 - a) + tex * a).astype(np.uint8)
            self.draw_tissue_marks(frame, T)
        cv.post_fill.append(fat_layer)
        cv.polyline(tgt, "objetivo", 2, closed=True)
        if self.show_hidden:
            for st in self.anatomy:
                if st.critical:
                    cv.polyline(st.px(T).round().astype(np.int32), "peligro", 1)

    # --- tejido: deformacion de la grasa + sangrado ---
    def deformed(self):
        t = self.tissue
        if t is None or t.max_disp() < 1e-3:
            return self.fat, self.tex
        H, W = self.fat.shape
        D = (t.x - t.rest).reshape(t.ny, t.nx, 2).astype(np.float32) * G
        dx = cv2.resize(D[..., 0], (W, H), interpolation=cv2.INTER_LINEAR)
        dy = cv2.resize(D[..., 1], (W, H), interpolation=cv2.INTER_LINEAR)
        X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        mx, my = X - dx, Y - dy     # inversa aproximada: el pixel p viene de p - d(p)
        return (cv2.remap(self.fat, mx, my, cv2.INTER_LINEAR, borderValue=0),
                cv2.remap(self.tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))

    def draw_tissue_marks(self, frame, T):
        t = self.tissue
        if t is None:
            return
        now = t.last_now
        ov = frame.copy()
        for (x, y), t0 in t.bleeds:
            k = min(1.0, max(0.0, (now - t0) / t.cfg["bleed_s"]))
            dx, dy = t.disp_at(x, y)
            c = T.to_px(x + dx, y + dy); r = max(3, int((0.025 + 0.03 * k) * T.u))
            cv2.circle(ov, c, r, (20, 20, 150), -1)
            cv2.circle(ov, (c[0] + r // 2, c[1] + r), max(2, r // 2), (10, 10, 120), -1)   # goteo
        for (a, b), k in zip(*t.strained_edges()):   # malla visible donde el tejido se estira (amarillo -> rojo)
            if not self.fat_at(*((t.rest[a] + t.rest[b]) / 2)):
                continue
            col = (0, int(230 * (1 - k)), 255)
            cv2.line(ov, T.to_px(*t.x[a]), T.to_px(*t.x[b]), col, 1, cv2.LINE_AA)
        for h, g in t.grab.items():
            p0 = T.to_px(*g["tip0"]); tip = self._last_ntip(h)
            tr = t.traction(h, tip); col = (0, 0, 255) if tr > t.cfg["warn_traction"] else (0, 220, 255)
            cv2.line(ov, p0, T.to_px(*tip), col, 2, cv2.LINE_AA); cv2.circle(ov, p0, 4, col, -1)
        cv2.addWeighted(ov, 0.85, frame, 0.15, 0, frame)
