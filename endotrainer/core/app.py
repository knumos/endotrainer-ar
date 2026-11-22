"""Loop principal: modos, pasos, anatomia + alertas, tracking de dos manos, raton, bisel 30°, sesiones."""
import json, math, os, time
from datetime import datetime
import cv2
import numpy as np
from endotrainer import shared
from endotrainer.core import drawing
from endotrainer.core.alerts import AlertManager
from endotrainer.core.suture import SutureMonitor
from endotrainer.tracking.thread import ThreadDetector
from endotrainer.core.anatomy import draw_structure
from endotrainer.core.camera import Camera, ScoringClock, synthetic_frame, camera_kwargs
from endotrainer.core.storage import private_dir, private_png
from endotrainer.core.drawing import Canvas
from endotrainer.core.geometry import bevel_transform, REF_W, REF_H, HALF
from endotrainer.core.hud import draw_hud, HUD_MS_EVERY
from endotrainer.core.grasp import GraspMonitor, CLOSED, OPEN
from endotrainer.core.session import Session
from endotrainer.overlays import build_modes
from endotrainer.tracking import ColorMarkerTracker
from endotrainer.tracking.color_marker import DEFAULT_MARKERS, grasp_cfg, tracker_kwargs, sanitize_markers

WINDOW = "Endotrainer AR - Anastomosis / LND / TAMIS / VATS"
KEYS_MODE = {ord(str(i)): i for i in range(7)}


class State:
    def __init__(self, cfg):
        self.cfg = cfg
        drawing.set_palette(cfg.get("colors_rgb"))
        self.modes = build_modes(cfg.get("overlays", {}))
        self.mode = cfg.get("start_mode", 0)
        self.steps = {k: 0 for k in self.modes}
        ui = cfg.get("ui", {})
        self.show_help = ui.get("show_help", True)
        self.alpha = cfg.get("overlay", {}).get("alpha", shared.data()["overlay"]["alpha"])
        self.use_pil = ui.get("use_pil_text", True)
        self.status_suffix = ui.get("status_suffix", "Cámara USB 30°")
        o = cfg.get("optic", {})
        self.bevel, self.bevel_step = float(o.get("bevel_deg", 0)), float(o.get("bevel_step_deg", shared.data()["optic"]["bevel_step_deg"]))
        self.horizon_lock, self.bevel_offset = bool(o.get("horizon_lock", False)), float(o.get("bevel_offset", shared.data()["optic"]["bevel_offset"]))
        t = cfg.get("tracking", {})
        self.markers = {k: {**DEFAULT_MARKERS.get(k, {}), **v} for k, v in (t.get("markers") or DEFAULT_MARKERS).items()}
        self.markers, self.color_warnings = sanitize_markers(self.markers)   # 1.3.21: rango imposible -> fabrica + aviso
        for w_ in self.color_warnings:
            print("[aviso color]", w_)
        self.make_tracker = lambda: ColorMarkerTracker(self.markers, t.get("min_area", 80), t.get("trail_len", 40),
                                                       t.get("smoothing", 0.5), t.get("hold_frames", 5), **tracker_kwargs(t))
        self.tracker = self.make_tracker() if t.get("enabled", True) else None
        self.mouse_hand = cfg.get("mouse", {}).get("hand", "izquierda")
        self.mouse_tip, self.calibrating = None, False
        self.alerts = AlertManager(cfg.get("alerts", {}))
        self.grasp = GraspMonitor(grasp_cfg({**shared.data()["grasp"], **cfg.get("grasp", {})}, t))
        self.mouse_jaw_closed = False       # tecla g: cierra/abre la pinza simulada con el raton
        self.jaw_cal, self.jaw_cal_closed, self.msg = None, None, ("AVISO: " + self.color_warnings[0]) if self.color_warnings else ""
        sc = {**shared.data()["suture"], **cfg.get("suture", {})}
        self.thread = ThreadDetector(sc)
        self.suture = SutureMonitor(sc, self.modes[1].n_steps() if 1 in self.modes else 8)
        self.thread_cal, self.thread_pts = False, None
        self.session = Session()
        from endotrainer.tracking.quality import TrackingQuality
        self.tq = TrackingQuality()
        self.scoring_clock = ScoringClock()
        self.prev_tips, self.tips, self.dets, self.last_out = {}, {}, [], None
        self.hand_names = {k: v.get("label", k) for k, v in self.markers.items()}

    def step(self, delta):
        ov = self.modes.get(self.mode)
        if ov and ov.n_steps():
            self.steps[self.mode] = (self.steps[self.mode] + delta) % ov.n_steps()

    def reset_counters(self):
        self.alerts.reset(); self.session.path = {}; self.grasp.reset(); self.suture.reset(); self.tq.reset()
        for ov in self.modes.values():
            ov.reset()

    def transform(self, w, h):
        ov = self.modes.get(self.mode)
        return bevel_transform(w, h, self.bevel, self.horizon_lock, ov.scale if ov else 1.0, self.bevel_offset)


def display_frame(raw, st):
    """Contra-rota el video si el horizonte esta bloqueado (la escena gira -bisel al rotar la optica)."""
    if not st.horizon_lock or st.bevel % 360 == 0:
        return raw
    h, w = raw.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -st.bevel, 1.0)
    return cv2.warpAffine(raw, M, (w, h))


def process(raw, st, now):
    disp = display_frame(raw, st)
    h, w = disp.shape[:2]
    T = st.transform(w, h)
    tips = {k: None for k in st.markers}
    st.dets = []
    if st.tracker is not None:
        st.dets = st.tracker.update(disp, shared.data()["grasp"]["max_jaw_distance"] * T.u,
                                    shared.data()["grasp"]["second_blob_min_ratio"])
        tips.update(st.tracker.tips(st.dets))
    base_u = min(w / REF_W, h / REF_H) * HALF
    openings = {k: None for k in st.markers}
    if st.tracker is not None:
        for k in st.markers:
            o = st.tracker.opening.get(k)
            openings[k] = None if (o is None or tips.get(k) is None) else st.tracker.opening_units(o, base_u)
    if st.mouse_tip is not None:
        tips[st.mouse_hand] = st.mouse_tip
        g = st.grasp.cfg
        openings[st.mouse_hand] = 0.0 if st.mouse_jaw_closed else 2 * g["open_threshold"]
    st.openings = openings
    if st.mode == 1 and 1 in st.modes:      # hilo de sutura: punto numerado hecho cuando el hilo pasa por el
        st.thread_pts = st.thread.points(disp, T)
        rec = st.suture.update(st.thread_pts, st.steps[1], now)
        if rec is not None:
            st.msg = st.suture.last_feedback
            if st.suture.cfg.get("auto_advance", True) and st.steps[1] + 1 < st.modes[1].n_steps():
                st.steps[1] += 1
        st.modes[1].suture_done = st.suture.done
    else:
        st.thread_pts = None
    for k, p in tips.items():
        q = st.prev_tips.get(k)
        if p is not None and q is not None:
            d = math.hypot(p[0] - q[0], p[1] - q[1]) / base_u
            if d > 0.004:
                st.session.add_path(k, d)
    st.prev_tips, st.tips = dict(tips), tips
    ov = st.modes.get(st.mode)
    if ov:
        st.alerts.update(tips, ov.anatomy, T, now, ov.collision, st.hand_names)
        held = (st.tracker.held_hands() if st.tracker is not None and hasattr(st.tracker, "held_hands") else set()) - {st.mouse_hand if st.mouse_tip is not None else None}
        stale = st.tracker.stale_hands() if st.tracker is not None and hasattr(st.tracker, "stale_hands") else None
        st.grasp.update(openings, tips, ov.anatomy, T, now, held=held, stale=stale)
        req = shared.data()["dissection"].get("require_jaw", "any")
        want = {"closed": CLOSED, "open": OPEN}.get(req)
        utips = tips if want is None else {k: (p if st.grasp.state.get(k) == want else None) for k, p in tips.items()}
        ov.update(utips, T, now) if not hasattr(ov, "update_grasp") else ov.update_grasp(tips, utips, st.grasp, T, now)
    else:
        st.alerts.levels, st.alerts.banner = {}, None
    if st.tracker is not None:
        st.tq.update(st.tracker, st.grasp, now)          # 1.3.26: calidad del tracking (solo informe)
    st.session.tick(ov.name if ov else "Sin overlay", now)
    return disp, T


def draw(disp, st, T, now, fps=0.0, cam_status=""):
    cv = Canvas(disp.copy(), st.alpha, st.use_pil, T)
    ov = st.modes.get(st.mode)
    metrics = None
    if ov:
        ov.draw(cv, st.steps[st.mode])
        interactive = hasattr(ov, "labels_visible")
        for s in ov.anatomy:
            vis = ov.labels_visible(s) if interactive else True
            draw_structure(cv, s, st.alerts.levels.get(s.name, 0), show_label=vis, outline=vis)
        a = st.alerts
        metrics = [f"Invasiones: {a.invasions}" + (f" · Choques: {a.collisions}" if ov.collision else "")]
        metrics += [f"  {k}: {v}" for k, v in a.per_structure.items()]
        if st.session.path:
            metrics.append("Recorrido " + " · ".join(f"{st.hand_names.get(k, k)} {v:.2f}" for k, v in st.session.path.items()))
        m = ov.metrics(now) if interactive else {}
        if m:
            metrics += [f"Zona despejada: {m['zona_objetivo_despejada_pct']} %",
                        f"Ganglios expuestos: {m['ganglios_expuestos']}/{m['ganglios_total']}", f"Tiempo: {m['tiempo_s']} s"]
            if "tejido" in m:
                tj = m["tejido"]
                metrics.append(f"Tracciones: {tj['agarres_grasa']} · máx {tj['traccion_max']:.2f} · Desgarros: {tj['desgarros']}")
    if ov and st.mode == 1:
        r = st.suture.report()
        metrics.append(f"Puntos con hilo: {r['puntos_hechos']}/{r['puntos_total']} ({st.thread.color})")
        if r["espaciado_medio"] is not None:
            metrics.append(f"Espaciado medio {r['espaciado_medio']:.3f} · CV {r['espaciado_cv']:.2f}")
        if r["tension"]:
            metrics.append("Tensión: " + " · ".join(f"{k} {v}" for k, v in r["tension"].items()))
        if st.thread_pts is not None:
            metrics.append(f"Hilo: {len(st.thread_pts)} px · en punto {st.suture.last_count}")
    for k, p in st.tips.items():
        if p is None:
            continue
        col = st.markers[k].get("color", "mano_der")
        ring = "peligro" if st.alerts.collision_now else col
        cv.circle_px((int(p[0]), int(p[1])), cv.sc(13), ring, 3)
        cv.text(st.hand_names.get(k, k), (int(p[0]) + cv.sc(16), int(p[1]) - cv.sc(12)), col, 13, True, "lm")
    hands = {k: (st.tips.get(k) is not None, st.hand_names.get(k, k), st.markers[k].get("color", "mano_der"),
                 st.grasp.state.get(k)) for k in st.markers}
    if metrics is not None:
        g = st.grasp
        if g.grasps:
            metrics.append("Agarres " + " · ".join(f"{st.hand_names.get(k, k)} {v}" for k, v in g.grasps.items()) +
                           (" · cerrada " + " · ".join(f"{v:.1f}s" for v in g.closed_time.values()) if g.closed_time else ""))
        if g.critical:
            metrics.append(f"Pinza sobre crítica: {g.critical}")
    extra = " · ".join(x for x in [cam_status, "CALIBRANDO: clic izq./der. sobre el marcador" if st.calibrating else "",
                                    f"CALIBRANDO HILO ({st.thread.color}): clic sobre el hilo" if st.thread_cal else "",
                                    st.msg,
                                    f"Opacidad {st.alpha:.2f}"] if x)
    draw_hud(cv, ov.name if ov else "Sin overlay", ov, st.steps.get(st.mode, 0), fps, extra, st.show_help,
             st.status_suffix, hands if st.tracker or st.mouse_tip else None,
             (ov.banner(now) if ov and hasattr(ov, "banner") and ov.banner(now) and not st.grasp.banner and not st.alerts.collision_now else
              ("peligro", st.grasp.banner) if st.grasp.banner and not (st.alerts.banner and st.alerts.banner[0] == "peligro" and st.alerts.collision_now)
              else st.alerts.banner), metrics,
             st.bevel, st.horizon_lock)
    out = cv.compose()
    if st.thread_pts is not None and len(st.thread_pts):   # pixeles de hilo detectados (para comprobar la segmentacion)
        P = np.asarray(T.to_px_many(st.thread_pts[::3])).round().astype(int)
        ok = (P[:, 0] >= 0) & (P[:, 0] < out.shape[1]) & (P[:, 1] >= 0) & (P[:, 1] < out.shape[0])
        out[P[ok, 1], P[ok, 0]] = (255, 80, 255)
    if st.tracker is not None:
        st.tracker.draw(out, st.dets)
    st.last_out = out
    return out


def jaw_calibration_step(st):
    """Tecla j (web: boton): 1) pinzas CERRADAS -> j, 2) pinzas ABIERTAS -> j. Ajusta los umbrales por mano."""
    if st.jaw_cal is None:
        st.jaw_cal, st.msg = "closed", "PINZA: cierra ambas pinzas y pulsa j"
    elif st.jaw_cal == "closed":
        st.jaw_cal_closed = dict(getattr(st, "openings", {}))
        # 1.3.26: area del blob cerrado (cintas fusionadas) por mano; solo la usa tracking.jaw_robust (OFF por defecto)
        tr = st.tracker
        st.jaw_cal_closed_area = ({k: tr.closed_blob_area(k) for k in tr.markers} if tr is not None and hasattr(tr, "closed_blob_area") else {})
        st.jaw_cal, st.msg = "open", "PINZA: abre ambas pinzas del todo y pulsa j"
    else:
        try:
            r = st.grasp.calibrate(st.jaw_cal_closed or {}, dict(getattr(st, "openings", {})))
            st.msg = "Pinza calibrada: " + ", ".join(f"{st.hand_names.get(k, k)} {a:.3f}/{b:.3f}" for k, (a, b) in r.items())
            print("[pinza]", r, "(copialo a config.yaml -> grasp)")
        except ValueError as e:
            st.msg = str(e)
        ca = {k: round(v, 1) for k, v in (getattr(st, "jaw_cal_closed_area", None) or {}).items() if v}
        if ca and st.tracker is not None and hasattr(st.tracker, "set_closed_area"):
            st.tracker.set_closed_area(ca)
            print("[pinza] area cerrada px", ca, "(copialo a config.yaml -> tracking.jaw_closed_area_px; solo jaw_robust)")
        st.jaw_cal = None


def render(frame, st, fps=0.0, cam_status="", now=None, fresh=True):
    now = st.scoring_clock.advance(time.time() if now is None else now, fresh)
    if fresh:
        disp, T = process(frame, st, now)
    else:
        # Do not update tracker, tissue, alerts, grasp, paths or session time.
        st.prev_tips = {}
        disp = display_frame(frame, st)
        T = st.transform(*disp.shape[1::-1])
        cam_status = "IMAGEN CONGELADA / SIN IMAGEN NUEVA - puntuacion en pausa · " + cam_status
    return draw(disp, st, T, now, fps, cam_status)


# ---------------- demos / render headless ----------------
def _settle(st, w, h, tips, now, n=6, frames=None):
    out = None
    for i in range(n):
        out = render(synthetic_frame(w, h, tips=tips), st, 0.0, "Demo (sin cámara)", now + i * 0.04)
    return out


def demo_dissection_path(T):
    pts = []
    for row, y in enumerate(np.linspace(-0.38, 0.38, 7)):
        xs = np.linspace(-0.15, 0.5, 14)
        xs = xs if row % 2 == 0 else xs[::-1]
        pts += [T.to_px(x, y) for x in xs]
    return pts


def render_all(outdir, w, h, cfg):
    os.makedirs(outdir, exist_ok=True)
    st = State(cfg)
    t0 = 1000.0
    for m in [0] + list(st.modes):
        st.mode = m
        p = os.path.join(outdir, f"mode_{m}.png")
        cv2.imwrite(p, render(synthetic_frame(w, h), st, 0.0, "Modo prueba (sin cámara)", t0)); print("OK", p)
    st.mode, st.steps[1] = 1, 3
    cv2.imwrite(os.path.join(outdir, "mode_1_step4.png"), render(synthetic_frame(w, h), st, 0.0, "", t0))
    st.steps[1] = 0
    # Mode 2: punta izquierda tocando el ureter, derecha en zona de aviso del N. obturador
    st = State(cfg); st.mode = 2; T = st.transform(w, h)
    ure = next(s for s in st.modes[2].anatomy if s.name.startswith("Uréter"))
    obt = next(s for s in st.modes[2].anatomy if s.name.startswith("N. obturador"))
    tips = {"izquierda": T.to_px(*ure.pts[2]), "derecha": T.to_px(obt.pts[1][0] + 0.09, obt.pts[1][1])}
    cv2.imwrite(os.path.join(outdir, "demo_mode2_alert.png"), _settle(st, w, h, tips, t0)); print("OK demo_mode2_alert")
    # Mode 5: choque de instrumentos
    st = State(cfg); st.mode = 5; T = st.transform(w, h)
    tips = {"izquierda": T.to_px(0.20, 0.20), "derecha": T.to_px(0.27, 0.22)}
    cv2.imwrite(os.path.join(outdir, "demo_mode5_collision.png"), _settle(st, w, h, tips, t0)); print("OK demo_mode5_collision")
    # Pinza: izquierda abierta lejos -> cerrada sobre el ureter (evento 'pinza sobre estructura critica'); derecha abierta
    st = State(cfg); st.mode = 2; T = st.transform(w, h)
    ure = next(s for s in st.modes[2].anatomy if s.name.startswith("Uréter"))
    cu, fr, rd = T.to_px(*ure.pts[2]), T.to_px(0.45, 0.30), T.to_px(0.75, 0.45)
    jaw = int(0.12 * T.u)
    now = t0
    for p, op in [(fr, jaw), (fr, 0), (fr, jaw), (cu, jaw)]:
        out = _settle(st, w, h, {"izquierda": (p[0], p[1], op), "derecha": (rd[0], rd[1], jaw)}, now, 3); now += 0.3
    cv2.imwrite(os.path.join(outdir, "demo_jaws_open.png"), out)
    out = _settle(st, w, h, {"izquierda": (cu[0], cu[1], 0), "derecha": (rd[0], rd[1], jaw)}, now, 3)
    cv2.imwrite(os.path.join(outdir, "demo_jaws_closed_critical.png"), out); print("OK demo_jaws", st.grasp.report())
    # Mode 4 con bisel 45° (libre y con horizonte fijo)
    for lock in (False, True):
        st = State(cfg); st.mode = 4; st.bevel = 45; st.horizon_lock = lock
        n = f"demo_mode4_bevel45_{'lock' if lock else 'free'}.png"
        cv2.imwrite(os.path.join(outdir, n), render(synthetic_frame(w, h), st, 0.0, "", t0)); print("OK", n)
    # Mode 6: diseccion guionizada con tracking real sobre frames sinteticos + alerta final
    st = State(cfg); st.mode = 6; T = st.transform(w, h)
    path = demo_dissection_path(T)
    now = t0
    right_park = T.to_px(0.75, 0.6)
    jaw = int(0.12 * T.u)   # pinzas ABIERTAS: con require_jaw=open retiran grasa
    for i, p in enumerate(path[: int(len(path) * 0.7)]):
        render(synthetic_frame(w, h, tips={"izquierda": (*p, jaw), "derecha": (*right_park, jaw)}), st, 0.0, "", now); now += 0.25
    nerve = next(s for s in st.modes[6].anatomy if s.name.startswith("N. obturador"))
    hit = T.to_px(*nerve.pts[1])
    out = _settle(st, w, h, {"izquierda": (*hit, jaw), "derecha": (*right_park, jaw)}, now, 6)
    cv2.imwrite(os.path.join(outdir, "demo_mode6_dissection.png"), out); print("OK demo_mode6_dissection", st.modes[6].metrics(now))
    stem, rep = st.session.save(st, st.alerts, out, os.path.join(outdir, "sessions"), with_image=True)
    tissue_demo(outdir, w, h, cfg)
    suture_demo(outdir, w, h, cfg)
    return rep


def suture_demo(outdir, w, h, cfg, save=True):
    """Modo 1 con hilo violeta sintetico segmentado de verdad: el hilo va pasando por los puntos y el monitor los marca."""
    from endotrainer.core.suture import demo_thread
    st = State(cfg); st.mode = 1; T = st.transform(w, h)
    sd = shared.data()["suture"]; demo = sd["demo"]; bgr = sd["colors"][st.thread.color]["bgr_demo"]
    n, now, frames, times = st.modes[1].n_steps(), 1000.0, {}, []
    park = {"izquierda": (*T.to_px(-0.9, 0.6), int(0.12 * T.u)), "derecha": (*T.to_px(0.9, 0.6), int(0.12 * T.u))}
    for k in range(n):
        for phase, kk, nf in (("approach", k - 1, demo["approach_frames"]), ("pass", k, demo["pass_frames"])):
            poly = [T.to_px(*p) for p in demo_thread(st.suture.planned, kk, demo)]
            for _ in range(nf):
                t = time.perf_counter()
                out = render(synthetic_frame(w, h, tips=park, thread=poly, thread_bgr=bgr), st, 0.0, "", now)
                times.append(time.perf_counter() - t); now += 0.1
        frames[k] = out
    if save:
        cv2.imwrite(os.path.join(outdir, "demo_suture_mid.png"), frames[3])
        cv2.imwrite(os.path.join(outdir, "demo_suture_done.png"), frames[n - 1])
    rep = st.suture.report()
    print("OK demo_suture", rep["puntos_hechos"], "/", rep["puntos_total"], rep["tension"], "CV", rep["espaciado_cv"],
          f"frame medio {1000 * np.mean(times):.1f} ms")
    return rep, st


TISSUE_SCRIPT = [tuple(r) for r in shared.data()["tissue"]["demo_script"]]  # agarre, traccion, suelta, desgarro


def tissue_demo(outdir, w, h, cfg, shots=("agarre", "traccion", "suelta", "desgarro")):
    """Guion del tejido 2D (modo 6) con tracking real de mordazas sobre frames sinteticos."""
    st = State(cfg); st.mode = 6; T = st.transform(w, h)
    jaw, now, saved, times = int(0.12 * T.u), 1000.0, {}, []
    park = (*T.to_px(0.75, 0.6), jaw)
    for ph, x, y, closed, n in TISSUE_SCRIPT:
        p = T.to_px(x, y)
        for _ in range(n):
            t = time.perf_counter()
            out = render(synthetic_frame(w, h, tips={"izquierda": (*p, 0 if closed else jaw), "derecha": park}), st, 0.0, "", now)
            times.append(time.perf_counter() - t); now += 0.05
        saved[ph] = out
    for ph in shots:
        cv2.imwrite(os.path.join(outdir, f"demo_tissue_{ph}.png"), saved[ph])
    rep = st.modes[6].metrics(now)["tejido"]
    print("OK demo_tissue", {k: rep[k] for k in ("agarres_grasa", "traccion_max", "desgarros")},
          f"frame medio {1000 * np.mean(times):.1f} ms")
    return rep, saved, times


def run(cfg, camera_index=None, test=False):
    cc = cfg.get("camera", {})
    cam = Camera(cc.get("index", 0) if camera_index is None else camera_index, cc.get("width", 1280),
                 cc.get("height", 720), cc.get("fps", 30), cc.get("backend", "auto"), test,
                 cc.get("max_failures", 15), cc.get("reopen_interval_s", 2.0), fourcc=cc.get("fourcc", "MJPG"),
                 **camera_kwargs(cc))   # 1.3.43: exposicion / balance de blancos solo si se configuran (OFF por defecto)
    st = State(cfg)
    shots = cfg.get("screenshots_dir", "screenshots"); private_dir(shots)
    from endotrainer.core.recorder import sessions_dir
    sessions = sessions_dir(cfg)          # misma fuente que la grabacion (sessions_dir/video)
    fps, last = 0.0, time.time()
    fps_hud, n_fps = 0.0, 0            # 1.3.34 (perf 1.4): el FPS del HUD se refresca cada HUD_MS_EVERY frames
    raw_holder = {}

    def on_mouse(ev, x, y, flags, _):
        if st.thread_cal and ev == cv2.EVENT_LBUTTONDOWN and "frame" in raw_holder:
            r = st.thread.calibrate(display_frame(raw_holder["frame"], st), x, y); st.thread_cal = False
            st.msg = f"Hilo {st.thread.color} calibrado: H {r['lower'][0]}-{r['upper'][0]}"
            print(f"[calibracion hilo] {st.thread.color}: lower={r['lower']} upper={r['upper']} (copialo a config.yaml: suture.colors)")
            return
        if st.calibrating and ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) and "frame" in raw_holder:
            hand = "izquierda" if ev == cv2.EVENT_LBUTTONDOWN else "derecha"
            if st.tracker is None:
                st.tracker = st.make_tracker()
            r = st.tracker.calibrate(hand, display_frame(raw_holder["frame"], st), x, y)
            print(f"[calibracion] {hand}: lower={r['lower']} upper={r['upper']} (copialo a config.yaml)")
            return
        if ev == cv2.EVENT_LBUTTONDOWN or (ev == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON):
            st.mouse_tip = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            st.mouse_tip = None

    try:
        cv2.namedWindow(WINDOW); cv2.setMouseCallback(WINDOW, on_mouse)
    except cv2.error:
        print("[error] Sin soporte de ventana (OpenCV headless). Usa --render-all DIR."); return
    print(f"=== Endotrainer AR v{__import__('endotrainer').__version__} ===  (h = ayuda en pantalla; arrastra con el raton para simular la punta)")
    t_demo = time.time()
    from endotrainer.core.recorder import SessionRecorder, frame_record
    import atexit
    rec = SessionRecorder(cfg.get("session"), sessions)        # OFF por defecto (session.record_video)
    if rec.start(cam.fps_reported or cc.get("fps", 30)):
        cam.on_frame = rec.submit_raw; atexit.register(rec.stop)
    st.recorder = rec; ev_n = 0
    while True:
        frame = cam.read()
        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - last, 1e-6); last = now
        if test and st.tracker is not None and st.mouse_tip is None:   # demo animada en modo prueba
            T = st.transform(*frame.shape[1::-1]); tt = now - t_demo
            frame = synthetic_frame(frame.shape[1], frame.shape[0], tips={
                "izquierda": (*T.to_px(0.15 + 0.35 * math.sin(tt * 0.7), 0.35 * math.sin(tt * 1.1)), 0 if math.sin(tt * 0.5) > 0.6 else int(0.12 * T.u)),
                "derecha": (*T.to_px(0.6 + 0.2 * math.cos(tt * 0.5), 0.3 * math.cos(tt * 0.9)), int(0.12 * T.u))})
        raw_holder["frame"] = frame      # display_frame solo al calibrar (render ya lo aplica una vez por frame)
        r0 = time.perf_counter()
        if n_fps % HUD_MS_EVERY == 0:
            fps_hud = fps
        n_fps += 1
        out = render(frame, st, fps_hud, cam.status, now, fresh=cam.fresh)
        shown = out
        if rec.active:
            if cam.fresh:
                evs = st.grasp.events; ev_n = 0 if len(evs) < ev_n else ev_n
                rec.log_frame(frame_record(cam.frame_index, rec.rel_time(cam.frame_t), st.tracker, st.grasp, None,
                                           {"render": (time.perf_counter() - r0) * 1000}, [dict(e, tipo="agarre") for e in evs[ev_n:]]))
                ev_n = len(evs)
                rec.submit_overlay(out)
            shown = rec.draw_rec(out.copy())
        cv2.imshow(WINDOW, shown); k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break
        if k in KEYS_MODE:
            st.mode = KEYS_MODE[k]
        elif k in (ord('n'), ord('p')): st.step(1)       # n oficial; p alias (igual que el 3D)
        elif k == ord('b'): st.step(-1)
        elif k == ord('h'): st.show_help = not st.show_help
        elif k == ord('t'): st.tracker = None if st.tracker else st.make_tracker()
        elif k == ord('k'): st.calibrating = not st.calibrating
        elif k == ord(']'): st.bevel = (st.bevel + st.bevel_step + 180) % 360 - 180
        elif k == ord('['): st.bevel = (st.bevel - st.bevel_step + 180) % 360 - 180
        elif k == ord('r'): st.bevel = 0.0
        elif k == ord('l'): st.horizon_lock = not st.horizon_lock
        elif k in (ord('+'), ord('=')): st.alpha = min(0.8, st.alpha + 0.05)
        elif k == ord('-'): st.alpha = max(0.05, st.alpha - 0.05)
        elif k == ord('c'): st.reset_counters()
        elif k == ord('g'): st.mouse_jaw_closed = not st.mouse_jaw_closed
        elif k == ord('j'): jaw_calibration_step(st)
        elif k == ord('v'): st.thread_cal = not st.thread_cal
        elif k == ord('o'): st.msg = f"Hilo: {st.thread.toggle_color()}"
        elif k == ord('e'): st.session.save(st, st.alerts, out, sessions, with_image=True)
        elif k == ord('s'):
            p = os.path.join(shots, datetime.now().strftime("capture_%Y%m%d_%H%M%S_%f.png"))
            private_png(p, out); print("Captura guardada:", p)
    cam.on_frame = None; rec.stop()
    if st.last_out is not None:
        st.session.save(st, st.alerts, st.last_out, sessions,
                        with_image=cfg.get("session", {}).get("save_image_on_exit", False) is True)
    cam.release(); cv2.destroyAllWindows()
