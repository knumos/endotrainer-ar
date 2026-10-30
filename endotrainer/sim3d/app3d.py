"""Bucle del simulador 3D principal: camara USB -> registro ArUco (o laparoscopio virtual) -> puntas y estado de
mordazas (marcadores de color, o raton) -> tejido XPBD en GPU -> render laparoscopico -> HUD, alertas, informe."""
import json, math, os, time
from datetime import datetime
import numpy as np
import cv2

from endotrainer import shared, __version__
from . import backend
from .ar import ArucoRegistrar, VirtualScope, intrinsics, pixel_ray, display_to_source, sheet_object_points

WINDOW = "Endotrainer 3D (GPU)"
OPEN, CLOSED = "ABIERTA", "CERRADA"


def cfg3d():
    return shared.data()["sim3d_gpu"]


def choose_preset(active, requested=None):
    c = cfg3d()
    if requested and requested != "auto":
        return requested
    return c["auto_preset"].get(active, "baja")


class HUD:
    def __init__(self):
        try:
            from PIL import ImageFont
            cands = ["C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
            self.font = {s: ImageFont.truetype(next(p for p in cands if os.path.exists(p)), s) for s in (16, 20, 28)}
        except Exception:
            self.font = None

    def draw(self, img, lines, banner=None, alert=None):
        h, w = img.shape[:2]
        ov = img.copy(); cv2.rectangle(ov, (8, 8), (430, 16 + 22 * len(lines)), (0, 0, 0), -1)
        img[:] = cv2.addWeighted(ov, 0.45, img, 0.55, 0)
        if alert:
            col = (0, 0, 255) if alert[0] == 2 else (0, 200, 255)
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, 6 if alert[0] == 2 else 3)
        if self.font is None:
            for i, s in enumerate(lines):
                cv2.putText(img, shared_ascii(s), (16, 30 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
            if banner:
                cv2.putText(img, shared_ascii(banner), (w // 2 - 300, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            return img
        from PIL import Image, ImageDraw
        pil = Image.fromarray(img[:, :, ::-1]); d = ImageDraw.Draw(pil)
        for i, s in enumerate(lines):
            d.text((16, 14 + 22 * i), s, font=self.font[16], fill=(240, 240, 240))
        if banner:
            tw = d.textlength(banner, font=self.font[28])
            d.rectangle((w / 2 - tw / 2 - 14, h - 78, w / 2 + tw / 2 + 14, h - 30), fill=(150, 0, 0))
            d.text((w / 2 - tw / 2, h - 74), banner, font=self.font[28], fill=(255, 255, 255))
        img[:] = np.asarray(pil)[:, :, ::-1]
        return img


def shared_ascii(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


class Sim3D:
    def __init__(self, w=1280, h=720, preset="auto", backend_name=None, local_cfg=None, calib=None, verbose=True, procedure="pelvis"):
        self.c = cfg3d(); local_cfg = local_cfg or {}
        self.active = backend.init([backend_name] if backend_name else self.c["backend_order"], verbose=verbose)
        from .tissue import Tissue3D
        from .render_gl import LapRenderer
        self.preset = choose_preset(self.active, preset)
        self.procedure = procedure
        if procedure == "anastomosis":
            from .bowel import Anastomosis3D
            self.tissue = Anastomosis3D(self.c, self.preset)
        else:   # "pelvis": linfadenectomia pelvica + diseccion (procedimiento unico)
            self.tissue = Tissue3D(self.c, self.preset)
        self.max_sub = self.tissue.substeps
        self.w, self.h = w, h
        self.renderer = LapRenderer(self.tissue, w, h, self.c, self.c["colors"])
        self.K, self.dist = intrinsics(w, h, self.c["camera"]["hfov_deg"], calib)
        self.reg = ArucoRegistrar(self.c, self.K, self.dist)
        self.scope = VirtualScope(self.c)
        self.mode = "auto"                  # auto (AR si hay marcadores) | virtual
        self.mouse = {"hand": local_cfg.get("mouse_hand", "izquierda"), "px": None, "closed": False, "cautery": False, "lift": 0.0}
        self.pedal_until = -1.0
        self.opacity = 0.97
        self.mirror = bool(self.c.get("mirror", False))
        self.tracker = None; self.grasp = None
        self.hud = HUD(); self.show_help = True
        self.frame_ms = []; self.render_ms = []; self.t_start = None; self.last_pose_src = "virtual"
        self._slow = self._fast = 0

    def setup_tracking(self, markers, tracking_cfg=None):
        from endotrainer.tracking.color_marker import ColorMarkerTracker
        from endotrainer.core.grasp import GraspMonitor
        t = tracking_cfg or {}
        self.tracker = ColorMarkerTracker(markers, t.get("min_area", 80), t.get("trail_len", 40), t.get("smoothing", 0.5), t.get("hold_frames", 5))
        self.grasp = GraspMonitor(shared.data()["grasp"])

    # ---------------------------------------------------------------- pose
    def pose(self, frame):
        if self.mode != "virtual" and self.reg.update(frame):
            self.last_pose_src = f"AR ArUco ({self.reg.n_seen}/4, {self.reg.reproj or 0:.1f} px)"
            return self.reg.pose()
        self.last_pose_src = "Laparoscopio virtual 30°"
        return self.scope.pose()

    def tool_axis(self, hand, p):
        tro = np.asarray(self.c["virtual_scope"]["trocars_tools"].get(hand, [0.05, -0.06, 0.11]))
        return tro - p

    # ---------------------------------------------------------------- frame
    def frame(self, raw, now, tips_px=None, jaws=None, cautery=None):
        """tips_px/jaws/cautery: {mano: ...} opcionales (guion de demo); si None se usan tracker + raton."""
        t0 = time.perf_counter()
        if self.t_start is None:
            self.t_start = now
        R, tv = self.pose(raw)
        tips_px = dict(tips_px or {}); jaws = dict(jaws or {}); cautery = dict(cautery or {})
        if self.tracker is not None and not tips_px:
            hu = self.h / 2
            dets = self.tracker.update(raw, shared.data()["grasp"]["max_jaw_distance"] * hu, shared.data()["grasp"]["second_blob_min_ratio"])
            tips = self.tracker.tips(dets)
            openings = {k: (None if (self.tracker.opening.get(k) is None or tips.get(k) is None) else self.tracker.opening[k] / hu) for k in tips}
            self.grasp.update(openings, tips, [], None, now)
            for k, p in tips.items():
                if p is not None:
                    tips_px[k] = p; jaws[k] = self.grasp.state.get(k)
                    cautery[k] = now < self.pedal_until and k == self.mouse["hand"]
        m = self.mouse
        if m["px"] is not None:
            mpx = (self.w - 1 - m["px"][0], m["px"][1]) if self.mirror else m["px"]
            tips_px[m["hand"]] = display_to_source(mpx, self.w, self.h, self.c["render"]["fisheye_k"])
            jaws[m["hand"]] = CLOSED if m["closed"] else OPEN
            cautery[m["hand"]] = m["cautery"] or now < self.pedal_until
        tools = {}
        for hand, px in tips_px.items():
            o, d = pixel_ray(px, self.K, R, tv)
            g = self.tissue.grab.get(hand)
            if g is not None and abs(d[2]) > 1e-6:
                # agarrando: el rayo se corta con el plano del agarre (evita realimentacion con el tejido levantado)
                s_ = (g["anchor"][2] - o[2]) / d[2]
                p = o + s_ * d if s_ > 0 else g["anchor"].copy()
            elif hasattr(self.tissue, "tool_from_ray"):
                p = self.tissue.tool_from_ray(hand, o, d)
            else:
                p = self.tissue.surface_point(o, d)
            if p is None:
                continue
            if hand == m["hand"] and m["px"] is not None:
                p = p + np.array([0, 0, m["lift"]])
            tools[hand] = {"pos": p, "jaw": jaws.get(hand), "cautery": bool(cautery.get(hand))}
        dt = 1.0 / 60.0
        self.tissue.step(dt, tools, now - self.t_start)
        self._adapt()
        r0 = time.perf_counter()
        draw_tools = [{"pos": tl["pos"] + (np.array([0, 0, self.c["grasp"]["lift_m"]]) if hand in self.tissue.grab else 0),
                       "axis": self.tool_axis(hand, tl["pos"]), "jaw": tl["jaw"], "cautery": tl["cautery"]} for hand, tl in tools.items()]
        out = self.renderer.render(raw, self.K, R, tv, now, draw_tools, self.opacity)
        if self.mirror:   # espejo: practicar el lado contralateral (la anatomia del JSON es la pared DERECHA)
            out = np.ascontiguousarray(out[:, ::-1])
        self.render_ms.append((time.perf_counter() - r0) * 1000)
        self._hud(out, tools)
        self.frame_ms.append((time.perf_counter() - t0) * 1000)
        return out

    def _adapt(self):
        """Calidad adaptativa: baja/sube subpasos segun el presupuesto de simulacion (ms)."""
        ms = self.tissue.sim_ms[-1]; b = self.c["budget_sim_ms"]; T = self.tissue
        self._slow = self._slow + 1 if ms > b else 0
        self._fast = self._fast + 1 if ms < 0.6 * b else 0
        if self._slow >= 20 and T.substeps > self.c["min_substeps"]:
            T.substeps -= 2; self._slow = 0
        elif self._fast >= 120 and T.substeps < self.max_sub:
            T.substeps += 1; self._fast = 0

    def _hud(self, out, tools):
        T = self.tissue
        worst = None
        for hand, (lvl, name, dist) in T.alert_levels.items():
            if lvl and (worst is None or lvl > worst[0]):
                worst = (lvl, name, dist)
        side = "IZQUIERDO (espejo)" if self.mirror else "DERECHO"
        head = [f"Endotrainer 3D v{__version__}  ·  {self.active.upper()}  ·  {T.scene.preset} {T.scene.n_tets} tets  ·  {T.substeps} subpasos",
                f"Pose: {self.last_pose_src}"]
        if hasattr(T, "hud_lines"):
            lines = head + T.hud_lines() + [f"sim {np.mean(T.sim_ms[-30:]):.1f} ms  ·  render {np.mean(self.render_ms[-30:] or [0]):.1f} ms"]
        else:
            lines = head[:1] + [f"Linfadenectomía pélvica + disección · lado {side}"] + head[1:] + [
                 f"Grasa retirada {T.cleared_pct():.0f}%  ·  agarres {T.grasps}  ·  desgarros {T.tears}  ·  energía {T.cautery_s:.1f}s",
                 "Ganglios: " + ", ".join(f"{nd['name'].replace('Ganglio ', '')} {100 * T.node_exposure(i):.0f}%" for i, nd in enumerate(self.c["nodes"])),
                 f"sim {np.mean(T.sim_ms[-30:]):.1f} ms  ·  render {np.mean(self.render_ms[-30:] or [0]):.1f} ms"]
        for hand, tl in tools.items():
            lines.append(f"{hand}: {tl['jaw'] or '?'}{' + ENERGÍA' if tl['cautery'] else ''}" + (" · AGARRANDO" if hand in T.grab else ""))
        if worst and not hasattr(T, "hud_lines"):
            lines.append(f"{'PELIGRO' if worst[0] == 2 else 'Cerca'}: {worst[1]} a {worst[2] * 1000:.1f} mm")
        if self.show_help:
            if hasattr(T, "hud_lines"):
                lines.append("Porta (mano izq.): mantener clic sobre el punto = clavar · soltar = sacar · t = cambiar a pinza dcha. (clic = tirar del hilo)")
            else:
                lines.append("Ratón: izq.=cerrar pinza · der.=energía · rueda=tracción · espacio=pedal")
            lines.append("v AR/virtual · [ ] óptica 30° · , . horizonte · +/- avance · o opacidad · m espejo · r reset · j informe · q salir")
        self.hud.draw(out, lines, T.banner, worst)

    def report(self):
        fm = np.array(self.frame_ms[-600:] or [0]); rm = np.array(self.render_ms[-600:] or [0])
        return {"version": __version__, "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "backend": self.active,
                "gl": self.renderer.info, "registro": self.last_pose_src, "frame_ms_medio": round(float(fm.mean()), 2),
                "frame_ms_p95": round(float(np.percentile(fm, 95)), 2), "render_ms_medio": round(float(rm.mean()), 2),
                "procedimiento": self.procedure,
                ("anastomosis_3d" if self.procedure == "anastomosis" else "diseccion_3d"): self.tissue.report(), "_nota": "Métricas de entrenamiento APROXIMADAS; no validadas clínicamente."}


# ---------------------------------------------------------------------- demo/sintetico
def synthetic_box_frame(sim, R, tv, w, h, sheet_img=None):
    """Imagen sintetica de la caja: fondo de caja + hoja de marcadores proyectada con la pose dada."""
    img = np.full((h, w, 3), (38, 46, 70), np.uint8)
    cv2.circle(img, (w // 2, h // 2), int(h * 0.7), (60, 70, 105), -1)
    if sheet_img is None:
        return img
    c = sim.c; dpm = sheet_img.shape[1] / 0.297
    W, H = c["field_m"]
    # pixel de la hoja (u,v) -> mundo (x,y): x = u/dpm - (0.1485 - W/2), y = (0.105 + H/2) - v/dpm
    A = np.array([[1 / dpm, 0, -(0.1485 - W / 2)], [0, -1 / dpm, 0.105 + H / 2], [0, 0, 1]])
    Hw = sim.K @ np.column_stack([R[:, 0], R[:, 1], tv])
    M = Hw @ A
    sheet = cv2.cvtColor(sheet_img, cv2.COLOR_GRAY2BGR)
    warped = cv2.warpPerspective(sheet, M, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(sheet_img.shape, 255, np.uint8), M, (w, h)) > 0
    img[mask] = (warped[mask] * 0.85).astype(np.uint8)
    return img


def run_demo(outdir, w=1280, h=720, preset="auto", backend_name=None, save=True, verbose=True):
    """Guion determinista: AR con marcadores sinteticos, agarre+traccion, desgarro, diseccion roma con pinza
    abierta, energia junto a la vena, coagulacion. Guarda capturas + informe JSON."""
    from .ar import make_sheet
    os.makedirs(outdir, exist_ok=True)
    sim = Sim3D(w, h, preset, backend_name, verbose=verbose)
    sheet = make_sheet(sim.c, os.path.join(outdir, "_sheet.png"), dpi=100)
    R0, t0 = VirtualScope(sim.c).pose()
    proj = lambda p: (sim.K @ (R0 @ np.asarray(p) + t0))[:2] / (sim.K @ (R0 @ np.asarray(p) + t0))[2]
    shots = {}
    now = 0.0; dt = 1 / 60
    def run(n, hand_px, jaw, caut=False, tag=None, move=None):
        nonlocal now
        img = None
        for i in range(n):
            px = hand_px if move is None else move(i)
            raw = synthetic_box_frame(sim, R0, t0, w, h, sheet)
            img = sim.frame(raw, now, {"izquierda": px}, {"izquierda": jaw}, {"izquierda": caut})
            now += dt
        if tag:
            shots[tag] = img
            if save:
                cv2.imwrite(os.path.join(outdir, f"py3d_{tag}.png"), img)
        return img
    g = proj([0.045, 0.04, 0.022])
    run(20, g, OPEN, tag="1_inicio")
    run(4, g, CLOSED)
    run(60, None, CLOSED, tag="2_traccion", move=lambda i: (g[0] - i * 0.25, g[1] - i * 0.8))
    run(90, None, CLOSED, tag="3_desgarro", move=lambda i: (g[0] - 15 - i * 1.2, g[1] - 48 - i * 2.5))
    run(5, g, OPEN)
    node = proj(sim.c["nodes"][1]["c"][:2] + [0.02])
    run(360, None, OPEN, tag="4_diseccion", move=lambda i: (node[0] + 14 * math.sin(i * 0.21), node[1] + 10 * math.cos(i * 0.13)))
    if sim.tissue.bleeds:   # coagular el punto sangrante del desgarro
        bp = proj(sim.tissue.bleeds[0]["p"])
        run(40, None, OPEN, caut=True, move=lambda i: (bp[0] + 6 * math.sin(i * 0.5), bp[1] + 4 * math.cos(i * 0.4)))
    vena = proj([0.06, 0.036, 0.016])
    run(60, vena, OPEN, caut=True, tag="5_energia")
    rep = sim.report()
    if save:
        with open(os.path.join(outdir, "py3d_report.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False, default=float)
    return sim, rep, shots


def run_demo_anastomosis(outdir, w=1280, h=720, preset="auto", backend_name=None, save=True, verbose=True):
    """Guion determinista de anastomosis: 5 puntos A->B segun el plan, tirando del hilo tras cada punto
    (el 4.o con tension excesiva para mostrar el aviso). Capturas + informe JSON."""
    from .ar import make_sheet
    os.makedirs(outdir, exist_ok=True)
    sim = Sim3D(w, h, preset, backend_name, verbose=verbose, procedure="anastomosis")
    sheet = make_sheet(sim.c, os.path.join(outdir, "_sheet.png"), dpi=100)
    R0, t0 = VirtualScope(sim.c).pose()
    proj = lambda p: (sim.K @ (R0 @ np.asarray(p) + t0))[:2] / (sim.K @ (R0 @ np.asarray(p) + t0))[2]
    shots = {}; now = 0.0; dt = 1 / 60; T = sim.tissue
    def run(n, px, jaw, tag=None, move=None, hand="izquierda"):
        nonlocal now
        img = None
        for i in range(n):
            raw = synthetic_box_frame(sim, R0, t0, w, h, sheet)
            img = sim.frame(raw, now, {hand: px if move is None else move(i)}, {hand: jaw})
            now += dt
        if tag:
            shots[tag] = img
            if save:
                cv2.imwrite(os.path.join(outdir, f"py3d_anast_{tag}.png"), img)
    ac = sim.c["anastomosis"]
    run(20, proj(T.plan[0]["A"]), OPEN, tag="1_inicio")
    for k, pl in enumerate(T.plan):
        for q in ("A", "B"):
            px = proj(pl[q]); run(3, px, OPEN)
            run(int(ac["demo_drive_s"] * 60), px, CLOSED, tag="2_aguja" if (k, q) == (0, "A") else None)
            run(3, px, OPEN)
            if os.environ.get("ENDO_DEBUG"): print("DBG", k, q, len(T.anchors), getattr(T, "banner", None))
        # tirar del hilo: la pinza sujeta el hilo en el aire y se aleja del ultimo anclaje lo justo para la tension objetivo
        last = T._anchor_pos(T.anchors[-1]); cam = R0[2]; u = np.array([0.35, -0.45, 0.82])
        u = u - (u @ cam) * cam; u /= np.linalg.norm(u)      # en el plano frente a la optica (plano de traccion)
        L_in = T._path_len(include_tail=False); L0 = T.rest_len + ac["slack_m"]
        target_N = ac["demo_pull_N"][k]
        dist = L0 * (1 + target_N / ac["EA_N"]) - L_in + 0.0005
        a3 = last + u * 0.006; b3 = last + u * max(dist, 0.006)
        run(3, proj(a3), OPEN, hand="derecha")
        run(45, None, CLOSED, move=lambda i, a3=a3, b3=b3: proj(a3 + (b3 - a3) * min(1.0, i / 30)),
            tag="3_tension" if k == 1 else ("4_exceso" if k == 3 else None), hand="derecha")
        run(20, None, CLOSED, move=lambda i, b3=b3: proj(b3), hand="derecha")
        run(3, proj(b3), OPEN, hand="derecha")
    run(30, proj([ac["center"][0], ac["center"][1], ac["air_z"]]), OPEN, tag="5_final")
    rep = sim.report()
    if save:
        with open(os.path.join(outdir, "py3d_anast_report.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False, default=float)
    return sim, rep, shots


def bench(preset="auto", backend_name=None, frames=180, w=1280, h=720, procedure="pelvis"):
    sim = Sim3D(w, h, preset, backend_name, verbose=False, procedure=procedure)
    sim.max_sub = sim.tissue.substeps   # sin adaptacion durante la medida
    sim._adapt = lambda: None
    R0, t0 = sim.scope.pose(); raw = synthetic_box_frame(sim, R0, t0, w, h)
    for i in range(frames):
        sim.frame(raw, i / 60)
    r = sim.report(); d = r["anastomosis_3d" if procedure == "anastomosis" else "diseccion_3d"]
    return {"backend": sim.active, "preset": sim.preset, "tets": d["tets"], "subpasos": d["subpasos"],
            "sim_ms": d["sim_ms_medio"], "sim_p95": d["sim_ms_p95"], "render_ms": r["render_ms_medio"],
            "frame_ms": r["frame_ms_medio"], "gl": r["gl"], "build_s": round(sim.tissue.build_s, 1)}


# ---------------------------------------------------------------------- bucle en vivo
def run_live(local_cfg, camera_index=None, test=False, preset="auto", backend_name=None, calib_path=None, virtual=False, procedure="pelvis"):
    from endotrainer.core.camera import Camera
    cc = local_cfg.get("camera", {})
    w, h = cc.get("width", 1280), cc.get("height", 720)
    cam = Camera(cc.get("index", 0) if camera_index is None else camera_index, w, h, cc.get("fps", 30), cc.get("backend", "auto"), test)
    calib = json.load(open(calib_path)) if calib_path and os.path.exists(calib_path) else None
    sim = Sim3D(w, h, preset, backend_name, local_cfg, calib, procedure=procedure)
    if virtual:
        sim.mode = "virtual"
    from endotrainer.tracking.color_marker import DEFAULT_MARKERS
    t = local_cfg.get("tracking", {})
    markers = {k: {**DEFAULT_MARKERS.get(k, {}), **v} for k, v in (t.get("markers") or DEFAULT_MARKERS).items()}
    if t.get("enabled", True):
        sim.setup_tracking(markers, t)
    nv = backend.nvidia_info()
    print(f"=== Endotrainer 3D v{__version__} · backend {sim.active} · preset {sim.preset} ({sim.tissue.scene.n_tets} tets) · GL {sim.renderer.info}")
    print(f"    GPU NVIDIA: {nv or 'no detectada (nvidia-smi)'}")
    m = sim.mouse

    def on_mouse(ev, x, y, flags, _):
        if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            m["px"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN: m["closed"] = True
        elif ev == cv2.EVENT_LBUTTONUP: m["closed"] = False; m["lift"] = 0.0
        elif ev == cv2.EVENT_RBUTTONDOWN: m["cautery"] = True
        elif ev == cv2.EVENT_RBUTTONUP: m["cautery"] = False
        elif ev == cv2.EVENT_MOUSEWHEEL:
            m["lift"] = float(np.clip(m["lift"] + (0.001 if flags > 0 else -0.001), 0, 0.03))

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL); cv2.resizeWindow(WINDOW, w, h); cv2.setMouseCallback(WINDOW, on_mouse)
    except cv2.error:
        print("[error] OpenCV sin ventana (headless). Instala opencv-contrib-python (no -headless)."); return
    os.makedirs("sessions", exist_ok=True); os.makedirs("screenshots", exist_ok=True)
    while True:
        raw = cam.read()
        out = sim.frame(raw, time.time())
        cv2.imshow(WINDOW, out); k = cv2.waitKeyEx(1)
        kc = k & 0xFF if k != -1 else -1
        if kc in (ord('q'), 27): break
        elif kc == ord(' '): sim.pedal_until = time.time() + 0.35
        elif kc == ord('v'): sim.mode = "virtual" if sim.mode == "auto" else "auto"
        elif kc == ord(']'): sim.scope.phi += math.radians(10)
        elif kc == ord('['): sim.scope.phi -= math.radians(10)
        elif kc == ord('.'): sim.scope.roll += math.radians(5)
        elif kc == ord(','): sim.scope.roll -= math.radians(5)
        elif kc in (ord('+'), ord('=')): sim.scope.advance = min(0.05, sim.scope.advance + 0.004)
        elif kc == ord('-'): sim.scope.advance = max(-0.03, sim.scope.advance - 0.004)
        elif kc == ord('o'): sim.opacity = 0.75 if sim.opacity > 0.9 else 0.97
        elif kc == ord('m'): sim.mirror = not sim.mirror
        elif kc == ord('t'): m["hand"] = "derecha" if m["hand"] == "izquierda" else "izquierda"   # porta <-> pinza del hilo
        elif kc == ord('h'): sim.show_help = not sim.show_help
        elif kc == ord('r'): sim.tissue.reset(); sim.t_start = None
        elif kc == ord('s'):
            p = os.path.join("screenshots", datetime.now().strftime("py3d_%Y%m%d_%H%M%S.png")); cv2.imwrite(p, out); print("Captura:", p)
        elif kc == ord('j'):
            save_report(sim)
    save_report(sim); cam.release(); cv2.destroyAllWindows()


def save_report(sim):
    p = os.path.join("sessions", datetime.now().strftime("sesion3d_%Y%m%d_%H%M%S.json"))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(sim.report(), f, indent=1, ensure_ascii=False, default=float)
    print("Informe:", p)
