"""1.3.45: regresiones de la sesion real de Oswaldo en la LOQ (22 nov 2026, v1.3.44-prueba).
1) Orientacion: con la hoja ArUco CANONICA (ID 0 arriba-izq.) la colecistectomia salia al reves (higado abajo, duodeno y
   colon arriba). La imagen de la hoja aqui se genera en coordenadas de la HOJA (independiente de la config) y la pose la
   calcula el registrador real (cv2.aruco + solvePnP)."""
import math
import os
import unittest

import cv2
import numpy as np

from endotrainer.sim3d import ar as AR
from endotrainer.sim3d import contexto as CX

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W_IMG, H_IMG = 1280, 720


def cfg_proc(proc="colecistectomia"):
    from endotrainer.sim3d.app3d import proc_cfg
    return proc_cfg(proc)


def imagen_hoja(cfg, girada=False, altura=0.24, tmp=None):
    """Camara cenital sobre el centro de la hoja; la hoja impresa se ve con ID 0 arriba-izq. (o girada 180)."""
    import tempfile
    tmp = tmp or tempfile.mkdtemp()
    sheet = AR.make_sheet(cfg, os.path.join(tmp, "hoja.png"), dpi=150)
    dpm = sheet.shape[1] / 0.297
    K, _ = AR.intrinsics(W_IMG, H_IMG)
    A = np.array([[1 / dpm, 0, -0.1485], [0, -1 / dpm, 0.105], [0, 0, 1]])          # pixel de la hoja -> (X der., Y arriba)
    Rs = np.diag([-1.0, -1.0, 1.0]) if girada else np.eye(3)
    M = K @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, altura]]) @ Rs @ A
    img = cv2.warpPerspective(cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR), M, (W_IMG, H_IMG), borderValue=(70, 60, 50))
    return img, K


def pose_desde_hoja(cfg, img, K):
    reg = AR.ArucoRegistrar(cfg, K, np.zeros(5), smoothing=0.0)
    assert reg.update(img), "no se detecto la hoja"
    R, t = reg.pose()
    return reg, R, t


def proyecta(K, R, t, P):
    q = (K @ (R @ np.asarray(P, float).T + t.reshape(3, 1))).T
    return q[:, :2] / q[:, 2:3]


class Orientacion(unittest.TestCase):
    def setUp(self):
        self.c = CX.aplicar(cfg_proc(), "colecistectomia")       # con contexto: higado y duodeno D2 del contexto
        self.img, self.K = imagen_hoja(self.c)
        self.reg, self.R, self.t = pose_desde_hoja(self.c, self.img, self.K)

    def _centro(self, nombre):
        o = next(o for o in self.c["contexto"] if o["nombre"].startswith(nombre))
        pr = o["primitivas"][0]
        return np.asarray(pr["c"], float) if "c" in pr else np.mean(np.asarray(pr["pts"], float), 0)

    def test_hoja_canonica_sin_aviso(self):
        self.assertEqual(self.reg.n_seen, 4)
        self.assertLess(abs(self.reg.rotation_deg), 5); self.assertIsNone(self.reg.warning)

    def test_higado_arriba_y_duodeno_abajo_con_la_hoja_canonica(self):
        hig = proyecta(self.K, self.R, self.t, [self._centro("Hígado: cara inferior")])[0]
        d2 = proyecta(self.K, self.R, self.t, [np.asarray(self.c["contexto"][[o["nombre"] for o in self.c["contexto"]].index("Duodeno D1-D2 (contexto)")]["primitivas"][1]["pts"][-1])])[0]
        colon = proyecta(self.K, self.R, self.t, [[0.15, 0.092, 0.018]])[0]                 # flexura hepatica
        self.assertLess(hig[1], d2[1] - 50, (hig, d2)); self.assertLess(hig[1], colon[1])

    def test_campo_deformable_tambien_craneal_arriba_y_lateral_a_la_izquierda(self):
        st = {s["name"]: np.asarray(s["pts"], float) for s in self.c["structures"]}
        placa = next(v for k, v in st.items() if k.startswith("Placa cística")).mean(0)    # craneal (y ~ 0)
        duo = st["Duodeno (no-go térmico)"].mean(0)                                          # caudal (y ~ 0,066)
        coledoco = next(v for k, v in st.items() if k.startswith("Conducto hepático común")).mean(0)   # medial
        p = proyecta(self.K, self.R, self.t, [placa, duo, coledoco])
        self.assertLess(p[0][1], p[1][1])                    # craneal arriba
        self.assertLess(p[0][0], p[2][0])                    # lateral (lecho, x ~ 0,1) a la izquierda del coledoco

    def test_hoja_girada_avisa(self):
        img, K = imagen_hoja(self.c, girada=True)
        reg, R, t = pose_desde_hoja(self.c, img, K)
        self.assertGreater(abs(reg.rotation_deg), 170); self.assertIn("girada", reg.warning)

    def test_vista_virtual_coincide_con_la_hoja_canonica(self):
        Rv, tv = AR.VirtualScope(self.c).pose()
        Kv, _ = AR.intrinsics(W_IMG, H_IMG)
        p = proyecta(Kv, Rv, tv, [self._centro("Hígado: cara inferior"), [0.064, 0.096, 0.0145], [0.1, 0.035, 0.02], [0.0, 0.035, 0.02]])
        self.assertLess(p[0][1], p[1][1]); self.assertLess(p[2][0], p[3][0])
        off = cfg_proc()                                                                        # sin contexto: misma optica
        self.assertEqual(off["virtual_scope"]["trocar"], self.c["virtual_scope"]["trocar"])

    def test_otros_modos_sin_giro(self):
        """Revision de orientacion de Anat (1.3.45): giro de la hoja por procedimiento."""
        esperado = {"colecistectomia": 180.0, "hemicolectomia_der": 180.0, "gastrectomia_distal": 180.0, "ivor_abdominal": 180.0,
                    "pelvis": 90.0, "apendicectomia": 0.0, "hemicolectomia_izq": 0.0, "resection_anterior_baja": 0.0,
                    "vats": 0.0, "ivor_toracica": 0.0, "tamis": 0.0}
        for proc, g in esperado.items():
            self.assertEqual(AR.hoja_giro_deg(cfg_proc(proc)), g, proc)
        self.assertEqual(AR.hoja_giro_deg(self.c), 180.0)
        for g in (0, 90, 180, 270, 360, -90):
            AR.hoja_giro_deg({"hoja_giro_deg": g})
        for g in (45, 100.5):
            with self.assertRaises(ValueError):
                AR.hoja_giro_deg({"hoja_giro_deg": g})

    def test_imagen_sintetica_coherente_con_la_hoja(self):
        from endotrainer.sim3d import app3d
        sim = type("S", (), {})(); sim.c = self.c; sim.K = self.K
        sheet = AR.make_sheet(self.c, os.path.join(__import__("tempfile").mkdtemp(), "h.png"), dpi=150)
        raw = app3d.synthetic_box_frame(sim, self.R, self.t.ravel(), W_IMG, H_IMG, sheet)
        reg, R, t = pose_desde_hoja(self.c, raw, self.K)
        self.assertLess(abs(reg.rotation_deg), 5)
        self.assertLess(np.abs(proyecta(self.K, R, t, [[0.05, 0.035, 0]]) - proyecta(self.K, self.R, self.t, [[0.05, 0.035, 0]])).max(), 3)


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------- 2) escena SIN pinzas (falsos positivos)
def frame_sin_pinzas(w=320, h=180, cian_borde=True, verde_borde=True, cinta=None):
    """Fondo de caja + objeto verde-azulado FIJO que entra por el borde superior (como el de la LOQ) + uno verde por el
    lateral; opcionalmente una cinta cian de verdad (pareja de mordazas) en el centro."""
    img = np.full((h, w, 3), (150, 150, 150), np.uint8)
    cv2.rectangle(img, (40, 30), (w - 40, h - 30), (235, 235, 235), -1)            # hoja
    if cian_borde:                                                                  # plastico verde-azulado, con flecos
        cv2.ellipse(img, (w // 2, 0), (int(w * 0.22), int(h * 0.09)), 0, 0, 180, (150, 150, 20), -1)
        for i in range(6):                                                         # fragmentos sueltos pegados al objeto
            cv2.circle(img, (w // 2 - 50 + 20 * i, int(h * 0.09) + 4), 3, (150, 150, 20), -1)
    if verde_borde:
        cv2.rectangle(img, (w - 12, 70), (w - 1, 110), (40, 170, 40), -1)
    if cinta is not None:
        x, y = cinta
        cv2.rectangle(img, (x - 9, y - 4), (x - 3, y + 4), (190, 170, 0), -1)
        cv2.rectangle(img, (x + 3, y - 4), (x + 9, y + 4), (190, 170, 0), -1)
    return img


class SinPinzas(unittest.TestCase):
    def test_tracker_descarta_objetos_de_borde(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker
        t = ColorMarkerTracker(min_area=40, smoothing=0.0, hold_frames=0)
        for i in range(60):
            dets = t.update(frame_sin_pinzas(), max_jaw_px=60, now=i / 30)
            self.assertEqual(dets, [], i)
        self.assertGreater(t.jaw_counts["izquierda"]["descartado_borde"], 50)
        self.assertGreater(t.jaw_counts["derecha"]["descartado_borde"], 50)
        # control: sin el filtro (1.3.44) el objeto de borde SI se tomaba por la pinza izquierda
        t0 = ColorMarkerTracker(min_area=40, smoothing=0.0, hold_frames=0, jaw={"border_px": 0})
        self.assertTrue(any(d.name == "izquierda" for d in t0.update(frame_sin_pinzas(), max_jaw_px=60, now=0.0)))

    def test_cinta_real_se_sigue_detectando(self):
        from endotrainer.tracking.color_marker import ColorMarkerTracker
        t = ColorMarkerTracker(min_area=40, smoothing=0.0, hold_frames=0, jaw={"tip_mode": "centroide"})   # 1.3.49: mide el centroide
        dets = t.update(frame_sin_pinzas(cinta=(160, 100)), max_jaw_px=60, now=0.0)
        iz = [d for d in dets if d.name == "izquierda"]
        self.assertEqual(len(iz), 1); self.assertLess(abs(iz[0].x - 160) + abs(iz[0].y - 100), 4)
        self.assertEqual(t.jaw_blobs["izquierda"], 2)

    def test_sim_sin_pinzas_no_interactua_ni_puntua(self):
        import importlib.util
        if not (importlib.util.find_spec("taichi") and importlib.util.find_spec("moderngl")):
            raise unittest.SkipTest("taichi/moderngl no instalados")
        from endotrainer.sim3d import app3d
        from endotrainer.sim3d.scoring import summarize
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        try:
            sim = app3d.Sim3D(320, 180, "test", "cpu", local_cfg={"contexto": "on"}, verbose=False, procedure="colecistectomia")
        except Exception as e:  # noqa
            raise unittest.SkipTest(f"sin GL/taichi: {e!r}")
        try:
            sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {"smoothing": 0.0}, None)
            sim.mouse["enabled"] = False
            for i in range(90):
                sim.frame(frame_sin_pinzas(), i / 30)
            rep = sim.report(); d = rep["diseccion_3d"]
            self.assertEqual(sim.tracker.tips(sim.tracker.update(frame_sin_pinzas(), 60, now=4.0)), {"izquierda": None, "derecha": None})
            for k in ("agarres", "desgarros", "invasiones_zona_critica", "contactos_estructura", "energia_cerca_critica"):
                self.assertEqual(d[k], 0, k)
            self.assertEqual(d["grasa_retirada_pct"], 0.0)
            self.assertEqual(d["contexto"]["contactos"], {})
            self.assertFalse(any(sim.grasp.state.get(k) == "CERRADA" for k in ("izquierda", "derecha")))
            self.assertEqual(rep["tracking"]["deteccion_color_pct"], {"izquierda": 0.0, "derecha": 0.0})
            self.assertEqual(summarize(rep)["seguridad"], 100)
            self.assertTrue(any("borde" in w for w in rep["tracking"]["hsv_avisos"]))
        finally:
            sim.renderer.release()


# ---------------------------------------------------------------------------------------------------------------------
# 3) Cronometro de sesion, HUD compacto y coste del HUD en la salida GPU (GLFW)
class Cronometro(unittest.TestCase):
    def test_formato(self):
        from endotrainer.sim3d.scoring import fmt_tiempo
        for seg, txt in ((0, "00:00"), (59.9, "00:59"), (61, "01:01"), (133.6, "02:13"), (3599.9, "59:59"),
                         (3600, "1:00:00"), (3725, "1:02:05"), (None, "00:00"), (-3, "00:00")):
            self.assertEqual(fmt_tiempo(seg), txt, seg)

    def test_tarjeta_resumen_con_tiempo(self):
        from endotrainer.sim3d.scoring import summarize, render_summary
        rep = {"procedimiento": "colecistectomia", "titulo": "Colecistectomía", "duracion_s": 133.6, "diseccion_3d": {}}
        s = summarize(rep)
        self.assertEqual(s["tiempo"], "02:13"); self.assertEqual(s["duracion_s"], 133.6)
        self.assertIn("tiempo 02:13 (133.6 s)", s["lineas"][0])
        out = render_summary(np.zeros((360, 640, 3), np.uint8), s)
        self.assertEqual(out.shape, (360, 640, 3))


class HudCompacto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from endotrainer.sim3d import app3d
        try:
            cls.sim = app3d.Sim3D(640, 360, "test", "cpu", verbose=False, procedure="colecistectomia")
        except Exception as e:  # noqa
            raise unittest.SkipTest(f"sin GL/taichi: {e!r}")
        cls.raw = np.full((360, 640, 3), (40, 50, 70), np.uint8)

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def _captura(self):
        sim = self.sim; got = []
        orig = sim.hud.draw
        sim.hud.draw = lambda out, lines, *a, **k: (got.append(list(lines)), orig(out, lines, *a, **k))[1]
        try:
            img = sim.frame(self.raw, self.now)
        finally:
            sim.hud.draw = orig
        return img, got[-1]

    def setUp(self):
        self.now = 1.0
        self.sim.show_help = False; self.sim.show_gl = False

    def test_cronometro_coincide_con_duracion_s(self):
        from endotrainer.sim3d.scoring import fmt_tiempo, summarize
        sim = self.sim
        sim.frame(self.raw, self.now)
        sim.t_start -= 3725.0                       # > 1 h: h:mm:ss
        _, lines = self._captura()
        rep = sim.report(); t = fmt_tiempo(rep["duracion_s"])
        self.assertRegex(t, r"^1:02:0\d$")
        self.assertIn(t, sim.hud.compact_head)
        self.assertTrue(any(isinstance(l, str) and l.startswith(f"Tiempo {t}") for l in lines))
        self.assertEqual(summarize(rep)["tiempo"], t)
        sim.t_start += 3725.0

    def test_compacto_por_defecto_y_detalle_con_h(self):
        from endotrainer.sim3d.app3d import HUD
        sim = self.sim
        _, lines = self._captura()
        self.assertTrue(sim.hud.compact)
        comp = sim.hud.compact_lines(lines)
        head = comp[0]
        for frag in ("Colecistectomía", "Paso 1/", "puntaje"):
            self.assertIn(frag, head)
        self.assertRegex(head, r"\d\d:\d\d")
        bars = [c for c in comp if HUD.is_bars(c)]
        self.assertEqual(len(bars), 1, "todas las barras como chips en una sola fila envuelta")
        names = " ".join(c[0] for c in bars[0][2])
        for frag in ("CVS: anterior", "Grasa retirada", "Referencias: cístico"):
            self.assertIn(frag, names)
        self.assertLess(len(comp), len(lines))
        self.assertTrue(comp[-1].endswith("h = detalle"))
        sim.show_help = True
        _, lines_h = self._captura()
        self.assertFalse(sim.hud.compact)
        self.assertTrue(any("q salir y resumen" in l for l in lines_h if isinstance(l, str)))

    def test_compacto_conserva_alertas_criticas(self):
        from endotrainer.sim3d.app3d import HUD
        h = HUD(); h.compact_head = "cab"
        lines = ["titulo", "agarres 0 · desgarros 0", "PELIGRO: Colédoco a 0.5 mm", "AVISO: hoja girada",
                 "izquierda: CERRADA + ENERGÍA · AGARRANDO · apertura retenida (falta 1 cinta)", "derecha: ?", "h = ayuda"]
        comp = h.compact_lines(lines)
        self.assertEqual(comp[0], "cab")
        self.assertIn("PELIGRO: Colédoco a 0.5 mm", comp); self.assertIn("AVISO: hoja girada", comp)
        self.assertNotIn("agarres 0 · desgarros 0", comp)
        self.assertEqual(comp[-1], "Izq CERRADA + ENERGÍA · AGARRANDO · Der ? · h = detalle")

    def test_compacto_ocupa_menos_y_letra_escalada(self):
        from endotrainer.sim3d.app3d import HUD
        lines = ["Nivel 1 · Colecistectomía laparoscópica · visión crítica de seguridad (CVS) · lado X · Paso 1/6",
                 "Tiempo 02:13 · puntaje orientativo 61/100 (seguridad 100)", "Fase: visión crítica",
                 ("bars", "CVS:", [("anterior 6%", 6, "low"), ("posterior 0%", 0, "low")]),
                 ("bars", "", [("Grasa retirada 0%", 0, "low")]), "agarres 0 · desgarros 0 · energía 0.0s",
                 ("bars", "Referencias:", [("cístico 6%", 6, "low")]), "izquierda: ABIERTA", "h = ayuda"]
        area = {}
        for comp in (False, True):
            h = HUD(); h.compact = comp; h.compact_head = "Nivel 1 · Colecistectomía laparoscópica · Paso 1/6 · 02:13 · puntaje 61"
            img = np.full((720, 1280, 3), 200, np.uint8)
            h.draw(img, lines, None, None, "Paso 1/6: tracción")
            dark = (img[:600].max(axis=2) < 150)
            ys, xs = np.nonzero(dark)
            area[comp] = (ys.max() + 1) * (xs.max() + 1)
        self.assertLess(area[True], 0.6 * area[False])
        if HUD().font is not None:
            h = HUD(); h.compact = True
            h.draw(np.zeros((1440, 2560, 3), np.uint8), lines, None, None, "x")
            self.assertEqual(h._lay[0][6], 26)          # letra del compacto escalada: 13 px a 720p, 26 a 1440p

    def test_salida_gpu_reutiliza_la_capa_del_hud(self):
        """HUD lento en la LOQ: la capa RGBA (dos lienzos de pantalla completa + array_equal) se rehacia en CADA
        frame. Ahora solo cuando cambia el contenido: con panel g abierto y sin cambios, una capa por segundo."""
        from unittest import mock
        from endotrainer.sim3d.window_gl import PresentTarget
        sim = self.sim; sim.show_gl = True
        sim.frame(self.raw, 1.0)
        pt = PresentTarget(sim.renderer.ctx, 640, 360); sim.gl_out = pt
        try:
            with mock.patch.object(sim.tissue, "step", lambda *a, **k: None):
                sim.frame(self.raw, 1.05)
                n0 = getattr(sim, "hud_capas", 0)
                for i in range(10):
                    sim.frame(self.raw, 1.05)
                self.assertLessEqual(getattr(sim, "hud_capas", 0) - n0, 1)
                a = pt.read_bgr()
                sim._gl_hud_prev = None             # forzar capa nueva: misma imagen
                sim.frame(self.raw, 1.05)
                b = pt.read_bgr()
                self.assertLessEqual(int(np.abs(a.astype(int) - b).max()), 2)
        finally:
            sim.gl_out = None; pt.release(); sim.show_gl = False

    def test_panel_g_texto_refrescado_una_vez_por_segundo(self):
        sim = self.sim
        a = sim.gl_panel_lines(); b = sim.gl_panel_lines()
        self.assertIs(a[0], b[0])
        sim._glp_c = (sim._glp_c[0] - 1.1,) + sim._glp_c[1:]
        self.assertIsNot(sim.gl_panel_lines()[0], a[0])


# ---------------------------------------------------------------------------------------------------------------------
# 4) Revision de orientacion de Anat (orientacion_1345.md, test_orientacion_propuesta.py): todos los procedimientos con la
#    hoja canonica. Pantalla: x a la derecha, y hacia ABAJO; 'arriba(A, B)' = A por encima de B. Quiralidad: det = +1.
EJES = {"pelvis": "I,L,A", "colecistectomia": "R,I,A", "hemicolectomia_der": "R,I,A", "apendicectomia": "R,I,A",
        "gastrectomia_distal": "R,I,A", "ivor_abdominal": "R,I,A",
        # 1.3.45: espejo en los datos (antes L,I,A / L,I,A / A,S,L / A,I,R: det -1, imagen especular)
        "hemicolectomia_izq": "R,I,A", "resection_anterior_baja": "R,I,A", "vats": "P,S,L", "ivor_toracica": "A,S,R"}
CASOS_ANAT = {
    "colecistectomia": [("arriba", "Base del segmento 4", "Duodeno"), ("izq", "Vesícula: cuerpo", "A. hepática común")],
    "hemicolectomia_der": [("arriba", "Tronco de Henle", "A. ileocólica"), ("izq", "Uréter dcho.", "V. mesentérica superior"),
                           ("izq", "V. mesentérica superior", "A. mesentérica superior")],
    "gastrectomia_distal": [("arriba", "Ganglio 1", "Páncreas"), ("der", "A. esplénica", "A. hepática común")],
    "ivor_abdominal": [("arriba", "Pilar diafragmático derecho", "Arcada gastroepiploica"), ("der", "A. esplénica", "A. hepática común")],
    "apendicectomia": [("arriba", "A. ilíaca común/externa der.", "Pared cecal"), ("der", "Pared cecal", "A. ileocólica")],
    "hemicolectomia_izq": [("arriba", "A. sigmoidea", "A. cólica izquierda"), ("der", "Aorta", "Uréter izq.")],
    "resection_anterior_baja": [("arriba", "Fascia presacra", "A. mesentérica inferior"), ("der", "Aorta", "Uréter izq."),
                                ("der", "Nervio hipogástrico der.", "Nervio hipogástrico izq.")],
    "vats": [("arriba", "Cayado aórtico", "Bronquio principal izq."), ("izq", "N. frénico", "N. vago izq.")],
    "ivor_toracica": [("arriba", "Cayado de la ácigos", "Pericardio"), ("der", "Tráquea", "Aorta descendente")],
    "pelvis": [("arriba_extremo", "A. iliaca externa", None), ("der", "A. iliaca externa", "N. obturador")],
}
_AX = dict(R=(1, 0, 0), L=(-1, 0, 0), A=(0, 1, 0), P=(0, -1, 0), S=(0, 0, 1), I=(0, 0, -1))


def _mid(c, nombre):
    for s in c.get("structures", []):
        if s["name"].startswith(nombre):
            return np.asarray(s["pts"], float).mean(0)
    for n in c.get("nodes", []):
        if n["name"].startswith(nombre):
            return np.asarray(n["c"], float)
    raise KeyError(nombre)


def _end(c, nombre, i):
    return np.asarray(next(s for s in c["structures"] if s["name"].startswith(nombre))["pts"][i], float)


def _pant(c, p):
    """Pantalla (x der., y abajo) con la hoja canonica: giro 0 -> (x, -y); 180 -> (-x, y); 90 -> (-y, -x); 270 -> (y, x)."""
    x, y = p[0], p[1]
    return {0.0: (x, -y), 180.0: (-x, y), 90.0: (-y, -x), 270.0: (y, x)}[AR.hoja_giro_deg(c)]


class OrientacionTodos(unittest.TestCase):
    def _check(self, c, rel, a, b):
        if rel == "arriba_extremo":
            return _pant(c, _end(c, a, -1))[1] < _pant(c, _end(c, a, 0))[1]
        pa, pb = _pant(c, _mid(c, a)), _pant(c, _mid(c, b))
        return {"arriba": pa[1] < pb[1], "izq": pa[0] < pb[0], "der": pa[0] > pb[0]}[rel]

    def _quiralidad(self, c, ejes):
        B = np.stack([np.array(_AX[k], float) for k in ejes.split(",")], 1)
        o = np.array(_pant(c, np.zeros(3))); sx = np.array(_pant(c, np.array([1.0, 0, 0]))) - o
        sy = np.array(_pant(c, np.array([0, 1.0, 0]))) - o
        S = np.array([[sx[0], sy[0], 0], [-sx[1], -sy[1], 0], [0, 0, 1.0]])
        return round(float(np.linalg.det(B) * np.linalg.det(S)))

    def test_diez_procedimientos(self):
        ok = 0
        for proc, casos in CASOS_ANAT.items():
            c = cfg_proc(proc)
            with self.subTest(proc=proc):
                for k in casos:
                    self.assertTrue(self._check(c, *k), (proc, k))
                self.assertEqual(self._quiralidad(c, EJES[proc]), 1, proc)
                ok += 1
        self.assertEqual(ok, 10)

    def test_espejo_en_los_datos_documentado(self):
        for proc in ("hemicolectomia_izq", "resection_anterior_baja", "vats", "ivor_toracica"):
            c = cfg_proc(proc)
            self.assertIn("espejo", c["_orientacion_1345"].lower()); self.assertIn("1.3.45", c["_mapa"])
        self.assertIn("DERECHA a IZQUIERDA del paciente en litotomía", cfg_proc("tamis")["_mapa"])

    def test_optica_virtual_coherente_con_la_hoja(self):
        """Sin hoja (optica virtual) se ve igual que con la hoja canonica: craneal y derecha del paciente donde manda el giro."""
        for proc in ("colecistectomia", "hemicolectomia_der", "gastrectomia_distal", "ivor_abdominal", "pelvis",
                     "hemicolectomia_izq", "resection_anterior_baja", "apendicectomia"):
            c = cfg_proc(proc); W, H = c["field_m"]
            R, t = AR.VirtualScope(c).pose(); K, _ = AR.intrinsics(W_IMG, H_IMG)
            o = np.array([W / 2, H / 2, 0.005])
            for e in (np.array([0.01, 0, 0]), np.array([0, 0.01, 0])):
                q = proyecta(K, R, t, [o, o + e]); dv = q[1] - q[0]
                ds = np.array(_pant(c, o + e)) - np.array(_pant(c, o))
                cosang = float(dv @ ds / np.linalg.norm(dv) / np.linalg.norm(ds))
                self.assertGreater(cosang, 0.7, (proc, e, dv, ds))

    def test_pelvis_giro_90_con_el_registrador_real(self):
        """Hoja canonica impresa + cv2.aruco/solvePnP con hoja_giro_deg 90: lo caudal de la iliaca externa ARRIBA."""
        c = cfg_proc("pelvis")
        img, K = imagen_hoja(c)
        reg, R, t = pose_desde_hoja(c, img, K)
        a = next(s for s in c["structures"] if s["name"].startswith("A. iliaca externa"))
        q = proyecta(K, R, t, [a["pts"][0], a["pts"][-1]])
        self.assertLess(q[1][1], q[0][1] - 50)
        self.assertLess(abs(reg.rotation_deg), 5.0)
        self.assertFalse(getattr(reg, "warning", None))
