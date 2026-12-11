"""1.3.47: genera las capturas del manual (docs/manual/*.png) con el código REAL del simulador, sin cámara ni ventana.

- Menú, «Mi progreso» (Procedimientos / Habilidades / Instructor), aviso de bloqueo y tarjeta final: se pintan con
  menu.render_menu / entrenamiento_ui sobre un historial de EJEMPLO (alumnos ficticios AR, BM, CL, DS, EP, FT generados aquí,
  fechas relativas a hoy). No son datos de ninguna persona real.
- Drills: capturas «mitad» del guion determinista de `main3d.py --demo` (marcadores ArUco sintéticos y puntas con trayectoria
  guionizada: sirve para ver el aspecto del HUD y de la capa, no mide habilidad).

Uso: python tools/capturas_manual.py [--out docs/manual] [--sin-drills]   (los drills necesitan taichi; usan CPU y tardan ~1 min)"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from endotrainer.sim3d import entrenamiento as ent  # noqa: E402
from endotrainer.sim3d import menu  # noqa: E402

IDS = ent.drill_ids()
# alumno -> (días atrás de la última sesión, [(drill, dificultad, nº sesiones, puntuación inicial, paso, errores)])
ALUMNOS = {
    "AR": (0, [(IDS[0], "estudiante", 2, 68, 8, 1), (IDS[0], "residente", 3, 72, 6, 1), (IDS[1], "estudiante", 3, 62, 9, 1),
               (IDS[2], "estudiante", 1, 58, 0, 2)]),
    "BM": (1, [(IDS[0], "estudiante", 2, 74, 6, 0), (IDS[0], "residente", 2, 80, 5, 0), (IDS[0], "cirujano", 2, 78, 6, 0),
               (IDS[1], "estudiante", 2, 70, 8, 0), (IDS[1], "residente", 2, 75, 6, 0), (IDS[2], "estudiante", 2, 66, 8, 1),
               (IDS[3], "estudiante", 2, 64, 7, 1)]),
    "CL": (3, [(IDS[0], "estudiante", 2, 52, 5, 2)]),
    "DS": (0, [(IDS[0], "estudiante", 2, 76, 7, 0), (IDS[1], "estudiante", 2, 70, 7, 1), (IDS[2], "estudiante", 2, 61, 9, 1),
               (IDS[3], "estudiante", 2, 66, 6, 0), (IDS[4], "estudiante", 2, 60, 8, 1)]),
    "EP": (6, [(IDS[0], "estudiante", 1, 48, 0, 3)]),
    "FT": (2, [(IDS[0], "estudiante", 3, 70, 6, 1), (IDS[1], "estudiante", 2, 64, 8, 1)]),
}


def row(alumno, drill, tier, score, err, when, i):
    stars = 3 if score >= 85 and err == 0 else (2 if score >= 60 else 1)
    t = max(12.0, 95.0 - score * 0.7 + i)
    return {"fecha": when.strftime("%Y-%m-%d %H:%M"), "alumno": alumno, "drill": drill, "dificultad": tier, "completado": "si",
            "tiempo_s": f"{t:.1f}".replace(".", ","), "errores": str(err), "puntuacion": str(score), "estrellas": str(stars),
            "recorrido_total_mm": f"{900 + 40 * i},0"}


def datos_ejemplo(sd):
    """Escribe entrenamiento.csv y progreso.csv de ejemplo en sd (la última sesión de cada alumno cae `dias` atrás)."""
    from endotrainer.sim3d import scoring
    hoy = datetime.now().replace(hour=10, minute=0, second=0, microsecond=0)
    n_total = 0
    for al, (dias, bloques) in ALUMNOS.items():
        total = sum(b[2] for b in bloques)
        k = 0
        for drill, tier, n, s0, step, err in bloques:
            for j in range(n):
                k += 1
                when = hoy - timedelta(days=dias, hours=0) - timedelta(days=(total - k) // 2, hours=-(total - k) % 2 * 2)
                ent.append_csv(row(al, drill, tier, min(98, s0 + step * j), max(0, err - j // 2), when, k), ent.csv_path(sd))
                n_total += 1
    procs = [("AR", "pelvis", 66, 90, 4), ("AR", "pelvis", 74, 92, 3), ("AR", "anastomosis", 61, 85, 2), ("AR", "pelvis", 81, 94, 1),
             ("BM", "pelvis", 79, 95, 3), ("BM", "anastomosis", 72, 90, 2), ("DS", "pelvis", 70, 91, 2)]
    for al, proc, pun, seg, dias in procs:
        scoring.append_csv({"fecha": (hoy - timedelta(days=dias)).strftime("%Y-%m-%dT%H:%M:%S"), "procedimiento": proc,
                            "duracion_s": 420, "puntuacion": pun, "seguridad": seg, "cumple_umbral": "si" if pun >= 70 else "no",
                            "alumno": al}, os.path.join(sd, "progreso.csv"))
    return n_total


def guarda(out, name, img):
    p = os.path.join(out, name)
    cv2.imwrite(p, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print("  ", name, img.shape[1], "x", img.shape[0])


def paneles(out, sd):
    cfg = {"sessions_dir": sd}
    st, groups = menu.run(cfg, alumno="AR", display=False)
    ids = [c["id"] for _, _, r in groups for c in r]
    st["cursor"] = ids.index(IDS[1])
    guarda(out, "menu_calentamiento.png", menu.render_menu(st, groups)[0])
    # drill bloqueado (U = clipaje; AR aún no tiene ≥2★ en transferencia)
    s2 = dict(st); s2["cursor"] = ids.index(IDS[3])
    s2, res = menu.handle_key(ord("u"), s2, groups)
    assert res is None and s2.get("msg"), "el drill debería estar bloqueado"
    guarda(out, "menu_bloqueado.png", menu.render_menu(s2, groups)[0])
    # Mi progreso
    for tab_key, name in ((ord("1"), "progreso_procedimientos.png"), (ord("2"), "progreso_habilidades.png")):
        s3 = dict(st); s3["screen"] = "progress"
        menu.handle_key(tab_key, s3, groups)
        guarda(out, name, menu.render_menu(s3, groups)[0])
    s4 = dict(st); s4["screen"] = "progress"
    menu.handle_key(ord("3"), s4, groups)
    menu.render_menu(s4, groups)
    nombres = [r["alumno"] for r in s4["inst_rows"]]
    s4["inst_sel"] = nombres.index("CL")
    guarda(out, "progreso_instructor.png", menu.render_menu(s4, groups)[0])
    menu.handle_key(ord("l"), s4, groups)                                  # el instructor deja «libre» a CL
    menu.render_menu(s4, groups)
    s4["inst_rows"] = None
    guarda(out, "progreso_instructor_libre.png", menu.render_menu(s4, groups)[0])
    # menú de CL ya libre: todos los drills abiertos
    st5, groups5 = menu.run(cfg, alumno="CL", display=False)
    ids5 = [c["id"] for _, _, r in groups5 for c in r]
    st5["cursor"] = ids5.index(IDS[4])
    guarda(out, "menu_libre.png", menu.render_menu(st5, groups5)[0])
    return st, groups


def drills(out, tmp, sd):
    from endotrainer.sim3d import app3d
    resumenes = {}
    for d in IDS:
        dd = os.path.join(tmp, d)
        sim, rep, _ = app3d.run_demo(dd, preset="baja", backend_name="cpu", procedure=d, verbose=False)
        sim.close()
        for tag in ("mitad", "final"):
            src = os.path.join(dd, f"py3d_{d}_{tag}.png")
            if tag == "mitad":
                img = cv2.imread(src)
                guarda(out, f"{d}.png", img)
            else:
                resumenes[d] = (rep["entrenamiento_3d"], cv2.imread(src))
    # tarjeta final (agarre): resumen real con el informe del guion
    rep, fondo = resumenes[IDS[1]]
    # Historial vacío (primer registro): el guion automático completa el drill en ~2 s de tiempo simulado, así que no se
    # compara con ningún récord de ejemplo. Es la tarjeta real; solo los números son los del guion, no de una persona.
    summ = ent.summarize(rep, [], alumno="AR", version="1.3.48")
    from endotrainer.sim3d.entrenamiento_ui import render_drill_card
    guarda(out, "tarjeta_final.png", render_drill_card(fondo, summ))


def calibracion(out):
    """1.3.48: carteles REALES de la calibracion guiada (mismo HUD.draw del simulador sobre un fotograma sintético de la caja)."""
    from endotrainer.sim3d import app3d
    from endotrainer.tracking.color_marker import DEFAULT_MARKERS
    sim = app3d.Sim3D(960, 540, "baja", "cpu", verbose=False, procedure="hemicolectomia_izq")
    try:
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None)
        sim.pose_ar = True; sim.mouse["enabled"] = False
        R, t = sim.scope.pose()
        info = lambda o, nb, mp=0.8, tw=None: {"opening": o, "blobs": nb, "mode": None, "mask_pct": mp, "tip_world": tw, "pose_ok": True}

        def shot(name, now):
            raw = app3d.synthetic_box_frame(sim, R, t, 960, 540)
            tr, gr = sim.tracker, sim.grasp
            sim.tracker = None                                     # solo se dibuja el estado ya preparado del calibrador
            try:
                img = sim.frame(raw, now)
            finally:
                sim.tracker = tr
            guarda(out, name, img)
        sim.jaw_calibration_step()
        jc = sim.jcal; T0 = 0.0
        for i in range(14):                                        # ~0,6 s de cuenta atras (de 1,5 s) con la mano IZQ abierta
            jc.feed(T0 + i / 22, {"izquierda": info(0.30, 2)})
        shot("calibracion_abierta.png", 1.0)
        jc.feed(T0 + 2.0, {"izquierda": info(0.30, 1, mp=11.0)})     # color que marca de más: el cartel dice por qué no captura
        shot("calibracion_color.png", 1.1)
        for i in range(40):
            jc.feed(T0 + 3 + i / 22, {"izquierda": info(0.30, 2)})
        for i in range(40):
            jc.feed(T0 + 5 + i / 22, {"izquierda": info(0.0, 1)})
        jc.targets = [(0, (0.0, 0.17), "arriba-izquierda"), (1, (0.25, 0.17), "arriba-derecha"),
                      (2, (0.25, 0.0), "abajo-derecha"), (3, (0.0, 0.0), "abajo-izquierda")]
        jc.steps = [("izquierda", "open"), ("izquierda", "closed")] + [("izquierda", f"touch{j}") for j in range(4)]
        jc.i = 2; jc._reset_hold()
        for i in range(14):
            jc.feed(T0 + 8 + i / 22, {"izquierda": info(0.0, 1, tw=(0.004, 0.172))})
        shot("calibracion_alineacion.png", 1.2)
    finally:
        sim.renderer.release()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("docs", "manual")); ap.add_argument("--sin-drills", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ent.set_local(None)
    tmp = tempfile.mkdtemp(prefix="capmanual_")
    try:
        sd = os.path.join(tmp, "sessions"); os.makedirs(sd)
        print("datos de ejemplo:", datos_ejemplo(sd), "sesiones de drills")
        paneles(a.out, sd)
        calibracion(a.out)
        # tarjeta final con el historial de ejemplo ANTES de los desbloqueos de la captura de instructor
        if not a.sin_drills:
            drills(a.out, tmp, sd)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
