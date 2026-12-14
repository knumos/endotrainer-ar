"""1.3.46: calentamiento tipo FLS en 3D/AR (drills con las pinzas reales), progresión adaptativa por alumno,
mecánicas de juego (estrellas, récords, rachas, reto del día, medallas) y panel de habilidades / instructor.
Sin sensores (excluidos por Oswaldo el 26 nov 2026). Las pruebas de lógica no necesitan taichi ni GL."""
import csv
import os
import tempfile
import unittest
from datetime import date, timedelta

import numpy as np

from endotrainer.sim3d import entrenamiento as ent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L, R = "izquierda", "derecha"
O, C = ent.OPEN, ent.CLOSED
FIELD, Z0 = (0.1, 0.07), 0.008


def tool(xy, jaw=O, caut=False, dz=0.0):
    return {"pos": np.array([xy[0], xy[1], Z0 + dz]), "jaw": jaw, "cautery": caut}


class Clock:
    def __init__(self, d):
        self.d, self.t = d, 0.0

    def step(self, tools, n=1, dt=1 / 60):
        for _ in range(n):
            self.d.update(self.t, tools); self.t += dt


def row(drill, tier="estudiante", stars=2, comp="si", score=70, alumno="OG", fecha="2026-11-20 10:00", errores=0, t=30.0):
    return {"fecha": fecha, "alumno": alumno, "drill": drill, "dificultad": tier, "completado": comp, "tiempo_s": str(t).replace(".", ","),
            "errores": str(errores), "puntuacion": str(score), "estrellas": str(stars), "recorrido_total_mm": "1200,5"}


class Configuracion(unittest.TestCase):
    def test_cinco_drills_con_teclas_libres_y_tres_dificultades(self):
        from endotrainer.sim3d import niveles
        ids = ent.drill_ids()
        # 1.3.51: + drill_energia (W) y drill_esponja (X), al final del orden de desbloqueo
        # 1.3.52: + drill_nudo_virtual (Y) y drill_sutura_continua (Z)
        # 1.3.53: + drill_needle_targeting (D) y drill_ring_tower (O): letras libres del menu
        self.assertEqual(ids, ["drill_posicion", "drill_agarre", "drill_transferencia", "drill_clipaje", "drill_corte",
                               "drill_energia", "drill_esponja", "drill_nudo_virtual", "drill_sutura_continua",
                               "drill_needle_targeting", "drill_ring_tower",
                               "drill_recorrer_intestino", "drill_cateter"])   # 1.3.59: teclas 7 y 8 (libres)
        keys = [ent.meta(d)["key"] for d in ids]
        self.assertEqual(keys, ["R", "S", "T", "U", "V", "W", "X", "Y", "Z", "D", "O", "7", "8"])
        usadas = set(niveles._g()["niveles"]["menu"].values()) | {"P", "0", "Q"}
        self.assertFalse(set(keys) & usadas)
        for d in ids:
            for t in ent.TIERS:
                p = ent.params(d, t)
                self.assertIn("t_corte_s", p, (d, t)); self.assertIn("penal_error_s", p, (d, t))
        self.assertEqual(set(ent.fuera()), {"endoloop", "gancho_tension", "nudo_intracorporeo"})
        self.assertTrue(ent.cfg()["progresion"]["bloqueo_obligatorio"])   # 1.3.47: el bloqueo es obligatorio por defecto

    def test_drills_fuera_de_procedures_y_de_la_ruta(self):
        from endotrainer.sim3d import app3d, niveles
        self.assertEqual(app3d.PROCEDURES[-1], "colecistectomia")
        self.assertFalse(set(ent.drill_ids()) & set(app3d.PROCEDURES))
        self.assertFalse(set(ent.drill_ids()) & set(niveles.route()))
        for d in ent.drill_ids():
            self.assertEqual(app3d.engine_of(d), "drill"); self.assertEqual(app3d.report_key(d), "entrenamiento_3d")
            c = app3d.proc_cfg(d)
            self.assertEqual(c["structures"], []); self.assertEqual(c["nodes"], []); self.assertEqual(c["drill"], d)
        with self.assertRaises(ValueError):
            app3d.proc_cfg("drill_inexistente")

    def test_cli_y_bat(self):
        with open(os.path.join(ROOT, "main3d.py"), encoding="utf-8") as f:
            src = f.read()
        with open(os.path.join(ROOT, "run3d_windows.bat"), "rb") as f:
            bat = f.read().decode("ascii")
        for d in ent.drill_ids():
            self.assertIn(f'"{d}"', src); self.assertIn(d, bat.split("for %%P in (")[1].split(")")[0])
        self.assertIn("--dificultad", src)
        self.assertIn("choice /c 123456789CEFGHIJKLMNAB ", bat)       # el menú de consola no cambia


class Puntuacion(unittest.TestCase):
    def test_fls_y_estrellas(self):
        self.assertEqual(ent.fls_score(30, 0, 60, 5, True, 1.0), 50)
        self.assertEqual(ent.fls_score(30, 2, 60, 5, True, 1.0), 33)
        self.assertEqual(ent.fls_score(200, 0, 60, 5, True, 1.0), 10)           # completado lento: mínimo 10
        self.assertEqual(ent.fls_score(10, 0, 60, 5, False, 0.5), 20)           # sin completar: <= 40
        self.assertEqual(ent.stars_for(90, True, 0), 3)
        self.assertEqual(ent.stars_for(90, True, 1), 2)
        self.assertEqual(ent.stars_for(59, True, 0), 1)
        self.assertEqual(ent.stars_for(99, False, 0), 0)


class Drills(unittest.TestCase):
    def test_reloj_empieza_al_ver_una_pinza(self):
        d = ent.make_drill("drill_posicion", "estudiante", FIELD, Z0); c = Clock(d)
        c.step({}, 30)
        self.assertIsNone(d.t0)
        c.step({L: tool(d.xy(0.02, 0.02))}, 60)
        self.assertAlmostEqual(d.elapsed(), 59 / 60, places=3)

    def test_posicion_mano_requerida_y_distractor(self):
        d = ent.make_drill("drill_posicion", "residente", FIELD, Z0); c = Clock(d)
        self.assertEqual(len(d.targets), 8); self.assertEqual(len(d.distract), 2)
        self.assertEqual(d.hand_req[:2], [L, R])
        c.step({R: tool(d.targets[0])}, 30)                      # objetivo 1 es con la izquierda
        self.assertEqual((d.done(), d.errors, d.err_kind), (0, 1, {"mano_equivocada": 1}))
        c.step({R: tool(d.xy(0.0, 0.0))}, 2)
        c.step({L: tool(d.targets[0])}, 25)
        self.assertEqual(d.done(), 1)
        c.step({L: tool(d.distract[0])}, 10); c.step({L: tool(d.xy(0, 0))}, 2); c.step({L: tool(d.distract[0])}, 10)
        self.assertEqual(d.err_kind["distractor"], 2)               # una por entrada, no por frame
        for j in range(1, len(d.targets)):
            c.step({d.hand_req[j]: tool(d.targets[j])}, 25)
        self.assertTrue(d.completed()); self.assertIsNotNone(d.t_fin)
        r = d.report()
        self.assertEqual((r["objetivos"], r["errores"]), (8, 3)); self.assertTrue(r["completado"])
        self.assertIn("APROXIMADO", r["nota"])

    def test_punta_alta_no_toca(self):
        d = ent.make_drill("drill_posicion", "estudiante", FIELD, Z0); c = Clock(d)
        c.step({L: tool(d.targets[0], dz=0.03)}, 40)                # 30 mm por encima: no cuenta
        self.assertEqual(d.done(), 0)

    def test_agarre_caida_fuera_vuelve_y_cuenta_error(self):
        d = ent.make_drill("drill_agarre", "estudiante", FIELD, Z0); c = Clock(d)
        o = d.obj[0]; home = o["home"].copy()
        c.step({L: tool(o["xy"], C)}, 3)                           # cerrada desde el principio: no agarra (hace falta cerrar)
        self.assertEqual(o["state"], "libre")
        c.step({L: tool(o["xy"], O)}, 2); c.step({L: tool(o["xy"], C)}, 2)
        self.assertEqual(o["state"], "llevada")
        c.step({L: tool(d.xy(0.5, 0.5), C)}, 3); c.step({L: tool(d.xy(0.5, 0.5), O)}, 10)   # 1.3.56: soltar_s 0,12 s
        self.assertEqual(d.err_kind, {"caida": 1}); self.assertTrue(np.allclose(o["xy"], home))
        c.step({L: tool(o["xy"], C)}, 2)                           # venía ABIERTA (la soltó): cerrar la toma otra vez
        c.step({L: tool(d.goals[0], C)}, 2); c.step({L: tool(d.goals[0], O)}, 10)
        self.assertEqual(o["state"], "en_diana"); self.assertEqual(d.done(), 1)

    def test_agarre_ignora_mordaza_desconocida_y_cae_si_se_pierde(self):
        d = ent.make_drill("drill_agarre", "estudiante", FIELD, Z0); c = Clock(d)
        o = d.obj[1]
        c.step({L: tool(o["xy"], O)}, 1); c.step({L: tool(o["xy"], C)}, 1)
        c.step({L: tool(d.xy(0.4, 0.5), None)}, 5)                # estado de mordaza desconocido: no suelta
        self.assertEqual(o["state"], "llevada")
        c.step({}, 1)                                               # pinza perdida con ficha: caída
        self.assertEqual(o["state"], "libre"); self.assertEqual(d.err_kind.get("caida"), 1)

    def test_transferencia_exige_pasar_de_mano(self):
        d = ent.make_drill("drill_transferencia", "estudiante", FIELD, Z0); c = Clock(d)
        o = d.obj[0]; g = d.goals[0]; mid = d.xy(0.5, 0.5)
        c.step({R: tool(o["xy"], O)}, 1); c.step({R: tool(o["xy"], C)}, 1)           # con la derecha primero: error
        self.assertEqual(d.err_kind, {"mano_equivocada": 1}); self.assertEqual(o["state"], "libre")
        c.step({R: tool(d.xy(0.9, 0.95), O)}, 1)
        c.step({L: tool(o["xy"], O)}, 1); c.step({L: tool(o["xy"], C)}, 1)
        c.step({L: tool(g, C)}, 2); c.step({L: tool(g, O)}, 10)                       # sin transferir: vuelve
        self.assertEqual(d.err_kind.get("sin_transferencia"), 1); self.assertEqual(d.done(), 0)
        c.step({L: tool(o["xy"], O)}, 1); c.step({L: tool(o["xy"], C)}, 1)
        c.step({L: tool(mid, C, dz=0.01), R: tool(mid, O, dz=0.01)}, 2)
        c.step({L: tool(mid, C, dz=0.01), R: tool(mid, C, dz=0.01)}, 2)
        self.assertEqual((o["by"], d.transfers), (R, 1))
        c.step({L: tool(d.xy(0.3, 0.95), O), R: tool(g, C)}, 2)                       # la izquierda abre: no cae
        c.step({R: tool(g, O)}, 10)
        self.assertEqual(o["state"], "en_diana"); self.assertEqual(d.errors, 2)

    def test_clipaje_zona_cierre_mantenido_y_abrir_entre_clips(self):
        # 1.3.58: el aplicador es la pinza DERECHA (mano_clip); la izquierda sujeta el vaso (tests/test_v1_3_58.py)
        d = ent.make_drill("drill_clipaje", "estudiante", FIELD, Z0); c = Clock(d)
        z0 = d.a + d.zones[0] * (d.b - d.a); z1 = d.a + d.zones[1] * (d.b - d.a)
        c.step({R: tool(z0, O)}, 1); c.step({R: tool(z0, C)}, 10)                    # 0,17 s: aún no hay clip
        self.assertEqual(d.clips, [])
        c.step({R: tool(z0, C)}, 30)
        self.assertEqual(d.done(), 1)
        c.step({R: tool(z1, C)}, 60)                                                  # sin abrir: no hay 2º clip
        self.assertEqual(len(d.clips), 1)
        mid = d.a + 0.5 * (d.b - d.a)
        c.step({R: tool(mid, O)}, 1); c.step({R: tool(mid, C)}, 40)                  # fuera de zona: error
        self.assertEqual(d.err_kind, {"clip_fuera_de_zona": 1})
        c.step({R: tool(z1, O)}, 1); c.step({R: tool(z1, C)}, 40)
        self.assertTrue(d.completed())

    def test_corte_cobertura_y_desviacion_con_gracia(self):
        # 1.3.58: el barrido con la pinza CERRADA es ahora modo_mordaza: barrido (por defecto: tijeretazos, test_v1_3_58)
        ent.set_local({"drills": {"drill_corte": {"comun": {"modo_mordaza": "barrido"}}}})
        self.addCleanup(ent.set_local, None)
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        out = d.c + np.array([d.R + d.band + 0.003, 0.0])
        for _ in range(20):                                         # temblor en el borde: 1 error por segundo como mucho
            c.step({R: tool(out, C)}, 1); c.step({R: tool(d.c + np.array([d.R, 0.0]), C)}, 1)
        self.assertEqual(d.err_kind.get("desviacion"), 1)
        n = 3 * d.ns
        for k in range(n):
            a = 2 * np.pi * k / n
            c.step({R: tool(d.c + d.R * np.array([np.cos(a), np.sin(a)]), O)}, 1)   # abierta: no corta
        self.assertLess(d.done(), 10)
        for k in range(n):
            a = 2 * np.pi * k / n
            c.step({R: tool(d.c + d.R * np.array([np.cos(a), np.sin(a)]), O, caut=True)}, 1)  # energía: corta
        self.assertTrue(d.completed())

    def test_recorrido_filtra_temblor_y_saltos(self):
        d = ent.make_drill("drill_posicion", "estudiante", FIELD, Z0); c = Clock(d)
        p = d.xy(0.05, 0.05)
        for i in range(100):                                        # temblor de 0,2 mm
            c.step({L: tool(p + np.array([0.0002 * (i % 2), 0.0]))}, 1)
        self.assertEqual(d.path[L], 0.0)
        for i in range(10):                                         # 10 pasos de 2 mm = 20 mm
            c.step({L: tool(p + np.array([0.002 * (i + 1), 0.0]))}, 1)
        c.step({L: tool(p + np.array([0.08, 0.0]))}, 1)             # salto de 58 mm: seguimiento perdido
        self.assertAlmostEqual(d.path[L] * 1000, 20.0, places=3)

    def test_capa_dibuja_y_clave_estable(self):
        proj = lambda P: (np.asarray(P)[:, :2] * 6000 + 40, np.full(len(P), 6000.0))
        for did in ent.drill_ids():
            d = ent.make_drill(did, "cirujano", FIELD, Z0)
            img = np.zeros((480, 680, 3), np.uint8); d.draw(img, proj, rgba=False)
            self.assertGreater(int(img.any(axis=2).sum()), 500, did)
            rgba = np.zeros((480, 680, 4), np.uint8); d.draw(rgba, proj, rgba=True)
            self.assertTrue((rgba[..., 3] > 0).any())


class Progresion(unittest.TestCase):
    D = "drill_agarre"

    def test_sube_tras_dos_buenas_y_baja_tras_tres_malas(self):
        h = [row(self.D, stars=2), row(self.D, stars=1)]
        self.assertEqual(ent.tier_for(h, "OG", self.D), "estudiante")
        h += [row(self.D, stars=2), row(self.D, stars=3)]
        self.assertEqual(ent.tier_for(h, "OG", self.D), "residente")
        h += [row(self.D, "estudiante", stars=3)] * 3                 # forzadas en otra dificultad: no cuentan
        self.assertEqual(ent.tier_for(h, "OG", self.D), "residente")
        h += [row(self.D, "residente", stars=0, comp="no")] * 3
        self.assertEqual(ent.tier_for(h, "OG", self.D), "estudiante")
        self.assertEqual(ent.tier_for(h, "AB", self.D), "estudiante")  # por alumno
        self.assertEqual(ent.tier_progress([row(self.D, stars=2)], "OG", self.D), ("estudiante", 1, 2))

    def test_desbloqueo_recomienda_y_siguiente(self):
        self.assertTrue(ent.unlocked([], "OG", "drill_posicion"))
        self.assertFalse(ent.unlocked([], "OG", "drill_agarre"))
        h = [row("drill_posicion", stars=1)]
        self.assertFalse(ent.unlocked(h, "OG", "drill_agarre")); self.assertEqual(ent.next_drill(h, "OG"), "drill_posicion")
        h.append(row("drill_posicion", stars=2))
        self.assertTrue(ent.unlocked(h, "OG", "drill_agarre")); self.assertEqual(ent.next_drill(h, "OG"), "drill_agarre")

    def test_record_racha_reto_medallas_rango(self):
        hoy = date(2026, 11, 26)
        f = lambda dd: (hoy - timedelta(days=dd)).isoformat() + " 09:00"
        h = [row("drill_posicion", stars=3, score=90, fecha=f(2), t=20.0), row("drill_posicion", stars=2, score=70, fecha=f(1), t=25.0),
             row("drill_posicion", stars=2, score=75, fecha=f(0), t=18.5)]
        b = ent.best(h, "OG", "drill_posicion")
        self.assertEqual((b["puntuacion"], b["tiempo_s"], b["estrellas"], b["n"]), (90, 18.5, 3, 3))
        self.assertEqual(ent.streak(h, "OG", hoy), (3, True))
        self.assertEqual(ent.streak(h, "OG", hoy + timedelta(days=3)), (0, False))
        r1, r2 = ent.daily_challenge(h, "OG", hoy), ent.daily_challenge(h, "OG", hoy)
        self.assertEqual(r1, r2); self.assertTrue(r1["texto"].startswith("Reto del día"))
        med = {m[0]: m[3] for m in ent.medals(h, "OG", hoy)}
        self.assertTrue(med["primer_drill"] and med["tres_estrellas"] and med["racha3"]); self.assertFalse(med["racha7"])
        self.assertEqual(ent.rank(h, "OG"), "estudiante")
        all_cir = [row(d, t, stars=3, score=95) for d in ent.drill_ids() for t in ent.TIERS[:2] for _ in range(2)]
        self.assertEqual(ent.rank(all_cir, "OG"), "cirujano")

    def test_resumen_record_subida_y_consejos_medidos(self):
        h = [row(self.D, stars=2, score=60)]
        rep = {"drill": self.D, "dificultad": "estudiante", "completado": True, "tiempo_s": 40.0, "t_corte_s": 90, "errores": 1,
               "errores_detalle": {"caida": 1}, "objetivos": 3, "objetivos_total": 3,
               "recorrido_mm": {"izquierda": 900.0, "derecha": 0.0, "total": 900.0}, "precision_mm": 2.5, "puntuacion": 70, "estrellas": 2}
        s = ent.summarize(rep, h, "OG", "1.3.46")
        self.assertTrue(s["nuevo_record"]); self.assertEqual(s["dificultad_siguiente"], "residente")
        self.assertIn("Sube", s["lineas"][0]); self.assertEqual(s["_tipo"], "entrenamiento")
        self.assertTrue(any("caída" in t for t in s["consejos"])); self.assertTrue(any("300 mm por objetivo" in t for t in s["consejos"]))
        self.assertEqual(s["siguiente_recomendado_id"], "drill_posicion")      # aún sin 2★ en posición


class CsvYPanel(unittest.TestCase):
    def test_csv_guard_anti_inyeccion_y_coma_decimal(self):
        with tempfile.TemporaryDirectory() as d:
            p = ent.csv_path(d)
            rep = {"drill": "drill_corte", "dificultad": "estudiante", "completado": False, "tiempo_s": 12.25, "errores": 0,
                   "objetivos": 40, "objetivos_total": 100, "recorrido_mm": {"izquierda": 1.5, "derecha": 2.0, "total": 3.5},
                   "precision_mm": None, "puntuacion": 16, "estrellas": 0, "errores_detalle": {"desviacion": 2}}
            for name in ("=HYPERLINK(\"http://x\")", "+cmd", "@SUM(A1)", "-2+3", "\t=1", "Ana;Ríos"):
                ent.append_csv(ent.row_from_report(rep, name, "1.3.46"), p)
            with open(p, encoding="utf-8-sig") as f:
                raw = f.read()
            rows = list(csv.reader(raw.splitlines(), delimiter=";"))
            self.assertEqual(rows[0], ent.COLUMNS)
            for r in rows[1:]:
                self.assertEqual(len(r), len(ent.COLUMNS))
                for cell in r:
                    self.assertFalse(cell[:1] in ("=", "+", "-", "@", "\t", "\r"), r)
            back = ent.read_csv(p)
            self.assertEqual(back[0]["tiempo_s"], "12,25"); self.assertEqual(ent._f(back[0]["tiempo_s"]), 12.25)
            self.assertNotIn(";", back[-1]["alumno"]); self.assertTrue(back[-1]["alumno"].startswith("Ana"))

    def test_habilidades_e_instructor_separan_alumnos(self):
        h = [row("drill_posicion", score=80), row("drill_posicion", score=90), row("drill_agarre", score=50, alumno="AB")]
        ph = [{"fecha": "2026-11-21 10:00", "alumno": "OG", "procedimiento": "apendicectomia", "puntuacion": "77"}]
        s = ent.skills_data(h, "OG", ph, today=date(2026, 11, 21))
        by = {e["drill"]: e for e in s["drills"]}
        self.assertEqual(by["drill_posicion"]["scores"], [80, 90]); self.assertEqual(by["drill_agarre"]["n"], 0)
        self.assertEqual(s["procedimientos"], [77.0])
        inst = {r["alumno"]: r for r in ent.instructor_data(h, ph)}
        self.assertEqual(set(inst), {"OG", "AB"})
        self.assertEqual(inst["OG"]["drills"]["drill_posicion"], 85.0); self.assertIsNone(inst["OG"]["drills"]["drill_agarre"])
        self.assertEqual(inst["AB"]["drills"]["drill_agarre"], 50.0); self.assertEqual(inst["OG"]["proc_media"], 77.0)


class Menu(unittest.TestCase):
    def _hist(self, d):
        p = ent.csv_path(d)
        for r in (row("drill_posicion", stars=2), row("drill_posicion", stars=3)):
            ent.append_csv(r, p)

    def test_grupo_calentamiento_teclas_y_cabe_en_720(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            self._hist(d)
            st, groups = menu.run({"sessions_dir": d}, alumno="OG", display=False)
            self.assertEqual(groups[0][0], menu.DRILL_GROUP)
            self.assertEqual([c["key"] for c in groups[0][2]], ["R", "S", "T", "U", "V", "W", "X", "Y", "Z", "D", "O", "7", "8"])   # 1.3.53: + D, O; 1.3.59: + 7, 8
            flat = [c for _, _, r in groups for c in r]
            self.assertEqual(len(flat), 32)   # 1.3.59: + intestino y cateter
            byid = {c["id"]: c for c in groups[0][2]}
            self.assertEqual(byid["drill_posicion"]["stars"], 3); self.assertEqual(byid["drill_posicion"]["tier"], "residente")
            self.assertTrue(byid["drill_agarre"]["unlocked"]); self.assertFalse(byid["drill_transferencia"]["unlocked"])
            self.assertEqual(sum(c.get("recommended_drill", False) for c in groups[0][2]), 1)
            _, res = menu.handle_key(ord("s"), dict(st), groups)
            self.assertEqual(res["procedure"], "drill_agarre")
            _, res = menu.handle_key(ord("B"), dict(st), groups)
            self.assertEqual(res["procedure"], "colecistectomia")
            img, hits = menu.render_menu(st, groups, size=(1280, 720))
            cards_ = [h for h in hits if h[4] == "card"]
            self.assertEqual(len(cards_), 32)
            self.assertTrue(all(h[3] <= 720 for h in cards_))

    def test_pestanas_mi_progreso(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            self._hist(d)
            st, groups = menu.run({"sessions_dir": d}, alumno="OG", display=False)
            st["screen"] = "progress"
            imgs = []
            for k in (9, 9, 9):
                img, hits = menu.render_menu(st, groups)
                imgs.append(img); self.assertEqual(img.shape, (720, 1280, 3))
                menu.handle_key(k, st, groups)
            self.assertEqual(st["tab"], "proc")
            self.assertFalse(np.array_equal(imgs[0], imgs[1])); self.assertFalse(np.array_equal(imgs[1], imgs[2]))
            menu.handle_key(ord("3"), st, groups); menu.render_menu(st, groups)
            self.assertEqual([r["alumno"] for r in st["inst_rows"]], ["OG"])
            menu.handle_key(13, st, groups)
            self.assertEqual((st["tab"], st["ver_alumno"]), ("hab", "OG"))
            _, hits = menu.render_menu(st, groups)
            tab_hit = next(h for h in hits if h[4] == "tab" and h[5] == "inst")
            menu.handle_click(tab_hit[0] + 3, tab_hit[1] + 3, hits, st, groups)
            self.assertEqual(st["tab"], "inst")
            menu.handle_key(27, st, groups)
            self.assertEqual(st["screen"], "menu")

    def test_tarjeta_final_del_drill(self):
        from endotrainer.sim3d.entrenamiento_ui import render_drill_card
        from endotrainer.sim3d.scoring import summary_key_action
        rep = {"drill": "drill_posicion", "dificultad": "estudiante", "completado": True, "tiempo_s": 20.0, "t_corte_s": 60, "errores": 0,
               "objetivos": 6, "objetivos_total": 6, "recorrido_mm": {"total": 600.0}, "precision_mm": 1.5, "puntuacion": 67, "estrellas": 2}
        s = ent.summarize(rep, [], "OG", "1.3.46")
        img = render_drill_card(np.zeros((720, 1280, 3), np.uint8), s)
        self.assertEqual(img.shape, (720, 1280, 3)); self.assertGreater(int(img.any(axis=2).sum()), 10000)
        self.assertEqual(summary_key_action(ord("n"), s), "next"); self.assertEqual(s["siguiente_recomendado_id"], "drill_agarre")
        self.assertEqual(summary_key_action(ord("r"), s), "repeat")


class Motor3D(unittest.TestCase):
    """Con taichi (CPU) y GL: el drill corre dentro de Sim3D, se dibuja alineado y guarda en entrenamiento.csv."""

    @classmethod
    def setUpClass(cls):
        try:
            import taichi  # noqa: F401
            from endotrainer.sim3d import app3d
            cls.app3d = app3d
            cls.sim = app3d.Sim3D(640, 360, "test", "cpu", verbose=False, procedure="drill_transferencia")
        except Exception as e:  # noqa
            raise unittest.SkipTest(f"sin GL/taichi: {e!r}")

    @classmethod
    def tearDownClass(cls):
        cls.sim.renderer.release()

    def test_proyeccion_de_la_capa_coincide_con_el_rayo_de_la_pinza(self):
        from endotrainer.sim3d.ar import display_to_source, pixel_ray
        sim = self.sim; R0, t0 = self.app3d.VirtualScope(sim.c).pose(); sim._pose_rt = (R0, t0)
        d = sim.tissue.drill
        for mirror in (False, True):
            sim.mirror = mirror
            for u, v in ((0.5, 0.5), (0.1, 0.15), (0.9, 0.85)):
                P = np.array([[*d.xy(u, v), d.z0]])
                px, ppm = sim.drill_project(P)
                q = (sim.w - 1 - px[0, 0], px[0, 1]) if mirror else (px[0, 0], px[0, 1])
                o, dr = pixel_ray(display_to_source(q, sim.w, sim.h, sim.c["render"]["fisheye_k"]), sim.K, R0, t0)
                s_ = (d.z0 - o[2]) / dr[2]
                self.assertLess(np.linalg.norm(o + s_ * dr - P[0]) * 1000, 0.3)
                self.assertGreater(ppm[0], 100)
        sim.mirror = False

    def test_demo_completa_y_guarda_en_entrenamiento_csv(self):
        app3d = self.app3d
        for did in ent.drill_ids():
            sim, rep, shots = app3d.run_demo(tempfile.mkdtemp(), 640, 360, "test", "cpu", save=False, verbose=False, procedure=did)
            try:
                r = rep["entrenamiento_3d"]
                self.assertTrue(r["completado"], did); self.assertEqual(r["errores"], 0, did); self.assertEqual(r["estrellas"], 3, did)
                self.assertNotIn("diseccion_3d", rep)
                self.assertLess(r["logica_ms_p95"], 2.0)                 # sin física: ~0,05 ms (no degrada FPS)
                self.assertFalse(np.array_equal(shots["inicio"], shots["final"]))
                with tempfile.TemporaryDirectory() as d:
                    sim.alumno = "=OG"
                    s = app3d.save_report(sim, d)
                    self.assertEqual(s["_tipo"], "entrenamiento"); self.assertEqual(s["estrellas"], 3)
                    self.assertTrue(os.path.exists(os.path.join(d, "entrenamiento.csv")))
                    self.assertFalse(os.path.exists(os.path.join(d, "progreso.csv")))
                    back = ent.read_csv(os.path.join(d, "entrenamiento.csv"))
                    self.assertFalse(back[0]["alumno"].startswith("=")); self.assertEqual(back[0]["drill"], did)
                    self.assertTrue(any(f.startswith("entreno3d_") for f in os.listdir(d)))
            finally:
                sim.close()

    def test_contexto_adaptativo_y_reinicio(self):
        app3d = self.app3d; sim = self.sim
        with tempfile.TemporaryDirectory() as d:
            p = ent.csv_path(d)
            for r in [row("drill_transferencia", stars=3)] * 2:
                ent.append_csv(r, p)
            sim.alumno = "OG"
            app3d.drill_context(sim, d)
            self.assertEqual(sim.tissue.drill.tier, "residente"); self.assertIn("Residente", sim.level_hud)
            self.assertEqual(len(sim.tissue.drill.obj), ent.params("drill_transferencia", "residente")["fichas"])
            self.assertIsNone(sim.tissue.contexto_drill["record"])      # aún sin sesiones en residente
            app3d.drill_context(sim, d, "estudiante")          # forzar una INFERIOR siempre vale (y no cuenta)
            self.assertEqual(sim.tissue.drill.tier, "estudiante"); self.assertTrue(sim.drill_tier_forzada)
            app3d.drill_context(sim, d, "cirujano")            # 1.3.47: forzar una superior a la ganada queda bloqueado
            self.assertEqual(sim.tissue.drill.tier, "residente"); self.assertFalse(sim.drill_tier_forzada)
            self.assertIn("BLOQUEADA", sim.tissue.contexto_drill["aviso"])
        sim.tissue.drill.errors = 3; sim.tissue.reset()
        self.assertEqual(sim.tissue.drill.errors, 0)

    def test_hud_del_drill(self):
        sim = self.sim
        lines, banner, worst, hint = sim._hud_args({})
        flat = " ".join(x if isinstance(x, str) else " ".join(c[0] for c in x[2]) for x in lines)
        self.assertIn("Fase:", flat); self.assertIn("Objetivos", flat); self.assertIn("Calentamiento", flat)
        self.assertIsNone(worst)
        self.assertIsNone(sim._score_vivo())

    def test_capa_gpu_del_drill_se_reutiliza(self):
        from endotrainer.sim3d.window_gl import PresentTarget
        sim = self.sim; raw = np.full((360, 640, 3), (40, 50, 70), np.uint8)
        sim.frame(raw, 1.0)
        pt = PresentTarget(sim.renderer.ctx, 640, 360); sim.gl_out = pt
        try:
            sim.frame(raw, 1.05)
            first = sim._gl_drill_prev
            for _ in range(5):
                sim.frame(raw, 1.05)
            self.assertIs(sim._gl_drill_prev, first)                   # nada visible cambió: misma capa
            sim.tissue.drill.version += 1
            sim.frame(raw, 1.05)
            self.assertIsNot(sim._gl_drill_prev, first)
            img = pt.read_bgr(); self.assertEqual(img.shape, (360, 640, 3))
        finally:
            sim.gl_out = None; pt.release()


if __name__ == "__main__":
    unittest.main()
