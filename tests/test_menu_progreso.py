"""Menú gráfico N0-N4, identidad del alumno y chips del HUD (lote 2). Sin ventana OpenCV."""
import csv, os, tempfile, unittest

import numpy as np

from endotrainer.sim3d import app3d, menu, niveles, scoring


def _apx(mob=95.0, lig=1):
    return {"procedimiento": "apendicectomia", "diseccion_3d": {"movilizacion_pct": mob, "pediculos_total": 1,
                                                                "vasos_ligados": {"A. apendicular": 1.0} if lig else {}}}


def rows(*entries):
    """entries: dicts o (proc, score, umbral, alumno)."""
    out = []
    for e in entries:
        if isinstance(e, dict):
            out.append(e)
            continue
        proc, score, umbral, alumno = e
        out.append({"procedimiento": proc, "puntuacion": score, "seguridad": "90",
                    "cumple_umbral": umbral, "alumno": alumno})
    return out


class AlumnoCSV(unittest.TestCase):
    def test_columna_al_final(self):
        # 1.3.51: tras alumno van las columnas de metricas uniformes (tambien al final, mismo mecanismo de upgrade)
        from endotrainer.sim3d.metricas_uniformes import COLUMNAS
        i = scoring.COLUMNS.index("alumno")
        self.assertEqual(scoring.COLUMNS[i - 1], "siguiente_recomendado")
        self.assertEqual(scoring.COLUMNS[i + 1:], COLUMNAS + [c for c in scoring.COLUMNS if c.startswith("p1_")])   # 1.3.64: p1_* (Anat) tambien al final
        self.assertIn("alumno", scoring.LEVEL_COLUMNS)

    def test_filter_history(self):
        h = rows(("apendicectomia", "80", "si", "OG"), ("apendicectomia", "70", "no", "AB"),
                 ("apendicectomia", "60", "si", ""))
        self.assertEqual(len(niveles.filter_history(h, "OG")), 1)
        self.assertEqual(len(niveles.filter_history(h, "AB")), 1)
        self.assertEqual(len(niveles.filter_history(h, "")), 3)
        self.assertEqual(len(niveles.filter_history(h, None)), 3)

    def test_racha_por_alumno(self):
        # OG tiene 2 sesiones al umbral; AB solo 1. Sin filtrar se mezclarían.
        h = rows(("apendicectomia", "80", "si", "OG"), ("apendicectomia", "85", "si", "AB"),
                 ("apendicectomia", "90", "si", "OG"))
        og = niveles.filter_history(h, "OG")
        self.assertEqual(niveles.consecutive_ok("apendicectomia", og), 2)
        self.assertEqual(niveles.consecutive_ok("apendicectomia", niveles.filter_history(h, "AB")), 1)
        nid, txt = niveles.recommend_from_history(h, "OG")
        self.assertEqual(nid, "colecistectomia")
        nid2, _ = niveles.recommend_from_history(h, "AB")
        self.assertEqual(nid2, "apendicectomia")
        self.assertIn("1/2", _)

    def test_recommend_from_history_vacio(self):
        pid, txt = niveles.recommend_from_history([], "OG")
        self.assertEqual(pid, niveles.route()[0])
        self.assertIn("empieza por", txt)

    def test_summarize_filtra_y_escribe_alumno(self):
        apx = _apx
        prev = [{"procedimiento": "apendicectomia", "cumple_umbral": "si", "alumno": "OG"}]
        r = apx(); r["alumno"] = "OG"
        s = scoring.summarize(r, prev)
        self.assertEqual(s["alumno"], "OG")
        self.assertEqual(s["siguiente_recomendado_id"], "colecistectomia")
        r2 = apx(); r2["alumno"] = "AB"
        s2 = scoring.summarize(r2, prev)
        self.assertIn("1/2", s2["siguiente_recomendado"])   # la racha de OG no cuenta para AB

    def test_append_csv_alumno_y_upgrade(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "progreso.csv")
            # CSV "versión anterior" = COLUMNS sin alumno
            ia = scoring.COLUMNS.index("alumno")
            old = scoring.COLUMNS[:ia]
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";"); w.writerow(old); w.writerow(["2026-11-01"] + [""] * (len(old) - 1))
            r = _apx(); r["alumno"] = "OG"
            scoring.append_csv(scoring.summarize(r), p)
            with open(p, encoding="utf-8-sig", newline="") as f:
                R = list(csv.reader(f, delimiter=";"))
            self.assertEqual(R[0], scoring.COLUMNS)
            self.assertEqual(R[0][ia], "alumno")
            self.assertEqual(R[1][ia], "")          # fila antigua, alumno vacío
            self.assertEqual(dict(zip(R[0], R[2]))["alumno"], "OG")
            self.assertTrue(all(len(row) == len(scoring.COLUMNS) for row in R))


class MenuGrafico(unittest.TestCase):
    def test_cards_resaltan_recomendado_y_ultimo_puntaje(self):
        h = rows(("apendicectomia", "88", "si", "OG"), ("apendicectomia", "91", "si", "OG"))
        groups, rec = menu.cards(h, "OG")
        self.assertEqual(rec, "colecistectomia")
        by_id = {c["id"]: c for _, _, row in groups for c in row}
        self.assertEqual(by_id["apendicectomia"]["score"], "91")
        self.assertEqual(by_id["apendicectomia"]["umbral"], "si")
        self.assertTrue(by_id["colecistectomia"]["recommended"])
        self.assertFalse(by_id["apendicectomia"]["recommended"])
        self.assertIn("A", {c["key"] for c in by_id.values()})
        # los 19 modos con nivel aparecen
        self.assertEqual(len(by_id), 19)
        self.assertEqual([n for n, _, _ in groups], [0, 1, 2, 3, 4])

    def test_atajos_y_enter(self):
        groups, rec = menu.cards([], "OG")
        st = {"screen": "menu", "cursor": 0, "alumno": "OG", "editing": False}
        _, res = menu.handle_key(ord("B"), st, groups)
        self.assertEqual(res, {"action": "start", "procedure": "colecistectomia", "alumno": "OG"})
        _, res = menu.handle_key(ord("2"), st, groups)
        self.assertEqual(res["procedure"], "anastomosis")
        # Q no se confunde con flecha izquierda (código 81)
        _, res = menu.handle_key(ord("q"), st, groups)
        self.assertEqual(res["action"], "quit")
        st = {"screen": "menu", "cursor": 0, "alumno": "OG", "editing": False}
        _, res = menu.handle_key(13, st, groups)
        self.assertEqual(res["action"], "start")
        # flechas mueven el cursor sin arrancar
        st = {"screen": "menu", "cursor": 0, "alumno": "OG"}
        menu.handle_key(2555904, st, groups)   # derecha
        self.assertEqual(st["cursor"], 1)
        menu.handle_key(ord("p"), st, groups)
        self.assertEqual(st["screen"], "progress")
        menu.handle_key(27, st, groups)
        self.assertEqual(st["screen"], "menu")

    def test_ask_alumno_y_limpia_csv(self):
        # "OG;x" se sanitiza; Enter confirma
        name = menu.ask_alumno("", get_key=[ord(c) for c in "OG;x"] + [13])
        self.assertEqual(name, "OGx")  # ';' queda fuera del allowlist (antes se sustituía por ',')
        self.assertNotIn(";", name)
        # Esc conserva el valor inicial
        self.assertEqual(menu.ask_alumno("AB", get_key=[27]), "AB")
        self.assertEqual(menu.clean_alumno("  ana  \n rios; "), "ana rios")
        self.assertEqual(menu.resolve_alumno({"alumno": "OG"}, None), "OG")
        self.assertEqual(menu.resolve_alumno({"alumno": "OG"}, " AB "), "AB")

    def test_progreso_tendencia_y_subida(self):
        h = rows(
            ("apendicectomia", "70", "si", "OG"),
            ("apendicectomia", "80", "si", "OG"),
            ("colecistectomia", "60", "no", "OG"),
            ("colecistectomia", "90", "si", "AB"),   # otro alumno: no debe aparecer
        )
        d = menu.progress_data(h, "OG")
        self.assertEqual(d["n_sessions"], 3)
        self.assertEqual(d["alumno"], "OG")
        self.assertEqual(len(d["recent"]), 3)
        by = {p["id"]: p for p in d["by_proc"]}
        self.assertEqual(by["apendicectomia"]["racha"], 2)
        self.assertTrue(by["apendicectomia"]["sube"])
        self.assertEqual(by["colecistectomia"]["racha"], 0)
        self.assertNotIn("colecistectomia", [r["procedimiento"] for r in d["recent"] if r.get("alumno") == "AB"])
        self.assertEqual(d["recommended"], "colecistectomia")  # último de OG no cumple → repetir cole

    def test_render_menu_sin_ventana(self):
        groups, _ = menu.cards(rows(("apendicectomia", "88", "si", "OG")), "OG")
        st = {"screen": "menu", "cursor": 0, "alumno": "OG"}
        img, hits = menu.render_menu(st, groups, size=(1280, 720))
        self.assertEqual(img.shape, (720, 1280, 3))
        kinds = {h[4] for h in hits}
        self.assertIn("card", kinds)
        self.assertGreaterEqual(sum(1 for h in hits if h[4] == "card"), 19)
        kind, payload = menu.hit_at(hits, hits[-1][0] + 5, hits[-1][1] + 5)
        st2, ev = menu.handle_click(hits[-1][0] + 5, hits[-1][1] + 5, hits, dict(st), groups)
        self.assertEqual(ev, "select")
        # Mi progreso
        st["screen"] = "progress"
        st["progress"] = menu.progress_data(rows(("apendicectomia", "88", "si", "OG")), "OG")
        img2, _ = menu.render_menu(st, groups, size=(1280, 720))
        self.assertEqual(img2.shape, (720, 1280, 3))
        self.assertFalse(np.array_equal(img, img2))


class HudChips(unittest.TestCase):
    def test_bar_state(self):
        self.assertEqual(app3d.bar_state(90, 90), "ok")
        self.assertEqual(app3d.bar_state(89, 90), "mid")
        self.assertEqual(app3d.bar_state(44, 90), "low")
        self.assertEqual(app3d.tension_state(0.5), "ok")
        self.assertEqual(app3d.tension_state(0.7), "mid")
        self.assertEqual(app3d.tension_state(0.95), "low")

    def test_draw_bars_row(self):
        hud = app3d.HUD(panel=False)
        img = np.zeros((200, 640, 3), np.uint8)
        lines = ["Título", ("bars", "CVS:", [("anterior 80%", 80, "mid"), ("posterior 100%", 100, "ok")])]
        out = hud.draw(img, lines, hint="h = ayuda")
        # hay píxeles verdes (ok) y ámbar (mid, BGR 0,190,255)
        self.assertTrue((out[:, :, 1] > 150).any())          # verde del chip ok
        self.assertTrue(((out[:, :, 0] > 200) & (out[:, :, 1] > 150)).any())  # ámbar

    def test_layout_wraps(self):
        hud = app3d.HUD(panel=False)
        chips = [(f"G{i} 10%", 10, "low") for i in range(12)]
        rows, lw = hud._layout_bars(("bars", "Ganglios:", chips), 280, 16)
        self.assertGreater(len(rows), 1)
        self.assertEqual(rows[0][0], "Ganglios:")
        self.assertEqual(rows[1][0], "")
        self.assertEqual(sum(len(r[1]) for r in rows), 12)


if __name__ == "__main__":
    unittest.main()
