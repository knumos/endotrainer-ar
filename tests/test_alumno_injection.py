"""Protección del nombre de alumno (allowlist) y de celdas de texto del CSV (inyección de fórmulas)."""
import csv
from pathlib import Path
import inspect
import os
import tempfile
import unicodedata
import unittest

from endotrainer.sim3d import app3d, menu, niveles, scoring
from endotrainer.sim3d import textsafe


class TestCleanAlumno(unittest.TestCase):
    def test_conserva_acentos_y_ene(self):
        self.assertEqual(menu.clean_alumno("José Muñoz"), "José Muñoz")
        self.assertEqual(menu.clean_alumno("Ñoño Pérez"), "Ñoño Pérez")
        self.assertEqual(menu.clean_alumno("María Ángela"), "María Ángela")
        # NFD (acento descompuesto) se normaliza y se conserva
        nfd = unicodedata.normalize("NFD", "José Muñoz")
        self.assertNotEqual(nfd, "José Muñoz")
        self.assertEqual(menu.clean_alumno(nfd), "José Muñoz")

    def test_trunca_a_24(self):
        self.assertEqual(menu.clean_alumno("abcdefghijklmnopqrstuvwxyz"), "abcdefghijklmnopqrstuvwx")
        self.assertEqual(len(menu.clean_alumno("José " + "Ñ" * 30)), 24)

    def test_elimina_controles_y_bidis(self):
        # Cc/Cf se eliminan (no se sustituyen por espacio); un espacio ya presente se conserva
        self.assertEqual(menu.clean_alumno("José\nMuñoz"), "JoséMuñoz")
        self.assertEqual(menu.clean_alumno("José\tMuñoz"), "JoséMuñoz")
        self.assertEqual(menu.clean_alumno("José\rMuñoz"), "JoséMuñoz")
        self.assertEqual(menu.clean_alumno("José\x00Muñoz"), "JoséMuñoz")
        self.assertEqual(menu.clean_alumno("José\u200b Muñoz"), "José Muñoz")  # ZWSP (Cf)
        self.assertEqual(menu.clean_alumno("José\u200e Muñoz"), "José Muñoz")  # LTR mark
        self.assertEqual(menu.clean_alumno("Ana\u202eNúñez"), "AnaNúñez")      # RLO (Cf)
        self.assertEqual(menu.clean_alumno("AB\u200fCD"), "ABCD")              # RTL mark
        self.assertEqual(menu.clean_alumno("José\n Muñoz"), "José Muñoz")

    def test_allowlist_quita_simbolos_y_colapsa_espacios(self):
        self.assertEqual(menu.clean_alumno("  ana  \n rios; "), "ana rios")
        self.assertEqual(menu.clean_alumno("OG;x"), "OGx")
        self.assertEqual(menu.clean_alumno("=HYPERLINK(\"http://x\")"), "HYPERLINKhttpx")
        self.assertEqual(menu.clean_alumno("J. Muñoz-R."), "J. Muñoz-R.")
        self.assertEqual(menu.clean_alumno("Alumno 12"), "Alumno 12")
        self.assertEqual(menu.clean_alumno(""), "")
        self.assertEqual(menu.clean_alumno(None), "")
        self.assertEqual(menu.clean_alumno("@@@"), "")

    def test_lstrip_guion_y_punto_inicial(self):
        self.assertEqual(menu.clean_alumno("-ana"), "ana")
        self.assertEqual(menu.clean_alumno(".ana"), "ana")
        self.assertEqual(menu.clean_alumno(" - . ana"), "ana")
        self.assertEqual(menu.clean_alumno("---"), "")
        # el guion y el punto se conservan en medio / al final
        self.assertEqual(menu.clean_alumno("J. Muñoz-R."), "J. Muñoz-R.")

    def test_strip_tras_recorte_a_24(self):
        # 25 caracteres, el 24.º es espacio: tras recortar quedaría un espacio final
        raw = "abcdefghijklmnopqrstuvw x"
        self.assertEqual(len(raw), 25)
        self.assertEqual(raw[23], " ")
        out = menu.clean_alumno(raw)
        self.assertEqual(out, "abcdefghijklmnopqrstuvw")
        self.assertFalse(out.endswith(" "))
        self.assertLessEqual(len(out), menu.MAX_NAME)
        # 25 caracteres con espacio no terminal: recorte a 24 sin espacio final
        raw24 = "abcde fghijklmnopqrstuvwx"
        self.assertEqual(len(raw24), 25)
        out24 = menu.clean_alumno(raw24)
        self.assertEqual(out24, "abcde fghijklmnopqrstuvw")
        self.assertEqual(len(out24), 24)
        self.assertFalse(out24.endswith(" "))

    def test_apostrofos_solo_tras_caracter_aceptado(self):
        self.assertEqual(menu.clean_alumno("O'Connor"), "O'Connor")
        self.assertEqual(menu.clean_alumno("O’Connor"), "O’Connor")  # U+2019
        self.assertEqual(menu.clean_alumno("'Connor"), "Connor")
        self.assertEqual(menu.clean_alumno("’Connor"), "Connor")

    def test_marcas_combinantes_mn_mc(self):
        # Devanagari: virama (Mn) y matras (Mc) se conservan tras una letra
        self.assertEqual(menu.clean_alumno("प्रिया"), "प्रिया")
        # una marca combinante suelta al inicio se descarta; el resto se conserva
        self.assertEqual(menu.clean_alumno("\u0301ana"), "ana")
        # español NFD (acento descompuesto) sigue saliendo bien vía NFC
        nfd = unicodedata.normalize("NFD", "José Muñoz")
        self.assertEqual(menu.clean_alumno(nfd), "José Muñoz")
        nfc = unicodedata.normalize("NFC", "María Ángela")
        self.assertEqual(menu.clean_alumno(nfc), "María Ángela")


    def test_idempotencia(self):
        c = menu.clean_alumno
        cases = [
            "-'ana",
            "-\u0303a",  # guion + tilde combinante + a
            "O'Connor",
            "प्रिया",
            "-ana",
            ".ana",
            "'Connor",
            "\u0301ana",
            "  ana  \n rios; ",
            '=HYPERLINK("http://x")',
            "José Muñoz",
            unicodedata.normalize("NFD", "José Muñoz"),
            "J. Muñoz-R.",
            "---",
            "",
            None,
            " =CMD",
            "A" * 30,
            "abcdefghijklmnopqrstuvw x",
            " - . 'ana",
            "-\u0301ana",
            "='ana",
            "@-ana",
            "O’Connor",
            "\u200b-ana",
            " -'O'Connor",
            "=. -'ana",
            "\u00a0-ana",
            "a-b.c",
            "  ",
            "...",
        ]
        for x in cases:
            self.assertEqual(c(c(x)), c(x), repr(x))
        self.assertEqual(c("-'ana"), "ana")
        self.assertEqual(c("-\u0303a"), "a")
        self.assertEqual(c("O'Connor"), "O'Connor")
        self.assertEqual(c("प्रिया"), "प्रिया")
        # el primer paso ya deja un valor estable (no "'ana" ni marca suelta)
        self.assertFalse(c("-\u0303a").startswith("\u0303"))
        self.assertNotEqual(c("-'ana"), "'ana")

    def test_puntos_de_entrada_cli_config_menu(self):
        self.assertEqual(menu.resolve_alumno({"alumno": "José Muñoz"}, None), "José Muñoz")
        self.assertEqual(menu.resolve_alumno({"alumno": "=CMD"}, None), "CMD")
        self.assertEqual(menu.resolve_alumno({"alumno": "de config"}, "  AB  "), "AB")
        self.assertEqual(menu.resolve_alumno({"alumno": "A\u202eB"}, None), "AB")
        name = menu.ask_alumno("", get_key=[ord(c) for c in "OG=x"] + [13])
        self.assertEqual(name, "OGx")
        self.assertEqual(menu.ask_alumno("José Muñoz", get_key=[27]), "José Muñoz")


class TestFmtFormulaInjection(unittest.TestCase):
    def test_antepone_comilla_a_prefijos_peligrosos(self):
        self.assertEqual(scoring._fmt("=HYPERLINK(\"http://x\")"), "'=HYPERLINK(\"http://x\")")
        self.assertEqual(scoring._fmt("+1"), "'+1")
        self.assertEqual(scoring._fmt("-1"), "'-1")
        self.assertEqual(scoring._fmt("@foo"), "'@foo")
        self.assertEqual(scoring._fmt("\tfoo"), "'\tfoo")
        self.assertEqual(scoring._fmt("\rfoo"), "'\rfoo")

    def test_texto_normal_y_no_texto_sin_cambios(self):
        self.assertEqual(scoring._fmt("José Muñoz"), "José Muñoz")
        self.assertEqual(scoring._fmt("OG"), "OG")
        self.assertEqual(scoring._fmt("2-1-1"), "2-1-1")
        self.assertEqual(scoring._fmt(""), "")
        self.assertEqual(scoring._fmt(None), "")
        self.assertEqual(scoring._fmt(1.5), "1,5")
        self.assertEqual(scoring._fmt(-1.25), "-1,25")
        self.assertEqual(scoring._fmt(-1), "-1")  # entero: no es celda de texto
        self.assertEqual(scoring._fmt(0), "0")

    def test_fmt_mira_primer_caracter_significativo(self):
        self.assertEqual(scoring._fmt(" =CMD"), "' =CMD")
        self.assertEqual(scoring._fmt("\u200b=HYPERLINK(1)"), "'\u200b=HYPERLINK(1)")
        self.assertEqual(scoring._fmt("  @foo"), "'  @foo")
        # espacios/Cf solos no se citan
        self.assertEqual(scoring._fmt("   "), "   ")
        self.assertEqual(scoring._fmt("\u200b\u200e"), "\u200b\u200e")

    def test_append_csv_aplica_fmt_en_celdas_de_texto(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "progreso.csv")
            row = {c: "" for c in scoring.COLUMNS}
            row["alumno"] = "=HYPERLINK(1)"
            row["siguiente_recomendado"] = "+1"
            row["nudo"] = "-1"
            row["backend"] = "@foo"
            row["preset"] = "\tbar"
            row["nivel"] = "\rbaz"
            row["procedimiento"] = "apendicectomia"
            row["puntuacion"] = 88
            scoring.append_csv(row, p)
            with open(p, "rb") as f:
                raw_b = f.read()
            with open(p, encoding="utf-8-sig", newline="") as f:
                raw = f.read()
                f.seek(0)
                rec = list(csv.reader(f, delimiter=";"))
            data = dict(zip(rec[0], rec[1]))
            self.assertEqual(data["alumno"], "'=HYPERLINK(1)")
            self.assertEqual(data["siguiente_recomendado"], "'+1")
            self.assertEqual(data["nudo"], "'-1")
            self.assertEqual(data["backend"], "'@foo")
            self.assertEqual(data["preset"], "'\tbar")
            self.assertEqual(data["nivel"], "'\rbaz")
            self.assertEqual(data["procedimiento"], "apendicectomia")
            self.assertEqual(data["puntuacion"], "88")
            # la comilla va en el archivo, no solo en el parseo
            self.assertIn("'=HYPERLINK(1)", raw)
            self.assertIn(b"'\rbaz", raw_b)


class TestAlumnoEnScoringYRunLive(unittest.TestCase):
    def test_summarize_sanitiza_alumno(self):
        rep = {
            "procedimiento": "pelvis",
            "fecha": "2026-11-13",
            "duracion_s": 1,
            "alumno": "=HYPERLINK(\"http://x\")José\u200b Muñoz",
        }
        s = scoring.summarize(rep)
        self.assertEqual(s["alumno"], "HYPERLINKhttpxJosé Muñoz")
        self.assertNotRegex(s["alumno"], r"[=+@\t\r]")
        s2 = scoring.summarize({**rep, "alumno": "José Muñoz"})
        self.assertEqual(s2["alumno"], "José Muñoz")
        s3 = scoring.summarize({**rep, "alumno": "A" * 30})
        self.assertEqual(s3["alumno"], "A" * 24)

    def test_run_live_aplica_clean_alumno(self):
        src = inspect.getsource(app3d.run_live)
        self.assertIn("clean_alumno", src)
        self.assertIn("sim.alumno = clean_alumno", src)


    def test_upgrade_csv_no_cita_numericos_y_guarda_texto(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "progreso.csv")
            old = scoring.COLUMNS[:-1]  # sin columna alumno (prefijo de COLUMNS)
            by = {c: "" for c in old}
            by["fecha"] = "2026-11-01"
            by["procedimiento"] = "apendicectomia"
            by["margen_min_mm"] = "-3,5"
            by["tension_max_N"] = "-1.25"
            by["puntuacion"] = "88"
            by["backend"] = "=CMD"
            by["nudo"] = "2-1-1"
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(old)
                w.writerow([by[c] for c in old])
            row = {c: "" for c in scoring.COLUMNS}
            row["alumno"] = "OG"
            row["procedimiento"] = "pelvis"
            scoring.append_csv(row, p)
            with open(p, encoding="utf-8-sig", newline="") as f:
                rec = list(csv.reader(f, delimiter=";"))
            data = dict(zip(rec[0], rec[1]))
            self.assertEqual(data["margen_min_mm"], "-3,5")
            self.assertEqual(data["tension_max_N"], "-1.25")
            self.assertEqual(data["puntuacion"], "88")
            self.assertEqual(data["backend"], "'=CMD")
            self.assertEqual(data["nudo"], "2-1-1")
            self.assertEqual(data["alumno"], "")


class TestRoundtripCsvFilterHistory(unittest.TestCase):
    """Ida y vuelta CSV → read_history → filter_history (casos pedidos por Sec)."""

    CASES = (
        ("-ana", "ana"),
        ("O'Connor", "O'Connor"),
        ("abcde fghijklmnopqrstuvwx", "abcde fghijklmnopqrstuvw"),  # 25 chars → 24, sin espacio final
    )

    def test_summarize_append_read_filter(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "progreso.csv")
            for raw, expected in self.CASES:
                self.assertEqual(menu.clean_alumno(raw), expected)
                self.assertFalse(expected.endswith(" "))
                self.assertLessEqual(len(expected), 24)
                if raw == "abcde fghijklmnopqrstuvwx":
                    self.assertEqual(len(raw), 25)
                    self.assertEqual(len(expected), 24)
                rep = {
                    "procedimiento": "pelvis",
                    "fecha": "2026-11-13",
                    "duracion_s": 1,
                    "alumno": raw,
                }
                s = scoring.summarize(rep)
                self.assertEqual(s["alumno"], expected)
                scoring.append_csv(s, p)
            history = niveles.read_history(p)
            self.assertEqual(len(history), 3)
            for raw, expected in self.CASES:
                found = niveles.filter_history(history, raw)
                self.assertEqual(len(found), 1, raw)
                self.assertEqual(found[0]["alumno"], expected)
                self.assertEqual(len(niveles.filter_history(history, expected)), 1)

    def test_filter_history_casas_grafias_viejas(self):
        # filas previas al guard (o sucias) casan tras clean_alumno a ambos lados
        h = [
            {"procedimiento": "pelvis", "alumno": "ana rios,"},
            {"procedimiento": "pelvis", "alumno": "-ana"},
            {"procedimiento": "pelvis", "alumno": "'-ana"},
        ]
        self.assertEqual(len(niveles.filter_history(h, "ana rios")), 1)
        self.assertEqual(len(niveles.filter_history(h, "-ana")), 2)
        self.assertEqual(len(niveles.filter_history(h, "ana")), 2)


class TestTextsafeModule(unittest.TestCase):
    def test_reexport_y_sin_ciclo_ni_cv2(self):
        self.assertIs(menu.clean_alumno, textsafe.clean_alumno)
        self.assertIs(menu.MAX_NAME, textsafe.MAX_NAME)
        src_ts = Path(textsafe.__file__).read_text(encoding="utf-8")
        src_sc = Path(scoring.__file__).read_text(encoding="utf-8")
        self.assertNotIn("from .menu", src_sc)
        self.assertNotIn("import menu", src_sc)
        import ast
        tree = ast.parse(src_ts)
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported += [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported.append((node.module or "").split(".")[0])
        self.assertEqual(set(imported) - {"", "__future__"}, {"unicodedata"})
        self.assertNotIn("cv2", imported)


class TestIsNumericCell(unittest.TestCase):
    def test_acepta_numeros_estrictos(self):
        for s in ("88", "0", "-3,5", "-1.25", "+1", "1e10", "1E-2", "3,14e+1", "0.0", "-0"):
            self.assertTrue(scoring._is_numeric_cell(s), s)

    def test_rechaza_nan_inf_guion_bajo_y_espacios(self):
        for s in ("nan", "NaN", "inf", "INF", "-inf", "+inf", "1_000", " 5 ", "5 ", " 5",
                  "", "2-1-1", ".", "-.", "+.", "1.", ".5", "1, ", "1e", "1e+", "--1", "++1"):
            self.assertFalse(scoring._is_numeric_cell(s), s)
        self.assertFalse(scoring._is_numeric_cell(None))
        self.assertFalse(scoring._is_numeric_cell(88))  # solo str


class TestFirstSignificantChar(unittest.TestCase):
    def test_salta_espacio_z_y_cf_pero_no_tab_ni_cr(self):
        f = textsafe._first_significant_char
        self.assertEqual(f(" =CMD"), "=")
        self.assertEqual(f("\u200b=X"), "=")          # ZWSP (Cf)
        self.assertEqual(f("\u00a0=CMD"), "=")         # nbsp (Zs)
        self.assertEqual(f("\u2003@foo"), "@")         # em space (Zs)
        self.assertEqual(f("\u2028+1"), "+")           # line separator (Zl)
        self.assertEqual(f("\tfoo"), "\t")
        self.assertEqual(f("\rfoo"), "\r")
        self.assertEqual(f(" \tfoo"), "\t")            # espacio se salta; tab se evalúa
        self.assertEqual(f("\n=CMD"), "=")             # LF no es prefijo: se salta
        self.assertEqual(f("   "), "")
        self.assertEqual(f("\u200b\u200e"), "")
        self.assertEqual(f("OG"), "O")
        self.assertEqual(f(""), "")

    def test_fmt_usa_la_misma_regla(self):
        self.assertEqual(scoring._fmt("\u00a0=CMD"), "'\u00a0=CMD")
        self.assertEqual(scoring._fmt(" \tfoo"), "' \tfoo")
        self.assertEqual(scoring._fmt("\n=CMD"), "'\n=CMD")


class TestEditKeyInicio(unittest.TestCase):
    def test_rechaza_espacio_punto_guion_con_buffer_vacio(self):
        st = {"name_buf": "", "editing": True, "alumno": ""}
        menu._edit_key(ord(" "), st)
        self.assertEqual(st["name_buf"], "")
        menu._edit_key(ord("."), st)
        self.assertEqual(st["name_buf"], "")
        menu._edit_key(ord("-"), st)
        self.assertEqual(st["name_buf"], "")
        menu._edit_key(ord("a"), st)
        self.assertEqual(st["name_buf"], "a")
        # en medio sí se aceptan
        menu._edit_key(ord("-"), st)
        self.assertEqual(st["name_buf"], "a-")
        menu._edit_key(ord("."), st)
        self.assertEqual(st["name_buf"], "a-.")
        menu._edit_key(ord(" "), st)
        self.assertEqual(st["name_buf"], "a-. ")
        # apóstrofo al inicio sigue rechazado por el allowlist
        st2 = {"name_buf": "", "editing": True, "alumno": ""}
        menu._edit_key(ord("'"), st2)
        self.assertEqual(st2["name_buf"], "")



if __name__ == "__main__":
    unittest.main()
