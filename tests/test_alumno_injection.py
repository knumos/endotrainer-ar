"""Protección del nombre de alumno (allowlist) y de celdas de texto del CSV (inyección de fórmulas)."""
import csv
import inspect
import os
import tempfile
import unicodedata
import unittest

from endotrainer.sim3d import app3d, menu, scoring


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


if __name__ == "__main__":
    unittest.main()
