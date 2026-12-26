"""1.3.47: bloqueo OBLIGATORIO de drills con desbloqueo del instructor («libre»), umbrales de estrellas y corte
(mordaza y/o energía) configurables desde config.yaml, vista de instructor con todos los alumnos y manuales con capturas.
Lógica pura (sin taichi ni GL) salvo las comprobaciones de render del menú (OpenCV)."""
import csv
import os
import re
import tempfile
import unittest

import numpy as np
import yaml

from endotrainer.sim3d import entrenamiento as ent
from tests.test_v1_3_46 import C, FIELD, O, R, Z0, Clock, row, tool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDS = ent.drill_ids()
POS, AGA, TRA = IDS[0], IDS[1], IDS[2]


class Base(unittest.TestCase):
    def setUp(self):
        ent.set_local(None)

    def tearDown(self):
        ent.set_local(None)


class ConfigLocal(Base):
    def test_defaults_sin_config_local(self):
        c = ent.cfg()
        self.assertEqual((c["puntuacion"]["estrellas_2"], c["puntuacion"]["estrellas_3"]), (60, 85))
        self.assertTrue(c["progresion"]["bloqueo_obligatorio"]); self.assertTrue(c["progresion"]["instructor_desbloqueo"])
        self.assertEqual(ent.params("drill_corte", "estudiante")["acepta"], ["mordaza", "energia"])

    def test_umbrales_de_estrellas_configurables(self):
        self.assertEqual(ent.stars_for(70, True, 0), 2); self.assertEqual(ent.stars_for(90, True, 0), 3)
        ent.set_local({"puntuacion": {"estrellas_2": 75, "estrellas_3": 95}})
        self.assertEqual(ent.stars_for(70, True, 0), 1)                  # ya no llega a 2★
        self.assertEqual(ent.stars_for(80, True, 0), 2); self.assertEqual(ent.stars_for(90, True, 0), 2)
        self.assertEqual(ent.stars_for(96, True, 0), 3); self.assertEqual(ent.stars_for(96, True, 1), 2)
        ent.set_local(None)
        self.assertEqual(ent.stars_for(70, True, 0), 2)                  # None vuelve a 60/85

    def test_valores_invalidos_se_ignoran_sin_romper(self):
        ent.set_local({"puntuacion": {"estrellas_2": "mucho", "estrellas_3": 150}, "progresion": {"subir_sesiones": 0},
                       "corte": {"acepta": ["laser"]}})
        c = ent.cfg()
        self.assertEqual((c["puntuacion"]["estrellas_2"], c["puntuacion"]["estrellas_3"]), (60, 85))
        self.assertEqual(c["progresion"]["subir_sesiones"], 2)
        self.assertEqual(ent.params("drill_corte", "estudiante")["acepta"], ["mordaza", "energia"])
        ent.set_local({"puntuacion": {"estrellas_2": 90, "estrellas_3": 80}})   # 2★ >= 3★: se descarta el par
        self.assertEqual((ent.cfg()["puntuacion"]["estrellas_2"], ent.cfg()["puntuacion"]["estrellas_3"]), (60, 85))
        ent.set_local("no soy un dict"); ent.set_local(None)

    def test_local_cambia_progresion_y_no_toca_el_json(self):
        ent.set_local({"progresion": {"subir_sesiones": 3, "bloqueo_obligatorio": "off"}})
        self.assertEqual(ent.cfg()["progresion"]["subir_sesiones"], 3); self.assertFalse(ent.mandatory())
        h = [row(AGA, stars=3)] * 2
        self.assertEqual(ent.tier_for(h, "OG", AGA), "estudiante")      # con 3 sesiones seguidas hacen falta 3
        ent.set_local(None)
        self.assertEqual(ent.tier_for(h, "OG", AGA), "residente")

    def test_config_yaml_example_trae_el_bloque_con_los_defectos_del_json(self):
        with open(os.path.join(ROOT, "config.yaml.example"), encoding="utf-8") as f:
            y = yaml.safe_load(f)
        e = y["entrenamiento"]
        ent.set_local(e)
        base = {"estrellas_2": 60, "estrellas_3": 85}
        self.assertEqual({k: ent.cfg()["puntuacion"][k] for k in base}, base)
        self.assertEqual(e["puntuacion"], base)
        self.assertTrue(e["progresion"]["bloqueo_obligatorio"]); self.assertEqual(e["progresion"]["libres"], [])
        self.assertEqual(sorted(e["corte"]["acepta"]), ["energia", "mordaza"])


class Bloqueo(Base):
    def test_alumno_nuevo_solo_tiene_abierto_el_primero(self):
        for d in IDS[1:]:
            ok, why = ent.gate([], "OG", d)
            self.assertFalse(ok, d); self.assertIn("BLOQUEADO", why); self.assertIn("★", why)
        self.assertEqual(ent.gate([], "OG", POS), (True, ""))

    def test_se_abre_al_cumplir_el_criterio_y_en_cadena(self):
        h = [row(POS, stars=1)]
        self.assertFalse(ent.gate(h, "OG", AGA)[0])
        h.append(row(POS, stars=2))
        self.assertTrue(ent.gate(h, "OG", AGA)[0]); self.assertFalse(ent.gate(h, "OG", TRA)[0])   # solo el siguiente
        self.assertFalse(ent.gate(h, "AB", AGA)[0])                                              # cada alumno lo suyo

    def test_sin_bloqueo_obligatorio_solo_recomienda(self):
        ent.set_local({"progresion": {"bloqueo_obligatorio": False}})
        self.assertTrue(ent.gate([], "OG", IDS[-1])[0])

    def test_libre_por_config_yaml(self):
        ent.set_local({"progresion": {"libres": ["Dra. Ruiz"]}})
        self.assertTrue(ent.gate([], "Dra. Ruiz", IDS[-1])[0]); self.assertFalse(ent.gate([], "OG", IDS[-1])[0])

    def test_libre_por_instructor_se_guarda_y_se_revoca(self):
        with tempfile.TemporaryDirectory() as d:
            p = ent.csv_path(d)
            ent.append_csv(row(POS, stars=1), p)
            self.assertFalse(ent.gate(ent.read_csv(p), "OG", AGA)[0])
            ok, msg = ent.set_libre(d, "OG", True)
            self.assertTrue(ok); self.assertIn("LIBRE", msg)
            h = ent.read_csv(p)
            self.assertTrue(ent.is_libre(h, "OG")); self.assertTrue(ent.gate(h, "OG", IDS[-1])[0])
            self.assertEqual(len(ent._rows(h, "OG")), 1)                 # la fila de desbloqueo NO es una sesión
            ok, _ = ent.set_libre(d, "OG", False)
            h = ent.read_csv(p)
            self.assertFalse(ent.is_libre(h, "OG")); self.assertFalse(ent.gate(h, "OG", AGA)[0])
            with open(ent.grants_path(d), encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f, delimiter=";"))
            self.assertEqual([r["accion"] for r in rows], ["libre", "revocar"])

    def test_desbloqueo_antiinyeccion_y_desactivable(self):
        with tempfile.TemporaryDirectory() as d:
            ok, _ = ent.set_libre(d, "=HYPERLINK(\"x\")", True)
            with open(ent.grants_path(d), encoding="utf-8-sig") as f:
                raw = f.read()
            self.assertNotIn(";=", raw); self.assertNotIn("\n=", raw)
            self.assertFalse(ent.set_libre(d, "", True)[0])
            ent.set_local({"progresion": {"instructor_desbloqueo": False}})
            ok, msg = ent.set_libre(d, "OG", True)
            self.assertFalse(ok); self.assertIn("desactivado", msg)

    def test_dificultad_forzada_tiene_tope_salvo_libre(self):
        h = [row(AGA, stars=3)] * 2                                      # ganó residente
        self.assertEqual(ent.cap_tier(h, "OG", AGA, "estudiante"), ("estudiante", ""))
        self.assertEqual(ent.cap_tier(h, "OG", AGA, "residente"), ("residente", ""))
        t, aviso = ent.cap_tier(h, "OG", AGA, "cirujano")
        self.assertEqual(t, "residente"); self.assertIn("BLOQUEADA", aviso)
        self.assertEqual(ent.cap_tier(h, "OG", AGA, None)[0], "residente")
        ent.set_local({"progresion": {"libres": ["OG"]}})
        self.assertEqual(ent.cap_tier(h, "OG", AGA, "cirujano"), ("cirujano", ""))
        ent.set_local({"progresion": {"bloqueo_obligatorio": False}})
        self.assertEqual(ent.cap_tier(h, "AB", AGA, "cirujano"), ("cirujano", ""))

    def test_siguiente_nivel_indica_lo_que_falta(self):
        h = [row(AGA, stars=2)]
        i = ent.next_tier_info(h, "OG", AGA)
        self.assertEqual(i["siguiente"], "residente"); self.assertTrue(i["bloqueado"]); self.assertIn("faltan 1", i["texto"])
        i2 = ent.next_tier_info([row(AGA, stars=3)] * 2, "OG", AGA)
        self.assertEqual(i2["siguiente"], "cirujano"); self.assertIn("0/2", i2["texto"])
        top = [row(AGA, stars=3)] * 2 + [row(AGA, "residente", stars=3)] * 2
        self.assertEqual(ent.tier_for(top, "OG", AGA), "cirujano")
        self.assertIsNone(ent.next_tier_info(top, "OG", AGA)["siguiente"])

    def test_drill_gate_de_app3d_no_abre_camara(self):
        from endotrainer.sim3d import app3d
        with tempfile.TemporaryDirectory() as d:
            cfg = {"sessions_dir": d}
            self.assertEqual(app3d.drill_gate(cfg, "pelvis", "OG"), "")               # procedimientos: nunca
            self.assertEqual(app3d.drill_gate(cfg, POS, "OG"), "")
            self.assertIn("BLOQUEADO", app3d.drill_gate(cfg, AGA, "OG"))
            res = app3d.run_live(cfg, None, True, "baja", "cpu", None, False, AGA, alumno="OG")
            self.assertEqual(res["action"], "bloqueado")
            ent.set_libre(d, "OG", True)
            self.assertEqual(app3d.drill_gate(cfg, AGA, "OG"), "")
            self.assertEqual(app3d.drill_gate({"sessions_dir": d, "entrenamiento": {"progresion": {"bloqueo_obligatorio": False}}}, AGA, "AB"), "")


class CorteAcepta(Base):
    def _vuelta(self, c, d, jaw, caut):
        n = 3 * d.ns
        for k in range(n):
            a = 2 * np.pi * k / n
            c.step({R: tool(d.c + d.R * np.array([np.cos(a), np.sin(a)]), jaw, caut=caut)}, 1)

    def test_por_defecto_valen_mordaza_cerrada_y_energia(self):
        # 1.3.58: por defecto la mordaza corta con tijeretazos (ABRIR -> CERRAR); el barrido cerrado de la 1.3.57 = modo barrido
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        self._vuelta(c, d, C, False)
        self.assertEqual(d.done(), 0)
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        self._vuelta(c, d, O, True)
        self.assertTrue(d.completed())
        ent.set_local({"drills": {"drill_corte": {"comun": {"modo_mordaza": "barrido"}}}})
        for jaw, caut in ((C, False), (O, True)):
            d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
            self._vuelta(c, d, jaw, caut)
            self.assertTrue(d.completed(), (jaw, caut))

    def test_solo_energia(self):
        ent.set_local({"corte": {"acepta": ["energia"]}})
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        self._vuelta(c, d, C, False)
        self.assertEqual(d.done(), 0)
        self._vuelta(c, d, O, True)
        self.assertTrue(d.completed()); self.assertIn("ENERGÍA", d.instruction())

    def test_solo_mordaza(self):
        ent.set_local({"drills": {"drill_corte": {"comun": {"acepta": ["mordaza"], "modo_mordaza": "barrido"}}}})
        d = ent.make_drill("drill_corte", "estudiante", FIELD, Z0); c = Clock(d)
        self._vuelta(c, d, O, True)
        self.assertEqual(d.done(), 0)
        self._vuelta(c, d, C, False)
        self.assertTrue(d.completed()); self.assertNotIn("energía", d.instruction())


def _hist(d):
    p = ent.csv_path(d)
    for r in (row(POS, stars=2), row(POS, stars=3), row(AGA, stars=2, alumno="AB"),
              row(POS, stars=1, alumno="CD", fecha="2026-11-22 09:00")):
        ent.append_csv(r, p)
    return p


class MenuYInstructor(Base):
    def test_tarjetas_bloqueadas_y_arranque_rechazado(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            _hist(d)
            st, groups = menu.run({"sessions_dir": d}, alumno="CD", display=False)
            by = {c["id"]: c for c in groups[0][2]}
            self.assertFalse(by[POS]["locked"]); self.assertTrue(by[AGA]["locked"]); self.assertTrue(by[IDS[-1]]["locked"])
            self.assertIn("BLOQUEADO", by[AGA]["motivo"])
            for key in (ord("s"), ord("S")):
                s2, res = menu.handle_key(key, dict(st), groups)
                self.assertIsNone(res); self.assertIn("BLOQUEADO", s2["msg"])
            st["cursor"] = [c["id"] for _, _, r in groups for c in r].index(AGA)
            s2, res = menu.handle_key(13, dict(st), groups)
            self.assertIsNone(res); self.assertIn("BLOQUEADO", s2["msg"])
            img, hits = menu.render_menu(s2, groups)                                      # el aviso se pinta
            self.assertFalse(np.array_equal(img, menu.render_menu(st, groups)[0]))
            s3, res = menu.handle_key(ord("r"), dict(st), groups)                        # el primero abre
            self.assertEqual(res["procedure"], POS); self.assertNotIn("msg", s3)
            _, res = menu.handle_key(ord("B"), dict(st), groups)                         # procedimientos: nunca bloqueados
            self.assertEqual(res["procedure"], "colecistectomia")
            st2, groups2 = menu.run({"sessions_dir": d}, alumno="OG", display=False)
            _, res = menu.handle_key(ord("s"), dict(st2), groups2)                       # OG tiene 2★ en puntería: abre agarre
            self.assertEqual(res["procedure"], AGA)

    def test_cfg_yaml_en_menu_sin_bloqueo(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            _hist(d)
            st, groups = menu.run({"sessions_dir": d, "entrenamiento": {"progresion": {"bloqueo_obligatorio": False}}},
                                  alumno="CD", display=False)
            self.assertFalse(any(c["locked"] for c in groups[0][2]))
            _, res = menu.handle_key(ord("s"), dict(st), groups)
            self.assertEqual(res["procedure"], AGA)

    def test_instructor_lista_todos_y_alterna_libre_con_L_y_clic(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            _hist(d)
            st, groups = menu.run({"sessions_dir": d}, alumno="CD", display=False)
            st["screen"] = "progress"; menu.handle_key(ord("3"), st, groups)
            img, hits = menu.render_menu(st, groups)
            names = [r["alumno"] for r in st["inst_rows"]]
            self.assertEqual(sorted(names), ["AB", "CD", "OG"])
            row0 = st["inst_rows"][0]
            self.assertIn("abiertos", row0); self.assertEqual(row0["drills_total"], len(IDS)); self.assertFalse(row0["libre"])
            sel = st["inst_rows"][st["inst_sel"]]["alumno"]
            menu.handle_key(ord("l"), st, groups)
            self.assertIn("LIBRE", st["msg"])
            menu.render_menu(st, groups)
            by = {r["alumno"]: r for r in st["inst_rows"]}
            self.assertTrue(by[sel]["libre"]); self.assertEqual(by[sel]["abiertos"], len(IDS))
            self.assertEqual(sum(r["libre"] for r in st["inst_rows"]), 1)
            _, hits = menu.render_menu(st, groups)
            hit = next(h for h in hits if h[4] == "libre" and h[5] == sel)                # clic en el botón revoca
            menu.handle_click(hit[0] + 3, hit[1] + 3, hits, st, groups)
            menu.render_menu(st, groups)
            self.assertFalse({r["alumno"]: r for r in st["inst_rows"]}[sel]["libre"])
            menu.handle_key(ord("l"), st, groups)                                         # otra vez libre y el menú lo respeta
            st["screen"] = "menu"; groups2 = menu.drill_group(st["drill_history"], sel)
            self.assertFalse(any(c["locked"] for c in groups2[2]))
            self.assertTrue(os.path.exists(ent.grants_path(d)))

    def test_instructor_sin_carpeta_no_falla(self):
        from endotrainer.sim3d import menu
        st = {"screen": "progress", "tab": "inst", "inst_rows": [{"alumno": "OG"}], "inst_sel": 0}
        menu.handle_key(ord("L"), st, [])
        self.assertIn("Sin carpeta", st["msg"])

    def test_instructor_muchos_alumnos_se_desplaza_y_cabe(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            p = ent.csv_path(d)
            for i in range(60):
                ent.append_csv(row(POS, stars=2, alumno=f"Alumno{i:02d}", fecha=f"2026-11-{1 + i % 28:02d} 10:00"), p)
            st, groups = menu.run({"sessions_dir": d}, alumno="Alumno00", display=False)
            st["screen"] = "progress"; menu.handle_key(ord("3"), st, groups)
            st["inst_sel"] = 0; img0, h0 = menu.render_menu(st, groups)
            st["inst_sel"] = 59; img1, h1 = menu.render_menu(st, groups)
            self.assertFalse(np.array_equal(img0, img1))
            self.assertTrue(any(h[5] == "Alumno59" for h in h1 if h[4] == "alumno"))
            self.assertFalse(any(h[5] == "Alumno59" for h in h0 if h[4] == "alumno"))
            self.assertTrue(all(h[3] <= 720 for h in h0 + h1))
            self.assertEqual(len(st["inst_rows"]), 60)

    def test_habilidades_muestra_siguiente_nivel_y_candado(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            _hist(d)
            st, groups = menu.run({"sessions_dir": d}, alumno="CD", display=False)
            st["screen"] = "progress"; menu.handle_key(ord("2"), st, groups)
            img, _ = menu.render_menu(st, groups)
            sk = st["skills"]
            by = {e["drill"]: e for e in sk["drills"]}
            self.assertFalse(sk["libre"]); self.assertTrue(sk["bloqueo_obligatorio"])
            self.assertTrue(by[POS]["abierto"]); self.assertFalse(by[AGA]["abierto"])
            self.assertTrue(by[POS]["siguiente_nivel"]["bloqueado"]); self.assertIn("bloqueado", by[POS]["siguiente_nivel"]["texto"])
            self.assertEqual(img.shape, (720, 1280, 3))


class Manuales(unittest.TestCase):
    DOCS = ["README.md", "FEATURES.md", os.path.join("docs", "GUIA_PRIMER_USO.md")]
    AUTH = ("secure_", "secure_web", "endotrainer/secure", "AUTH_PROTOTIPO", "requirements-secure", "test_auth_prototype",
            "auth.test.js", ".secure-prototype")

    def _read(self, rel):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            return f.read()

    def test_capturas_referenciadas_existen_y_son_png_reales(self):
        n = 0
        for rel in self.DOCS:
            base = os.path.dirname(os.path.join(ROOT, rel))
            for m in re.finditer(r"!\[[^\]]*\]\(([^)\s]+)\)", self._read(rel)):
                tgt = m.group(1)
                if tgt.startswith("http"):
                    continue
                path = os.path.normpath(os.path.join(base, tgt))
                self.assertTrue(os.path.isfile(path), f"{rel}: falta {tgt}")
                with open(path, "rb") as f:
                    self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n", tgt)
                n += 1
        self.assertGreaterEqual(n, 12)

    def test_todas_las_capturas_de_docs_manual_se_usan(self):
        d = os.path.join(ROOT, "docs", "manual")
        self.assertTrue(os.path.isdir(d))
        usado = "".join(self._read(r) for r in self.DOCS)
        for f in os.listdir(d):
            if f.endswith(".png"):
                self.assertIn("manual/" + f, usado, f)

    def test_version_y_claves_documentadas(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.78")
        for rel in self.DOCS:
            t = self._read(rel)
            self.assertIn("1.3.47", t, rel)
        g = self._read(os.path.join("docs", "GUIA_PRIMER_USO.md"))
        for k in ("bloqueo_obligatorio", "estrellas_2", "estrellas_3", "acepta", "libres", "instructor_desbloqueo"):
            self.assertIn(k, g)
        for k in ("bloqueo_obligatorio", "estrellas_2", "acepta"):
            self.assertIn(k, self._read("config.yaml.example"))
        r = self._read("README.md")
        self.assertIn("Todos los derechos reservados", r); self.assertIn("All rights reserved", r)

    def test_docs_no_mencionan_el_prototipo_de_auth(self):
        for rel in self.DOCS + ["config.yaml.example"]:
            t = self._read(rel)
            for a in self.AUTH:
                self.assertNotIn(a, t, f"{rel}: {a}")


if __name__ == "__main__":
    unittest.main()
