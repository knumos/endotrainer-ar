"""UI: el menú de procedimientos/calentamiento y «Mi progreso» no deben solapar ni recortar elementos con la lista
completa (11 drills + 19 procedimientos)."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class MenuLayout(unittest.TestCase):
    def _state(self, d):
        from endotrainer.sim3d import menu
        return menu.run({"sessions_dir": d}, alumno="OG", display=False)

    def test_menu_completo_sin_solapes_y_dentro_de_pantalla(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            for size in ((1280, 720), (1366, 768), (1920, 1080)):
                st, groups = self._state(d)
                flat = [c for _, _, r in groups for c in r]
                self.assertEqual(len(flat), 32)   # 1.3.59: + drills 7 y 8
                img, hits = menu.render_menu(st, groups, size=size)
                w, h = size
                cards = [b for b in menu.LAYOUT["boxes"] if b[4] == "card"]
                self.assertEqual(len(cards), 32, size)
                self.assertEqual(sorted(x[5] for x in hits if x[4] == "card"), list(range(32)))
                boxes = menu.LAYOUT["boxes"]
                for b in boxes:
                    self.assertTrue(0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h, (size, b))
                    self.assertGreaterEqual(b[1], 76, (size, b))          # no invade la cabecera
                for i in range(len(boxes)):
                    for j in range(i + 1, len(boxes)):
                        self.assertFalse(_overlap(boxes[i], boxes[j]), (size, boxes[i], boxes[j]))

    def test_titulos_completos_sin_puntos_suspensivos(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            st, groups = self._state(d)
            fonts = menu._font()
            menu.render_menu(st, groups, size=(1280, 720))
            info = menu.LAYOUT["info"]
            size = info["size"]
            hits = [x for x in menu.render_menu(st, groups, size=(1280, 720))[1] if x[4] == "card"]
            flat = [c for _, _, r in groups for c in r]
            for x in hits:
                c = flat[x[5]]
                cw = x[2] - x[0]
                lines, cut = menu._wrap(f"{c['key']}  {c['title']}", cw - 26, size, fonts, 2)
                self.assertFalse(cut, c["title"])
                self.assertEqual(" ".join(lines).split(), f"{c['key']}  {c['title']}".split())

    def test_aviso_no_tapa_tarjetas(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            st, groups = self._state(d)
            st["msg"] = "Drill bloqueado"
            menu.render_menu(st, groups, size=(1280, 720))
            self.assertLessEqual(max(b[3] for b in menu.LAYOUT["boxes"]), 720 - 52)

    def test_flechas_siguen_la_geometria(self):
        from endotrainer.sim3d import menu
        with tempfile.TemporaryDirectory() as d:
            st, groups = self._state(d)
            flat = [c for _, _, r in groups for c in r]
            menu.render_menu(st, groups)
            st["cursor"] = 0
            menu.handle_key(2621440, st, groups)           # abajo
            self.assertEqual(flat[st["cursor"]]["key"], flat[1]["key"])
            menu.render_menu(st, groups)
            menu.handle_key(2621440 - 2621440 + 2555904, st, groups)   # derecha: pasa a la columna de procedimientos
            self.assertGreaterEqual(st["cursor"], 11)

    def test_progreso_habilidades_e_instructor_dentro(self):
        from endotrainer.sim3d import menu, entrenamiento as ent
        with tempfile.TemporaryDirectory() as d:
            ids = ent.drill_ids()
            rows = [{"alumno": f"Alumno {i}", "rango": "residente", "estrellas": 12, "drills": {x: 70 for x in ids},
                     "tiers": {x: "residente" for x in ids}, "proc_media": 80.0, "n_drills": 5, "n_proc": 3,
                     "ultima": "2026-12-13", "abiertos": 8, "drills_total": len(ids), "libre": False} for i in range(4)]
            for tab in ("hab", "inst"):
                st, groups = self._state(d)
                st["screen"] = "progress"; st["tab"] = tab
                if tab == "inst":
                    st["inst_rows"] = rows
                img, hits = menu.render_menu(st, groups, size=(1280, 720))
                for x in hits:
                    self.assertTrue(0 <= x[0] < x[2] <= 1280 and 0 <= x[1] < x[3] <= 720, (tab, x))
                if tab == "inst":
                    self.assertEqual(sum(1 for x in hits if x[4] == "libre"), 4)


if __name__ == "__main__":
    unittest.main()
