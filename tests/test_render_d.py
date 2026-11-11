"""Opcion D, F0 (render_d.py): tiers de GPU de render, flags, presupuesto, preset_medido.render_d y timers GL
(sin GL real: contexto falso; los tests con OpenGL estan en test_render_d_off.py)."""
import json
import os
import tempfile
import unittest

from endotrainer.sim3d import render_d as D


class Tier(unittest.TestCase):
    CASOS = {
        "llvmpipe (LLVM 19.1.7, 256 bits)": "software",
        "softpipe": "software",
        "Google SwiftShader": "software",
        "Microsoft Basic Render Driver": "software",
        "GDI Generic": "software",
        "": "software",
        "NVIDIA GeForce GTX 1050/PCIe/SSE2": "modesta",
        "NVIDIA GeForce GTX 1050 Ti/PCIe/SSE2": "modesta",
        "NVIDIA GeForce GTX 1060 6GB/PCIe/SSE2": "modesta",
        "NVIDIA GeForce GTX 960M/PCIe/SSE2": "modesta",
        "NVIDIA GeForce MX450/PCIe/SSE2": "modesta",
        "NVIDIA GeForce GT 1030/PCIe/SSE2": "modesta",
        "Radeon RX 580 Series": "modesta",
        "AMD Radeon(TM) Vega 8 Graphics": "integrada",
        "AMD Radeon(TM) Graphics": "integrada",
        "Radeon Vega 8 Graphics": "integrada",
        "Intel(R) UHD Graphics 620": "integrada",
        "Mesa Intel(R) UHD Graphics 620 (KBL GT2)": "integrada",     # GT2 no es una NVIDIA GT
        "Intel(R) Iris(R) Xe Graphics": "integrada",
        "Apple M1": "integrada",
        "NVIDIA GeForce RTX 3050 Laptop GPU/PCIe/SSE2": "normal",
        "NVIDIA GeForce RTX 3070/PCIe/SSE2": "normal",
        "NVIDIA GeForce GTX 1070/PCIe/SSE2": "normal",
        # F0-c: RTX 50xx (portatil y sobremesa) -> normal (el tier mas alto del esquema; 'RTX' no casa con \bGT\s*\d)
        "NVIDIA GeForce RTX 5060 Laptop GPU/PCIe/SSE2": "normal",
        "NVIDIA GeForce RTX 5060 Laptop GPU": "normal",
        "NVIDIA GeForce RTX 5050 Laptop GPU/PCIe/SSE2": "normal",
        "NVIDIA GeForce RTX 5070 Laptop GPU/PCIe/SSE2": "normal",
        "NVIDIA GeForce RTX 5060/PCIe/SSE2": "normal",
        "NVIDIA GeForce RTX 5060 Ti/PCIe/SSE2": "normal",
        "NVIDIA GeForce RTX 5070/PCIe/SSE2": "normal",
        "NVIDIA GeForce RTX 5090/PCIe/SSE2": "normal",
        "NVIDIA GeForce RTX 4060 Laptop GPU/PCIe/SSE2": "normal",
        "NVIDIA GeForce MX550/PCIe/SSE2": "modesta",
        # iGPU de portatiles Optimus/hibridos
        "AMD Radeon 780M Graphics": "integrada",
        "AMD Radeon(TM) 780M": "integrada",
        "AMD Radeon(TM) 680M": "integrada",
        "AMD Radeon 890M Graphics": "integrada",
        "AMD Radeon 760M (radeonsi, gfx1103_r1, LLVM 19.1.7, DRM 3.59)": "integrada",
        "AMD Radeon Graphics (radeonsi, renoir, LLVM 15.0.7, DRM 3.49)": "integrada",
        "Intel(R) Arc(TM) Graphics": "integrada",               # Meteor Lake iGPU
        "Intel(R) Arc(TM) 140V GPU (16GB)": "integrada",        # Lunar Lake iGPU
        "Intel(R) UHD Graphics": "integrada",
        "Intel(R) Iris(R) Xe Graphics (0x9A49)": "integrada",
        # dedicadas que NO son integradas
        "Intel(R) Arc(TM) A770 Graphics": "normal",
        "Intel(R) Arc(TM) A370M Graphics": "normal",
        "Mesa Intel(R) Arc(tm) A750 Graphics (DG2)": "normal",
        "Intel(R) Arc(TM) B580 Graphics": "normal",
        "AMD Radeon RX 7600M XT": "normal",
        "AMD Radeon RX 6600": "normal",
    }

    def test_cadenas_reales(self):
        for s, t in self.CASOS.items():
            self.assertEqual(D.render_tier(s), t, s)

    def test_reutiliza_patrones_de_app3d(self):
        self.assertFalse(hasattr(D, "MODEST_GPU_PATTERNS"))       # sin duplicar la lista de 1.3.26

    def test_nvidia_por_vendor(self):
        self.assertEqual(D.render_tier("GeForce GTX 1050/PCIe/SSE2", "NVIDIA Corporation"), "modesta")
        self.assertTrue(D.gl_is_nvidia("GeForce GTX 1050", ""))
        self.assertFalse(D.gl_is_nvidia("AMD Radeon(TM) Vega 8 Graphics", "ATI Technologies Inc."))
        self.assertEqual(D.render_tier(None), "software")


class Flags(unittest.TestCase):
    def test_defaults_todo_off(self):
        f, av = D.render_d_cfg({})
        self.assertEqual(av, [])
        self.assertEqual(f["modo"], "por_efecto"); self.assertFalse(f["gl_timers"])
        for e in D.EFFECTS:
            self.assertEqual(f[e], "off")
        self.assertFalse(D.any_on(f))
        act, _ = D.resolve_effects(f, "modesta", "media")
        self.assertFalse(any(act.values()))

    def test_valores_y_bool(self):
        f, av = D.render_d_cfg({"render_d": {"sangre": True, "detalle": "ON", "ao": False, "ssao": "auto", "gl_timers": "on"}})
        self.assertEqual((f["sangrado"], f["detalle"], f["ao"], f["ssao"]), ("on", "on", "off", "auto"))
        self.assertTrue(f["gl_timers"]); self.assertEqual(av, []); self.assertTrue(D.any_on(f))

    def test_invalidos_off_con_aviso(self):
        f, av = D.render_d_cfg({"render_d": {"sangre": "quizas", "modo": "turbo", "nada": 1}})
        self.assertEqual(f["sangrado"], "off"); self.assertEqual(f["modo"], "off")
        self.assertEqual(len(av), 3)

    def test_cli(self):
        f, _ = D.render_d_cfg({"render_d": {"modo": "on"}}, {"modo": "off", "gl_timers": True})
        self.assertEqual(f["modo"], "off"); self.assertTrue(f["gl_timers"])
        f, av = D.render_d_cfg({}, {"modo": "xx"})
        self.assertEqual(f["modo"], "off"); self.assertTrue(av)
        f, _ = D.render_d_cfg({}, {"modo": None, "gl_timers": False})
        self.assertFalse(D.any_on(f))

    def test_off_gana(self):
        f, _ = D.render_d_cfg({"render_d": {"modo": "off", "sangre": "on", "instr_cache": "on"}})
        self.assertFalse(D.any_on(f))
        act, why = D.resolve_effects(f, "normal", "ultra")
        self.assertFalse(any(act.values()))

    def test_solo_timers_no_activa_efectos(self):
        f, _ = D.render_d_cfg({"render_d": {"gl_timers": True}})
        self.assertTrue(D.any_on(f))
        act, _ = D.resolve_effects(f, "modesta", "media")
        self.assertFalse(any(act.values()))

    def test_reservados_sin_efecto(self):
        f, _ = D.render_d_cfg({"render_d": {"modo": "on", **{e: "on" for e in D.RESERVED}}})
        act, _ = D.resolve_effects(f, "normal", "ultra")
        for e in D.RESERVED:
            self.assertNotIn(e, act)

    def test_flags_hash_estable(self):
        a, _ = D.render_d_cfg({"render_d": {"sangre": "on"}}); b, _ = D.render_d_cfg({"render_d": {"sangre": "on"}})
        c, _ = D.render_d_cfg({})
        self.assertEqual(D.flags_hash(a), D.flags_hash(b)); self.assertNotEqual(D.flags_hash(a), D.flags_hash(c))


class Presupuesto(unittest.TestCase):
    def test_tabla(self):
        self.assertEqual(D.budget_ms("media", "modesta"), 1.0)
        self.assertEqual(D.budget_ms("baja", "modesta"), 0.5)
        self.assertEqual(D.budget_ms("alta", "normal"), 1.8)
        self.assertEqual(D.budget_ms("ultra", "normal"), 2.4)
        self.assertEqual(D.budget_ms("ultra", "integrada"), 0.6)
        self.assertEqual(D.budget_ms("test", "modesta"), 0.5)        # presets desconocidos -> baja
        t = D.budget_table(); self.assertIn("ESTIMADO", t["nota"])

    def test_suma_media_dentro(self):
        # efectos de media en la 1050 (§4): sangre + detalle + ao + sombra <= 1,0 ms
        s = sum(D.effect_budget_ms(e, "media", "modesta") for e in ("sangrado", "detalle", "ao", "ssao", "sombra_mapa"))
        self.assertLessEqual(s, D.budget_ms("media", "modesta") + 1e-9)


class Medido(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.p = os.path.join(self.d, "preset_medido.json")

    def test_anade_sin_tocar_lo_demas(self):
        base = {"clave": "cuda|GTX 1050", "preset": "media", "medidas_ms": {"media": 30.1}, "objetivo_fps": 30, "fecha": "x"}
        json.dump(base, open(self.p, "w"))
        info = {"GL_RENDERER": "NVIDIA GeForce GTX 1050/PCIe/SSE2", "GL_VERSION": "3.3.0 NVIDIA 546"}
        sec = D.medido_section(info, "modesta", "media", {"instr_cache": {"ms": -1.1, "ok": True}})
        D.write_medido(self.p, sec)
        d = json.load(open(self.p))
        for k, v in base.items():
            self.assertEqual(d[k], v)
        self.assertEqual(d["render_d"]["clave_gl"], D.clave_gl(info)); self.assertEqual(d["render_d"]["presupuesto_ms"], 1.0)
        self.assertEqual(D.read_medido(self.p, D.clave_gl(info))["tier"], "modesta")
        self.assertIsNone(D.read_medido(self.p, "otra GPU|otro driver"))      # GPU/driver cambiados: se ignora

    def test_cache_antiguo_y_preset(self):
        json.dump({"clave": "cpu|sin-nvidia", "preset": "baja", "medidas_ms": {}, "objetivo_fps": 30}, open(self.p, "w"))
        self.assertIsNone(D.read_medido(self.p, "x|y"))
        self.assertIsNone(D.read_medido(os.path.join(self.d, "no_existe.json"), "x|y"))
        from endotrainer.sim3d import app3d
        orig = app3d._cache_key
        try:
            app3d._cache_key = lambda a: "cpu|sin-nvidia"
            D.write_medido(self.p, D.medido_section({}, "software", "baja", {}))
            self.assertEqual(app3d.cached_preset("cpu", self.p), "baja")       # cached_preset sigue valiendo
        finally:
            app3d._cache_key = orig

    def test_json_roto(self):
        open(self.p, "w").write("{no json")
        D.write_medido(self.p, D.medido_section({}, "software", "baja", {}))
        self.assertIn("render_d", json.load(open(self.p)))


class FakeQuery:
    def __init__(self, ns=1_500_000):
        self.ns = ns; self.entered = 0

    def __enter__(self):
        self.entered += 1; return self

    def __exit__(self, *a):
        return False

    @property
    def elapsed(self):
        return self.ns


class FakeCtx:
    def __init__(self, fail=False):
        self.fail = fail; self.n = 0

    def query(self, time=False, **k):
        if self.fail:
            raise RuntimeError("GL_TIME_ELAPSED no soportado")
        self.n += 1; return FakeQuery()


class Timers(unittest.TestCase):
    def test_off_cero_queries(self):
        c = FakeCtx(); t = D.GLTimers(c, enabled=False)
        self.assertEqual(c.n, 0)
        with t.pase("tejido"), t.cpu("cpu_normales"):
            pass
        self.assertEqual(t.collect(), {})

    def test_on(self):
        c = FakeCtx(); t = D.GLTimers(c, enabled=True)
        self.assertEqual(c.n, len(D.PASES))           # todas reservadas en __init__ (nada por frame)
        for _ in range(3):
            with t.pase("tejido"):
                pass
            with t.cpu("cpu_normales"):
                pass
            with t.pase("no_existe"):
                pass
            r = t.collect()
        self.assertEqual(c.n, len(D.PASES))
        self.assertAlmostEqual(r["gl_tejido"], 1.5)
        self.assertIn("cpu_normales", r); self.assertNotIn("gl_bg", r)     # solo pasadas usadas en el frame
        self.assertEqual(t.frames, 3); self.assertAlmostEqual(t.gpu_sum_ms(), 1.5)
        lines, ok = D.panel_lines(t, "media", "modesta", "GTX 1050", D.render_d_cfg({})[0])
        self.assertTrue(any("gl_tejido" in l for l in lines)); self.assertTrue(ok)

    def test_no_soportado(self):
        t = D.GLTimers(FakeCtx(fail=True), enabled=True)
        self.assertFalse(t.enabled); self.assertIn("no disponibles", t.aviso)
        with t.pase("tejido"):
            pass
        self.assertEqual(t.collect(), {})
        lines, ok = D.panel_lines(t, "media", "modesta", "x", D.render_d_cfg({})[0])
        self.assertIsNone(ok); self.assertIn("--gl-timers", lines[1])

    def test_valor_invalido_descartado(self):
        c = FakeCtx(); t = D.GLTimers(c, enabled=True)
        t.q["bg"].ns = D.INVALID_NS                       # llvmpipe: 0xFFFFFFFF en la primera query
        with t.pase("bg"):
            pass
        self.assertNotIn("gl_bg", t.collect()); self.assertEqual(t.descartadas, 1)

    def test_lectura_que_falla(self):
        class Bad(FakeQuery):
            @property
            def elapsed(self):
                raise RuntimeError("perdido")
        c = FakeCtx(); t = D.GLTimers(c, enabled=True); t.q["post"] = Bad()
        with t.pase("post"):
            pass
        t.collect()
        self.assertFalse(t.enabled); self.assertIn("fallida", t.aviso)

    def test_csv(self):
        d = tempfile.mkdtemp(); p = os.path.join(d, "informes", "render_pasadas_x.csv")
        c = D.PassCSV(p); c.row({"frame": 1, "gl_tejido": 1.23456, "tier": "modesta"}); c.close()
        lines = open(p, encoding="utf-8").read().splitlines()
        self.assertEqual(lines[0].split(",")[:6], ["frame", "t", "preset", "gl_renderer", "tier", "flags_hash"])
        self.assertIn("1.2346", lines[1])


class PerfBenchPerfiles(unittest.TestCase):
    def test_perfiles(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
        import perf_bench as pb
        self.assertEqual(pb.perfil_render_d("off"), {"modo": "off"})
        self.assertEqual(pb.perfil_render_d("solo:sangre", True), {"modo": "por_efecto", "sangre": "on", "gl_timers": True})
        with self.assertRaises(ValueError):
            pb.perfil_render_d("raro")
        res = [{"modo": "una_mano", "preset": "media", "fps_total_medio": 30.0, "fps_total_p1": 20.0, "render_d": {"perfil": "off"}},
               {"modo": "una_mano", "preset": "media", "fps_total_medio": 29.5, "fps_total_p1": 19.5, "render_d": {"perfil": "auto"}},
               {"modo": "una_mano", "preset": "media", "fps_total_medio": 30.0, "fps_total_p1": 20.0, "render_d": {"perfil": "off"}},
               {"modo": "una_mano", "preset": "media", "fps_total_medio": 28.0, "fps_total_p1": 18.0, "render_d": {"perfil": "auto"}}]
        d = pb.ab_deltas(res, ["off", "auto"])[0]
        self.assertEqual(d["pares"], 2); self.assertAlmostEqual(d["ratio_medio"], 0.958, places=3)
        self.assertFalse(d["sin_regresion"])
        txt = pb.texto({"so": "x", "python": "3", "cpu": "c", "nucleos_logicos": 4, "ram_gb": 8, "gpu": "g"}, res, [], 40, [d])
        self.assertIn("A/B OPCION D", txt); self.assertIn("REGRESION", txt)



class Optimus(unittest.TestCase):
    NV = "NVIDIA GeForce RTX 5060 Laptop GPU, 576.02, 8151 MiB"

    def test_igpu_con_nvidia_avisa(self):
        for r in ("AMD Radeon 780M Graphics", "AMD Radeon(TM) Vega 8 Graphics", "Intel(R) UHD Graphics 620",
                  "Intel(R) Iris(R) Xe Graphics", "Intel(R) Arc(TM) Graphics"):
            a = D.optimus_aviso(r, "", self.NV)
            self.assertIsNotNone(a, r)
            self.assertIn("integrada", a); self.assertIn("RTX 5060 Laptop GPU", a); self.assertIn(r, a)
            self.assertIn("Graficos", a); self.assertIn("Panel de control NVIDIA", a)

    def test_sin_aviso(self):
        self.assertIsNone(D.optimus_aviso("NVIDIA GeForce RTX 5060 Laptop GPU/PCIe/SSE2", "NVIDIA Corporation", self.NV))
        self.assertIsNone(D.optimus_aviso("GeForce GTX 1050/PCIe/SSE2", "NVIDIA Corporation", "NVIDIA GeForce GTX 1050, 1, 2"))
        self.assertIsNone(D.optimus_aviso("AMD Radeon 780M Graphics", "", None))        # sin nvidia-smi: nada
        self.assertIsNone(D.optimus_aviso("Intel(R) UHD Graphics", "", ""))

    def test_software_con_nvidia(self):
        a = D.optimus_aviso("Microsoft Basic Render Driver", "Microsoft Corporation", self.NV)
        self.assertIn("SOFTWARE", a)

    def test_en_panel_g(self):
        t = D.GLTimers(None, enabled=False)
        av = D.optimus_aviso("AMD Radeon 780M Graphics", "", self.NV)
        lines, ok = D.panel_lines(t, "media", "integrada", "AMD Radeon 780M Graphics", D.render_d_cfg({})[0], av)
        txt = " ".join(lines)
        self.assertTrue(lines[1].startswith("AVISO:")); self.assertIn("python.exe", txt)
        self.assertTrue(all(len(l) <= 80 for l in lines[1:-1]))
        sin, _ = D.panel_lines(t, "media", "normal", "x", D.render_d_cfg({})[0])
        self.assertFalse(any("AVISO" in l for l in sin))


if __name__ == "__main__":
    unittest.main()
