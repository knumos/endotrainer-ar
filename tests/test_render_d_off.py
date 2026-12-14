"""Opcion D, F0: con todo OFF el render es el de v1.3.29 byte a byte (shaders, imagen, informe, cero queries GL).
Timers ON no cambian la imagen. Golden de v1.3.29 solo en el llvmpipe/Mesa exacto del box (si no, se omite)."""
import hashlib
import importlib.util
import unittest

import numpy as np

from endotrainer.sim3d import render_d as D, render_gl, sombra

HAVE = bool(importlib.util.find_spec("taichi")) and bool(importlib.util.find_spec("moderngl"))
H = lambda s: hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()

# sha256 de los shaders de v1.3.29 (a858f69)
V1329 = {"FS_MESH": "f363086f6a5555655caaafd5494b639fb80b24cf4763697c836a67dc0b2b0e51",
         "FS_POST": "6a3b412feba8d582bcb839cfce025631194673e353c07385fcaa037399320805",
         "FS_PTS": "d2e4b8f78e01d5a432691719c42dc7728383c7bc11687cf120d5d2d3da84c00c",
         "VS_MESH": "1070dc67aa8b0bde24f5e9bcdf40ff141f31efdd861ad2338f011de579c08617",
         "FS_BG": "ad043d87706daac6d9148556b09f6158e19e457d9e1bfcab50c2e281b38be6a6",
         "VS_BG": "2f07eba09a28126d73252da058d3bd73984c49e7f727af680e730fa34b82f22f",
         "VS_PTS": "0ecc1c1409fb771e17700f87bda02c3b343c0d1462397a38e9ebc653dc7bc777",
         "VS_POST": "f6d2e432c51143be18213f493fd743e816c018e52902cfafd01b2b536286c3f3"}
FS_MESH_SOMBRA_1329 = "634b93b650f01da9e6afb24ad46e13876437c80d200b46b20343bd71c010d849"
# imagen de v1.3.29 (escena fija de _scene, 320x180, preset test) en el llvmpipe del box
# 1.3.45: colecistectomia actualizada A PROPOSITO (aprobado por Oswaldo): el duodeno critico del nucleo se recorta a
# x 0,032-0,059 (r 6 mm) por la revision anatomica de Anat. Con el duodeno de 1.3.44 la imagen da exactamente el hash
# anterior (eb528815...), asi que el cambio se debe solo a ese recorte. Pelvis sin cambios.
# 1.3.45 (2.a vez, bug de orientacion de la LOQ): la colecistectomia usa ahora la optica virtual umbilical (trocar caudal,
# higado arriba) coherente con hoja_giro_deg 180, asi que la escena del golden se ve desde el otro lado (aeca1ed1 -> 49811708).
# 1.3.45 (revision de orientacion de Anat, aprobada por Oswaldo): la pelvis pasa a hoja_giro_deg 90 con su optica virtual
# propia (la global girada 90 grados alrededor del centro del campo), asi que la escena se ve girada (f9310e05 -> 46ae805d).
# Con la optica global de 1.3.44 la imagen da exactamente el hash anterior: el cambio se debe solo a la optica.
GOLDEN_GL = ("llvmpipe (LLVM 19.1.7, 256 bits)", "Mesa 25.0.7")
# 1.3.56: goldens regenerados SIN pinza virtual (eliminada); antes pelvis 46ae805d..., colecistectomia 49811708...
GOLDEN_1329 = {"pelvis": "2e397cfb07f36584b58f8636d5cf5142d5f80256c4fe91489592d2a9b9d633c7",
               "colecistectomia": "d866930041e98e6454f040a33d2376870a15c249af5fdea46695f2d5a0cd24a6"}

# anclas de inyeccion de FS_MESH (diseno D §2.3): si alguien edita FS_MESH, falla aqui y no en silencio
ANCLAS = ["if (dot(n, V) < 0.0) n = -n;", "base = mix(base, vec3(0.42, 0.02, 0.03), clamp(vb, 0.0, 1.0));",
          "float att = power * 0.012 / d2; att = min(att, 3.0);", "base * 0.04;", "o = vec4(c, alpha);", "void main(){"]


class Shaders(unittest.TestCase):
    def test_constantes_iguales_a_v1329(self):
        for k, v in V1329.items():
            self.assertEqual(H(getattr(render_gl, k)), v, k)
        self.assertEqual(H(sombra.inject(render_gl.FS_MESH)), FS_MESH_SOMBRA_1329)

    def test_anclas(self):
        for a in ANCLAS:
            self.assertEqual(render_gl.FS_MESH.count(a), 1, a)


PHYS_OFF = {"amort": {"on": False}, "retorno": {"on": False}, "soporte": {"on": False}}


def _golden_cfg(lc):
    """1.3.64: el golden de v1.3.29 es con el contexto apagado y la fisica F1 (amort/retorno/soporte) apagada."""
    lc = {"contexto": "off", **(lc or {})}
    lc["sim3d_gpu"] = {**PHYS_OFF, **(lc.get("sim3d_gpu") or {})}
    return lc


def _scene(lc=None, proc="pelvis", frames=3):
    from endotrainer.sim3d import app3d
    lc = _golden_cfg(lc)       # 1.3.64: contexto, amort, retorno y soporte ON por defecto; el golden es con todo apagado
    sim = app3d.Sim3D(320, 180, "test", "cpu", local_cfg=lc, verbose=False, procedure=proc)
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
    W, Hh = sim.tissue.cfg["field_m"]
    tools = [{"pos": np.array([W * 0.4, Hh * 0.5, 0.02]), "axis": np.array([-0.3, -0.5, 0.8]), "len": 0.2, "jaw": "ABIERTA", "cautery": False},
             {"pos": np.array([W * 0.6, Hh * 0.45, 0.015]), "axis": np.array([0.3, -0.5, 0.8]), "len": 0.2, "jaw": "CERRADA", "cautery": True}]
    out = [sim.renderer.render(raw, sim.K, R0, t0, 1.0 + i / 60, tools, 0.96) for i in range(frames)]
    return sim, out


def _live(lc=None, n=12):
    """Frames completos (fisica + render) con guion fijo; devuelve hashes del render y el informe."""
    from endotrainer.sim3d import app3d
    lc = _golden_cfg(lc)       # 1.3.64: contexto, amort, retorno y soporte ON por defecto
    sim = app3d.Sim3D(320, 180, "test", "cpu", local_cfg=lc, verbose=False)
    hs = []; orig = sim.renderer.render
    def spy(*a, **k):
        img = orig(*a, **k); hs.append(H(img.tobytes())); return img
    sim.renderer.render = spy
    R0, t0 = sim.scope.pose(); raw = app3d.synthetic_box_frame(sim, R0, t0, 320, 180)
    for i in range(n):
        sim.frame(raw.copy(), 100.0 + i / 60, {"derecha": (170 + i, 95), "izquierda": (120, 80 + i)},
                  {"derecha": app3d.OPEN if i % 6 < 3 else app3d.CLOSED, "izquierda": app3d.CLOSED},
                  {"derecha": False, "izquierda": i > 4})
    return sim, hs


@unittest.skipUnless(HAVE, "taichi/moderngl no instalados")
class RenderOff(unittest.TestCase):
    def test_programa_usa_shader_v1329(self):
        sim, _ = _scene(frames=1)
        r = sim.renderer
        self.assertEqual(H(r._fs_mesh_src), FS_MESH_SOMBRA_1329 if r._sombra_on else V1329["FS_MESH"])
        self.assertFalse(r.rd_on); self.assertFalse(r.timers.enabled); self.assertEqual(r.timers.q, {})
        r.release()

    def test_sin_config_igual_a_todo_off(self):
        a, ia = _scene(None); b, ib = _scene({"sim3d_gpu": {"render_d": {"modo": "off", "gl_timers": False, "instr_cache": "off",
                                                                          "sangre": "off", "sombra_mapa": "off"}}})
        for x, y in zip(ia, ib):
            self.assertEqual(x.tobytes(), y.tobytes())
        a.renderer.release(); b.renderer.release()

    def test_golden_v1329(self):
        for proc, gold in GOLDEN_1329.items():
            sim, imgs = _scene({"render": {"shader_realista": False}}, proc)     # 1.3.54: golden = shaders de 1.3.29
            info = sim.renderer.ctx.info
            if info.get("GL_RENDERER") != GOLDEN_GL[0] or GOLDEN_GL[1] not in info.get("GL_VERSION", ""):
                sim.renderer.release(); self.skipTest(f"golden solo en {GOLDEN_GL}: aqui {info.get('GL_RENDERER')}")
            for im in imgs:
                self.assertEqual(H(im.tobytes()), gold, proc)
            sim.renderer.release()

    def test_cero_queries_e_informe_sin_render_d(self):
        import moderngl
        calls = []; orig = moderngl.Context.query
        def spy(self, *a, **k):
            calls.append(k); return orig(self, *a, **k)
        moderngl.Context.query = spy
        try:
            sim, _ = _live(None, 6)
        finally:
            moderngl.Context.query = orig
        self.assertEqual(calls, [])
        rep = sim.report()
        self.assertNotIn("render_d", rep)
        self.assertFalse(any(k.startswith(("gl_", "cpu_")) for k in rep["tracking"]["tiempos_ms"]))
        sim.renderer.release()

    def test_timers_on_misma_imagen_y_claves(self):
        a, ha = _live(None); b, hb = _live({"sim3d_gpu": {"render_d": {"gl_timers": True}}})
        self.assertEqual(ha, hb)                  # las queries no cambian ni un pixel
        np.testing.assert_array_equal(a.tissue.positions(), b.tissue.positions())     # ni la fisica
        rep = b.report()
        self.assertIn("render_d", rep); rd = rep["render_d"]
        self.assertEqual(rd["tier"], sombra_tier(b.renderer.info))
        self.assertTrue(rd["timers_gl"]); self.assertFalse(any(rd["efectos_activos"].values()))
        t = rep["tracking"]["tiempos_ms"]
        for k in ("gl_bg", "gl_estaticas", "gl_tejido", "gl_instrumentos", "gl_post", "cpu_normales", "cpu_readback", "cpu_sync_fisica"):
            self.assertIn(k, t)
        gl_sum = sum(v["medio"] for k, v in t.items() if k.startswith("gl_"))
        self.assertGreater(gl_sum, 0.0)
        self.assertEqual(len(b.renderer.timers.q), len(D.PASES))   # reservadas una vez, no por frame (F1: + gotas)
        out = np.zeros((180, 320, 3), np.uint8); b.show_gl = True; b.gl_panel(out)
        self.assertGreater(int(out.sum()), 0)
        a.renderer.release(); b.renderer.release()


@unittest.skipUnless(HAVE, "taichi/moderngl no instalados")
class MedidaPresetRenderD(unittest.TestCase):
    def test_escribe_seccion_sin_tocar_preset(self):
        import json, os, tempfile
        from endotrainer.sim3d import app3d, render_d as D
        p = os.path.join(tempfile.mkdtemp(), "preset_medido.json")
        json.dump({"clave": "cpu|sin-nvidia", "preset": "baja", "medidas_ms": {"baja": 20.0}, "objetivo_fps": 30}, open(p, "w"))
        llamadas = []
        def fake(preset, active, frames, procedure, tools, local_cfg):
            llamadas.append(local_cfg["sim3d_gpu"]["render_d"]); return {"render_ms": 10.0 if local_cfg["sim3d_gpu"]["render_d"]["modo"] == "off" else 9.0}
        orig = D.IMPLEMENTED
        try:
            D.IMPLEMENTED = ("instr_cache",)
            sec = app3d.measure_render_d("cpu", "media", path=p, log=lambda *a: None, bench_fn=fake)
        finally:
            D.IMPLEMENTED = orig
        d = json.load(open(p))
        self.assertEqual((d["clave"], d["preset"], d["medidas_ms"]), ("cpu|sin-nvidia", "baja", {"baja": 20.0}))
        self.assertEqual(d["render_d"], sec); self.assertEqual(sec["efectos"]["instr_cache"]["ms"], -1.0)
        self.assertTrue(sec["efectos"]["instr_cache"]["ok"])
        self.assertEqual([c["modo"] for c in llamadas], ["off", "por_efecto"] * 2)       # intercalados


def sombra_tier(info):
    from endotrainer.sim3d.render_d import render_tier
    return render_tier(info)


if __name__ == "__main__":
    unittest.main()
