"""v1.3.78: vesicula.malla_dibujo_fina, render.areolar y peritoneo.lamina_calot ENCENDIDAS por defecto, solo con el
contexto de la colecistectomia (aprobado por Oswaldo el 26 dic 2026, 9:35). Una clave explicita en false apaga cada una.
Sin el contexto nada cambia (golden). Con las tres explicitas en false = 1.3.77 apagada bit a bit."""
import hashlib
import json
import os
import unittest

import numpy as np

os.environ.setdefault("ENDOTRAINER_XH_DISCO", "0")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = 1.0 / 60.0
HART = np.array([0.060, 0.031, 0.026])
OFF3 = {"sim3d_gpu": {"vesicula": {"malla_dibujo_fina": False}}, "render": {"areolar": False},
        "peritoneo": {"lamina_calot": False}}
# Hashes de CPU del procedimiento de /workspace/v177/hash_cpu.py (640x360, preset media, 170 pasos con traccion de
# Hartmann), medidos en 1.3.77 (d9d1a1c). En GPU el golden sin contexto es 37fe6376513b3096 (LOQ, RTX 5060).
CPU_OFF_TEJIDO, CPU_OFF_IMG = "00f075cfbf63fe0c", "9da988302229fa95"
CPU_177_OFF_TEJIDO, CPU_177_OFF_VES, CPU_177_OFF_IMG = "a5eb71863958b963", "b28ae7a390c7e4df", "2403f5b8a514f62f"
CPU_177_P174_IMG = "7b03561533b72040"
CPU_177_P177_IMG = "df207124bede3df5"


def _cfg(lc):
    from endotrainer.sim3d import contexto as CX
    from endotrainer.sim3d.app3d import proc_cfg, overrides_sim3d_gpu
    c = overrides_sim3d_gpu(proc_cfg("colecistectomia"), lc)
    if CX.pedido(lc) and CX.disponible("colecistectomia"):
        c = CX.aplicar(c, "colecistectomia", lc)
    lr = lc.get("render") if isinstance(lc.get("render"), dict) else {}
    if "areolar" in lr:
        c["render"] = {**c["render"], "areolar": lr["areolar"]}
    return c


def _banderas(c):
    from endotrainer.sim3d import areolar as AR, lamina_calot as LC, malla_fina as MF
    return MF.malla_fina_on(c), AR.areolar_on(c), LC.lamina_on(c)


def _hash_cpu(lc):
    """Mismo procedimiento que hash_cpu.py de 1.3.77."""
    from endotrainer.sim3d import app3d
    sim = app3d.Sim3D(640, 360, "media", "cpu", local_cfg=lc, verbose=False, procedure="colecistectomia")
    try:
        T = sim.tissue
        R0, t0 = sim.scope.pose()
        raw = app3d.synthetic_box_frame(sim, R0, t0, 640, 360)
        hi = hashlib.sha256()
        for f in range(170):
            tools = {}
            if f >= 10:
                pos = HART + np.array([0.015, 0.006, 0.004]) * min(1, max(0, (f - 25) / 40))
                tools = {"izquierda": {"pos": pos, "jaw": "ABIERTA" if f < 20 else "CERRADA", "cautery": False}}
            T.step(DT, tools, f / 60)
            img = sim.renderer.render(raw, sim.K, R0, t0, 1.0 + f / 60, [], 0.96)
            if f % 10 == 0 or f == 169:
                hi.update(np.ascontiguousarray(np.asarray(img)).tobytes())
        h = hashlib.sha256(np.ascontiguousarray(T.positions()).tobytes()).hexdigest()[:16]
        hv = (hashlib.sha256(np.ascontiguousarray(np.asarray(T.vesicula.x)).tobytes()).hexdigest()[:16]
              if T.vesicula is not None else None)
        return h, hv, hi.hexdigest()[:16], getattr(T, "lamina", None) is not None
    finally:
        sim.renderer.release()


class Version178(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.78")
        with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["version"], "1.3.78")


class EncendidasPorDefecto(unittest.TestCase):
    def test_tres_on_por_defecto_con_contexto(self):
        for lc in ({}, {"contexto": "on"}, {"contexto": "on", "perfil_174": "on"}):
            self.assertEqual(_banderas(_cfg(lc)), (True, True, True), lc)

    def test_sin_contexto_siguen_apagadas(self):
        for lc in ({"contexto": "off"}, {"contexto": "off", "perfil_177": "on"}):
            self.assertEqual(_banderas(_cfg(lc)), (False, False, False), lc)

    def test_false_explicito_apaga_cada_una(self):
        self.assertEqual(_banderas(_cfg({"contexto": "on", "sim3d_gpu": {"vesicula": {"malla_dibujo_fina": False}}})),
                         (False, True, True))
        self.assertEqual(_banderas(_cfg({"contexto": "on", "render": {"areolar": False}})), (True, False, True))
        self.assertEqual(_banderas(_cfg({"contexto": "on", "peritoneo": {"lamina_calot": False}})), (True, True, False))
        self.assertEqual(_banderas(_cfg({"contexto": "on", **OFF3})), (False, False, False))

    def test_perfil_177_sigue_funcionando_y_es_redundante(self):
        self.assertEqual(_banderas(_cfg({"contexto": "on", "perfil_177": "on"})), (True, True, True))
        self.assertEqual(_banderas(_cfg({"contexto": "on", "perfil_177": "on", **OFF3})), (False, False, False))
        self.assertFalse(bool((_cfg({"contexto": "on"}).get("contexto_cfg") or {}).get("perfil_177_efectivo", False)))

    def test_otros_defectos_sin_cambio(self):
        # perfil_174, contexto_ayuda y sangrado_proc siguen apagados por defecto
        c = _cfg({"contexto": "on"})
        cc = c.get("contexto_cfg") or {}
        self.assertFalse(bool(cc.get("perfil_174_efectivo", False)))
        self.assertFalse(bool(cc.get("ayuda_didactica", False)))
        sp = c.get("sangrado_proc")
        if isinstance(sp, dict):
            self.assertFalse(bool(sp.get("on", False)))
        else:
            self.assertFalse(bool(sp))


class IdentidadBitABit(unittest.TestCase):
    def test_contexto_off_igual_al_golden(self):
        h, hv, hi, lam = _hash_cpu({"contexto": "off"})
        self.assertEqual(h, CPU_OFF_TEJIDO)
        self.assertEqual(hi, CPU_OFF_IMG)
        self.assertFalse(lam)

    def test_todo_explicito_off_igual_a_1_3_77_off(self):
        h, hv, hi, lam = _hash_cpu({"contexto": "on", **OFF3})
        self.assertEqual((h, hv, hi), (CPU_177_OFF_TEJIDO, CPU_177_OFF_VES, CPU_177_OFF_IMG))
        self.assertFalse(lam)
        h, hv, hi, lam = _hash_cpu({"contexto": "on", "perfil_174": "on", **OFF3})
        self.assertEqual(hi, CPU_177_P174_IMG)
        self.assertFalse(lam)

    def test_defecto_igual_a_perfil_177_de_1_3_77(self):
        h, hv, hi, lam = _hash_cpu({"contexto": "on"})
        self.assertEqual((h, hv), (CPU_177_OFF_TEJIDO, CPU_177_OFF_VES))   # la fisica del tejido no cambia
        self.assertEqual(hi, CPU_177_P177_IMG)
        self.assertTrue(lam)


if __name__ == "__main__":
    unittest.main()
