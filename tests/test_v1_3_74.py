"""v1.3.74: revisiones de Sec, Anat y Phys sobre v1.3.72/73.

- Cambios aprobados por Oswaldo que van por defecto con el contexto: halo de proximidad solo con contexto_ayuda, y zonas
  keep_fat del cistico (Anat P0-1). Contexto apagado = golden sin cambios.
- perfil_174 (opt-in, apagado): escena/datos de Anat y arreglos de Phys que la apoyan.
- Banderas de Phys apagadas por defecto.
"""
import hashlib
import json
import os
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = 1.0 / 60.0


def _cfg(lc, proc="colecistectomia"):
    from endotrainer.sim3d import contexto as CX
    from endotrainer.sim3d.app3d import proc_cfg, overrides_sim3d_gpu
    c = overrides_sim3d_gpu(proc_cfg(proc), lc)
    if CX.pedido(lc) and CX.disponible(proc):
        c = CX.aplicar(c, proc, lc)
    return c


class Version174(unittest.TestCase):
    def test_version(self):
        import endotrainer
        self.assertEqual(endotrainer.__version__, "1.3.74")
        with open(os.path.join(ROOT, "shared", "endotrainer_data.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["version"], "1.3.74")


class HaloAyuda174(unittest.TestCase):
    """Oswaldo (22 dic 2026): el halo de proximidad pasa a la capa contexto_ayuda (apagada por defecto)."""

    def test_halo_solo_con_ayuda(self):
        self.assertFalse(_cfg({"contexto": "on"})["contexto_cfg"]["halo"])
        self.assertTrue(_cfg({"contexto": "on", "contexto_ayuda": "on"})["contexto_cfg"]["halo"])
        self.assertFalse(_cfg({"contexto": "on", "contexto_ayuda": "on", "contexto_halo": False})["contexto_cfg"]["halo"])
        self.assertFalse(_cfg({"contexto": "on", "contexto_halo": True})["contexto_cfg"]["halo"])

    def test_contexto_off_sin_contexto_cfg(self):
        c = _cfg({"contexto": "off"})
        self.assertFalse(c.get("contexto_activo", False))


class KeepFatP01(unittest.TestCase):
    """Anat P0-1, aprobado por Oswaldo ON por defecto con el contexto."""

    def test_zonas_con_contexto(self):
        kf = _cfg({"contexto": "on"})["keep_fat"]
        self.assertEqual(len(kf), 3)
        self.assertEqual(kf[1]["max"][0], 0.0315)
        self.assertTrue(kf[2]["label"].startswith("Caudal al cístico"))

    def test_contexto_off_zonas_originales(self):
        kf = _cfg({"contexto": "off"})["keep_fat"]
        self.assertEqual(len(kf), 2)
        self.assertEqual(kf[1]["max"][0], 0.1)

    def _disecar(self, preset="media"):
        os.environ.setdefault("ENDOTRAINER_XH_DISCO", "0")
        from endotrainer.sim3d import app3d
        res = {}
        for smm in (9, 14, 20, 26, 2):
            sim = app3d.Sim3D(640, 360, preset, "cpu", local_cfg={"contexto": "on"}, verbose=False,
                              procedure="colecistectomia")
            try:
                T = sim.tissue
                duct = np.array(next(s for s in T.cfg["structures"] if s["name"].startswith("Conducto cístico"))["pts"], float)
                pts, ss = [duct[0]], [0.0]
                for i in range(len(duct) - 1):
                    for t in np.linspace(0, 1, 400)[1:]:
                        p = duct[i] + (duct[i + 1] - duct[i]) * t
                        ss.append(ss[-1] + np.linalg.norm(p - pts[-1])); pts.append(p)
                pts, ss = np.array(pts), np.array(ss) * 1000
                p = pts[int(np.argmin(np.abs(ss - smm)))]
                h0 = T.keep_fat_hits
                for dz in (0.006, 0.004, 0.003, 0.002, 0.0):
                    T.step(DT, {"izquierda": {"pos": p + [0, 0, dz], "jaw": "ABIERTA", "cautery": True}}, 10.0)
                res[smm] = (T.keep_fat_hits - h0, T.cleared_fat)
            finally:
                sim.renderer.release()
        return res

    def test_disecar_sobre_el_cistico_no_avisa(self):
        res = self._disecar("media")
        for smm in (9, 14, 20, 26):
            self.assertGreater(res[smm][1], 0, (smm, res))          # si se retiro grasa
            self.assertEqual(res[smm][0], 0, (smm, res))
        self.assertGreaterEqual(res[2][0], 1, res)


class Perfil174(unittest.TestCase):
    def test_apagado_por_defecto(self):
        with open(os.path.join(ROOT, "shared", "sim3d_contexto.json"), encoding="utf-8") as f:
            cc = json.load(f)["contexto_cfg"]
        self.assertFalse(cc.get("perfil_174_contexto_defecto", False))
        c = _cfg({"contexto": "on"})
        self.assertFalse((c.get("contexto_cfg") or {}).get("perfil_174_efectivo", False))
        self.assertFalse((c.get("malla") or {}).get("proyeccion_solver", False))
        self.assertFalse((c.get("vesicula") or {}).get("capsula_viva", False))
        self.assertFalse((c.get("vesicula") or {}).get("acople_cistico", False))

    def test_encendido_activa_sus_banderas(self):
        c = _cfg({"contexto": "on", "perfil_174": "on"})
        self.assertTrue(c["contexto_cfg"]["perfil_174_efectivo"])
        self.assertTrue(c["malla"]["proyeccion_solver"])
        for k in ("acople_cistico", "calot_arrastre", "capsula_viva"):
            self.assertTrue(c["vesicula"][k], k)
        self.assertEqual(c["vesicula"]["suelta_infundibulo_u"], 0.3)
        c2 = _cfg({"contexto": "on", "perfil_174": "on", "sim3d_gpu": {"vesicula": {"capsula_viva": False}}})
        self.assertFalse(c2["vesicula"]["capsula_viva"])             # una clave explicita manda

    def test_contexto_off_ignora_perfil(self):
        a = _cfg({"contexto": "off"})
        b = _cfg({"contexto": "off", "perfil_174": "on"})
        self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))


class BanderasPhys174(unittest.TestCase):
    def test_apagadas_por_defecto(self):
        c = _cfg({"contexto": "on"})
        self.assertFalse((c.get("malla") or {}).get("desinvertir", False))
        t = c.get("tear") or {}
        self.assertFalse(t.get("reloj_sim", False))
        self.assertEqual(str(t.get("medida", "frob")), "frob")

    def test_proyeccion_solver_sin_invertidos_en_reposo(self):
        os.environ.setdefault("ENDOTRAINER_XH_DISCO", "0")
        from endotrainer.sim3d import app3d
        out = {}
        for on in (False, True):
            lc = {"contexto": "on", "sim3d_gpu": {"malla": {"proyeccion_solver": on}}}
            sim = app3d.Sim3D(640, 360, "media", "cpu", local_cfg=lc, verbose=False, procedure="colecistectomia")
            try:
                T = sim.tissue; s = T.solver
                X = T.scene.X.astype(float); Tt = s.tet.to_numpy(); x = s.x.to_numpy().astype(float)
                P = x[Tt]; D = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]], -1)
                Q = X[Tt]; Dm = np.stack([Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 0]], -1)
                out[on] = int((np.linalg.det(D) / np.linalg.det(Dm) < 0).sum())
            finally:
                sim.renderer.release()
        self.assertGreaterEqual(out[False], 1)
        self.assertEqual(out[True], 0)


class Golden174(unittest.TestCase):
    def test_contexto_off_identico_al_golden(self):
        from tests import test_render_d_off as G
        for lc in ({}, {"perfil_174": "on"}):
            sim, out = G._scene({"render": {"shader_realista": False}, **lc}, "colecistectomia")
            try:
                if sim.renderer.info == G.GOLDEN_GL[0] and G.GOLDEN_GL[1] in sim.renderer.gl_version:
                    self.assertEqual(G.H(out[-1].tobytes()), G.GOLDEN_1329["colecistectomia"], lc)
            finally:
                sim.renderer.release()
