"""Regresion v1.3.0: el camino 3D llama GraspMonitor.update(..., structures=[], T=None); el primer cierre real no debe fallar."""
import unittest
from endotrainer import shared
from endotrainer.core.grasp import GraspMonitor, CLOSED


class TestGrasp3DNone(unittest.TestCase):
    def test_primer_cierre_con_T_none(self):
        g = GraspMonitor(shared.data()["grasp"])
        t = 0.0
        for o in [1.0] * 5 + [0.0] * 10:
            g.update({"izquierda": o}, {"izquierda": (100.0, 100.0)}, [], None, t); t += 0.033
        self.assertEqual(g.state["izquierda"], CLOSED)
        self.assertEqual(g.grasps["izquierda"], 1)
        self.assertEqual(g.critical, 0)
