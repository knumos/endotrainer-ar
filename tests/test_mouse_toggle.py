import unittest
try:
    from endotrainer.sim3d.app3d import mouse_default_enabled, toggle_mouse, mouse_overlay_active
    OK = True
except Exception:          # sin taichi / dependencias 3D
    OK = False


@unittest.skipUnless(OK, "dependencias 3D no disponibles")
class MouseToggle(unittest.TestCase):
    def test_auto_default(self):
        self.assertTrue(mouse_default_enabled({}, test=True, tracking=True))
        self.assertFalse(mouse_default_enabled({}, test=False, tracking=True))
        self.assertTrue(mouse_default_enabled({}, test=False, tracking=False))

    def test_explicit_wins(self):
        self.assertFalse(mouse_default_enabled({"mouse": {"enabled": False}}, test=True))
        self.assertTrue(mouse_default_enabled({"mouse": {"enabled": True}}, test=False, tracking=False))

    def test_live_camera_with_tracking_always_starts_off(self):
        """1.3.21 (sesion real 9 nov 2026: raton activado, mano izquierda): con camara y pinzas fisicas arranca
        apagado aunque config.yaml diga mouse.enabled: true; la tecla u lo enciende."""
        self.assertFalse(mouse_default_enabled({"mouse": {"enabled": True}}, test=False, tracking=True))

    def test_toggle_off_clears(self):
        m = {"enabled": True, "px": (10, 20), "closed": True, "cautery": True, "lift": 0.02, "hand": "izquierda"}
        self.assertFalse(toggle_mouse(m))
        self.assertEqual((m["px"], m["closed"], m["cautery"], m["lift"]), (None, False, False, 0.0))
        self.assertTrue(toggle_mouse(m))
        self.assertIsNone(m["px"])

    def test_disabled_does_not_override_tips(self):
        m = {"enabled": False, "px": (10, 20)}
        self.assertFalse(mouse_overlay_active(m))
        m["enabled"] = True
        self.assertTrue(mouse_overlay_active(m))
        m["px"] = None
        self.assertFalse(mouse_overlay_active(m))


    @unittest.skipUnless(__import__("importlib").util.find_spec("taichi") is not None, "taichi no disponible")
    def test_hud_label_and_report_when_mouse_drives_a_hand(self):
        import numpy as np
        from endotrainer.sim3d.app3d import Sim3D
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        sim = Sim3D(640, 360, "test", "cpu", {}, procedure="pelvis", verbose=False)
        sim.setup_tracking({k: dict(v) for k, v in DEFAULT_MARKERS.items()}, {}, None)
        sim.mouse.update(enabled=True, px=(300, 200))
        cap = []; draw = sim.hud.draw
        sim.hud.draw = lambda img, lines, *a, **k: (cap.append(list(lines)), draw(img, lines, *a, **k))[1]
        sim.frame(np.full((360, 640, 3), 90, np.uint8), 0.0)
        self.assertTrue(any("RATÓN controla la pinza IZQUIERDA" in l for l in cap[-1]))
        self.assertEqual(sim.tracking_report()["raton"]["frames_controlando"], 1)
        toggle_mouse(sim.mouse); sim.frame(np.full((360, 640, 3), 90, np.uint8), 0.1)
        self.assertFalse(any("RATÓN" in l for l in cap[-1]))


if __name__ == "__main__":
    unittest.main()
