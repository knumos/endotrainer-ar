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
        self.assertTrue(mouse_default_enabled({"mouse": {"enabled": True}}, test=False, tracking=True))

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


if __name__ == "__main__":
    unittest.main()
