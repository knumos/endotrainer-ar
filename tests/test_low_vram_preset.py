"""phys/fps-gtx1050: en auto, CUDA con < 4 GB de VRAM no pasa de 'media'; --preset explicito manda."""
import unittest
from unittest.mock import patch
from endotrainer.sim3d import app3d


class TestLowVramPreset(unittest.TestCase):
    def test_parse_nvidia_smi(self):
        self.assertEqual(app3d.nvidia_vram_mib("NVIDIA GeForce GTX 1050, 512.15, 2048 MiB"), 2048.0)
        self.assertEqual(app3d.nvidia_vram_mib("A, 1, 8192 MiB\nB, 1, 2048 MiB"), 8192.0)
        self.assertIsNone(app3d.nvidia_vram_mib("sin datos"))

    def test_cap(self):
        c = app3d.cap_low_vram
        self.assertEqual(c("ultra", "cuda", 2048), "media")
        self.assertEqual(c("alta", "cuda", 2048), "media")
        self.assertEqual(c("baja", "cuda", 2048), "baja")          # nunca sube
        self.assertEqual(c("ultra", "cuda", 8192), "ultra")        # GPU con VRAM suficiente: sin cambio
        self.assertEqual(c("alta", "vulkan", 2048), "alta")        # solo CUDA
        self.assertEqual(c("ultra", "cuda", None), "ultra")        # sin nvidia-smi: sin cambio

    def test_choose_preset(self):
        with patch.object(app3d.backend, "nvidia_info", return_value="NVIDIA GeForce GTX 1050, 512.15, 2048 MiB"), \
             patch.object(app3d, "cached_preset", return_value=None):
            self.assertEqual(app3d.choose_preset("cuda"), "media")
            self.assertEqual(app3d.choose_preset("cuda", "ultra"), "ultra")   # pedido explicito
        with patch.object(app3d.backend, "nvidia_info", return_value="NVIDIA GeForce GTX 1050, 512.15, 2048 MiB"), \
             patch.object(app3d, "cached_preset", return_value="alta"):
            self.assertEqual(app3d.choose_preset("cuda"), "media")            # preset medido antiguo tambien se acota


if __name__ == "__main__":
    unittest.main()
