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


class TestModestGpuName(unittest.TestCase):
    """1.3.26: la GTX 1050 de 4 GB da 4096 MiB en Windows: el tope < 4096 no la cubria y auto elegia ultra."""
    WIN4 = "NVIDIA GeForce GTX 1050, 512.15, 4096 MiB"

    def test_names(self):
        for info in (self.WIN4, "NVIDIA GeForce GTX 1050 Ti, 1, 4096 MiB", "NVIDIA GeForce GTX 1060 6GB, 1, 6144 MiB",
                     "NVIDIA GeForce MX450, 1, 2048 MiB", "NVIDIA GeForce GT 1030, 1, 2048 MiB", "NVIDIA GeForce GTX 960M, 1, 4096 MiB"):
            self.assertTrue(app3d.modest_gpu_name(info), info)
            self.assertEqual(app3d.cap_modest_gpu("ultra", "cuda", info), "media")
        for info in ("NVIDIA GeForce RTX 3050 Laptop GPU, 1, 4096 MiB", "NVIDIA GeForce RTX 4050 Laptop GPU, 1, 6141 MiB",
                     "NVIDIA GeForce GTX 1070, 1, 8192 MiB", "NVIDIA GeForce GTX 1660, 1, 6144 MiB", "", None):
            self.assertFalse(app3d.modest_gpu_name(info or ""), info)
            self.assertEqual(app3d.cap_modest_gpu("ultra", "cuda", info or ""), "ultra")
        self.assertEqual(app3d.cap_modest_gpu("baja", "cuda", self.WIN4), "baja")       # nunca sube
        self.assertEqual(app3d.cap_modest_gpu("ultra", "vulkan", self.WIN4), "ultra")   # solo CUDA

    def test_choose_preset_gtx1050_4gb(self):
        with patch.object(app3d.backend, "nvidia_info", return_value=self.WIN4):
            self.assertEqual(app3d.cap_low_vram("ultra", "cuda"), "ultra")             # el tope de 1.3.25 no la cubre
            with patch.object(app3d, "cached_preset", return_value=None):
                self.assertEqual(app3d.choose_preset("cuda"), "media")
                self.assertEqual(app3d.choose_preset("cuda", "auto"), "media")
                self.assertEqual(app3d.choose_preset("cuda", "ultra"), "ultra")        # --preset explicito manda
            with patch.object(app3d, "cached_preset", return_value="alta"):
                self.assertEqual(app3d.choose_preset("cuda"), "alta")                 # preset medido manda
        with patch.object(app3d.backend, "nvidia_info", return_value="NVIDIA GeForce RTX 3060, 1, 12288 MiB"), \
             patch.object(app3d, "cached_preset", return_value=None):
            self.assertEqual(app3d.choose_preset("cuda"), app3d.cfg3d()["auto_preset"].get("cuda", "baja"))


if __name__ == "__main__":
    unittest.main()
