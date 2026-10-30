"""Registro de modos. Para agregar uno: subclase de Overlay en un modulo nuevo y registrarla aqui."""
from .base import Overlay
from .anastomosis import Anastomosis
from .lymphadenectomy import Lymphadenectomy
from .tamis import Tamis
from .vats import Vats
from .uniportal import Uniportal
from .dissection import Dissection

MODE_CLASSES = {1: Anastomosis, 2: Lymphadenectomy, 3: Tamis, 4: Vats, 5: Uniportal, 6: Dissection}


def build_modes(cfg=None):
    cfg = cfg or {}
    return {k: c(cfg.get(c.__name__.lower(), {})) for k, c in MODE_CLASSES.items()}
