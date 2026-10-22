"""Registro de overlays. Para agregar un modo: crea un modulo con draw_x(frame) y registralo aqui."""
from .anastomosis import draw_anastomosis
from .lymphadenectomy import draw_lymphadenectomy
from .tamis import draw_tamis
from .vats import draw_vats
from .uniportal import draw_uniportal

MODES = {0: ("Sin overlay", None), 1: ("Anastomosis", draw_anastomosis),
         2: ("Linfadenectomia", draw_lymphadenectomy), 3: ("TAMIS", draw_tamis),
         4: ("VATS", draw_vats), 5: ("VATS Uniportal", draw_uniportal)}
