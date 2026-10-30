"""Clase base de un modo: titulo, leyenda, pasos pedagogicos, anatomia (estructuras) y dibujo esquematico."""


class Overlay:
    name = "?"
    title = "?"
    legend = []          # [(color_semantico, texto)]
    steps = []           # avanzar con n / retroceder con b
    collision = False    # alerta de choque entre instrumentos (sword fighting)
    scale = 1.0          # escala del campo (monopuerto < 1)

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.scale = float(self.cfg.get("scale", self.scale))
        self.anatomy = self.build_anatomy()

    def build_anatomy(self):
        return []

    def n_steps(self):
        return len(self.steps)

    def step_text(self, i):
        return self.steps[i] if self.steps else ""

    def draw(self, cv, step):
        pass

    # hooks para modos interactivos
    def update(self, tips, T, now):
        pass

    def reset(self):
        pass

    def metrics(self):
        return {}
