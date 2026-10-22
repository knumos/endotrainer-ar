"""Clase base de un modo de overlay: titulo, leyenda, pasos pedagogicos y dibujo."""


class Overlay:
    name = "?"
    title = "?"
    legend = []   # [(color_semantico, texto)]
    steps = []    # instrucciones paso a paso; avanzar con n / retroceder con b

    def __init__(self, cfg=None):
        self.cfg = cfg or {}

    def n_steps(self):
        return len(self.steps)

    def step_text(self, i):
        return self.steps[i] if self.steps else ""

    def draw(self, cv, step):
        raise NotImplementedError
