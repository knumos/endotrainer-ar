"""Clase base de un modo: titulo, leyenda, pasos pedagogicos, anatomia (estructuras) y dibujo esquematico."""


from endotrainer import shared


class Overlay:
    mode_id = None       # id en shared/endotrainer_data.json (titulo, leyenda, pasos, anatomia, zonas)
    name = "?"
    title = "?"
    legend = []          # [(color_semantico, texto)]
    steps = []           # avanzar con n / retroceder con b
    collision = False    # alerta de choque entre instrumentos (sword fighting)
    scale = 1.0          # escala del campo (monopuerto < 1)

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        if self.mode_id is not None:
            d = shared.mode(self.mode_id)
            self.name, self.title, self.steps = d["name"], d["title"], list(d.get("steps", []))
            self.legend = [tuple(x) for x in d.get("legend", [])]
            self.collision, self.scale = bool(d.get("collision", False)), float(d.get("scale", 1.0))
            self.zones = [(tuple(z["a"]), tuple(z["b"]), z["label"]) for z in d.get("zones_ref", [])]
            self.data = d
        self.scale = float(self.cfg.get("scale", self.scale))
        self.anatomy = self.build_anatomy()

    def build_anatomy(self):
        return shared.structures_for(self.mode_id) if self.mode_id is not None else []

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

    def metrics(self, now=None):
        return {}
