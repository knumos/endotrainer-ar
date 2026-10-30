"""Filtro One-Euro (Casiez, Roussel & Vogel, CHI 2012, doi:10.1145/2207676.2208639) para la punta 2D y la apertura.
Suaviza mucho en reposo (menos temblor) y poco en movimiento rapido (menos retardo) que el EMA fijo.
Parametros por defecto APROXIMADOS (px a 30 fps); calibrables en config.yaml tracking.one_euro."""
import math


class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = float(min_cutoff), float(beta), float(d_cutoff)
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None or t is None or self.t is None or t <= self.t:
            if self.x is None or t is None or self.t is None:
                self.x, self.dx, self.t = float(x), 0.0, t
                return self.x
            t = self.t + 1e-3
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x
