"""Alertas de proximidad (aviso / critico) y de choque entre instrumentos, con contadores y enfriamiento."""
import math


class AlertManager:
    def __init__(self, cfg=None):
        from endotrainer import shared
        c = {**shared.data()["alerts"], **(cfg or {})}
        self.warn = float(c.get("warn_distance", 0.10))        # unidades normalizadas (escala con el frame)
        self.crit = float(c.get("critical_distance", 0.025))
        self.cooldown = float(c.get("cooldown_s", 1.5))
        self.coll_ratio = float(c.get("collision_ratio", 0.06))  # fraccion del lado corto del frame
        self.reset()

    def reset(self):
        self.invasions, self.per_structure, self.collisions = 0, {}, 0
        self.last_count, self.inside = {}, set()
        self.levels, self.banner, self.collision_now = {}, None, False

    def _count(self, key, now):
        if key in self.inside:
            return False
        self.inside.add(key)
        if now - self.last_count.get(key, -1e9) < self.cooldown:
            return False
        self.last_count[key] = now
        return True

    def update(self, tips, structures, T, now, collision=False, hand_names=None):
        hand_names = hand_names or {}
        self.levels, worst = {}, (0, None)
        warn_px, crit_px = self.warn * T.u, self.crit * T.u
        for hand, p in tips.items():
            if p is None:
                for st in structures:
                    self.inside.discard((hand, st.name))
                continue
            for st in structures:
                if not st.critical:
                    continue
                d = st.distance_px(p, T)
                lvl = 2 if d <= crit_px else (1 if d <= warn_px else 0)
                key = (hand, st.name)
                if lvl == 2:
                    if self._count(key, now):
                        self.invasions += 1
                        self.per_structure[st.name] = self.per_structure.get(st.name, 0) + 1
                else:
                    self.inside.discard(key)
                if lvl:
                    self.levels[st.name] = max(lvl, self.levels.get(st.name, 0))
                    if lvl > worst[0] or (lvl == worst[0] and worst[1] and d < worst[1][2]):
                        worst = (lvl, (st.name, hand_names.get(hand, hand), d))
        self.collision_now = False
        if collision:
            a, b = tips.get("izquierda"), tips.get("derecha")
            if a is not None and b is not None and math.hypot(a[0] - b[0], a[1] - b[1]) < self.coll_ratio * min(T.w, T.h):
                self.collision_now = True
                if self._count(("choque",), now):
                    self.collisions += 1
            else:
                self.inside.discard(("choque",))
        if self.collision_now:
            self.banner = ("peligro", "¡CHOQUE DE INSTRUMENTOS! Separa los planos de trabajo")
        elif worst[0] == 2:
            self.banner = ("peligro", f"PELIGRO: contacto con {worst[1][0]} ({worst[1][1]})")
        elif worst[0] == 1:
            self.banner = ("objetivo", f"Precaución: cerca de {worst[1][0]} ({worst[1][1]})")
        else:
            self.banner = None
        return self.levels
