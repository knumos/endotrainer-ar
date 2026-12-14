"""1.3.51 (Bloque A): metricas uniformes para TODOS los ejercicios (procedimientos y drills).

  * economia de movimiento: cm recorridos por mano; solo frames con la mano rastreada (lost == 0) y paso
    0,5 mm < ||dp|| < 40 mm (temblor y saltos del seguimiento no cuentan),
  * colisiones pinza-pinza con histeresis: entra con distancia de puntas < 2 r_tool, se rearma con > 2 r_tool + 4 mm,
  * tension excesiva: eventos (flanco de subida) y segundos con estiramiento > umbral,
  * salidas de campo (out_of_view): conteo y segundos con una mano que se habia visto y ya no se ve, o cuya punta sale
    del campo de trabajo (field_m),
  * penalizacion = sum(peso_k * metrica_k). Pesos por ejercicio (sim3d_gpu.metricas_uniformes.pesos); los ejercicios
    legacy (todo lo anterior a 1.3.51) tienen peso 0 -> sus puntuaciones no cambian.
dt de cada frame acotado a 300 ms (clamp), como los temporizadores de eventos.
Las columnas nuevas se anaden AL FINAL de progreso.csv / entrenamiento.csv (COLUMNAS).
1.3.53 (Bloque C): + dianas_limpias, anillos_colocados, flexion_excesiva_eventos, anatomia_aciertos, anatomia_errores y
grapados (tambien al final; las escribe Sim3D en extra; 0 si el ejercicio no las usa)."""
import numpy as np

HANDS = ("izquierda", "derecha")
COLUMNAS = ["economia_izq_cm", "economia_der_cm", "colisiones_pinzas", "tension_excesiva_eventos", "tension_excesiva_s",
            "fuera_campo_eventos", "fuera_campo_s", "penalizacion_uniforme"]
COLUMNAS_V1353 = ["dianas_limpias", "anillos_colocados", "flexion_excesiva_eventos", "anatomia_aciertos", "anatomia_errores",
                  "grapados"]
COLUMNAS = COLUMNAS + COLUMNAS_V1353      # 1.3.53: siempre AL FINAL
# 1.3.62 (Bloque D, orden de la spec de Phys, tras grapados): F2/F3 las rellenan ya; grapado_espera_s y contratraccion_pct
# (F4) y vesicula_perforaciones (F5) quedan en 0 hasta su fase (asi ninguna fase posterior tiene que insertar columnas)
COLUMNAS_V1362 = ["sangre_ml", "sangrado_control_s", "sellados_bipolares", "cortes_sangrantes_proc", "grapado_espera_s",
                  "contratraccion_pct", "succion_ml", "vesicula_perforaciones"]
COLUMNAS = COLUMNAS + COLUMNAS_V1362
MIN_PASO_M, MAX_PASO_M = 0.0005, 0.040
R_TOOL_M = 0.0025
REARME_M = 0.004
DT_CLAMP_S = 0.3
PESOS_CERO = {"colisiones_pinzas": 0.0, "tension_excesiva_s": 0.0, "fuera_campo_s": 0.0, "economia_cm": 0.0}
# ejercicios nuevos (1.3.51): penalizacion orientativa en puntos (APROXIMADO)
PESOS_DEFECTO = {"drill_energia": {"colisiones_pinzas": 2.0, "tension_excesiva_s": 1.0, "fuera_campo_s": 0.5, "economia_cm": 0.0},
                 "drill_esponja": {"colisiones_pinzas": 2.0, "tension_excesiva_s": 1.0, "fuera_campo_s": 0.5, "economia_cm": 0.0},
                 # 1.3.52 (Bloque B): sutura y nudo con hilo virtual (tension excesiva = estiramiento del hilo)
                 "drill_nudo_virtual": {"colisiones_pinzas": 2.0, "tension_excesiva_s": 1.0, "fuera_campo_s": 0.5, "economia_cm": 0.0},
                 "drill_sutura_continua": {"colisiones_pinzas": 2.0, "tension_excesiva_s": 1.0, "fuera_campo_s": 0.5, "economia_cm": 0.0},
                 # 1.3.53 (Bloque C): dianas 3D (aguja curva) y torres de anillos (tension excesiva = varilla en ROJO)
                 "drill_needle_targeting": {"colisiones_pinzas": 2.0, "tension_excesiva_s": 1.0, "fuera_campo_s": 0.5, "economia_cm": 0.0},
                 "drill_ring_tower": {"colisiones_pinzas": 2.0, "tension_excesiva_s": 1.5, "fuera_campo_s": 0.5, "economia_cm": 0.0},
                 # 1.3.59: recorrer intestino (tension = mesenterio al limite) e insercion de cateter (tension = conducto estirado)
                 "drill_recorrer_intestino": {"colisiones_pinzas": 2.0, "tension_excesiva_s": 1.0, "fuera_campo_s": 0.5, "economia_cm": 0.0},
                 "drill_cateter": {"colisiones_pinzas": 2.0, "tension_excesiva_s": 1.0, "fuera_campo_s": 0.5, "economia_cm": 0.0}}


def pesos_de(ejercicio, cfg=None):
    """Pesos del ejercicio: config (sim3d_gpu.metricas_uniformes.pesos[ejercicio]) > PESOS_DEFECTO > 0 (legacy)."""
    base = dict(PESOS_CERO); base.update(PESOS_DEFECTO.get(ejercicio, {}))
    c = ((cfg or {}).get("pesos") or {}).get(ejercicio) or {}
    for k, v in c.items():
        if k in base:
            try:
                base[k] = float(v)
            except (TypeError, ValueError):
                pass
    return base


class MetricasUniformes:
    def __init__(self, ejercicio="", cfg=None, field_m=None, r_tool=R_TOOL_M):
        self.ejercicio = ejercicio; self.pesos = pesos_de(ejercicio, cfg)
        self.field = None if field_m is None else (float(field_m[0]), float(field_m[1]))
        self.r_tool = float(r_tool)
        self.reset()

    def reset(self):
        self.path = {h: 0.0 for h in HANDS}; self._last = {}
        self.colisiones = 0; self._en_colision = False
        self.tension_eventos = 0; self.tension_s = 0.0; self._tension = False
        self.fuera_eventos = 0; self.fuera_s = 0.0; self._fuera = {}; self._vista = set()
        self._t = None
        self.extra = {}                          # 1.3.53: contadores de ejercicio/modo (COLUMNAS_V1353)

    def umbral_entrada(self):
        return 2.0 * self.r_tool

    def umbral_rearme(self):
        return 2.0 * self.r_tool + REARME_M

    def _out_field(self, p):
        """Punta fuera del campo de trabajo [0, fx] x [0, fy] (+1 cm de margen)."""
        if self.field is None or p is None:
            return False
        m = 0.01
        return not (-m <= p[0] <= self.field[0] + m and -m <= p[1] <= self.field[1] + m)

    def update(self, now, tools, tension=False, lost=None):
        """tools {mano: {"pos": xyz | None}}; tension: estiramiento > umbral este frame; lost {mano: 0|1} opcional
        (por defecto lost = pinza sin punta). Devuelve lista de eventos nuevos ('colision', 'tension', 'fuera')."""
        now = float(now)
        dt = 0.0 if self._t is None else min(max(now - self._t, 0.0), DT_CLAMP_S)
        self._t = now
        ev = []
        pos = {}
        for h in HANDS:
            tl = (tools or {}).get(h)
            p = None if not tl or tl.get("pos") is None else np.asarray(tl["pos"], float)
            ls = (1 if p is None else 0) if lost is None or h not in lost else int(lost[h])
            if ls == 0 and p is not None:
                pos[h] = p; self._vista.add(h)
                q = self._last.get(h)
                if q is None:
                    self._last[h] = p
                else:
                    d = float(np.linalg.norm(p - q))
                    if d > MIN_PASO_M:              # temblor (<= 0,5 mm): ni suma ni mueve la referencia
                        if d < MAX_PASO_M:          # salto del seguimiento (>= 40 mm): no suma, solo re-ancla
                            self.path[h] += d
                        self._last[h] = p
            else:
                self._last.pop(h, None)
            fuera = (h in self._vista and (ls != 0 or p is None)) or self._out_field(p)
            if fuera and not self._fuera.get(h):
                self.fuera_eventos += 1; ev.append(("fuera", h))
            if fuera:
                self.fuera_s += dt
            self._fuera[h] = fuera
        if len(pos) == 2:
            d = float(np.linalg.norm(pos["izquierda"] - pos["derecha"]))
            if not self._en_colision and d < self.umbral_entrada():
                self._en_colision = True; self.colisiones += 1
                ev.append(("colision", 0.5 * (pos["izquierda"] + pos["derecha"])))
            elif self._en_colision and d > self.umbral_rearme():
                self._en_colision = False
        if tension and not self._tension:
            self.tension_eventos += 1; ev.append(("tension", None))
        if tension:
            self.tension_s += dt
        self._tension = bool(tension)
        return ev

    def penalizacion(self):
        w = self.pesos
        econ = (self.path["izquierda"] + self.path["derecha"]) * 100.0
        return float(w["colisiones_pinzas"] * self.colisiones + w["tension_excesiva_s"] * self.tension_s
                     + w["fuera_campo_s"] * self.fuera_s + w["economia_cm"] * econ)

    def report(self):
        return {"economia_izq_cm": round(100.0 * self.path["izquierda"], 1), "economia_der_cm": round(100.0 * self.path["derecha"], 1),
                "colisiones_pinzas": int(self.colisiones), "tension_excesiva_eventos": int(self.tension_eventos),
                "tension_excesiva_s": round(self.tension_s, 2), "fuera_campo_eventos": int(self.fuera_eventos),
                "fuera_campo_s": round(self.fuera_s, 2), "penalizacion_uniforme": round(self.penalizacion(), 2),
                **{c: int(self.extra.get(c, 0) or 0) for c in COLUMNAS_V1353},
                **{c: round(float(self.extra.get(c, 0) or 0), 2) for c in COLUMNAS_V1362},
                "pesos": dict(self.pesos)}


def fila(rep):
    """Informe (dict con 'metricas_uniformes' o el propio report()) -> {columna: valor} para el CSV."""
    m = rep.get("metricas_uniformes", rep) if isinstance(rep, dict) else {}
    m = m or {}
    return {c: m.get(c, "") for c in COLUMNAS}
