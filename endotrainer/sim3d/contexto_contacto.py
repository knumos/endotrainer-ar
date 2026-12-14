"""1.3.44: contacto de las puntas con los organos de contexto (plan_cavidad_colecisto.md rev. 2, §2).

Por primitiva, no por triangulo: las capsulas y elipsoides de cada organo se agrupan en arrays y se evaluan
vectorizados para las puntas del frame (decenas de microsegundos). Eventos (por mano, como alertas_por_mano):
  contexto_contacto          penetracion >= umbral_contacto durante >= permanencia (no puntua: apartar es normal)
  contexto_lesion_mecanica   penetracion >= umbral de la clase (hueca 3 mm, solido/ligamento 4 mm, grasa/pared 6 mm)
  contexto_energia           energia con la punta dentro o a < thermal_spread_m de la superficie (>= permanencia).
                             1.3.45: en viscera hueca cuenta UNA vez por episodio; el episodio termina cuando la punta
                             pasa >= cooldown_s fuera de la zona termica del organo (salidas breves = mismo episodio);
                             en las demas clases, como antes, max. 1/s por mano
Precedencia: si en ese instante la mano esta en invasion critica (nivel 2) o con energia cerca de una critica, el evento
de contexto se registra como suprimido y NO puntua (nunca doble penalizacion). Zona de exclusion: la huella del campo
hasta la superficie de la losa + margen (ahi mandan las reglas de siempre). Umbrales/pesos: PROPUESTA aprobada por
Oswaldo el 22 nov 2026; APROXIMADOS (docentes, no validados)."""
import math
import time

import numpy as np

from .contexto import CLASES, lamina_base, placa_z

DEF = {"umbral_contacto_m": 0.001, "permanencia_s": 0.15, "radio_punta_m": 0.0012, "cooldown_s": 1.5, "energia_cada_s": 1.0,
       "exclusion_margen_m": 0.003, "energia_hueca_por_episodio": True,
       "umbrales_lesion_m": {"hueca": 0.003, "solido": 0.004, "ligamento": 0.004, "grasa": 0.006, "pared": 0.006},
       "penalizaciones": {"lesion": {"hueca": 6, "solido": 3, "ligamento": 1, "grasa": 0, "pared": 2},
                          "energia": {"hueca": 12, "solido": 5, "ligamento": 2, "grasa": 3, "pared": 3}}}


def contacto_cfg(cfg):
    c = {**DEF, **(cfg.get("contexto_cfg") or {}).get("contacto", {})}
    for k in ("umbrales_lesion_m", "penalizaciones"):
        c[k] = {**DEF[k], **c.get(k, {})}
    return c


class _Grupos:
    """Primitivas agrupadas por tipo para evaluar todas a la vez."""
    def __init__(self, organos):
        caps, ells, plas, lams, rampas = [], [], [], [], []
        for k, o in enumerate(organos):
            for pr in o["primitivas"]:
                if pr["tipo"] == "capsulas":
                    P = np.asarray(pr["pts"], float); r = np.broadcast_to(np.asarray(pr["r"], float), (len(P),))
                    for i in range(len(P) - 1):
                        caps.append((k, P[i], P[i + 1], r[i], r[i + 1]))
                elif pr["tipo"] == "elipsoide":
                    ct = pr.get("corte")
                    n = np.asarray(ct["n"], float) / np.linalg.norm(ct["n"]) if ct else np.zeros(3)
                    ells.append((k, np.asarray(pr["c"], float), np.asarray(pr["r"], float), n, float(ct["d"]) if ct else np.inf))
                elif pr["tipo"] == "lamina":
                    lams.append((k, lamina_base(pr)))
                elif pr["tipo"] == "rampa_grasa":     # 1.3.61: solo dibujo (SDF constante 1 m, como contexto.sdf_primitiva)
                    rampas.append(k)
                else:
                    plas.append((k, pr))
        self.n = len(organos)
        self.ck = np.array([c[0] for c in caps], int); self.ca = np.array([c[1] for c in caps]).reshape(-1, 3)
        self.cb = np.array([c[2] for c in caps]).reshape(-1, 3); self.cra = np.array([c[3] for c in caps]); self.crb = np.array([c[4] for c in caps])
        self.ek = np.array([e[0] for e in ells], int); self.ec = np.array([e[1] for e in ells]).reshape(-1, 3)
        self.er = np.array([e[2] for e in ells]).reshape(-1, 3); self.en = np.array([e[3] for e in ells]).reshape(-1, 3)
        self.ed = np.array([e[4] for e in ells]); self.plas = plas
        # reduccion por organo sin bucles Python: primitivas ya agrupadas por organo (k creciente) -> minimum.reduceat
        self.cu, self.cs = (np.unique(self.ck, return_index=True) if len(self.ck) else (np.zeros(0, int), np.zeros(0, int)))
        self.eu, self.es = (np.unique(self.ek, return_index=True) if len(self.ek) else (np.zeros(0, int), np.zeros(0, int)))
        self.ab = self.cb - self.ca; self.ab2 = np.maximum((self.ab * self.ab).sum(1), 1e-12); self.dr = self.crb - self.cra
        self.fin = np.isfinite(self.ed); self.edf = np.where(self.fin, self.ed, 0.0)
        self.pk = np.array([k for k, _ in plas], int)
        self.pr = np.array([[pr["x0"], pr["x1"], pr["y0"], pr["y1"], pr.get("z0", 0.0), pr.get("amp", 0.0)] for _, pr in plas]).reshape(-1, 6)
        self.lams = lams                         # 1.3.45: laminas (falciforme), pocas -> bucle corto
        self.rampas = rampas
        jb = [j for j, (_, pr) in enumerate(plas) if pr.get("borde")]        # 1.3.61: placas con borde irregular
        self.bj = np.array(jb, int)
        self.bp = np.array([[plas[j][1]["x0"], plas[j][1]["x1"], plas[j][1]["y0"], plas[j][1]["y1"],
                             float(plas[j][1]["borde"].get("ruido", 0.005)), float(plas[j][1]["borde"].get("ancho", 0.008)),
                             float(plas[j][1]["borde"].get("caida", 0.006))] for j in jb]).reshape(-1, 7)

    def sdf(self, P):
        """(T,3) -> (T, n_organos). Igual a Contexto.sdf (test), vectorizado por tipo de primitiva."""
        P = np.atleast_2d(np.asarray(P, float)); out = np.full((len(P), self.n), np.inf)
        if len(self.ck):
            t = np.clip(((P[:, None, :] - self.ca[None]) * self.ab[None]).sum(2) / self.ab2, 0, 1)
            q = self.ca[None] + t[..., None] * self.ab[None]
            d = np.sqrt(((P[:, None] - q) ** 2).sum(2)) - (self.cra + t * self.dr)
            out[:, self.cu] = np.minimum(out[:, self.cu], np.minimum.reduceat(d, self.cs, axis=1))
        if len(self.ek):
            q = (P[:, None] - self.ec[None]) / self.er[None]
            k0 = np.sqrt((q * q).sum(2)); q2 = q / self.er[None]; k1 = np.sqrt((q2 * q2).sum(2))
            d = k0 * (k0 - 1.0) / np.maximum(k1, 1e-12)
            d = np.where(self.fin, np.maximum(d, P @ self.en.T - self.edf), d)
            out[:, self.eu] = np.minimum(out[:, self.eu], np.minimum.reduceat(d, self.es, axis=1))
        if len(self.pk):
            x, y, z = P[:, 0:1], P[:, 1:2], P[:, 2:3]; r = self.pr
            zs = r[:, 4] + r[:, 5] * (0.6 * np.sin(x * 61.0 + 1.3) * np.sin(y * 47.0 + 0.4) + 0.4 * np.sin(x * 23.0 - y * 31.0))
            if len(self.bj) and len(P) == 1:          # 1.3.61: una punta -> escalares (coste por llamada, §2.5)
                xf, yf = float(P[0, 0]), float(P[0, 1])
                for jj, (bx0, bx1, by0, by1, rz_, an_, ca_) in zip(self.bj.tolist(), self.bp.tolist()):
                    e = min(xf - bx0, bx1 - xf, yf - by0, by1 - yf)
                    rz = rz_ * (0.55 * math.sin(xf * 157.0 + yf * 31.0 + 0.7) + 0.45 * math.sin(yf * 211.0 - xf * 53.0 + 2.1))
                    sb = min(max((e - rz) / an_, 0.0), 1.0)
                    zs[0, jj] -= ca_ * (1.0 - sb * sb * (3.0 - 2.0 * sb))
            elif len(self.bj):                        # 1.3.61: borde irregular (misma formula que contexto.placa_z)
                b = self.bp; xb, yb = x, y
                e = np.minimum(np.minimum(xb - b[:, 0], b[:, 1] - xb), np.minimum(yb - b[:, 2], b[:, 3] - yb))
                rz = b[:, 4] * (0.55 * np.sin(xb * 157.0 + yb * 31.0 + 0.7) + 0.45 * np.sin(yb * 211.0 - xb * 53.0 + 2.1))
                sb = np.clip((e - rz) / b[:, 5], 0.0, 1.0)
                zs[:, self.bj] = zs[:, self.bj] - b[:, 6] * (1.0 - sb * sb * (3.0 - 2.0 * sb))
            dz = z - zs
            edge = np.maximum(np.maximum(r[:, 0] - x, x - r[:, 1]), np.maximum(r[:, 2] - y, y - r[:, 3]))
            d = np.where((edge > 0) & (dz > 0), np.hypot(np.maximum(edge, 0), dz), np.maximum(dz, edge))
            for j, k in enumerate(self.pk):
                out[:, k] = np.minimum(out[:, k], d[:, j])
        for k in self.rampas:
            out[:, k] = 1.0
        for k, (o, uh, vh, nh, Lu, Lv, e) in self.lams:
            Q = P - o; a = Q @ uh; b = Q @ vh; c = Q @ nh
            qa = np.maximum(np.maximum(-a, a - Lu), 0.0); qb = np.maximum(np.maximum(-b, b - Lv), 0.0)
            out[:, k] = np.minimum(out[:, k], np.sqrt(qa * qa + qb * qb + c * c) - e)
        return out


class ContactoContexto:
    def __init__(self, contexto, cfg, event=None, banner=None):
        self.ctx = contexto; self.cfg = cfg; self.c = contacto_cfg(cfg)
        self.organos = contexto.organos
        self.clases = [o.get("clase", "pieza") if o.get("clase", "pieza") in CLASES else "pieza" for o in self.organos]
        self.g = _Grupos(self.organos)
        # 1.3.61: para puntuar solo hacen falta los organos que contactan (las piezas visuales no se evaluan: mismo
        # resultado, menos coste por punta)
        self.gc = _Grupos([o if cl != "pieza" else {**o, "primitivas": []} for o, cl in zip(self.organos, self.clases)])
        W, H = cfg["field_m"]
        self.excl = (0.0, float(W), 0.0, float(H), float(cfg.get("fat_thickness_m", 0.02)) + float(self.c["exclusion_margen_m"]))
        self._event = event or (lambda kind, now, **kw: None); self._banner = banner or (lambda text, now, dur=2.0: None)
        self.ms = []
        self.reset()

    def reset(self):
        n = len(self.organos)
        self.contactos = [0] * n; self.lesiones = [0] * n; self.energia = [0] * n; self.suprimidos = 0
        self._t_in = {}; self._epi = {}; self._lesion_epi = set(); self._last = {}; self._t_en = {}; self._last_en = {}
        self._en_epi = {}                       # 1.3.45: (mano, organo hueco) -> t del aviso del episodio en curso
        self._en_fuera = {}                     # (mano, organo hueco) -> t en que salio de la zona termica
        self.ultimo = {}                       # mano -> (organo, penetracion_m, punta) del ultimo paso (render: hundimiento)

    def excluida(self, p):
        x0, x1, y0, y1, z1 = self.excl
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and p[2] <= z1

    def salir(self, hand):
        for d in (self._t_in, self._epi, self._t_en, self._en_epi, self._en_fuera):
            for k in [k for k in d if k[0] == hand]:
                d.pop(k, None)
        self._lesion_epi = {k for k in self._lesion_epi if k[0] != hand}
        self.ultimo.pop(hand, None)

    def evaluar(self, hand, p, cautery, now, suprimir=None):
        """Una punta en un paso. suprimir: texto (p. ej. 'invasion_zona_critica') si una regla de las criticas manda en
        este instante (el evento se registra pero no puntua). Devuelve la lista de eventos emitidos."""
        t0 = time.perf_counter(); ev = []
        p = np.asarray(p, float)
        if not len(self.organos) or self.excluida(p):
            self.salir(hand); self.ms.append((time.perf_counter() - t0) * 1000); return ev
        d = self.gc.sdf(p[None])[0] - float(self.c["radio_punta_m"])
        pen = -d
        dwell = float(self.c["permanencia_s"])
        for k, cl in enumerate(self.clases):
            if cl == "pieza":
                continue
            key = (hand, k); nm = self.organos[k]["nombre"]
            # --- contacto mecanico (histeresis: entra con >= umbral sostenido; sale al quedar fuera, d > 0)
            if pen[k] >= float(self.c["umbral_contacto_m"]):
                self._t_in.setdefault(key, now)
            elif d[k] > 0:
                self._t_in.pop(key, None); self._epi.pop(key, None); self._lesion_epi.discard(key)
            if key in self._t_in and now - self._t_in[key] >= dwell and key not in self._epi:
                self._epi[key] = now; self.contactos[k] += 1
                ev.append(self._emit("contexto_contacto", now, hand, k, pen[k], None))
            if key in self._epi and key not in self._lesion_epi and pen[k] >= float(self.c["umbrales_lesion_m"].get(cl, 0.004)):
                if now - self._last.get(key, -1e9) > float(self.c["cooldown_s"]):
                    self._lesion_epi.add(key); self._last[key] = now
                    if suprimir:
                        self.suprimidos += 1
                    else:
                        self.lesiones[k] += 1
                    ev.append(self._emit("contexto_lesion_mecanica", now, hand, k, pen[k], suprimir))
                    if not suprimir:
                        self._banner(f"LESIÓN DE {nm.split(':')[0].upper()} (presión {pen[k] * 1000:.0f} mm)", now, 1.5)
            # --- energia sobre el organo (dentro o a < thermal_spread de la superficie, sostenido)
            ts = float((self.cfg.get("clear") or {}).get("thermal_spread_m", 0.003))
            if key in self._en_epi:          # fin del episodio de energia en hueca: >= cooldown_s fuera de la zona termica
                if d[k] < ts:
                    self._en_fuera.pop(key, None)
                elif now - self._en_fuera.setdefault(key, now) >= float(self.c["cooldown_s"]):
                    self._en_epi.pop(key, None); self._en_fuera.pop(key, None)
            if cautery and d[k] < ts:
                self._t_en.setdefault(key, now)
                epi = cl == "hueca" and bool(self.c.get("energia_hueca_por_episodio", True))
                listo = now - self._t_en[key] >= dwell and now - self._last_en.get(hand, -1e9) >= float(self.c["energia_cada_s"])
                if epi:                      # una vez por episodio: no se repite mientras siga en la zona termica
                    listo = listo and key not in self._en_epi
                if listo:
                    self._last_en[hand] = now
                    if epi:
                        self._en_epi[key] = now
                    if suprimir:
                        self.suprimidos += 1
                    else:
                        self.energia[k] += 1
                        self._banner(f"ENERGÍA SOBRE {nm.split(':')[0].upper()}", now, 2.0)
                    ev.append(self._emit("contexto_energia", now, hand, k, pen[k], suprimir))
            else:
                self._t_en.pop(key, None)
        j = int(np.argmax(pen)) if len(pen) else -1
        self.ultimo[hand] = (j, float(pen[j]), p.copy()) if j >= 0 and pen[j] > 0 and self.organos[j].get("semirrigido") else None
        self.ms.append((time.perf_counter() - t0) * 1000)
        if len(self.ms) > 2000:
            del self.ms[:1000]
        return ev

    def _emit(self, kind, now, hand, k, pen, suprimir):
        kw = {"mano": hand, "organo": self.organos[k]["nombre"], "clase": self.clases[k], "penetracion_mm": round(float(pen) * 1000, 1)}
        if suprimir:
            kw["suprimido_por"] = suprimir
        self._event(kind, now, **kw)
        return (kind, kw)

    def por_clase(self, cont):
        out = {}
        for k, n in enumerate(cont):
            if n:
                out[self.clases[k]] = out.get(self.clases[k], 0) + n
        return out

    def penalizacion(self):
        pz = self.c["penalizaciones"]
        return float(sum(pz["lesion"].get(c, 0) * n for c, n in self.por_clase(self.lesiones).items())
                     + sum(pz["energia"].get(c, 0) * n for c, n in self.por_clase(self.energia).items()))

    def report(self):
        nm = [o["nombre"] for o in self.organos]
        f = lambda cont: {nm[k]: n for k, n in enumerate(cont) if n}
        ms = np.array(self.ms[-600:]) if self.ms else np.zeros(1)
        return {"activo": True, "contactos": f(self.contactos), "lesiones": f(self.lesiones), "energia": f(self.energia),
                "lesiones_por_clase": self.por_clase(self.lesiones), "energia_por_clase": self.por_clase(self.energia),
                "suprimidos": self.suprimidos, "penalizacion": self.penalizacion(),
                "contacto_ms_medio": round(float(ms.mean()), 4), "contacto_ms_p95": round(float(np.percentile(ms, 95)), 4),
                "nota": "Contacto con organos de contexto: umbrales y pesos APROXIMADOS (revision 1.3.45 aprobada 22 nov 2026; energia en hueca una vez por episodio)."}
