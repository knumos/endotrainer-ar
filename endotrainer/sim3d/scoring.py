"""Resumen pedagogico de una sesion 3D: metricas planas, puntuacion orientativa 0-100 (APROXIMADA, no validada) y
consejos en espanol; se anade a sessions/progreso.csv (Excel en espanol: separador ';' y coma decimal, UTF-8 BOM)."""
import csv, os
import numpy as np

COLUMNS = ["fecha", "procedimiento", "duracion_s", "puntuacion", "seguridad", "progreso", "alertas_criticas", "energia_cerca_critica",
           "desgarros", "desgarros_junto_critica", "sangrados_sin_coagular", "grasa_retirada_pct", "ganglios_expuestos",
           "anillo_marcado_pct", "espesor_completo_pct", "margen_min_mm", "avisos_margen", "cierre_defecto_puntos",
           "puntos", "plan", "transmurales", "tension_max_N", "aposicion_mm", "nudo", "nudo_seguro", "hilo_roto",
           "choques_puerto", "backend", "preset", "fps",
           # jerarquia (feat/apendicectomia): al FINAL para que los progreso.csv antiguos se actualicen sin descolocar columnas.
           # No se inicializan en el resumen: pediculos_* y movilizacion_pct solo existen en los modos que los tienen.
           "nivel", "pediculos_ligados", "pediculos_total", "movilizacion_pct", "ganglios_pct", "ganglios_min_pct",
           "cumple_umbral", "siguiente_recomendado"]
LEVEL_COLUMNS = COLUMNS[COLUMNS.index("nivel"):]


def summarize(rep, history=None):
    """rep = Sim3D.report(). Devuelve dict con COLUMNS + 'consejos' (lista) + 'lineas' (texto de la pantalla final).
    history: filas previas de progreso.csv (niveles.read_history) para la regla de N sesiones seguidas del
    'Siguiente recomendado'; sin historial cuenta solo esta sesion (recomienda, no bloquea)."""
    proc = rep.get("procedimiento", "?"); d = rep.get("diseccion_3d") or rep.get("anastomosis_3d") or {}
    s = {k: "" for k in COLUMNS if k not in LEVEL_COLUMNS}; tips = []
    s.update(fecha=rep.get("fecha", ""), procedimiento=proc, duracion_s=round(float(rep.get("duracion_s", 0)), 1),
             backend=rep.get("backend", ""), preset=d.get("preset", ""),
             fps=round(1000 / rep["frame_ms_medio"], 1) if rep.get("frame_ms_medio") else "")
    from endotrainer import shared
    cfg = shared.data()["sim3d_gpu"].get("procedures", {}).get(proc, {})
    nxt_cfg = cfg.get("next_anastomosis") or {}
    nxt = f"{nxt_cfg['mode']} (menú {nxt_cfg['menu']})" if nxt_cfg else ""
    pen = 0.0
    if "diseccion_3d" in rep:
        inv, th = d.get("invasiones_zona_critica", 0), d.get("energia_cerca_critica", 0)
        tears, tc = d.get("desgarros", 0), d.get("desgarros_junto_a_critica", 0)
        sb = d.get("sangrados", 0) - d.get("sangrados_coagulados", 0)
        s.update(alertas_criticas=inv, energia_cerca_critica=th, desgarros=tears, desgarros_junto_critica=tc,
                 sangrados_sin_coagular=sb, grasa_retirada_pct=d.get("grasa_retirada_pct", 0),
                 ganglios_expuestos=len(d.get("ganglios_expuestos", {})))
        pen += 12 * inv + 6 * th + 8 * tc + 2 * max(0, tears - tc) + 5 * sb
        ncvs, nkeep = d.get("ligaduras_antes_de_cvs", 0), d.get("grasa_preservar_avisos", 0)    # G5 / G7 (solo modos que los tienen)
        pen += float((cfg.get("cvs_gate") or {}).get("penalty", 10)) * ncvs + float(cfg.get("keep_fat_penalty", 5)) * nkeep
        expo = list((d.get("exposicion_ganglios") or {}).values())
        prog = 100 * float(np.mean(expo)) if expo else d.get("grasa_retirada_pct", 0)
        if "movilizacion_pct" in d and (nxt_cfg or d.get("pediculos_total", 0)):
            gastric = proc == "gastrectomia_distal"   # textos propios opcionales: tips_nodos / tips_movilizacion (p. ej. RAB)
            s["siguiente_anastomosis"] = nxt
            done, total = len(d.get("vasos_ligados", {})), d.get("pediculos_total", 0)
            s.update(pediculos_ligados=done, pediculos_total=total, movilizacion_pct=d["movilizacion_pct"])
            if expo:
                prog = 35 * done / max(1, total) + 0.4 * prog + 0.25 * d["movilizacion_pct"]
            else:   # G3: sin ganglios se renormalizan los pesos 35/25 -> 100 (antes el 40 % pasaba a "grasa retirada")
                prog = (35 * done / max(1, total) + 0.25 * d["movilizacion_pct"]) * 100 / 60
            if done < total:
                tips.append(f"Control vascular: completa los pedículos ({done}/{total}); energía sostenida 0,3 s lejos de estructuras críticas (APROXIMADO).")
            if expo and min(expo) < 0.6:
                tips.append(cfg.get("tips_nodos") or ("D2 JGCA distal: expón 1, 3, 4sb, 4d, 5, 6, 7, 8a, 9, 11p y 12a; protege páncreas y pedículo hepático." if gastric else "D2 JSCCR: expón los ganglios pericólicos e intermedios; D3/CME no se evalúa."))
            if d["movilizacion_pct"] < 90:
                tips.append(cfg.get("tips_movilizacion") or ("Movilización del epiplón mayor / gastrocólico (APROXIMADO): retira grasa superficial, protegiendo páncreas, pedículo hepático y colon/mesocolon." if gastric else "Movilización: retira la grasa superficial lateral en Toldt sin profundizar hacia uréter ni gonadales."))
            if nxt:   # G1: sin next_anastomosis no hay "siguiente" ni tip de reconstrucción
                tips.append("Reconstrucción en modo separado: " + nxt + ". Sin sección intestinal ni extracción de pieza simuladas.")
            elif cfg.get("nota_no_simulado"):
                tips.append(cfg["nota_no_simulado"])
            if "cvs" in d:                     # G5: línea propia en el resumen y el consejo más importante primero
                cv = d["cvs"] or {}
                s["cvs_linea"] = ("CVS lograda" + (f" ({cv['t']:.0f} s)" if cv.get("t") is not None else "") if cv.get("lograda") else "CVS NO lograda") \
                    + f" · intentos de ligar sin CVS (bloqueados) {ncvs}" + (f" · avisos de grasa a preservar {nkeep}" if "grasa_preservar_avisos" in d else "")
                if ncvs:
                    tips.insert(0, f"{ncvs} intento(s) de ligar sin CVS (bloqueados, error de seguridad): " + cfg.get("tips_cvs", "cumple los tres criterios de la CVS antes de ligar."))
            if nkeep:                          # G7
                tips.insert(1 if ncvs else 0, f"{nkeep} aviso(s) de grasa a preservar: " + cfg.get("tips_keep_fat", "no diseques en las zonas marcadas."))
        ex = d.get("escision")
        if ex:
            s.update(anillo_marcado_pct=ex["anillo_marcado_pct"], espesor_completo_pct=ex["espesor_completo_pct"],
                     margen_min_mm=ex["margen_lateral_min_mm"] if ex["margen_lateral_min_mm"] is not None else "", avisos_margen=ex["avisos_margen"])
            prog = 0.3 * ex["anillo_marcado_pct"] + 0.5 * ex["espesor_completo_pct"] + (20 if ex.get("pieza_liberada_s") else 0)
            pen += 8 * ex["avisos_margen"] + (10 if ex.get("margen_profundo_insuficiente") else 0)
            m = ex["margen_lateral_min_mm"]
            if m is not None and m < 10:
                tips.append(f"Margen mínimo {m:.0f} mm (< 10 mm): marca el anillo más lejos de la lesión antes de cortar.")
            if ex["espesor_completo_pct"] < 100 and ex["anillo_marcado_pct"] >= 100:
                tips.append("Profundiza hasta la grasa perirrectal en todo el anillo (espesor completo).")
            if "cierre" in ex:
                s["cierre_defecto_puntos"] = ex["cierre"].get("puntos", "")
        if inv:
            tips.append(f"{inv} invasión(es) de zona crítica: identifica y expón la estructura antes de usar la energía cerca.")
        if th:
            tips.append("Energía cerca de estructura crítica: separa con la pinza y usa toques cortos.")
        if tc:
            tips.append("Desgarro junto a estructura crítica: tracción más suave y contratracción con la otra mano.")
        if sb:
            tips.append(f"{sb} sangrado(s) sin coagular: coagula (pedal) antes de seguir.")
    else:
        per = d.get("por_punto", []); n, plan = d.get("puntos", 0), max(1, d.get("plan", 1))
        trans = sum(p["transmural"] for p in per); kn = d.get("nudo") or {}
        s.update(puntos=n, plan=plan, transmurales=trans, tension_max_N=d.get("tension_max_N", ""), aposicion_mm=d.get("aposicion_mm", ""),
                 nudo="-".join(map(str, kn.get("throws", []))) if kn else "", nudo_seguro="" if not kn else ("si" if kn.get("seguro") else "no"),
                 hilo_roto="si" if d.get("hilo_roto") else "no", alertas_criticas=d.get("cortes_por_tension", 0))
        prog = 100 * min(1.0, n / plan) * (0.8 + 0.2 * (1 if kn.get("seguro") else 0))
        pen += 6 * (n - trans) + 6 * d.get("cortes_por_tension", 0) + 15 * bool(d.get("hilo_roto")) + 4 * d.get("pared_posterior", 0) \
            + 4 * d.get("cabo_equivocado", 0) + (10 if kn and not kn.get("seguro") else 0)
        if n - trans:
            tips.append(f"{n - trans} punto(s) no transmurales: entra perpendicular a la pared y sal por la mucosa.")
        if d.get("cortes_por_tension"):
            tips.append("Corte del tejido por tensión: tracciona del hilo más suave y en el eje de la sutura.")
        if d.get("hilo_roto"):
            tips.append("Hilo roto: la tensión superó la resistencia del nudo (USP); reparte la tracción.")
        if kn and not kn.get("seguro"):
            tips.append("Nudo inseguro: usa nudo de cirujano 2-1-1 (tecla k).")
        if n < plan:
            tips.append(f"Completa los {plan} puntos del plan (llevas {n}).")
        sep = [p["separacion_mm"] for p in per if p["separacion_mm"]]
        if len(sep) >= 2 and np.std(sep) / np.mean(sep) > 0.3:
            tips.append("Separación entre puntos irregular: intenta 4-5 mm constantes.")
    pc = (rep.get("puerto") or {}).get("choques")
    if pc is not None:
        s["choques_puerto"] = pc; pen += 2 * pc
        if pc > 3:
            tips.append("Muchos choques en el puerto único: trabaja en planos distintos (óptica arriba, instrumentos abajo).")
    seg = max(0.0, 100.0 - pen); prog = float(np.clip(prog, 0, 100))
    s.update(seguridad=round(seg), progreso=round(prog), puntuacion=round(0.6 * seg + 0.4 * prog))
    _levels(s, proc, cfg, d if "diseccion_3d" in rep else {}, history)
    if not tips:
        tips.append("Sin errores relevantes: repite buscando menor tiempo." if prog >= 80 else "Sesión segura: sigue avanzando en la tarea.")
    s["consejos"] = tips
    s["lineas"] = _lines(s, rep)
    return s


def _levels(s, proc, cfg, d, history):
    """Nivel, % por ganglio, movilizacion, umbral y 'Siguiente recomendado' (columnas nuevas del CSV)."""
    from . import niveles
    s["nivel"] = cfg.get("nivel", "")
    expo = d.get("exposicion_ganglios") or {}
    if expo:
        pct = {k: int(round(100 * float(v))) for k, v in expo.items()}
        s["ganglios_pct"] = "|".join(f"{k}={v}" for k, v in pct.items())   # ';' es el separador del CSV
        s["ganglios_min_pct"] = min(pct.values())
    if s["nivel"] == "":
        return
    ok, motivo = niveles.meets_threshold(s, d)
    s["cumple_umbral"] = "si" if ok else "no"
    s["siguiente_recomendado_id"], s["siguiente_recomendado"] = niveles.recommend(proc, ok, motivo, history)


def _lines(s, rep):
    L = [f"RESUMEN · {rep.get('titulo') or s['procedimiento']} · {s['duracion_s']} s",
         f"Puntuación orientativa {s['puntuacion']}/100   (seguridad {s['seguridad']} · progreso {s['progreso']})   APROXIMADO"]
    if "diseccion_3d" in rep:
        L.append(f"Alertas críticas {s['alertas_criticas']} · energía cerca {s['energia_cerca_critica']} · desgarros {s['desgarros']} · sangrados sin coagular {s['sangrados_sin_coagular']}")
        if s["anillo_marcado_pct"] != "":
            L.append(f"Anillo {s['anillo_marcado_pct']}% · espesor completo {s['espesor_completo_pct']}% · margen mín {s['margen_min_mm'] or '-'} mm · avisos {s['avisos_margen']}")
        elif "pediculos_ligados" in s:
            gang = f" · ganglios expuestos {s['ganglios_expuestos']}" if (rep.get("diseccion_3d") or {}).get("exposicion_ganglios") else ""
            L.append(f"Pedículos {s['pediculos_ligados']}/{s['pediculos_total']}{gang} · movilización {s['movilizacion_pct']}% (APROXIMADO)")
            if s.get("cvs_linea"):
                L.append(s["cvs_linea"] + " (APROXIMADO)")
            if s.get("siguiente_anastomosis"):
                L.append("Siguiente: " + s["siguiente_anastomosis"])
        else:
            L.append(f"Grasa retirada {s['grasa_retirada_pct']}% · ganglios expuestos {s['ganglios_expuestos']}")
    else:
        L.append(f"Puntos {s['puntos']}/{s['plan']} (transmurales {s['transmurales']}) · tensión máx {s['tension_max_N']} N · aposición {s['aposicion_mm']} mm")
        L.append(f"Nudo {s['nudo'] or '-'} · seguro: {s['nudo_seguro'] or '-'} · hilo roto: {s['hilo_roto']}")
    if s["choques_puerto"] != "":
        L.append(f"Choques en el puerto: {s['choques_puerto']}")
    if s.get("siguiente_recomendado"):
        L.append(s["siguiente_recomendado"] + "  (recomienda, no bloquea)")
    L += ["Consejos:"] + ["  · " + t for t in s["consejos"][:4]]
    L.append("Guardado en sessions/progreso.csv · cualquier tecla = cerrar")
    return L


def _fmt(v):
    return str(v).replace(".", ",") if isinstance(v, float) else ("" if v is None else str(v))


def _header(path):
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return next(csv.reader(f, delimiter=";"), None)
    except (OSError, UnicodeDecodeError, csv.Error):
        return None


def _upgrade_csv(path, old):
    """progreso.csv de una version anterior cuya cabecera es un PREFIJO de COLUMNS: se reescribe con la cabecera nueva
    (filas antiguas con las columnas nuevas vacias) en un temporal privado del mismo directorio y os.replace."""
    from endotrainer.core.storage import private_open
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))[1:]
    tmp = path + ".nuevo"
    if os.path.exists(tmp):
        os.unlink(tmp)
    with private_open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";"); w.writerow(COLUMNS)
        for r in rows:
            w.writerow(r + [""] * (len(COLUMNS) - len(r)))
    os.replace(tmp, path)


def append_csv(summary, path=os.path.join("sessions", "progreso.csv")):
    """Anade una fila. Archivo de una version anterior: si su cabecera es prefijo de COLUMNS se actualiza la cabecera;
    si es otra cabecera, la fila se escribe con ESA cabecera (por nombre) para no descolocar columnas."""
    from endotrainer.core.storage import private_dir, private_open
    private_dir(os.path.dirname(path) or ".")
    new = not os.path.exists(path)
    cols = COLUMNS
    if not new:
        old = _header(path)
        if old and old != COLUMNS:
            if COLUMNS[:len(old)] == old:
                _upgrade_csv(path, old)
            else:
                cols = old
    with private_open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(COLUMNS)
        w.writerow([_fmt(summary.get(c, "")) for c in cols])
    return path


def render_summary(img, summary):
    import cv2
    from endotrainer.setup_wizard import _text
    out = (img * 0.35).astype(img.dtype) if img is not None else None
    if out is None:
        out = np.zeros((720, 1280, 3), np.uint8)
    return _text(out, summary["lineas"], org=(40, 40), size=max(18, out.shape[0] // 34))
