"""Resumen pedagogico de una sesion 3D: metricas planas, puntuacion orientativa 0-100 (APROXIMADA, no validada) y
consejos en espanol; se anade a sessions/progreso.csv (Excel en espanol: separador ';' y coma decimal, UTF-8 BOM)."""
import csv, os, re
import numpy as np

from .textsafe import _FORMULA_PREFIXES, _first_significant_char, clean_alumno

COLUMNS = ["fecha", "procedimiento", "duracion_s", "puntuacion", "seguridad", "progreso", "alertas_criticas", "energia_cerca_critica",
           "desgarros", "desgarros_junto_critica", "sangrados_sin_coagular", "grasa_retirada_pct", "ganglios_expuestos",
           "anillo_marcado_pct", "espesor_completo_pct", "margen_min_mm", "avisos_margen", "cierre_defecto_puntos",
           "puntos", "plan", "transmurales", "tension_max_N", "aposicion_mm", "nudo", "nudo_seguro", "hilo_roto",
           "choques_puerto", "backend", "preset", "fps",
           # jerarquia + alumno: al FINAL para que los progreso.csv antiguos se actualicen sin descolocar columnas.
           # No se inicializan en el resumen: pediculos_* y movilizacion_pct solo existen en los modos que los tienen.
           "nivel", "pediculos_ligados", "pediculos_total", "movilizacion_pct", "ganglios_pct", "ganglios_min_pct",
           "cumple_umbral", "siguiente_recomendado", "alumno",
           # 1.3.51: metricas uniformes, tambien AL FINAL (peso 0 en los procedimientos: no cambian la puntuacion)
           "economia_izq_cm", "economia_der_cm", "colisiones_pinzas", "tension_excesiva_eventos", "tension_excesiva_s",
           "fuera_campo_eventos", "fuera_campo_s", "penalizacion_uniforme",
           # 1.3.53: Bloque C (dianas, anillos, flexion excesiva, anatomia AR, grapados), tambien AL FINAL
           "dianas_limpias", "anillos_colocados", "flexion_excesiva_eventos", "anatomia_aciertos", "anatomia_errores",
           "grapados",
           # 1.3.62: Bloque D (orden de la spec de Phys), tambien AL FINAL
           "sangre_ml", "sangrado_control_s", "sellados_bipolares", "cortes_sangrantes_proc", "grapado_espera_s",
           "contratraccion_pct", "succion_ml", "vesicula_perforaciones",
           # 1.3.64: penalizaciones P1 de Anat (colecistectomia con contexto y vaso_proc), tambien AL FINAL
           "p1_puntos", "p1_sellos_prohibidos", "p1_clips_fuera_zona", "p1_clips_insuficientes", "p1_cortes_fuera_zona",
           "p1_fugas_biliares",
           # 1.3.68 (2): corte a < 2 mm de un clip (-3, aprobado por Oswaldo), tambien AL FINAL
           "p1_cortes_cerca_clip"]
LEVEL_COLUMNS = COLUMNS[COLUMNS.index("nivel"):]


def fmt_tiempo(seg):
    """1.3.45: cronometro de sesion: mm:ss, h:mm:ss a partir de una hora (segundos truncados, como un reloj)."""
    try:
        t = max(0, int(float(seg or 0)))
    except (TypeError, ValueError):
        t = 0
    h, r = divmod(t, 3600); m, x = divmod(r, 60)
    return f"{h}:{m:02d}:{x:02d}" if h else f"{m:02d}:{x:02d}"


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
        pen += 12 * inv + energia_critica_penalizacion(d, cfg) + 8 * tc + 2 * max(0, tears - tc) + 5 * sb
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
            vp_on = isinstance(d.get("vasos_proc"), dict) and not d["vasos_proc"].get("legacy", True)   # 1.3.71: con vaso_proc hay clips y corte
            if done < total:
                if vp_on:
                    tips.append(f"Control vascular: completa los pedículos ({done}/{total}); tras la CVS, coloca al menos 2 clips proximales y corta en la zona de corte, lejos de estructuras críticas (APROXIMADO).")
                else:
                    tips.append(f"Control vascular: completa los pedículos ({done}/{total}); energía sostenida 0,3 s lejos de estructuras críticas (APROXIMADO).")
            if expo and min(expo) < 0.6:
                tips.append(cfg.get("tips_nodos") or ("D2 JGCA distal: expón 1, 3, 4sb, 4d, 5, 6, 7, 8a, 9, 11p y 12a; protege páncreas y pedículo hepático." if gastric else "D2 JSCCR: expón los ganglios pericólicos e intermedios; D3/CME no se evalúa."))
            if d["movilizacion_pct"] < 90:
                tips.append(cfg.get("tips_movilizacion") or ("Movilización del epiplón mayor / gastrocólico (APROXIMADO): retira grasa superficial, protegiendo páncreas, pedículo hepático y colon/mesocolon." if gastric else "Movilización: retira la grasa superficial lateral en Toldt sin profundizar hacia uréter ni gonadales."))
            if nxt:   # G1: sin next_anastomosis no hay "siguiente" ni tip de reconstrucción
                tips.append("Reconstrucción en modo separado: " + nxt + ". Sin sección intestinal ni extracción de pieza simuladas.")
            elif vp_on and cfg.get("nota_no_simulado_vaso_proc"):
                tips.append(cfg["nota_no_simulado_vaso_proc"])     # 1.3.71: sin "no se simulan clips ni seccion" (vaso_proc si los simula)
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
        cx_ = d.get("contexto")
        if cx_:                                # 1.3.44: contexto anatomico encendido (si no, ni la clave existe)
            pctx, s["contexto_linea"], ctips = contexto_penalizacion(cx_)
            pen += pctx; tips.extend(ctips)
            if d.get("vasos_proc"):                 # 1.3.64 (Anat P1): clips, sellos y cortes de vaso_proc
                p1, c1, t1 = p1_penalizacion(d["vasos_proc"])
                pen += p1; tips.extend(t1); s.update(c1)
                if p1:
                    s["contexto_linea"] += f" · técnica de clips/cortes −{p1:g}"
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
    ves_ = d.get("vesicula") if isinstance(d, dict) else None
    if ves_ and int(ves_.get("perforaciones") or 0) > 0:      # 1.3.67 (Oswaldo): perforacion de la vesicula = -5 en seguridad, como la fuga biliar P1
        pv, nv = vesicula_penalizacion(int(ves_["perforaciones"]), d)
        if nv:
            pen += pv
            tips.append(f"{nv} perforacion(es) de la vesicula con fuga de bilis: diseca el lecho con la energia lejos de la pared vesicular.")
    pc = (rep.get("puerto") or {}).get("choques")
    if pc is not None:
        s["choques_puerto"] = pc; pen += 2 * pc
        if pc > 3:
            tips.append("Muchos choques en el puerto único: trabaja en planos distintos (óptica arriba, instrumentos abajo).")
    seg = max(0.0, 100.0 - pen); prog = float(np.clip(prog, 0, 100))
    s.update(seguridad=round(seg), progreso=round(prog), puntuacion=round(0.6 * seg + 0.4 * prog))
    s["alumno"] = clean_alumno(rep.get("alumno") or "")
    if rep.get("metricas_uniformes"):          # 1.3.51: solo columnas (peso 0 en procedimientos legacy)
        from .metricas_uniformes import fila
        s.update(fila(rep))
    _levels(s, proc, cfg, d if "diseccion_3d" in rep else {}, history)
    if not tips:
        tips.append("Sin errores relevantes: repite buscando menor tiempo." if prog >= 80 else "Sesión segura: sigue avanzando en la tarea.")
    s["consejos"] = tips
    s["_titulo"] = rep.get("titulo") or proc
    s["tiempo"] = fmt_tiempo(s["duracion_s"])     # 1.3.45: mismo valor que duracion_s (tarjeta y HUD)
    s["lineas"] = _lines(s, rep)
    return s


def energia_critica_penalizacion(d, cfg):
    """6 por aviso de energia cerca de una critica; 1.3.45: peso por tipo de critica si el procedimiento trae
    energia_cerca_critica_pesos (colecistectomia: intestino 12, coherente con la energia sobre viscera hueca)."""
    th = d.get("energia_cerca_critica", 0); pesos = cfg.get("energia_cerca_critica_pesos") or {}
    por = d.get("energia_cerca_critica_por_tipo") or {}
    if not pesos or not por:
        return 6 * th
    extra = sum((float(pesos.get(k, 6)) - 6) * n for k, n in por.items())
    return 6 * th + extra


def contexto_penalizacion(cx):
    """1.3.44: penalizacion por los organos de contexto (pesos de shared/sim3d_contexto.json, aprobados el 22 nov 2026).
    Devuelve (puntos, linea del resumen, consejos). El contacto suave no puntua; los suprimidos (manda la regla de las
    criticas) tampoco."""
    from .contexto import datos
    from .contexto_contacto import contacto_cfg
    pz = contacto_cfg(datos())["penalizaciones"]
    les, en = cx.get("lesiones_por_clase") or {}, cx.get("energia_por_clase") or {}
    pts = float(sum(pz["lesion"].get(c, 0) * n for c, n in les.items()) + sum(pz["energia"].get(c, 0) * n for c, n in en.items()))
    nl, ne = sum(les.values()), sum(en.values())
    linea = (f"Contexto: lesiones {nl} · energía sobre órganos {ne} · contactos {sum((cx.get('contactos') or {}).values())}"
             f" · −{pts:g} puntos de seguridad")
    tips = []
    if en:
        org = ", ".join(k.split(":")[0].split(" (")[0] for k in (cx.get("energia") or {}))
        tips.append(f"Energía sobre {org}: activa la energía solo con la punta en el tejido a disecar (lesión térmica de víscera).")
    if les:
        org = ", ".join(k.split(":")[0].split(" (")[0] for k in (cx.get("lesiones") or {}))
        tips.append(f"Presión excesiva sobre {org}: separa con la pinza abierta y sin empujar la punta contra el órgano.")
    return pts, linea, tips


def p1_penalizacion(vp, pz=None):
    """1.3.64 (Anat P1, aprobado por Oswaldo): penalizacion por la tecnica de clips/sellos/cortes de vaso_proc.report().
    Cada sello puntua UNA vez (energia sobre el conducto = sello prohibido, aunque ademas toque la zona prohibida) y el corte
    sin clips proximales no se suma a un vaso que ya tiene un sello prohibido. Pesos en contexto_cfg.penalizaciones_p1.
    Devuelve (puntos, columnas del CSV, consejos)."""
    if pz is None:
        from .contexto import datos
        pz = (datos().get("contexto_cfg") or {}).get("penalizaciones_p1") or {}
    g = lambda k, d_=0.0: float(pz.get(k, d_))
    sellos, cortes = vp.get("sellos") or [], vp.get("cortes") or []
    pts = 0.0; prohib = fuera = insuf = cfuera = fugas = 0; vasos_prohib = set(); tips = []
    for sl in sellos:
        zona, bil, energia = sl.get("zona"), bool(sl.get("biliar")), sl.get("como") != "clip"
        if bil and energia:                                  # bipolar en el conducto = sello prohibido (una sola vez)
            pts += g("sello_prohibido_conducto"); prohib += 1; vasos_prohib.add(sl.get("vaso"))
        elif zona == "prohibida":
            pts += g("sello_prohibido_conducto" if bil else "sello_prohibido_arteria"); prohib += 1; vasos_prohib.add(sl.get("vaso"))
        elif zona == "fuera":
            fuera += 1
    pts += min(fuera * g("clip_fuera_zona"), g("clip_fuera_zona_max", 3.0))
    cerca = 0                                                # 1.3.68 (2) (Oswaldo): corte pegado a un clip, -3 por defecto
    def _cerca_de_clip(ct):
        if not (ct.get("limpio") and ct.get("s_mm") is not None):
            return False
        s_ = float(ct["s_mm"])
        ds = [max(float(q.get("a_mm", q.get("s_mm", 1e9))) - s_, s_ - float(q.get("b_mm", q.get("s_mm", -1e9))), 0.0)
              for q in sellos if q.get("vaso") == ct.get("vaso") and (q.get("a_mm") is not None or q.get("s_mm") is not None)]
        return bool(ds) and min(ds) < g("corte_cerca_clip_mm", 2.0)
    for ct in cortes:
        otra = False                                         # el corte ya penalizado por otra regla de corte no suma el -3 (sin doble conteo)
        if ct.get("fuga") or (ct.get("biliar") and not ct.get("limpio")):
            pts += g("fuga_biliar"); fugas += 1; otra = True
        elif ct.get("limpio") and not ct.get("proximales_ok", True) and ct.get("vaso") not in vasos_prohib:
            pts += g("clips_proximales_insuficientes"); insuf += 1; otra = True
        if ct.get("zona") not in (None, "corte"):
            pts += g("corte_fuera_zona"); cfuera += 1; otra = True
        if g("corte_cerca_clip") > 0 and not otra and _cerca_de_clip(ct):
            pts += g("corte_cerca_clip"); cerca += 1
    if prohib:
        tips.append(f"{prohib} sello(s)/clip(s) en zona prohibida o con energía sobre el conducto cístico: clipa el conducto lejos del colédoco, no uses bipolar.")
    if insuf:
        tips.append("Corte sin dos clips proximales válidos: pon un clip en cada zona proximal (≥ 2 mm entre ellos) antes de cortar.")
    if cfuera:
        tips.append(f"{cfuera} corte(s) fuera de la zona de corte: corta entre los clips proximales y el distal.")
    if fugas:
        tips.append("Conducto cortado sin clipar: fuga biliar. Clipa antes de cortar.")
    if cerca:
        tips.append(f"{cerca} corte(s) a menos de {g('corte_cerca_clip_mm', 2.0):g} mm de un clip: deja un muñón de 2-4 mm más allá del clip proximal.")
    cols = {"p1_puntos": round(pts, 1), "p1_sellos_prohibidos": prohib, "p1_clips_fuera_zona": fuera,
            "p1_clips_insuficientes": insuf, "p1_cortes_fuera_zona": cfuera, "p1_fugas_biliares": fugas}
    cols["p1_cortes_cerca_clip"] = cerca                     # 1.3.68 (2): al final (0 con el peso 0)
    return pts, cols, tips


def vesicula_penalizacion(n_perf, d, pz=None):
    """1.3.67 (decision de Oswaldo): cada perforacion de la vesicula resta fuga_biliar puntos de seguridad (-5, el mismo peso que la
    fuga biliar P1 de Anat). Sin doble conteo: una perforacion que ADEMAS disparo el evento de fuga biliar (evento
    vesicula_perforada con fuga_biliar = true, o un evento vaso_fuga_biliar / fuga_biliar a <= 1 s de la perforacion, con P1 activo, que P1 ya
    conto) se penaliza UNA sola vez. Devuelve (puntos, perforaciones penalizadas)."""
    if pz is None:
        from .contexto import datos
        pz = (datos().get("contexto_cfg") or {}).get("penalizaciones_p1") or {}
    evs = (d.get("eventos") or []) if isinstance(d, dict) else []
    perf = [e for e in evs if e.get("tipo") == "vesicula_perforada"]
    leaks = [e for e in evs if e.get("tipo") in ("vaso_fuga_biliar", "fuga_biliar")]
    dup = sum(1 for e in perf if e.get("fuga_biliar"))
    if leaks and d.get("contexto") is not None and d.get("vasos_proc") is not None:     # fuga biliar P1 ya contada: emparejar por cercania temporal
        usados = set()
        for e in perf:
            if e.get("fuga_biliar"):
                continue
            for k, l in enumerate(leaks):
                if k not in usados and abs(float(l.get("t", -1e9)) - float(e.get("t", 1e9))) <= 1.0:
                    usados.add(k); dup += 1; break
    dup = min(dup, int(n_perf))
    n = max(0, int(n_perf) - dup)
    return n * float(pz.get("fuga_biliar", 5.0)), n


def _levels(s, proc, cfg, d, history):
    """Nivel, % por ganglio, movilizacion, umbral y 'Siguiente recomendado' (columnas nuevas del CSV)."""
    from . import niveles
    s["alumno"] = (s.get("alumno") or "")
    history = niveles.filter_history(history, s["alumno"])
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
    L = [f"RESUMEN · {rep.get('titulo') or s['procedimiento']} · tiempo {s.get('tiempo') or fmt_tiempo(s['duracion_s'])} ({s['duracion_s']} s)",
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
    if s.get("contexto_linea"):
        L.append(s["contexto_linea"] + " (APROXIMADO)")
    if s["choques_puerto"] != "":
        L.append(f"Choques en el puerto: {s['choques_puerto']}")
    if s.get("siguiente_recomendado"):
        L.append(s["siguiente_recomendado"] + "  (recomienda, no bloquea)")
    L += ["Consejos:"] + ["  · " + t for t in s["consejos"][:4]]
    L.append("Guardado en sessions/progreso.csv · " + " · ".join(f"{k} = {v}" for k, v, _ in summary_actions(s)))
    return L


def verdict(s):
    """('APROBADO' | 'REPETIR' | '', color BGR) a partir de cumple_umbral (vacio si el modo no tiene nivel)."""
    c = s.get("cumple_umbral")
    if c == "si":
        return "APROBADO · cumple el umbral", (80, 200, 80)
    if c == "no":
        return "REPETIR · aún no cumple el umbral", (40, 160, 255)
    return "", (200, 200, 200)


def summary_actions(s):
    """Acciones explicitas de la tarjeta final: [(tecla, texto, accion)]. accion: 'next' | 'repeat' | 'close'."""
    acts = []
    nid = s.get("siguiente_recomendado_id")
    if nid and nid != s.get("procedimiento"):
        acts.append(("N", f"siguiente recomendado ({nid})", "next"))
    acts.append(("R", "repetir", "repeat"))
    acts.append(("Q/Esc", "cerrar", "close"))
    return acts


# Teclas de la tarjeta final (cv2.waitKey & 0xFF): cualquier otra tecla se ignora.
SUMMARY_KEYS = {ord("n"): "next", ord("N"): "next", 13: "next", ord("r"): "repeat", ord("R"): "repeat",
                ord("q"): "close", ord("Q"): "close", 27: "close"}


def summary_key_action(key, s):
    """Accion para una tecla en la tarjeta final, o None si se ignora (no 'cualquier tecla cierra')."""
    a = SUMMARY_KEYS.get(key)
    if a == "next" and not any(x[2] == "next" for x in summary_actions(s)):
        return None
    return a


def _fmt(v):
    """Celda de progreso.csv: coma decimal en floats; en texto, se antepone ' si parece fórmula.

    El prefijo se decide con _first_significant_char: salta isspace()/Z*/Cf, pero
    evalúa tab y CR antes de saltarlos (son prefijos peligrosos).
    """
    if isinstance(v, float):
        return str(v).replace(".", ",")
    if v is None:
        return ""
    s = str(v)
    if isinstance(v, str) and s and _first_significant_char(s) in _FORMULA_PREFIXES:
        return "'" + s
    return s


# Número estricto de celda CSV: signo opcional, dígitos, decimal opcional (coma o punto),
# exponente opcional. Sin strip (un espacio alrededor ya no es número) y sin nan/inf/1_000.
_NUMERIC_CELL_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?$")


def _is_numeric_cell(s):
    """True si la celda (ya como texto de CSV) es un número, p. ej. -3,5 / -1.25 / 88.

    Usado al migrar filas antiguas: esos valores no deben recibir comilla anti-fórmula.
    No acepta nan, inf, 1_000 ni celdas con espacios alrededor.
    """
    return isinstance(s, str) and _NUMERIC_CELL_RE.fullmatch(s) is not None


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
            padded = r + [""] * (len(COLUMNS) - len(r))
            w.writerow([c if _is_numeric_cell(c) else _fmt(c) for c in padded])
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
    """Tarjeta de debrief a pantalla completa: tapa el HUD de la sesion (fondo casi opaco), puntuacion grande,
    seguridad vs progreso, veredicto (cumple_umbral), 3-4 consejos y acciones con teclas explicitas."""
    import cv2
    h, w = (img.shape[:2] if img is not None else (720, 1280))
    base = np.zeros((h, w, 3), np.uint8)
    if img is not None:
        base = (cv2.GaussianBlur(img, (0, 0), 9) * 0.12).astype(np.uint8)   # el HUD previo queda ilegible
    out = base
    s = summary; k = h / 720.0
    sc = lambda v: max(1, int(round(v * k)))
    card = (sc(60), sc(40), w - sc(60), h - sc(40))
    cv2.rectangle(out, card[:2], card[2:], (28, 26, 24), -1)
    cv2.rectangle(out, card[:2], card[2:], (90, 90, 90), 2)
    vtxt, vcol = verdict(s)
    cv2.rectangle(out, card[:2], (card[2], card[1] + sc(8)), vcol, -1)
    try:
        from PIL import Image, ImageDraw
        from endotrainer.core.drawing import _font
        im = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
        F = lambda z, b=False: _font(max(10, int(z * k)), b)
        rgb = lambda c: (c[2], c[1], c[0])
        x = card[0] + sc(40); y = card[1] + sc(28)
        title = (f"RESUMEN · {s.get('_titulo') or s.get('procedimiento', '')} · tiempo "
                 f"{s.get('tiempo') or fmt_tiempo(s.get('duracion_s', 0))} ({s.get('duracion_s', '')} s)")
        d.text((x, y), title, font=F(24, True), fill=(240, 240, 240)); y += sc(46)
        d.text((x, y), f"{s.get('puntuacion', 0)}", font=F(96, True), fill=(255, 255, 255))
        sw = d.textlength(f"{s.get('puntuacion', 0)}", font=F(96, True))
        d.text((x + sw + sc(8), y + sc(60)), "/100", font=F(22, True), fill=(190, 190, 190))
        bx = x + sw + sc(90); by = y + sc(14)
        for lab, val, col in (("Seguridad", s.get("seguridad", 0), (80, 200, 255)), ("Progreso", s.get("progreso", 0), (120, 220, 120))):
            d.text((bx, by), f"{lab} {val}", font=F(18, True), fill=(230, 230, 230))
            bw = sc(260); x0b = bx + sc(150)
            d.rectangle([x0b, by + sc(4), x0b + bw, by + sc(20)], fill=(60, 60, 60))
            d.rectangle([x0b, by + sc(4), x0b + int(bw * max(0, min(100, float(val or 0))) / 100), by + sc(20)], fill=(col[2], col[1], col[0]))
            by += sc(26)
        y += sc(112)
        d.text((x, y), "Puntuación orientativa (APROXIMADO, no validada) · 60 % seguridad + 40 % progreso", font=F(15), fill=(170, 170, 170)); y += sc(32)
        if vtxt:
            d.text((x, y), vtxt, font=F(26, True), fill=rgb(vcol)); y += sc(40)
        if s.get("siguiente_recomendado"):
            d.text((x, y), s["siguiente_recomendado"] + "  (recomienda, no bloquea)", font=F(17), fill=(210, 210, 210)); y += sc(32)
        d.text((x, y), "Consejos", font=F(20, True), fill=(240, 240, 240)); y += sc(30)
        maxw = card[2] - x - sc(40)
        for tip in (s.get("consejos") or [])[:4]:
            words, line = tip.split(), "·"
            for wd in words:
                cand = line + " " + wd
                if d.textlength(cand, font=F(17)) > maxw:
                    d.text((x, y), line, font=F(17), fill=(220, 220, 220)); y += sc(24); line = "  " + wd
                else:
                    line = cand
            d.text((x, y), line, font=F(17), fill=(220, 220, 220)); y += sc(28)
        # acciones
        ay = card[3] - sc(64); ax = x
        for key, txt, _ in summary_actions(s):
            lab = f"[{key}] {txt}"
            tw = d.textlength(lab, font=F(19, True))
            d.rounded_rectangle([ax - sc(10), ay - sc(8), ax + tw + sc(10), ay + sc(30)], radius=sc(8), fill=(55, 60, 70))
            d.text((ax, ay), lab, font=F(19, True), fill=(255, 255, 255)); ax += int(tw) + sc(36)
        d.text((x, card[3] - sc(22)), "Guardado en sessions/progreso.csv", font=F(13), fill=(150, 150, 150))
        out[:] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception:
        from endotrainer.setup_wizard import _text
        _text(out, summary["lineas"], org=(card[0] + 20, card[1] + 30), size=max(18, h // 34), box=False)
    return out
