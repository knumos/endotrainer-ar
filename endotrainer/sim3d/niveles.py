"""Jerarquía de procedimientos N0-N4 (solo lectura, sin taichi). La progresión RECOMIENDA y no bloquea ningún modo.
Los datos viven en shared/endotrainer_data.json: campo `nivel` de cada procedimiento + bloque `sim3d_gpu.niveles`."""
from endotrainer import shared

from .textsafe import clean_alumno


def _g():
    return shared.data()["sim3d_gpu"]


def levels():
    """[(nivel, nombre, [(tecla, id, título), ...]), ...] ordenado por nivel; dentro de cada nivel, orden del JSON."""
    g = _g(); meta = g.get("niveles", {}); names = meta.get("nombres", {}); menu = meta.get("menu", {})
    out = {}
    for pid, p in g.get("procedures", {}).items():
        if not isinstance(p, dict) or "nivel" not in p:
            continue
        out.setdefault(int(p["nivel"]), []).append((menu.get(pid, "-"), pid, p.get("title", pid)))
    return [(n, names.get(str(n), f"N{n}"), out[n]) for n in sorted(out)]


def level_of(procedure):
    p = _g().get("procedures", {}).get(procedure, {})
    return p.get("nivel") if isinstance(p, dict) else None


def format_levels():
    meta = _g().get("niveles", {}); pr = meta.get("progresion", {})
    L = ["Endotrainer 3D · jerarquía de procedimientos (recomienda, no bloquea)"]
    for n, name, modes in levels():
        L.append(f"== {name} ==")
        L += [f"   {k}  {pid}: {t}" for k, pid, t in modes]
    if pr:
        L.append(f"Subir de nivel: {pr.get('sesiones_consecutivas', 2)} sesiones consecutivas con exposición ≥"
                 f"{100 * pr.get('umbral_exposicion_ganglio', 0.6):.0f} % por ganglio y movilización ≥{pr.get('umbral_movilizacion_pct', 90)} %"
                 + (" (bloquea)" if pr.get("bloquea") else " (solo recomendación)"))
    return L


# ---------------------------------------------------------------- EndoBot: etiqueta del HUD, umbral y "siguiente recomendado"
def level_label(procedure):
    """Etiqueta corta del HUD: 'Nivel 1 · Procedimientos básicos benignos' (vacía si el modo no tiene nivel)."""
    n = level_of(procedure)
    if n is None:
        return ""
    name = _g().get("niveles", {}).get("nombres", {}).get(str(n), f"N{n}")
    return f"Nivel {n} · " + (name.split(" ", 1)[1] if name.startswith(f"N{n} ") else name)


def _chain_children():
    """Ids que son la anastomosis de otro modo (next_anastomosis): se recomiendan justo después de su resección madre."""
    out = {}
    for pid, p in _g().get("procedures", {}).items():
        if isinstance(p, dict) and isinstance(p.get("next_anastomosis"), dict) and p["next_anastomosis"].get("mode"):
            out[p["next_anastomosis"]["mode"]] = pid
    return out


def route():
    """Ruta recomendada: niveles en orden y, dentro de cada nivel, el orden del JSON; cada anastomosis tras su madre."""
    kids = _chain_children(); parent_of_kid = {v: k for k, v in kids.items()}
    out = []
    for _, _, modes in levels():
        for _, pid, _ in modes:
            if pid in kids:                   # la anastomosis va detrás de su madre
                continue
            out.append(pid)
            if pid in parent_of_kid:
                out.append(parent_of_kid[pid])
    for kid in kids:                          # anastomosis cuya madre no tiene nivel (no debería pasar)
        if kid not in out and level_of(kid) is not None:
            out.append(kid)
    return out


def meets_threshold(summary, d=None):
    """¿La sesión cumple el umbral de progresión aprobado? -> (True/False, motivo).
    Umbrales actuales para todos los niveles (Oswaldo, 10/11/2026): exposición >= 60 % en CADA ganglio, movilización
    >= 90 % y todos los pedículos ligados donde el modo los tiene. Modos sin ganglios ni movilización (sutura, TAMIS):
    progreso >= 80 (el mismo corte que ya usa el resumen para 'Sin errores relevantes'). APROXIMADO."""
    pr = _g().get("niveles", {}).get("progresion", {})
    ug = float(pr.get("umbral_exposicion_ganglio", 0.6)); um = float(pr.get("umbral_movilizacion_pct", 90))
    d = d or {}; faltan = []
    expo = d.get("exposicion_ganglios") or {}
    if expo:
        bajos = [k for k, v in expo.items() if float(v) < ug]
        if bajos:
            faltan.append(f"{len(bajos)} ganglio(s) < {100 * ug:.0f} %")
    total = summary.get("pediculos_total")
    if total not in ("", None) and int(total) > 0 and int(summary.get("pediculos_ligados") or 0) < int(total):
        faltan.append(f"pedículos {summary.get('pediculos_ligados', 0)}/{total}")
    mob = summary.get("movilizacion_pct")
    if mob not in ("", None) and float(mob) < um:
        faltan.append(f"movilización {float(mob):.0f} % < {um:.0f} %")
    if not expo and mob in ("", None):
        p = float(summary.get("progreso") or 0)
        if p < 80:
            faltan.append(f"progreso {p:.0f} < 80")
    return (not faltan), ", ".join(faltan)


def filter_history(history, alumno=None):
    """Si alumno tiene nombre, solo sus filas; si está vacío, todo el historial (CSV antiguos sin columna).

    Se compara con clean_alumno a ambos lados para que casen grafías equivalentes
    (p. ej. '-ana' / 'ana', 'ana rios,' / 'ana rios').
    """
    if not history:
        return []
    name = clean_alumno(alumno or "")
    if not name:
        return list(history)
    return [r for r in history if clean_alumno(r.get("alumno") or "") == name]


def _consecutive_ok(procedure, history):
    """Sesiones seguidas MÁS RECIENTES de este modo que cumplieron el umbral (filas de progreso.csv; las antiguas sin la
    columna cumple_umbral cortan la racha)."""
    n = 0
    for row in reversed([r for r in (history or []) if r.get("procedimiento") == procedure]):
        if row.get("cumple_umbral") != "si":
            break
        n += 1
    return n


def recommend(procedure, ok, motivo="", history=None, include_current=True):
    """Texto 'Siguiente recomendado' (recomienda, no bloquea) -> (id recomendado, texto).
    - no cumple: repetir el modo (con lo que falta);
    - cumple pero con menos de N sesiones seguidas: repetir (k/N);
    - cumple N seguidas (contando esta): siguiente de la ruta; la anastomosis de un modo va justo después de él."""
    meta = _g().get("niveles", {}); menu = meta.get("menu", {}); need = int(meta.get("progresion", {}).get("sesiones_consecutivas", 2))
    tag = lambda pid: f"{pid} (menú {menu.get(pid, '-')})"
    if level_of(procedure) is None:
        return "", ""
    if not ok:
        return procedure, f"Siguiente recomendado: repetir {tag(procedure)}" + (f" — falta: {motivo}" if motivo else "")
    k = consecutive_ok(procedure, history) + (1 if include_current else 0)
    if k < need:
        return procedure, f"Siguiente recomendado: repetir {tag(procedure)} ({k}/{need} sesiones seguidas con el umbral)"
    r = route()
    if procedure not in r or r.index(procedure) == len(r) - 1:
        return "", "Siguiente recomendado: jerarquía completa; repite los modos con menor puntuación"
    nxt = r[r.index(procedure) + 1]; n = level_of(nxt)
    sube = " · sube de nivel" if n is not None and n > (level_of(procedure) or 0) else ""
    return nxt, f"Siguiente recomendado: {tag(nxt)} · {level_label(nxt)}{sube}"


def consecutive_ok(procedure, history):
    """Racha actual (sesiones ya registradas) de un modo que cumplen el umbral."""
    return _consecutive_ok(procedure, history)


def recommend_from_history(history, alumno=None):
    """Siguiente recomendado a partir del historial YA guardado (menú / Mi progreso; no suma la sesión en curso)."""
    h = filter_history(history, alumno)
    if not h:
        r = route(); pid = r[0] if r else ""
        if not pid:
            return "", ""
        menu = _g().get("niveles", {}).get("menu", {})
        return pid, f"Siguiente recomendado: empieza por {pid} (menú {menu.get(pid, '-')})"
    proc = h[-1].get("procedimiento") or ""
    if not proc or level_of(proc) is None:
        return "", ""
    ok = h[-1].get("cumple_umbral") == "si"
    return recommend(proc, ok, "", h, include_current=False)


def read_history(path):

    """Filas de progreso.csv como dicts (solo lectura; archivo ausente o ilegible -> [])."""
    import csv, os
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter=";"))
    except (OSError, UnicodeDecodeError, csv.Error):
        return []
