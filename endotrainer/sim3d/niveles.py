"""Jerarquía de procedimientos N0-N4 (solo lectura, sin taichi). La progresión RECOMIENDA y no bloquea ningún modo.
Los datos viven en shared/endotrainer_data.json: campo `nivel` de cada procedimiento + bloque `sim3d_gpu.niveles`."""
from endotrainer import shared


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
