"""Holguras 3D (mm) entre estructuras y ganglios por procedimiento. Uso: python tools/check_anatomy3d.py vats tamis
Sin taichi. Devuelve conflictos (<0 mm) no declarados en contacts_intended.
1.3.44: en los procedimientos con contexto anatomico (colecistectomia) lista tambien las holguras organo de contexto /
estructura (contexts_intended de shared/sim3d_contexto.json) y si el contexto cabe en la caja (medidas EXTERIORES)."""
import itertools
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from endotrainer.sim3d.app3d import PROCEDURES, engine_of, proc_cfg  # noqa: E402


def _pts(P, n=60):
    P = np.asarray(P, float)
    if len(P) == 1:
        return P
    return np.concatenate([P[i] + np.linspace(0, 1, n)[:, None] * (P[i + 1] - P[i]) for i in range(len(P) - 1)])


def clearances(proc):
    c = proc_cfg(proc)
    items = [(s["name"], s["pts"], s["radius"]) for s in c.get("structures", [])] + \
            [(n["name"], [n["c"]], n["r"]) for n in c.get("nodes", [])]
    ok = {tuple(sorted(x)) for x in c.get("contacts_intended", [])}
    out = []
    for (a, pa, ra), (b, pb, rb) in itertools.combinations(items, 2):
        A, B = _pts(pa), _pts(pb)
        g = float(np.min(np.linalg.norm(A[:, None] - B[None], axis=2)) - ra - rb)
        out.append((a, b, g, tuple(sorted((a, b))) in ok))
    return out


def conflicts(proc):
    return [(a, b, g) for a, b, g, ok in clearances(proc) if g < 0 and not ok]


def contexto_clearances(proc):
    """[(organo, estructura, holgura_m, intencionado)] y (bbox, caja) si el procedimiento tiene contexto; si no, None."""
    from endotrainer.sim3d import contexto as CX
    if not CX.disponible(proc):
        return None
    c = CX.aplicar(proc_cfg(proc), proc); ctx = CX.Contexto(c, "baja")
    ok = {tuple(x) for x in c.get("contexts_intended", [])}
    return [(o, s, g, (o, s) in ok) for o, s, g in CX.holguras(c, ctx)], (ctx.bbox(), CX.caja_interior(c))


if __name__ == "__main__":
    for proc in sys.argv[1:] or [p for p in PROCEDURES if engine_of(p) == "tissue"]:
        print("==", proc)
        for a, b, g, ok in clearances(proc):
            if g < 3e-3:
                print(f"  {a} / {b}: {g * 1000:+.1f} mm", "(intencionado)" if ok else ("CONFLICTO" if g < 0 else ""))
        cx = contexto_clearances(proc)
        if cx:
            hol, ((lo, hi), (x0, x1, y0, y1, alto)) = cx
            print("  -- contexto anatomico (1.3.44)")
            for a, b, g, ok in hol:
                if g < 3e-3:
                    print(f"  {a} / {b}: {g * 1000:+.1f} mm", "(intencionado)" if ok else ("CONFLICTO" if g < 0 else ""))
            cabe = lo[0] >= x0 - 1e-6 and hi[0] <= x1 + 1e-6 and lo[1] >= y0 - 1e-6 and hi[1] <= y1 + 1e-6 and hi[2] < alto
            print(f"  caja (exterior - pared, PROVISIONAL): x [{x0:.3f}, {x1:.3f}] y [{y0:.3f}, {y1:.3f}] m · contexto "
                  f"x [{lo[0]:.3f}, {hi[0]:.3f}] y [{lo[1]:.3f}, {hi[1]:.3f}] z [{lo[2]:.3f}, {hi[2]:.3f}] -> {'cabe' if cabe else 'NO CABE'}")
