"""Holguras 3D (mm) entre estructuras y ganglios por procedimiento. Uso: python tools/check_anatomy3d.py vats tamis
Sin taichi. Devuelve conflictos (<0 mm) no declarados en contacts_intended."""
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


if __name__ == "__main__":
    for proc in sys.argv[1:] or [p for p in PROCEDURES if engine_of(p) == "tissue"]:
        print("==", proc)
        for a, b, g, ok in clearances(proc):
            if g < 3e-3:
                print(f"  {a} / {b}: {g * 1000:+.1f} mm", "(intencionado)" if ok else ("CONFLICTO" if g < 0 else ""))
