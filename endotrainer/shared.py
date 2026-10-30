"""Carga de la fuente unica de contenido compartido Python/Web: shared/endotrainer_data.json."""
import json, os
from functools import lru_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.environ.get("ENDOTRAINER_DATA", os.path.join(ROOT, "shared", "endotrainer_data.json"))


@lru_cache(maxsize=1)
def data():
    with open(DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def mode(mode_id):
    return next(m for m in data()["modes"] if m["id"] == mode_id)


def structures_for(mode_id):
    from endotrainer.core.anatomy import Structure
    m = mode(mode_id)
    raw = data()["anatomy_sets"][m["anatomy_set"]] if "anatomy_set" in m else m.get("anatomy", [])
    out = []
    for d in raw:
        d = dict(d); d["pts"] = [tuple(p) for p in d["pts"]]; d["label_off"] = tuple(d.get("label_off", (0.06, 0)))
        out.append(Structure(**d))
    return out
