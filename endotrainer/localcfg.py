"""config.yaml local de cada maquina (v1.3.20).

El zip de cada version trae config.yaml.example y nunca config.yaml: descomprimir encima de la carpeta anterior ya no
borra los colores calibrados (asistente / tecla k), la camara ni los umbrales de pinza. Si falta config.yaml se crea
copiando la plantilla. Un config.yaml anterior a 1.3.20 (sin config_version >= 2) traia tracking.depth.enabled y
tracking.collar.enabled = true como valor de fabrica, no como eleccion del usuario: se ignoran (quedan en off)."""
import os
import shutil
import yaml

EXAMPLE = "config.yaml.example"
CONFIG_VERSION = 2


def example_for(path):
    """Plantilla junto al config.yaml pedido; si no, la del proyecto."""
    here = os.path.join(os.path.dirname(os.path.abspath(path)), EXAMPLE)
    if os.path.exists(here):
        return here
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), EXAMPLE)
    return root if os.path.exists(root) else None


def ensure_config(path="config.yaml"):
    """Crea path copiando config.yaml.example si no existe. Devuelve True si lo creo."""
    if os.path.exists(path):
        return False
    ex = example_for(path)
    if ex is None:
        return False
    shutil.copyfile(ex, path)
    print(f"[config] {path} no existia: creado desde {EXAMPLE} (tus cambios ya no se pierden al actualizar)")
    return True


def migrate(cfg):
    """(cfg, avisos). Esquema < 2: se quitan tracking.depth.enabled y tracking.collar.enabled (=> off)."""
    cfg = dict(cfg or {}); notes = []
    try:
        ver = int(cfg.get("config_version", 1))
    except (TypeError, ValueError):
        ver = 1
    if ver >= CONFIG_VERSION:
        return cfg, notes
    t = cfg.get("tracking")
    if isinstance(t, dict):
        t = cfg["tracking"] = dict(t)
        for key in ("depth", "collar"):
            sub = t.get(key)
            if isinstance(sub, dict) and sub.get("enabled"):
                t[key] = {k: v for k, v in sub.items() if k != "enabled"}
                notes.append(f"tracking.{key}.enabled ignorado (config.yaml anterior a 1.3.20) -> off; "
                             f"para activarlo anade 'config_version: {CONFIG_VERSION}' al principio de config.yaml")
    return cfg, notes


def load_config(path="config.yaml", create=True, verbose=True):
    if create:
        ensure_config(path)
    cfg = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    cfg, notes = migrate(cfg)
    if verbose:
        for n in notes:
            print("[config]", n)
    return cfg
