"""config.yaml local de cada maquina (v1.3.20).

El zip de cada version trae config.yaml.example y nunca config.yaml: descomprimir encima de la carpeta anterior ya no
borra los colores calibrados (asistente / tecla k), la camara ni los umbrales de pinza. Si falta config.yaml se crea
copiando la plantilla. Un config.yaml anterior a 1.3.20 (sin config_version >= 2) traia tracking.depth.enabled y
tracking.collar.enabled = true como valor de fabrica, no como eleccion del usuario: se ignoran (quedan en off)."""
import os
import shutil
import yaml

EXAMPLE = "config.yaml.example"
CONFIG_VERSION = 4
# 3 (rama feat/oclusion-pinza): tracking.depth pasa a ON por defecto. En configs < 3, "depth.enabled: false" era el valor
# de FABRICA de la plantilla 1.3.20 (no una eleccion): se quita y queda el nuevo defecto (on). Para apagarla de verdad:
# config_version: 3 + tracking.depth.enabled: false.
# 4 (1.3.38, defaults conservadores de EndoPhys): tracking.jaw_robust y tracking.jaw_scale_norm vuelven a OFF. Un config.yaml
# anterior a 4 que los tenga en true (1.3.36/1.3.37 los dejaban ON en vivo) se pasa a false con aviso; la profundidad sigue ON.
# Para dejarlos ON: config_version: 4 + tracking.jaw_robust: true / tracking.jaw_scale_norm: true.
JAW_KEYS = ("jaw_robust", "jaw_scale_norm")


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


def _truthy(v):
    return bool(v) if not isinstance(v, dict) else bool(v.get("enabled", True))


def migrate(cfg):
    """(cfg, avisos). Esquema < 2: se quitan tracking.depth.enabled y tracking.collar.enabled (=> defecto: depth on,
    collar off). Esquema 2: se quita depth.enabled: false (valor de fabrica) => on. Esquema < 4: jaw_robust y
    jaw_scale_norm en true pasan a false (defaults conservadores 1.3.38)."""
    cfg = dict(cfg or {}); notes = []
    try:
        ver = int(cfg.get("config_version", 1))
    except (TypeError, ValueError):
        ver = 1
    if ver >= CONFIG_VERSION:
        return cfg, notes
    t = cfg.get("tracking")
    if ver >= 2:                               # esquema 2 -> 3: profundidad on por defecto (el false era de fabrica)
        if ver < 3 and isinstance(t, dict) and isinstance(t.get("depth"), dict) and "enabled" in t["depth"] and not t["depth"]["enabled"]:
            cfg["tracking"] = t = dict(t)
            t["depth"] = {k: v for k, v in t["depth"].items() if k != "enabled"}
            notes.append("tracking.depth.enabled: false (valor de fabrica de config_version 2) -> ON (nuevo defecto); "
                         f"para apagarla pon 'config_version: {CONFIG_VERSION}' y tracking.depth.enabled: false")
    elif isinstance(t, dict):
        t = cfg["tracking"] = dict(t)
        for key in ("depth", "collar"):
            sub = t.get(key)
            if isinstance(sub, dict) and sub.get("enabled"):
                t[key] = {k: v for k, v in sub.items() if k != "enabled"}
                notes.append(f"tracking.{key}.enabled ignorado (config.yaml anterior a 1.3.20) -> off; "
                             f"para activarlo anade 'config_version: {CONFIG_VERSION}' al principio de config.yaml")
    if isinstance(t, dict) and any(_truthy(t.get(k)) for k in JAW_KEYS if k in t):   # esquema < 4 -> 4
        cfg["tracking"] = t = dict(t)
        for k in JAW_KEYS:
            if k in t and _truthy(t[k]):
                t[k] = False
                notes.append(f"tracking.{k}: true (config_version < 4) -> OFF (defecto conservador 1.3.38); "
                             f"para dejarlo ON pon 'config_version: {CONFIG_VERSION}' y tracking.{k}: true")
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
