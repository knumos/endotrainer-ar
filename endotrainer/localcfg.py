"""config.yaml local de cada maquina (v1.3.20).

El zip de cada version trae config.yaml.example y nunca config.yaml: descomprimir encima de la carpeta anterior ya no
borra los colores calibrados (asistente / tecla k), la camara ni los umbrales de pinza. Si falta config.yaml se crea
copiando la plantilla. Un config.yaml anterior a 1.3.20 (sin config_version >= 2) traia tracking.depth.enabled y
tracking.collar.enabled = true como valor de fabrica, no como eleccion del usuario: se ignoran (quedan en off)."""
import os
import re
import shutil
import tempfile
from datetime import datetime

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
# 1.3.39 (Phys): tambien tracking.vision_worker (la plantilla 1.3.37 traia "on" explicito) pasa a off en configs < 4, y la
# migracion se PERSISTE en el archivo (copia con fecha + ediciones de linea que conservan los comentarios): ver persist_v4().
V4_OFF_KEYS = JAW_KEYS + ("vision_worker",)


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
    """True si la clave esta encendida: bool, dict de parametros (enabled, por defecto True) o cadena on/true/1/yes."""
    if isinstance(v, dict):
        return bool(v.get("enabled", True))
    if isinstance(v, str):
        return v.strip().lower() in ("on", "true", "1", "yes")
    return bool(v)


def _off_value(k):
    return False        # YAML 1.1: `off` se lee como false; vision_worker_on() trata False como off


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
    if isinstance(t, dict) and any(_truthy(t.get(k)) for k in V4_OFF_KEYS if k in t):   # esquema < 4 -> 4
        cfg["tracking"] = t = dict(t)
        for k in V4_OFF_KEYS:
            if k in t and _truthy(t[k]):
                t[k] = _off_value(k)
                notes.append(f"tracking.{k}: encendido (config_version < 4) -> OFF (defecto conservador 1.3.38/1.3.39); "
                             f"para dejarlo ON pon 'config_version: {CONFIG_VERSION}' y tracking.{k}: "
                             f"{'on' if k == 'vision_worker' else 'true'}")
    return cfg, notes


def _version(cfg):
    try:
        return int((cfg or {}).get("config_version", 1))
    except (TypeError, ValueError):
        return 1


_SIMPLE_VAL = re.compile(r"^(?:[A-Za-z0-9_.+-]+|\"[^\"#]*\"|'[^'#]*'|\{[^#{}]*\})$")


def _edit_tracking_keys(text, keys):
    """Edita SOLO las lineas `clave: valor` de `keys` dentro del bloque `tracking:` (valor -> off/false) y la linea
    `config_version:` (-> CONFIG_VERSION; si falta, la anade al principio). No vuelca el YAML: los comentarios, el orden y los
    saltos de linea se conservan. Devuelve el texto nuevo, o None si algo no se puede editar con seguridad (estilo flow
    `tracking: {...}`, clave repetida o con valor multilinea, etc.)."""
    lines = text.splitlines(keepends=True)
    tr = [i for i, l in enumerate(lines) if re.match(r"^tracking[ \t]*:[ \t]*(#.*)?\r?\n?$", l)]
    if keys and len(tr) != 1:
        return None
    if keys:
        i0 = tr[0] + 1; i1 = len(lines)
        for j in range(i0, len(lines)):
            l = lines[j]
            if l.strip() and not l.lstrip().startswith("#") and not l[0].isspace():
                i1 = j; break
        child = None
        for j in range(i0, i1):
            l = lines[j]
            if l.strip() and not l.lstrip().startswith("#"):
                child = len(l) - len(l.lstrip(" \t")); break
        if child is None:
            return None
        for k in keys:
            rx = re.compile(r"^(?P<ind>[ \t]+)" + re.escape(k) + r"(?P<sep>[ \t]*:[ \t]*)(?P<val>[^#\r\n]*?)(?P<tail>[ \t]*(?:#[^\r\n]*)?)(?P<nl>\r?\n?)$")
            hit = [(j, rx.match(lines[j])) for j in range(i0, i1)]
            hit = [(j, m) for j, m in hit if m and len(m.group("ind")) == child]
            if len(hit) != 1 or not _SIMPLE_VAL.match(hit[0][1].group("val").strip()):
                return None
            j, m = hit[0]
            new = "off" if k == "vision_worker" else "false"
            tail = m.group("tail") if m.group("tail").strip() else ""
            lines[j] = f"{m.group('ind')}{k}{m.group('sep')}{new}{('  ' + tail.strip()) if tail else ''}{m.group('nl')}"
    cv = [i for i, l in enumerate(lines) if re.match(r"^config_version[ \t]*:", l)]
    if len(cv) > 1:
        return None
    if cv:
        m = re.match(r"^(config_version[ \t]*:[ \t]*)([^#\r\n]*?)([ \t]*(?:#[^\r\n]*)?)(\r?\n?)$", lines[cv[0]])
        if not m or not re.match(r"^\d+$", m.group(2).strip()):
            return None
        lines[cv[0]] = f"{m.group(1)}{CONFIG_VERSION}{m.group(3)}{m.group(4)}"
    else:
        nl = "\r\n" if "\r\n" in text else "\n"
        at = 0
        while at < len(lines) and (not lines[at].strip() or lines[at].lstrip().startswith("#")):
            at += 1
        lines.insert(at, f"config_version: {CONFIG_VERSION}{nl}")
    return "".join(lines)


def persist_v4(path, raw_cfg, verbose=True):
    """1.3.39 (Phys): escribe en disco la migracion a config_version 4 que migrate() hace en memoria, para que el archivo no
    siga diciendo `jaw_robust: true` (y que subir a mano config_version a 4 no vuelva a encender las mordazas).
    - Solo para config_version 3 (los esquemas < 3 tienen ademas la migracion de profundidad; esos solo avisan).
    - Antes de escribir, copia `config.yaml.bak-AAAAMMDD-HHMMSS` junto al archivo.
    - Edita lineas concretas (comentarios intactos), re-lee el resultado y comprueba que equivale a la migracion en memoria;
      si algo no cuadra, no escribe y devuelve un aviso (la migracion en memoria se aplica igual).
    Devuelve (escrito: bool, mensaje | None, ruta_copia | None)."""
    try:
        if _version(raw_cfg) != 3:
            return False, None, None
        t = raw_cfg.get("tracking") if isinstance(raw_cfg, dict) else None
        keys = [k for k in V4_OFF_KEYS if isinstance(t, dict) and k in t and _truthy(t[k])]
        with open(path, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return False, "no es UTF-8", None
        new = _edit_tracking_keys(text, keys)
        if new is None:
            return False, "formato no editable de forma segura (estilo flow, clave repetida o valor multilinea)", None
        mem, _ = migrate(raw_cfg)
        got = yaml.safe_load(new) or {}
        exp = dict(mem); exp["config_version"] = CONFIG_VERSION
        if got != exp or migrate(got)[1]:
            return False, "la edicion no equivale a la migracion en memoria (no se escribio)", None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S"); bak = f"{path}.bak-{stamp}"; n = 1
        while os.path.exists(bak):
            n += 1; bak = f"{path}.bak-{stamp}-{n}"
        shutil.copy2(path, bak)
        d = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=d)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(new.encode("utf-8"))
            try:
                shutil.copymode(path, tmp)
            except OSError:
                pass
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        return True, None, bak
    except Exception as e:  # noqa: nunca romper el arranque por esto
        return False, f"{type(e).__name__}: {e}", None


def load_config(path="config.yaml", create=True, verbose=True):
    if create:
        ensure_config(path)
    cfg = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    raw_cfg = cfg
    cfg, notes = migrate(cfg)
    if verbose:
        for n in notes:
            print("[config]", n)
    if os.path.exists(path) and _version(raw_cfg) < CONFIG_VERSION:
        done, why, bak = persist_v4(path, raw_cfg, verbose)
        keys = [k for k in V4_OFF_KEYS if isinstance((raw_cfg or {}).get("tracking"), dict) and _truthy(raw_cfg["tracking"].get(k))]
        if done and verbose:
            print(f"[config] {path} actualizado a config_version {CONFIG_VERSION}"
                  + (f" ({', '.join('tracking.' + k for k in keys)} -> off)" if keys else "") + f"; copia: {bak}")
        elif not done and keys and verbose:
            print(f"[config] AVISO: {path} sigue con {', '.join('tracking.' + k for k in keys)} encendido(s) en el archivo "
                  f"(config_version {_version(raw_cfg)}); en memoria quedan OFF. "
                  + (f"No se reescribio el archivo ({why}). " if why else "Archivo de esquema antiguo: no se reescribe. ")
                  + f"Edita {path}: pon esas claves en false/off y 'config_version: {CONFIG_VERSION}' "
                  f"(si solo subes config_version a {CONFIG_VERSION}, se encenderian).")
    return cfg
