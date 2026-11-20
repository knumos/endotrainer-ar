"""config.yaml local de cada maquina (v1.3.20).

El zip de cada version trae config.yaml.example y nunca config.yaml: descomprimir encima de la carpeta anterior ya no
borra los colores calibrados (asistente / tecla k), la camara ni los umbrales de pinza. Si falta config.yaml se crea
copiando la plantilla. Un config.yaml anterior a 1.3.20 (sin config_version >= 2) traia tracking.depth.enabled y
tracking.collar.enabled = true como valor de fabrica, no como eleccion del usuario: se ignoran (quedan en off)."""
import codecs
import os
import re
import shutil
import stat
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


ALREADY = "ya migrado por otro arranque"
BAK_KEEP = 3          # 1.3.40 (Sec H-1): copias config.yaml.bak-* que se conservan (las mas nuevas)
_BAK_RX = re.compile(r"\.bak-(\d{8}-\d{6})(?:-(\d+))?$")


def _read_config_bytes(path):
    """(texto, bom, error, bytes_originales). UTF-8 con o sin BOM (Bloc de notas de Windows lo pone). Si no es UTF-8 (p. ej. latin-1),
    error = 'no es UTF-8 ...' y el texto se decodifica como cp1252/latin-1 solo para LEER (nunca se reescribe)."""
    with open(path, "rb") as f:
        raw = f.read()
    bom = raw.startswith(codecs.BOM_UTF8)
    try:
        return raw.decode("utf-8-sig"), bom, None, raw
    except UnicodeDecodeError as e:
        try:
            text = raw.decode("cp1252")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        return text, False, f"no es UTF-8 ({e.reason} en el byte {e.start}); se leyo como latin-1 y no se reescribe", raw


def _fsync_dir(d):
    """Sec H-3: en POSIX, fsync del directorio para que el rename sobreviva a un corte de luz. En Windows no aplica."""
    if os.name != "posix":
        return
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _baks(path):
    """Copias regulares (no enlaces) path.bak-AAAAMMDD-HHMMSS[-n], de la mas nueva a la mas vieja."""
    d = os.path.dirname(os.path.abspath(path)); base = os.path.basename(path); out = []
    try:
        names = os.listdir(d)
    except OSError:
        return []
    for n in names:
        if not n.startswith(base + ".bak-"):
            continue
        m = _BAK_RX.search(n[len(base):])
        if not m or m.start() != 0:
            continue
        fp = os.path.join(d, n)
        try:
            st = os.lstat(fp)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            out.append((m.group(1), int(m.group(2) or 1), fp))
    return [fp for _, _, fp in sorted(out, reverse=True)]


def _same_bytes(fp, raw):
    try:
        if os.path.getsize(fp) != len(raw):
            return False
        with open(fp, "rb") as f:
            return f.read() == raw
    except OSError:
        return False


def _make_bak(path, raw):
    """Sec H-1/H-5: reutiliza una copia identica existente; si no, crea una nueva en exclusiva (open 'xb': nunca pisa
    ni sigue un archivo/enlace que ya exista) y la sincroniza. Devuelve (ruta, creada_ahora)."""
    for fp in _baks(path):
        if _same_bytes(fp, raw):
            return fp, False
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for n in range(1, 100):
        bak = f"{path}.bak-{stamp}" + (f"-{n}" if n > 1 else "")
        try:
            f = open(bak, "xb")
        except FileExistsError:
            continue
        try:
            with f:
                f.write(raw); f.flush(); os.fsync(f.fileno())
            try:
                shutil.copymode(path, bak)
            except OSError:
                pass
        except BaseException:
            try:
                os.remove(bak)
            except OSError:
                pass
            raise
        return bak, True
    raise OSError("no se pudo crear una copia config.yaml.bak-* nueva")


def _rotate_baks(path, keep_path, keep=BAK_KEEP):
    """Sec H-1: deja las `keep` copias mas nuevas. Nunca borra la que se acaba de usar ni (1.3.41, Sec) la MAS ANTIGUA,
    que es la anterior a la migracion (el orden es por nombre: la fecha va en el nombre)."""
    baks = _baks(path); keep_set = set(baks[:keep]) | {keep_path} | set(baks[-1:])
    for fp in baks:
        if fp not in keep_set:
            try:
                os.remove(fp)
            except OSError:
                pass


def persist_v4(path, raw_cfg, verbose=True):
    """1.3.39 (Phys), endurecido en 1.3.40 (Sec H-1..H-7, Phys BOM): escribe en disco la migracion a config_version 4 que
    migrate() hace en memoria, para que el archivo no siga diciendo `jaw_robust: true` (y que subir a mano config_version a 4
    no vuelva a encender las mordazas).
    - Solo config_version 3 (los esquemas < 3 tienen ademas la migracion de profundidad: esos solo avisan).
    - Enlace simbolico (H-2): NO se reescribe (se avisa). Reescribir el destino podria tocar un archivo compartido o fuera de
      la carpeta, y os.replace sobre el enlace lo cambiaria por un archivo normal; la migracion en memoria se aplica igual.
    - No UTF-8 (H-7, p. ej. latin-1): no se reescribe (se avisa). UTF-8 con BOM: se lee con utf-8-sig y el BOM se conserva.
    - Edita lineas concretas (comentarios intactos). Orden: temporal en la misma carpeta -> fsync -> se RE-LEE el temporal y
      se comprueba que equivale a la migracion en memoria -> copia config.yaml.bak-AAAAMMDD-HHMMSS (exclusiva, o se reutiliza
      una identica) -> os.replace -> fsync del directorio (POSIX). Si os.replace falla se borra la copia creada; con
      Ctrl+C o cualquier excepcion nunca queda un .tmp huerfano (finally). Se conservan las BAK_KEEP copias mas nuevas.
    1.3.41: la version se vuelve a comprobar en el texto releido (arranques simultaneos: si otro ya lo migro, devuelve
    (True, ALREADY, None) sin copia); la copia mas antigua (pre-migracion) nunca se rota.
    Devuelve (escrito: bool, mensaje | None, ruta_copia | None)."""
    tmp = None; tmp_path = None; bak = None; bak_new = False; replaced = False
    try:
        if _version(raw_cfg) != 3:
            return False, None, None
        if os.path.islink(path):
            return False, "config.yaml es un enlace simbolico: no se reescribe (edita el archivo de destino a mano)", None
        t = raw_cfg.get("tracking") if isinstance(raw_cfg, dict) else None
        keys = [k for k in V4_OFF_KEYS if isinstance(t, dict) and k in t and _truthy(t[k])]
        text, bom, err, raw = _read_config_bytes(path)
        if err:
            return False, err, None
        # 1.3.41 (Sec): la version se decide con lo que hay AHORA en disco, no con lo leido al arrancar: con arranques
        # simultaneos otro proceso puede haberlo migrado ya (no se copia un archivo ya migrado ni se rota la copia v3).
        try:
            now_cfg = yaml.safe_load(text) or {}
        except yaml.YAMLError as e:
            return False, f"config.yaml cambio y ya no se puede leer ({type(e).__name__})", None
        v_now = _version(now_cfg)
        if v_now >= CONFIG_VERSION:
            return True, ALREADY, None
        if v_now != 3:
            return False, f"config.yaml cambio a config_version {v_now} mientras arrancaba: no se reescribe", None
        raw_cfg = now_cfg
        t = raw_cfg.get("tracking") if isinstance(raw_cfg, dict) else None
        keys = [k for k in V4_OFF_KEYS if isinstance(t, dict) and k in t and _truthy(t[k])]
        new = _edit_tracking_keys(text, keys)
        if new is None:
            return False, "formato no editable de forma segura (estilo flow, clave repetida o valor multilinea)", None
        mem, _ = migrate(raw_cfg)
        exp = dict(mem); exp["config_version"] = CONFIG_VERSION
        data = (codecs.BOM_UTF8 if bom else b"") + new.encode("utf-8")
        d = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=d)
        tmp_path = tmp
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        try:
            shutil.copymode(path, tmp)
        except OSError:
            pass
        with open(tmp, "rb") as f:                         # verificacion sobre lo que de verdad quedo en disco
            back = f.read()
        got = yaml.safe_load(back.decode("utf-8-sig")) or {}
        if back != data or got != exp or migrate(got)[1]:
            return False, "la edicion no equivale a la migracion en memoria (no se escribio)", None
        bak, bak_new = _make_bak(path, raw)
        os.replace(tmp, path)
        replaced = True                                  # 1.3.41 (Sec): sentencia propia justo tras el replace
        tmp = None
        _fsync_dir(d)
        _rotate_baks(path, bak)
        return True, None, bak
    except Exception as e:  # noqa: nunca romper el arranque por esto
        return False, f"{type(e).__name__}: {e}", None
    finally:
        # (antes de borrar el temporal) Ctrl+C entre os.replace y `replaced = True`: si el temporal ya no existe, el replace SI ocurrio y la copia
        # recien creada es la unica del archivo anterior: no se borra.
        if not replaced and tmp_path is not None and not os.path.exists(tmp_path):
            replaced = True
        if tmp is not None and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        if bak_new and not replaced and bak is not None:
            try:
                os.remove(bak)
            except OSError:
                pass


def _param_keys(raw_cfg, keys):
    """Claves apagadas cuyo valor tenia parametros (dict o valor no booleano): se pierden del archivo, quedan en la copia."""
    t = (raw_cfg or {}).get("tracking") or {}
    return [k for k in keys if isinstance(t.get(k), dict)]


def load_config(path="config.yaml", create=True, verbose=True):
    if create:
        ensure_config(path)
    cfg = {}; read_err = None
    if os.path.exists(path):
        text, _bom, read_err, _raw = _read_config_bytes(path)     # utf-8-sig (BOM) y, si no es UTF-8, lectura latin-1
        cfg = yaml.safe_load(text) or {}
        if read_err and verbose:
            print(f"[config] AVISO: {path} {read_err}; guardalo como UTF-8 (en el Bloc de notas: Guardar como -> UTF-8)")
    raw_cfg = cfg
    cfg, notes = migrate(cfg)
    if verbose:
        for n in notes:
            print("[config]", n)
    if os.path.exists(path) and _version(raw_cfg) < CONFIG_VERSION:
        done, why, bak = persist_v4(path, raw_cfg, verbose)
        keys = [k for k in V4_OFF_KEYS if isinstance((raw_cfg or {}).get("tracking"), dict) and _truthy(raw_cfg["tracking"].get(k))]
        if done:
            cfg["config_version"] = CONFIG_VERSION       # Phys 1.3.40: el dict refleja lo que ya dice el disco
            if why == ALREADY:
                if verbose:
                    print(f"[config] {path} ya estaba en config_version {CONFIG_VERSION} (lo migro otro arranque); sin copia nueva")
            elif verbose:
                print(f"[config] {path} actualizado a config_version {CONFIG_VERSION}"
                      + (f" ({', '.join('tracking.' + k for k in keys)} -> off)" if keys else "") + f"; copia: {bak}")
                pk = _param_keys(raw_cfg, keys)
                if pk:
                    print(f"[config] AVISO: los parametros de {', '.join('tracking.' + k for k in pk)} (valor apagado) ya no "
                          f"estan en {path}; quedan en la copia {bak}. Para recuperarlos, copialos desde ahi y pon 'config_version: {CONFIG_VERSION}'.")
        elif keys and verbose:
            pk = _param_keys(raw_cfg, keys)
            print(f"[config] AVISO: {path} sigue con {', '.join('tracking.' + k for k in keys)} encendido(s) en el archivo "
                  f"(config_version {_version(raw_cfg)}); en memoria quedan OFF. "
                  + (f"No se reescribio el archivo ({why}). " if why else "Archivo de esquema antiguo: no se reescribe. ")
                  + f"Edita {path}: pon esas claves en false/off y 'config_version: {CONFIG_VERSION}' "
                  f"(si solo subes config_version a {CONFIG_VERSION}, se encenderian)."
                  + (f" Si las apagas a mano, guarda antes los parametros de {', '.join('tracking.' + k for k in pk)}." if pk else ""))
    return cfg
