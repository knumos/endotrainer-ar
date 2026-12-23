"""Utilidades comunes de las herramientas ML de etiquetado (tools/ml). SIN dependencias de ML.

Solo OpenCV, NumPy y PyYAML (los mismos de requirements.txt). No importa ni incluye ultralytics ni ningun
framework de entrenamiento: las etiquetas se guardan en un JSONL neutro y se convierten a COCO-keypoints.

Puntos clave (orden fijo, formato COCO, visibilidad 0 = sin etiquetar, 1 = oculto pero inferido, 2 = visible):
    0 punta        extremo distal (punto medio de las puntas de mordaza si hay dos)
    1 pivote       articulacion de la mordaza (extremo proximal de las fundas)
    2 mordaza_A    punta de la mordaza del lado +perpendicular al eje (mirando hacia la punta)
    3 mordaza_B    punta de la otra mordaza
    4 vastago_1    sobre el eje del vastago, ~0,6 x largo de funda detras del pivote
    5 vastago_2    idem, ~1,2 x largo de funda
"""
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

KEYPOINTS = ["punta", "pivote", "mordaza_A", "mordaza_B", "vastago_1", "vastago_2"]
SKELETON = [[1, 2], [2, 3], [3, 4], [4, 1], [2, 5], [5, 6]]   # indices 1-based (COCO)
CLASES = ["pinza_agarre", "maryland", "tijera", "portaagujas"]  # 18 dic 2026: Oswaldo no tiene gancho fisico; el 4.o instrumento es el portaagujas
MANOS = ("izquierda", "derecha")
FORMATO = "endotrainer-ml-keypoints-v1"


def cargar_yaml(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def buscar_config(explicito=None, video=None, junto_al_video=False):
    """config.yaml de SOLO LECTURA: el indicado o el de la raiz del repo.

    1.3.73: el config.yaml que este junto al video (carpeta externa, USB...) ya NO se carga en silencio, porque podria
    cambiar colores, IDs del collar o hfov y alterar las etiquetas. Solo se usa con junto_al_video=True
    (--config-junto-al-video).
    """
    cands = [explicito]
    if video and junto_al_video:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(video)), "config.yaml"))
    cands += [os.path.join(RAIZ, "config.yaml"), os.path.join(RAIZ, "config.yaml.example")]
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def rangos_hsv(cfg):
    """{mano: (lower, upper)} desde tracking.markers; si falta, los valores por defecto del repo."""
    t = (cfg or {}).get("tracking") or {}
    mk = t.get("markers")
    if not mk:
        from endotrainer.tracking.color_marker import DEFAULT_MARKERS
        mk = DEFAULT_MARKERS
    out = {}
    for h in MANOS:
        r = mk.get(h)
        if r and "lower" in r and "upper" in r:
            out[h] = (np.array(r["lower"], np.uint8), np.array(r["upper"], np.uint8))
    return out


def collar_ids(cfg):
    t = (cfg or {}).get("tracking") or {}
    c = t.get("collar") or {}
    ids = c.get("ids") or {"izquierda": [4, 5, 6, 7], "derecha": [8, 9, 10, 11]}
    return {h: [int(i) for i in v] for h, v in ids.items()}, float(c.get("marker_mm", 3.0)), float(c.get("diameter_mm", 5.0))


def cargar_geometria(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "geometria_instrumentos.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def intrinsecos(cfg, w, h, calib=None):
    if calib and os.path.exists(calib):
        with open(calib, encoding="utf-8") as f:
            c = json.load(f)
        return np.asarray(c["K"], float), np.asarray(c.get("dist", [0, 0, 0, 0, 0]), float)
    hfov = float(((cfg or {}).get("camera") or {}).get("hfov_deg", 70.0))
    f = (w / 2) / math.tan(math.radians(hfov) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(5)


def escribir_jsonl(path, filas):
    """JSONL privado (0600, exclusivo, sin seguir enlaces). Reescribe la salida de una ejecucion anterior."""
    escribir_privado(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in filas))


def leer_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ----------------------------------------------------------------------------- privacidad (v1.3.73, revision de seguridad)
import hashlib
import stat

from endotrainer.core import storage  # noqa: E402

# Carpetas dentro del repo donde .gitignore protege las salidas ML.
CARPETAS_IGNORADAS = ("ml_capturas", "ml_trabajo", "ml_dataset", "datasets", "labels")
ORIGEN_PROPIO = "grabar_dataset"          # marca que grabar_dataset.py escribe en el JSON de cada toma
MAPA_CASOS = "casos.json"                 # caso_XXXX -> huella del video (no guarda el nombre del archivo)


def _es_enlace(path):
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & storage._REPARSE)


def comprobar_salida(salida):
    """La salida puede ir fuera del repo, o dentro solo en una carpeta ignorada por git (ml_capturas/, ml_trabajo/,
    ml_dataset/, datasets/, labels/). Ademas ninguna carpeta de la ruta de salida puede ser un enlace o junction."""
    sal = os.path.abspath(salida)
    real = os.path.realpath(sal)
    for base in dict.fromkeys((os.path.realpath(RAIZ), os.path.abspath(RAIZ))):
        try:
            dentro = os.path.normcase(os.path.commonpath([real, base])) == os.path.normcase(base)
        except ValueError:          # otra unidad en Windows
            dentro = False
        if dentro:
            rel = os.path.relpath(real, base)
            partes = [] if rel == "." else rel.split(os.sep)
            if not partes or os.path.normcase(partes[0]) not in {os.path.normcase(c) for c in CARPETAS_IGNORADAS}:
                raise SystemExit("la carpeta de salida esta dentro del repositorio y git no la ignora; usa ml_capturas/, "
                                 "ml_trabajo/, ml_dataset/, datasets/, labels/ o una carpeta fuera del repositorio")
            break
    p = sal
    while True:
        if _es_enlace(p):
            raise SystemExit("la carpeta de salida (o una carpeta que la contiene) es un enlace simbolico o junction; "
                             "usa la ruta real")
        padre = os.path.dirname(p)
        if padre == p:
            break
        p = padre
    return sal


def preparar_carpeta(path):
    """Crea la carpeta (y las intermedias que falten) con storage.private_dir (0700 en POSIX) y la revisa con
    storage.check_private_dir: no enlace/junction, carpeta, del usuario y sin escritura de grupo/otros (POSIX).
    En Windows protege la ACL del perfil del usuario: deja las salidas dentro de C:\\Users\\<usuario>\\..."""
    path = os.path.abspath(path)
    faltan = []
    p = path
    while not os.path.lexists(p):
        faltan.append(p)
        padre = os.path.dirname(p)
        if padre == p:
            break
        p = padre
    if os.path.lexists(p):
        motivo = storage.check_private_dir(p)
        if motivo:
            raise SystemExit(f"carpeta de salida no apta: {motivo}")
    for d in reversed(faltan):
        storage.private_dir(d)
    motivo = storage.check_private_dir(path)
    if motivo:
        raise SystemExit(f"carpeta de salida no apta: {motivo}")
    if not faltan:
        _restringir_existente(path)
    return path


def _restringir_existente(path):
    """1.3.74 (Sec N-2): una carpeta de salida que YA existia puede tener 0755. Si es del usuario, se pone 0700 (solo esa
    carpeta, sin recursion); si no se puede, se avisa. En Windows no hay bits POSIX (protege la ACL del perfil)."""
    if os.name != "posix":
        return
    st = os.lstat(path)
    if not stat.S_IMODE(st.st_mode) & 0o077:
        return
    if st.st_uid != os.geteuid():
        print("AVISO: la carpeta de salida ya existia, no es del usuario y otros usuarios pueden listarla")
        return
    try:
        os.chmod(path, 0o700)
    except OSError:
        print("AVISO: no se pudo poner 0700 en la carpeta de salida que ya existia; otros usuarios podrian listarla")


def _quitar_previo(path):
    """Para reescribir una salida de una ejecucion anterior: solo borra un archivo normal propio; nunca enlaces."""
    if not os.path.lexists(path):
        return
    if _es_enlace(path):
        raise SystemExit("una salida existente es un enlace simbolico; no se escribe")
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise SystemExit("una salida existente no es un archivo normal; no se escribe")
    if os.name == "posix" and st.st_uid != os.geteuid():
        raise SystemExit("una salida existente no es del usuario actual; no se escribe")
    os.unlink(path)


def escribir_privado(path, datos, reemplazar=True):
    """Escribe str o bytes con storage.private_open (0600, O_EXCL, O_NOFOLLOW)."""
    if reemplazar:
        _quitar_previo(path)
    modo = "wb" if isinstance(datos, (bytes, bytearray)) else "w"
    with storage.private_open(path, modo) as f:
        f.write(datos)


def escribir_json_privado(path, obj, indent=1, reemplazar=True):
    escribir_privado(path, json.dumps(obj, ensure_ascii=False, indent=indent), reemplazar=reemplazar)


def escribir_imagen_privada(path, img, params=None, reemplazar=True):
    """Codifica con cv2.imencode y escribe los bytes con private_open (como storage.private_png)."""
    ext = os.path.splitext(path)[1]
    ok, data = cv2.imencode(ext, img, params or [])
    if not ok:
        raise OSError("no se pudo codificar la imagen")
    escribir_privado(path, data.tobytes(), reemplazar=reemplazar)


def crear_video_exclusivo(carpeta, nombre):
    """Reserva <nombre>.avi (o <nombre>_1.avi, _2.avi... si ya existe) creandolo vacio, exclusivo y 0600, como
    endotrainer/core/recorder.py. Devuelve (ruta, nombre_final, identidad). cv2.VideoWriter abre despues ESA ruta."""
    k = 0
    while True:
        final = nombre if k == 0 else f"{nombre}_{k}"
        ruta = os.path.join(carpeta, final + ".avi")
        if os.path.lexists(os.path.join(carpeta, final + ".json")):
            k += 1
            continue
        try:
            with storage.private_open(ruta, "wb"):
                pass
        except FileExistsError:
            k += 1
            continue
        if k > 9999:
            raise SystemExit("demasiadas tomas con el mismo nombre")
        st = os.lstat(ruta)
        return ruta, final, (st.st_dev, st.st_ino)


def verificar_video(ruta, identidad):
    """Tras VideoWriter.release(): el AVI debe seguir siendo el archivo reservado (normal, mismo dev/inodo, 0600 en POSIX)."""
    try:
        st = os.lstat(ruta)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode) or _es_enlace(ruta) or (st.st_dev, st.st_ino) != tuple(identidad):
        return False
    if os.name == "posix" and stat.S_IMODE(st.st_mode) & 0o077:
        return False
    return True


def huella_video(path):
    """SHA-256 del contenido del video: reconoce la toma sin guardar su nombre (que podria llevar datos del paciente)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_mapa_casos(carpeta):
    p = os.path.join(carpeta, MAPA_CASOS)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f) or {}
    return {}


def asignar_caso(mapa, huella):
    """ID neutro (caso_0001...) de un video; si ya estaba en el mapa, reutiliza el mismo."""
    for cid, h in mapa.items():
        if h == huella:
            return cid
    n = 1
    while f"caso_{n:04d}" in mapa:
        n += 1
    cid = f"caso_{n:04d}"
    mapa[cid] = huella
    return cid


def leer_meta_toma(video, meta=None):
    """JSON de la toma: SIEMPRE el que tiene el mismo nombre junto al AVI. 1.3.74 (Sec N-1): 'meta' se ignora como prueba
    de origen (--meta sigue sirviendo solo para leer los instrumentos en autoetiquetar.py)."""
    p = os.path.splitext(video)[0] + ".json"
    if p and os.path.exists(p) and not _es_enlace(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f) or {}
        except (OSError, ValueError):
            return {}
    return {}


CAMPOS_TOMA = ("bloque", "instrumentos", "marcadores", "luz", "cuadros", "duracion_s", "fecha")
BLOQUES_TOMA = ("A", "B", "C", "D", "E")
_NOMBRE_TOMA = None


def _nombre_toma_antiguo(video):
    import re
    base = os.path.splitext(os.path.basename(video))[0]
    return re.fullmatch(r"[A-E]_[A-Za-z_]+-[A-Za-z_]+_\d{6}(_\d+)?", base) is not None


def _dentro_ml_capturas(video):
    try:
        cap = os.path.realpath(os.path.join(RAIZ, "ml_capturas"))
        return os.path.normcase(os.path.commonpath([os.path.realpath(video), cap])) == os.path.normcase(cap)
    except ValueError:
        return False


FECHA_CORTE_TOMAS_ANTIGUAS = "20261218"


def _toma_antigua_antes_del_corte(video, meta):
    """1.3.75 (Sec H-3): una toma antigua (sin 'origen') solo se acepta si es anterior al 18 dic 2026, cuando se anadio la
    marca de origen. Se usa la fecha del JSON ('fecha', AAAAMMDD) si es valida; si no, la fecha de modificacion del AVI."""
    import datetime
    import re
    f = meta.get("fecha") if isinstance(meta, dict) else None
    if isinstance(f, str) and re.fullmatch(r"\d{8}", f.strip()):
        return f.strip() < FECHA_CORTE_TOMAS_ANTIGUAS
    try:
        dia = datetime.datetime.fromtimestamp(os.path.getmtime(video)).strftime("%Y%m%d")
    except OSError:
        return False
    return dia < FECHA_CORTE_TOMAS_ANTIGUAS


def origen_toma(video):
    """'grabacion_propia', 'grabacion_propia_antigua' o None. 1.3.74 (Sec N-1): solo cuenta el JSON con el mismo nombre
    junto al AVI, con la estructura completa que escribe grabar_dataset.py y con avi_sha256 igual al SHA-256 del AVI.
    1.3.74 (Sec N-4): una toma anterior a 1.3.73 (sin 'origen') se acepta si esta dentro de ml_capturas/, su nombre sigue
    el patron <bloque>_<izq>-<der>_<HHMMSS> y su JSON tiene la estructura antigua. Es una comprobacion DECLARATIVA: quien
    ejecuta sigue siendo responsable de no procesar videos de pacientes sin desidentificar."""
    meta = leer_meta_toma(video)
    if not isinstance(meta, dict) or not all(k in meta for k in CAMPOS_TOMA):
        return None
    if meta.get("bloque") not in BLOQUES_TOMA or not isinstance(meta.get("instrumentos"), dict):
        return None
    if meta.get("origen") == ORIGEN_PROPIO:
        h = meta.get("avi_sha256")
        if isinstance(h, str) and len(h) == 64 and h.lower() == huella_video(video):
            return "grabacion_propia"
        return None
    if "origen" not in meta and _dentro_ml_capturas(video) and _nombre_toma_antiguo(video) \
            and _toma_antigua_antes_del_corte(video, meta):
        return "grabacion_propia_antigua"
    return None


def comprobar_videos_legibles(videos):
    """1.3.74 (Sec N-3): cada video debe existir y poder leerse; si no, salida limpia con solo su numero de orden."""
    for k, v in enumerate(videos, 1):
        try:
            if not os.path.isfile(v):
                raise OSError("no es un archivo")
            with open(v, "rb") as f:
                f.read(1)
        except OSError:
            raise SystemExit(f"no se pudo leer el video {k} de la lista (revisa que exista y que se pueda leer)")


def comprobar_desidentificado(videos, desidentificado, meta=None):
    """Los videos externos (no grabados con grabar_dataset.py) solo se procesan con --desidentificado.
    'meta' se acepta por compatibilidad pero NO prueba el origen (1.3.74, Sec N-1)."""
    comprobar_videos_legibles(videos)
    origenes = []
    for k, v in enumerate(videos, 1):
        try:
            propio = origen_toma(v)
        except OSError:
            raise SystemExit(f"no se pudo leer el video {k} de la lista (revisa que exista y que se pueda leer)")
        if not propio and not desidentificado:
            raise SystemExit(f"el video {k} no es una grabacion propia de grabar_dataset.py. Si es un video externo "
                             "(p. ej. de laparoscopia real), desidentificalo primero fuera del repositorio (ver "
                             "tools/ml/README.md, 'Videos de pacientes') y vuelve a ejecutarlo con --desidentificado")
        origenes.append(propio or "externo_desidentificado")
    return origenes


def sha256_archivo(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()
