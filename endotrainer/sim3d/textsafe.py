"""Utilidades de texto seguro para el nombre del alumno y celdas de CSV (sin dependencias de interfaz)."""
from __future__ import annotations

import unicodedata

# Longitud máxima del nombre (caracteres Unicode) tras sanitizar.
MAX_NAME = 24

# Espacio, punto y guion ASCII; el resto del allowlist son letras Unicode y dígitos.
_ALUMNO_EXTRA = frozenset(" .-")
# Apóstrofos permitidos solo después de un carácter ya aceptado (nunca al inicio).
_ALUMNO_APOSTROPHES = frozenset("'’")  # U+0027, U+2019

# Prefijos que Excel/LibreOffice interpretan como fórmula al abrir un CSV.
_FORMULA_PREFIXES = frozenset("=+-@\t\r")


def _alumno_char_ok(ch, after_accepted=False):
    """True si el carácter está en el allowlist del nombre.

    Letras, dígitos, espacio, punto y guion siempre. Apóstrofos (' ’) y marcas
    combinantes (Mn/Mc) solo después de un carácter ya aceptado, nunca al inicio.
    """
    cat = unicodedata.category(ch)
    if cat in ("Cc", "Cf"):
        return False
    if cat.startswith("L") or cat == "Nd" or ch in _ALUMNO_EXTRA:
        return True
    if after_accepted and (ch in _ALUMNO_APOSTROPHES or cat in ("Mn", "Mc")):
        return True
    return False


def clean_alumno(s):
    """Nombre o iniciales aptos para CSV: letras Unicode, dígitos, espacio, punto y guion; máx. 24.

    Se eliminan controles y bidis (Cc/Cf) y cualquier otro carácter fuera del allowlist.
    Se conservan acentos y ñ (NFC, para no perder acentos descompuestos).
    Apóstrofos y marcas combinantes (Mn/Mc) se aceptan solo tras un carácter ya válido.
    El resultado no empieza por espacio, punto ni guion (así '-ana' / '.ana' no se
    escriben como fórmula) y no queda con espacio final tras el recorte a 24.
    """
    s = unicodedata.normalize("NFC", s or "")
    out = []
    for ch in s:
        if _alumno_char_ok(ch, after_accepted=bool(out)):
            out.append(ch)
    collapsed = " ".join("".join(out).split())
    return collapsed.lstrip(" .-")[:MAX_NAME].strip()


def _first_significant_char(s):
    """Primer carácter que no es espacio ASCII ni formato (Cf); '' si no hay ninguno."""
    for ch in s:
        if ch != " " and unicodedata.category(ch) != "Cf":
            return ch
    return ""
