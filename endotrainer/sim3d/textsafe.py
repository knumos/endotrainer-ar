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


def _is_letter_or_digit(ch):
    """True si el carácter es letra (L*) o dígito decimal (Nd)."""
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat == "Nd"


def _alumno_char_ok(ch, after_accepted=False):
    """True si el carácter está en el allowlist del nombre.

    Letras, dígitos, espacio, punto y guion siempre. Apóstrofos (' ’) y marcas
    combinantes (Mn/Mc) solo después de una letra o dígito ya aceptado, nunca
    al inicio ni tras solo puntuación (espacio/punto/guion).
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
    Apóstrofos y marcas combinantes (Mn/Mc) se aceptan solo tras una letra o dígito
    (no cuentan puntuación ni marcas: así "-'ana" y guion+tilde+letra no dejan basura al inicio).
    El lstrip de espacio/punto/guion se hace antes del filtrado y otra vez al final;
    tras el recorte a 24 se hace strip para no dejar espacio final.
    Es idempotente: clean_alumno(clean_alumno(x)) == clean_alumno(x).
    """
    s = unicodedata.normalize("NFC", s or "").lstrip(" .-")
    out = []
    after_accepted = False
    for ch in s:
        if _alumno_char_ok(ch, after_accepted=after_accepted):
            out.append(ch)
            if not after_accepted and _is_letter_or_digit(ch):
                after_accepted = True
    collapsed = " ".join("".join(out).split())
    return collapsed.lstrip(" .-")[:MAX_NAME].strip()


def _first_significant_char(s):
    """Primer carácter significativo para decidir si una celda parece fórmula; '' si no hay.

    Salta isspace(), categorías Unicode Z* y Cf. Tab (\\t) y retorno de carro (\\r)
    se evalúan antes de saltarlos: son prefijos peligrosos y deben disparar la comilla.
    """
    for ch in s:
        if ch in "\t\r":
            return ch
        cat = unicodedata.category(ch)
        if ch.isspace() or cat.startswith("Z") or cat == "Cf":
            continue
        return ch
    return ""
