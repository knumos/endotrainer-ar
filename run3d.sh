#!/usr/bin/env bash
# Endotrainer 3D (Linux/macOS). Uso: ./run3d.sh [pelvis|anastomosis|anastomosis_colon|vats|tamis|uniportal|tamis_cierre|ivor_abdominal|ivor_toracica|ivor_anastomosis|hemicolectomia_der|hemicolectomia_izq|anastomosis_ileocolica|gastrectomia_distal|anastomosis_gastroyeyunal|resection_anterior_baja|anastomosis_colorrectal] [opciones de main3d.py]
set -e; cd "$(dirname "$0")"
PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || true)
[ -z "$PY" ] && { echo "Necesitas Python 3.10-3.12"; exit 1; }
[ -x .venv3d/bin/python ] || { "$PY" -m venv .venv3d; .venv3d/bin/pip install -r requirements-3d.txt; }
PROC=pelvis; case "$1" in pelvis|anastomosis|anastomosis_colon|vats|tamis|uniportal|tamis_cierre|ivor_abdominal|ivor_toracica|ivor_anastomosis|hemicolectomia_der|hemicolectomia_izq|anastomosis_ileocolica|gastrectomia_distal|anastomosis_gastroyeyunal|resection_anterior_baja|anastomosis_colorrectal) PROC=$1; shift;; esac
exec .venv3d/bin/python main3d.py --proc "$PROC" "$@"
