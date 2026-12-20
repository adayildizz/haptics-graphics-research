#!/bin/bash
# Deney baslatici (Mac): cift tikla.
cd "$(dirname "$0")"
PY=python3
[ -x venv/bin/python ] && PY=venv/bin/python
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -m experiment.lab "$@"
