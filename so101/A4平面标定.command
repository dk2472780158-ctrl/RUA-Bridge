#!/bin/zsh
set -eu
cd "${0:A:h}"
exec ../.venv/bin/python sim/plane_studio.py
