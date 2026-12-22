#!/bin/zsh
set -eu
cd "${0:A:h}"
exec ../.venv/bin/python bridge/vision_studio.py
