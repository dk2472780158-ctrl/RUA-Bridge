#!/bin/zsh
set -eu
cd "${0:A:h}"
exec ../../.venv/bin/python joint_watch.py
