#!/bin/zsh
set -eu
cd "${0:A:h}"
runner=../../../work/skydive-env/bin/python
if [[ ! -x "$runner" ]]; then
  runner=../.venv/bin/python
fi
exec "$runner" sim/check_skydive_transport.py
