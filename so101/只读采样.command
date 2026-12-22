#!/bin/zsh
set -eu
cd "${0:A:h}"
../.venv/bin/python bridge/observe.py
export PATH="/opt/homebrew/bin:$PATH"
node bridge/validate.mjs
