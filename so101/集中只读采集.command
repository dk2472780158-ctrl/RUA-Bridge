#!/bin/zsh
set -eu
cd "${0:A:h}"
echo '本次只读采集 90 秒。无需拍照，不会驱动机械臂。请勿强行掰动关节。'
exec ../.venv/bin/python bridge/visit.py --seconds 90
