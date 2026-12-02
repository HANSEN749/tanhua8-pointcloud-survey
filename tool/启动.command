#!/bin/zsh
set -eu
cd "${0:A:h}"
if (( $# )); then
    scan="$1"
    shift
else
    scan="$(osascript -e 'POSIX path of (choose file with prompt "选择建筑 LAS 或 LAZ 点云")')"
fi
runtime="${POINTCLOUD_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$runtime" ]]; then
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    runtime="$PWD/.venv/bin/python"
fi
"$runtime" run.py "$scan" "$@"
