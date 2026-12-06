#!/bin/zsh
set -eu
cd -- "${0:A:h}"
exec /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 studio/start.py --port 7861 "$@"
