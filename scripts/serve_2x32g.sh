#!/usr/bin/env bash
# Backwards-compatible wrapper -> recipes/qwen38-27b/serve_2x32g.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$HERE/../recipes/qwen38-27b/serve_2x32g.sh" "$@"
