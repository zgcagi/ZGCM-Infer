#!/usr/bin/env bash
# Backwards-compatible wrapper -> recipes/qwen38-27b/serve_4x24g.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$HERE/../recipes/qwen38-27b/serve_4x24g.sh" "$@"
