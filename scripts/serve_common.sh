#!/usr/bin/env bash
# Backwards-compatible wrapper -> recipes/common/serve_common.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$HERE/../recipes/common/serve_common.sh" "$@"
