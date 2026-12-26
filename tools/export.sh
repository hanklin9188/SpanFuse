#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${DRAWIO:-drawio}" --disable-gpu --export --format svg --theme light --border 22 --output figures/architecture-v4.svg figures/architecture-v4.drawio
