#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${DRAWIO:-drawio}" --disable-gpu --export --format svg --theme light --border 22 --output figures/architecture-v4.svg figures/architecture-v4.drawio
for fmt in svg pdf; do
  "${DRAWIO:-drawio}" --disable-gpu --theme light --export --format "$fmt" --crop --border 20 --output "figures/main.$fmt" figures/main.drawio
done
