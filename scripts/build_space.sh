#!/usr/bin/env bash
# Assemble the Hugging Face Space in a clean folder: exactly what the deploy job uploads.
#
#   bash scripts/build_space.sh [output_dir]      # default: build/space
#
# Contents: space/* (README with the Space config, app.py, requirements.txt, examples/),
# src/brain_tumor, api/, params.yaml and LICENSE. The model is not included: app.py
# downloads it from the Hugging Face Hub at start-up.
set -euo pipefail

cd "$(dirname "$0")/.."
OUT="${1:-build/space}"

case "$OUT" in
  "" | "/" | "." | ".." | "$HOME") echo "Refusing to use '$OUT' as output folder" >&2; exit 1 ;;
esac

rm -rf "$OUT"
mkdir -p "$OUT/src"

cp -R space/. "$OUT/"
cp -R src/brain_tumor "$OUT/src/"
cp -R api "$OUT/"
cp params.yaml LICENSE "$OUT/"

# No caches, build metadata or local-only files in the Space.
find "$OUT" -type d \( -name __pycache__ -o -name "*.egg-info" -o -name .pytest_cache \) \
  -prune -exec rm -rf {} +
find "$OUT" -type f \( -name "*.pyc" -o -name ".DS_Store" \) -delete

echo "Space assembled in $OUT ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
