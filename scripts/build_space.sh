#!/usr/bin/env bash
# Assemble the static Hugging Face Space in a clean folder: exactly what the deploy job uploads.
#
#   bash scripts/build_space.sh [output_dir]      # default: build/space
#
# Contents: space/* (README with the Space config, index.html, app.js, preprocess.js,
# style.css, config.json, examples/) and LICENSE. No Python and no model: the page downloads
# model.onnx from the Hugging Face Hub and runs it in the browser. The deploy step rewrites
# config.json with the model repository and revision to serve.
set -euo pipefail

cd "$(dirname "$0")/.."
OUT="${1:-build/space}"

case "$OUT" in
  "" | "/" | "." | ".." | "$HOME") echo "Refusing to use '$OUT' as output folder" >&2; exit 1 ;;
esac

rm -rf "$OUT"
mkdir -p "$OUT"

cp -R space/. "$OUT/"
cp LICENSE "$OUT/"

# Nothing local-only in the Space.
find "$OUT" -type f \( -name ".DS_Store" -o -name "*.onnx" -o -name "*.pt" \) -delete

echo "Space assembled in $OUT ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
