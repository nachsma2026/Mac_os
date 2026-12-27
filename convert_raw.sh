#!/bin/zsh
set -e

if [ $# -lt 1 ]; then
  echo "Usage: ./convert_raw.sh <path-to-file.raw>"
  exit 1
fi

INPUT_ABS="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
INPUT_DIR="$(dirname "$INPUT_ABS")"
INPUT_BASE="$(basename "$INPUT_ABS")"
STEM="${INPUT_BASE%.*}"
OUT_DIR="${INPUT_DIR}/Metavision_Output"

mkdir -p "$OUT_DIR"

echo "Converting: $INPUT_BASE"
echo "Output dir: $OUT_DIR"

/Users/nachshonmamou/.orbstack/bin/docker run --rm --platform linux/amd64 \
  -v "${INPUT_DIR}:/data" \
  metavision-openeb \
  bash -c "metavision_file_to_video -i \"/data/${INPUT_BASE}\" -o \"/data/Metavision_Output/${STEM}.avi\" && metavision_file_to_csv -i \"/data/${INPUT_BASE}\" -o \"/data/Metavision_Output/${STEM}.csv\""

echo "Done: ${OUT_DIR}/${STEM}.avi and ${OUT_DIR}/${STEM}.csv"
