#!/bin/zsh
set -e

INPUT_DIR="${1:-Tagged_data/raw}"
MAX_FILES="${2:-0}"

INPUT_ABS="$(cd "$INPUT_DIR" && pwd)"
OUT_DIR="${INPUT_ABS}/Metavision_Output"
mkdir -p "$OUT_DIR"

echo "Input dir:  $INPUT_ABS"
echo "Output dir: $OUT_DIR"
echo "Max files:  ${MAX_FILES} (0 = all)"

/Users/nachshonmamou/.orbstack/bin/docker run --rm --platform linux/amd64 \
  -v "${INPUT_ABS}:/data" \
  -e MAX_FILES="$MAX_FILES" \
  metavision-openeb \
  bash -c '
    converted=0
    skipped=0
    for f in /data/*.raw; do
      [ -e "$f" ] || continue
      base="$(basename "$f")"
      stem="${base%.*}"
      out_csv="/data/Metavision_Output/${stem}.csv"

      if [ -f "$out_csv" ]; then
        skipped=$((skipped + 1))
        continue
      fi

      echo "[Converting] $base -> ${stem}.csv"
      metavision_file_to_csv -i "$f" -o "$out_csv"
      converted=$((converted + 1))

      if [ "$MAX_FILES" -gt 0 ] && [ "$converted" -ge "$MAX_FILES" ]; then
        echo "Reached MAX_FILES=$MAX_FILES, stopping."
        break
      fi
    done
    echo "Summary: converted=$converted, skipped_existing=$skipped"
  '
