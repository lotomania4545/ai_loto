#!/usr/bin/env bash
set -euo pipefail
source_db=${1:?SQLite source required}
snapshot=${2:?Backup destination required}
restore_dir=$(mktemp -d)
trap 'rm -rf -- "$restore_dir"' EXIT

cli=(python -m src.evo_loto.cli)
"${cli[@]}" --db "$source_db" system backup --output "$snapshot"
if [[ $(wc -c < "$snapshot") -ge 67108864 ]]; then
  echo "Backup exceeds the 64 MiB limit" >&2
  exit 2
fi
restored="$restore_dir/evo-loto.sqlite3"
cp -- "$snapshot" "$restored"
"${cli[@]}" --db "$restored" system doctor
