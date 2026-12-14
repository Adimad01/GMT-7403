#!/usr/bin/env bash
# Rebuild raw/osm_geometries.jsonl (346 MB, 11,942 geometries) from the gzipped parts.
# GitHub refuses files over 100 MB, so the file is stored as 5 parts of ~19 MB.
# Each part holds whole lines, so a part can also be read on its own.
#
#   bash data/wikipedia/rebuild_osm_geometries.sh
set -euo pipefail
cd "$(dirname "$0")/raw"
out=osm_geometries.jsonl
cat osm_geometries_parts/osm_geometries.part*.jsonl.gz | gunzip > "$out.tmp"
expected=$(cut -d' ' -f1 osm_geometries_parts/SHA256SUMS)
actual=$(sha256sum "$out.tmp" | cut -d' ' -f1)
if [ "$expected" != "$actual" ]; then
    rm -f "$out.tmp"
    echo "checksum mismatch: expected $expected, got $actual" >&2
    exit 1
fi
mv "$out.tmp" "$out"
echo "rebuilt $(pwd)/$out ($(wc -l < "$out") lines, sha256 ok)"
