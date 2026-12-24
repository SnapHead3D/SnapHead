#!/usr/bin/env bash
# Build the rasterizer and the broad phase of the contact check.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=$(realpath -m "${1:?provide an output directory}")
mkdir -p "$dest"
build() {
  g++ -O3 -std=c++17 -fPIC -shared -fno-ident -fno-record-gcc-switches -Wl,--build-id=none -s -o "$dest/$2" "$1"
}
build engine/snaphead/src/draw.cpp raster_cpu.so
build engine/core/constrained/bounds.cpp bounds.so
