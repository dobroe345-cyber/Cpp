#!/bin/bash
# Release build of Mini-Rust (needs the Emscripten SDK on PATH, tested with 3.1.58).
#   bash build.sh            -> prepare Max FPS sources, then build game.js + game.wasm
#   bash build.sh profile    -> same plus -DPROF: one "PROF {...}" line every 15 frames in the browser console
set -e
cd "$(dirname "$0")"
# Materialize the renderer and settings together on first build only. The
# updater checks both inputs before writing and refuses unrelated revisions.
if ! grep -q '^static const char\* liteSurface =' main.cpp || ! grep -q "n:'Максимум FPS'" index.html; then
  python3 tools/apply_max_fps.py
fi
FLAGS="-O3 -flto -std=c++17 -DNDEBUG -fno-rtti \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=67108864 -sMALLOC=emmalloc \
  -sFILESYSTEM=0 -sENVIRONMENT=web -sGL_TRACK_ERRORS=0 -sASSERTIONS=0 \
  -sEXPORTED_RUNTIME_METHODS=cwrap"
[ "$1" = "profile" ] && FLAGS="$FLAGS -DPROF"
em++ main.cpp $FLAGS -o game.js
ls -l game.js game.wasm
