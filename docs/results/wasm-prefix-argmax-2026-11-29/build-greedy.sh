#!/usr/bin/env bash
# Run from the checkout root with the Emscripten SDK active.
set -eu
build=${1:?Provide the fma-threads CMake build directory}
dest=${2:?Provide a new or existing output directory}
mkdir -p "$dest"
em++ "$(dirname "$0")/greedy.cpp" -Iinclude -I"$build/_deps/wasm_json-src/single_include" \
  "$build/libqwen35x_core.a" "$build/libqwen35_utf8proc.a" \
  -std=c++20 -O3 -msimd128 -mrelaxed-simd -pthread -fexceptions \
  -sMODULARIZE=1 -sEXPORT_NAME=createTextModule -sENVIRONMENT=web,worker \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=67108864 -sMAXIMUM_MEMORY=2147483648 \
  -sSTACK_SIZE=2097152 -sFORCE_FILESYSTEM=1 -lworkerfs.js \
  -sPTHREAD_POOL_SIZE=5 -sPTHREAD_POOL_SIZE_STRICT=2 \
  "-sINCOMING_MODULE_JS_API=['locateFile','mainScriptUrlOrBlob','printErr']" \
  "-sEXPORTED_FUNCTIONS=['_load_text_model','_generate']" "-sEXPORTED_RUNTIME_METHODS=['ccall','FS','WORKERFS']" \
  -o "$dest/greedy.js"
