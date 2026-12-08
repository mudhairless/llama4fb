#!/bin/sh
# Launcher for procedural_describer. Ensures the forked llama.cpp shared libs are found.
#
# Usage:
#   ./run_procedural_describer.sh /path/to/llama.cpp [build_dir] [extra args...]
#   LLAMA_CPP_DIR=/path/to/llama.cpp ./run_procedural_describer.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

LLAMA_CPP="${1:-${LLAMA_CPP_DIR:-}}"
if [ -z "$LLAMA_CPP" ]; then
    LLAMA_CPP="$PROJECT_DIR/vendor/llama.cpp"
    USING_SUBMODULE=1
    if [ ! -f "$LLAMA_CPP/CMakeLists.txt" ]; then
        echo "llama.cpp submodule not populated at $LLAMA_CPP" >&2
        echo "Run: git submodule update --init" >&2
        exit 1
    fi
fi
LLAMA_CPP="$(cd "$LLAMA_CPP" && pwd)"
if [ $# -gt 0 ]; then shift; fi

if [ -n "${1:-}" ] && [ -d "$1" ]; then
    LLAMA_BUILD="$1"
    shift
elif [ -n "${LLAMA_BUILD_DIR:-}" ]; then
    LLAMA_BUILD="$LLAMA_BUILD_DIR"
elif [ -f "$LLAMA_CPP/build-cuda/bin/libggml-cuda.so" ]; then
    LLAMA_BUILD="$LLAMA_CPP/build-cuda/bin"
elif [ -f "$LLAMA_CPP/build-vulkan/bin/libggml-vulkan.so" ]; then
    LLAMA_BUILD="$LLAMA_CPP/build-vulkan/bin"
elif [ -n "${USING_SUBMODULE:-}" ] && [ ! -d "$LLAMA_CPP/build-cuda/bin" ] && [ ! -d "$LLAMA_CPP/build-vulkan/bin" ] && [ ! -d "$LLAMA_CPP/build/bin" ]; then
    echo "Vendored llama.cpp has no build tree. From vendor/llama.cpp, run:" >&2
    echo "  cmake -B build-cuda -DGGML_CUDA=ON" >&2
    echo "  cmake --build build-cuda --config Release -j" >&2
    exit 1
else
    LLAMA_BUILD="$LLAMA_CPP/build/bin"
fi

EXE="$SCRIPT_DIR/procedural_describer"

REQUIRED="libllama.so libggml.so libggml-base.so libggml-cpu.so"
MISSING=0
for lib in $REQUIRED; do
    if [ ! -f "$LLAMA_BUILD/$lib" ] && [ ! -f "$LLAMA_BUILD/${lib}.0" ]; then
        echo "MISSING: $lib (looked in $LLAMA_BUILD)" >&2
        MISSING=1
    fi
done
if [ "$MISSING" -ne 0 ]; then
    echo "Build llama.cpp first." >&2
    exit 1
fi

export LD_LIBRARY_PATH="$LLAMA_BUILD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ ! -x "$EXE" ]; then
    echo "Binary missing, building..."
    sh "$SCRIPT_DIR/build_procedural_describer.sh" "$LLAMA_CPP"
fi

cd "$SCRIPT_DIR"
exec "$EXE" "$@"
