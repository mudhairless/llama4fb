#!/bin/sh
# Launcher for rpg_village (llama_fb wrapper version). Ensures the forked llama.cpp shared libs are found.
#
# Usage:
#   ./run_rpg_village.sh /path/to/llama.cpp
#   LLAMA_CPP_DIR=/path/to/llama.cpp ./run_rpg_village.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

LLAMA_CPP="${LLAMA_CPP_DIR:-}"
# If first arg doesn't start with -, treat as LLAMA_CPP
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then
    LLAMA_CPP="$1"
    shift
fi
# second arg could be build dir if not starting with -
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then
    LLAMA_BUILD_ARG="$1"
    shift
else
    LLAMA_BUILD_ARG=""
fi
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

if [ -n "$LLAMA_BUILD_ARG" ]; then
    LLAMA_BUILD="$LLAMA_BUILD_ARG"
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

EXE="$SCRIPT_DIR/rpg_village"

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
    sh "$SCRIPT_DIR/build_rpg_village.sh" "$LLAMA_CPP"
fi

cd "$SCRIPT_DIR"
exec "$EXE" "$@"
