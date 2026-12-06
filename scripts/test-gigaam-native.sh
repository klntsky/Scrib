#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 /path/to/gigaam-v4-rnnt-q8_0.gguf /path/to/ggml-tiny.bin" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
model="$(realpath "$1")"
legacy="$(realpath "$2")"
build="$(mktemp -d /dev/shm/scrib-gigaam-test.XXXXXX)"
trap 'rm -rf "$build"' EXIT
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
cmake -S "$root/app/src/test/native" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target scrib_transcribe
javac -d "$build/classes" "$root/app/src/test/native/TranscribeLib.java"
ln -s "$model" "$build/renamed-import.gguf"
java -Djava.io.tmpdir="$build" -Djava.library.path="$build" -cp "$build/classes" \
    org.scrib.transcriber.TranscribeLib "$build/renamed-import.gguf" \
    "$root/app/src/local/assets/jfk.wav" "$legacy"
