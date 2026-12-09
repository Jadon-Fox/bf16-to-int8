#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/build"
CC="${CC:-gcc}"
"$CC" -std=c11 -O2 -march=x86-64-v3 -mno-avx512vnni -Wall -Wextra -Werror \
  -I"$ROOT/include" -o "$ROOT/build/pin_verify" "$ROOT/src/pin_verify.c" -lm
if objdump -d "$ROOT/build/pin_verify" | grep -iE '\bvpdp'; then
  echo "HARD_BLOCK: forbidden VNNI instruction emitted in build/pin_verify" >&2
  exit 1
fi
echo "BUILD_PIN_VERIFY_OK x86-64-v3 no-avx512vnni"
