#!/usr/bin/env bash
# Verify dexter-metal has zero third-party linked dependencies:
#  - CMakeLists.txt mentions only system Apple frameworks / no third-party fetches
#  - otool -L on built binaries lists only /System/Library or /usr/lib libraries
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REQUIRE_BINARY=0
for arg in "$@"; do
  case "$arg" in
    --require-binary) REQUIRE_BINARY=1 ;;
    -h|--help) echo "usage: scripts/check_no_deps.sh [--require-binary]"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

FAILED=0
echo "[no-deps] checking CMakeLists.txt"
CMAKE_FILE="$ROOT/CMakeLists.txt"
if [ ! -f "$CMAKE_FILE" ]; then
  echo "  FAIL CMakeLists.txt missing"
  exit 1
fi
BAD_CMAKE="$(grep -Ein 'mlx|torch|python|pip|brew|homebrew|fetchcontent|externalproject|pkg_check_modules|find_package|vcpkg|conan|third_party|/usr/local|/opt/homebrew' "$CMAKE_FILE" || true)"
if [ -n "$BAD_CMAKE" ]; then
  echo "  FAIL forbidden third-party reference in CMakeLists.txt:"
  echo "$BAD_CMAKE" | sed 's/^/    /'
  FAILED=1
else
  echo "  OK no third-party references in CMakeLists.txt"
fi

# Framework names must be from the approved system set.
ALLOWED_FW="Foundation Metal ImageIO CoreGraphics CoreServices CoreFoundation Accelerate UniformTypeIdentifiers QuartzCore CoreVideo"
FW_LINE="$(sed -n '/set(DEXTER_FRAMEWORK_NAMES/,/)/p' "$CMAKE_FILE" | grep -v 'set(' | grep -v ')' | tr -s ' \n' ' ')"
BAD_FW=""
for fw in $FW_LINE; do
  case " $ALLOWED_FW " in
    *" $fw "*) ;;
    *) BAD_FW="$BAD_FW $fw" ;;
  esac
done
if [ -n "$BAD_FW" ]; then
  echo "  FAIL non-system framework(s) in DEXTER_FRAMEWORK_NAMES:$BAD_FW"
  FAILED=1
else
  echo "  OK frameworks are system-only: $FW_LINE"
fi

# Check static/link flags for anything non-system in CMake link commands (if configured).
for linktxt in "$ROOT"/build/CMakeFiles/*.dir/link.txt; do
  [ -f "$linktxt" ] || continue
  # -l and -L flags must not reference third-party libs; framework paths are filtered by otool below.
  bad="$(grep -Eo '\-l[^ ]+|\-L[^ ]+' "$linktxt" | grep -Ev '^\-l(c|m|objc|c\+\+|System|pthread)$' || true)"
  if [ -n "$bad" ] && echo "$bad" | grep -Eq 'mlx|python|torch|/usr/local|/opt/homebrew|/tmp|dexter'; then
    echo "  FAIL suspicious link flags in $(basename "$(dirname "$(dirname "$linktxt")")"): $bad"
    FAILED=1
  fi
done

CHECKED_BIN=0
for bin in "$ROOT/build/dexter-server" "$ROOT/build/dexter_parity" "$ROOT/build/test_vision" "$ROOT/build/test_text" "$ROOT/build/test_preproc"; do
  if [ ! -f "$bin" ]; then
    continue
  fi
  CHECKED_BIN=1
  echo "[no-deps] otool -L $(basename "$bin")"
  deps="$(otool -L "$bin" | tail -n +2 | awk '{print $1}')"
  bad=""
  for d in $deps; do
    case "$d" in
      /System/Library/*|/usr/lib/*) ;;
      *) bad="$bad $d" ;;
    esac
  done
  if [ -n "$bad" ]; then
    echo "  FAIL non-system dependencies:$bad"
    FAILED=1
  else
    echo "  OK $(echo "$deps" | wc -l | tr -d ' ') system libraries/frameworks only"
  fi
done

if [ "$CHECKED_BIN" = "0" ]; then
  if [ "$REQUIRE_BINARY" = "1" ]; then
    echo "  FAIL no built binaries found"
    FAILED=1
  else
    echo "  WARN no built binaries found (run scripts/build.sh); skipped otool check"
  fi
fi

if [ "$FAILED" -ne 0 ]; then
  echo "[no-deps] RESULT FAIL"
  exit 1
fi
echo "[no-deps] RESULT PASS"
exit 0
