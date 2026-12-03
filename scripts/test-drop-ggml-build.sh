#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
target="$work/target"
failures=0

make() { mkdir -p "$(dirname "$1")" && echo data > "$1"; }

for profile in release r x86_64-unknown-linux-gnu/release; do
  make "$target/$profile/build/transcribe-cpp-sys/aaaa/out/build/libtranscribe.a"
  make "$target/$profile/build/transcribe-cpp-sys/aaaa/run/output"
  make "$target/$profile/build/transcribe-cpp-sys/aaaa/fingerprint/run-build-script-build-script-build"
  make "$target/$profile/build/transcribe-cpp-sys/bbbb/out/build_script_build"
  make "$target/$profile/build/transcribe-cpp-sys/cccc/fingerprint/lib-transcribe_cpp_sys"
  make "$target/$profile/build/transcribe-cpp/0000/out/libtranscribe_cpp-0000.rlib"
  make "$target/$profile/build/transcribe-cpp/0000/fingerprint/lib-transcribe_cpp"
  make "$target/$profile/build/ring/1111/run/output"
done
make "$target/release/build/transcribe-cpp-sys/dddd/out/build/transcribe-cpp-sys/file"

check() {
  if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got [$2] want [$3]"; failures=$((failures + 1)); fi
}

output="$("$here/drop-ggml-build.sh" "$target")"
echo "$output" | sed 's/^/     /'

left="$(cd "$target" && find . -type d -name 'transcribe-cpp-sys' | wc -l | tr -d ' ')"
check "every transcribe-cpp-sys build directory is gone" "$left" "0"

kept="$(cd "$target" && find . -type f | grep -c -E 'build/(transcribe-cpp|ring)/' | tr -d ' ')"
check "other crates stay" "$kept" "9"

case "$output" in *"removed 3 directories"*) echo "ok   the summary counts the directories" ;; *) echo "FAIL summary: $output"; failures=$((failures + 1)) ;; esac

output="$("$here/drop-ggml-build.sh" "$target")"
case "$output" in *"no transcribe-cpp-sys"*) echo "ok   a second run finds nothing" ;; *) echo "FAIL second run: $output"; failures=$((failures + 1)) ;; esac

status=0
"$here/drop-ggml-build.sh" "$work/missing" > /dev/null 2>&1 || status=$?
check "a missing target directory is an error" "$status" "2"

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all checks passed"
