#!/bin/sh
# Usage: compare_reference.sh [CHECKPOINT]; see `make compare-reference`.
set -eu
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags="-O3 ${CFLAGS:-} -D_FILE_OFFSET_BITS=64 -I."
link="${LDFLAGS:-} -lm"
context=${CONTEXT:-512}
max_new=${MAX_NEW:-48}

git show "$REFERENCE:runq.c" > "$work/reference.c"
$CC $flags "$work/reference.c" -o "$work/reference-cli" $link 2>/dev/null
$CC $flags runq.c -o "$work/cli" $link
$CC $flags -DREFERENCE_SOURCE="\"$work/reference.c\"" tests/dump_logits.c -o "$work/reference-dump" $link 2>/dev/null
$CC $flags -DRUNQ_LIBRARY -c runq.c -o "$work/library.o"
$CC $flags tests/dump_logits.c "$work/library.o" -o "$work/library-dump" $link

compare() {
    checkpoint=$1; ctx=$2; new=$3; prompt=$4
    "$work/reference-dump" "$checkpoint" "$ctx" "$prompt" "$new" "$work/a"
    "$work/library-dump" "$checkpoint" "$ctx" "$prompt" "$new" "$work/b"
    cmp "$work/a" "$work/b"
    for options in "-m generate -t 0" "-m generate -t 0.8 -p 0.9 -s 7" "-m chat -t 0"; do
        "$work/reference-cli" "$checkpoint" -c "$ctx" $options -i "$prompt" 2>/dev/null | head -c 4096 > "$work/a"
        "$work/cli" "$checkpoint" -c "$ctx" $options -i "$prompt" 2>/dev/null | head -c 4096 > "$work/b"
        # output is capped because chat mode restarts forever if the model never ends its turn;
        # timing statistics are the only expected difference
        LC_ALL=C sed 's/\[inference\].*//' "$work/a" > "$work/a.text"
        LC_ALL=C sed 's/\[inference\].*//' "$work/b" > "$work/b.text"
        cmp "$work/a.text" "$work/b.text"
    done
    echo "identical logits and CLI output: $(basename "$checkpoint"), prompt: $prompt"
}

if [ $# -gt 0 ]; then
    compare "$1" "$context" "$max_new" "The capital of France is"
    compare "$1" "$context" "$max_new" "請用一句話介紹台北。"
else
    for version in 1 2; do
        "$work/library-dump" --fixture "$work/random-v$version.bin" "$version"
        compare "$work/random-v$version.bin" 64 24 "hello world"
        compare "$work/random-v$version.bin" 64 24 "請用中文。"
    done
fi
