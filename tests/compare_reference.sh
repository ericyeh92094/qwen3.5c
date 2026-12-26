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

# The reference gets the two behaviour fixes made since, so that only refactoring is compared:
# recalling from the decayed recurrent state, and not ending replies at token 0.
git show "$REFERENCE:runq.c" | sed \
    -e 's/memory += state\[i \* p->linear_value_head_dim + d\] \* k\[i\];/memory += state[i * p->linear_value_head_dim + d] * decay * k[i];/' \
    -e 's/fread(&t->bos_token_id, sizeof(int), 1, file);/& if (t->bos_token_id == 0) t->bos_token_id = -1;/' \
    > "$work/reference.c"
if ! grep -q '\* decay \* k\[i\]' "$work/reference.c" || ! grep -q 'bos_token_id = -1' "$work/reference.c"; then
    echo "could not apply the known fixes to $REFERENCE" >&2
    exit 1
fi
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
        for cli in reference-cli cli; do
            # chat reads its prompt from stdin so that it ends at EOF: with -i it restarts
            # forever if the model fills the context without ending its turn
            case $options in
                *chat*) printf '%s\n' "$prompt" | "$work/$cli" "$checkpoint" -c "$ctx" $options ;;
                *) "$work/$cli" "$checkpoint" -c "$ctx" $options -i "$prompt" ;;
            esac 2>/dev/null | LC_ALL=C sed 's/\[inference\].*//' > "$work/$cli.text"
        done
        test -s "$work/cli.text"
        cmp "$work/reference-cli.text" "$work/cli.text"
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
