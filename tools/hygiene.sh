#!/bin/sh
# Repository hygiene and dependency audit (CLAUDE.md, "Privacy / repo
# hygiene"). Run once per Phase Review, before the final full gate:
#
#     tools/hygiene.sh
#
# Scans every tracked file and every untracked file the ignore rules do
# not exclude for local paths, `../` references outside the repository, and agent
# session trailers; scans every commit message for an agent session
# trailer; then runs `cargo audit` against `Cargo.lock`.
# Exit 0 when clean; exit 1 after printing every hit.
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo_root"

# A pattern requires a path component or the form a tool writes, so a
# document that names the pattern (this script) does not match it.
paths='/(Users|home)/[A-Za-z0-9._-]+|/private/(tmp|var)/[A-Za-z0-9._-]+|/var/folders/[A-Za-z0-9._-]+|/tmp/claude[A-Za-z0-9._-]*|(^|[^[:alnum:]])~/[A-Za-z0-9._-]+|[A-Za-z]:[\\/]Users[\\/]'
trailers='Co-Authored-By: Claude <|Generated with \[Claude Code\]|Claude-Session:[[:space:]]*[^[:space:]]|claude\.ai/code/[A-Za-z0-9_-]|<noreply@anthropic\.com>'

failed=0
file_list=$(mktemp "${TMPDIR:-/tmp}/yawgpu-hygiene.XXXXXX")
trap 'rm -f "$file_list" "$file_list.scan" "$file_list.hits" "$file_list.files"' EXIT HUP INT TERM
git ls-files --cached --others --exclude-standard >"$file_list"
gitlinks=$(git ls-files -s | sed -n 's/^160000 [^	]*	//p')

while IFS= read -r file; do
    case "$file" in
        tools/hygiene.sh)
            continue
            ;;
    esac
    # Submodules are outside the scan.
    case "
$gitlinks
" in
        *"
$file
"*) continue ;;
    esac
    if [ ! -f "$file" ]; then
        continue
    fi
    printf '%s\0' "$file"
done <"$file_list" >"$file_list.scan"

scan_pattern() {
    # Binary files are outside the scan.
    xargs -0 grep -IHnE -- "$1" <"$file_list.scan" >"$file_list.hits" || :
    if [ -s "$file_list.hits" ]; then
        cat "$file_list.hits"
        cut -d: -f1 "$file_list.hits" | sort -u >"$file_list.files"
        while IFS= read -r file; do
            echo "hygiene: $2 in $file" >&2
        done <"$file_list.files"
        failed=1
    fi
}

scan_pattern "$paths" 'local path'
scan_pattern "$trailers" 'agent session trailer'

# A `../` reference has to name something in this repository: after its
# leading `../` steps are taken from the file's directory, the first path
# component must exist there or in a directory above, inside the
# repository root. Anything else points at a checkout outside the
# repository.
parent_ref='(^|[^.[:alnum:]_/-])(\.\./)+[A-Za-z0-9_][A-Za-z0-9._-]*'
xargs -0 grep -IHnoE -- "$parent_ref" <"$file_list.scan" >"$file_list.hits" || :
while IFS= read -r hit; do
    file=${hit%%:*}
    rest=${hit#*:}
    line=${rest%%:*}
    ref=..${rest#*..}
    case "$file" in
        */*) dir=${file%/*} ;;
        *) dir=. ;;
    esac
    name=$ref
    outside=0
    while :; do
        case "$name" in
            ../*)
                name=${name#../}
                case "$dir" in
                    .) outside=1 ;;
                    */*) dir=${dir%/*} ;;
                    *) dir=. ;;
                esac
                ;;
            *) break ;;
        esac
    done
    # Sentence punctuation is not part of the name.
    while :; do
        case "$name" in
            *.) name=${name%.} ;;
            *) break ;;
        esac
    done
    found=0
    if [ "$outside" -eq 0 ]; then
        while :; do
            if [ -e "$dir/$name" ]; then
                found=1
                break
            fi
            case "$dir" in
                .) break ;;
                */*) dir=${dir%/*} ;;
                *) dir=. ;;
            esac
        done
    fi
    if [ "$found" -eq 0 ]; then
        echo "$file:$line:$ref"
        echo "hygiene: reference outside the repository in $file" >&2
        failed=1
    fi
done <"$file_list.hits"

# Every commit message, for an agent session trailer. This is the one
# history scan: one `git log` over the messages, not the blobs.
if git log --all --format='%h %B' | grep -nE -- "$trailers"; then
    echo "hygiene: agent session trailer in a commit message" >&2
    failed=1
fi

# Known vulnerabilities in the locked dependency set (RustSec advisory
# database). Install with `cargo install cargo-audit --locked`.
if ! cargo audit --version >/dev/null 2>&1; then
    echo "hygiene: cargo-audit is not installed (cargo install cargo-audit --locked)" >&2
    failed=1
elif ! cargo audit; then
    echo "hygiene: cargo audit reported a vulnerability or could not run" >&2
    failed=1
fi

exit "$failed"
