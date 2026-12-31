#!/bin/sh
# Apply the GitHub-ready scaffold on a NEW branch.
#
# DEFAULT IS A DRY RUN. Nothing is created, copied, appended, or patched until
# --apply is supplied. This script never pushes, never tags, never calls the
# GitHub API, and never overwrites an existing file.
#
# Usage:
#   publish_gate/apply_github_scaffold.sh
#   publish_gate/apply_github_scaffold.sh --apply
#   publish_gate/apply_github_scaffold.sh --apply --branch github-ready
#   publish_gate/apply_github_scaffold.sh --apply --no-branch
#
# What it applies:
#   publish_gate/github/CODE_OF_CONDUCT.md          -> CODE_OF_CONDUCT.md
#   publish_gate/github/ISSUE_TEMPLATE/*.md         -> .github/ISSUE_TEMPLATE/
#   publish_gate/github/PULL_REQUEST_TEMPLATE.md    -> .github/PULL_REQUEST_TEMPLATE.md
#   publish_gate/gitignore.append                   -> appended to .gitignore
#   publish_gate/github/ci_permissions.patch        -> .github/workflows/ci.yml
#
# It refuses to run on a detached HEAD or (with --apply) on a dirty tree.
# Existing files are skipped, never overwritten. Review `git diff` before commit.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$HERE/.." && pwd)
GITHUB_DIR="$HERE/github"
GITIGNORE_APPEND="$HERE/gitignore.append"
PATCH="$GITHUB_DIR/ci_permissions.patch"
MARKER="# --- publish_gate scaffold: generic ignores (keep this marker) ---"

APPLY=0
BRANCH="github-ready"
NO_BRANCH=0

usage() {
    sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

fail() {
    echo "error: $*" >&2
    exit 1
}

run() {
    if [ "$APPLY" -eq 1 ]; then
        "$@"
    else
        printf '  [dry-run]'
        for arg in "$@"; do
            printf ' %s' "$arg"
        done
        printf '\n'
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --apply)
            APPLY=1
            ;;
        --branch)
            shift
            [ $# -gt 0 ] || fail "--branch requires a name"
            BRANCH=$1
            ;;
        --no-branch)
            NO_BRANCH=1
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

case "$BRANCH" in
    ""|-*)
        fail "invalid branch name: $BRANCH"
        ;;
esac

[ -d "$REPO_ROOT/.git" ] || git -C "$REPO_ROOT" rev-parse --git-dir >/dev/null 2>&1 \
    || fail "not a git repository: $REPO_ROOT"
[ -f "$REPO_ROOT/.gitignore" ] || fail "missing $REPO_ROOT/.gitignore"
[ -f "$REPO_ROOT/.github/workflows/ci.yml" ] || fail "missing .github/workflows/ci.yml"
[ -f "$GITIGNORE_APPEND" ] || fail "missing $GITIGNORE_APPEND"
[ -f "$PATCH" ] || fail "missing $PATCH"

CURRENT_BRANCH=$(git -C "$REPO_ROOT" symbolic-ref -q --short HEAD || true)
[ -n "$CURRENT_BRANCH" ] || fail "detached HEAD; switch to a local branch first"

DIRTY=$(git -C "$REPO_ROOT" status --porcelain)
if [ -n "$DIRTY" ]; then
    if [ "$APPLY" -eq 1 ]; then
        fail "working tree is dirty; commit or stash changes before --apply"
    fi
    echo "warning: working tree is dirty; --apply will refuse until it is clean" >&2
fi

echo "Repository: $REPO_ROOT"
echo "Current branch: $CURRENT_BRANCH"
if [ "$NO_BRANCH" -eq 1 ]; then
    echo "Branch action: stay on the current branch (--no-branch)"
elif git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$BRANCH"; then
    echo "Branch action: switch to existing branch '$BRANCH'"
else
    echo "Branch action: create and switch to '$BRANCH'"
fi

# Validate the patch before changing anything.
if grep -Eq '^permissions:' "$REPO_ROOT/.github/workflows/ci.yml"; then
    PATCH_NEEDED=0
else
    PATCH_NEEDED=1
    if ! git -C "$REPO_ROOT" apply --check "$PATCH"; then
        fail "ci_permissions.patch does not apply; update .github/workflows/ci.yml manually"
    fi
fi

if [ "$APPLY" -eq 0 ]; then
    echo
    echo "DRY RUN ONLY. No files will be changed. Re-run with --apply to execute."
fi

if [ "$NO_BRANCH" -eq 0 ]; then
    if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$BRANCH"; then
        run git -C "$REPO_ROOT" switch "$BRANCH"
    else
        run git -C "$REPO_ROOT" switch -c "$BRANCH"
    fi
fi

install_new() {
    src=$1
    dst=$2
    if [ -e "$dst" ]; then
        echo "  skip (exists, not overwritten): ${dst#"$REPO_ROOT"/}"
    else
        run cp "$src" "$dst"
    fi
}

echo
echo "Community files:"
install_new "$GITHUB_DIR/CODE_OF_CONDUCT.md" "$REPO_ROOT/CODE_OF_CONDUCT.md"
if [ -d "$REPO_ROOT/.github/ISSUE_TEMPLATE" ]; then
    :
else
    run mkdir -p "$REPO_ROOT/.github/ISSUE_TEMPLATE"
fi
install_new "$GITHUB_DIR/ISSUE_TEMPLATE/bug_report.md" \
    "$REPO_ROOT/.github/ISSUE_TEMPLATE/bug_report.md"
install_new "$GITHUB_DIR/ISSUE_TEMPLATE/feature_request.md" \
    "$REPO_ROOT/.github/ISSUE_TEMPLATE/feature_request.md"
install_new "$GITHUB_DIR/PULL_REQUEST_TEMPLATE.md" \
    "$REPO_ROOT/.github/PULL_REQUEST_TEMPLATE.md"

echo
echo "Git ignore rules:"
if grep -Fq -- "$MARKER" "$REPO_ROOT/.gitignore"; then
    echo "  skip: scaffold marker already present in .gitignore"
elif [ "$APPLY" -eq 1 ]; then
    {
        printf '\n%s\n' "$MARKER"
        cat "$GITIGNORE_APPEND"
        printf '%s\n' "# --- end publish_gate scaffold ---"
    } >> "$REPO_ROOT/.gitignore"
    echo "  appended generic ignore rules to .gitignore"
else
    echo "  [dry-run] append the following block to .gitignore:"
    printf '\n%s\n' "$MARKER"
    sed 's/^/    /' "$GITIGNORE_APPEND"
    printf '%s\n' "# --- end publish_gate scaffold ---"
fi

echo
echo "CI permissions:"
if [ "$PATCH_NEEDED" -eq 0 ]; then
    echo "  skip: .github/workflows/ci.yml already declares top-level permissions"
else
    run git -C "$REPO_ROOT" apply "$PATCH"
fi

echo
echo "Next steps (manual, after reviewing the diff):"
echo "  1. git -C \"$REPO_ROOT\" diff -- .gitignore .github CODE_OF_CONDUCT.md"
echo "  2. ./publish_gate/prepublish_gate.sh \"$REPO_ROOT\" --strict"
echo "  3. make build && make -C runtime test"
echo "  4. git -C \"$REPO_ROOT\" add .gitignore CODE_OF_CONDUCT.md .github"
echo "  5. git -C \"$REPO_ROOT\" commit -m \"chore: add GitHub-ready scaffolding\""
echo "  6. Push only to YOUR fork/new repository after review. NEVER push upstream."
echo
echo "This script did not push, tag, or call the GitHub API. It only copies"
echo "missing files and (with --apply) appends ignores / applies the CI patch."
echo "Re-run without --apply at any time to preview."
