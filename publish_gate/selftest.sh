#!/bin/sh
# Self-test for publish_gate/prepublish_gate.sh.
#
# Builds disposable fixtures under $TMPDIR and proves that the gate:
#   1. FAILS a tree with a missing LICENSE, secrets, and oversized files;
#   2. PASSES a minimal, clean tree;
#   3. runs against this repository and regenerates GATE_REPORT.md.
#
# ISA v0.1 prototype directories are skipped when absent from this sandbox.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$HERE/.." && pwd)
GATE="$HERE/prepublish_gate.sh"

if ! command -v python3 >/dev/null 2>&1; then
    echo "FAIL: python3 is required" >&2
    exit 1
fi
if [ ! -x "$GATE" ]; then
    echo "FAIL: $GATE is not executable" >&2
    exit 1
fi

TMP_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/opennpu-gate-selftest.XXXXXX")
cleanup() {
    rm -rf "$TMP_ROOT"
}
trap cleanup EXIT HUP INT TERM

FAILURES=0

pass() {
    printf '  ok: %s\n' "$1"
}

fail() {
    printf '  FAIL: %s\n' "$1"
    FAILURES=$((FAILURES + 1))
}

expect_rc() {
    expected=$1
    actual=$2
    label=$3
    if [ "$actual" -eq "$expected" ]; then
        pass "$label (exit $actual)"
    else
        fail "$label (expected exit $expected, got $actual)"
    fi
}

expect_contains() {
    file=$1
    needle=$2
    label=$3
    if [ -f "$file" ] && grep -Fq -- "$needle" "$file"; then
        pass "$label"
    else
        fail "$label (missing '$needle' in $file)"
    fi
}

echo "== 1. bad fixture: missing LICENSE, secrets, large files =="
BAD="$TMP_ROOT/bad"
mkdir -p "$BAD/src" "$BAD/build" "$BAD/obj_dir" "$BAD/.github"
printf '# Bad fixture\n\nNo license on purpose.\n' > "$BAD/README.md"

# Secret material of several kinds.
printf 'OPENNPU_API_KEY=sk-live-1234567890abcdef\n' > "$BAD/.env"
cat > "$BAD/src/config.py" <<'PYCODE'
AWS_ACCESS_KEY_ID = "AKIAZ7Q2X9W4M8N6P3R5"
PASSWORD = "hunter2hunter2"
HOME_DIR = "/home/alice/private/opennpu"
PYCODE
{
    printf '%s\n' "-----BEGIN RSA PRIVATE KEY-----"
    printf '%s\n' "MIIBOgIBAAJBAKfakefakefakefakefakefakefakefakefakefakefake"
    printf '%s\n' "-----END RSA PRIVATE KEY-----"
} > "$BAD/deploy_key.pem"
printf 'machine example login user password hunter2\n' > "$BAD/id_rsa"

# Artifacts and oversized files.
printf 'not a real object file\n' > "$BAD/build/main.o"
printf 'not a real simulator\n' > "$BAD/obj_dir/sim"
printf 'placeholder archive\n' > "$BAD/bundle.zip"
dd if=/dev/zero of="$BAD/big.bin" bs=1M seek=6 count=1 2>/dev/null
dd if=/dev/zero of="$BAD/huge.bin" bs=1M seek=101 count=1 2>/dev/null

printf '# intentionally incomplete\nbuild/\n' > "$BAD/.gitignore"

BAD_RC=0
"$GATE" "$BAD" --report "$TMP_ROOT/bad-report.md" --quiet || BAD_RC=$?
expect_rc 1 "$BAD_RC" "bad fixture is rejected"
expect_contains "$TMP_ROOT/bad-report.md" "Result: FAIL" "bad report is FAIL"
expect_contains "$TMP_ROOT/bad-report.md" "root-license" "missing LICENSE is reported"
expect_contains "$TMP_ROOT/bad-report.md" "secret-scan" "secret scan is reported"
expect_contains "$TMP_ROOT/bad-report.md" "size-thresholds" "large-file thresholds are reported"

echo
echo "== 2. good fixture: minimal GitHub-ready tree =="
GOOD="$TMP_ROOT/good"
mkdir -p "$GOOD/.github/ISSUE_TEMPLATE" "$GOOD/.github/workflows" \
    "$GOOD/publish_gate/github" "$GOOD/docs"
cp "$REPO_ROOT/LICENSE" "$GOOD/LICENSE"
cat > "$GOOD/NOTICE" <<'EOF'
OpenNPU test fixture
Copyright 2026 Example Authors
Licensed under the Apache License, Version 2.0.
EOF
printf '# Good fixture\n\nMinimal clean tree for the publish gate self-test.\n' > "$GOOD/README.md"
printf '# Contributing\n\nRun the tests.\n' > "$GOOD/CONTRIBUTING.md"
printf '# Security\n\nReport privately.\n' > "$GOOD/SECURITY.md"
printf '# Code of Conduct\n\nBe respectful.\n' > "$GOOD/CODE_OF_CONDUCT.md"
printf '# Third-party licenses\n\nAll fixture code is Apache-2.0. No third-party weights.\n' > "$GOOD/docs/third_party_licenses.md"
printf -- '- type: bug\n  title: Bug\n' > "$GOOD/.github/ISSUE_TEMPLATE/bug.yml"
printf '# Pull request\n\n- [ ] Tests pass\n- [ ] No secrets\n' > "$GOOD/.github/PULL_REQUEST_TEMPLATE.md"
cat > "$GOOD/.github/workflows/ci.yml" <<'EOF'
name: fixture ci
on:
  push:
    branches: [main]
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - run: echo ok
EOF
cat > "$GOOD/.gitignore" <<'EOF'
build/
obj_dir/
*.o
*.so
*.a
*.ko
*.vcd
*.fst
*.zip
*.whl
.env
__pycache__/
EOF
cp "$HERE/github/isa_v01_gate.yml" "$GOOD/publish_gate/github/isa_v01_gate.yml"

GOOD_RC=0
"$GATE" "$GOOD" --report "$TMP_ROOT/good-report.md" --quiet || GOOD_RC=$?
expect_rc 0 "$GOOD_RC" "good fixture passes"
expect_contains "$TMP_ROOT/good-report.md" "Result: PASS" "good report is PASS"
expect_contains "$TMP_ROOT/good-report.md" "Apache-2.0" "good report detects Apache-2.0"

echo
echo "== 3. current repository =="
for proto in isa_v01_rtl isa_v01_compiler; do
    if [ ! -d "$REPO_ROOT/$proto" ]; then
        echo "  [SKIP] $proto/ is not present in this sandbox; prototype checks were skipped"
    fi
done

REPO_RC=0
"$GATE" "$REPO_ROOT" --report "$HERE/GATE_REPORT.md" --quiet || REPO_RC=$?
expect_rc 0 "$REPO_RC" "repository gate run passes (warnings allowed)"
expect_contains "$HERE/GATE_REPORT.md" "OpenNPU publish gate report" "repository report was written"
expect_contains "$HERE/GATE_REPORT.md" "Sensitive information" "repository report covers secrets"

echo
if [ "$FAILURES" -ne 0 ]; then
    echo "SELFTEST FAILED: $FAILURES assertion(s) failed"
    exit 1
fi
echo "SELFTEST PASSED"
echo "Repository report: $HERE/GATE_REPORT.md"
