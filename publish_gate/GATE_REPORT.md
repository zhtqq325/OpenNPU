# OpenNPU publish gate report

**Result: PASS WITH WARNINGS** · exit code `0`

| Field | Value |
| :--- | :--- |
| Target root | `/workspace/OpenNPU-pus0dykn` |
| Generated | `2026-12-31 19:28:06 +0800` |
| Gate version | `1.0.0` |
| Strict mode | no |
| Prototype requirement | optional |
| Tests | enabled |

## Summary

| Status | Count | Meaning |
| :--- | ---: | :--- |
| PASS | 17 | Check executed and matched expectations. |
| WARN | 7 | Not blocking, but review before publishing. |
| FAIL | 0 | Blocking; exit code is 1. |
| SKIP | 4 | Not executed; **not** a pass. |

> **Scope note:** 4 check(s) were skipped. A green result only covers checks that actually ran. For a final release gate, run with `--require-prototypes` where the ISA v0.1 prototype directories exist.

## Checks by category

### License & provenance

- **PASS** `root-license` — Detected Apache License 2.0 (Apache-2.0).
  - Evidence: `file=LICENSE`
  - Evidence: `size=11431 bytes`
  - Evidence: `sha256=4c9b6804ff0cd6f734cf357f285cac699a7a69bc1468b6bfbbf1ca662bf8796d`
  - Evidence: `first line=Apache License`
- **PASS** `notice` — NOTICE is present.
  - Evidence: `file=NOTICE`
  - Evidence: `first line=OpenNPU v1.0`
- **PASS** `component-licenses` — Found 1 component license file(s).
  - Evidence: `LICENSES/GPL-2.0-only.txt → GPL-2.0`
- **PASS** `agpl-scan` — No AGPL license text or AGPL SPDX headers detected.
  - Evidence: `scanned 492 files (excluding .git and publish_gate/)`
- **PASS** `agpl-documentation` — AGPL-3.0 is documented as external-evaluation-only and not redistributed; no AGPL code or SPDX headers were found.
  - Evidence: `file=docs/third_party_licenses.md`
  - Evidence: `policy markers present: no committed third-party weights; external-evaluation-only policy; never redistributed; zero AGPL code; YOLOv8n marked external-only`
  - Evidence: `AGPL line: No third-party pretrained model weights are committed to this Git repository. Compiled binary packs distributed separately through GitHub Releases or Hugging Face Hub carry upstream terms. External evaluation-only models (including Ultralyt`
  - Evidence: `AGPL line: | **YOLOv8n ('yolov8n.pt')** | 'ultralytics/ultralytics' ('27f858f2...') | **AGPL-3.0** | **External evaluation weights ONLY — zero AGPL code or weights redistributed** |`
  - Fix: Keep the policy text and re-check before each release. This is a documentation review, not a legal conclusion; copyright holders should confirm the final distribution policy.
- **PASS** `vendored-code` — No vendored third-party directories detected.
  - Evidence: `checked: third_party/, thirdparty/, vendor/, external/`
- **PASS** `model-weights` — No large model weight files detected.
  - Evidence: `no weight file >= 1 MiB found`
  - Evidence: `3 small fixture(s) below 1 MiB: runtime/llama_backend/fixtures/q4_0_decode_block_t1/gguf_input.gguf (326.9 KiB), runtime/llama_backend/fixtures/q4_0_gemv_t1/gguf_input.gguf (72.3 KiB), runtime/llama_backend/fixtures/q4_0_gemv_t4/gguf_input.gguf (72.3 KiB)`
- **SKIP** `prototype-license:isa_v01_rtl` — isa_v01_rtl/ is not present in this checkout; license/header check skipped.
  - Evidence: `expected directory: isa_v01_rtl/`
  - Fix: Run the gate where the prototype exists before publishing it.
- **SKIP** `prototype-license:isa_v01_compiler` — isa_v01_compiler/ is not present in this checkout; license/header check skipped.
  - Evidence: `expected directory: isa_v01_compiler/`
  - Fix: Run the gate where the prototype exists before publishing it.

### Sensitive information

- **PASS** `secret-scan` — No API keys, tokens, private keys, .env files, or personal paths matched.
  - Evidence: `435 text files scanned`
  - Evidence: `.git/ and publish_gate/ excluded; binary files skipped`

### Large files & build artifacts

- **WARN** `size-thresholds` — 1 file(s) are 5 MiB or larger (0 at/above the 50 MiB warning line).
  - Evidence: `18.77 MiB — fpga/zcu102/fixtures/smoke_high_ddr_stitch/image.bin (tracked)`
  - Fix: Review whether these files belong in Git. GitHub warns above 50 MiB and rejects above 100 MiB. Prefer release/Hugging Face assets or documented Git LFS; note that LFS adds clone cost and quotas.
- **PASS** `artifact-scan` — No tracked build artifacts found.
  - Evidence: `1 ignored build artifact(s) present in the working tree (not publishable)`
- **WARN** `gitignore-coverage` — .gitignore lacks generic coverage for 5 artifact/secret pattern(s).
  - Evidence: `file=.gitignore`
  - Evidence: `missing generic pattern(s): obj_dir/, *.zip, *.whl, *.ko, .env`
  - Evidence: `Scoped rules may still cover current paths; add generic rules so new prototype directories cannot slip through.`
  - Fix: Add the missing patterns (for example build/, obj_dir/, *.zip, *.whl, *.ko, .env) without deleting existing scoped rules. Scaffold: publish_gate/gitignore.append → .gitignore; apply with publish_gate/apply_github_scaffold.sh.

### GitHub community standards

- **PASS** `readme` — README is present and non-empty.
  - Evidence: `file=README.md`
  - Evidence: `size=22163 bytes`
  - Evidence: `first line=<p align="center">`
- **PASS** `contributing` — Contributing guide is present.
  - Evidence: `CONTRIBUTING.md`
- **PASS** `security` — Security policy is present.
  - Evidence: `SECURITY.md`
- **WARN** `code-of-conduct` — Code of conduct is missing.
  - Evidence: `expected one of: CODE_OF_CONDUCT.md, CODE_OF_CONDUCT.rst, CODE_OF_CONDUCT.txt, CODE-OF-CONDUCT.md`
  - Fix: Add CODE_OF_CONDUCT.md. GitHub surfaces these files in the community health profile and in the security tab. Scaffold: publish_gate/github/CODE_OF_CONDUCT.md → CODE_OF_CONDUCT.md; apply with publish_gate/apply_github_scaffold.sh.
- **WARN** `issue-templates` — No issue templates found.
  - Evidence: `expected .github/ISSUE_TEMPLATE/*.yml or .github/ISSUE_TEMPLATE.md`
  - Fix: Add bug/feature/hardware issue templates so reports include reproduction, board, toolchain, and log details. Scaffold: publish_gate/github/ISSUE_TEMPLATE → .github/ISSUE_TEMPLATE/; apply with publish_gate/apply_github_scaffold.sh.
- **WARN** `pr-template` — No pull request template found.
  - Evidence: `expected .github/PULL_REQUEST_TEMPLATE.md`
  - Fix: Add a PR template with test commands, hardware/toolchain notes, license confirmation, and a no-secrets checklist. Scaffold: publish_gate/github/PULL_REQUEST_TEMPLATE.md → .github/PULL_REQUEST_TEMPLATE.md; apply with publish_gate/apply_github_scaffold.sh.

### Test gate

- **SKIP** `isa_v01_rtl` — isa_v01_rtl/ is not present; RTL lint/test were not executed.
  - Evidence: `expected directory: isa_v01_rtl/`
  - Fix: Run the gate on the branch containing isa_v01_rtl/ before publishing. Use --require-prototypes to make absence fatal.
- **SKIP** `isa_v01_compiler` — isa_v01_compiler/ is not present; Python tests were not executed.
  - Evidence: `expected directory: isa_v01_compiler/`
  - Fix: Run the gate on the branch containing isa_v01_compiler/ before publishing. Use --require-prototypes to make absence fatal.

### Git hygiene

- **PASS** `branch-remote` — Current branch: trae/agent-5cc9c6f7b0d35ce8; 2 remote line(s) configured (report only).
  - Evidence: `branch=trae/agent-5cc9c6f7b0d35ce8`
  - Evidence: `origin	https://github.com/zhtqq325/OpenNPU.git (fetch)`
  - Evidence: `origin	https://github.com/zhtqq325/OpenNPU.git (push)`
  - Fix: Verify the remote points at your fork, not the upstream project. The gate never pushes; detached HEAD should be resolved onto a branch.
- **WARN** `worktree-status` — Working tree has 11 uncommitted or untracked path(s).
  - Evidence: ` M publish_gate/GATE_REPORT.md`
  - Evidence: ` M publish_gate/GITHUB_CHECKLIST.md`
  - Evidence: ` M publish_gate/README.md`
  - Evidence: ` M publish_gate/prepublish_gate.py`
  - Evidence: `?? publish_gate/apply_github_scaffold.sh`
  - Evidence: `?? publish_gate/github/CODE_OF_CONDUCT.md`
  - Evidence: `?? publish_gate/github/ISSUE_TEMPLATE/bug_report.md`
  - Evidence: `?? publish_gate/github/ISSUE_TEMPLATE/feature_request.md`
  - Evidence: `?? publish_gate/github/PULL_REQUEST_TEMPLATE.md`
  - Evidence: `?? publish_gate/github/ci_permissions.patch`
  - Evidence: `?? publish_gate/gitignore.append`
  - Fix: Commit intentional changes before publishing. Untracked files will not be in the published commit.
- **PASS** `diff-check` — git diff --check found no whitespace errors.
  - Evidence: `exit=0`
- **PASS** `diff-check-staged` — git diff --cached --check found no whitespace errors.
  - Evidence: `exit=0`

### GitHub Actions

- **PASS** `workflow:.github/workflows/ci.yml` — Workflow structure looks valid (text-level structural check (PyYAML not installed)).
  - Evidence: `.github/workflows/ci.yml`
- **WARN** `workflow-permissions:.github/workflows/ci.yml` — Workflow has no top-level `permissions:` block.
  - Evidence: `.github/workflows/ci.yml`
  - Fix: Declare least-privilege permissions (usually `contents: read`). The existing CI only checks out and tests code; it does not need write access. Scaffold: publish_gate/github/ci_permissions.patch → .github/workflows/ci.yml; apply with publish_gate/apply_github_scaffold.sh.
- **PASS** `template:isa_v01_gate.yml` — Workflow template is structurally valid (text-level structural check (PyYAML not installed)).
  - Evidence: `publish_gate/github/isa_v01_gate.yml`

## Environment

| Tool | Version / state |
| :--- | :--- |
| python | `3.13.5 (/usr/bin/python3)` |
| platform | `linux` |
| git | `git version 2.47.3` |
| make | `not found` |
| verilator | `not found` |
| pytest | `not available` |
| pyyaml | `not installed` |
| isa_v01_rtl | `absent` |
| isa_v01_compiler | `absent` |

## Green definition

- **Green for this run:** exit code `0` and no `FAIL` row. `WARN` rows are advisory; `SKIP` rows are not coverage.
- **Green for release:** no `FAIL`, no unexpected `SKIP` for `isa_v01_rtl/` or `isa_v01_compiler/`, and all warnings reviewed. Use `--require-prototypes` so a missing prototype cannot pass.
- **Strict:** `--strict` turns missing community-standard files (CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, issue/PR templates) into failures.

## Scope and limitations

- No network access, no GitHub API calls, no push, no tag, and no repository modification. The only write is this report.
- Secret detection is pattern-based. It masks matched values and excludes obvious placeholders, but a clean result is not proof that the tree contains no secrets.
- Files under `.git/` and this tool's own `publish_gate/` directory are excluded from content scanning; binary files are skipped.
- YAML validation uses PyYAML when available; otherwise it performs a text-level structural check (tabs, top-level keys, duplicates, brackets) and says so.
- License detection reads the repository's actual license text and reports what it finds. It is **not legal advice** and does not validate license compatibility.

GitHub limits referenced by this gate: files above **50 MiB** trigger a warning, files at or above **100 MiB** are rejected, and Git history should stay small (prefer release assets or documented Git LFS for binaries).
