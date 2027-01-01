# OpenNPU publish gate

Executable, read-only pre-publish checks for making this repository GitHub-ready.
The gate inspects a checkout, prints `PASS` / `FAIL` / `WARN` / `SKIP` per item, writes
[GATE_REPORT.md](GATE_REPORT.md), and exits `0` only when there is no blocking failure.

**This is not legal advice.** License checks report what the repository actually
contains; they do not validate compatibility or replace review by the copyright
holders. The gate never pushes, never creates tags, never calls the GitHub API, and
never edits repository content. The report is the only file it writes.

> Scope note: the ISA prototype directories (`isa_v01_rtl/`, `isa_v01_compiler/`,
> `isa_v02_rtl/`, `isa_v02_compiler/`) live on other branches/sessions. When they
> are absent, their checks are reported as `SKIP`, **not** as `PASS`. Use
> `--require-prototypes` for the final release gate so absence is fatal.

## Quick start

From the repository root:

```sh
# Normal review gate (prototype directories optional)
./publish_gate/prepublish_gate.sh

# Gate a different checkout
./publish_gate/prepublish_gate.sh /path/to/checkout

# Final release gate: missing isa_v01_*/isa_v02_* prototypes fails
./publish_gate/prepublish_gate.sh . --require-prototypes

# Stricter community profile: missing CONTRIBUTING/SECURITY/CODE_OF_CONDUCT/
# issue and PR templates become failures
./publish_gate/prepublish_gate.sh . --strict
```

Requirements: Python >= 3.10 (standard library only), `git` for git hygiene.
`make` and Verilator >= 5.026 are required only when an RTL prototype Makefile
(`isa_v01_rtl/` or `isa_v02_rtl/`) exists. `pytest` is optional; the gate falls
back to `unittest` discovery.

`prepublish_gate.sh` is a POSIX wrapper around [prepublish_gate.py](prepublish_gate.py).
If `python3` has a different name, set `PYTHON=/path/to/python`.

## Options

| Option | Effect |
| :--- | :--- |
| `ROOT` | Directory to inspect. Default: repository root (parent of `publish_gate/`). |
| `--strict` | Missing community-standard files become `FAIL` instead of `WARN`. |
| `--require-prototypes` | Missing `isa_v01_rtl/`, `isa_v01_compiler/`, `isa_v02_rtl/` or `isa_v02_compiler/` becomes `FAIL`. |
| `--skip-tests` | Do not run prototype tests. Reported as `SKIP`, never as a pass. Do not use for release. |
| `--report PATH` | Report location. Default: `<root>/publish_gate/GATE_REPORT.md`. |
| `--timeout SECONDS` | Per-command timeout (default `900`). |
| `--quiet` | Print only the summary. |
| `--version` | Print the gate version. |

## Reading the report

[GATE_REPORT.md](GATE_REPORT.md) contains:

- overall result and exit code;
- counts of `PASS` / `WARN` / `FAIL` / `SKIP`;
- a **Blocking failures** list;
- every check with evidence and a concrete fix;
- the environment (Python, git, make, Verilator, pytest, PyYAML, prototype presence);
- the green definition and scope/limitations.

Status meanings:

| Status | Blocks publishing? | Meaning |
| :--- | :--- | :--- |
| `PASS` | No | Check ran and matched expectations. |
| `WARN` | No (advisory) | Review before publishing; may be acceptable with a documented reason. |
| `FAIL` | **Yes** | Exit code becomes `1`. Fix before publishing. |
| `SKIP` | Not a failure, but not coverage | Check could not run (for example, prototype absent). Never treat as `PASS`. |

## Green definitions

- **Green for this run:** exit code `0` and zero `FAIL` rows.
- **Green for release:** zero `FAIL`, no unexpected `SKIP` for `isa_v01_rtl/`,
  `isa_v01_compiler/`, `isa_v02_rtl/` or `isa_v02_compiler/`, and every warning
  reviewed. Run with `--require-prototypes` on the branch that contains the
  prototypes.
- **Strict green:** `--strict` plus no `FAIL`, including the community files.

`SKIP` is deliberately visible because "did not run" is not "passed". A missing
Verilator or `make` is a `FAIL` when an RTL prototype is present.

## What is checked

### License and provenance (blocking where stated)

- Root `LICENSE` must exist and be non-empty. The gate reads the actual text,
  reports the detected license and SHA-256, and **fails if it is missing**.
  Unrecognized license text is a warning requiring manual review.
- `NOTICE` is reported if present; missing `NOTICE` is a warning.
- Component licenses under `LICENSES/` are listed and checked for AGPL.
- AGPL license text or AGPL SPDX headers in source files is a **failure**.
  A documented AGPL reference (for example an external-evaluation-only model
  policy) is a warning, not a failure. No AGPL code or weights may be redistributed.
- Prototype directories must carry a license file or SPDX/copyright headers.
  Missing is a failure when the directory exists.
- Vendored directories without local license/provenance files are warnings.
- Model weight files >= 1 MiB are warnings. Publish weights as Release assets or
  Hugging Face artifacts, with upstream licenses recorded.

### Sensitive information (blocking)

Scans text files (`.git/` and `publish_gate/` excluded; binary files skipped) for:

- private key blocks, AWS/GitHub/Google/Slack/Stripe token formats;
- database URLs containing credentials;
- `.env`, `.env.local`, etc. (`.env.example` / `.sample` / `.template` allowed);
- private key / keystore files (`id_rsa`, `*.key`, `*.p12`, `*.pfx`, `*.jks`, ...);
- personal absolute paths such as `/home/<name>/` or `C:\Users\<name>`.

Obvious placeholders (`YOUR_TOKEN`, `example`, `changeme`, `${VAR}`,
`os.environ`, ...) are ignored. Matched values are masked in the report. Any hit
is a failure. A clean scan is **not** proof that no secret exists; pattern scans
have limits, so also enable GitHub secret scanning/push protection.

### Large files and build artifacts (blocking at GitHub limits)

- >= 100 MiB: **failure** (GitHub rejects the blob).
- >= 50 MiB: warning (GitHub warns).
- >= 5 MiB: warning; prefer release assets or documented Git LFS.
- Tracks `build/`, `obj_dir/`, `*.o`, `*.so`, `*.a`, `*.ko`, `.vcd`, `.fst`,
  archives, wheels, bitstreams, etc.
  - tracked artifact: **failure** (it would be published);
  - untracked and not ignored: warning;
  - ignored and untracked: noted, not publishable.
- `.gitignore` is checked for generic coverage of build outputs, archives,
  wheels, kernel objects, and `.env`. Missing generic rules are warnings; the
  gate does not edit `.gitignore`.

### GitHub community standards (warning; failure in `--strict`)

- `README`: missing/empty is **failure**.
- `LICENSE`: missing is **failure** (checked in the license section).
- `CONTRIBUTING`, `SECURITY`, `CODE_OF_CONDUCT`: warning, or failure with `--strict`.
  A ready-to-copy code of conduct is at
  `publish_gate/github/CODE_OF_CONDUCT.md`.
- Issue templates under `.github/ISSUE_TEMPLATE/` and a PR template: warning, or
  failure with `--strict`. Ready-to-copy templates are under
  `publish_gate/github/ISSUE_TEMPLATE/` and
  `publish_gate/github/PULL_REQUEST_TEMPLATE.md`.

### Test gate (blocking)

- If an RTL prototype Makefile exists (`isa_v01_rtl/` or `isa_v02_rtl/`):
  - require `make` and Verilator >= 5.026; missing tools are **failures**;
  - run `make lint` and `make test` in that directory; non-zero exit is a failure.
- If a compiler prototype exists and contains `test_*.py` / `*_test.py`
  (`isa_v01_compiler/` or `isa_v02_compiler/`):
  - run `python -m pytest -q` when pytest is available, otherwise
    `python -m unittest discover -s . -t .`;
  - non-zero exit, or "Ran 0 tests", is a failure.
  - no test files is a warning (coverage gap), not a pass.
- If a prototype directory is absent: `SKIP` (or `FAIL` with `--require-prototypes`).

### Git hygiene (report-only except tracked artifacts)

- `git status --porcelain` — dirty tree and untracked build artifacts are warnings.
- `git diff --check` and `git diff --cached --check` — whitespace errors are warnings.
- Current branch and remotes are reported only. The gate never fetches or pushes.
  Detached HEAD is a warning. Verify the remote is your fork, not upstream.

### GitHub Actions

- Every `.github/workflows/*.yml|yaml` is checked. PyYAML is used when installed;
  otherwise a text-level structural check (tabs, top-level `on:`/`jobs:`,
  duplicate keys, bracket balance) is used and the report says so. Invalid YAML
  is a failure.
- Missing top-level `permissions:` or `permissions: write-all` is a warning.
- The workflow templates at `publish_gate/github/isa_v01_gate.yml` and
  `publish_gate/github/isa_v02_gate.yml` are validated too.
- No `.github/workflows/` files: warning with the template location.

## Self-test

[selftest.sh](selftest.sh) builds disposable fixtures under `$TMPDIR`:

1. a **bad** tree with a missing LICENSE, a `.env`, a private key, a fake AWS key,
   a personal home path, a 7 MiB file, a 102 MiB file, and build artifacts;
2. a **good** minimal tree with LICENSE/README/community files/CI and clean ignores;
3. the current repository, which regenerates [GATE_REPORT.md](GATE_REPORT.md).

It asserts that the bad tree exits `1` with failures for license, secrets, and
large files, that the good tree exits `0`, and that the repository run succeeds.
It prints `SKIP` when an ISA prototype directory (`isa_v01_*` / `isa_v02_*`) is
absent.

```sh
./publish_gate/selftest.sh
```

## GitHub-ready scaffold (not applied)

Everything below is a template. Nothing is copied into `.github/` or the
repository root unless you explicitly run the apply script on a new branch.

| File | Intended destination | Purpose |
| :--- | :--- | :--- |
| `github/CODE_OF_CONDUCT.md` | `CODE_OF_CONDUCT.md` | Community health file. |
| `github/ISSUE_TEMPLATE/bug_report.md` | `.github/ISSUE_TEMPLATE/` | Reproducible bug reports with board/toolchain fields. |
| `github/ISSUE_TEMPLATE/feature_request.md` | `.github/ISSUE_TEMPLATE/` | Scoped feature proposals and license checks. |
| `github/PULL_REQUEST_TEMPLATE.md` | `.github/` | Test evidence, license, secrets, and artifact checklist. |
| `gitignore.append` | appended to `.gitignore` | Generic build/waveform/archive/secret ignores. |
| `github/ci_permissions.patch` | `.github/workflows/ci.yml` | Adds `permissions: contents: read`. |
| `apply_github_scaffold.sh` | run manually | Dry-run by default; `--apply` executes on a new branch. |

```sh
# Preview only; does not create a branch or modify files
./publish_gate/apply_github_scaffold.sh

# Apply on a new branch (refuses a dirty tree, never overwrites files)
./publish_gate/apply_github_scaffold.sh --apply --branch github-ready
```

The script appends the ignore block (idempotent marker), copies missing
community files, and applies the CI patch after `git apply --check`. It never
pushes, tags, or calls the GitHub API. Review `git diff` and run the gate again.

### Why `contents: read` for CI

The existing `ci.yml` jobs only check out the repository, build, and run tests.
They do not write issues, releases, packages, or repository contents, so
`contents: read` is enough. A workflow that publishes a release would need
`contents: write` in that specific workflow, not globally.

### AGPL documentation review

The gate reads `docs/third_party_licenses.md` and checks for explicit policy
markers: no committed third-party weights, external-evaluation-only models,
never redistributed, zero AGPL code, and the YOLOv8n row marked external-only.
If all markers are present and no AGPL files/SPDX headers exist, the result is a
`PASS` with a note to keep the policy current. It is a documentation review, not
a legal conclusion; copyright holders should confirm the distribution policy.

### 18.77 MiB tracked FPGA fixture

`fpga/zcu102/fixtures/smoke_high_ddr_stitch/image.bin` is below GitHub's 50 MiB
warning line and 100 MiB hard limit. Recommendation: **keep it short-term** if
the FPGA smoke test needs it, document its provenance, and set a size budget.
Move it to a release asset/Hugging Face (and fetch it in CI) if it is not needed
for unit tests or if more large fixtures appear. Git LFS is optional, not
required for one 18.8 MiB file, and adds clone/quota cost. The gate will keep
reporting a 5 MiB+ warning until the file is moved out or explicitly waived.
After applying the scaffold and committing the result, this is the expected
remaining warning in the current tree; prototype checks stay `SKIP` until the
`isa_v01_*` and `isa_v02_*` directories exist.

## GitHub Actions template

`publish_gate/github/isa_v01_gate.yml` and `publish_gate/github/isa_v02_gate.yml`
are **templates only**. They are not under `.github/`, so GitHub does not run
them. They install Verilator 5.054 (>= 5.026), Python 3.11, project dependencies,
run the gate with `--require-prototypes` (the v0.2 template adds `--strict` and
explicit ISA v0.2 RTL lint/tests plus the compiler-vector replay), and upload the
gate report.

To adopt one, review the branch names and commands, then copy it:

```sh
cp publish_gate/github/isa_v01_gate.yml .github/workflows/isa_v01_gate.yml
cp publish_gate/github/isa_v02_gate.yml .github/workflows/isa_v02_gate.yml
```

Do this in a dedicated PR; the gate scaffolding itself does not modify `.github/`.

## GitHub limits and policy references

- Files **> 50 MiB** produce a warning; files **>= 100 MiB** are rejected.
- Keep repository history small; Git LFS has storage/bandwidth quotas and clone
  cost. Release assets (up to 2 GiB per asset) or Hugging Face are better for
  weights and prebuilt packs.
- Never commit secrets. If one is pushed, rotate it first, then remove it from
  history with `git filter-repo`/BFG and coordinate any force-push on your fork.
- Community health files (README, LICENSE, CONTRIBUTING, SECURITY,
  CODE_OF_CONDUCT, issue/PR templates) are surfaced by GitHub and expected for a
  public project.
- Check the current official GitHub docs before publishing; limits and UI change.

## Safety

- POSIX shell wrapper + Python standard library only; no network calls and no
  third-party packages.
- No GitHub API, no push, no tag, no release creation, no repository edits.
- The only write is the Markdown report (and its parent directory).
- The gate's own `publish_gate/` directory is excluded from content scans to avoid
  self-matching; review gate changes like any other code.
