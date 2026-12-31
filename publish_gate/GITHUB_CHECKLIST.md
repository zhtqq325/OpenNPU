# GitHub publish checklist — OpenNPU

Use this checklist before pushing the repository to a GitHub fork or a new
repository. It is a process aid, not legal advice. Work on a branch, open a PR,
and let the gate run in CI; never push directly to the upstream project.

## 0. Non-negotiables

- [ ] **Do not push to the upstream repository.** Confirm `git remote -v` points at
      your own fork/new repository, not `zhtqq325/OpenNPU` or the project upstream.
- [ ] Do not rewrite or delete `release/`, `rtl/`, `benchmarks/receipts/`, or any
      frozen archive as part of publishing. `rtl/` must remain bit-for-bit identical.
- [ ] Do not upload model weights, third-party datasets, or AGPL material.
- [ ] Do not commit `.env`, private keys, tokens, board credentials, or personal
      absolute paths.
- [ ] Run `./publish_gate/prepublish_gate.sh . --require-prototypes` and review
      [GATE_REPORT.md](GATE_REPORT.md) before tagging.

## 1. Destination and history

- [ ] Decide: GitHub **fork** of the existing project, or a **new repository** for
      the ISA v0.1 lineage. Do not mix both histories accidentally.
- [ ] Create the destination repository (private first if you want a dry run).
- [ ] Add it as a remote with a distinct name, for example
      `git remote add publish git@github.com:<you>/<repo>.git`.
- [ ] Verify `git remote -v`; the upstream remote must stay unmodified.
- [ ] Confirm the working tree is on a real branch (`git symbolic-ref -q HEAD`),
      not a detached HEAD.
- [ ] Decide the default branch (`main` or `isa-v0.1`). Protect it before pushing.
- [ ] If history contains large blobs or secrets, clean it **before** the first
      push with `git filter-repo`/BFG. Coordinate any force-push; never force-push
      `main` on a shared repository.
- [ ] Review `git log --stat` and `git diff upstream/main...HEAD` for accidental
      files.

## 2. License and provenance

The gate reads the actual files. Do not assume a license.

- [ ] Root `LICENSE` exists and is non-empty. This checkout reports
      **Apache-2.0**; confirm that is the intended outbound license.
- [ ] `NOTICE` exists and documents copyright holders and component licenses.
- [ ] `LICENSES/GPL-2.0-only.txt` is present for the Linux kernel driver
      (`runtime/driver/`), and `NOTICE` / `docs/third_party_licenses.md` explain the
      GPL-2.0-only component boundary.
- [ ] Every new prototype directory (`isa_v01_rtl/`, `isa_v01_compiler/`) has a
      `LICENSE`/`COPYING` file or SPDX + copyright headers.
- [ ] No AGPL code or AGPL-licensed weights are committed. Any AGPL mention in the
      docs must explicitly say "external evaluation only / not redistributed".
- [ ] Third-party code is either absent, vendored with its license, or documented.
- [ ] Model weights are **not** in Git. If weights must be distributed, use GitHub
      Release assets or Hugging Face, record upstream license/revision, and link it
      from the README.
- [ ] Bitstreams and prebuilt packs are release assets, not tracked blobs, unless
      the team explicitly chooses Git LFS and documents the clone cost.
- [ ] Have the copyright holders review the final license/NOTICE combination.
      This checklist is not a legal opinion.

## 3. README and docs

- [ ] `README.md` explains what the project is, supported hardware (ZCU102),
      host requirements, build, test, simulation, and deployment.
- [ ] README includes the license badge/pointer and a link to third-party licenses.
- [ ] Platform expectations are explicit:
      - Linux: native support;
      - Windows: compile/verify only; use WSL2/Docker for the rest;
      - driver tests: Linux 5.15+ ARM64 kernel headers.
- [ ] Commands in the README are copy-pasteable and match the Makefile/CI.
- [ ] Benchmarks/leaderboard claims link to frozen receipts and say they are
      reproducible only with the documented bitstream/toolchain.
- [ ] `docs/third_party_licenses.md` is current and distinguishes code, weights,
      and external-evaluation-only models.

## 4. Secrets and personal data

- [ ] Gate secret scan is clean (`Sensitive information / secret-scan`).
- [ ] No `.env` / `.env.local` / `.env.production` files (examples only).
- [ ] No private keys, keystores, cloud credentials, Hugging Face tokens, or board
      SSH keys.
- [ ] No `/home/<name>/`, `/Users/<name>/`, or `C:\Users\<name>` paths in scripts,
      docs, or notebooks.
- [ ] Logs, receipts, and screenshots do not expose tokens, IPs, serial numbers, or
      personal data.
- [ ] Enable GitHub **secret scanning** and **push protection** after creating the
      repository.
- [ ] If a secret was ever committed: rotate it first, then purge history, then
      force-push only your own fork/new repository.

## 5. Large files and build artifacts

- [ ] No tracked `build/`, `obj_dir/`, `*.o`, `*.so`, `*.a`, `*.ko`, waveforms,
      archives, wheels, bitstreams, or `__pycache__`.
- [ ] No file >= 100 MiB (GitHub rejects it).
- [ ] Files >= 50 MiB are intentional and documented (GitHub warns).
- [ ] Files >= 5 MiB are reviewed: source fixture, release asset, or Git LFS.
- [ ] **18.77 MiB `fpga/zcu102/fixtures/smoke_high_ddr_stitch/image.bin`**
      (tracked; below the 50 MiB warning line): recommended **keep short-term**
      if the FPGA smoke test needs it, record its provenance, and set a size
      budget. Move it to a release asset/Hugging Face (fetched in CI) if it is
      not needed for unit tests or if more large fixtures appear. Git LFS is
      optional for one 18.8 MiB file and adds clone/quota cost. The gate will
      keep warning until the file is moved or explicitly waived.
- [ ] `.gitignore` covers `build/`, `obj_dir/`, `*.o`, `*.so`, `*.a`, `*.ko`,
      `*.vcd`, `*.fst`, `*.zip`, `*.whl`, `.env`, and `__pycache__/`.
      Ready-to-append rules: `publish_gate/gitignore.append`.
- [ ] `git status --porcelain` is clean or only contains intentional changes.
- [ ] `git diff --check` reports no whitespace/conflict markers.
- [ ] Repository size (`git count-objects -vH`) is reasonable; history is not
      bloated by generated files.

## 6. CI and the publish gate

- [ ] `.github/workflows/ci.yml` is valid YAML and each job has `runs-on`.
- [ ] Add a top-level least-privilege `permissions:` block, usually
      `contents: read`. Patch: `publish_gate/github/ci_permissions.patch`.
      The current CI only checks out/builds/tests code, so read-only is enough;
      add `contents: write` only in a specific release workflow that needs it.
- [ ] The three existing pipelines stay green:
      `runtime-c11`, `python-and-release`, `visitor-rtl`.
- [ ] Add the ISA v0.1 gate workflow by reviewing and copying
      `publish_gate/github/isa_v01_gate.yml` into `.github/workflows/` in a PR.
- [ ] The workflow installs Verilator **>= 5.026** (CI currently pins 5.054) and
      Python 3.11.
- [ ] It runs `./publish_gate/prepublish_gate.sh . --require-prototypes`.
- [ ] It runs `make -C isa_v01_rtl lint` and `make -C isa_v01_rtl test`.
- [ ] It uploads `publish_gate/GATE_REPORT.md` as an artifact on failure too.
- [ ] Pin third-party actions to a version tag or SHA; review action permissions.
- [ ] Required checks are marked as required in branch protection, not just run.

## 7. Branch protection

Protect the default branch before the first push (or immediately after creating a
private repo):

- [ ] Require a pull request before merging.
- [ ] Require at least one approval (two for RTL/compiler changes if available).
- [ ] Dismiss stale approvals on new commits.
- [ ] Require status checks to pass: `runtime-c11`, `python-and-release`,
      `visitor-rtl`, and the publish-gate job.
- [ ] Require branches to be up to date before merging.
- [ ] Require conversation resolution.
- [ ] Block force pushes and deletions.
- [ ] Restrict who can push to the protected branch; admins included if possible.
- [ ] Optionally require signed commits and linear history.
- [ ] Enable Dependabot alerts/security updates if desired.

## 8. Community standards

Ready-to-copy files live under `publish_gate/github/`. Apply them on a new branch
with `./publish_gate/apply_github_scaffold.sh --apply` (dry-run by default).

- [ ] `README.md`, `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`,
      `CODE_OF_CONDUCT.md` exist.
- [ ] Replace the contact placeholder in the code of conduct with a monitored
      maintainer address before publishing.
- [ ] Add `.github/ISSUE_TEMPLATE/bug_report.md`,
      `.github/ISSUE_TEMPLATE/feature_request.md`, and a hardware/board report
      template if needed.
- [ ] Add `.github/PULL_REQUEST_TEMPLATE.md` with:
      - what changed and why;
      - exact test commands and results;
      - board/toolchain/Verilator version;
      - license/SPDX confirmation;
      - "no secrets / no large binaries" confirmation.
- [ ] `SECURITY.md` gives a private reporting channel and supported versions.
- [ ] `CODE_OF_CONDUCT.md` uses a recognized template (for example Contributor
      Covenant) and names a contact.
- [ ] Repository description, topics, website, and social preview are set.
- [ ] GitHub community health profile shows no missing files (Insights → Community).

## 9. Release assets and tags

- [ ] Version in `pyproject.toml`, README badges, and tag agree (this checkout
      reports `1.1.0`).
- [ ] Tag only after the gate is green on the exact commit:
      `git tag -s v1.1.0 -m "OpenNPU v1.1.0"` (signed tag recommended).
- [ ] Never retag or rewrite a published release.
- [ ] Upload weights, prebuilt packs, and bitstreams as **release assets** (or
      Hugging Face), with checksums and upstream license links.
- [ ] Keep each release asset under GitHub's 2 GiB per-asset limit; split if needed.
- [ ] Include `GATE_REPORT.md` (or its summary) and SHA256SUMS in the release notes.
- [ ] Frozen `release/` and `benchmarks/receipts/` are verified, not rewritten.
- [ ] Release notes state hardware, toolchain, and reproduction commands.

## 10. Final gate commands

Run from the repository root:

```sh
# 1. Working tree / artifacts
git status --porcelain
git diff --check
find . -path ./.git -prune -o -type f -size +50M -print

# 2. Publish gate on the exact release commit
./publish_gate/prepublish_gate.sh . --require-prototypes

# 3. Existing project pipelines
make build
make -C runtime test
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t .
make docs
make -C rtl/sim lint smoke

# 4. Self-test of the gate itself
./publish_gate/selftest.sh
```

Archive `publish_gate/GATE_REPORT.md` with the release. If anything is `FAIL`,
stop; do not tag or push.

## 11. GitHub platform limits and requirements (verify current docs)

- **File size:** GitHub warns above **50 MiB** and rejects files of **100 MiB or
  more**. This applies to any blob in history, not only the latest commit.
- **Repository size:** keep it small; large histories slow clones and can hit
  platform/operational limits. Prefer releases/LFS for binaries.
- **Release assets:** up to 2 GiB per asset; total release size is effectively
  limited by bandwidth/storage policy.
- **Git LFS:** separate storage and bandwidth quotas; every clone pays the cost.
- **Secrets:** secret scanning/push protection should be enabled; a leaked secret
  must be rotated even if removed from Git.
- **Community profile:** README, LICENSE, CONTRIBUTING, SECURITY,
  CODE_OF_CONDUCT, issue/PR templates.
- **Actions:** least-privilege `permissions`, pinned actions, required checks,
  and protected branches. Workflows from forks may need approval.
- **License detection:** GitHub's license picker is informational; the actual
  `LICENSE`/`NOTICE`/`LICENSES/` files govern.

## 12. If something goes wrong

- [ ] Stop the push/tag/release.
- [ ] If a secret is exposed: rotate it immediately, then purge history, then
      force-push only to your own fork/new repository.
- [ ] If a large file is rejected: remove it from history, move it to a release
      asset, and re-run the gate.
- [ ] If the license is wrong: do not publish; fix `LICENSE`/`NOTICE` and obtain
      copyright-holder review.
- [ ] Record the incident and the corrective action in the PR/release notes.

## 13. Sign-off

- [ ] Gate: `PASS` (no `FAIL`; no unexpected `SKIP`; warnings reviewed).
- [ ] CI: all required checks green on the exact release commit.
- [ ] Branch protection enabled.
- [ ] License/NOTICE reviewed by a copyright holder.
- [ ] No push to upstream; remote verified.
- [ ] Release assets, checksums, and notes prepared.

Signed off by: __________________  Date: __________
