# OpenNPU publish gate report

**Result: PASS WITH WARNINGS** · exit code `0`

| Field | Value |
| :--- | :--- |
| Target root | `/workspace/OpenNPU-5m7cmvc3` |
| Generated | `2027-01-02 09:00:03 +0800` |
| Gate version | `1.0.0` |
| Strict mode | yes (community warnings are failures) |
| Prototype requirement | required |
| Tests | enabled |

## Summary

| Status | Count | Meaning |
| :--- | ---: | :--- |
| PASS | 38 | Check executed and matched expectations. |
| WARN | 2 | Not blocking, but review before publishing. |
| FAIL | 0 | Blocking; exit code is 1. |
| SKIP | 0 | Not executed; **not** a pass. |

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
  - Evidence: `scanned 907 files (excluding .git and publish_gate/)`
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
- **PASS** `prototype-license:isa_v01_rtl` — isa_v01_rtl/ carries a license file (Apache-2.0).
  - Evidence: `isa_v01_rtl/LICENSE`
- **PASS** `prototype-license:isa_v02_rtl` — isa_v02_rtl/ carries a license file (Apache-2.0).
  - Evidence: `isa_v02_rtl/LICENSE`
- **PASS** `prototype-license:isa_v03_rtl` — isa_v03_rtl/ carries a license file (Apache-2.0).
  - Evidence: `isa_v03_rtl/LICENSE`
- **PASS** `prototype-license:isa_v01_compiler` — isa_v01_compiler/ carries a license file (Apache-2.0).
  - Evidence: `isa_v01_compiler/LICENSE`
- **PASS** `prototype-license:isa_v02_compiler` — isa_v02_compiler/ carries a license file (Apache-2.0).
  - Evidence: `isa_v02_compiler/LICENSE`
- **PASS** `prototype-license:isa_v03_compiler` — isa_v03_compiler/ carries a license file (Apache-2.0).
  - Evidence: `isa_v03_compiler/LICENSE`

### Sensitive information

- **PASS** `secret-scan` — No API keys, tokens, private keys, .env files, or personal paths matched.
  - Evidence: `850 text files scanned`
  - Evidence: `.git/ and publish_gate/ excluded; binary files skipped`

### Large files & build artifacts

- **WARN** `size-thresholds` — 1 file(s) are 5 MiB or larger (0 at/above the 50 MiB warning line).
  - Evidence: `18.77 MiB — fpga/zcu102/fixtures/smoke_high_ddr_stitch/image.bin (tracked)`
  - Fix: Review whether these files belong in Git. GitHub warns above 50 MiB and rejects above 100 MiB. Prefer release/Hugging Face assets or documented Git LFS; note that LFS adds clone cost and quotas.
- **PASS** `artifact-scan` — No tracked build artifacts found.
  - Evidence: `checked build/, obj_dir/, *.o, *.so, *.a, waveforms, archives`
- **PASS** `gitignore-coverage` — .gitignore covers the required generic build/secret patterns.
  - Evidence: `file=.gitignore`
  - Evidence: `84 rule(s) checked`

### GitHub community standards

- **PASS** `readme` — README is present and non-empty.
  - Evidence: `file=README.md`
  - Evidence: `size=22163 bytes`
  - Evidence: `first line=<p align="center">`
- **PASS** `contributing` — Contributing guide is present.
  - Evidence: `CONTRIBUTING.md`
- **PASS** `security` — Security policy is present.
  - Evidence: `SECURITY.md`
- **PASS** `code-of-conduct` — Code of conduct is present.
  - Evidence: `CODE_OF_CONDUCT.md`
- **PASS** `issue-templates` — Issue template(s) are present.
  - Evidence: `.github/ISSUE_TEMPLATE/bug_report.md`
  - Evidence: `.github/ISSUE_TEMPLATE/feature_request.md`
- **PASS** `pr-template` — Pull request template is present.
  - Evidence: `.github/PULL_REQUEST_TEMPLATE.md`

### Test gate

- **PASS** `rtl-toolchain` — Verilator 5.32 and make are available.
  - Evidence: `verilator --version → Verilator 5.032 2025-01-01 rev (Debian 5.032-1+b2)`
  - Evidence: `applies to: isa_v01_rtl, isa_v02_rtl, isa_v03_rtl`
- **PASS** `isa_v01_rtl-lint` — make lint passed.
  - Evidence: `$ make lint (cwd=isa_v01_rtl, exit=0, 0.1s)`
  - Evidence: `verilator --lint-only --top-module isa_v01_top -Wall -Wno-fatal -Irtl/luts --Mdir /workspace/OpenNPU-5m7cmvc3/isa_v01_rtl/build/obj_dir rtl/isa_v01_pkg.sv rtl/isa_v01_attn.sv rtl/isa_v01_desc_table.sv rtl/isa_v01_frontend.sv rtl/isa_v01_gemm.sv rtl/isa_v01_mem.sv rtl/isa_v01_pkt_queue.sv rtl/isa_v01`
  - Evidence: `- V e r i l a t i o n   R e p o r t: Verilator 5.032 2025-01-01 rev (Debian 5.032-1+b2)`
  - Evidence: `- Verilator: Built from 0.423 MB sources in 11 modules, into 0.134 MB in 6 C++ files needing 0.000 MB`
  - Evidence: `- Verilator: Walltime 0.037 s (elab=0.006, cvt=0.015, bld=0.000); cpu 0.029 s on 1 threads; alloced 11.918 MB`
- **PASS** `isa_v01_rtl-test` — make test passed.
  - Evidence: `$ make test (cwd=isa_v01_rtl, exit=0, 5.1s)`
  - Evidence: `[ RUN  ] accum_4x4x4`
  - Evidence: `[PASS ] accum_4x4x4  cycles=332`
  - Evidence: `[ RUN  ] attn_decode_d8_s8`
  - Evidence: `[PASS ] attn_decode_d8_s8  cycles=299`
  - Evidence: `[ RUN  ] attn_dep_chain`
  - Evidence: `    region 0x5000: token 1 @cycle 152, token 2 @cycle 447, dep_stall=434`
  - Evidence: `    region 0x3000: token 2 @cycle 447, token 3 @cycle 595, dep_stall=434`
  - Evidence: `[PASS ] attn_dep_chain  cycles=595`
  - Evidence: `[ RUN  ] attn_oob`
  - Evidence: `[PASS ] attn_oob  cycles=5`
  - Evidence: `[ RUN  ] attn_s1`
  - Evidence: `[PASS ] attn_s1  cycles=61`
  - Evidence: `[ RUN  ] dep_unsatisfied`
  - Evidence: `    region 0x3000: token 1 @cycle 1096, token 2 @cycle 2188, dep_stall=7986`
  - Evidence: `[PASS ] dep_unsatisfied  cycles=8000`
  - Evidence: `[ RUN  ] dependency_2pkt`
  - Evidence: `    region 0x3000: token 1 @cycle 1096, token 2 @cycle 2188, dep_stall=1088`
  - Evidence: `[PASS ] dependency_2pkt  cycles=2188`
  - Evidence: `[ RUN  ] gemm_8x8x8`
  - Evidence: `[PASS ] gemm_8x8x8  cycles=1096`
  - Evidence: `[ RUN  ] gemv_1x8x8`
  - Evidence: `[PASS ] gemv_1x8x8  cycles=144`
  - Evidence: `[ RUN  ] oob_desc`
  - Evidence: `[PASS ] oob_desc  cycles=5`
  - Evidence: `... (+1 more)`
- **PASS** `isa_v02_rtl-lint` — make lint passed.
  - Evidence: `$ make lint (cwd=isa_v02_rtl, exit=0, 0.1s)`
  - Evidence: `verilator --lint-only --top-module isa_v01_top -Wall -Wno-fatal -Irtl/luts -GMAC_PIPE=1 --Mdir /workspace/OpenNPU-5m7cmvc3/isa_v02_rtl/build/obj_dir rtl/isa_v01_pkg.sv rtl/isa_v01_attn.sv rtl/isa_v01_desc_table.sv rtl/isa_v01_frontend.sv rtl/isa_v01_gemm.sv rtl/isa_v01_mem.sv rtl/isa_v01_pkt_queue.s`
  - Evidence: `- V e r i l a t i o n   R e p o r t: Verilator 5.032 2025-01-01 rev (Debian 5.032-1+b2)`
  - Evidence: `- Verilator: Built from 0.442 MB sources in 11 modules, into 0.151 MB in 6 C++ files needing 0.000 MB`
  - Evidence: `- Verilator: Walltime 0.038 s (elab=0.006, cvt=0.017, bld=0.000); cpu 0.031 s on 1 threads; alloced 12.207 MB`
- **PASS** `isa_v02_rtl-test` — make test passed.
  - Evidence: `$ make test (cwd=isa_v02_rtl, exit=0, 4.9s)`
  - Evidence: `    region 0x3000: token 2 @cycle 369, token 3 @cycle 439, dep_stall=356`
  - Evidence: `[PASS ] attn_dep_chain  cycles=439`
  - Evidence: `[ RUN  ] attn_oob`
  - Evidence: `[PASS ] attn_oob  cycles=5`
  - Evidence: `[ RUN  ] attn_s1`
  - Evidence: `[PASS ] attn_s1  cycles=61`
  - Evidence: `[ RUN  ] dep_unsatisfied`
  - Evidence: `    region 0x3000: token 1 @cycle 522, token 2 @cycle 1040, dep_stall=7986`
  - Evidence: `[PASS ] dep_unsatisfied  cycles=8000`
  - Evidence: `[ RUN  ] dependency_2pkt`
  - Evidence: `    region 0x3000: token 1 @cycle 522, token 2 @cycle 1040, dep_stall=514`
  - Evidence: `[PASS ] dependency_2pkt  cycles=1040`
  - Evidence: `[ RUN  ] gemm_8x8x8`
  - Evidence: `[PASS ] gemm_8x8x8  cycles=522`
  - Evidence: `[ RUN  ] gemv_1x8x8`
  - Evidence: `[PASS ] gemv_1x8x8  cycles=74`
  - Evidence: `[ RUN  ] oob_desc`
  - Evidence: `[PASS ] oob_desc  cycles=5`
  - Evidence: `[ RUN  ] overlap_attn_gemm`
  - Evidence: `    overlap: GEMM and ATTN both busy for 286 cycles`
  - Evidence: `[PASS ] overlap_attn_gemm  cycles=528`
  - Evidence: `[ RUN  ] overlap_gemm_attn`
  - Evidence: `    overlap: GEMM and ATTN both busy for 292 cycles`
  - Evidence: `[PASS ] overlap_gemm_attn  cycles=522`
  - Evidence: `... (+1 more)`
- **PASS** `isa_v03_rtl-lint` — make lint passed.
  - Evidence: `$ make lint (cwd=isa_v03_rtl, exit=0, 0.1s)`
  - Evidence: `verilator --lint-only --top-module isa_v01_top -Wall -Wno-fatal -Irtl/luts -GMAC_PIPE=1 -GMACQ_DEPTH=4 --Mdir /workspace/OpenNPU-5m7cmvc3/isa_v03_rtl/build/obj_dir rtl/isa_v01_pkg.sv rtl/isa_v01_attn.sv rtl/isa_v01_desc_table.sv rtl/isa_v01_frontend.sv rtl/isa_v01_gemm.sv rtl/isa_v01_mem.sv rtl/isa_`
  - Evidence: `- V e r i l a t i o n   R e p o r t: Verilator 5.032 2025-01-01 rev (Debian 5.032-1+b2)`
  - Evidence: `- Verilator: Built from 0.497 MB sources in 11 modules, into 0.191 MB in 6 C++ files needing 0.000 MB`
  - Evidence: `- Verilator: Walltime 0.043 s (elab=0.007, cvt=0.020, bld=0.000); cpu 0.036 s on 1 threads; alloced 12.789 MB`
- **PASS** `isa_v03_rtl-test` — make test passed.
  - Evidence: `$ make test (cwd=isa_v03_rtl, exit=0, 4.9s)`
  - Evidence: `    region 0x3000: token 2 @cycle 221, token 3 @cycle 292, dep_stall=208`
  - Evidence: `[PASS ] attn_dep_chain  cycles=292`
  - Evidence: `[ RUN  ] attn_oob`
  - Evidence: `[PASS ] attn_oob  cycles=5`
  - Evidence: `[ RUN  ] attn_s1`
  - Evidence: `[PASS ] attn_s1  cycles=45`
  - Evidence: `[ RUN  ] dep_unsatisfied`
  - Evidence: `    region 0x3000: token 1 @cycle 523, token 2 @cycle 1042, dep_stall=7986`
  - Evidence: `[PASS ] dep_unsatisfied  cycles=8000`
  - Evidence: `[ RUN  ] dependency_2pkt`
  - Evidence: `    region 0x3000: token 1 @cycle 523, token 2 @cycle 1042, dep_stall=515`
  - Evidence: `[PASS ] dependency_2pkt  cycles=1042`
  - Evidence: `[ RUN  ] gemm_8x8x8`
  - Evidence: `[PASS ] gemm_8x8x8  cycles=523`
  - Evidence: `[ RUN  ] gemv_1x8x8`
  - Evidence: `[PASS ] gemv_1x8x8  cycles=75`
  - Evidence: `[ RUN  ] oob_desc`
  - Evidence: `[PASS ] oob_desc  cycles=5`
  - Evidence: `[ RUN  ] overlap_attn_gemm`
  - Evidence: `    overlap: GEMM and ATTN both busy for 136 cycles`
  - Evidence: `[PASS ] overlap_attn_gemm  cycles=529`
  - Evidence: `[ RUN  ] overlap_gemm_attn`
  - Evidence: `    overlap: GEMM and ATTN both busy for 142 cycles`
  - Evidence: `[PASS ] overlap_gemm_attn  cycles=523`
  - Evidence: `... (+1 more)`
- **PASS** `isa_v01_compiler` — Python tests passed via pytest.
  - Evidence: `$ python -m pytest -q (runner=pytest, cwd=isa_v01_compiler, exit=0, 2.4s)`
  - Evidence: `test files: 4`
  - Evidence: `.............................................................. [ 78%]`
  - Evidence: `.................                                                [100%]`
  - Evidence: `79 passed, 18 subtests passed in 1.27s`
- **PASS** `isa_v02_compiler` — Python tests passed via pytest.
  - Evidence: `$ python -m pytest -q (runner=pytest, cwd=isa_v02_compiler, exit=0, 2.6s)`
  - Evidence: `test files: 5`
  - Evidence: `........................................................................................................ [ 88%]`
  - Evidence: `..............                                                   [100%]`
  - Evidence: `118 passed, 192 subtests passed in 1.63s`
- **PASS** `isa_v03_compiler` — Python tests passed via pytest.
  - Evidence: `$ python -m pytest -q (runner=pytest, cwd=isa_v03_compiler, exit=0, 4.6s)`
  - Evidence: `test files: 6`
  - Evidence: `....................................................................................................... [ 69%]`
  - Evidence: `..............................................                                                 [100%]`
  - Evidence: `149 passed, 1387 subtests passed in 3.44s`

### Git hygiene

- **PASS** `branch-remote` — Current branch: isa-v0.3; 2 remote line(s) configured (report only).
  - Evidence: `branch=isa-v0.3`
  - Evidence: `origin	https://github.com/zhtqq325/OpenNPU.git (fetch)`
  - Evidence: `origin	https://github.com/zhtqq325/OpenNPU.git (push)`
  - Fix: Verify the remote points at your fork, not the upstream project. The gate never pushes; detached HEAD should be resolved onto a branch.
- **WARN** `worktree-status` — Working tree has 1 uncommitted or untracked path(s).
  - Evidence: `?? V0.3_RELEASE_NOTES.md`
  - Fix: Commit intentional changes before publishing. Untracked files will not be in the published commit.
- **PASS** `diff-check` — git diff --check found no whitespace errors.
  - Evidence: `exit=0`
- **PASS** `diff-check-staged` — git diff --cached --check found no whitespace errors.
  - Evidence: `exit=0`

### GitHub Actions

- **PASS** `workflow:.github/workflows/ci.yml` — Workflow structure looks valid (text-level structural check (PyYAML not installed)).
  - Evidence: `.github/workflows/ci.yml`
- **PASS** `workflow-permissions:.github/workflows/ci.yml` — Workflow declares explicit permissions.
  - Evidence: `.github/workflows/ci.yml`
- **PASS** `template:isa_v01_gate.yml` — Workflow template is structurally valid (text-level structural check (PyYAML not installed)).
  - Evidence: `publish_gate/github/isa_v01_gate.yml`

## Environment

| Tool | Version / state |
| :--- | :--- |
| python | `3.11.18 (/home/trae/toolchain/py311/venv/bin/python)` |
| platform | `linux` |
| git | `git version 2.47.3` |
| make | `GNU Make 4.4.1` |
| verilator | `Verilator 5.032 2025-01-01 rev (Debian 5.032-1+b2)` |
| pytest | `pytest 9.1.1` |
| pyyaml | `not installed` |
| isa_v01_rtl | `present` |
| isa_v02_rtl | `present` |
| isa_v03_rtl | `present` |
| isa_v01_compiler | `present` |
| isa_v02_compiler | `present` |
| isa_v03_compiler | `present` |

## Green definition

- **Green for this run:** exit code `0` and no `FAIL` row. `WARN` rows are advisory; `SKIP` rows are not coverage.
- **Green for release:** no `FAIL`, no unexpected `SKIP` for any prototype directory (`isa_v01_rtl/`, `isa_v02_rtl/`, `isa_v03_rtl/`, `isa_v01_compiler/`, `isa_v02_compiler/`, `isa_v03_compiler/`), and all warnings reviewed. Use `--require-prototypes` so a missing prototype cannot pass.
- **Strict:** `--strict` turns missing community-standard files (CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, issue/PR templates) into failures.

## Scope and limitations

- No network access, no GitHub API calls, no push, no tag, and no repository modification. The only write is this report.
- Secret detection is pattern-based. It masks matched values and excludes obvious placeholders, but a clean result is not proof that the tree contains no secrets.
- Files under `.git/` and this tool's own `publish_gate/` directory are excluded from content scanning; binary files are skipped.
- YAML validation uses PyYAML when available; otherwise it performs a text-level structural check (tabs, top-level keys, duplicates, brackets) and says so.
- License detection reads the repository's actual license text and reports what it finds. It is **not legal advice** and does not validate license compatibility.

GitHub limits referenced by this gate: files above **50 MiB** trigger a warning, files at or above **100 MiB** are rejected, and Git history should stay small (prefer release assets or documented Git LFS for binaries).
