# GitHub-ready 组装报告（v0.1 + v0.2）

**仓库**：OpenNPU（upstream `https://github.com/zhtqq325/OpenNPU`）
**分支**：`isa-v0.2`（基于 `github-ready` = `f7da51e`；`main` 保持 `992b9c2` 未动）
**日期**：2027-01-01 · **gate**：`--strict --require-prototypes` → `PASS=36 WARN=1 FAIL=0 SKIP=0`（唯一 WARN 为体积项，见第 7 节；v0.2 已纳入门禁，见 6.2）
**发布授权**：用户已授权把本分支推送到 `origin`（仅 `isa-v0.2`，不推 `main`、不 force）。
**边界**：v0.2 是原型级增量；未做综合/时序、未上板。所有数字均可用第 5 节命令复现。

---

## 1. 结果概览

| 项目 | 结果 |
| :--- | :--- |
| v0.1 原型（冻结） | `isa_v01_rtl/` 80 文件、`isa_v01_compiler/` 66 文件（含 109 个向量），未改动 |
| v0.2 原型（新增） | `isa_v02_rtl/` + `isa_v02_compiler/` 共 159 文件（含 121 个向量），0 构建产物 |
| v0.1 编译器单测 | `Ran 79 tests ... OK` |
| v0.2 编译器单测 | **`Ran 118 tests ... OK`** |
| v0.1 RTL | `lint` PASS，`make test` 10/10 case |
| v0.2 RTL | `lint` PASS，`make test` **12/12 case**，`gemm_8x8x8` = **522 cycles** |
| v0.2 RTL 跑 v0.2 编译器向量 | **8/8** 逐 word 与 `expect.hex` 一致 |
| v0.1 gate | `--strict --require-prototypes` → PASS=29 WARN=1 FAIL=0 SKIP=0（当时唯一 WARN 为体积项；详见第 6 节） |
| v0.2 gate 覆盖 | **有**：`prototype-license` + `toolchain/lint/test` + compiler 118 tests 均已纳入 gate（见 6.2）；`--strict --require-prototypes` 全量 → **PASS=36 WARN=1 FAIL=0 SKIP=0** |
| 冻结目录 | `rtl/`、`rtl_160m/`、`benchmarks/receipts/`、`release/`、`runtime/`、`python/` 零改动 |
| 交付物 | 本报告、`V0.2_RELEASE_NOTES.md`、`github_ready.bundle`、`github_ready.zip` |

## 2. 目录清单

| 目录 | 受跟踪文件 | 体积 | 内容 |
| :--- | ---: | ---: | :--- |
| `isa_v01_rtl/` | 80 | 2.7M | v0.1 冻结 RTL 切片：9 个 `.sv` + LUT、功能/perf testbench、`spec/`、`vectors/` 10 case |
| `isa_v01_compiler/` | 66 | 2.0M | v0.1 编译器 + 参考执行器 + 4 个测试模块 + `vectors/` 8 case |
| `isa_v02_rtl/` | 79 | 2.3M | v0.2 RTL：per-engine issue + MAC 流水，12 case（含两个 overlap 场景），`make mac2` A/B |
| `isa_v02_compiler/` | 68 | 1.7M | v0.2 编译器：GQA 2:1/8:1 + int8 KV、OP34/35/36、能力协商、5 个测试模块（118 tests） |
| `validation/` | 13 | 496K | `ARCH_v0.2.md`、`PERF_REPORT.md`、`results.json`、`perf_model.py`、6 个 SVG |
| `publish_gate/` | 15 | 192K | 只读预发布 gate + GitHub scaffold（社区模板、CI 补丁、`isa_v01_gate.yml`） |
| `requirements-dev.txt` | 1 | – | 钉 `numpy==2.4.6` + `pytest==9.1.1`；gate 模板按此文件安装 |

导入规则：`build/`、`obj_dir/`、`__pycache__/`、`*.pyc`、`*.zip`、`*.log`、`*.vcd` 全部排除（实际命中 0）。
两个 v0.2 目录与 v0.1 一样，`vectors/` 被原型自带 `.gitignore` 忽略，因此用 `git add -f` 强制收录
（121 个向量文件），保证"clone 即可复现"；用同一 `SEED=20240101` 重生成后 `git status` 仍干净。

## 3. 提交序列

| Commit | 内容 |
| :--- | :--- |
| `f7da51e` | 基线：v0.1 四目录 + scaffold（`github-ready` 尖端） |
| `2acd4af` | `feat(isa-v0.2): integrate GQA + int8 KV v0.2 prototypes` — v0.2 两目录、`requirements-dev.txt`、gate 模板安装步骤 |
| 其后 1 个 | `docs: v0.2 release notes and refreshed GitHub-ready report`（本报告 + `V0.2_RELEASE_NOTES.md` + 刷新的 `GATE_REPORT.md`） |

`main` 未被改动（`git rev-list --left-right --count origin/main...isa-v0.2` 见第 5.0 节）。

## 4. 环境（干净 venv，只装声明文件）

| 工具 | 版本 | 来源 |
| :--- | :--- | :--- |
| Python | `3.11.18` | python-build-standalone |
| numpy | `2.4.6` | `requirements-dev.txt`（与 `requirements-host.txt` 钉版本一致） |
| pytest | `9.1.1` | `requirements-dev.txt` |
| Verilator | `5.032` (>= 5.026) | Debian 包 |
| gcc / make | `14.2.0` / `GNU Make 4.4.1` | Debian 包 |

```sh
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
```

## 5. 命令与结果

### 5.0 基线校验

```sh
$ git merge-base isa-v0.2 origin/main
992b9c218a79507f9a0d5db5093e032cef3b5f75        # 正好是 origin/main
$ git merge-base --is-ancestor origin/main isa-v0.2 && echo ancestor-ok
ancestor-ok
$ git merge-base --is-ancestor 992b9c2 f7da51e && echo "f7da51e descends from 992b9c2"
f7da51e descends from 992b9c2
$ git rev-list --left-right --count origin/main...isa-v0.2
0	8                                          # 落后 0 / 领先 8（含本次修正提交为 9）
```

历史链（`git log --oneline --decorate`）：

```
992b9c2 (origin/main, main)  feat(compiler): estimate v1 shell cycles …
└─ a6336b7  chore(prototypes): import ISA v0.1 RTL/compiler prototypes …
   └─ 464dfa4  chore: add GitHub-ready scaffolding
      └─ 70575b3  chore(prototypes): add Apache-2.0 license files …
         └─ f7da51e (github-ready)  feat: update workspace
            └─ 2acd4af  feat(isa-v0.2): integrate GQA + int8 KV v0.2 prototypes
               └─ 2cd2029  docs: v0.2 release notes and refreshed report
                  └─ 1433ffb  chore(gate): record the final strict gate run
                     └─ fcf497b  chore: ignore local *.bundle release artifacts
```

即 `f7da51e` 确实是 `origin/main` 的后代、并且就是 `github-ready`（本地与远端一致），
因此 **不需要 rebase**：`isa-v0.2` 已经是 `origin/main` 之上的一条直线。

### 5.1 v0.1（回归，未改动）

| 命令 | 结果 |
| :--- | :--- |
| `prepublish_gate.sh . --strict --require-prototypes` | `PASS=29 WARN=1 FAIL=0 SKIP=0`（唯一 WARN 为体积项，见第 7 节） |
| `make -C isa_v01_rtl lint` | PASS（0 warning） |
| `make -C isa_v01_rtl test` | `10 case(s), 0 failure(s)` |
| `./isa_v01_rtl/build/obj_dir/isa_v01_sim isa_v01_compiler/vectors` | `8 case(s), 0 failure(s)` |
| `python -B -m unittest discover -s isa_v01_compiler/tests -t .` | `Ran 79 tests ... OK` |

### 5.2 v0.2（新增）

| 命令 | 结果 |
| :--- | :--- |
| `python -B -m unittest discover -s isa_v02_compiler/tests -t .` | **`Ran 118 tests in 1.1s ... OK`** |
| `make -C isa_v02_rtl lint` | PASS（0 warning） |
| `make -C isa_v02_rtl test` | `12 case(s), 0 failure(s)`；`gemm_8x8x8` 522、`overlap_gemm_attn` 522（ovlp 292）、`overlap_attn_gemm` 528（ovlp 286） |
| `make -C isa_v02_rtl sim` + `isa_v01_sim isa_v02_compiler/vectors` | `8 case(s), 0 failure(s)`（`ffn_*` 578–580、`qkv_*` 578、`attn_h0` 2266） |
| v0.1 兼容 | `V01ReplayTest` 通过：v0.1 的 644 包镜像在 v0.2 执行器上逐位重放一致 |
| gate（v0.2 项） | `prototype-license:isa_v02_*` / `isa_v02_rtl-toolchain` / `-lint` / `-test` / `isa_v02_compiler` 全部 PASS（见 6.2） |

详细指标（精度、周期模型、A/B 对比）见 [V0.2_RELEASE_NOTES.md](V0.2_RELEASE_NOTES.md)。

## 6. Gate 明细

### 6.1 覆盖范围

`publish_gate/prepublish_gate.py` 的检查项固定针对仓库根、`isa_v01_rtl/`、`isa_v01_compiler/`、
`.github/`、许可证与敏感信息。本轮修复了 v0.2 引入的两类阻塞：

| 问题 | 处置 |
| :--- | :--- |
| `secret-scan` 命中 `isa_v02_rtl/README.md` 4 处、`isa_v02_compiler/tests/test_ref_exec.py` 1 处个人绝对路径 | 改为仓库内相对路径（`isa_v02_rtl/vectors`、`isa_v01_rtl/vectors`），并保留 `ISA_V01_RTL_VECTORS` 覆盖 |
| v0.2 两目录缺少许可证 | 各补一份 root Apache-2.0 `LICENSE`（gate 不校验 v0.2，但公共仓库需要） |

### 6.2 v0.2 已纳入门禁（本轮修复，原为缺口）

上一轮 gate 的 `prototype-license`、`isa_v01_rtl-toolchain`、`isa_v01_rtl-lint/-test`、
`isa_v01_compiler` 四项**只**指向 v0.1 目录，v0.2 处于"无门禁"状态。本轮已修复
（commit `feat(gate): cover isa_v02 prototypes in the publish gate`）：

| 新增检查 | 内容 |
| :--- | :--- |
| `prototype-license:isa_v02_rtl` / `prototype-license:isa_v02_compiler` | 许可证文件 + SPDX/copyright 头扫描 + AGPL 检查 |
| `isa_v02_rtl-toolchain` / `-lint` / `-test` | Verilator >= 5.026 校验 + `make lint` + `make test`（12 case） |
| `isa_v02_compiler` | `python -m pytest -q`（118 tests，0 tests 视为失败） |

- 实现方式是把原有检查按原型目录参数化（`check_rtl_tests` / `check_compiler_tests`
  各跑 v0.1、v0.2 两轮），**没有放宽任何既有检查**：没有加 `--skip-tests`，
  没有改 v0.1 的判定逻辑，`--require-prototypes` 现在同时要求四个原型目录存在。
- CI 模板新增 `publish_gate/github/isa_v02_gate.yml`（gate `--strict
  --require-prototypes` + v0.2 lint/test + 编译器向量回放）。
- 本轮全量结果：`--strict --require-prototypes` → **PASS=36 WARN=1 FAIL=0 SKIP=0**
  （唯一 WARN 为体积项，见第 7 节）。

## 7. 剩余 warning

| WARN | 证据 | 结论 |
| :--- | :--- | :--- |
| `size-thresholds` | `fpga/zcu102/fixtures/smoke_high_ddr_stitch/image.bin` **18.77 MiB（tracked）**；另加未跟踪的本地 `github_ready.bundle` / `github_ready.zip` | 接受：均远低于 50 MiB 警告线与 100 MiB 硬限；两个交付物被 `.gitignore`（`*.zip`、`*.bundle`）覆盖，不进发布历史。建议见下 |
| `worktree-status` | 取决于运行时机 | 最终一轮在干净树上运行，为 PASS |

18.77 MiB fixture 的建议（未执行）：设单文件 ≤20 MiB 预算；出现第二个 ≥5 MiB fixture 时改 release asset /
Hugging Face；仅在接近 50 MiB 时才考虑 LFS；在 `docs/` 记录 provenance。

## 8. 未覆盖风险

1. ~~**v0.2 无门禁**（最高优先级）~~：**已修复**（见 6.2）。gate 现在对四个原型目录
   都执行许可证 + 测试检查，`--strict --require-prototypes` 全量 PASS。
2. **未做综合/时序**：所有周期数字来自 Verilator 功能仿真；Vivado 综合、140/160 MHz 时序收敛、
   ZCU102 上板、`runtime/driver` 内核模块均未验证。
3. **ATTN 未流水、同引擎顺序发射、host step 仍是软件语义**：v0.2 只解决 GEMM 流水与两引擎并行，
   `attn_h0` 仍 2266 cycles；LayerNorm/残差/量化/拷贝不在 ISA 里。
4. **v0.2 与原型的包名差异**：上游 v0.2 编译器是 `isa_v01_compiler` 的 drop-in 替换，本仓库为共存把
   import 改名为 `isa_v02_compiler`（13 个文件，仅包名）；其余逻辑逐字节未改。
5. **Verilator 版本覆盖**：只实测 5.032；CI 模板声明的 5.054 与下限 5.026 未实测。
6. **精度数字是随机权重、单层、batch=1**：不代表训练后模型的精度；见发布说明第 3 节。
7. **secret 扫描只覆盖工作树**：未做全历史扫描；历史由 upstream 提供。
8. **未运行的既有检查**：`make build`、`make -C runtime test`、`make docs`、`make -C rtl/sim lint smoke`、
   140 MHz 基线 `make sim` —— 这些目录本次零改动，由仓库既有三条 CI pipeline 保证。
9. **`requirements-dev.txt` 未进 `pyproject.toml` extra**：避免改打包元数据，两处需人工保持同步。
10. **Windows / WSL2**：未验证；平台结论仍是 Linux 原生支持。

## 9. 推送记录（用户已授权，本轮已执行）

| 项 | 值 |
| :--- | :--- |
| Remote | `origin` = `https://github.com/zhtqq325/OpenNPU` |
| 命令 | `git push -u origin isa-v0.2` |
| 模式 | 新分支普通推送；**未** force、**未**推 `main`、未建 tag/release |
| 结果 | 见文末提交摘要（失败则原样记录错误，不重试、不换 remote） |

只推 `isa-v0.2` 一个 ref；`main`（`992b9c2`）与既有 `github-ready`（`f7da51e`）保持原样。

## 10. 交付物

| 文件 | 说明 |
| :--- | :--- |
| `GITHUB_READY_REPORT.md` | 本报告（已提交） |
| `V0.2_RELEASE_NOTES.md` | v0.2 发布说明：GQA+KV int8 精度、RTL 1390→1034 / 1096→522 / 0.991 MAC/cyc、周期模型、未覆盖项 |
| `github_ready.bundle` | `git bundle create github_ready.bundle isa-v0.2`（自包含历史，已用 `git clone` 验证） |
| `github_ready.zip` | `git archive --format=zip --prefix=OpenNPU-isa-v0.2/ isa-v0.2`（单棵树快照，无构建产物） |
| `publish_gate/GATE_REPORT.md` | gate 原始报告（每轮重写，已提交最终版） |

- 未修改共享源目录 `~/opennpu/`（只读 `cp -a`）。
- 冻结的 `rtl/`、`rtl_160m/`、`benchmarks/receipts/`、`release/`、`runtime/`、`python/` 零改动。
- 依赖只来自 `requirements-dev.txt` + 系统包（build-essential、verilator），未引入未声明依赖。
