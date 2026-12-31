# GitHub-ready 组装报告

**仓库**：OpenNPU（`https://github.com/zhtqq325/OpenNPU`，main 分支）
**分支**：`github-ready`（基线 `992b9c2`）
**日期**：2026-12-31 · **状态**：`PASS WITH WARNINGS`（gate 退出码 0，0 个 FAIL）
**边界**：本报告只记录本地组装与验证。**没有推送、没有上传、没有调用 GitHub API、没有创建 tag/release**，
`/home/trae/opennpu/` 源目录只被读取（`cp -a` 复制，未写入、未删除）。

---

## 1. 结果概览

| 项目 | 结果 |
| :--- | :--- |
| 原型目录导入 | 4 个目录、174 个文件（含 2 个新增 `LICENSE`），0 个构建产物 |
| Scaffold 应用 | 5 类文件全部应用，0 个已有文件被覆盖 |
| `prepublish_gate.sh . --strict --require-prototypes` | **PASS WITH WARNINGS**，`PASS=28 WARN=2 FAIL=0 SKIP=0`，exit `0` |
| `make -C isa_v01_rtl lint` | PASS（Verilator 5.032，0 warning） |
| `make -C isa_v01_rtl test` | PASS（10 cases / 0 failures） |
| 模拟器跑编译器向量 | **8 cases / 0 failures**，逐 word 与 `expect.hex` 一致 |
| `python -B -m unittest discover -s isa_v01_compiler/tests -t .` | `Ran 79 tests ... OK` |
| 冻结目录 | `rtl/`、`rtl_160m/`、`benchmarks/receipts/`、`release/`、`runtime/`、`python/` **零改动** |

工具链（本次实测版本）：

| 工具 | 版本 | 说明 |
| :--- | :--- | :--- |
| Verilator | `5.032 2025-01-01 (Debian 5.032-1+b2)` | 满足 `>= 5.026`；与原型 Makefile 的"开发于 5.032"一致 |
| Python | `3.11.18` | 与 `requirements-host.txt` 注解和 CI 的 `3.11` 对齐 |
| numpy | `2.4.6` | 与 `requirements-host.txt` 钉的 `numpy==2.4.6` 完全一致 |
| pytest | `9.1.1` | 仅作为测试运行器装在本地 venv，**未写入仓库依赖** |
| gcc / make | `gcc 14.2.0` / `GNU Make 4.4.1` | C11/C++17 与 Verilator 生成代码编译 |
| git | `2.47.3` | 仅本地操作 |

安装方式（可复现，均不进入仓库）：`apt-get install build-essential verilator`、
`uv python install 3.11`（`python-build-standalone` 3.11.18）、venv 内 `pip install numpy==2.4.6 pytest`。

---

## 2. 目录清单

导入到仓库根的四个目录（`git ls-files` 计数）：

| 目录 | 文件数 | 体积 | 内容 |
| :--- | ---: | ---: | :--- |
| `isa_v01_rtl/` | 80 | 2.7M | `rtl/` 9 个 `.sv` + `luts/`、`tb/`（功能 + perf testbench）、`spec/`、`scripts/`、`vectors/` 10 个 case（60 文件）、`LICENSE`、`README.md`、`Makefile` |
| `isa_v01_compiler/` | 66 | 2.0M | `isa.py`/`ref_exec.py`/`compiler.py`/`tiny_decoder.py`/`vectors.py`/`__main__.py`、`spec/isa_v01.json`（RTL 契约只读副本）、`tests/` 4 个测试模块、`vectors/` 8 个 case（49 文件）、`LICENSE`、`README.md`、`REPORT.md` |
| `validation/` | 13 | 496K | `ARCH_v0.2.md`、`PERF_REPORT.md`、`results.json`、`perf_model.py`、6 个 SVG（roofline / resources / sensitivity / v2_*）、`model_output.txt` |
| `publish_gate/` | 15 | 192K | `prepublish_gate.py`/`.sh`、`selftest.sh`、`apply_github_scaffold.sh`、`gitignore.append`、`GATE_REPORT.md`、`github/`（社区模板 + `ci_permissions.patch` + `isa_v01_gate.yml`） |

**排除规则**（复制时实际命中 0 个）：`build/`、`obj_dir/`、`__pycache__/`、`*.pyc`、`*.zip`、`*.log`、
`*.vcd`、`*.fst`、`*.o/*.so/*.a`。源目录本身已经是干净的 172 个文件，因此排除是**规则性保证**而非事后删除。

**测试向量保留**：两个原型目录自带的 `.gitignore` 分别忽略了 `vectors/`（它们是 `make vectors` 的生成物）。
为了"可直接复现、不依赖重生成"，本次用 `git add -f` 强制收录了 `isa_v01_rtl/vectors/`（60 文件）与
`isa_v01_compiler/vectors/`（49 文件），共 109 个向量文件进入提交，**未修改这两个 `.gitignore`**。
`make -C isa_v01_rtl test` 会用同一 `SEED=20240101` 重新生成 `isa_v01_rtl/vectors/`，实测生成后
`git status` 仍然干净 —— 说明向量是**字节级确定**的，跟踪它们不会造成漂移。

---

## 3. 提交序列（未 amend 历史）

| Commit | 内容 |
| :--- | :--- |
| `a6336b7` | `chore(prototypes): import ISA v0.1 RTL/compiler prototypes, validation and publish gate` — 四目录 172 文件 + force-add 向量 |
| `464dfa4` | `chore: add GitHub-ready scaffolding` — scaffold 产出（社区文件、`.gitignore` 追加、CI `permissions` 补丁） |
| `70575b3` | `chore(prototypes): add Apache-2.0 license files and drop personal paths` — 修复 gate 的 3 类阻塞项 |

相对 `main`：`180 files changed, 321757 insertions(+)`，其中冻结目录 0 改动。

---

## 4. 每条命令与结果

### 4.1 Scaffold

```sh
./publish_gate/apply_github_scaffold.sh              # 先 dry-run，只打印计划
./publish_gate/apply_github_scaffold.sh --apply --branch github-ready
```

dry-run 确认计划后才 `--apply`；脚本要求干净工作区，因此原型目录先单独提交（`a6336b7`）。

| 动作 | 结果 |
| :--- | :--- |
| `CODE_OF_CONDUCT.md` | 新建（仓库原本没有） |
| `.github/ISSUE_TEMPLATE/{bug_report,feature_request}.md` | 新建 |
| `.github/PULL_REQUEST_TEMPLATE.md` | 新建 |
| `.gitignore` | 在幂等 marker 后追加 84 行通用忽略块；原有 42 行分域规则全部保留 |
| `.github/workflows/ci.yml` | `git apply --check` 通过后追加 `permissions: contents: read`（3 行） |
| 覆盖已有文件 | **0 个**（脚本对已存在文件走 `skip` 分支） |

### 4.2 Publish gate（strict + require-prototypes）

```sh
PYTHON=/home/trae/toolchain/py311/venv/bin/python \
  ./publish_gate/prepublish_gate.sh . --strict --require-prototypes
```

| 轮次 | 结果 | 说明 |
| :--- | :--- | :--- |
| 第 1 轮（修复前） | `PASS=24 WARN=2 FAIL=4 SKIP=0`，exit `1` | 4 个阻塞项：两个原型目录缺许可证；`secret-scan` 命中 2 处个人绝对路径；编译器测试在 gate 的 unittest 回退下 import 失败 |
| 第 2 轮（修复后） | `PASS=28 WARN=2 FAIL=0 SKIP=0`，exit `0` | 见第 5 节 |

修复内容（`70575b3`）：

1. `isa_v01_rtl/LICENSE`、`isa_v01_compiler/LICENSE`：复制根 Apache-2.0 `LICENSE`
   （gate 允许"许可证文件 **或** 逐文件 SPDX/copyright 头"，选前者以避免改 172 个源文件）。
2. `isa_v01_rtl/README.md`：把共享沙箱绝对路径改写为"本仓库内 `isa_v01_rtl/`，契约通过
   `isa_v01_compiler/spec/isa_v01.json` 只读副本复用"。
3. `isa_v01_compiler/README.md`：去掉同一处绝对路径表述。
4. `isa_v01_compiler/tests/test_ref_exec.py`：删除硬编码的共享沙箱向量路径，保留
   `ISA_V01_RTL_VECTORS` 环境变量与 `__file__` 相对回退（相对回退正好指向仓库内的 `isa_v01_rtl/vectors`）。

### 4.3 RTL lint / test（用自己的 `vectors/`）

```sh
make -C isa_v01_rtl lint
make -C isa_v01_rtl test      # spec + lint + vectors + Verilator build + 10 cases
```

```
verilator --lint-only --top-module isa_v01_top -Wall -Wno-fatal -Irtl/luts ... rtl/isa_v01_top.sv
- Verilator: Built from 0.423 MB sources in 11 modules ... Walltime 0.043 s
=> LINT_EXIT=0（0 warning）
```

`make test` 结果（**未**把 `VECTORS` 指向编译器目录，使用原型自带的 10 个 case）：

| case | 结果 | cycles |
| :--- | :--- | ---: |
| `gemm_8x8x8` | PASS | 1096 |
| `gemv_1x8x8` | PASS | 144 |
| `accum_4x4x4` | PASS | 332 |
| `dependency_2pkt` | PASS | 2188 |
| `dep_unsatisfied` | PASS | 8000 |
| `oob_desc` | PASS | 5 |
| `attn_decode_d8_s8` | PASS | 299 |
| `attn_s1` | PASS | 61 |
| `attn_dep_chain` | PASS | 595 |
| `attn_oob` | PASS | 5 |

`10 case(s), 0 failure(s)`，`TEST_EXIT=0`。

### 4.4 模拟器跑编译器的 8 个向量

```sh
make -C isa_v01_rtl sim                       # 编译 build/obj_dir/isa_v01_sim
./isa_v01_rtl/build/obj_dir/isa_v01_sim isa_v01_compiler/vectors
```

testbench 对每个 case 读取 `mem/desc/pkt/expect/meta`，把**每个声明的输出 region 逐 word** 与
`expect.hex` 比较，同时校验 `error`/`error_code`/`done_bitmap`/`idle`/`fe_state`
（`isa_v01_rtl/tb/tb_isa_v01.cpp` 第 393–397 行的 `got != c.expect[idx]` 判定）。
因此 `[PASS]` 即"该 case 的所有输出 word 与 `expect.hex` 完全一致"。

| case | 结果 | cycles | expect 词数 / 包数 |
| :--- | :--- | ---: | :--- |
| `attn_h0` | PASS | 2266 | 64 / 8 |
| `ffn_down_n0_k0` | PASS | 1252 | 8 / 8 |
| `ffn_down_n0_k64` | PASS | 1252 | 8 / 8 |
| `ffn_up_n0_k0` | PASS | 1236 | 8 / 8 |
| `logits_n0_k0` | PASS | 1236 | 8 / 8 |
| `o_proj_n0_k0` | PASS | 1252 | 8 / 8 |
| `qkv_n0_k0` | PASS | 1236 | 8 / 8 |
| `qkv_n184_k0` | PASS | 1236 | 8 / 8 |

`8 case(s), 0 failure(s)`，`SIM_RUN_EXIT=0` → **8/8 与 `expect.hex` 一致**。

### 4.5 编译器单元测试

```sh
python -B -m unittest discover -s isa_v01_compiler/tests -t .
```

```
...............................................................................
Ran 79 tests in 0.825s
OK            # EXIT=0
```

作为交叉验证，同一套测试在 pytest 下为 `79 passed, 18 subtests passed`（18 个 subtests 来自
`RtlVectorParityTest`，它用 `ref_exec` 重放仓库内 `isa_v01_rtl/vectors/` 的 10 个 RTL case，逐位对齐 RTL；
`isa_v01_compiler/vectors/` 的 8 个 case 则由上面的 Verilator 模拟器直接验证 —— 两个方向都覆盖到了）。

---

## 5. Gate 明细

### 5.1 汇总

| 状态 | 数量 | 结论 |
| :--- | ---: | :--- |
| PASS | 28 | 覆盖许可证/AGPL、敏感信息、大文件与构建产物、社区规范、测试门禁、git 卫生、Actions 结构 |
| WARN | 2 | 见 5.3（1 项为既定待评审项，1 项为报告文件自身的未提交状态） |
| FAIL | 0 | 无阻塞 |
| SKIP | 0 | `--require-prototypes` 下两个原型都在场，无 SKIP 掩盖 |

关键 PASS：

| 检查 | 结果 |
| :--- | :--- |
| `root-license` | Apache-2.0，`sha256=4c9b6804…f8796d` |
| `prototype-license:isa_v01_rtl` / `:isa_v01_compiler` | 各自 `LICENSE` → Apache-2.0（与根许可证一致，无版本冲突 WARN） |
| `agpl-scan` / `agpl-documentation` | 653 文件零 AGPL 文本/头；`docs/third_party_licenses.md` 政策标记齐全 |
| `secret-scan` | 622 个文本文件，**0 命中**（修复前有 2 处个人绝对路径） |
| `artifact-scan` | 0 个被跟踪的构建产物 |
| `gitignore-coverage` | 83 条规则，覆盖构建产物/归档/wheel/内核对象/`.env` |
| `isa_v01_rtl-toolchain` | Verilator 5.32 + make 可用 |
| `isa_v01_rtl-lint` / `-test` | 均 PASS（gate 内部重跑） |
| `isa_v01_compiler` | `python -m pytest -q`，`79 passed, 18 subtests passed` |
| `workflow-permissions` | `ci.yml` 已声明显式 `permissions` |

### 5.2 已消除的 4 个 FAIL（第 1 轮）

| FAIL | 根因 | 处置 |
| :--- | :--- | :--- |
| `prototype-license:isa_v01_rtl` | 原型目录无许可证文件、无 SPDX 头 | 新增 `isa_v01_rtl/LICENSE`（Apache-2.0） |
| `prototype-license:isa_v01_compiler` | 同上 | 新增 `isa_v01_compiler/LICENSE`（Apache-2.0） |
| `secret-scan` | `isa_v01_rtl/README.md:479`、`isa_v01_compiler/tests/test_ref_exec.py:200` 含共享沙箱个人路径 | 改为仓库内相对路径 / 说明 |
| `isa_v01_compiler` | gate 从 `isa_v01_compiler/` 内部执行 `unittest discover -s . -t .`，无法 import 顶层包 `isa_v01_compiler`（`ModuleNotFoundError`） | 安装 pytest 后 gate 改用 `python -m pytest -q`（pytest 按 `__init__.py` 链把仓库根放入 `sys.path`），79 tests 通过；**仓库依赖未新增** |

### 5.3 剩余 WARN

| WARN | 证据 | 评审结论 |
| :--- | :--- | :--- |
| `size-thresholds` | `18.77 MiB — fpga/zcu102/fixtures/smoke_high_ddr_stitch/image.bin (tracked)` | **保留**（低于 GitHub 50 MiB 警告线、远低于 100 MiB 硬限；FPGA smoke 需要该 fixture）。见第 6 节 |
| `worktree-status` | `M publish_gate/GATE_REPORT.md` | **预期**：gate 每次运行都会重写自己的报告文件。该文件随本报告的提交一并入库；提交后再跑一次 gate 该 WARN 即消失（第 8 节的确认步骤） |

---

## 6. 剩余 warning：18.77 MiB fixture

- **对象**：`fpga/zcu102/fixtures/smoke_high_ddr_stitch/image.bin`，18.77 MiB，**已被跟踪**（不是本次导入引入）。
- **为什么不是 FAIL**：gate 只在 `>= 50 MiB` 警告、`>= 100 MiB` 判 FAIL。18.77 MiB 只触发 `>= 5 MiB` 的提示级 WARN。
- **为什么保留**：ZCU102 的 `smoke_high_ddr_stitch` 需要这份预置镜像才能在无 Vivado/无权重的情况下复现 smoke；
  移出后会破坏"clone 即可跑"的复现路径。
- **风险**：GitHub 会对 50 MiB 以上文件告警，大 blob 永久留在历史里会放慢 clone。
- **建议（未执行）**：
  1. 给它设体积预算：单个 fixture ≤ 20 MiB，新增同类文件先评估；
  2. 若后续出现第二个 ≥5 MiB fixture，改为 release asset / Hugging Face 并在测试里按需下载；
  3. 只有当一个文件接近 50 MiB 或需要多个大文件时才引入 Git LFS（LFS 有配额与 clone 成本）；
  4. 在 `docs/` 记录 provenance 与许可证，满足 gate 的 provenance 提示。
- 该 WARN 在每次 gate 运行中都会**继续出现**，直到文件被移出或显式豁免；这是已知且被接受的遗留项。

---

## 7. 未覆盖风险

1. **gate 的 pytest 依赖未进仓库**：`isa_v01_compiler` 的测试在"无 pytest"环境会退回
   `unittest discover -s . -t .`，从该目录内执行会因 `ModuleNotFoundError: No module named
   'isa_v01_compiler'` 失败（本次第 1 轮 gate 已实测 exit 1）。仓库文档给出的命令
   `python -B -m unittest discover -s isa_v01_compiler/tests -t .`（在仓库根执行）是通过的。
   `publish_gate/github/isa_v01_gate.yml` 模板**没有**安装 pytest，若直接照搬到 CI，该 job 会在
   原型测试项失败。按"不引入仓库未声明依赖"的要求，本次未改依赖文件；采纳模板时需二选一：
   在 gate job 里 `pip install pytest`，或把原型测试组织成可从父目录 import 的形式。
2. **未运行的既有检查**：`make build`、`make -C runtime test`、`make docs`、
   `make -C rtl/sim lint smoke`、`make sim`（140 MHz 基线）本次未跑 —— 任务范围限定在四个原型目录
   与 gate；这些目录本次**零改动**，它们的状态仍由仓库既有三条 CI pipeline 保证。
3. **硬件/工具链侧未验证**：Vivado 比特流综合与实现、`runtime/driver` 内核模块
   （需 Linux 5.15+ ARM64 头）、ZCU102 上板实测、`benchmarks/receipts` 榜单复算均未执行。
4. **Verilator 版本覆盖**：只实测了 5.032（满足 `>=5.026`）；CI 模板声明的 5.054 未实测，
   5.026 下限也未实测。
5. **平台覆盖**：仅 Linux x86_64 + Python 3.11。Windows（仅 compile/verify）与 WSL2/Docker 路径未验证。
6. **许可证结论不是法务意见**：两个原型目录的 `LICENSE` 是根 Apache-2.0 的复制，未逐文件加 SPDX 头；
   第三方/权重政策仅由 gate 做文档级检查，需版权持有人最终确认。
7. **secret 扫描只覆盖工作树**：历史提交未做全历史扫描（未用 `git filter-repo`/gitleaks）；
   仓库既有的历史未被本次改动触碰。建议上传前另开一次历史扫描。
8. **向量被 force-add**：`vectors/` 在两个原型 `.gitignore` 中仍被忽略，若日后有人用
   `git add -A` 重生成后再提交，可能出现"已跟踪但被忽略"的困惑；建议后续把原型 `.gitignore`
   拆成 `build/` 与 `vectors/` 两条并显式说明。
9. **未做的事**：没有改版本号、没有改 README 主文档、没有改 `pyproject.toml`、没有建 tag。

---

## 8. 上传步骤（**仅文档，本次全部未执行**）

> `origin` 当前指向 `https://github.com/zhtqq325/OpenNPU.git`。**不要向该 upstream 直接 push**。

1. 本地复核产物：
   ```sh
   git status --short                 # 期望：空
   git log --oneline main..github-ready
   git diff --stat main..github-ready
   ./publish_gate/prepublish_gate.sh . --strict --require-prototypes   # 期望 exit 0
   ```
2. 决定目标：推送到 **自己的 fork** 或**新建的空仓库**（不要是 upstream）。
3. 添加一个明确的远端名并只推分支（不推 tag、不 force）：
   ```sh
   git remote add fork https://github.com/<your-account>/OpenNPU.git
   git push fork github-ready          # 首次可用 -u
   ```
4. 在 GitHub UI 上从 `github-ready` 向 `main` 开 PR，PR 描述里贴 gate 摘要与本报告路径。
5. 在仓库设置里开启：Secret scanning + Push protection、Dependabot alerts、branch protection
   （要求 CI 三条 pipeline 通过）。
6. 采纳 gate 模板（可选、单独 PR）：`cp publish_gate/github/isa_v01_gate.yml .github/workflows/`
   —— 采纳前先按第 7 节第 1 条处理 pytest 依赖。
7. 打 tag / 建 release 属于独立决定：本次**未**创建任何 tag 或 release。
8. 若第 4.2 节的 18.77 MiB fixture 需要外置，在 PR 阶段单独提交，不要与本组装混在一起。

---

## 9. 复现命令清单

```sh
# 环境
sudo apt-get install -y build-essential verilator          # Verilator 5.032 (>=5.026)
uv python install 3.11 && python3.11 -m venv .venv311
.venv311/bin/pip install numpy==2.4.6 pytest               # numpy 与 requirements-host.txt 一致

# 门禁
PYTHON=.venv311/bin/python ./publish_gate/prepublish_gate.sh . --strict --require-prototypes

# RTL（自带向量，勿指向编译器目录）
make -C isa_v01_rtl lint
make -C isa_v01_rtl test

# RTL 模拟器跑编译器向量（8 case）
make -C isa_v01_rtl sim
./isa_v01_rtl/build/obj_dir/isa_v01_sim isa_v01_compiler/vectors

# 编译器单测
python -B -m unittest discover -s isa_v01_compiler/tests -t .
```

---

## 10. 合规声明

- 未修改 `/home/trae/opennpu/`（只读复制）。
- 未推送、未上传、未调用 GitHub API、未创建 tag/release、未登录任何远程。
- 冻结的 `rtl/`、`rtl_160m/`、`benchmarks/receipts/`、`release/` 以及 `runtime/`、`python/` 零改动。
- 未引入仓库未声明的依赖（pytest/numpy 仅装在本地 venv，未进 `requirements-*.txt`）。
- gate 报告原件：[publish_gate/GATE_REPORT.md](publish_gate/GATE_REPORT.md)。
