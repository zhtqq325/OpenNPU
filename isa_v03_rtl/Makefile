# -----------------------------------------------------------------------------
# ISA v0.1 RTL slice - standalone build (does not touch the rest of the repo).
#
#   make spec    validate spec/ against the RTL constants
#   make lint    verilator --lint-only -Wall
#   make test    spec + lint + NumPy vectors + Verilator build + 12 cases
#   make perf    throughput scenarios (per-engine queues, MAC pipeline)
#   make mac2    same RTL with MAC_PIPE=0 (2 cycles/MAC) for A/B numbers
#   make hol     same RTL with MACQ_DEPTH=1 (v0.2 in-order issue) for A/B numbers
#   make clean   remove build/ and vectors/
#
# Requires Verilator >= 5.026 (CI uses 5.054; developed against 5.032) and a
# C++17 compiler. No --timing is needed: the RTL is fully synchronous and the
# testbench drives clk/eval from C++.
# -----------------------------------------------------------------------------
VERILATOR ?= verilator
PYTHON    ?= python3
JOBS      ?= 2
BUILD     ?= build
VECTORS   ?= vectors
SEED      ?= 20240101
# 1 = MAC-pipelined GEMM (1 MAC/cycle), 0 = old 2-cycles-per-MAC schedule
MAC_PIPE  ?= 1
# per-engine macro queue depth (1 = v0.2 in-order issue, the head-of-line A/B)
MACQ_DEPTH ?= 4

PKG   := rtl/isa_v01_pkg.sv
RTL   := $(PKG) $(filter-out $(PKG),$(sort $(wildcard rtl/*.sv)))
HDRS  := $(wildcard rtl/luts/*.svh)
INC   := -Irtl/luts
TB    := tb/tb_isa_v01.cpp
PERTB := tb/tb_isa_v01_perf.cpp
TOP   := isa_v01_top
# keep the two MAC modes and the two queue depths in separate build trees so
# switching never reuses a stale Verilated model
MACSUF := $(if $(filter 1,$(MAC_PIPE)),,-mac$(MAC_PIPE))$(if $(filter 4,$(MACQ_DEPTH)),,-q$(MACQ_DEPTH))
ODIR  := $(abspath $(BUILD)/obj_dir$(MACSUF))
SIM   := $(ODIR)/isa_v01_sim
PODIR := $(abspath $(BUILD)/obj_perf$(MACSUF))
PSIM  := $(PODIR)/isa_v01_perf

VFLAGS := --top-module $(TOP) -Wall -Wno-fatal $(INC) -GMAC_PIPE=$(MAC_PIPE) \
          -GMACQ_DEPTH=$(MACQ_DEPTH) --Mdir $(ODIR)

.PHONY: all spec lint vectors sim perf test run mac2 clean help

all: test

help:
	@echo "make spec   - validate spec/*.json against the RTL constants"
	@echo "make lint   - verilator --lint-only -Wall"
	@echo "make test   - generate vectors, build simulator, run every case"
	@echo "make perf   - throughput scenarios (MAC_PIPE=$(MAC_PIPE), MACQ_DEPTH=$(MACQ_DEPTH))"
	@echo "make mac2   - rebuild and rerun with MAC_PIPE=0 (2 cycles per MAC, A/B)"
	@echo "make hol    - rerun the throughput scenarios with MACQ_DEPTH=1 (v0.2 issue, A/B)"
	@echo "make vectors- regenerate $(VECTORS)/ with scripts/gen_vectors.py (SEED=$(SEED))"
	@echo "make clean  - remove $(BUILD)/ and $(VECTORS)/"

# -- spec ----------------------------------------------------------------------
spec:
	$(PYTHON) scripts/check_spec.py

# -- lint ----------------------------------------------------------------------
lint:
	@command -v $(VERILATOR) >/dev/null || { \
	    echo "Verilator >= 5.026 with --timing support is required (docs/simulation.md)." >&2; exit 1; }
	$(VERILATOR) --lint-only $(VFLAGS) $(RTL)

# -- vectors -------------------------------------------------------------------
vectors:
	$(PYTHON) scripts/gen_vectors.py --out $(VECTORS) --seed $(SEED)

# -- simulator -----------------------------------------------------------------
sim: $(SIM)

$(SIM): $(RTL) $(HDRS) $(TB) Makefile
	@mkdir -p $(ODIR)
	$(VERILATOR) --cc --exe --build -j $(JOBS) $(VFLAGS) $(RTL) $(TB) -o isa_v01_sim

# -- throughput ----------------------------------------------------------------
perf: $(PSIM)
	$(PSIM)

$(PSIM): $(RTL) $(HDRS) $(PERTB) Makefile
	@mkdir -p $(PODIR)
	$(VERILATOR) --cc --exe --build -j $(JOBS) --top-module $(TOP) -Wall -Wno-fatal $(INC) \
	    -GMAC_PIPE=$(MAC_PIPE) -GMACQ_DEPTH=$(MACQ_DEPTH) --Mdir $(PODIR) $(RTL) $(PERTB) -o isa_v01_perf

# A/B reference: identical RTL, 2-cycle MAC schedule (no MAC pipeline)
mac2:
	$(MAKE) MAC_PIPE=0 test
	$(MAKE) MAC_PIPE=0 perf

# A/B reference: identical RTL, one-deep macro queue (v0.2 in-order issue)
hol:
	$(MAKE) MACQ_DEPTH=1 perf

# -- tests ---------------------------------------------------------------------
test: spec lint vectors $(SIM)
	$(SIM) $(VECTORS)

run: $(SIM)
	$(SIM) $(VECTORS) -v

clean:
	rm -rf $(BUILD) $(VECTORS)
