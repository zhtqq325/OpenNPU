# -----------------------------------------------------------------------------
# ISA v0.1 RTL slice - standalone build (does not touch the rest of the repo).
#
#   make spec    validate spec/ against the RTL constants
#   make lint    verilator --lint-only -Wall
#   make test    spec + lint + NumPy vectors + Verilator build + 10 cases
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

PKG   := rtl/isa_v01_pkg.sv
RTL   := $(PKG) $(filter-out $(PKG),$(sort $(wildcard rtl/*.sv)))
HDRS  := $(wildcard rtl/luts/*.svh)
INC   := -Irtl/luts
TB    := tb/tb_isa_v01.cpp
PERTB := tb/tb_isa_v01_perf.cpp
TOP   := isa_v01_top
ODIR  := $(abspath $(BUILD)/obj_dir)
SIM   := $(ODIR)/isa_v01_sim
PODIR := $(abspath $(BUILD)/obj_perf)
PSIM  := $(PODIR)/isa_v01_perf

VFLAGS := --top-module $(TOP) -Wall -Wno-fatal $(INC) --Mdir $(ODIR)

.PHONY: all spec lint vectors sim perf test run clean help

all: test

help:
	@echo "make spec   - validate spec/*.json against the RTL constants"
	@echo "make lint   - verilator --lint-only -Wall"
	@echo "make test   - generate vectors, build simulator, run every case"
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
	    --Mdir $(PODIR) $(RTL) $(PERTB) -o isa_v01_perf

# -- tests ---------------------------------------------------------------------
test: spec lint vectors $(SIM)
	$(SIM) $(VECTORS)

run: $(SIM)
	$(SIM) $(VECTORS) -v

clean:
	rm -rf $(BUILD) $(VECTORS)
