// -----------------------------------------------------------------------------
// ISA v0.1 slice - throughput testbench (Verilator, C++).
//
// This is a *measurement* harness, not a correctness test: it pushes bursts of
// independent and dependent macros and counts cycles. The only instrumentation is
// the status ports of isa_v01_top (fe_state, engine_state, attn_state, idle) plus
// the two output write traces.
//
// Measured per scenario:
//   cycles            run-loop cycles from run=1 until idle
//   i2i marginal      (last_issue - first_issue) / (macros - 1)   steady state
//   i2i mean          mean of consecutive issue deltas
//   busy              fraction of cycles with at least one engine non-idle
//   gemm / attn       fraction of cycles each engine is non-idle
//   fe idle           cycles in FE_IDLE (queue empty, nothing to do)
//   fe starved        cycles in FE_ISSUE   (decoded macro waiting for room in the
//                                         queue of its own engine, i.e. that
//                                         engine queue is full)
//   fe dep stall      cycles in FE_WAIT_DEP
//   overlap           cycles with GEMM *and* ATTN busy simultaneously
//   macros/cycle, MACs/cycle
//
// Note on MAC accounting: ATTN contributes 2*S*D MACs (S*D for QK, S*D for PV).
// The same binary measures MAC_PIPE=1 (default) and MAC_PIPE=0 (-G override), so
// the MAC-pipeline gain and the overlap gain can be separated.
// -----------------------------------------------------------------------------
#include "Visa_v01_top.h"
#include "verilated.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// isa_v01_pkg state encodings
static constexpr uint8_t FE_IDLE     = 0;
static constexpr uint8_t FE_WAIT_DEP = 4;
static constexpr uint8_t FE_ISSUE    = 5;
static constexpr uint8_t G_IDLE      = 0;
static constexpr uint8_t A_IDLE      = 0;

static constexpr int  ADDR_W         = 16;
static constexpr int  MEM_WORDS      = 1 << (ADDR_W - 2);
static constexpr int  DESC_DEPTH     = 16;
static constexpr int  PKT_WORDS      = 16;
static constexpr int  DESC_WORDS     = 4;
static constexpr int  PKT_DEPTH      = 8;
static constexpr long MAX_RUN_CYCLE  = 400000;

// ------------------------------------------------------------------ macros ----
struct Macro {
    bool     attn = false;
    uint16_t base_a = 0, base_b = 0, base_c = 0;   // GEMM
    uint16_t sa = 0, sb = 0, sc = 0;
    uint8_t  m = 0, n = 0, k = 0;
    uint16_t base_q = 0, base_k = 0, base_v = 0, base_o = 0;   // ATTN
    uint16_t stride_k = 0, stride_v = 0;
    uint8_t  d = 0, s = 0;
    uint16_t dep_mask = 0;
    int      token = 0;
    int      macs = 0;
};

// ------------------------------------------------------------------ packing ---
static uint16_t pack_desc_gemm(const Macro &mm, uint8_t *out)
{
    memset(out, 0, DESC_WORDS * 4);
    uint64_t lo = 0, hi = 0;
    auto set = [](uint64_t &word, int lsb, int width, uint64_t value) {
        word |= (value & ((1ull << width) - 1)) << lsb;
    };
    set(lo, 0, 16, mm.base_a);
    set(lo, 16, 16, mm.base_b);
    set(lo, 32, 16, mm.base_c);
    set(lo, 48, 8, mm.m);
    set(lo, 56, 8, mm.n);
    set(hi, 0, 8, mm.k);            // bits [71:64]
    set(hi, 8, 16, mm.sa);          // bits [87:72]
    set(hi, 24, 16, mm.sb);         // bits [103:88]
    set(hi, 40, 16, mm.sc);         // bits [119:104]
    // dtype[121:120] = 0, valid[122] = 1, kind[123] = 0, stage[125:124] = 0
    set(hi, 58, 1, 1);
    memcpy(out, &lo, 8);
    memcpy(out + 8, &hi, 8);
    return 0;
}

static void pack_desc_attn(const Macro &mm, uint8_t *out)
{
    memset(out, 0, DESC_WORDS * 4);
    uint64_t lo = 0, hi = 0;
    auto set = [](uint64_t &word, int lsb, int width, uint64_t value) {
        word |= (value & ((1ull << width) - 1)) << lsb;
    };
    set(lo, 0, 16, mm.base_q);
    set(lo, 16, 16, mm.base_k);
    set(lo, 32, 16, mm.base_v);
    set(lo, 48, 16, mm.base_o);
    set(hi, 0, 8, mm.d);            // bits [71:64]
    set(hi, 8, 8, mm.s);            // bits [79:72]
    set(hi, 16, 16, mm.stride_k);   // bits [95:80]
    set(hi, 32, 16, mm.stride_v);   // bits [111:96]
    set(hi, 58, 1, 1);              // valid[122]
    set(hi, 59, 1, 1);              // kind[123] = 1 (ATTN)
    memcpy(out, &lo, 8);
    memcpy(out + 8, &hi, 8);
}

static uint64_t pack_packet(const Macro &mm, int desc_idx)
{
    uint64_t lo = 0;
    lo |= (uint64_t)(mm.attn ? 0x02 : 0x01);
    lo |= (uint64_t)desc_idx << 16;
    lo |= (uint64_t)(mm.dep_mask & 0xFFFF) << 24;
    lo |= (uint64_t)(mm.token & 0xFFFF) << 40;
    return lo;
}

// ------------------------------------------------------------------ scenario --
struct Scenario {
    std::string name;
    std::string note;
    std::vector<Macro> macros;
};

static Macro gemm_macro(uint16_t ba, uint16_t bb, uint16_t bc, int dim, int token,
                        uint16_t dep = 0)
{
    Macro mm;
    mm.base_a = ba; mm.base_b = bb; mm.base_c = bc;
    mm.sa = (uint16_t)dim; mm.sb = (uint16_t)dim; mm.sc = (uint16_t)(dim * 4);
    mm.m = mm.n = mm.k = (uint8_t)dim;
    mm.token = token;
    mm.dep_mask = dep;
    mm.macs = dim * dim * dim;
    return mm;
}

static Macro attn_macro(uint16_t bq, uint16_t bk, uint16_t bv, uint16_t bo,
                        int d, int s, int token, uint16_t dep = 0)
{
    Macro mm;
    mm.attn = true;
    mm.base_q = bq; mm.base_k = bk; mm.base_v = bv; mm.base_o = bo;
    mm.stride_k = (uint16_t)d; mm.stride_v = (uint16_t)d;
    mm.d = (uint8_t)d; mm.s = (uint8_t)s;
    mm.token = token;
    mm.dep_mask = dep;
    mm.macs = 2 * s * d;
    return mm;
}

// Fixed, disjoint scratch regions inside the 64 KiB store.
static constexpr uint16_t G8_A = 0x0000, G8_B = 0x0800, G8_C = 0x1000;  // 256 B C
static constexpr uint16_t GV_A = 0x0100, GV_B = 0x0900, GV_C = 0x1400;
static constexpr uint16_t G4_A = 0x0200, G4_B = 0x0A00, G4_C = 0x1800;
static constexpr uint16_t A8_Q = 0x4000, A8_K = 0x4100, A8_V = 0x4200, A8_O = 0x5000;
static constexpr uint16_t A16_Q = 0x4400, A16_K = 0x4500, A16_V = 0x4600, A16_O = 0x5100;

static std::vector<Scenario> build_scenarios()
{
    std::vector<Scenario> sc;
    const int burst = 8;
    int tok = 1;

    {   // isolated single macro: the "non-overlapped upper bound" reference
        Scenario s{"gemm_8x8x8_x1", "one 8x8x8 GEMM, reference latency", {}};
        s.macros.push_back(gemm_macro(G8_A, G8_B, G8_C, 8, tok++));
        sc.push_back(s);
    }
    {   // bursts of independent macros, one kind per stream
        Scenario s{"gemm_8x8x8_x8", "8 independent 8x8x8 GEMM", {}};
        tok = 1;
        for (int i = 0; i < burst; i++)
            s.macros.push_back(gemm_macro(G8_A, G8_B, (uint16_t)(G8_C + 0x300 * i), 8, tok++));
        sc.push_back(s);
    }
    {
        Scenario s{"gemv_1x8x8_x8", "8 independent 1x8x8 GEMV", {}};
        tok = 1;
        for (int i = 0; i < burst; i++) {
            Macro mm = gemm_macro(GV_A, GV_B, (uint16_t)(GV_C + 0x40 * i), 8, tok++);
            mm.m = 1;                    // GEMV: M = 1
            mm.macs = 1 * 8 * 8;
            s.macros.push_back(mm);
        }
        sc.push_back(s);
    }
    {
        Scenario s{"tile_4x4x4_x8", "8 independent 4x4x4 GEMM", {}};
        tok = 1;
        for (int i = 0; i < burst; i++)
            s.macros.push_back(gemm_macro(G4_A, G4_B, (uint16_t)(G4_C + 0x40 * i), 4, tok++));
        sc.push_back(s);
    }
    {
        Scenario s{"attn_d8s8_x8", "8 independent ATTN D=8 S=8", {}};
        tok = 1;
        for (int i = 0; i < burst; i++)
            s.macros.push_back(attn_macro(A8_Q, A8_K, A8_V, (uint16_t)(A8_O + 0x40 * i), 8, 8, tok++));
        sc.push_back(s);
    }
    {
        Scenario s{"attn_d16s16_x8", "8 independent ATTN D=16 S=16", {}};
        tok = 1;
        for (int i = 0; i < burst; i++)
            s.macros.push_back(attn_macro(A16_Q, A16_K, A16_V, (uint16_t)(A16_O + 0x80 * i), 16, 16, tok++));
        sc.push_back(s);
    }
    {   // mixed independent packets: GEMM -> GEMV -> 4x4x4 -> ATTN, repeated 3x
        Scenario s{"mixed_12", "independent mix: 8x8x8 GEMM, GEMV, 4x4x4, ATTN x3", {}};
        tok = 1;
        for (int r = 0; r < 3; r++) {
            s.macros.push_back(gemm_macro(G8_A, G8_B, (uint16_t)(G8_C + 0x300 * r), 8, tok++));
            Macro v = gemm_macro(GV_A, GV_B, (uint16_t)(GV_C + 0x40 * r), 8, tok++);
            v.m = 1; v.macs = 64;
            s.macros.push_back(v);
            s.macros.push_back(gemm_macro(G4_A, G4_B, (uint16_t)(G4_C + 0x40 * r), 4, tok++));
            s.macros.push_back(attn_macro(A8_Q, A8_K, A8_V, (uint16_t)(A8_O + 0x40 * r), 8, 8, tok++));
        }
        sc.push_back(s);
    }
    {   // overlap probe: two independent macros that use *different* engines
        Scenario s{"gemm_then_attn", "independent GEMM then ATTN (different engines)", {}};
        tok = 1;
        s.macros.push_back(gemm_macro(G8_A, G8_B, G8_C, 8, tok++));
        s.macros.push_back(attn_macro(A8_Q, A8_K, A8_V, A8_O, 8, 8, tok++));
        sc.push_back(s);
    }
    {   // same probe with the order reversed: the short macro starts first
        Scenario s{"attn_then_gemm", "independent ATTN then GEMM (short macro first)", {}};
        tok = 1;
        s.macros.push_back(attn_macro(A8_Q, A8_K, A8_V, A8_O, 8, 8, tok++));
        s.macros.push_back(gemm_macro(G8_A, G8_B, G8_C, 8, tok++));
        sc.push_back(s);
    }
    {   // steady-state overlap: GEMM/ATTN pairs alternated, no dependencies
        Scenario s{"pair_gemm_attn_x4", "4x (GEMM 8x8x8 + ATTN D8S8), all independent", {}};
        tok = 1;
        for (int r = 0; r < 4; r++) {
            s.macros.push_back(gemm_macro(G8_A, G8_B, (uint16_t)(G8_C + 0x300 * r), 8, tok++));
            s.macros.push_back(attn_macro(A8_Q, A8_K, A8_V, (uint16_t)(A8_O + 0x40 * r), 8, 8, tok++));
        }
        sc.push_back(s);
    }
    {   // head-of-line probe: a GEMM burst followed by a heavy, independent ATTN
        // burst. Both engines have real work here, so a large part of the ATTN
        // time can be hidden - but only if the front-end is allowed to look past
        // the GEMM head of the packet queue (v0.3 per-engine queues vs
        // -GMACQ_DEPTH=1, which reproduces the v0.2 in-order issue policy).
        Scenario s{"hol_gemm4_attn_burst", "4 GEMM 8x8x8 then 4 ATTN D16S16, independent", {}};
        tok = 1;
        for (int r = 0; r < 4; r++)
            s.macros.push_back(gemm_macro(G8_A, G8_B, (uint16_t)(G8_C + 0x400 * r), 8, tok++));
        for (int r = 0; r < 4; r++)
            s.macros.push_back(attn_macro(A16_Q, A16_K, A16_V, (uint16_t)(A16_O + 0x80 * r), 16, 16, tok++));
        sc.push_back(s);
    }
    {   // dependency chain GEMM -> ATTN -> GEMM, three links
        Scenario s{"chain_gemm_attn_gemm", "dependent chain GEMM->ATTN->GEMM (one pass)", {}};
        tok = 1;
        int t0 = tok++;
        s.macros.push_back(gemm_macro(G4_A, G4_B, G4_C, 4, t0));
        int t1 = tok++;
        s.macros.push_back(attn_macro(A8_Q, A8_K, A8_V, A8_O, 8, 8, t1, (uint16_t)(1u << t0)));
        int t2 = tok++;
        s.macros.push_back(gemm_macro(G4_A, G4_B, (uint16_t)(G4_C + 0x40), 4, t2, (uint16_t)(1u << t1)));
        sc.push_back(s);
    }
    {   // three chained passes back to back
        Scenario s{"chain_x3", "GEMM->ATTN->GEMM repeated 3x with dependencies", {}};
        tok = 1;
        std::vector<int> last;
        for (int r = 0; r < 3; r++) {
            int t0 = tok++;
            s.macros.push_back(gemm_macro(G4_A, G4_B, (uint16_t)(G4_C + 0x40 * r), 4, t0));
            int t1 = tok++;
            uint16_t dep = (uint16_t)(1u << t0);
            s.macros.push_back(attn_macro(A8_Q, A8_K, A8_V, (uint16_t)(A8_O + 0x40 * r), 8, 8, t1, dep));
            int t2 = tok++;
            s.macros.push_back(gemm_macro(G4_A, G4_B, (uint16_t)(G4_C + 0x40 * (3 + r)), 4, t2,
                                          (uint16_t)(1u << t1)));
        }
        sc.push_back(s);
    }
    return sc;
}

// ------------------------------------------------------------------ harness ---
struct Sim {
    VerilatedContext *ctx = new VerilatedContext;
    Visa_v01_top     *top = new Visa_v01_top{ctx};

    Sim()
    {
        top->clk = 0; top->rst_n = 0; top->run = 0;
        top->host_en = 0; top->host_we = 0; top->host_addr = 0; top->host_wdata = 0;
        top->desc_wr_en = 0; top->desc_wr_idx = 0; top->pkt_push = 0;
        top->eval();
    }
    ~Sim() { top->final(); delete top; delete ctx; }

    void tick()
    {
        top->clk = 0; top->eval();
        top->clk = 1; top->eval();
    }
    void reset()
    {
        top->rst_n = 0;
        top->run = 0;
        for (int i = 0; i < 4; i++) tick();
        top->rst_n = 1;
        tick();
    }
};

static void load_scenario(Sim &s, const Scenario &sc)
{
    // zero the store (data values are irrelevant for timing, but keep it defined)
    for (int i = 0; i < MEM_WORDS; i++) {
        s.top->host_en = 1; s.top->host_we = 1;
        s.top->host_addr = (uint16_t)(i * 4);
        s.top->host_wdata = 0;
        s.tick();
    }
    s.top->host_en = 0; s.top->host_we = 0;

    for (size_t i = 0; i < sc.macros.size(); i++) {
        uint8_t desc[16];
        if (sc.macros[i].attn) pack_desc_attn(sc.macros[i], desc);
        else                   pack_desc_gemm(sc.macros[i], desc);
        s.top->desc_wr_en = 1;
        s.top->desc_wr_idx = (uint8_t)i;
        memcpy(&s.top->desc_wr_data[0], desc, 16);
        s.tick();
    }
    s.top->desc_wr_en = 0;
    s.top->pkt_push = 0;
}

// Keep the 8-deep packet queue topped up while the run proceeds, so the stream
// never starves the front-end (this is what makes the measurement steady state).
static void feed_packet(Sim &s, const Scenario &sc, size_t &next)
{
    if (next >= sc.macros.size() || s.top->pkt_count >= PKT_DEPTH) {
        s.top->pkt_push = 0;
        return;
    }
    const uint64_t lo = pack_packet(sc.macros[next], (int)next);
    for (int w = 0; w < PKT_WORDS; w++) s.top->pkt_push_data[w] = 0;
    s.top->pkt_push_data[0] = (uint32_t)lo;
    s.top->pkt_push_data[1] = (uint32_t)(lo >> 32);
    s.top->pkt_push = 1;
    next++;
}

struct MacroRecord {
    bool attn;
    long issue_cycle;
    long end_cycle;
};

struct Result {
    long cycles = 0;
    long busy_cycles = 0;         // at least one engine running
    long gemm_busy = 0;
    long attn_busy = 0;
    long overlap = 0;             // both engines running
    long fe_idle = 0;
    long fe_wait_dep = 0;
    long fe_starved = 0;          // FE_ISSUE: target engine queue full
    long macs = 0;
    std::vector<MacroRecord> records;
    bool idle = false;
};

static Result measure(Sim &s, const Scenario &sc)
{
    Result r;
    s.top->run = 1;

    uint8_t prev_g = s.top->engine_state;
    uint8_t prev_a = s.top->attn_state;
    size_t next_macro = 0;
    size_t next_pkt = 0;

    for (long n = 0; n < MAX_RUN_CYCLE; n++) {
        feed_packet(s, sc, next_pkt);

        const uint8_t g = s.top->engine_state;
        const uint8_t a = s.top->attn_state;
        const uint8_t fe = s.top->fe_state;
        const bool g_run = (g != G_IDLE);
        const bool a_run = (a != A_IDLE);

        if (g_run && a_run) r.overlap++;
        if (g_run) r.gemm_busy++;
        if (a_run) r.attn_busy++;
        if (g_run || a_run) r.busy_cycles++;
        if (fe == FE_IDLE) r.fe_idle++;
        if (fe == FE_WAIT_DEP) r.fe_wait_dep++;
        if (fe == FE_ISSUE) r.fe_starved++;

        // rising edge of an engine leaving IDLE == macro issue
        if (prev_g == G_IDLE && g_run) {
            r.records.push_back({false, n, -1});
            if (next_macro < sc.macros.size()) r.macs += sc.macros[next_macro].macs;
            next_macro++;
        }
        if (prev_a == A_IDLE && a_run) {
            r.records.push_back({true, n, -1});
            if (next_macro < sc.macros.size()) r.macs += sc.macros[next_macro].macs;
            next_macro++;
        }
        // falling edge == macro retire
        if (prev_g != G_IDLE && !g_run) {
            for (auto it = r.records.rbegin(); it != r.records.rend(); ++it)
                if (!it->attn && it->end_cycle < 0) { it->end_cycle = n; break; }
        }
        if (prev_a != A_IDLE && !a_run) {
            for (auto it = r.records.rbegin(); it != r.records.rend(); ++it)
                if (it->attn && it->end_cycle < 0) { it->end_cycle = n; break; }
        }

        s.tick();
        r.cycles++;
        prev_g = g;
        prev_a = a;

        if (s.top->idle) { r.idle = true; break; }
    }

    s.top->pkt_push = 0;
    for (auto &rec : r.records) if (rec.end_cycle < 0) rec.end_cycle = r.cycles;
    return r;
}

static double pct(long v, long total) { return total ? 100.0 * (double)v / (double)total : 0.0; }

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);
    const bool detail = (argc > 1 && strcmp(argv[1], "-v") == 0);

    std::vector<Scenario> scenarios = build_scenarios();

    printf("%-22s %6s %8s %9s %8s %7s %7s %6s %7s %8s %8s %10s %9s\n",
           "scenario", "macros", "cycles", "i2i_ss", "busy%", "gemm%", "attn%",
           "ovlp", "fe%idle", "fe%deps", "fe%star", "macros/cyc", "MACs/cyc");
    printf("%s\n", std::string(122, '-').c_str());

    for (const auto &sc : scenarios) {
        if (sc.macros.size() > DESC_DEPTH) {
            fprintf(stderr, "%s: %zu macros exceed the descriptor table depth\n",
                    sc.name.c_str(), sc.macros.size());
            return 2;
        }
        Sim s;
        s.reset();
        load_scenario(s, sc);
        const Result r = measure(s, sc);

        const double n = (double)r.records.size();
        double i2i_min = 0.0, i2i_mean = 0.0;
        if (r.records.size() >= 2) {
            i2i_min = (double)(r.records.back().issue_cycle - r.records.front().issue_cycle) / (n - 1);
            for (size_t i = 1; i < r.records.size(); i++)
                i2i_mean += (double)(r.records[i].issue_cycle - r.records[i - 1].issue_cycle);
            i2i_mean /= (double)(r.records.size() - 1);
        }
        printf("%-22s %6zu %8ld %9.2f %8.2f %7.2f %7.2f %6ld %7.2f %8.2f %8.2f %10.4f %9.4f\n",
               sc.name.c_str(), r.records.size(), r.cycles, i2i_min,
               pct(r.busy_cycles, r.cycles), pct(r.gemm_busy, r.cycles),
               pct(r.attn_busy, r.cycles), r.overlap,
               pct(r.fe_idle, r.cycles), pct(r.fe_wait_dep, r.cycles),
               pct(r.fe_starved, r.cycles),
               n / (double)r.cycles, (double)r.macs / (double)r.cycles);

        if (!r.idle) printf("    WARNING: %s did not reach idle\n", sc.name.c_str());
        if (r.overlap != 0) printf("    NOTE: %s had %ld overlap cycles\n", sc.name.c_str(), r.overlap);

        if (detail) {
            printf("    %-4s %8s %8s %8s %8s\n", "idx", "kind", "issue", "dur", "gap");
            for (size_t i = 0; i < r.records.size(); i++) {
                const auto &rec = r.records[i];
                const long dur = rec.end_cycle - rec.issue_cycle;
                long bubble = -1;
                if (i + 1 < r.records.size()) bubble = r.records[i + 1].issue_cycle - rec.end_cycle;
                printf("    %-4zu %8s %8ld %8ld %8ld\n", i,
                       rec.attn ? "ATTN" : "GEMM", rec.issue_cycle, dur, bubble);
            }
        }
    }
    return 0;
}
