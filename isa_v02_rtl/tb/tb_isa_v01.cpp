// -----------------------------------------------------------------------------
// ISA v0.1 slice testbench (Verilator, C++).
//
// Loads every case directory under <vectors-root> (mem/desc/pkt/expect/meta),
// preloads the DUT through the host ports, runs until the core reports idle (or
// a per-case cycle budget expires) and then checks:
//   * error / error_code / done bitmap against meta.txt
//   * every declared output region against the NumPy golden (expect.hex)
//   * that the write port never touches memory outside a declared region
//   * that no write happens after idle
//   * every `watch` constraint: no write into the watched region before the
//     dependency token retired, and this_token retires after after_token
//   * every `forbid` region received no writes at all
//
// meta.txt keys are specified in spec/vector_format.json.
// -----------------------------------------------------------------------------
#include "Visa_v01_top.h"
#include "verilated.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------- constants --
static constexpr int ADDR_W         = 16;
static constexpr int MEM_WORDS      = 1 << (ADDR_W - 2);
static constexpr int DESC_DEPTH     = 16;
static constexpr int PKT_WORDS      = 16;   // 64 B packet
static constexpr int DESC_WORDS     = 4;    // 128 bit descriptor
static constexpr int FE_WAIT_DEP    = 4;    // isa_v01_pkg::FE_WAIT_DEP
static constexpr long MAX_RUN_CYCLE = 200000;

// ---------------------------------------------------------------- utilities --
static std::vector<std::string> read_lines(const fs::path &p)
{
    std::ifstream in(p);
    if (!in) {
        fprintf(stderr, "cannot open %s\n", p.c_str());
        exit(2);
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

static uint32_t hex32(const std::string &s)
{
    return static_cast<uint32_t>(strtoul(s.c_str(), nullptr, 16));
}

// MSB-first hex string -> little-endian array of 32-bit words.
static void hex_to_words(const std::string &hex, uint32_t *dst, int nwords)
{
    if (static_cast<int>(hex.size()) != nwords * 8) {
        fprintf(stderr, "bad vector width: %zu hex chars, expected %d\n", hex.size(), nwords * 8);
        exit(2);
    }
    for (int i = 0; i < nwords; i++) {
        const size_t end = hex.size() - 8u * static_cast<size_t>(i);
        dst[i] = hex32(hex.substr(end - 8, 8));
    }
}

struct Region {
    uint32_t base;
    uint32_t words;
};

// `watch=<base>:<words>:<after_token>:<this_token>`
struct Watch {
    uint32_t base;
    uint32_t words;
    int after_token;
    int this_token;
};

struct Case {
    std::string name;
    fs::path dir;
    int pkt_count         = 0;
    int expect_error      = 0;
    int expect_error_code = 0;
    uint32_t expect_done  = 0;
    long min_dep_stall    = 0;
    long min_overlap      = 0;
    int  expect_idle      = 1;
    long max_run          = MAX_RUN_CYCLE;
    int  expect_final_fe  = -1;
    std::vector<Region> regions;
    std::vector<Region> forbids;
    std::vector<Watch>  watches;
    std::vector<uint32_t> expect;
};

// Fills dst from a "0xBASE:WORDS[:AFTER:THIS]" style tail.
static void parse_region_tail(const std::string &val, Region *r, size_t *consumed)
{
    const size_t colon = val.find(':');
    r->base  = hex32(val.substr(0, colon));
    const char *rest = val.c_str() + colon + 1;
    char *endp = nullptr;
    r->words = (uint32_t)strtoul(rest, &endp, 10);
    if (consumed) *consumed = (size_t)(endp - val.c_str());
}

static Case load_case(const fs::path &dir)
{
    Case c;
    c.dir  = dir;
    c.name = dir.filename().string();

    for (const auto &line : read_lines(dir / "meta.txt")) {
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = line.substr(0, eq);
        const std::string val = line.substr(eq + 1);

        if (key == "name")                   c.name = val;
        else if (key == "pkt_count")         c.pkt_count = atoi(val.c_str());
        else if (key == "expect_error")      c.expect_error = atoi(val.c_str());
        else if (key == "expect_error_code") c.expect_error_code = atoi(val.c_str());
        else if (key == "expect_done_mask")  c.expect_done = hex32(val);
        else if (key == "expect_idle")       c.expect_idle = atoi(val.c_str());
        else if (key == "max_run")           c.max_run = atol(val.c_str());
        else if (key == "expect_final_fe_state") c.expect_final_fe = atoi(val.c_str());
        else if (key == "min_dep_stall")     c.min_dep_stall = atol(val.c_str());
        else if (key == "min_overlap")       c.min_overlap = atol(val.c_str());
        else if (key == "region") {
            Region r{}; size_t used = 0;
            parse_region_tail(val, &r, &used);
            c.regions.push_back(r);
        } else if (key == "forbid_region") {
            Region r{}; parse_region_tail(val, &r, nullptr);
            c.forbids.push_back(r);
        } else if (key == "watch") {
            Watch w{};
            const size_t c1 = val.find(':');
            const size_t c2 = val.find(':', c1 + 1);
            const size_t c3 = val.find(':', c2 + 1);
            w.base        = hex32(val.substr(0, c1));
            w.words       = (uint32_t)strtoul(val.substr(c1 + 1, c2 - c1 - 1).c_str(), nullptr, 10);
            w.after_token = atoi(val.substr(c2 + 1, c3 - c2 - 1).c_str());
            w.this_token  = atoi(val.substr(c3 + 1).c_str());
            c.watches.push_back(w);
        }
    }

    for (const auto &line : read_lines(dir / "expect.hex")) c.expect.push_back(hex32(line));
    return c;
}

// ---------------------------------------------------------------- DUT harness -
struct Sim {
    VerilatedContext *ctx = nullptr;
    Visa_v01_top     *top = nullptr;

    Sim()
    {
        ctx = new VerilatedContext;
        top = new Visa_v01_top{ctx};
        top->clk        = 0;
        top->rst_n      = 0;
        top->run        = 0;
        top->host_en    = 0;
        top->host_we    = 0;
        top->host_addr  = 0;
        top->host_wdata = 0;
        top->desc_wr_en = 0;
        top->desc_wr_idx = 0;
        top->pkt_push   = 0;
        top->eval();
    }

    ~Sim()
    {
        top->final();
        delete top;
        delete ctx;
    }

    void tick()
    {
        top->clk = 0;
        top->eval();
        top->clk = 1;
        top->eval();
    }

    void reset(int cycles = 4)
    {
        top->rst_n = 0;
        for (int i = 0; i < cycles; i++) tick();
        top->rst_n = 1;
        tick();
    }

    void host_write(uint32_t addr, uint32_t data)
    {
        top->host_en    = 1;
        top->host_we    = 1;
        top->host_addr  = (uint16_t)addr;
        top->host_wdata = data;
        tick();
    }

    uint32_t host_read(uint32_t addr)
    {
        top->host_en   = 1;
        top->host_we   = 0;
        top->host_addr = (uint16_t)addr;
        tick();
        const uint32_t v = top->host_rdata;
        top->host_en = 0;
        return v;
    }
};

static void preload(Sim &s, const fs::path &dir)
{
    const auto mem = read_lines(dir / "mem.hex");
    if (static_cast<int>(mem.size()) != MEM_WORDS) {
        fprintf(stderr, "%s: mem.hex has %zu words, expected %d\n", dir.c_str(), mem.size(), MEM_WORDS);
        exit(2);
    }
    for (int i = 0; i < MEM_WORDS; i++) s.host_write((uint32_t)i * 4u, hex32(mem[i]));
    s.top->host_en = 0;
    s.top->host_we = 0;

    const auto descs = read_lines(dir / "desc.hex");
    for (int i = 0; i < DESC_DEPTH; i++) {
        s.top->desc_wr_en  = 1;
        s.top->desc_wr_idx = (uint8_t)i;
        hex_to_words(descs[i], &s.top->desc_wr_data[0], DESC_WORDS);
        s.tick();
    }
    s.top->desc_wr_en = 0;
}

static void push_packets(Sim &s, const fs::path &dir, int count)
{
    const auto pkts = read_lines(dir / "pkt.hex");
    for (int i = 0; i < count; i++) {
        hex_to_words(pkts[i], &s.top->pkt_push_data[0], PKT_WORDS);
        s.top->pkt_push = 1;
        s.tick();
    }
    s.top->pkt_push = 0;
}

// ---------------------------------------------------------------- run + check -
struct Outcome {
    long run_cycles        = 0;
    long dep_stall_cycles  = 0;   // total cycles spent in FE_WAIT_DEP
    long overlap_cycles    = 0;   // cycles with GEMM *and* ATTN engine busy
    long writes            = 0;
    long writes_after_idle = 0;
    std::vector<long>     token_done_cycle;
    std::vector<uint32_t> write_addrs;
    std::vector<long>     write_cycles;
    uint8_t final_fe_state = 0;
    bool idle              = false;
};

static Outcome run_case(Sim &s, const Case &c, bool verbose)
{
    Outcome o;
    o.token_done_cycle.assign(16, -1);

    s.top->run = 1;

    for (long n = 0; n < c.max_run; n++) {
        // two write streams share the single memory write port: GEMM C and ATTN O
        const bool write_c = s.top->mon_c_wr_en != 0;
        const uint32_t waddr_c = s.top->mon_c_wr_addr;
        const bool write_o = s.top->mon_o_wr_en != 0;
        const uint32_t waddr_o = s.top->mon_o_wr_addr;
        const uint8_t fe = s.top->fe_state;
        // concurrency probe: both engines non-idle in the same cycle
        const bool both_engines = (s.top->engine_state != 0) && (s.top->attn_state != 0);

        s.tick();
        o.run_cycles++;

        if (fe == FE_WAIT_DEP) o.dep_stall_cycles++;
        if (both_engines) o.overlap_cycles++;

        if (write_c) {
            o.writes++;
            o.write_addrs.push_back(waddr_c);
            o.write_cycles.push_back(o.run_cycles);
        }
        if (write_o) {
            o.writes++;
            o.write_addrs.push_back(waddr_o);
            o.write_cycles.push_back(o.run_cycles);
        }

        const uint16_t done_now = s.top->done_bitmap;
        for (int t = 0; t < 16; t++) {
            if ((done_now & (1u << t)) && o.token_done_cycle[t] < 0) o.token_done_cycle[t] = o.run_cycles;
        }

        o.final_fe_state = s.top->fe_state;
        if (s.top->idle) { o.idle = true; break; }
    }

    // Drain: nothing may happen after the core reports idle.
    if (o.idle) {
        for (int i = 0; i < 8; i++) {
            if (s.top->mon_c_wr_en || s.top->mon_o_wr_en) o.writes_after_idle++;
            s.tick();
        }
    }

    if (verbose) {
        printf("    run_cycles=%ld writes=%ld dep_stall=%ld overlap=%ld done=0x%04x fe_state=%u\n",
               o.run_cycles, o.writes, o.dep_stall_cycles, o.overlap_cycles,
               s.top->done_bitmap, s.top->fe_state);
    }
    return o;
}

static bool in_region(uint32_t addr, const Region &r)
{
    return addr >= r.base && addr + 4u <= r.base + 4u * r.words;
}

static int check_case(Sim &s, const Case &c, const Outcome &o)
{
    int fails = 0;

    auto fail = [&](const char *what) {
        printf("  FAIL %s: %s\n", c.name.c_str(), what);
        fails++;
    };

    if (c.expect_idle && !o.idle) {
        fail("core did not reach idle within the cycle limit");
        return fails;
    }
    if (!c.expect_idle && o.idle) {
        fail("core reached idle although a dependency can never be satisfied");
        fails++;
    }
    if (c.expect_final_fe >= 0 && o.final_fe_state != (uint8_t)c.expect_final_fe) {
        printf("  FAIL %s: final fe_state=%u expected %d\n", c.name.c_str(),
               (unsigned)o.final_fe_state, c.expect_final_fe);
        fails++;
    }
    if (o.writes_after_idle != 0) {
        printf("  FAIL %s: %ld C write(s) after idle\n", c.name.c_str(), o.writes_after_idle);
        fails++;
    }

    if ((int)s.top->error != c.expect_error) {
        printf("  FAIL %s: error=%d expected %d\n", c.name.c_str(), (int)s.top->error, c.expect_error);
        fails++;
    }
    if (c.expect_error && (int)s.top->error_code != c.expect_error_code) {
        printf("  FAIL %s: error_code=%d expected %d\n", c.name.c_str(), (int)s.top->error_code, c.expect_error_code);
        fails++;
    }
    if ((uint32_t)s.top->done_bitmap != c.expect_done) {
        printf("  FAIL %s: done=0x%04x expected 0x%04x\n", c.name.c_str(),
               (uint32_t)s.top->done_bitmap, c.expect_done);
        fails++;
    }

    // every write must land inside a declared output region
    for (uint32_t a : o.write_addrs) {
        bool inside = false;
        for (const auto &r : c.regions) inside = inside || in_region(a, r);
        if (!inside) {
            printf("  FAIL %s: write to 0x%04x outside every declared region\n", c.name.c_str(), a);
            fails++;
            break;
        }
    }

    // forbidden regions must never be touched
    for (const auto &r : c.forbids) {
        for (uint32_t a : o.write_addrs) {
            if (in_region(a, r)) {
                printf("  FAIL %s: write to 0x%04x inside the forbidden region 0x%04x\n",
                       c.name.c_str(), a, r.base);
                fails++;
                break;
            }
        }
    }

    // golden comparison
    size_t idx = 0;
    for (const auto &r : c.regions) {
        for (uint32_t w = 0; w < r.words; w++) {
            if (idx >= c.expect.size()) { fail("expect.hex shorter than declared regions"); return fails; }
            const uint32_t got = s.host_read(r.base + 4u * w);
            if (got != c.expect[idx]) {
                if (fails < 6) {
                    printf("  FAIL %s: MEM[0x%04x]=0x%08x expected 0x%08x\n",
                           c.name.c_str(), r.base + 4u * w, got, c.expect[idx]);
                }
                fails++;
            }
            idx++;
        }
    }
    if (idx != c.expect.size()) fail("expect.hex longer than declared regions");

    if (c.expect_error && o.writes != 0) {
        printf("  FAIL %s: %ld write(s) on a faulted packet\n", c.name.c_str(), o.writes);
        fails++;
    }

    // dependency ordering constraints
    for (const auto &w : c.watches) {
        Region region{w.base, w.words};
        const long done_after = (w.after_token >= 0) ? o.token_done_cycle[w.after_token] : -1;
        long early = 0;
        for (size_t i = 0; i < o.write_addrs.size(); i++) {
            if (!in_region(o.write_addrs[i], region)) continue;
            if (done_after < 0 || o.write_cycles[i] <= done_after) early++;
        }
        if (early != 0) {
            printf("  FAIL %s: %ld write(s) to 0x%04x before token %d completed\n",
                   c.name.c_str(), early, w.base, w.after_token);
            fails++;
        }
        if (done_after < 0) {
            printf("  FAIL %s: dependency token %d never completed\n", c.name.c_str(), w.after_token);
            fails++;
        }
        const long done_this = (w.this_token >= 0) ? o.token_done_cycle[w.this_token] : -1;
        if (done_this < 0) {
            printf("  FAIL %s: token %d never completed\n", c.name.c_str(), w.this_token);
            fails++;
        } else if (done_after >= 0 && done_this <= done_after) {
            printf("  FAIL %s: token %d completed at cycle %ld, not after token %d (cycle %ld)\n",
                   c.name.c_str(), w.this_token, done_this, w.after_token, done_after);
            fails++;
        }
        printf("    region 0x%04x: token %d @cycle %ld, token %d @cycle %ld, dep_stall=%ld\n",
               w.base, w.after_token, done_after, w.this_token, done_this, o.dep_stall_cycles);
    }

    if (o.dep_stall_cycles < c.min_dep_stall) {
        printf("  FAIL %s: front-end spent only %ld cycles in FE_WAIT_DEP, expected >= %ld\n",
               c.name.c_str(), o.dep_stall_cycles, c.min_dep_stall);
        fails++;
    }

    // concurrency: the two engines must actually have run at the same time
    if (o.overlap_cycles < c.min_overlap) {
        printf("  FAIL %s: GEMM and ATTN were busy together for only %ld cycles, expected >= %ld\n",
               c.name.c_str(), o.overlap_cycles, c.min_overlap);
        fails++;
    } else if (c.min_overlap > 0) {
        printf("    overlap: GEMM and ATTN both busy for %ld cycles\n", o.overlap_cycles);
    }

    return fails;
}

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);

    const std::string root = (argc > 1) ? argv[1] : "vectors";
    const bool verbose     = (argc > 2 && strcmp(argv[2], "-v") == 0);

    std::vector<fs::path> dirs;
    for (const auto &e : fs::directory_iterator(root)) {
        if (e.is_directory() && fs::exists(e.path() / "meta.txt")) dirs.push_back(e.path());
    }
    if (dirs.empty()) {
        fprintf(stderr, "no case directories with meta.txt under %s\n", root.c_str());
        return 2;
    }
    std::sort(dirs.begin(), dirs.end());

    int failures = 0;
    for (const auto &dir : dirs) {
        Case c = load_case(dir);
        // The wide GEMM path (MAC_J=8) runs the GEMM engine up to 8x faster,
        // so absolute lower bounds tuned for the narrow path scale down with it.
#if defined(MAC_J) && (MAC_J == 8)
        constexpr int kGemmSpeedup = 8;
#else
        constexpr int kGemmSpeedup = 1;
#endif
        c.min_dep_stall = (c.min_dep_stall + kGemmSpeedup - 1) / kGemmSpeedup;
        c.min_overlap   = (c.min_overlap   + kGemmSpeedup - 1) / kGemmSpeedup;
        Sim s;
        s.reset();
        preload(s, dir);
        push_packets(s, dir, c.pkt_count);

        printf("[ RUN  ] %s\n", c.name.c_str());
        const Outcome o = run_case(s, c, verbose);
        const int f = check_case(s, c, o);
        printf("[%s] %s  cycles=%ld\n", f == 0 ? "PASS " : "FAIL ", c.name.c_str(), o.run_cycles);
        failures += f;
    }

    printf("\n%d case(s), %d failure(s)\n", (int)dirs.size(), failures);
    return failures == 0 ? 0 : 1;
}
