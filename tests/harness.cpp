// harness <dir>: reads burst.txt, frames.raw, ref.dng; writes out.rgba, merged.f16, linear.f16, flow.i32
#include "../ACamera/Core/BurstCore.h"
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <atomic>
#include <vector>
void run_kernel(const char *n, void **b, const void *p, int x, int y, int lid);

// barriers: 16 fibers per threadgroup, switched round-robin
struct Group { void *main, *fib[16]; bool done[16]; int cur; const char *n; void **b; const void *p; int x, y; };
static thread_local Group G;
static void resume() { int k = G.cur; do k++; while (k < 16 && G.done[k]); G.cur = k; SwitchToFiber(k < 16 ? G.fib[k] : G.main); }
void shim_barrier() { resume(); }
static void CALLBACK body(void *arg) { int id = (int)(intptr_t)arg; for (;;) { run_kernel(G.n, G.b, G.p, G.x, G.y, id); G.done[id] = true; resume(); } }
static void group(int x, int y) {
    G.x = x; G.y = y; memset(G.done, 0, sizeof G.done);
    for (;;) { G.cur = -1; int k = 0; while (k < 16 && G.done[k]) k++; if (k == 16) return; G.cur = k; SwitchToFiber(G.fib[k]); }
}
static std::vector<uint8_t> load(const std::string &p) {
    FILE *f = fopen(p.c_str(), "rb"); if (!f) { printf("missing %s\n", p.c_str()); exit(2); }
    fseek(f, 0, SEEK_END); std::vector<uint8_t> v(ftell(f)); rewind(f); fread(v.data(), 1, v.size(), f); fclose(f); return v;
}
static void save(const std::string &p, const void *d, size_t n) { FILE *f = fopen(p.c_str(), "wb"); fwrite(d, 1, n, f); fclose(f); }

int main(int, char **a) {
    std::string dir = a[1];
    if (dir == "plan") {
        struct { const char *n; double d; float iso, shake; bool night; } c[] = {{"sun", 1/2000., 50, .02f, 0}, {"indoor", 1/60., 200, .02f, 0},
            {"indoor shaky", 1/60., 200, .2f, 0}, {"dim", 1/15., 1600, .02f, 0}, {"night handheld", 1/15., 3000, .02f, 1}, {"night tripod", 1/15., 3000, .001f, 1}, {"zero", 0, 0, 0, 1}};
        for (auto &q : c) {
            BCPlanInput in{q.d, 1/20000., 1.0, q.iso, 50, 6400, q.shake, q.night}; BCExposure e[BC_FRAMES_MAX];
            int n = bc_plan_burst(&in, e); double t = 0; bool ok = n > 0 && n <= BC_FRAMES_MAX;
            for (int i = 0; i < n; i++) { t += e[i].duration; ok = ok && e[i].duration >= in.minDuration && e[i].duration <= in.maxDuration && e[i].iso >= 50 && e[i].iso <= 6400; }
            printf("%-15s %2d frames, first 1/%.0fs ISO%.0f, last 1/%.1fs, total %.2fs %s\n", q.n, n, 1 / e[0].duration, e[0].iso, 1 / e[n-1].duration, t, ok ? "" : "OUT OF RANGE");
        }
        return 0;
    }
    BCBurst b{}; int night; double mi;
    FILE *f = fopen((dir + "/burst.txt").c_str(), "r");
    fscanf(f, "%d %d %d %d %lf %lf %d %d %d %d", &b.width, &b.height, &b.frameCount, &night, &b.meteredDuration, &mi, &b.cfa[0], &b.cfa[1], &b.cfa[2], &b.cfa[3]);
    b.night = night; b.meteredISO = (float)mi;
    for (int i = 0; i < b.frameCount; i++) { double d, s; fscanf(f, "%lf %lf", &d, &s); b.exposure[i] = {d, (float)s}; }
    if (fscanf(f, "%f", &b.bias) != 1) b.bias = 0;
    for (float &s : b.seen) if (fscanf(f, "%f", &s) != 1) s = 0;
    fclose(f);
    static BCDng dng; auto dn = load(dir + "/ref.dng");
    if (!bc_parse_dng(dn.data(), dn.size(), &dng)) { puts("dng parse failed"); return 1; }
    printf("dng black %g %g %g %g white %g neutral %g %g %g noise %g %g map %dx%d illum %d %d fwd %d\n", dng.black[0], dng.black[1], dng.black[2], dng.black[3],
           dng.white, dng.neutral[0], dng.neutral[1], dng.neutral[2], dng.noiseS, dng.noiseR, dng.gmW, dng.gmH, dng.illum1, dng.illum2, dng.hasForward);
    auto raw = load(dir + "/frames.raw");
    bool sure; const float scale = bc_match_levels((uint16_t *)raw.data(), &b, &dng, 0, &sure);
    printf("level scale %g (%s)\n", scale, sure ? "sure" : "guess");
    int ref = bc_pick_reference((uint16_t *)raw.data(), &b); printf("reference %d\n", ref);
    BCPipeline *p = bc_pipeline_create(&b, &dng, ref);
    std::vector<std::vector<uint8_t>> buf(bc_buffer_count(p));
    const size_t guard = 64; size_t total = 0;
    for (size_t i = 0; i < buf.size(); i++) { size_t n = bc_buffer_size(p, (int)i); total += n; buf[i].assign(n + guard + 64, 0xAB); }
    auto at = [&](int id) { return (uint8_t *)(((uintptr_t)buf[id].data() + 63) & ~(uintptr_t)63); };
    printf("buffers %.1f bytes/pixel\n", (double)total / b.width / b.height);
    if (raw.size() != bc_buffer_size(p, bc_raw_buffer())) { puts("raw size mismatch"); return 1; }
    memcpy(at(bc_raw_buffer()), raw.data(), raw.size());
    memcpy(at(bc_gainmap_buffer()), bc_gainmap_data(p), bc_buffer_size(p, bc_gainmap_buffer()));
    unsigned nt = std::max(2u, std::thread::hardware_concurrency() * 3 / 4);
    for (int s = 0; s < 2; s++) {
        if (s) bc_auto_tone(p, (uint16_t *)at(bc_luma_buffer()));
        for (int i = 0; i < bc_pass_count(p, s); i++) {
            const char *k = bc_pass_kernel(p, s, i); void *bind[8]{};
            for (int j = 0; j < bc_pass_binding_count(p, s, i); j++) { auto q = bc_pass_binding(p, s, i, j); bind[j] = at(q.buffer) + q.offset; }
            int gx, gy; bc_pass_grid(p, s, i, &gx, &gy); bool tiled = bc_pass_is_tiled(p, s, i);
            const void *kp = bc_pass_params(p, s, i);
            std::atomic<int> row{0}; std::vector<std::thread> th;
            for (unsigned t = 0; t < nt; t++) th.emplace_back([&] {
                if (tiled) {
                    G.main = ConvertThreadToFiber(nullptr); G.n = k; G.b = bind; G.p = kp;
                    for (int j = 0; j < 16; j++) G.fib[j] = CreateFiber(256 << 10, body, (void *)(intptr_t)j);
                }
                for (int y; (y = row++) < gy;) for (int x = 0; x < gx; x++) tiled ? group(x, y) : run_kernel(k, bind, kp, x, y, 0);
                if (tiled) for (int j = 0; j < 16; j++) DeleteFiber(G.fib[j]);
            });
            for (auto &t : th) t.join();
            if (!strcmp(k, "k_merge") && i + 1 < bc_pass_count(p, s) && strcmp(bc_pass_kernel(p, s, i + 1), "k_merge")) {
                save(dir + "/merged.f16", bind[2], (size_t)b.width * b.height * 2); save(dir + "/flow.i32", bind[1], bc_buffer_size(p, bc_pass_binding(p, s, i, 1).buffer)); }
            if (!strcmp(k, "k_color")) save(dir + "/linear.f16", bind[0], (size_t)b.width * b.height * 8);
        }
    }
    for (size_t i = 0; i < buf.size(); i++) for (size_t j = 0; j < guard - 0 && at((int)i) + bc_buffer_size(p, (int)i) + j < buf[i].data() + buf[i].size(); j++)
        if (at((int)i)[bc_buffer_size(p, (int)i) + j] != 0xAB) { printf("OVERRUN in buffer %zu\n", i); return 1; }
    save(dir + "/out.rgba", at(bc_output_buffer()), (size_t)b.width * b.height * 4);
    save(dir + "/hdr.f16", at(bc_hdr_buffer()), bc_buffer_size(p, bc_hdr_buffer()));
    bc_pipeline_destroy(p); puts("ok");
}
