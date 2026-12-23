#include "BurstCore.h"
#include "KernelTypes.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static_assert(BC_FRAMES_MAX == BC_MAX_FRAMES, "frame limits must match");

// ---------------------------------------------------------------- exposure planning

int bc_plan_burst(const BCPlanInput *in, BCExposure *out) {
    const double metered = in->meteredDuration * in->meteredISO;
    const bool tripod = in->shake < 0.004f, steady = in->shake < 0.06f;
    const double brightness = metered / (in->minISO * 0.01);        // > 1: base ISO at 1/100 s is not enough light
    const bool dark = brightness > 8;
    // Underexpose to protect highlights; less so in the dark, where read noise dominates.
    const double under = in->night ? 1.0 : (dark ? 1.6 : 2.4);
    const double product = metered / under;

    double cap;
    if (in->night) cap = tripod ? 1.0 : (steady ? 1.0 / 3 : 1.0 / 10);
    else cap = steady ? 1.0 / 15 : 1.0 / 40;
    cap = std::min(cap, in->maxDuration);

    const double shortCap = in->night && !tripod ? cap / 2 : cap;
    double base = product / in->minISO, duration = base;
    if (base > 0.01) duration = in->night ? base : 0.01 * std::sqrt(base / 0.01);   // split between time and gain
    duration = std::clamp(duration, in->minDuration, std::max(shortCap, in->minDuration));
    const float iso = (float)std::clamp(product / duration, (double)in->minISO, (double)in->maxISO);

    int shorts;
    if (in->night) shorts = tripod ? 6 : 9;
    else shorts = brightness < 2 ? 5 : (dark ? 8 : 6);

    // HDR+ with bracketing: finish with longer frames for clean shadows when the phone is still enough.
    int longs = in->night ? (tripod ? 0 : 3) : 1;
    const double ratio = std::min(4.0, cap / duration);
    if (ratio < 1.5 || !steady) longs = 0;

    int n = 0;
    for (int i = 0; i < shorts; i++) out[n++] = {duration, iso};
    for (int i = 0; i < longs; i++) out[n++] = {duration * ratio, iso};
    return n;
}

// ---------------------------------------------------------------- colour

typedef struct { double m[9]; } M3;
static M3 mul(const M3 &a, const M3 &b) {
    M3 r{};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r.m[i * 3 + j] += a.m[i * 3 + k] * b.m[k * 3 + j];
    return r;
}
static M3 inverse(const M3 &a) {
    const double *m = a.m;
    double d = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (std::fabs(d) < 1e-12) return {{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    M3 r = {{m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
             m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
             m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3]}};
    for (double &v : r.m) v /= d;
    return r;
}
static void apply(const M3 &a, const double v[3], double o[3]) {
    for (int i = 0; i < 3; i++) o[i] = a.m[i * 3] * v[0] + a.m[i * 3 + 1] * v[1] + a.m[i * 3 + 2] * v[2];
}
static M3 diag(double a, double b, double c) { return {{a, 0, 0, 0, b, 0, 0, 0, c}}; }

static double illuminantKelvin(int code) {
    switch (code) {
        case 17: return 2856; case 18: return 4874; case 19: return 6774; case 20: return 5503;
        case 21: return 6504; case 22: return 7504; case 23: return 5003; case 24: return 3200;
        case 3: return 2850; case 1: case 4: case 9: return 5500; case 10: return 6500; case 11: return 7500; case 2: return 4200;
        default: return 5000;
    }
}

// White balanced camera RGB -> linear Display P3, following the DNG specification.
static M3 colorMatrix(const BCDng &d, const double n[3]) {
    const M3 toP3 = {{2.4934969, -0.9313836, -0.4027108, -0.8294890, 1.7626641, 0.0236247, 0.0358458, -0.0761724, 0.9568845}};
    M3 out;
    if (!d.hasColor) {
        out = {{1.55, -0.45, -0.10, -0.22, 1.50, -0.28, 0.02, -0.52, 1.50}};
    } else {
        const double t1 = illuminantKelvin(d.illum1), t2 = illuminantKelvin(d.illum2);
        double kelvin = 5000, w = 0, white[3] = {0.95, 1, 1.09};
        M3 cm{}, inv{};
        for (int it = 0; it < 12; it++) {
            w = std::fabs(t1 - t2) < 1 ? 0 : std::clamp((1 / kelvin - 1 / t1) / (1 / t2 - 1 / t1), 0.0, 1.0);
            for (int i = 0; i < 9; i++) cm.m[i] = d.cm1[i] * (1 - w) + d.cm2[i] * w;
            inv = inverse(cm);
            apply(inv, n, white);
            const double s = white[0] + white[1] + white[2], x = white[0] / s, y = white[1] / s;
            const double q = (x - 0.3320) / (0.1858 - y);
            kelvin = std::clamp(449 * q * q * q + 3525 * q * q + 6823.3 * q + 5520.33, 1800.0, 15000.0);
        }
        const M3 brad = {{0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296}};
        const double d65[3] = {0.95047, 1, 1.08883}, d50[3] = {0.96422, 1, 0.82521};
        M3 toXYZ;
        double from[3];
        if (d.hasForward) {
            for (int i = 0; i < 9; i++) toXYZ.m[i] = d.fm1[i] * (1 - w) + d.fm2[i] * w;
            std::copy(d50, d50 + 3, from);
        } else {
            toXYZ = mul(inv, diag(n[0], n[1], n[2]));
            for (int i = 0; i < 3; i++) from[i] = white[i] / white[1];
        }
        double a[3], b[3];
        apply(brad, from, a); apply(brad, d65, b);
        const M3 cat = mul(inverse(brad), mul(diag(b[0] / a[0], b[1] / a[1], b[2] / a[2]), brad));
        out = mul(toP3, mul(cat, toXYZ));
    }
    for (int r = 0; r < 3; r++) {       // neutral stays exactly neutral
        const double s = out.m[r * 3] + out.m[r * 3 + 1] + out.m[r * 3 + 2];
        if (std::fabs(s) > 1e-6) for (int c = 0; c < 3; c++) out.m[r * 3 + c] /= s;
    }
    return out;
}

// ---------------------------------------------------------------- reference frame

static double exposureOf(const BCExposure &e) { return e.duration * e.iso; }

int bc_pick_reference(const uint16_t *frames, const BCBurst *b) {
    const size_t area = (size_t)b->width * b->height;
    const int green = b->cfa[0] == 1 ? 0 : 1;
    double shortest = 1e30, best = -1;
    int pick = 0, seen = 0;
    for (int i = 0; i < b->frameCount; i++) shortest = std::min(shortest, exposureOf(b->exposure[i]));
    for (int f = 0; f < b->frameCount && seen < 3; f++) {
        if (exposureOf(b->exposure[f]) > shortest * 1.05) continue;
        seen++;
        const uint16_t *p = frames + area * f;
        double s = 0;
        for (int y = 0; y + 4 < b->height; y += 16) {
            const uint16_t *row = p + (size_t)y * b->width + green;
            for (int x = 0; x + 6 < b->width; x += 2) {
                const double dx = (double)row[x + 2] - row[x], dy = (double)row[x + 2 * b->width] - row[x];
                s += dx * dx + dy * dy;
            }
        }
        if (s > best * 1.02) { best = s; pick = f; }   // near ties go to the earliest frame: least shutter lag
    }
    return pick;
}

// ---------------------------------------------------------------- pass list

enum {
    B_RAW, B_GAINMAP, B_MERGED, B_FLOW, B_FULL4A, B_FULL4B, B_FULL1, B_LUMA, B_FITA, B_FITB, B_OUT, B_HDR,
    B_REFPYR, B_ALTPYR = B_REFPYR + 4, B_FLOWPYR = B_ALTPYR + 4,
    B_G = B_FLOWPYR + 4, B_W = B_G + 8, B_O = B_W + 8, B_COUNT = B_O + 8
};

static const char *const kKernels[] = {
    "k_gray", "k_down", "k_align", "k_merge", "k_shade", "k_green", "k_rgb", "k_chroma", "k_color", "k_luma4",
    "k_expose", "k_down4", "k_fuse", "k_gainStats", "k_box", "k_gainFit", "k_tone", "k_atrous", "k_finish", "k_hdr"};
int bc_kernel_count(void) { return (int)(sizeof(kKernels) / sizeof(kKernels[0])); }
const char *bc_kernel_name(int i) { return kKernels[i]; }

struct Pass { const char *kernel; KP p; int gx, gy; bool tiled; std::vector<BCBinding> bind; };

struct BCPipeline {
    KP base{};
    size_t size[B_COUNT]{};
    std::vector<Pass> stage[2];
    std::vector<float> gainMap;
    float underexposure = 1;
    float brightness = 1;           // exposure compensation as a gain
    float seen[5] = {};
    bool night = false;
    double effectiveFrames = 1;

    void need(int id, size_t bytes) { size[id] = std::max(size[id], bytes); }
    void add(int s, const char *k, const KP &p, int gx, int gy, std::vector<BCBinding> b, bool tiled = false) {
        stage[s].push_back({k, p, gx, gy, tiled, std::move(b)});
    }
};

static int tilesFor(int dim, int stride) { return (dim + stride - 1) / stride + 1; }

float bc_match_levels(const uint16_t *f, const BCBurst *b, BCDng *d, float hint, bool *sure) {
    // darkest and brightest levels over all frames, ignoring a few stuck pixels
    const size_t area = (size_t)b->width * b->height, total = area * (size_t)b->frameCount;
    std::vector<uint32_t> hist(65536);
    size_t n = 0;
    for (size_t i = 0; i < total; i += 61, n++) hist[f[i]]++;
    auto level = [&](double q) {
        size_t want = (size_t)(q * (double)n), seen = 0;
        for (int v = 0; v < 65536; v++) if ((seen += hist[v]) > want) return (float)v;
        return 65535.0f;
    };
    const float lo = level(0.01), hi = level(0.9995);
    float black = 0;
    for (float v : d->black) black += v / 4;

    // nothing real is far below black (noise only a little) or above white
    const float scales[4] = {4, 1, 16, 0.25f};
    float best = 0; int fits = 0;
    for (float s : scales) {
        if (d->white * s > 65535.0f || lo < black * s * 0.6f || hi > d->white * s * 1.01f) continue;
        fits++;
        if (best == 0 || s == hint) best = s;
    }
    if (sure) *sure = fits == 1;
    if (best == 0) best = 1;
    for (float &v : d->black) v *= best;
    d->white *= best;
    return best;
}

BCPipeline *bc_pipeline_create(const BCBurst *b, const BCDng *d, int ref) {
    auto *pl = new BCPipeline();
    KP &p = pl->base;
    p.w = b->width; p.h = b->height; p.pw = p.w / 2; p.ph = p.h / 2;
    p.refFrame = ref; p.nFrames = b->frameCount;
    std::copy(b->cfa, b->cfa + 4, p.cfa);
    float black = 0;
    for (int i = 0; i < 4; i++) { p.black[i] = d->black[i]; black += d->black[i] / 4; }
    p.invRange = 1.0f / std::max(d->white - black, 1.0f);

    const double refExposure = exposureOf(b->exposure[ref]);
    double light = 0;
    for (int i = 0; i < b->frameCount; i++) { p.ratio[i] = (float)(exposureOf(b->exposure[i]) / refExposure); light += p.ratio[i]; }
    pl->effectiveFrames = std::max(1.0, 0.7 * light);       // robust merging never reaches the ideal average
    pl->underexposure = (float)std::clamp(b->meteredDuration * b->meteredISO / refExposure, 1.0, 8.0);
    pl->night = b->night;
    std::copy(b->seen, b->seen + 5, pl->seen);
    pl->brightness = std::exp2(std::clamp(b->bias, -3.0f, 3.0f));

    const float gain = b->exposure[ref].iso / 100.0f;
    p.noiseS = d->hasNoise ? d->noiseS : 2.0e-4f * gain;
    p.noiseR = d->hasNoise ? d->noiseR : 2.0e-7f + 4.0e-7f * gain * gain;
    p.tau = 6.0f;
    p.spatial = b->night ? 7.0f : 1.5f;
    p.colorFloor = (float)(0.8 * std::sqrt(p.noiseR / pl->effectiveFrames));

    double n[3] = {d->neutral[0], d->neutral[1], d->neutral[2]};
    if (!(n[0] > 0.02 && n[1] > 0.02 && n[2] > 0.02)) { n[0] = 0.5; n[1] = 1; n[2] = 0.6; }
    const double top = std::max({n[0], n[1], n[2]});
    for (int i = 0; i < 4; i++) p.wb[i] = (float)(top / n[p.cfa[i]]);
    const M3 cm = colorMatrix(*d, n);
    for (int i = 0; i < 9; i++) p.ccm[i] = (float)cm.m[i];
    if (b->night) {
        // Keep part of the warmth of lamps and street lights; perfectly neutral white looks like daytime.
        const double lamp = std::clamp((n[0] / n[2] - 0.6) / 0.6, 0.0, 1.0), warm = 0.4 + 0.6 * lamp;
        for (int c = 0; c < 3; c++) { p.ccm[c] *= (float)(1 + 0.05 * warm); p.ccm[6 + c] *= (float)(1 - 0.13 * warm); }
    }

    p.gmW = d->gmW; p.gmH = d->gmH;
    pl->gainMap.assign(d->gainMap, d->gainMap + (size_t)std::max(d->gmW * d->gmH, 0) * 4);
    if (pl->gainMap.empty()) pl->gainMap.assign(4, 1.0f);

    const size_t area = (size_t)p.w * p.h, plane = (size_t)p.pw * p.ph;
    pl->need(B_RAW, area * 2 * p.nFrames);
    pl->need(B_GAINMAP, pl->gainMap.size() * 4);
    pl->need(B_MERGED, plane * 8);
    pl->need(B_FULL4A, area * 8); pl->need(B_FULL4B, area * 8); pl->need(B_FULL1, area * 2);
    pl->need(B_OUT, area * 4);

    // alignment pyramid: half resolution grey, then /2, /4, /4
    const int down[4] = {1, 2, 4, 4}, radius[4] = {1, 4, 4, 4}, tile[4] = {16, 16, 16, 8}, norm[4] = {1, 2, 2, 2};
    int lw[4], lh[4], tx[4], ty[4];
    for (int l = 0; l < 4; l++) {
        lw[l] = l ? std::max(1, lw[l - 1] / down[l]) : p.pw;
        lh[l] = l ? std::max(1, lh[l - 1] / down[l]) : p.ph;
        tx[l] = tilesFor(lw[l], tile[l] / 2); ty[l] = tilesFor(lh[l], tile[l] / 2);
        pl->need(B_REFPYR + l, (size_t)lw[l] * lh[l] * 2);
        pl->need(B_ALTPYR + l, (size_t)lw[l] * lh[l] * 2);
        pl->need(B_FLOWPYR + l, l ? (size_t)tx[l] * ty[l] * 8 : 16);
    }
    pl->need(B_FLOW, (size_t)tx[0] * ty[0] * 8 * p.nFrames);

    auto pyramid = [&](int frame, int id) {
        KP q = p; q.frame = frame;
        pl->add(0, "k_gray", q, p.pw, p.ph, {{B_RAW, 0}, {id, 0}});
        for (int l = 1; l < 4; l++) {
            q.sw = lw[l - 1]; q.sh = lh[l - 1]; q.dw = lw[l]; q.dh = lh[l]; q.ratioLevel = down[l];
            pl->add(0, "k_down", q, lw[l], lh[l], {{id + l - 1, 0}, {id + l, 0}});
        }
    };
    if (p.nFrames > 1) pyramid(ref, B_REFPYR);
    for (int f = 0; f < p.nFrames; f++) {
        if (f == ref) continue;
        pyramid(f, B_ALTPYR);
        for (int l = 3; l >= 0; l--) {
            KP q = p;
            q.sw = lw[l]; q.sh = lh[l]; q.tile = tile[l]; q.stride = tile[l] / 2; q.radius = radius[l]; q.norm = norm[l];
            q.tilesX = tx[l]; q.tilesY = ty[l];
            q.prevX = l < 3 ? tx[l + 1] : 0; q.prevY = l < 3 ? ty[l + 1] : 0;
            q.ratioLevel = l < 3 ? down[l + 1] : 1; q.prevStride = l < 3 ? tile[l + 1] / 2 : 1;
            q.clipLevel = 0.9f / std::max(1.0f, p.ratio[f]);
            q.flag = l == 0 ? f : 0;
            pl->add(0, "k_align", q, tx[l], ty[l],
                    {{B_REFPYR + l, 0}, {B_ALTPYR + l, 0}, {l < 3 ? B_FLOWPYR + l + 1 : B_FLOWPYR, 0}, {l == 0 ? B_FLOW : B_FLOWPYR + l, 0}});
        }
    }
    for (int k = 0; k < 4; k++) {
        KP q = p; q.tilesX = tx[0]; q.tilesY = ty[0]; q.parityX = k & 1; q.parityY = k >> 1;
        // the first pass must initialise every pixel, and its tiles only cover all of them if they tile the plane
        pl->add(0, "k_merge", q, (tx[0] + 1) / 2, (ty[0] + 1) / 2, {{B_RAW, 0}, {B_FLOW, 0}, {B_MERGED, 0}}, true);
    }

    pl->add(0, "k_shade", p, p.pw, p.ph, {{B_MERGED, 0}, {B_GAINMAP, 0}});
    pl->add(0, "k_green", p, p.w, p.h, {{B_MERGED, 0}, {B_FULL1, 0}});
    pl->add(0, "k_rgb", p, p.w, p.h, {{B_MERGED, 0}, {B_FULL1, 0}, {B_FULL4A, 0}});
    {
        KP q = p;
        q.chromaSigma = (float)(0.3 * std::sqrt(2.0 * p.noiseS / pl->effectiveFrames));
        q.eps = 0.01f + std::min(p.noiseR / std::max(p.noiseS, 1e-8f), 0.02f);     // read noise, in units of brightness
        int from = B_FULL4A, to = B_FULL4B;
        for (int step : b->night ? std::vector<int>{2, 4, 8, 14} : std::vector<int>{2, 5}) {
            q.step = step; pl->add(0, "k_chroma", q, p.w, p.h, {{from, 0}, {to, 0}});
            std::swap(from, to);
        }
    }
    pl->add(0, "k_color", p, p.w, p.h, {{B_FULL4A, 0}});
    {
        KP q = p; q.dw = p.w / 4; q.dh = p.h / 4;
        pl->need(B_LUMA, (size_t)q.dw * q.dh * 2); pl->need(B_HDR, (size_t)q.dw * q.dh * 8);
        pl->add(0, "k_luma4", q, q.dw, q.dh, {{B_FULL4A, 0}, {B_LUMA, 0}});
        // reserve stage 1 working memory now so the app allocates once
        int w = q.dw, h = q.dh;
        for (int l = 0; l < 8; l++) {
            pl->need(B_G + l, (size_t)w * h * 8); pl->need(B_W + l, (size_t)w * h * 8); pl->need(B_O + l, (size_t)w * h * 2);
            w = std::max(1, (w + 1) / 2); h = std::max(1, (h + 1) / 2);
        }
        pl->need(B_FITA, (size_t)q.dw * q.dh * 16); pl->need(B_FITB, (size_t)q.dw * q.dh * 16);
    }
    return pl;
}

static float halfToFloat(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float)m, -24) : (e == 31 ? 65504.0f : std::ldexp((float)(m + 1024), e - 25));
    return h & 0x8000 ? -v : v;
}

static float encoded(float x) { return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1 / 2.4f) - 0.055f; }

static float decoded(float x) { return x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f); }

// What the fusion and the tone curve will make of an area of linear brightness l (the GPU adds only local detail).
static float toned(float l, const KP &p) {
    float sum = 0, weight = 0;
    for (float e : p.expo) {
        const float v = encoded(std::min(l * e, 1.0f)), d = (v - p.fuseMid) / 0.2f, w = std::exp(-0.5f * d * d) + 1e-4f;
        sum += w * v; weight += w;
    }
    const float v = sum / weight;
    return v - p.contrast * std::sin(6.2831853f * v);
}

void bc_auto_tone(BCPipeline *pl, const uint16_t *lum) {
    pl->stage[1].clear();
    KP p = pl->base;
    const int qw = p.w / 4, qh = p.h / 4;
    const size_t total = (size_t)qw * qh, stepBy = std::max<size_t>(1, total / 60000);
    std::vector<float> v;
    for (size_t i = 0; i < total; i += stepBy) v.push_back(std::max(halfToFloat(lum[i]), 2e-5f));
    std::sort(v.begin(), v.end());
    auto pct = [&](double q) { return v[(size_t)(q * (double)(v.size() - 1))]; };
    double logSum = 0; size_t cnt = 0;
    for (size_t i = v.size() / 20; i < v.size() * 95 / 100; i++, cnt++) logSum += std::log(v[i]);
    const float key = (float)std::exp(logSum / (double)std::max<size_t>(cnt, 1));

    // u restores what the light meter asked for; the scene itself then decides how far to lift the shadows
    const float u = pl->underexposure;
    // exposure compensation moves the brightness goal, otherwise the automatic tone would cancel it
    const float goal = pl->brightness;
    float lng = std::clamp((pl->night ? 0.17f : 0.33f) * goal / key, u * 0.8f, u * (pl->night ? 3.0f : 6.0f));
    float sht = std::clamp(std::clamp(0.85f * goal, 0.2f, 1.3f) / pct(0.995), 0.7f, std::min(u, lng));
    lng = std::min(lng, sht * 12.0f);
    auto expose = [&](float high) {
        lng = high; sht = std::min(sht, lng);
        p.expo[0] = sht; p.expo[1] = std::sqrt(sht * lng); p.expo[2] = lng;
    };
    p.fuseMid = 0.56f;
    p.contrast = pl->night ? 0.045f : 0.055f;
    expose(lng);
    if (pl->seen[2] > 0.02f) {
        // The photo should look like the viewfinder did, a little brighter: same overall brightness first, then the same contrast.
        // At night the middle is lifted most and the darkest parts stay dark, so it still looks like night.
        const float at[5] = BC_SEEN_AT, day[5] = {1.1f, 1.2f, 1.25f, 1.2f, 1.15f}, dark[5] = {1.0f, 1.4f, 1.8f, 1.8f, 1.6f};
        const float cap[5] = {0.14f, 0.22f, 0.33f, 0.45f, 0.58f};      // a little above typical Pixel night photos
        float goals[5], want = 0;
        for (int i = 0; i < 5; i++) {
            goals[i] = encoded(std::min(decoded(pl->seen[i]) * (pl->night ? dark : day)[i], 1.0f));
            if (pl->night) goals[i] = std::max(pl->seen[i], std::min(goals[i], cap[i]));
            want += goals[i] / 5;
        }
        auto mean = [&] { float m = 0; for (float q : at) m += toned(pct(q), p) / 5; return m; };
        const float keep = sht;
        float lo = u * 0.4f, hi = u * (pl->night ? 6.0f : 8.0f);
        for (int i = 0; i < 18; i++) {
            const float mid = std::sqrt(lo * hi);
            sht = keep; expose(mid);
            (mean() < want ? lo : hi) = mid;
        }
        const float spread = goals[4] - goals[0];
        float cl = pl->night ? 0.0f : 0.03f, ch = 0.085f;
        for (int i = 0; i < 10; i++) {
            p.contrast = (cl + ch) / 2;
            (toned(pct(at[4]), p) - toned(pct(at[0]), p) < spread ? cl : ch) = p.contrast;
        }
    }
    p.blackPoint = std::clamp(pct(0.002) * lng * 0.7f, 1e-4f, pl->night ? 0.008f : 0.012f);
    p.vibrance = 0.22f;

    const double x = 0.18 / lng, sigma = std::sqrt((p.noiseS * x + p.noiseR) / pl->effectiveFrames) * lng * 1.2;
    // enough to undo the blur of the lens and the demosaic where the burst is clean, less as noise grows
    const float clean = (float)(1.0 / (1.0 + std::pow(sigma / 0.012, 2)));
    p.sharp[0] = 1.1f + 2.2f * clean; p.sharp[1] = 0.8f + 0.6f * clean; p.sharp[2] = 0.35f + 0.2f * clean;
    p.sharpCap = 0.12f + 0.04f * clean;
    p.core[0] = (float)std::clamp((pl->night ? 2.0 : 1.2) * sigma, 0.002, 0.05); p.core[1] = p.core[0] * 0.5f; p.core[2] = p.core[0] * 0.25f;

    auto add = [&](const char *k, const KP &q, int gx, int gy, std::vector<BCBinding> b) { pl->add(1, k, q, gx, gy, std::move(b)); };
    int w[8], h[8], levels = 1;
    w[0] = qw; h[0] = qh;
    while (levels < 8 && std::min(w[levels - 1], h[levels - 1]) > 12) {
        w[levels] = (w[levels - 1] + 1) / 2; h[levels] = (h[levels - 1] + 1) / 2; levels++;
    }
    KP q = p; q.dw = qw; q.dh = qh;
    add("k_expose", q, qw, qh, {{B_LUMA, 0}, {B_G, 0}, {B_W, 0}});
    for (int l = 1; l < levels; l++) {
        q.sw = w[l - 1]; q.sh = h[l - 1]; q.dw = w[l]; q.dh = h[l];
        add("k_down4", q, w[l], h[l], {{B_G + l - 1, 0}, {B_G + l, 0}});
        add("k_down4", q, w[l], h[l], {{B_W + l - 1, 0}, {B_W + l, 0}});
    }
    for (int l = levels - 1; l >= 0; l--) {
        const bool coarsest = l == levels - 1;
        const int c = coarsest ? l : l + 1;
        q.clarity = l < 3 ? 0.6f : (l == 3 ? 0.3f : 0.0f);
        q.flag = coarsest; q.sw = w[c]; q.sh = h[c]; q.dw = w[l]; q.dh = h[l];
        // at the coarsest level slots 2 and 3 are unread; bind a distinct small buffer
        add("k_fuse", q, w[l], h[l], {{B_G + l, 0}, {B_W + l, 0}, {B_G + c, 0}, {coarsest ? B_LUMA : B_O + c, 0}, {B_O + l, 0}});
    }
    q = p; q.dw = qw; q.dh = qh; q.radius = std::max(2, qw / 120); q.eps = 0.03f;
    add("k_gainStats", q, qw, qh, {{B_LUMA, 0}, {B_O, 0}, {B_FITA, 0}});
    auto box = [&] {
        q.dirX = 1; q.dirY = 0; add("k_box", q, qw, qh, {{B_FITA, 0}, {B_FITB, 0}});
        q.dirX = 0; q.dirY = 1; add("k_box", q, qw, qh, {{B_FITB, 0}, {B_FITA, 0}});
    };
    box();
    add("k_gainFit", q, qw, qh, {{B_FITA, 0}});
    box();
    q = p; q.sw = qw; q.sh = qh;
    add("k_tone", q, p.w, p.h, {{B_FULL4A, 0}, {B_FITA, 0}, {B_FULL1, 0}});

    const size_t slice = (size_t)p.w * p.h * 2;     // FULL4B holds the four single-channel detail layers
    BCBinding src = {B_FULL1, 0};
    for (int l = 0; l < 3; l++) {
        q = p; q.step = 1 << l;
        const BCBinding dst = {B_FULL4B, slice * (size_t)(l + 1)};
        q.dirX = 1; q.dirY = 0; add("k_atrous", q, p.w, p.h, {src, {B_FULL4B, 0}});
        q.dirX = 0; q.dirY = 1; add("k_atrous", q, p.w, p.h, {{B_FULL4B, 0}, dst});
        src = dst;
    }
    add("k_finish", p, p.w, p.h, {{B_FULL4A, 0}, {B_FULL4B, slice}, {B_FULL4B, slice * 2}, {B_FULL4B, slice * 3}, {B_OUT, 0}});
    q = p; q.dw = qw; q.dh = qh;
    add("k_hdr", q, qw, qh, {{B_LUMA, 0}, {B_OUT, 0}, {B_HDR, 0}});
}

// ---------------------------------------------------------------- accessors

void bc_pipeline_destroy(BCPipeline *p) { delete p; }
int bc_buffer_count(const BCPipeline *) { return B_COUNT; }
size_t bc_buffer_size(const BCPipeline *p, int id) { return p->size[id]; }
int bc_raw_buffer(void) { return B_RAW; }
int bc_gainmap_buffer(void) { return B_GAINMAP; }
int bc_luma_buffer(void) { return B_LUMA; }
int bc_output_buffer(void) { return B_OUT; }
int bc_hdr_buffer(void) { return B_HDR; }
float bc_hdr_headroom(const BCPipeline *p, const uint16_t *gains) {
    float top = 1;
    const size_t n = (size_t)(p->base.w / 4) * (size_t)(p->base.h / 4);
    for (size_t i = 0; i < n; i++) top = std::max(top, halfToFloat(gains[i * 4]));
    return top;
}
const float *bc_gainmap_data(const BCPipeline *p) { return p->gainMap.data(); }
int bc_pass_count(const BCPipeline *p, int s) { return (int)p->stage[s].size(); }
const char *bc_pass_kernel(const BCPipeline *p, int s, int i) { return p->stage[s][i].kernel; }
int bc_pass_binding_count(const BCPipeline *p, int s, int i) { return (int)p->stage[s][i].bind.size(); }
BCBinding bc_pass_binding(const BCPipeline *p, int s, int i, int k) { return p->stage[s][i].bind[k]; }
const void *bc_pass_params(const BCPipeline *p, int s, int i) { return &p->stage[s][i].p; }
size_t bc_params_size(void) { return sizeof(KP); }
void bc_pass_grid(const BCPipeline *p, int s, int i, int *x, int *y) { *x = p->stage[s][i].gx; *y = p->stage[s][i].gy; }
bool bc_pass_is_tiled(const BCPipeline *p, int s, int i) { return p->stage[s][i].tiled; }
