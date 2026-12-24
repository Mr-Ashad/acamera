// Minimal bounds-checked TIFF/DNG tag reader: just the calibration data the pipeline needs.
#include "BurstCore.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {
struct Reader {
    const uint8_t *d; size_t n; bool le;
    bool ok(size_t o, size_t c) const { return o <= n && c <= n - o; }
    uint32_t u16(size_t o) const { if (!ok(o, 2)) return 0; return le ? d[o] | d[o + 1] << 8 : d[o] << 8 | d[o + 1]; }
    uint32_t u32(size_t o) const {
        if (!ok(o, 4)) return 0;
        return le ? (uint32_t)d[o] | (uint32_t)d[o + 1] << 8 | (uint32_t)d[o + 2] << 16 | (uint32_t)d[o + 3] << 24
                  : (uint32_t)d[o] << 24 | (uint32_t)d[o + 1] << 16 | (uint32_t)d[o + 2] << 8 | d[o + 3];
    }
    double f64(size_t o) const {
        uint64_t v = le ? (uint64_t)u32(o + 4) << 32 | u32(o) : (uint64_t)u32(o) << 32 | u32(o + 4);
        double r; memcpy(&r, &v, 8); return r;
    }
    float f32(size_t o) const { uint32_t v = u32(o); float r; memcpy(&r, &v, 4); return r; }
};
const int kSize[14] = {0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4};

struct Tag { uint32_t type, count; size_t at; };

double value(const Reader &r, const Tag &t, uint32_t i) {
    const size_t o = t.at + (size_t)i * kSize[t.type];
    switch (t.type) {
        case 1: case 7: return r.ok(o, 1) ? r.d[o] : 0;
        case 3: return r.u16(o);
        case 4: case 13: return r.u32(o);
        case 5: { double b = r.u32(o + 4); return b != 0 ? r.u32(o) / b : 0; }
        case 8: return (int16_t)r.u16(o);
        case 9: return (int32_t)r.u32(o);
        case 10: { double b = (int32_t)r.u32(o + 4); return b != 0 ? (int32_t)r.u32(o) / b : 0; }
        case 11: return r.f32(o);
        case 12: return r.f64(o);
        default: return 0;
    }
}

// iPhones describe lens shading as a formula (FixVignetteRadial), other phones as a map (GainMap). A file may have both.
struct Vignette { bool found = false; double k[5]{}, cx = 0.5, cy = 0.5; float w = 4, h = 3; };

void shading(const Reader &file, const Tag &t, BCDng *out, Vignette &vig) {
    if (!file.ok(t.at, t.count)) return;
    const Reader r{file.d + t.at, t.count, false};      // opcode lists are always big-endian
    const uint32_t ops = r.u32(0);
    size_t o = 4;
    std::vector<float> map; int mw = 0, mh = 0, seen = 0;
    for (uint32_t k = 0; k < ops && r.ok(o, 16); k++) {
        const uint32_t id = r.u32(o), len = r.u32(o + 12);
        const size_t b = o + 16;
        if (!r.ok(b, len)) return;
        if (id == 3 && len >= 56) {
            for (int i = 0; i < 5; i++) vig.k[i] = r.f64(b + (size_t)i * 8);
            vig.cx = r.f64(b + 40); vig.cy = r.f64(b + 48);
            vig.found = vig.cx > 0 && vig.cx < 1 && vig.cy > 0 && vig.cy < 1;
        }
        if (id == 9 && len >= 76) {
            const uint32_t top = r.u32(b), left = r.u32(b + 4), rp = r.u32(b + 24), cp = r.u32(b + 28);
            const uint32_t v = r.u32(b + 32), h = r.u32(b + 36), planes = r.u32(b + 72);
            if (v >= 2 && h >= 2 && v <= 64 && h <= 64 && planes == 1 && len >= 76 + (size_t)v * h * 4) {
                if (map.empty()) { mw = (int)h; mh = (int)v; map.assign((size_t)mw * mh * 4, 1.0f); }
                if ((int)h == mw && (int)v == mh)
                    for (int c = 0; c < 4; c++) {
                        const bool match = (rp < 2 || (top & 1) == (uint32_t)(c >> 1)) && (cp < 2 || (left & 1) == (uint32_t)(c & 1));
                        if (!match) continue;
                        seen |= 1 << c;
                        for (size_t i = 0; i < (size_t)mw * mh; i++) {
                            const float g = r.f32(b + 76 + i * 4);
                            map[i * 4 + c] = g > 0.1f && g < 20.0f ? g : 1.0f;
                        }
                    }
            }
        }
        o = b + len;
    }
    if (seen == 15) { out->gmW = mw; out->gmH = mh; memcpy(out->gainMap, map.data(), map.size() * 4); }
}

void applyVignette(const Vignette &v, BCDng *out) {
    if (!v.found) return;
    if (out->gmW < 2 || out->gmH < 2) {
        out->gmW = 33; out->gmH = 25;
        std::fill(out->gainMap, out->gainMap + 33 * 25 * 4, 1.0f);
    }
    // the distance is 1 at the corner farthest from the centre
    const double farX = std::max(v.cx, 1 - v.cx) * v.w, farY = std::max(v.cy, 1 - v.cy) * v.h, far2 = farX * farX + farY * farY;
    for (int y = 0; y < out->gmH; y++) for (int x = 0; x < out->gmW; x++) {
        const double dx = ((double)x / (out->gmW - 1) - v.cx) * v.w, dy = ((double)y / (out->gmH - 1) - v.cy) * v.h;
        const double r2 = (dx * dx + dy * dy) / far2;
        const double g = 1 + r2 * (v.k[0] + r2 * (v.k[1] + r2 * (v.k[2] + r2 * (v.k[3] + r2 * v.k[4]))));
        if (!std::isfinite(g)) continue;
        for (int c = 0; c < 4; c++) out->gainMap[(y * out->gmW + x) * 4 + c] *= (float)std::clamp(g, 0.5, 8.0);
    }
}

struct Found { Vignette vig; float w = 0, h = 0; bool black = false, white = false, neutral = false, cm1 = false, cm2 = false, fm1 = false, fm2 = false; };

void readIFD(const Reader &r, size_t at, int depth, BCDng *out, Found &f) {
    if (depth > 4 || !r.ok(at, 2)) return;
    const uint32_t n = r.u16(at);
    int repR = 1, repC = 1; Tag black{}; bool hasBlack = false;
    for (uint32_t i = 0; i < n; i++) {
        const size_t e = at + 2 + (size_t)i * 12;
        if (!r.ok(e, 12)) return;
        const uint32_t id = r.u16(e);
        Tag t{r.u16(e + 2), r.u32(e + 4), e + 8};
        if (t.type == 0 || t.type > 13) continue;
        const uint64_t bytes = (uint64_t)t.count * kSize[t.type];
        if (bytes > 4) t.at = r.u32(e + 8);
        if (bytes > r.n || !r.ok(t.at, (size_t)bytes)) continue;
        auto matrix = [&](float *m, bool &flag) { if (t.count >= 9) { for (int k = 0; k < 9; k++) m[k] = (float)value(r, t, k); flag = true; } };
        switch (id) {
            case 256: f.w = (float)value(r, t, 0); break;
            case 257: f.h = (float)value(r, t, 0); break;
            case 330: for (uint32_t k = 0; k < t.count && k < 8; k++) readIFD(r, (size_t)value(r, t, k), depth + 1, out, f); break;
            case 50713: if (t.count >= 2) { repR = (int)value(r, t, 0); repC = (int)value(r, t, 1); } break;
            case 50714: black = t; hasBlack = t.count > 0; break;
            case 50717: if (t.count) { out->white = (float)value(r, t, 0); f.white = true; } break;
            case 50721: matrix(out->cm1, f.cm1); break;
            case 50722: matrix(out->cm2, f.cm2); break;
            case 50964: matrix(out->fm1, f.fm1); break;
            case 50965: matrix(out->fm2, f.fm2); break;
            case 50728: if (t.count >= 3) { for (int k = 0; k < 3; k++) out->neutral[k] = (float)value(r, t, k); f.neutral = true; } break;
            case 50778: out->illum1 = (int)value(r, t, 0); break;
            case 50779: out->illum2 = (int)value(r, t, 0); break;
            case 51041:
                if (t.count >= 2) {
                    const uint32_t planes = t.count >= 6 ? 3 : 1;
                    const double wt[3] = {1.0, 2.0, 1.0};
                    double ns = 0, nr = 0, ws = 0;
                    for (uint32_t c = 0; c < planes; c++) {
                        const double sc = value(r, t, c * 2), rc = value(r, t, c * 2 + 1);
                        if (sc > 0 && rc >= 0) {
                            const double w = planes == 3 ? wt[c] : 1.0;
                            ns += w * sc; nr += w * rc; ws += w;
                        }
                    }
                    if (ws > 0) {
                        out->noiseS = (float)(ns / ws); out->noiseR = (float)(nr / ws);
                        out->hasNoise = true;
                    }
                }
                break;
            case 51008: case 51009: case 51022:
                shading(r, t, out, f.vig);
                if (f.w > 0 && f.h > 0) { f.vig.w = f.w; f.vig.h = f.h; }
                break;
            default: break;
        }
    }
    if (hasBlack) {
        for (int c = 0; c < 4; c++) {
            const uint32_t k = (uint32_t)(((c >> 1) % (repR > 0 ? repR : 1)) * repC + (c & 1) % (repC > 0 ? repC : 1));
            out->black[c] = (float)value(r, black, k < black.count ? k : 0);
        }
        f.black = true;
    }
}
}

bool bc_parse_dng(const uint8_t *data, size_t size, BCDng *out) {
    memset(out, 0, sizeof *out);
    if (size < 8 || !((data[0] == 'I' && data[1] == 'I') || (data[0] == 'M' && data[1] == 'M'))) return false;
    const Reader r{data, size, data[0] == 'I'};
    if (r.u16(2) != 42) return false;
    Found f;
    readIFD(r, r.u32(4), 0, out, f);
    applyVignette(f.vig, out);
    out->hasColor = f.cm1;
    if (f.cm1 && !f.cm2) { memcpy(out->cm2, out->cm1, sizeof out->cm1); out->illum2 = out->illum1; }
    out->hasForward = f.fm1;
    if (f.fm1 && !f.fm2) memcpy(out->fm2, out->fm1, sizeof out->fm1);
    return f.black && f.white && f.neutral && out->white > out->black[0];
}
