// Burst pipeline kernels. Algorithm: Hasinoff et al. 2016 (HDR+) and Monod et al. 2021 (IPOL 336).
// Every kernel uses plain buffers; KP is always bound at slot 8.
#include <metal_stdlib>
#include "../Core/KernelTypes.h"
using namespace metal;

static inline int clampi(int v, int hi) { return clamp(v, 0, hi - 1); }
static inline int mirrori(int v, int hi) { v = v < 0 ? -v - 1 : v; v = v >= hi ? 2 * hi - 1 - v : v; return clamp(v, 0, hi - 1); }
static inline float luma3(float3 c) { return dot(c, float3(0.2290f, 0.6917f, 0.0793f)); }  // Display P3
static inline float encodeGamma(float x) { return x <= 0.0031308f ? 12.92f * x : 1.055f * pow(x, 1.0f / 2.4f) - 0.055f; }
static inline float decodeGamma(float x) { return x <= 0.04045f ? x / 12.92f : pow((x + 0.055f) / 1.055f, 2.4f); }

// One Bayer cell of one frame, black-subtracted and brought to the reference exposure.
static inline float4 rawCell(device const ushort* raw, constant KP& p, int frame, int x, int y) {
    int base = frame * p.w * p.h + (2 * y) * p.w + 2 * x;
    float4 v = float4(float(raw[base]), float(raw[base + 1]), float(raw[base + p.w]), float(raw[base + p.w + 1]));
    v = (v - float4(p.black[0], p.black[1], p.black[2], p.black[3])) * p.invRange;
    return v / p.ratio[frame];
}

// Stuck pixels: far brighter (or darker) than all eight neighbours of their colour, while the pixels touching them are not.
// A real point of light always spills onto those, so stars and small lamps stay.
kernel void k_stuck(device ushort* raw [[buffer(0)]], constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    if (x < 2 || y < 2 || x >= p.w - 2 || y >= p.h - 2) return;
    int i = p.frame * p.w * p.h + y * p.w + x, w = p.w;
    float v = float(raw[i]), hi = 0.0f, lo = 65535.0f;
    for (int dy = -2; dy <= 2; dy += 2)
        for (int dx = -2; dx <= 2; dx += 2)
            if (dx != 0 || dy != 0) { float q = float(raw[i + dy * w + dx]); hi = max(hi, q); lo = min(lo, q); }
    if (v <= hi && v >= lo) return;
    float black = p.black[(y & 1) * 2 + (x & 1)], level = max((hi - black) * p.invRange, 0.0f);
    float t = (4.0f * sqrt(p.noiseS * level + p.noiseR) + 0.08f * level) / p.invRange;
    float over = v > hi ? v - hi : v - lo;
    if (abs(over) < t) return;
    float touch = (float(raw[i - 1]) + float(raw[i + 1]) + float(raw[i - w]) + float(raw[i + w])) / 4.0f;
    float away = (float(raw[i - 2 * w - 1]) + float(raw[i - 2 * w + 1]) + float(raw[i + 2 * w - 1]) + float(raw[i + 2 * w + 1])
                + float(raw[i - w - 2]) + float(raw[i - w + 2]) + float(raw[i + w - 2]) + float(raw[i + w + 2])) / 8.0f;
    if ((touch - away) / over < 0.1f) raw[i] = ushort(v > hi ? hi : lo);
}

// ---------------------------------------------------------------- alignment

kernel void k_gray(device const ushort* raw [[buffer(0)]], device half* out [[buffer(1)]],
                   constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    float4 v = rawCell(raw, p, p.frame, int(gid.x), int(gid.y));
    out[int(gid.y) * p.pw + int(gid.x)] = half(dot(v, float4(0.25f, 0.25f, 0.25f, 0.25f)));
}

kernel void k_down(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
                   constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int r = p.ratioLevel, x0 = int(gid.x) * r, y0 = int(gid.y) * r, pad = r / 2;
    float s = 0.0f, n = 0.0f;
    for (int y = -pad; y < r + pad; y++)
        for (int x = -pad; x < r + pad; x++) {
            float wx = float(min(x + pad + 1, r + pad - x)), wy = float(min(y + pad + 1, r + pad - y));
            s += wx * wy * float(src[clampi(y0 + y, p.sh) * p.sw + clampi(x0 + x, p.sw)]);
            n += wx * wy;
        }
    dst[int(gid.y) * p.dw + int(gid.x)] = half(s / n);
}

static inline float tileCost(device const half* ref, device const half* alt, constant KP& p, int ox, int oy, int dx, int dy, int norm) {
    float s = 0.0f;
    for (int y = 0; y < p.tile; y++) {
        int ry = mirrori(oy + y, p.sh) * p.sw, ay = mirrori(oy + y + dy, p.sh) * p.sw;
        for (int x = 0; x < p.tile; x++) {
            float a = min(float(ref[ry + mirrori(ox + x, p.sw)]), p.clipLevel);
            float b = min(float(alt[ay + mirrori(ox + x + dx, p.sw)]), p.clipLevel);
            float d = a - b;
            s += norm == 1 ? abs(d) : d * d;
        }
    }
    return s;
}

// flow buffers: int2 per tile. The finest level writes at offset frame * tilesX * tilesY.
kernel void k_align(device const half* ref [[buffer(0)]], device const half* alt [[buffer(1)]],
                    device const int2* prev [[buffer(2)]], device int2* flow [[buffer(3)]],
                    constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int tx = int(gid.x), ty = int(gid.y);
    int ox = tx * p.stride - p.stride, oy = ty * p.stride - p.stride;
    int2 guess = int2(0, 0);
    if (p.prevX > 0) {
        float cx = float(tx * p.stride) / float(p.ratioLevel * p.prevStride);
        float cy = float(ty * p.stride) / float(p.ratioLevel * p.prevStride);
        int ix = int(floor(cx)), iy = int(floor(cy));
        float best = 1e30f;
        for (int k = 0; k < 4; k++) {   // vectors of the surrounding coarse tiles
            int qx = clampi(ix + (k & 1), p.prevX), qy = clampi(iy + (k >> 1), p.prevY);
            int2 c = prev[qy * p.prevX + qx] * p.ratioLevel;
            float cost = tileCost(ref, alt, p, ox, oy, c.x, c.y, 1);
            if (cost < best) { best = cost; guess = c; }
        }
    }
    float best = 1e30f;
    int2 bestV = guess;
    for (int dy = -p.radius; dy <= p.radius; dy++)
        for (int dx = -p.radius; dx <= p.radius; dx++) {
            float cost = tileCost(ref, alt, p, ox, oy, guess.x + dx, guess.y + dy, p.norm);
            cost *= 1.0f + 0.002f * float(abs(dx) + abs(dy));   // flat areas keep the inherited vector
            if (cost < best) { best = cost; bestV = guess + int2(dx, dy); }
        }
    flow[p.flag * p.tilesX * p.tilesY + ty * p.tilesX + tx] = bestV;
}

// Finest alignment level: integer search followed by 1D parabolic sub-pixel refinement (Bayer-quad units).
kernel void k_alignSub(device const half* ref [[buffer(0)]], device const half* alt [[buffer(1)]],
                       device const int2* prev [[buffer(2)]], device float2* flow [[buffer(3)]],
                       constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int tx = int(gid.x), ty = int(gid.y);
    int ox = tx * p.stride - p.stride, oy = ty * p.stride - p.stride;
    int2 guess = int2(0, 0);
    if (p.prevX > 0) {
        float cx = float(tx * p.stride) / float(p.ratioLevel * p.prevStride);
        float cy = float(ty * p.stride) / float(p.ratioLevel * p.prevStride);
        int ix = int(floor(cx)), iy = int(floor(cy));
        float best = 1e30f;
        for (int k = 0; k < 4; k++) {
            int qx = clampi(ix + (k & 1), p.prevX), qy = clampi(iy + (k >> 1), p.prevY);
            int2 c = prev[qy * p.prevX + qx] * p.ratioLevel;
            float cost = tileCost(ref, alt, p, ox, oy, c.x, c.y, 1);
            if (cost < best) { best = cost; guess = c; }
        }
    }
    float best = 1e30f;
    int2 bestV = guess;
    for (int dy = -p.radius; dy <= p.radius; dy++)
        for (int dx = -p.radius; dx <= p.radius; dx++) {
            float cost = tileCost(ref, alt, p, ox, oy, guess.x + dx, guess.y + dy, p.norm);
            cost *= 1.0f + 0.002f * float(abs(dx) + abs(dy));
            if (cost < best) { best = cost; bestV = guess + int2(dx, dy); }
        }
    float c0 = tileCost(ref, alt, p, ox, oy, bestV.x, bestV.y, 2);
    float cL = tileCost(ref, alt, p, ox, oy, bestV.x - 1, bestV.y, 2);
    float cR = tileCost(ref, alt, p, ox, oy, bestV.x + 1, bestV.y, 2);
    float cU = tileCost(ref, alt, p, ox, oy, bestV.x, bestV.y - 1, 2);
    float cD = tileCost(ref, alt, p, ox, oy, bestV.x, bestV.y + 1, 2);
    float dx2 = cL - 2.0f * c0 + cR, dy2 = cU - 2.0f * c0 + cD;
    float minCurv = max(1e-7f, 0.002f * c0);
    float sx = dx2 > minCurv ? clamp(0.5f * (cL - cR) / dx2, -0.5f, 0.5f) : 0.0f;
    float sy = dy2 > minCurv ? clamp(0.5f * (cU - cD) / dy2, -0.5f, 0.5f) : 0.0f;
    flow[p.flag * p.tilesX * p.tilesY + ty * p.tilesX + tx] = float2(float(bestV.x) + sx, float(bestV.y) + sy);
}

// ---------------------------------------------------------------- merge

static inline void dft4(thread float4* re, thread float4* im, int a, int b, int c, int d, float sgn) {
    float4 r0 = re[a] + re[c], i0 = im[a] + im[c], r1 = re[a] - re[c], i1 = im[a] - im[c];
    float4 r2 = re[b] + re[d], i2 = im[b] + im[d], r3 = re[b] - re[d], i3 = im[b] - im[d];
    re[a] = r0 + r2; im[a] = i0 + i2;
    re[c] = r0 - r2; im[c] = i0 - i2;
    re[b] = r1 - sgn * i3; im[b] = i1 + sgn * r3;
    re[d] = r1 + sgn * i3; im[d] = i1 - sgn * r3;
}

// 16-point complex FFT of four Bayer planes at once. sgn = -1 forward, +1 inverse (unscaled).
static inline void fft16(thread float4* re, thread float4* im, float sgn) {
    for (int i = 0; i < 4; i++) dft4(re, im, i, i + 4, i + 8, i + 12, sgn);
    for (int k = 1; k < 4; k++)
        for (int i = 1; i < 4; i++) {
            float a = sgn * 2.0f * 3.14159265f * float(i * k) / 16.0f, c = cos(a), s = sin(a);
            int j = k * 4 + i;
            float4 r = re[j] * c - im[j] * s;
            im[j] = re[j] * s + im[j] * c;
            re[j] = r;
        }
    for (int k = 0; k < 4; k++) dft4(re, im, k * 4, k * 4 + 1, k * 4 + 2, k * 4 + 3, sgn);
    for (int k = 0; k < 4; k++)
        for (int m = k + 1; m < 4; m++) {
            float4 t = re[k * 4 + m]; re[k * 4 + m] = re[m * 4 + k]; re[m * 4 + k] = t;
            t = im[k * 4 + m]; im[k * 4 + m] = im[m * 4 + k]; im[m * 4 + k] = t;
        }
}

// One threadgroup per 16x16 tile (per plane), one thread per row then per column.
// Dispatched four times (tile parity), so tiles written concurrently never overlap.
kernel void k_merge(device const ushort* raw [[buffer(0)]], device const float2* flow [[buffer(1)]],
                    device half4* out [[buffer(2)]], constant KP& p [[buffer(8)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint2 lid2 [[thread_position_in_threadgroup]]) {
    threadgroup float4 tRe[256];
    threadgroup float4 tIm[256];
    threadgroup float4 tRef[256];
    threadgroup float4 lineSum[16];
    threadgroup float lineClip[16];
    int lid = int(lid2.x);
    int tx = int(tg.x) * 2 + p.parityX, ty = int(tg.y) * 2 + p.parityY;
    if (tx >= p.tilesX || ty >= p.tilesY) return;
    int ox = tx * 8 - 8, oy = ty * 8 - 8;
    const float n2 = 256.0f;
    float4 re[16], im[16], r0[16], i0[16], ar[16], ai[16];

    // reference tile
    float4 sq = float4(0.0f);
    for (int x = 0; x < 16; x++) {
        re[x] = rawCell(raw, p, p.refFrame, mirrori(ox + x, p.pw), mirrori(oy + lid, p.ph));
        tRef[lid * 16 + x] = re[x];
        im[x] = float4(0.0f);
        sq += re[x] * re[x];
    }
    lineSum[lid] = sq;
    fft16(re, im, -1.0f);
    for (int x = 0; x < 16; x++) { tRe[lid * 16 + x] = re[x]; tIm[lid * 16 + x] = im[x]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = float4(0.0f);
    for (int k = 0; k < 16; k++) { total += lineSum[k]; r0[k] = tRe[k * 16 + lid]; i0[k] = tIm[k * 16 + lid]; }
    float4 rho = sqrt(total / n2);
    fft16(r0, i0, -1.0f);
    for (int k = 0; k < 16; k++) { ar[k] = r0[k]; ai[k] = i0[k]; }
    float4 var0 = p.noiseS * rho + p.noiseR;
    float weightSum = 1.0f;
    float4 varSum = var0;      // variance of the weighted sum
    int ux = lid <= 8 ? lid : lid - 16;

    for (int z = 0; z < p.nFrames; z++) {
        if (z == p.refFrame) continue;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 vf = flow[z * p.tilesX * p.tilesY + ty * p.tilesX + tx];
        int vx = int(floor(vf.x + 0.5f)), vy = int(floor(vf.y + 0.5f));
        float fxSub = vf.x - float(vx), fySub = vf.y - float(vy);
        float e = p.ratio[z];
        float clipRow = 0.0f;
        for (int x = 0; x < 16; x++) {
            float4 a = rawCell(raw, p, z, mirrori(ox + x + vx, p.pw), mirrori(oy + lid + vy, p.ph));
            if (e > 1.05f) {
                float4 rawZ = a * e;
                float cx = smoothstep(0.80f, 0.95f, rawZ.x), cy = smoothstep(0.80f, 0.95f, rawZ.y);
                float cz = smoothstep(0.80f, 0.95f, rawZ.z), cw = smoothstep(0.80f, 0.95f, rawZ.w);
                if (cx + cy + cz + cw > 0.0f) {
                    // Sample tRef in alt's fractional coordinate frame so the subsequent Fourier phase shift aligns it back to ref.
                    float rx = clamp(float(x) - fxSub, 0.0f, 15.0f), ry = clamp(float(lid) - fySub, 0.0f, 15.0f);
                    int rx0 = min(int(rx), 15), ry0 = min(int(ry), 15);
                    int rx1 = min(rx0 + 1, 15), ry1 = min(ry0 + 1, 15);
                    float txr = rx - float(rx0), tyr = ry - float(ry0);
                    float4 refP = mix(mix(tRef[ry0 * 16 + rx0], tRef[ry0 * 16 + rx1], txr),
                                      mix(tRef[ry1 * 16 + rx0], tRef[ry1 * 16 + rx1], txr), tyr);
                    a = float4(mix(a.x, refP.x, cx), mix(a.y, refP.y, cy), mix(a.z, refP.z, cz), mix(a.w, refP.w, cw));
                    clipRow += 0.25f * (cx + cy + cz + cw);
                }
            }
            re[x] = a;
            im[x] = float4(0.0f);
        }
        lineClip[lid] = clipRow;
        fft16(re, im, -1.0f);
        for (int x = 0; x < 16; x++) { tRe[lid * 16 + x] = re[x]; tIm[lid * 16 + x] = im[x]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float clipSum = 0.0f;
        for (int k = 0; k < 16; k++) { clipSum += lineClip[k]; re[k] = tRe[k * 16 + lid]; im[k] = tIm[k * 16 + lid]; }
        fft16(re, im, -1.0f);

        // Separable conjugate-symmetric Fourier phase shift to align sub-pixel residual to reference.
        float phiX = 2.0f * 3.14159265f * float(ux) * fxSub / 16.0f;
        float hxr = cos(phiX), hxi = ux == 8 ? 0.0f : sin(phiX);
        for (int k = 0; k < 16; k++) {
            int uy = k <= 8 ? k : k - 16;
            float phiY = 2.0f * 3.14159265f * float(uy) * fySub / 16.0f;
            float hyr = cos(phiY), hyi = uy == 8 ? 0.0f : sin(phiY);
            float cr = hxr * hyr - hxi * hyi;
            float ci = hxr * hyi + hxi * hyr;
            float4 rr = re[k] * cr - im[k] * ci;
            float4 ii = re[k] * ci + im[k] * cr;
            re[k] = rr; im[k] = ii;
        }

        float clipFrac = clamp(clipSum / n2, 0.0f, 1.0f);
        float4 varZ = p.noiseS * rho / e + p.noiseR / (e * e);
        float4 varEff = varZ * (1.0f - clipFrac) + var0 * clipFrac;
        float4 expected = n2 * (var0 + varZ);     // E|D|^2 when only noise differs
        float4 ms = float4(0.0f);
        for (int k = 0; k < 16; k++) { float4 dr = r0[k] - re[k], di = i0[k] - im[k]; ms += dr * dr + di * di; }
        lineSum[lid] = ms;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ms = float4(0.0f);
        for (int k = 0; k < 16; k++) ms += lineSum[k];
        float4 mm = ms / (n2 * expected * max(1.0f - clipFrac, 0.2f));
        float mismatch = 0.25f * (mm.x + mm.y + mm.z + mm.w);        // 1 = pure noise
        float trust = 1.0f / (1.0f + 0.5f * max(mismatch - 1.3f, 0.0f) * max(mismatch - 1.3f, 0.0f));
        // longer frames carry more light and count more on their unclipped pixels
        float weight = e > 1.05f ? e * (1.0f - smoothstep(0.60f, 0.96f, clipFrac)) : 1.0f;
        float4 c = p.tau * trust * expected + 1e-12f;
        for (int k = 0; k < 16; k++) {
            float4 dr = r0[k] - re[k], di = i0[k] - im[k];
            float4 d2 = dr * dr + di * di;
            float4 a = d2 / (d2 + c);
            ar[k] += weight * (re[k] + a * dr);
            ai[k] += weight * (im[k] + a * di);
        }
        weightSum += weight;
        varSum += weight * weight * varEff;
    }

    // residual spatial denoise: Wiener shrinkage growing with frequency
    float4 varM = varSum / (weightSum * weightSum);
    float fx = float(min(lid, 16 - lid));
    for (int k = 0; k < 16; k++) {
        float fy = float(min(k, 16 - k));
        ar[k] = ar[k] / weightSum; ai[k] = ai[k] / weightSum;
        float4 m2 = ar[k] * ar[k] + ai[k] * ai[k];
        float4 s = p.spatial * (sqrt(fx * fx + fy * fy) / 8.0f) * n2 * varM;
        float4 g = m2 / (m2 + s + 1e-12f);
        ar[k] *= g; ai[k] *= g;
    }
    fft16(ar, ai, 1.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 16; k++) { tRe[k * 16 + lid] = ar[k]; tIm[k * 16 + lid] = ai[k]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int x = 0; x < 16; x++) { re[x] = tRe[lid * 16 + x]; im[x] = tIm[lid * 16 + x]; }
    fft16(re, im, 1.0f);
    int py = oy + lid;
    if (py < 0 || py >= p.ph) return;
    float wy = 0.5f - 0.5f * cos(2.0f * 3.14159265f * (float(lid) + 0.5f) / 16.0f);
    for (int x = 0; x < 16; x++) {
        int px = ox + x;
        if (px < 0 || px >= p.pw) continue;
        float wx = 0.5f - 0.5f * cos(2.0f * 3.14159265f * (float(x) + 0.5f) / 16.0f);
        int i = py * p.pw + px;
        float4 prevV = p.parityX + p.parityY == 0 ? float4(0.0f) : float4(out[i]);
        out[i] = half4(prevV + re[x] * (wx * wy / n2));
    }
}

// ---------------------------------------------------------------- shading, white balance, demosaic

static inline float4 shading(device const float4* gm, constant KP& p, float u, float v) {
    if (p.gmW < 2 || p.gmH < 2) return float4(1.0f);
    float fx = u * float(p.gmW - 1), fy = v * float(p.gmH - 1);
    int x0 = min(int(fx), p.gmW - 2), y0 = min(int(fy), p.gmH - 2);
    float tx = fx - float(x0), ty = fy - float(y0);
    int q = y0 * p.gmW + x0;
    return mix(mix(gm[q], gm[q + 1], tx), mix(gm[q + p.gmW], gm[q + p.gmW + 1], tx), ty);
}

kernel void k_shade(device half4* img [[buffer(0)]], device const float4* gm [[buffer(1)]],
                    constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int i = int(gid.y) * p.pw + int(gid.x);
    float4 g = shading(gm, p, (float(gid.x) + 0.5f) / float(p.pw), (float(gid.y) + 0.5f) / float(p.ph));
    float4 v = float4(img[i]) * g * float4(p.wb[0], p.wb[1], p.wb[2], p.wb[3]);
    img[i] = half4(clamp(v, float4(-0.25f), float4(1.0f)));   // common clip point keeps blown highlights neutral
}

static inline float bayer(device const half4* m, constant KP& p, int x, int y) {
    x = x < 0 ? -x : (x >= p.w ? 2 * p.w - 2 - x : x);
    y = y < 0 ? -y : (y >= p.h ? 2 * p.h - 2 - y : y);
    return float(m[(y >> 1) * p.pw + (x >> 1)][(y & 1) * 2 + (x & 1)]);
}

// Edge-directed green (Hamilton-Adams estimates blended by inverse squared gradients).
kernel void k_green(device const half4* m [[buffer(0)]], device half* out [[buffer(1)]],
                    constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    float c = bayer(m, p, x, y);
    if (p.cfa[(y & 1) * 2 + (x & 1)] != 1) {
        float l = bayer(m, p, x - 1, y), r = bayer(m, p, x + 1, y), u = bayer(m, p, x, y - 1), d = bayer(m, p, x, y + 1);
        float lapH = 2.0f * c - bayer(m, p, x - 2, y) - bayer(m, p, x + 2, y);
        float lapV = 2.0f * c - bayer(m, p, x, y - 2) - bayer(m, p, x, y + 2);
        float gh = abs(l - r) + abs(lapH), gv = abs(u - d) + abs(lapV);
        // neighbouring lines vote as well: more stable on fine texture
        for (int k = -1; k <= 1; k += 2) {
            gh += 0.5f * (abs(bayer(m, p, x - 1, y + k) - bayer(m, p, x + 1, y + k)) + abs(bayer(m, p, x - 1, y + 2 * k) - bayer(m, p, x + 1, y + 2 * k)));
            gv += 0.5f * (abs(bayer(m, p, x + k, y - 1) - bayer(m, p, x + k, y + 1)) + abs(bayer(m, p, x + 2 * k, y - 1) - bayer(m, p, x + 2 * k, y + 1)));
        }
        float eh = 0.5f * (l + r) + 0.25f * lapH, ev = 0.5f * (u + d) + 0.25f * lapV;
        float wh = 1.0f / (gh * gh + 1e-6f), wv = 1.0f / (gv * gv + 1e-6f);
        float g = (wh * eh + wv * ev) / (wh + wv);
        float lo = min(min(l, r), min(u, d)), hi = max(max(l, r), max(u, d)), span = 0.5f * (hi - lo);
        c = clamp(g, lo - span, hi + span);
    }
    out[y * p.w + x] = half(c);
}

kernel void k_rgb(device const half4* m [[buffer(0)]], device const half* green [[buffer(1)]], device half4* out [[buffer(2)]],
                  constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    float g0 = float(green[y * p.w + x]);
    float4 num = float4(0.0f), den = float4(0.0f);
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            int xx = x + dx, yy = y + dy;
            xx = xx < 0 ? -xx : (xx >= p.w ? 2 * p.w - 2 - xx : xx);
            yy = yy < 0 ? -yy : (yy >= p.h ? 2 * p.h - 2 - yy : yy);
            int c = p.cfa[(yy & 1) * 2 + (xx & 1)];
            if (c == 1) continue;
            float g = float(green[yy * p.w + xx]);
            float w = (dx == 0 && dy == 0) ? 1e4f : 1.0f / (abs(g - g0) + 0.01f);
            num[c] += w * (bayer(m, p, xx, yy) - g);
            den[c] += w;
        }
    float r = g0 + num[0] / max(den[0], 1e-6f), b = g0 + num[2] / max(den[2], 1e-6f);
    out[y * p.w + x] = half4(float4(r, g0, b, 1.0f));
}

// Handheld multi-frame Bayer super-resolution merge (Wronski et al. 2019 style).
// Gathers actual R/G/B sensor samples from every aligned frame onto the full-res grid using
// bilinear sub-pixel tile shifts, robust range weighting against the demosaiced guide at each
// sample's true reference position, and exposure weighting for unclipped longer frames.
static inline float3 sampleGuide(device const half4* guide, constant KP& p, float x, float y) {
    float fx = clamp(x, 0.0f, float(p.w - 1)), fy = clamp(y, 0.0f, float(p.h - 1));
    int x0 = min(int(fx), p.w - 1), y0 = min(int(fy), p.h - 1);
    int x1 = min(x0 + 1, p.w - 1), y1 = min(y0 + 1, p.h - 1);
    float tx = fx - float(x0), ty = fy - float(y0);
    float3 a = float4(guide[y0 * p.w + x0]).xyz, b = float4(guide[y0 * p.w + x1]).xyz;
    float3 c = float4(guide[y1 * p.w + x0]).xyz, d = float4(guide[y1 * p.w + x1]).xyz;
    return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

kernel void k_superres(device const ushort* raw [[buffer(0)]], device const float2* flow [[buffer(1)]],
                       device const half4* guide [[buffer(2)]], device const float4* gm [[buffer(3)]],
                       device half4* out [[buffer(4)]], constant KP& p [[buffer(8)]],
                       uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    if (x >= p.w || y >= p.h) return;
    float3 g0 = float4(guide[y * p.w + x]).xyz;
    if (p.nFrames < 2) { out[y * p.w + x] = half4(float4(g0, 1.0f)); return; }

    float3 gx = float4(guide[y * p.w + clampi(x + 1, p.w)]).xyz - float4(guide[y * p.w + clampi(x - 1, p.w)]).xyz;
    float3 gy = float4(guide[clampi(y + 1, p.h) * p.w + x]).xyz - float4(guide[clampi(y - 1, p.h) * p.w + x]).xyz;
    float grad2 = max(dot(gx, gx), dot(gy, gy)) * 0.25f;

    // Interpolate flow from the 4 overlapping tile centres matching k_merge's (tx*8 - 0.5, ty*8 - 0.5) grid.
    float tfx = clamp((float(x) + 0.5f) / 16.0f, 0.0f, float(p.tilesX - 1));
    float tfy = clamp((float(y) + 0.5f) / 16.0f, 0.0f, float(p.tilesY - 1));
    int tx0 = min(int(tfx), p.tilesX - 1), ty0 = min(int(tfy), p.tilesY - 1);
    int tx1 = min(tx0 + 1, p.tilesX - 1), ty1 = min(ty0 + 1, p.tilesY - 1);
    float ftx = tfx - float(tx0), fty = tfy - float(ty0);

    float sumY = 0.0f;
    float wsumY = p.srPrior;
    int tStride = p.tilesX * p.tilesY;
    int fStride = p.w * p.h;
    float4 gSh = shading(gm, p, (float(x) + 0.5f) / float(p.w), (float(y) + 0.5f) / float(p.h));

    for (int z = 0; z < p.nFrames; z++) {
        float2 vf = float2(0.0f, 0.0f);
        if (z != p.refFrame) {
            int o = z * tStride;
            float2 v00 = flow[o + ty0 * p.tilesX + tx0], v10 = flow[o + ty0 * p.tilesX + tx1];
            float2 v01 = flow[o + ty1 * p.tilesX + tx0], v11 = flow[o + ty1 * p.tilesX + tx1];
            float2 va = float2(mix(v00.x, v10.x, ftx), mix(v00.y, v10.y, ftx));
            float2 vb = float2(mix(v01.x, v11.x, ftx), mix(v01.y, v11.y, ftx));
            vf = float2(mix(va.x, vb.x, fty), mix(va.y, vb.y, fty));
        }
        float sx = float(x) + 2.0f * vf.x, sy = float(y) + 2.0f * vf.y;
        int ix0 = int(floor(sx + 0.5f)), iy0 = int(floor(sy + 0.5f));
        float e = p.ratio[z];
        int base = z * fStride;
        for (int dy = -1; dy <= 1; dy++) {
            int iy = iy0 + dy;
            if (iy < 0 || iy >= p.h) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int ix = ix0 + dx;
                if (ix < 0 || ix >= p.w) continue;
                int q = (iy & 1) * 2 + (ix & 1);
                int c = p.cfa[q];
                float rawNorm = (float(raw[base + iy * p.w + ix]) - p.black[q]) * p.invRange;
                float we = e > 1.05f ? e * (1.0f - smoothstep(0.80f, 0.95f, rawNorm)) : 1.0f;
                if (we < 0.01f) continue;
                float gainCh = gSh[q] * p.wb[q];
                float val = clamp((rawNorm / e) * gainCh, -0.25f, 1.0f);
                float ddx = float(ix) - sx, ddy = float(iy) - sy;
                float d2 = ddx * ddx + ddy * ddy;
                float ws = exp(-d2 * 2.45f);      // sigma ~ 0.45 full-res px across all CFA channels
                if (ws < 0.02f) continue;
                float3 gAt = sampleGuide(guide, p, float(ix) - 2.0f * vf.x, float(iy) - 2.0f * vf.y);
                float d = val - gAt[c];
                float wr = 1.0f;
                if (z != p.refFrame || d2 > 0.01f) {
                    float sig = max(dot(gAt, float3(0.25f, 0.5f, 0.25f)) / max(gainCh, 0.1f), 0.0f);
                    float varZ = (p.noiseS * sig / e + p.noiseR / (e * e)) * gainCh * gainCh;
                    float tol2 = 9.0f * varZ + 0.025f * grad2 + 1e-6f;
                    wr = 1.0f / (1.0f + (d * d) / tol2);
                }
                // Inverse channel gain down-weights noisier R/B samples while pooling all CFA positions for detail.
                float wc = 1.0f / max(p.wb[q], 1.0f);
                float w = we * ws * wr * wc;
                sumY += w * d;
                wsumY += w;
            }
        }
    }
    float dY = clamp(sumY / max(wsumY, 1e-6f), -0.35f, 0.35f);
    // Keep guide's artefact-free colour ratios while applying the super-resolved luminance residual.
    float3 sr = clamp(g0 + float3(dY), -0.25f, 1.0f);
    out[y * p.w + x] = half4(float4(sr, 1.0f));
}

// Sparse 3x3 bilateral on colour differences, guided by luma and chroma; run twice with growing step.
kernel void k_chroma(device const half4* src [[buffer(0)]], device half4* dst [[buffer(1)]], device const float4* gm [[buffer(2)]],
                     constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    float3 c0 = float4(src[y * p.w + x]).xyz;
    float y0 = dot(c0, float3(0.25f, 0.5f, 0.25f));
    float2 uv0 = float2(c0.x - c0.y, c0.z - c0.y);
    // noise grows with sqrt(signal), and with the light the lens shading correction adds: so does the range kernel
    float lens = max(shading(gm, p, (float(x) + 0.5f) / float(p.w), (float(y) + 0.5f) / float(p.h)).y, 1.0f);
    float s = p.chromaSigma * sqrt((max(y0, 0.0f) + p.eps * lens) * lens) * 10.0f + 0.002f, is2 = 1.0f / (2.0f * s * s);
    float2 sum = uv0; float n = 1.0f;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            float3 c = float4(src[clampi(y + dy * p.step, p.h) * p.w + clampi(x + dx * p.step, p.w)]).xyz;
            float yy = dot(c, float3(0.25f, 0.5f, 0.25f)) - y0;
            float2 uv = float2(c.x - c.y, c.z - c.y), d = uv - uv0;
            float w = exp(-(yy * yy + 0.5f * dot(d, d)) * is2);
            sum += w * uv; n += w;
        }
    float2 uv = sum / n;
    float g = y0 - 0.25f * (uv.x + uv.y);
    dst[y * p.w + x] = half4(float4(g + uv.x, g, g + uv.y, 1.0f));
}

kernel void k_color(device half4* img [[buffer(0)]], constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int i = int(gid.y) * p.w + int(gid.x);
    float3 c = float4(img[i]).xyz;
    float3 o = float3(p.ccm[0] * c.x + p.ccm[1] * c.y + p.ccm[2] * c.z,
                      p.ccm[3] * c.x + p.ccm[4] * c.y + p.ccm[5] * c.z,
                      p.ccm[6] * c.x + p.ccm[7] * c.y + p.ccm[8] * c.z);
    float l = max(luma3(o), 1e-5f), lo = min(o.x, min(o.y, o.z));
    if (lo < 0.0f) o = mix(float3(l), o, l / (l - lo));    // desaturate just enough to be in gamut
    img[i] = half4(float4(o, l));
}

kernel void k_luma4(device const half4* img [[buffer(0)]], device half* out [[buffer(1)]],
                    constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            s += float(img[clampi(int(gid.y) * 4 + y, p.h) * p.w + clampi(int(gid.x) * 4 + x, p.w)].w);
    out[int(gid.y) * p.dw + int(gid.x)] = half(max(s / 16.0f, 2e-5f));
}

// ---------------------------------------------------------------- local tone mapping
// Light is adjusted by area, texture is kept: an edge-aware filter splits the picture into areas of light and the detail on them,
// one lighting curve is applied to the areas, and the detail goes back on top. Areas follow edges, so nothing glows or darkens around them.

// Same as toned() in BurstCore.cpp, before the contrast curve. Linear in, linear out.
static inline float lighting(float l, constant KP& p) {
    float x = l * p.expo;
    x *= 1.0f + p.lift * exp(-x / 0.05f);
    float r = x / p.shoulder;
    return x / pow(1.0f + r * r * r, 1.0f / 3.0f);
}

// Multi-scale Laplacian exposure fusion (Hasinoff et al. 2016 / Mertens et al. 2007):
// generates three synthetic exposures (highlight-safe, viewfinder-matched, shadow-lifted)
// and blends them band-by-band in gamma space so highlights and shadows keep crisp texture.
kernel void k_fusInit(device const half* lum [[buffer(0)]], device float4* expOut [[buffer(1)]],
                      device float4* wOut [[buffer(2)]], constant KP& p [[buffer(8)]],
                      uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    if (x >= p.dw || y >= p.dh) return;
    int i = y * p.dw + x;
    float l = max(float(lum[i]), 2e-5f);
    float eD = encodeGamma(clamp(lighting(l * p.fusHigh, p), 0.0f, 1.0f));
    float eM = encodeGamma(clamp(lighting(l, p), 0.0f, 1.0f));
    float eB = encodeGamma(clamp(lighting(l * p.fusShadow, p), 0.0f, 1.0f));
    expOut[i] = float4(eD, eM, eB, 0.0f);

    const float inv2s2 = 1.0f / (2.0f * 0.24f * 0.24f);
    float wD = exp(-((eD - 0.50f) * (eD - 0.50f)) * inv2s2);
    float wM = p.fusMidWeight * exp(-((eM - 0.50f) * (eM - 0.50f)) * inv2s2);
    float wB = exp(-((eB - 0.50f) * (eB - 0.50f)) * inv2s2);
    // Keep highlights anchored to the shorter synthetic exposure and shadows to the longer one,
    // leaving midtones faithful to the viewfinder curve.
    wD *= smoothstep(0.55f, 0.88f, eM);
    wB *= 1.0f - smoothstep(0.18f, 0.50f, eM);
    float sum = max(wD + wM + wB, 1e-6f);
    wOut[i] = float4(wD / sum, wM / sum, wB / sum, 0.0f);
}

kernel void k_pyrDown4(device const float4* src [[buffer(0)]], device float4* dst [[buffer(1)]],
                       constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    if (x >= p.dw || y >= p.dh) return;
    int cx = int(floor((float(x) + 0.5f) * float(p.sw) / float(p.dw) - 0.5f + 0.5f));
    int cy = int(floor((float(y) + 0.5f) * float(p.sh) / float(p.dh) - 0.5f + 0.5f));
    const float k[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float4 s = float4(0.0f);
    for (int dy = -2; dy <= 2; dy++) {
        int yy = clampi(cy + dy, p.sh) * p.sw;
        float wy = k[dy + 2];
        for (int dx = -2; dx <= 2; dx++)
            s += (wy * k[dx + 2]) * src[yy + clampi(cx + dx, p.sw)];
    }
    dst[y * p.dw + x] = s;
}

static inline float4 up4(device const float4* src, int w, int h, int sw, int sh, int x, int y) {
    float fx = (float(x) + 0.5f) * float(sw) / float(w) - 0.5f;
    float fy = (float(y) + 0.5f) * float(sh) / float(h) - 0.5f;
    int x0 = clampi(int(floor(fx)), sw), y0 = clampi(int(floor(fy)), sh);
    int x1 = clampi(x0 + 1, sw), y1 = clampi(y0 + 1, sh);
    float tx = clamp(fx - float(x0), 0.0f, 1.0f), ty = clamp(fy - float(y0), 0.0f, 1.0f);
    return mix(mix(src[y0 * sw + x0], src[y0 * sw + x1], tx), mix(src[y1 * sw + x0], src[y1 * sw + x1], tx), ty);
}

static inline float up1(device const half* src, int w, int h, int sw, int sh, int x, int y) {
    float fx = (float(x) + 0.5f) * float(sw) / float(w) - 0.5f;
    float fy = (float(y) + 0.5f) * float(sh) / float(h) - 0.5f;
    int x0 = clampi(int(floor(fx)), sw), y0 = clampi(int(floor(fy)), sh);
    int x1 = clampi(x0 + 1, sw), y1 = clampi(y0 + 1, sh);
    float tx = clamp(fx - float(x0), 0.0f, 1.0f), ty = clamp(fy - float(y0), 0.0f, 1.0f);
    return mix(mix(float(src[y0 * sw + x0]), float(src[y0 * sw + x1]), tx),
               mix(float(src[y1 * sw + x0]), float(src[y1 * sw + x1]), tx), ty);
}

// p.flag == 1 on coarsest level (stores lowpass residual), 0 otherwise (stores Laplacian band).
kernel void k_fusLap(device const float4* gCur [[buffer(0)]], device const float4* gNext [[buffer(1)]],
                     device const float4* wCur [[buffer(2)]], device half* lapOut [[buffer(3)]],
                     constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    if (x >= p.dw || y >= p.dh) return;
    int i = y * p.dw + x;
    float4 val = p.flag ? gCur[i] : (gCur[i] - up4(gNext, p.dw, p.dh, p.sw, p.sh, x, y));
    lapOut[i] = half(dot(wCur[i].xyz, val.xyz));
}

kernel void k_pyrCollapse(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
                          constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    if (x >= p.dw || y >= p.dh) return;
    int i = y * p.dw + x;
    dst[i] = half(float(dst[i]) + up1(src, p.dw, p.dh, p.sw, p.sh, x, y));
}

kernel void k_fusGain(device const half* lum [[buffer(0)]], device const half* fused [[buffer(1)]],
                      device half* out [[buffer(2)]], constant KP& p [[buffer(8)]],
                      uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    if (x >= p.dw || y >= p.dh) return;
    int i = y * p.dw + x;
    float l = max(float(lum[i]), 2e-5f);
    float f = clamp(float(fused[i]), 0.0f, 1.0f);
    float lin = max(decodeGamma(f), 1e-5f);
    out[i] = half(log2(lin / l));
}

kernel void k_baseStats(device const half* lum [[buffer(0)]], device float4* out [[buffer(1)]],
                        constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    float a = 0.0f, b = 0.0f;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            float I = log2(float(lum[clampi(int(gid.y) * 4 + y, p.sh) * p.sw + clampi(int(gid.x) * 4 + x, p.sw)]));
            a += I; b += I * I;
        }
    out[int(gid.y) * p.dw + int(gid.x)] = float4(a / 16.0f, b / 16.0f, 0.0f, 0.0f);
}

kernel void k_baseFit(device float4* buf [[buffer(0)]], constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int i = int(gid.y) * p.dw + int(gid.x);
    float4 m = buf[i];
    float var = max(m.y - m.x * m.x, 0.0f), a = var / (var + p.eps);
    buf[i] = float4(a, m.x * (1.0f - a), 0.0f, 0.0f);
}

kernel void k_relight(device const half* lum [[buffer(0)]], device const float4* fit [[buffer(1)]], device half* out [[buffer(2)]],
                      constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int i = int(gid.y) * p.dw + int(gid.x);
    float fx = max((float(gid.x) + 0.5f) / 4.0f - 0.5f, 0.0f), fy = max((float(gid.y) + 0.5f) / 4.0f - 0.5f, 0.0f);
    int x0 = clampi(int(fx), p.sw), y0 = clampi(int(fy), p.sh), x1 = clampi(x0 + 1, p.sw), y1 = clampi(y0 + 1, p.sh);
    float tx = fx - float(x0), ty = fy - float(y0);
    float4 ab = mix(mix(fit[y0 * p.sw + x0], fit[y0 * p.sw + x1], tx), mix(fit[y1 * p.sw + x0], fit[y1 * p.sw + x1], tx), ty);
    float I = log2(float(lum[i])), base = ab.x * I + ab.y, detail = I - base, soft = detail / 0.8f;
    float area = exp2(base);
    out[i] = half(log2(lighting(area, p) / area) + p.clarity * detail * exp(-soft * soft));     // gain in stops
}

// Guided-filter statistics of log gain against log luma, so the gain map upsamples without halos.
kernel void k_gainStats(device const half* lum [[buffer(0)]], device const half* gain [[buffer(1)]], device float4* out [[buffer(2)]],
                        constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int i = int(gid.y) * p.dw + int(gid.x);
    float l = float(lum[i]);
    float I = log2(l), g = float(gain[i]);
    out[i] = float4(I, g, I * g, I * I);
}

kernel void k_box(device const float4* src [[buffer(0)]], device float4* dst [[buffer(1)]],
                  constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    float4 s = float4(0.0f);
    for (int k = -p.radius; k <= p.radius; k++)
        s += src[clampi(int(gid.y) + k * p.dirY, p.dh) * p.dw + clampi(int(gid.x) + k * p.dirX, p.dw)];
    dst[int(gid.y) * p.dw + int(gid.x)] = s / float(2 * p.radius + 1);
}

kernel void k_gainFit(device float4* buf [[buffer(0)]], constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int i = int(gid.y) * p.dw + int(gid.x);
    float4 m = buf[i];
    float a = (m.z - m.x * m.y) / (max(m.w - m.x * m.x, 0.0f) + p.eps);
    buf[i] = float4(a, m.y - a * m.x, 0.0f, 0.0f);
}

kernel void k_tone(device half4* img [[buffer(0)]], device const float4* fit [[buffer(1)]], device half* lumOut [[buffer(2)]],
                   constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y), i = y * p.w + x;
    float4 v = float4(img[i]);
    float keep = v.w * v.w / (v.w * v.w + p.colorFloor * p.colorFloor + 1e-12f);
    v = float4(mix(float3(v.w), v.xyz, keep), v.w);      // near black, colour speckle is all there is
    float fx = max((float(x) + 0.5f) / 4.0f - 0.5f, 0.0f), fy = max((float(y) + 0.5f) / 4.0f - 0.5f, 0.0f);
    int x0 = clampi(int(fx), p.sw), y0 = clampi(int(fy), p.sh), x1 = clampi(x0 + 1, p.sw), y1 = clampi(y0 + 1, p.sh);
    float tx = fx - float(x0), ty = fy - float(y0);
    float4 ab = mix(mix(fit[y0 * p.sw + x0], fit[y0 * p.sw + x1], tx), mix(fit[y1 * p.sw + x0], fit[y1 * p.sw + x1], tx), ty);
    float maxGain = log2(max(p.expo * (1.0f + p.lift) * max(p.fusShadow, 1.0f), 1.0f)) + 0.5f;
    float gain = exp2(clamp(ab.x * log2(max(v.w, 2e-5f)) + ab.y, -6.0f, maxGain));
    float3 c = v.xyz * gain;
    // dehaze: pull down the darkest values, leave the rest alone
    float l = v.w * gain, lb = max(l - p.blackPoint * exp(-l / (6.0f * p.blackPoint + 1e-5f)), 0.0f);
    c = c * (lb / max(l, 1e-6f));
    // gentle shoulder: over-range colours fade to white instead of clipping one channel at a time
    float top = max(c.x, max(c.y, c.z));
    if (top > 0.8f) {
        float t = 0.8f + 0.2f * (1.0f - exp(-(top - 0.8f) / 0.2f));
        c = mix(c * (t / top), float3(t), smoothstep(1.3f, 3.0f, top));
    }
    for (int k = 0; k < 3; k++) {
        float e = encodeGamma(clamp(c[k], 0.0f, 1.0f));
        c[k] = clamp(e - p.contrast * sin(2.0f * 3.14159265f * e), 0.0f, 1.0f);
    }
    // vibrance: muted colours gain more; blues and greens a little extra; skin hues are left alone
    float yy = luma3(c), mx = max(c.x, max(c.y, c.z)), mn = min(c.x, min(c.y, c.z)), sat = (mx - mn) / (mx + 1e-3f);
    float cool = clamp((max(c.y, c.z) - c.x) / (mx + 1e-3f) * 2.0f, 0.0f, 1.0f);
    float skin = smoothstep(0.0f, 0.08f, c.x - c.y) * smoothstep(-0.02f, 0.05f, c.y - c.z);
    float boost = 1.0f + p.vibrance * (1.0f - sat) * (1.0f + cool) * (1.0f - 0.7f * skin)
                      * (1.0f - smoothstep(0.55f, 0.9f, yy));      // sunlit leaves turn neon otherwise
    c = clamp(mix(float3(yy), c, boost), 0.0f, 1.0f);
    float yo = luma3(c);
    img[i] = half4(float4(c, yo));
    lumOut[i] = half(yo);
}

// ---------------------------------------------------------------- detail

kernel void k_atrous(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
                     constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y);
    float s = 0.0f;
    for (int k = -2; k <= 2; k++) {
        float w = k == 0 ? 0.375f : (abs(k) == 1 ? 0.25f : 0.0625f);
        s += w * float(src[clampi(y + k * p.step * p.dirY, p.h) * p.w + clampi(x + k * p.step * p.dirX, p.w)]);
    }
    dst[y * p.w + x] = half(s);
}

// Ignores differences below the noise level t, and tapers off on strong edges (above `big`), which are already sharp and would halo.
static inline float coreDetail(float d, float t, float big) { float a = d * d; return d * a / (a + t * t + 1e-9f) / (1.0f + a / (big * big)); }

kernel void k_finish(device const half4* img [[buffer(0)]], device const half* b1 [[buffer(1)]], device const half* b2 [[buffer(2)]],
                     device const half* b3 [[buffer(3)]], device uchar4* out [[buffer(4)]], device const float4* gm [[buffer(5)]],
                     constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int x = int(gid.x), y = int(gid.y), i = y * p.w + x;
    float4 v = float4(img[i]);
    float l1 = float(b1[i]), l2 = float(b2[i]), l3 = float(b3[i]);
    float lens = sqrt(max(shading(gm, p, (float(x) + 0.5f) / float(p.w), (float(y) + 0.5f) / float(p.h)).y, 1.0f));   // corners are noisier
    float d = (p.sharp[0] * coreDetail(v.w - l1, p.core[0] * lens, 0.20f) + p.sharp[1] * coreDetail(l1 - l2, p.core[1] * lens, 0.06f)
             + p.sharp[2] * coreDetail(l2 - l3, p.core[2] * lens, 0.03f)) / lens;
    d = p.sharpCap * tanh(d / p.sharpCap) * smoothstep(0.0f, 0.12f, v.w) * (1.0f - 0.6f * smoothstep(0.85f, 1.0f, v.w));   // bounded halos
    float yn = clamp(v.w + d, 0.0f, 1.0f);
    float3 c = v.xyz * (yn / max(v.w, 1e-3f));
    c = mix(v.xyz + float3(yn - v.w), c, 0.5f);
    // interleaved gradient noise hides 8-bit banding
    float n = fract(52.9829189f * fract(0.06711056f * float(x) + 0.00583715f * float(y))) - 0.5f;
    c = clamp(c * 255.0f + n + 0.5f, 0.0f, 255.0f);
    out[i] = uchar4(uchar(c.x), uchar(c.y), uchar(c.z), uchar(255));
}

// ---------------------------------------------------------------- HDR

// How much brighter than standard white each area should shine on an HDR screen, at quarter size.
// Only bright areas light up: more where tone mapping held real scene brightness back, a little on ordinary whites.
kernel void k_hdr(device const half* lum [[buffer(0)]], device const uchar4* sdr [[buffer(1)]], device half4* out [[buffer(2)]],
                  constant KP& p [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    int i = int(gid.y) * p.dw + int(gid.x);
    float s = 0.0f;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            uchar4 c = sdr[clampi(int(gid.y) * 4 + y, p.h) * p.w + clampi(int(gid.x) * 4 + x, p.w)];
            s += luma3(float3(decodeGamma(float(c.x) / 255.0f), decodeGamma(float(c.y) / 255.0f), decodeGamma(float(c.z) / 255.0f)));
        }
    s = max(s / 16.0f, 1e-4f);
    float held = log2(max(float(lum[i]) * p.expo / s, 1.0f));
    float stops = smoothstep(0.62f, 0.97f, encodeGamma(min(s, 1.0f))) * min(0.5f + 0.8f * held, 2.0f);
    float g = exp2(stops);
    out[i] = half4(float4(g, g, g, 1.0f));
}
