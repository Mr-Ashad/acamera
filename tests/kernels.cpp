#include "metal_shim.h"
#include "generated.metal"
#undef thread
#undef float2
#undef float3
#undef float4
#undef half4
#undef int2
#undef uchar4
#include <cstring>
#define P *(const KP*)p
#define A(T, i) ((T*)b[i])
static uint2 u2(int x, int y) { uint2 v = {(uint)x, (uint)y}; return v; }
void run_kernel(const char *n, void **b, const void *p, int x, int y, int lid) {
    uint2 g = u2(x, y);
#define K(name, ...) if (!strcmp(n, #name)) { name(__VA_ARGS__, P, g); return; }
    K(k_stuck, A(ushort,0))
    K(k_gray, A(ushort,0), A(half,1)) K(k_down, A(half,0), A(half,1))
    K(k_align, A(half,0), A(half,1), A(int2,2), A(int2,3))
    K(k_alignSub, A(half,0), A(half,1), A(int2,2), A(float2,3))
    if (!strcmp(n, "k_merge")) { k_merge(A(ushort,0), A(float2,1), A(half4,2), P, g, u2(lid, 0)); return; }
    K(k_shade, A(half4,0), A(float4,1)) K(k_green, A(half4,0), A(half,1)) K(k_rgb, A(half4,0), A(half,1), A(half4,2))
    K(k_superres, A(ushort,0), A(float2,1), A(half4,2), A(float4,3), A(half4,4))
    K(k_chroma, A(half4,0), A(half4,1), A(float4,2)) K(k_color, A(half4,0)) K(k_luma4, A(half4,0), A(half,1))
    K(k_fusInit, A(half,0), A(float4,1), A(float4,2)) K(k_pyrDown4, A(float4,0), A(float4,1))
    K(k_fusLap, A(float4,0), A(float4,1), A(float4,2), A(half,3)) K(k_pyrCollapse, A(half,0), A(half,1))
    K(k_fusGain, A(half,0), A(half,1), A(half,2))
    K(k_baseStats, A(half,0), A(float4,1)) K(k_baseFit, A(float4,0)) K(k_relight, A(half,0), A(float4,1), A(half,2))
    K(k_gainStats, A(half,0), A(half,1), A(float4,2)) K(k_box, A(float4,0), A(float4,1)) K(k_gainFit, A(float4,0))
    K(k_tone, A(half4,0), A(float4,1), A(half,2)) K(k_atrous, A(half,0), A(half,1))
    K(k_finish, A(half4,0), A(half,1), A(half,2), A(half,3), A(uchar4,4), A(float4,5))
    K(k_hdr, A(half,0), A(uchar4,1), A(half4,2))
    __builtin_trap();
}
