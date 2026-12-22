// Just enough of the Metal standard library, as C++, to run Pipeline.metal on a CPU.
#pragma once
#include <cmath>
#include <cstdint>
typedef unsigned int uint; typedef unsigned short ushort; typedef unsigned char uchar;
typedef _Float16 half;
#define VEC(T, N) typedef T T##N __attribute__((ext_vector_type(N)));
VEC(float, 2) VEC(float, 3) VEC(float, 4) VEC(half, 4) VEC(int, 2) VEC(uint, 2) VEC(uchar, 4)
#define FN static inline

FN float2 mk_float2(float x, float y) { float2 v = {x, y}; return v; }
FN float3 mk_float3(float x, float y, float z) { float3 v = {x, y, z}; return v; }
FN float3 mk_float3(float x) { return mk_float3(x, x, x); }
FN float4 mk_float4(float x, float y, float z, float w) { float4 v = {x, y, z, w}; return v; }
FN float4 mk_float4(float x) { return mk_float4(x, x, x, x); }
FN float4 mk_float4(float3 a, float w) { return mk_float4(a.x, a.y, a.z, w); }
FN float4 mk_float4(half4 h) { return __builtin_convertvector(h, float4); }
FN half4 mk_half4(float4 f) { return __builtin_convertvector(f, half4); }
FN int2 mk_int2(int x, int y) { int2 v = {x, y}; return v; }
FN uchar4 mk_uchar4(uchar x, uchar y, uchar z, uchar w) { uchar4 v = {x, y, z, w}; return v; }
FN float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
FN float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
// exact overloads only: ambiguous int/float mixes fail here just as they do in Metal
FN float min(float a, float b) { return a < b ? a : b; } FN int min(int a, int b) { return a < b ? a : b; }
FN float max(float a, float b) { return a > b ? a : b; } FN int max(int a, int b) { return a > b ? a : b; }
FN float clamp(float v, float a, float b) { return min(max(v, a), b); } FN int clamp(int v, int a, int b) { return min(max(v, a), b); }
FN float4 clamp(float4 v, float4 a, float4 b) { for (int i = 0; i < 4; i++) v[i] = clamp(v[i], a[i], b[i]); return v; }
FN float3 clamp(float3 v, float a, float b) { for (int i = 0; i < 3; i++) v[i] = clamp(v[i], a, b); return v; }
FN float mix(float a, float b, float t) { return a + (b - a) * t; }
FN float3 mix(float3 a, float3 b, float t) { return a + (b - a) * t; } FN float4 mix(float4 a, float4 b, float t) { return a + (b - a) * t; }
FN float smoothstep(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0.0f, 1.0f); return t * t * (3 - 2 * t); }
FN float4 sqrt(float4 v) { for (int i = 0; i < 4; i++) v[i] = std::sqrt(v[i]); return v; }
FN float fract(float x) { return x - std::floor(x); }
using std::sqrt; using std::abs; using std::floor; using std::exp; using std::pow; using std::sin; using std::cos; using std::tanh; using std::exp2; using std::log2;
void shim_barrier();
namespace mem_flags { enum { mem_threadgroup }; }
#define threadgroup_barrier(x) shim_barrier()
namespace metal {}
#define float2(...) mk_float2(__VA_ARGS__)
#define float3(...) mk_float3(__VA_ARGS__)
#define float4(...) mk_float4(__VA_ARGS__)
#define half4(...) mk_half4(__VA_ARGS__)
#define int2(...) mk_int2(__VA_ARGS__)
#define uchar4(...) mk_uchar4(__VA_ARGS__)
#define kernel
#define device
#define constant const
#define thread
#define threadgroup static thread_local
