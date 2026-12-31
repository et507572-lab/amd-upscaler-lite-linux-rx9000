// span_full.hip  (NEW standalone benchmark; v12.hip / v14b_fused_c3att.hip untouched)
// Full SPAN (AnimeJaNai HD V3.1 Sharp1 Balanced, 2x, 720p -> 1440p) in NHWC with custom kernels:
//   head unshuffle 2x (3ch 720p -> 16ch@360p NHWC, 12 used + 4 zero pad)
//   conv_1 (12->64 3x3 + bias, no relu)  [padded 16 in-ch]
//   8 blocks: c1 (3x3+bias+relu, v12), c2 (same), fused c3(3x3+bias) + att(1x1+bias)+tanh+residual add+mul (v14b)
//   conv_cat (1x1 256->64 + bias) reading 4 NHWC tensors directly (no physical concat)
//   to_pixel (3x3 64->48 + bias)
//   fused DepthToSpace(r=4, CRD) + RGB->NV12 (BT.709 limited, UV 2x2 avg, uint8 trunc)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

constexpr int H = 360, W = 640, C = 64;
constexpr int HW = H * W;
constexpr int R = 8, PW = 16, SR = R + 2, SC = PW + 2, SCH = 16, LDW = 24;
constexpr int PL = SR * SC * LDW;

typedef __fp16 half8 __attribute__((ext_vector_type(8)));

// ---------------------------------------------------------------- head unshuffle
__global__ void __launch_bounds__(256)
head_unshuffle_k(const __fp16* __restrict__ x,   // planar 3 x 720 x 1280
                 __fp16* __restrict__ u)         // NHWC 360 x 640 x 16
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HW) return;
    const int h = idx / W, w = idx - h * W;
    const int hy = 2 * h, wx = 2 * w;
    __fp16 ch[16];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const __fp16* p = x + (size_t)c * 720 * 1280;
        ch[c * 4 + 0] = p[hy * 1280 + wx];
        ch[c * 4 + 1] = p[hy * 1280 + wx + 1];
        ch[c * 4 + 2] = p[(hy + 1) * 1280 + wx];
        ch[c * 4 + 3] = p[(hy + 1) * 1280 + wx + 1];
    }
#pragma unroll
    for (int c = 12; c < 16; ++c) ch[c] = (__fp16)0.f;
    *reinterpret_cast<half8*>(u + (size_t)idx * 16) = *reinterpret_cast<half8*>(ch);
    *reinterpret_cast<half8*>(u + (size_t)idx * 16 + 8) = *reinterpret_cast<half8*>(ch + 8);
}

// ---------------------------------------------------------------- conv 3x3 64->64 (v12 style)
template <bool RELU>
__global__ void __launch_bounds__(128)
conv3x3_64_k(const __fp16* __restrict__ x, const __fp16* __restrict__ wt,
             const __fp16* __restrict__ bias, __fp16* __restrict__ y)
{
    __shared__ __fp16 s[PL];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int w0 = blockIdx.x * PW, h0 = blockIdx.y * R;
    const int c = lane & 15, gi = lane >> 4, oc0 = wid * 16, oc_a = oc0 + c;
    const __fp16* xh = reinterpret_cast<const __fp16*>(x);
    const __fp16* wh = reinterpret_cast<const __fp16*>(wt);
    const __fp16* bh = reinterpret_cast<const __fp16*>(bias);
    __fp16* yh = reinterpret_cast<__fp16*>(y);
    const half8 zero8 = (half8){0,0,0,0,0,0,0,0};
    half8 acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = zero8;
#pragma unroll 1
    for (int kc = 0; kc < 4; ++kc) {
        for (int idx = tid; idx < SR * SC * 2; idx += 128) {
            const int pix = idx >> 1, cg = idx & 1;
            const int rr = pix / SC, col = pix - rr * SC;
            const int hh = h0 + rr - 1, ww = w0 + col - 1;
            half8 v = zero8;
            if ((unsigned)hh < (unsigned)H && (unsigned)ww < (unsigned)W)
                v = *reinterpret_cast<const half8*>(xh + ((hh * W + ww) * C) + kc * 16 + cg * 8);
            *reinterpret_cast<half8*>(&s[(rr * SC + col) * LDW + cg * 8]) = v;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int dh = t / 3, dw = t % 3;
            half8 a = *reinterpret_cast<const half8*>(wh + (oc_a * 9 + t) * C + kc * 16 + 8 * gi);
            const int b0 = (dh * SC + (c + dw)) * LDW + 8 * gi;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                half8 b = *reinterpret_cast<const half8*>(&s[b0 + r * (SC * LDW)]);
                acc[r] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a, b, acc[r]);
            }
        }
        __syncthreads();
    }
    const int wo = w0 + c, oc_o = oc0 + 8 * gi;
    const half8 bv = *reinterpret_cast<const half8*>(bh + oc_o);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        half8 out;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)acc[r][j] + (float)bv[j];
            if (RELU) v = v < 0.f ? 0.f : v;
            out[j] = (__fp16)v;
        }
        *reinterpret_cast<half8*>(yh + (((h0 + r) * W + wo) * C) + oc_o) = out;
    }
}

// ---------------------------------------------------------------- conv_1: 12(16)->64 3x3 + bias, no relu
__global__ void __launch_bounds__(128)
conv3x3_c16_k(const __fp16* __restrict__ x,   // NHWC 16 ch
              const __fp16* __restrict__ wt,  // [64][9][16]
              const __fp16* __restrict__ bias, __fp16* __restrict__ y)
{
    __shared__ __fp16 s[PL];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int w0 = blockIdx.x * PW, h0 = blockIdx.y * R;
    const int c = lane & 15, gi = lane >> 4, oc0 = wid * 16, oc_a = oc0 + c;
    const __fp16* xh = reinterpret_cast<const __fp16*>(x);
    const __fp16* wh = reinterpret_cast<const __fp16*>(wt);
    const __fp16* bh = reinterpret_cast<const __fp16*>(bias);
    __fp16* yh = reinterpret_cast<__fp16*>(y);
    const half8 zero8 = (half8){0,0,0,0,0,0,0,0};
    half8 acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = zero8;

    for (int idx = tid; idx < SR * SC * 2; idx += 128) {
        const int pix = idx >> 1, cg = idx & 1;
        const int rr = pix / SC, col = pix - rr * SC;
        const int hh = h0 + rr - 1, ww = w0 + col - 1;
        half8 v = zero8;
        if ((unsigned)hh < (unsigned)H && (unsigned)ww < (unsigned)W)
            v = *reinterpret_cast<const half8*>(xh + ((hh * W + ww) * 16) + cg * 8);
        *reinterpret_cast<half8*>(&s[(rr * SC + col) * LDW + cg * 8]) = v;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int dh = t / 3, dw = t % 3;
        half8 a = *reinterpret_cast<const half8*>(wh + (oc_a * 9 + t) * 16 + 8 * gi);
        const int b0 = (dh * SC + (c + dw)) * LDW + 8 * gi;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            half8 b = *reinterpret_cast<const half8*>(&s[b0 + r * (SC * LDW)]);
            acc[r] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a, b, acc[r]);
        }
    }
    const int wo = w0 + c, oc_o = oc0 + 8 * gi;
    const half8 bv = *reinterpret_cast<const half8*>(bh + oc_o);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        half8 out;
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (__fp16)((float)acc[r][j] + (float)bv[j]);
        *reinterpret_cast<half8*>(yh + (((h0 + r) * W + wo) * C) + oc_o) = out;
    }
}

// ---------------------------------------------------------------- fused c3+att (v14b copy)
__global__ void __launch_bounds__(128)
fused_c3att_k(const __fp16* __restrict__ x, const __fp16* __restrict__ w3,
              const __fp16* __restrict__ b3, const __fp16* __restrict__ watt,
              const __fp16* __restrict__ batt, const __fp16* __restrict__ prev,
              __fp16* __restrict__ out)
{
    __shared__ __fp16 s[PL];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int w0 = blockIdx.x * PW, h0 = blockIdx.y * R;
    const int c = lane & 15, gi = lane >> 4, oc0 = wid * 16, oc_a = oc0 + c;
    const __fp16* xh = reinterpret_cast<const __fp16*>(x);
    const __fp16* wh = reinterpret_cast<const __fp16*>(w3);
    const __fp16* bh = reinterpret_cast<const __fp16*>(b3);
    const __fp16* wah = reinterpret_cast<const __fp16*>(watt);
    const __fp16* bah = reinterpret_cast<const __fp16*>(batt);
    const __fp16* ph = reinterpret_cast<const __fp16*>(prev);
    __fp16* oh = reinterpret_cast<__fp16*>(out);
    const half8 zero8 = (half8){0,0,0,0,0,0,0,0};
    half8 acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = zero8;
#pragma unroll 1
    for (int kc = 0; kc < 4; ++kc) {
        for (int idx = tid; idx < SR * SC * 2; idx += 128) {
            const int pix = idx >> 1, cg = idx & 1;
            const int rr = pix / SC, col = pix - rr * SC;
            const int hh = h0 + rr - 1, ww = w0 + col - 1;
            half8 v = zero8;
            if ((unsigned)hh < (unsigned)H && (unsigned)ww < (unsigned)W)
                v = *reinterpret_cast<const half8*>(xh + ((hh * W + ww) * C) + kc * 16 + cg * 8);
            *reinterpret_cast<half8*>(&s[(rr * SC + col) * LDW + cg * 8]) = v;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int dh = t / 3, dw = t % 3;
            half8 a = *reinterpret_cast<const half8*>(wh + (oc_a * 9 + t) * C + kc * 16 + 8 * gi);
            const int b0 = (dh * SC + (c + dw)) * LDW + 8 * gi;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                half8 b = *reinterpret_cast<const half8*>(&s[b0 + r * (SC * LDW)]);
                acc[r] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a, b, acc[r]);
            }
        }
        __syncthreads();
    }
    const int oc_o = oc0 + 8 * gi;
    {
        const half8 bv = *reinterpret_cast<const half8*>(bh + oc_o);
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[r][j] = (__fp16)((float)acc[r][j] + (float)bv[j]);
    }
    const half8 bb = *reinterpret_cast<const half8*>(bah + oc_o);
#pragma unroll 1
    for (int bch = 0; bch < 2; ++bch) {
        if (bch) __syncthreads();
#pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            const int px = rl * 16 + c, chk = oc_o >> 3;
            *reinterpret_cast<half8*>(&s[px * 64 + ((chk ^ (px & 7)) * 8)]) = acc[bch * 4 + rl];
        }
        __syncthreads();
#pragma unroll
        for (int rl = 0; rl < 4; ++rl) acc[rl] = zero8;
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            half8 aw = *reinterpret_cast<const half8*>(wah + oc_a * C + sl * 16 + 8 * gi);
#pragma unroll
            for (int rl = 0; rl < 4; ++rl) {
                const int px = rl * 16 + c, chk = sl * 2 + gi;
                half8 bf = *reinterpret_cast<const half8*>(&s[px * 64 + ((chk ^ (px & 7)) * 8)]);
                acc[rl] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(aw, bf, acc[rl]);
            }
        }
#pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            const int r = bch * 4 + rl;
            const int hh = h0 + r;
            const int off = ((hh * W + (w0 + c)) * C) + oc_o;
            const half8 pv = *reinterpret_cast<const half8*>(ph + off);
            const int px = rl * 16 + c;
            const half8 c3v = *reinterpret_cast<const half8*>(&s[px * 64 + (((oc_o >> 3) ^ (px & 7)) * 8)]);
            half8 o;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float tv = tanhf((float)acc[rl][j] + (float)bb[j]);
                float rv = (float)pv[j] + (float)c3v[j];
                o[j] = (__fp16)(rv * tv);
            }
            *reinterpret_cast<half8*>(oh + off) = o;
        }
    }
}

// ---------------------------------------------------------------- conv_cat 1x1 256->64 + bias
__global__ void __launch_bounds__(128)
conv1x1_cat_k(const __fp16* s0, const __fp16* s1, const __fp16* s2, const __fp16* s3,
              const __fp16* __restrict__ w, const __fp16* __restrict__ bias,
              __fp16* __restrict__ y)
{
    constexpr int NT = 4;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int c = lane & 15, gi = lane >> 4, oc0 = wid * 16, oc_a = oc0 + c;
    const int p0 = blockIdx.x * (NT * 16);
    const __fp16* srcs[4] = {reinterpret_cast<const __fp16*>(s0), reinterpret_cast<const __fp16*>(s1),
                             reinterpret_cast<const __fp16*>(s2), reinterpret_cast<const __fp16*>(s3)};
    const __fp16* wh = reinterpret_cast<const __fp16*>(w);
    const __fp16* bh = reinterpret_cast<const __fp16*>(bias);
    __fp16* yh = reinterpret_cast<__fp16*>(y);
    half8 acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = (half8){0,0,0,0,0,0,0,0};
#pragma unroll 1
    for (int sl = 0; sl < 16; ++sl) {
        const int src = sl >> 2, ci = (sl & 3) * 16 + 8 * gi;
        half8 a = *reinterpret_cast<const half8*>(wh + oc_a * 256 + sl * 16 + 8 * gi);
        const __fp16* sp = srcs[src];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int px = p0 + nt * 16 + c;
            half8 b = *reinterpret_cast<const half8*>(sp + (size_t)px * C + ci);
            acc[nt] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a, b, acc[nt]);
        }
    }
    const int oc_o = oc0 + 8 * gi;
    const half8 bv = *reinterpret_cast<const half8*>(bh + oc_o);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int px = p0 + nt * 16 + c;
        half8 o;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (__fp16)((float)acc[nt][j] + (float)bv[j]);
        *reinterpret_cast<half8*>(yh + (size_t)px * C + oc_o) = o;
    }
}

// ---------------------------------------------------------------- to_pixel: 64->48 3x3 + bias
__global__ void __launch_bounds__(96)
conv3x3_out48_k(const __fp16* __restrict__ x, const __fp16* __restrict__ wt,
                const __fp16* __restrict__ bias, __fp16* __restrict__ y)
{
    __shared__ __fp16 s[PL];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;   // wid 0..2
    const int w0 = blockIdx.x * PW, h0 = blockIdx.y * R;
    const int c = lane & 15, gi = lane >> 4, oc0 = wid * 16, oc_a = oc0 + c;
    const __fp16* xh = reinterpret_cast<const __fp16*>(x);
    const __fp16* wh = reinterpret_cast<const __fp16*>(wt);
    const __fp16* bh = reinterpret_cast<const __fp16*>(bias);
    __fp16* yh = reinterpret_cast<__fp16*>(y);
    const half8 zero8 = (half8){0,0,0,0,0,0,0,0};
    half8 acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = zero8;
#pragma unroll 1
    for (int kc = 0; kc < 4; ++kc) {
        for (int idx = tid; idx < SR * SC * 2; idx += 96) {
            const int pix = idx >> 1, cg = idx & 1;
            const int rr = pix / SC, col = pix - rr * SC;
            const int hh = h0 + rr - 1, ww = w0 + col - 1;
            half8 v = zero8;
            if ((unsigned)hh < (unsigned)H && (unsigned)ww < (unsigned)W)
                v = *reinterpret_cast<const half8*>(xh + ((hh * W + ww) * C) + kc * 16 + cg * 8);
            *reinterpret_cast<half8*>(&s[(rr * SC + col) * LDW + cg * 8]) = v;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int dh = t / 3, dw = t % 3;
            half8 a = *reinterpret_cast<const half8*>(wh + (oc_a * 9 + t) * C + kc * 16 + 8 * gi);
            const int b0 = (dh * SC + (c + dw)) * LDW + 8 * gi;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                half8 b = *reinterpret_cast<const half8*>(&s[b0 + r * (SC * LDW)]);
                acc[r] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a, b, acc[r]);
            }
        }
        __syncthreads();
    }
    const int wo = w0 + c, oc_o = oc0 + 8 * gi;
    const half8 bv = *reinterpret_cast<const half8*>(bh + oc_o);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        half8 o;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = (__fp16)((float)acc[r][j] + (float)bv[j]);
        *reinterpret_cast<half8*>(yh + (size_t)((h0 + r) * W + wo) * 48 + oc_o) = o;
    }
}

// ---------------------------------------------------------------- DepthToSpace r=4 CRD + RGB->NV12
__global__ void __launch_bounds__(256)
tail_nv12_k(const __fp16* __restrict__ top, unsigned char* __restrict__ out)
{
    // one thread per 2x2 block of the final 1440x2560 image
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 720 * 1280) return;
    const int i = idx / 1280, j = idx - i * 1280;   // block row/col
    float usum = 0.f, vsum = 0.f;
#pragma unroll
    for (int sy = 0; sy < 2; ++sy) {
#pragma unroll
        for (int sx = 0; sx < 2; ++sx) {
            const int Y = 2 * i + sy, X = 2 * j + sx;
            const int iy = Y >> 2, ix = X >> 2, dy = Y & 3, dx = X & 3;
            const __fp16* p = top + (size_t)(iy * 640 + ix) * 48;
            const int off = dy * 4 + dx;    // channel = c*16 + dy*4 + dx (CRD)
            const float r = (float)p[0 * 16 + off];
            const float g = (float)p[1 * 16 + off];
            const float b = (float)p[2 * 16 + off];
            const float yf = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            float yv = yf * 219.f + 16.f;
            yv = yv < 0.f ? 0.f : (yv > 255.f ? 255.f : yv);
            out[(size_t)Y * 2560 + X] = (unsigned char)yv;     // trunc like ONNX Cast
            float u = (b - yf) / 1.8556f * 224.f + 128.f;
            float v = (r - yf) / 1.5748f * 224.f + 128.f;
            u = u < 0.f ? 0.f : (u > 255.f ? 255.f : u);
            v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
            usum += u; vsum += v;
        }
    }
    const size_t uvbase = (size_t)3686400 + (size_t)i * 2560 + 2 * j;
    out[uvbase] = (unsigned char)(usum * 0.25f);
    out[uvbase + 1] = (unsigned char)(vsum * 0.25f);
}


// ---------------------------------------------------------------- C API (ctypes)
#include <mutex>
struct SpanCtx {
    __fp16 *w_conv1,*b_conv1,*w_cat,*b_cat,*w_topix,*b_topix;
    struct B { __fp16 *c1w,*c1b,*c2w,*c2b,*c3w,*c3b,*aw,*ab; } blk[8];
    __fp16 *u12,*conv1_out,*blk1_out,*blk8_out,*blk8_c1,*p0,*p1,*p2,*p3,*cat_out,*top_out;
    unsigned char *d_nv12, *h_nv12;
    hipStream_t stream;
    std::mutex mtx;
};
static __fp16* load_dev(const char* dir, const char* name, size_t expect) {
    char path[1024]; snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE* f = fopen(path, "rb");
    if (!f) { printf("span: cannot open %s\n", path); return nullptr; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if ((size_t)sz != expect) { printf("span: size mismatch %s (%ld != %zu)\n", name, sz, expect); fclose(f); return nullptr; }
    __fp16* d = nullptr;
    if (hipMalloc(&d, (size_t)sz) != hipSuccess) { fclose(f); return nullptr; }
    std::vector<char> h((size_t)sz);
    if (fread(h.data(), 1, sz, f) != (size_t)sz) { fclose(f); return nullptr; }
    fclose(f);
    if (hipMemcpy(d, h.data(), sz, hipMemcpyHostToDevice) != hipSuccess) return nullptr;
    return d;
}
extern "C" void* span_create(const char* wdir) {
    SpanCtx* c = new SpanCtx();
    bool ok = true;
    ok &= (c->w_conv1 = load_dev(wdir, "sw_conv1.bin", 64*9*16*2)) != nullptr;
    ok &= (c->b_conv1 = load_dev(wdir, "sb_conv1.bin", 64*2)) != nullptr;
    ok &= (c->w_cat = load_dev(wdir, "sw_cat.bin", 64*256*2)) != nullptr;
    ok &= (c->b_cat = load_dev(wdir, "sb_cat.bin", 64*2)) != nullptr;
    ok &= (c->w_topix = load_dev(wdir, "sw_topix.bin", 48*9*64*2)) != nullptr;
    ok &= (c->b_topix = load_dev(wdir, "sb_topix.bin", 48*2)) != nullptr;
    for (int k = 0; k < 8; ++k) {
        char nm[64];
        snprintf(nm, sizeof nm, "sw_b%d_c1.bin", k+1); ok &= (c->blk[k].c1w = load_dev(wdir, nm, 64*9*64*2)) != nullptr;
        snprintf(nm, sizeof nm, "sb_b%d_c1.bin", k+1); ok &= (c->blk[k].c1b = load_dev(wdir, nm, 64*2)) != nullptr;
        snprintf(nm, sizeof nm, "sw_b%d_c2.bin", k+1); ok &= (c->blk[k].c2w = load_dev(wdir, nm, 64*9*64*2)) != nullptr;
        snprintf(nm, sizeof nm, "sb_b%d_c2.bin", k+1); ok &= (c->blk[k].c2b = load_dev(wdir, nm, 64*2)) != nullptr;
        snprintf(nm, sizeof nm, "sw_b%d_c3.bin", k+1); ok &= (c->blk[k].c3w = load_dev(wdir, nm, 64*9*64*2)) != nullptr;
        snprintf(nm, sizeof nm, "sb_b%d_c3.bin", k+1); ok &= (c->blk[k].c3b = load_dev(wdir, nm, 64*2)) != nullptr;
        snprintf(nm, sizeof nm, "sw_b%d_att.bin", k+1); ok &= (c->blk[k].aw = load_dev(wdir, nm, 64*64*2)) != nullptr;
        snprintf(nm, sizeof nm, "sb_b%d_att.bin", k+1); ok &= (c->blk[k].ab = load_dev(wdir, nm, 64*2)) != nullptr;
    }
    const size_t n64 = (size_t)HW * C;
    ok &= hipMalloc(&c->u12, (size_t)HW * 16 * 2) == hipSuccess;
    __fp16** bufs[] = {&c->conv1_out, &c->blk1_out, &c->blk8_out, &c->blk8_c1, &c->p0, &c->p1, &c->p2, &c->p3, &c->cat_out};
    for (__fp16** p : bufs) ok &= hipMalloc(p, n64 * 2) == hipSuccess;
    ok &= hipMalloc(&c->top_out, (size_t)HW * 48 * 2) == hipSuccess;
    ok &= hipMalloc(&c->d_nv12, 5529600) == hipSuccess;
    ok &= hipHostMalloc((void**)&c->h_nv12, 5529600, hipHostMallocDefault) == hipSuccess;
    ok &= hipStreamCreate(&c->stream) == hipSuccess;
    if (!ok) { printf("span_create failed\n"); delete c; return nullptr; }
    return c;
}
extern "C" int span_run(void* vctx, const void* x_dev, void* stream) {
    SpanCtx* c = reinterpret_cast<SpanCtx*>(vctx);
    std::lock_guard<std::mutex> lk(c->mtx);
    hipStream_t s = stream ? reinterpret_cast<hipStream_t>(stream) : c->stream;
    const dim3 grid64(W / PW, H / R);
    const __fp16* x_in = reinterpret_cast<const __fp16*>(x_dev);
    head_unshuffle_k<<<(HW + 255) / 256, 256, 0, s>>>(x_in, c->u12);
    conv3x3_c16_k<<<grid64, 128, 0, s>>>(c->u12, c->w_conv1, c->b_conv1, c->conv1_out);
    __fp16* prev = c->conv1_out;
    for (int k = 0; k < 8; ++k) {
        __fp16* tmpA = (k == 7) ? c->blk8_c1 : c->p0;
        __fp16* tmpB = c->p1;
        __fp16* out = (k == 0) ? c->blk1_out : ((k == 7) ? c->blk8_out : c->p2);
        conv3x3_64_k<true><<<grid64, 128, 0, s>>>(prev, c->blk[k].c1w, c->blk[k].c1b, tmpA);
        conv3x3_64_k<true><<<grid64, 128, 0, s>>>(tmpA, c->blk[k].c2w, c->blk[k].c2b, tmpB);
        fused_c3att_k<<<grid64, 128, 0, s>>>(tmpB, c->blk[k].c3w, c->blk[k].c3b, c->blk[k].aw, c->blk[k].ab, prev, out);
        prev = out;
    }
    conv1x1_cat_k<<<HW / 64, 128, 0, s>>>(c->conv1_out, c->blk8_out, c->blk1_out, c->blk8_c1, c->w_cat, c->b_cat, c->cat_out);
    conv3x3_out48_k<<<grid64, 96, 0, s>>>(c->cat_out, c->w_topix, c->b_topix, c->top_out);
    tail_nv12_k<<<(720 * 1280 + 255) / 256, 256, 0, s>>>(c->top_out, c->d_nv12);
    hipMemcpyAsync(c->h_nv12, c->d_nv12, 5529600, hipMemcpyDeviceToHost, s);
    return (int)hipStreamSynchronize(s);
}
extern "C" const void* span_out_ptr(void* vctx) { return reinterpret_cast<SpanCtx*>(vctx)->h_nv12; }
extern "C" void span_destroy(void* vctx) {
    SpanCtx* c = reinterpret_cast<SpanCtx*>(vctx);
    if (!c) return;
    hipDeviceSynchronize();
    delete c;
}
