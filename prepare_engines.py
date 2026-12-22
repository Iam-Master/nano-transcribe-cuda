"""Build CUDA precompiled PTX kernels and packed weights from Cohere Nano & Silero VAD GGUFs."""
import ctypes
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch


CUDA_SRC = r"""
extern "C" __global__ void prep_fft_windows(
    const short* __restrict__ pcm,
    const long long* __restrict__ starts,
    const int* __restrict__ lens,
    const float* __restrict__ win,  // (400,)
    float* __restrict__ fft_in,     // (B, T_mel, 512)
    float* __restrict__ mel_mask,   // (B, T_mel)
    float* __restrict__ inv_fl,     // (B,)
    float* __restrict__ inv_fl_m1,  // (B,)
    int B,
    int T_mel,
    float pre_emp
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || t >= T_mel) return;
    int ln = lens[b];
    int fl = ln / 160 + 1;
    if (tid == 0) {
        mel_mask[b * T_mel + t] = (t < fl) ? 1.0f : 0.0f;
        if (t == 0) {
            inv_fl[b] = 1.0f / (float)fl;
            inv_fl_m1[b] = (fl > 1) ? (1.0f / (float)(fl - 1)) : 1.0f;
        }
    }
    long long st = starts[b];
    float* out = fft_in + (long long)(b * T_mel + t) * 512;
    for (int m = tid; m < 512; m += 256) {
        float val = 0.0f;
        if (t < fl && m >= 56 && m < 456) {
            int idx = t * 160 - 200 + (m - 56);
            if (idx >= 0 && idx < ln) {
                float cur = (float)pcm[st + idx] * (1.0f / 32768.0f);
                if (idx > 0) {
                    float prev = (float)pcm[st + idx - 1] * (1.0f / 32768.0f);
                    cur = cur - pre_emp * prev;
                }
                val = cur * win[m - 56];
            }
        }
        out[m] = val;
    }
}

extern "C" __global__ void fft_c2_power(
    const float* __restrict__ fft_out, // (B * T_mel, 257, 2)
    float* __restrict__ power,         // (B, 257, T_mel)
    int B,
    int T_mel
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = B * T_mel * 257;
    if (idx >= tot) return;
    int k = idx % 257;
    int bt = idx / 257;
    int b = bt / T_mel;
    int t = bt - b * T_mel;
    float re = fft_out[idx * 2];
    float im = fft_out[idx * 2 + 1];
    power[(b * 257 + k) * T_mel + t] = re * re + im * im;
}

extern "C" __global__ void prep_enc_masks_rope(
    const int* __restrict__ enc_lens,
    const unsigned short* __restrict__ cos_tab, // (512, 48)
    const unsigned short* __restrict__ sin_tab, // (512, 48)
    unsigned short* __restrict__ cos_out,       // (B, T_enc, 48)
    unsigned short* __restrict__ sin_out,       // (B, T_enc, 48)
    unsigned short* __restrict__ valid_mask,    // (B, T_enc)
    int B,
    int T_enc
) {
    int b = blockIdx.y;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || t >= T_enc) return;
    int el = enc_lens[b];
    valid_mask[b * T_enc + t] = (t < el) ? (unsigned short)0x3C00 : (unsigned short)0;
    for (int d = 0; d < 48; ++d) {
        cos_out[(b * T_enc + t) * 48 + d] = cos_tab[t * 48 + d];
        sin_out[(b * T_enc + t) * 48 + d] = sin_tab[t * 48 + d];
    }
}

extern "C" __global__ void gather_enc_pad(
    const unsigned long long* __restrict__ src_ptrs,
    const int* __restrict__ enc_lens,
    unsigned short* __restrict__ dst, // (B, T_enc, 1024)
    int B,
    int T_enc
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long row_elems = (long long)T_enc * 1024;
    long long tot = (long long)B * row_elems;
    if (idx >= tot) return;
    int b = (int)(idx / row_elems);
    long long rem = idx - (long long)b * row_elems;
    int t = (int)(rem >> 10);
    int d = (int)(rem & 1023);
    int el = enc_lens[b];
    if (t < el) {
        const unsigned short* sp = (const unsigned short*)src_ptrs[b];
        dst[idx] = sp[(long long)t * 1024 + d];
    } else {
        dst[idx] = 0;
    }
}

extern "C" __global__ void compact_rows_f16(
    const unsigned short* __restrict__ src,
    const int* __restrict__ indices,
    unsigned short* __restrict__ dst,
    int new_B,
    long long row_elems
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)new_B * row_elems;
    if (idx >= tot) return;
    int b_new = (int)(idx / row_elems);
    long long off = idx - (long long)b_new * row_elems;
    int b_old = indices[b_new];
    dst[idx] = src[(long long)b_old * row_elems + off];
}

extern "C" __global__ void compact_rows_i32_col(
    const int* __restrict__ src, // (rows, old_B)
    const int* __restrict__ indices,
    int* __restrict__ dst,       // (rows, new_B)
    int rows,
    int old_B,
    int new_B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * new_B) return;
    int r = idx / new_B;
    int bn = idx - r * new_B;
    dst[idx] = src[r * old_B + indices[bn]];
}

typedef unsigned short u16;
typedef unsigned int u32;

__device__ __forceinline__ float h2f(u16 h) {
    float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h)); return r;
}
__device__ __forceinline__ u16 f2h(float f) {
    u16 r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r;
}
__device__ __forceinline__ void u32_to_2f(u32 v, float& x, float& y) {
    x = h2f((u16)(v & 0xFFFFu)); y = h2f((u16)(v >> 16));
}
__device__ __forceinline__ signed char f_to_i8(float v) {
    int r = __float2int_rn(v);
    return (signed char)max(-127, min(127, r));
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__device__ __forceinline__ u32 pack_h2(float a, float b) {
    return (u32)f2h(a) | ((u32)f2h(b) << 16);
}
__device__ __forceinline__ u32 add_h2(u32 a, u32 b) {
    u32 r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ u32 pack_bf16_2(float a, float b) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
    return r;
}
__device__ __forceinline__ float ex2_f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + ex2_f(-x * 1.4426950408889634f));
}
__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + ex2_f(-x * 1.4426950408889634f));
}
__device__ __forceinline__ int dp4a_su(int a, u32 b, int c) {
    int r;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ int dp4a_ss(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ void cp_async_16_cg_z(void* smem_ptr, const void* glob_ptr, bool pred) {
    u32 sm = (u32)__cvta_generic_to_shared(smem_ptr);
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm), "l"(glob_ptr), "r"(src_sz));
}
__device__ __forceinline__ void cp_async_16_ca_z(void* smem_ptr, const void* glob_ptr, bool pred) {
    u32 sm = (u32)__cvta_generic_to_shared(smem_ptr);
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm), "l"(glob_ptr), "r"(src_sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void cp_async_wait_1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void mma_s8_m16n8k32(
    int& d0, int& d1, int& d2, int& d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1,
    int c0, int c1, int c2, int c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}
__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, const void* ptr) {
    u32 sm_addr = (u32)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm_addr));
}
__device__ __forceinline__ void ldmatrix_x2(u32& r0, u32& r1, const void* ptr) {
    u32 sm_addr = (u32)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(sm_addr));
}
__device__ __forceinline__ void ldmatrix_x2_trans(u32& r0, u32& r1, const void* ptr) {
    u32 sm_addr = (u32)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(sm_addr));
}

extern "C" __global__ void gather_enc_pack_1024(
    const unsigned long long* __restrict__ src_ptrs,
    const int* __restrict__ enc_lens,
    const int* __restrict__ cu_el,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc
) {
    int b = blockIdx.y;
    int t = blockIdx.x;
    if (t >= enc_lens[b]) return;
    int dst_idx = cu_el[b] + t;
    int tid = threadIdx.x;
    int d = tid * 8;
    const u16* sp = (const u16*)src_ptrs[b];
    uint4 xu = *(const uint4*)(sp + (long long)t * 1024 + d);
    float xf[8];
    u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
    u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xf[i]));
    amax = warp_max(amax);
    __shared__ float sm[4];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float sc = fmaxf(row_max, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(row_max, 1e-6f);
    if (tid == 0) out_sc[dst_idx] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)dst_idx * 1024 + d) = *(uint2*)qv;
}

extern "C" __global__ void gemm_s8_ckv_q8(
    const signed char* __restrict__ A,
    const signed char* __restrict__ B,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ kn_w,
    signed char* __restrict__ ck_i8,
    u16* __restrict__ ck_sc,
    signed char* __restrict__ cv_i8,
    u16* __restrict__ cv_sc,
    float eps,
    int M, int K
) {
    int head_idx = blockIdx.x;
    int n_blk = head_idx * 128;
    int m_blk = blockIdx.y * 64;
    if (m_blk >= M) return;
    int is_k = (head_idx < 8);
    int h = head_idx & 7;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 64;

    __shared__ union {
        struct {
            __align__(16) signed char sm_A[2][64 * 64];
            __align__(16) signed char sm_B[2][128 * 64];
        } s;
        __align__(16) float sm_f[32][128];
    } u;

    int acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    auto load_tile = [&](int stage, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 128 + tid;
            int r = idx >> 2, c16 = (idx & 3) * 16, sw_c = c16 ^ (((r >> 1) & 3) << 4);
            int gm = m_blk + r;
            bool okA = (gm < M && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_A[stage][r * 64 + sw_c], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = s * 128 + tid;
            int r = idx >> 2, c16 = (idx & 3) * 16, sw_c = c16 ^ (((r >> 1) & 3) << 4);
            int gn = n_blk + r;
            bool okB = (gn < 2048 && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_B[stage][r * 64 + sw_c], okB ? (B + (long long)gn * K + k0 + c16) : B, okB);
        }
        cp_async_commit();
    };

    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[2][4], br[8][2];
            int k_off = ks * 32;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15), c16 = k_off + ((lane >> 4) * 16);
                int sw_c = c16 ^ (((r >> 1) & 3) << 4);
                ldmatrix_x4(ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], &u.s.sm_A[stg][r * 64 + sw_c]);
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int r = wn + ni * 8 + (lane & 7), c16 = k_off + (((lane >> 3) & 1) * 16);
                int sw_c = c16 ^ (((r >> 1) & 3) << 4);
                ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_B[stg][r * 64 + sw_c]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni)
                    mma_s8_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                    ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], br[ni][0], br[ni][1],
                                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
        }
        __syncthreads();
    }

    int gid = lane >> 2, tig = lane & 3;
    float cs0[8], cs1[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int gc = n_blk + wn + ni * 8 + tig * 2;
        cs0[ni] = col_sc[gc];
        cs1[ni] = col_sc[gc + 1];
    }

    signed char* out_i8 = is_k ? ck_i8 : cv_i8;
    u16* out_sc = is_k ? ck_sc : cv_sc;
    float kn[4];
    if (is_k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) kn[j] = h2f(kn_w[lane * 4 + j]);
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0_loc = (wid >> 1) * 16 + gid;
        int gr0 = m_blk + wm + mi * 16 + gid;
        int gr1 = gr0 + 8;
        float rsc0 = (gr0 < M) ? row_sc[gr0] : 0.0f;
        float rsc1 = (gr1 < M) ? row_sc[gr1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int lc = wn + ni * 8 + tig * 2;
            u.sm_f[r0_loc][lc]         = (float)acc[mi][ni][0] * rsc0 * cs0[ni];
            u.sm_f[r0_loc][lc + 1]     = (float)acc[mi][ni][1] * rsc0 * cs1[ni];
            u.sm_f[r0_loc + 8][lc]     = (float)acc[mi][ni][2] * rsc1 * cs0[ni];
            u.sm_f[r0_loc + 8][lc + 1] = (float)acc[mi][ni][3] * rsc1 * cs1[ni];
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            int r_sm = wid * 8 + rr;
            int r_half = r_sm >> 4;
            int r_in_half = r_sm & 15;
            int gm = m_blk + r_half * 32 + mi * 16 + r_in_half;
            if (gm < M) {
                float4 fv = *(const float4*)(&u.sm_f[r_sm][lane * 4]);
                float v[4] = {fv.x, fv.y, fv.z, fv.w};
                if (is_k) {
                    float ssq = warp_sum(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
                    float k_inv = rsqrtf(ssq * (1.0f / 128.0f) + eps);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = v[j] * k_inv * kn[j];
                }
                float hm_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                hm_max = warp_max(hm_max);
                float sc = fmaxf(hm_max, 1e-6f) * (1.0f / 127.0f);
                float inv_s = 127.0f / fmaxf(hm_max, 1e-6f);
                signed char qv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) qv[j] = f_to_i8(v[j] * inv_s);
                long long dst_bh = (long long)h * M + gm;
                *(int*)(out_i8 + dst_bh * 128 + lane * 4) = *(int*)qv;
                if (lane == 0) out_sc[dst_bh] = f2h(sc);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void embed_rmsnorm_q_1024(
    const int* __restrict__ tok,
    const u16* __restrict__ emb_w,
    const u16* __restrict__ norm_w,
    const unsigned char* __restrict__ active,
    u16* __restrict__ x_out,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    float eps
) {
    int b = blockIdx.x;
    if (active && !active[b]) return;
    int tid = threadIdx.x;
    int d = tid * 8;
    int t_id = tok[b];
    uint4 xu = *(const uint4*)(emb_w + (long long)t_id * 1024 + d);
    *(uint4*)(x_out + (long long)b * 1024 + d) = xu;
    uint4 wu = *(const uint4*)(norm_w + d);
    float xf[8], wf[8];
    u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
    u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
    u32_to_2f(wu.x, wf[0], wf[1]); u32_to_2f(wu.y, wf[2], wf[3]);
    u32_to_2f(wu.z, wf[4], wf[5]); u32_to_2f(wu.w, wf[6], wf[7]);

    float ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ssq += xf[i] * xf[i];
    ssq = warp_sum(ssq);
    __shared__ float sm[4], sm_max[4];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = ssq;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 1024.0f) + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { xf[i] *= inv_rms * wf[i]; amax = fmaxf(amax, fabsf(xf[i])); }
    amax = warp_max(amax);
    if (lane == 0) sm_max[wid] = amax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    float sc = fmaxf(row_max, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(row_max, 1e-6f);
    if (tid == 0) out_sc[b] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)b * 1024 + d) = *(uint2*)qv;
}

extern "C" __global__ void dec_qkv_rope_kvwrite(
    const int* __restrict__ qkv_i32,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ qn_w,
    const u16* __restrict__ kn_w,
    const u16* __restrict__ cos_tab,
    const u16* __restrict__ sin_tab,
    const int* __restrict__ d_pos,
    const unsigned char* __restrict__ active,
    const int* __restrict__ active_ids,
    u16* __restrict__ q_out,
    signed char* __restrict__ sk,
    u16* __restrict__ sk_sc,
    signed char* __restrict__ sv,
    u16* __restrict__ sv_sc,
    float eps,
    int max_k
) {
    int i = blockIdx.x;
    if (active && !active[i]) return;
    int orig_b = active_ids ? active_ids[i] : i;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = d_pos[0];
    float rsc = row_sc[i];
    const int* base = qkv_i32 + (long long)i * 2048;

    float qv = (float)base[h * 128 + d] * rsc * col_sc[h * 128 + d];
    float q2 = warp_sum(qv * qv);
    __shared__ float sm_q[128], sm_k[128], sm_s[4], sm_sk[4], sm_km[4], sm_vm[4];
    int wid = d >> 5, lane = d & 31;
    if (lane == 0) sm_s[wid] = q2;
    __syncthreads();
    float q_inv = rsqrtf((sm_s[0] + sm_s[1] + sm_s[2] + sm_s[3]) * (1.0f / 128.0f) + eps);
    sm_q[d] = qv * q_inv * h2f(qn_w[d]);
    __syncthreads();

    int dp = (d < 64) ? d : (d - 64);
    float c = h2f(cos_tab[pos * 64 + dp]);
    float s = h2f(sin_tab[pos * 64 + dp]);
    float qr = (d < 64) ? (sm_q[d] * c - sm_q[d + 64] * s) : (sm_q[d] * c + sm_q[d - 64] * s);
    q_out[(i * 8 + h) * 128 + d] = f2h(qr);

    if (h < 4) {
        float kv = (float)base[1024 + h * 128 + d] * rsc * col_sc[1024 + h * 128 + d];
        float vv = (float)base[1536 + h * 128 + d] * rsc * col_sc[1536 + h * 128 + d];
        float k2 = warp_sum(kv * kv);
        if (lane == 0) sm_sk[wid] = k2;
        __syncthreads();
        float k_inv = rsqrtf((sm_sk[0] + sm_sk[1] + sm_sk[2] + sm_sk[3]) * (1.0f / 128.0f) + eps);
        sm_k[d] = kv * k_inv * h2f(kn_w[d]);
        __syncthreads();
        float kr = (d < 64) ? (sm_k[d] * c - sm_k[d + 64] * s) : (sm_k[d] * c + sm_k[d - 64] * s);
        float km = warp_max(fabsf(kr)), vm = warp_max(fabsf(vv));
        if (lane == 0) { sm_km[wid] = km; sm_vm[wid] = vm; }
        __syncthreads();
        float kmax = fmaxf(fmaxf(fmaxf(sm_km[0], sm_km[1]), fmaxf(sm_km[2], sm_km[3])), 1e-6f);
        float vmax = fmaxf(fmaxf(fmaxf(sm_vm[0], sm_vm[1]), fmaxf(sm_vm[2], sm_vm[3])), 1e-6f);
        long long bh_pos = (long long)(orig_b * 4 + h) * max_k + pos;
        sk[bh_pos * 128 + d] = f_to_i8(kr * (127.0f / kmax));
        sv[bh_pos * 128 + d] = f_to_i8(vv * (127.0f / vmax));
        if (d == 0) {
            sk_sc[bh_pos] = f2h(kmax * (1.0f / 127.0f));
            sv_sc[bh_pos] = f2h(vmax * (1.0f / 127.0f));
        }
    }
}

extern "C" __global__ void self_attn_gqa_q8(
    const u16* __restrict__ q,
    const signed char* __restrict__ sk,
    const u16* __restrict__ sk_sc,
    const signed char* __restrict__ sv,
    const u16* __restrict__ sv_sc,
    const int* __restrict__ d_pos,
    const unsigned char* __restrict__ active,
    const int* __restrict__ active_ids,
    u16* __restrict__ out,
    int max_k
) {
    int i = blockIdx.x;
    if (active && !active[i]) return;
    int orig_b = active_ids ? active_ids[i] : i;
    int kvh = blockIdx.y;
    int slen = __ldg(d_pos) + 1;
    int tid = threadIdx.x, hw = tid >> 4, lane = tid & 15, d_off = lane * 8;
    unsigned mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;

    uint4 qu0 = *(const uint4*)(q + (i * 8 + 2 * kvh) * 128 + d_off);
    uint4 qu1 = *(const uint4*)(q + (i * 8 + 2 * kvh + 1) * 128 + d_off);
    float q0f[8], q1f[8];
    u32_to_2f(qu0.x, q0f[0], q0f[1]); u32_to_2f(qu0.y, q0f[2], q0f[3]);
    u32_to_2f(qu0.z, q0f[4], q0f[5]); u32_to_2f(qu0.w, q0f[6], q0f[7]);
    u32_to_2f(qu1.x, q1f[0], q1f[1]); u32_to_2f(qu1.y, q1f[2], q1f[3]);
    u32_to_2f(qu1.z, q1f[4], q1f[5]); u32_to_2f(qu1.w, q1f[6], q1f[7]);

    long long bh_k = (long long)(orig_b * 4 + kvh) * max_k;
    const signed char* sk_bh = sk + bh_k * 128 + d_off;
    const signed char* sv_bh = sv + bh_k * 128 + d_off;
    const u16* sks_bh = sk_sc + bh_k;
    const u16* svs_bh = sv_sc + bh_k;

    float m0 = -1e30f, l0 = 0.0f, a0[8] = {0};
    float m1 = -1e30f, l1 = 0.0f, a1[8] = {0};

    for (int t = hw; t < slen; t += 8) {
        long long toff = (long long)t * 128;
        int2 ku = *(const int2*)(sk_bh + toff);
        int2 vu = *(const int2*)(sv_bh + toff);
        float k_sc = h2f(__ldg(&sks_bh[t])) * 1.4426950408889634f;
        float v_sc = h2f(__ldg(&svs_bh[t]));
        float kx[8] = {
            (float)(signed char)ku.x, (float)(signed char)(ku.x >> 8), (float)(signed char)(ku.x >> 16), (float)(signed char)(ku.x >> 24),
            (float)(signed char)ku.y, (float)(signed char)(ku.y >> 8), (float)(signed char)(ku.y >> 16), (float)(signed char)(ku.y >> 24)
        };
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { d0 += q0f[j] * kx[j]; d1 += q1f[j] * kx[j]; }
        d0 *= k_sc; d1 *= k_sc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(mask, d0, off);
            d1 += __shfl_xor_sync(mask, d1, off);
        }
        float mn0 = fmaxf(m0, d0), al0 = ex2_f(m0 - mn0), p0 = ex2_f(d0 - mn0);
        l0 = l0 * al0 + p0; m0 = mn0;
        float mn1 = fmaxf(m1, d1), al1 = ex2_f(m1 - mn1), p1 = ex2_f(d1 - mn1);
        l1 = l1 * al1 + p1; m1 = mn1;
        float pv0 = p0 * v_sc, pv1 = p1 * v_sc;
        float vx[8] = {
            (float)(signed char)vu.x, (float)(signed char)(vu.x >> 8), (float)(signed char)(vu.x >> 16), (float)(signed char)(vu.x >> 24),
            (float)(signed char)vu.y, (float)(signed char)(vu.y >> 8), (float)(signed char)(vu.y >> 16), (float)(signed char)(vu.y >> 24)
        };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0[j] = a0[j] * al0 + pv0 * vx[j];
            a1[j] = a1[j] * al1 + pv1 * vx[j];
        }
    }

    __shared__ float sm_m[2][8], sm_l[2][8], sm_a[2][8][128];
    if (lane == 0) { sm_m[0][hw] = m0; sm_l[0][hw] = l0; sm_m[1][hw] = m1; sm_l[1][hw] = l1; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) { sm_a[0][hw][d_off + j] = a0[j]; sm_a[1][hw][d_off + j] = a1[j]; }
    __syncthreads();

    for (int qid = 0; qid < 2; ++qid) {
        float mmax = sm_m[qid][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mmax = fmaxf(mmax, sm_m[qid][w]);
        float sl = 0.0f, sa = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float lw = sm_l[qid][w];
            if (lw > 0.0f) {
                float sc = ex2_f(sm_m[qid][w] - mmax);
                sl += lw * sc; sa += sm_a[qid][w][tid] * sc;
            }
        }
        out[(i * 8 + 2 * kvh + qid) * 128 + tid] = f2h(sl > 0.0f ? (sa / sl) : 0.0f);
    }
}

extern "C" __global__ void quant_1024(
    const u16* __restrict__ x,
    const unsigned char* __restrict__ active,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc
) {
    int b = blockIdx.x;
    if (active && !active[b]) return;
    int tid = threadIdx.x;
    int d = tid * 8;
    uint4 xu = *(const uint4*)(x + (long long)b * 1024 + d);
    float xf[8];
    u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
    u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xf[i]));
    amax = warp_max(amax);
    __shared__ float sm[4];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float sc = fmaxf(row_max, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(row_max, 1e-6f);
    if (tid == 0) out_sc[b] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)b * 1024 + d) = *(uint2*)qv;
}

extern "C" __global__ void i32_res_rmsnorm_q_1024(
    const int* __restrict__ in_i32,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ norm_w,
    const unsigned char* __restrict__ active,
    u16* __restrict__ x_res,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    float eps
) {
    int b = blockIdx.x;
    if (active && !active[b]) return;
    int tid = threadIdx.x;
    int d = tid * 8;
    float rsc = row_sc[b];
    const int* ip = in_i32 + (long long)b * 1024 + d;
    int4 iv0 = *(const int4*)(ip);
    int4 iv1 = *(const int4*)(ip + 4);
    float4 cs0 = *(const float4*)(col_sc + d);
    float4 cs1 = *(const float4*)(col_sc + d + 4);
    uint4 xu = *(const uint4*)(x_res + (long long)b * 1024 + d);
    uint4 wu = *(const uint4*)(norm_w + d);
    float xf[8], wf[8];
    u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
    u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
    u32_to_2f(wu.x, wf[0], wf[1]); u32_to_2f(wu.y, wf[2], wf[3]);
    u32_to_2f(wu.z, wf[4], wf[5]); u32_to_2f(wu.w, wf[6], wf[7]);

    xf[0] += (float)iv0.x * rsc * cs0.x; xf[1] += (float)iv0.y * rsc * cs0.y;
    xf[2] += (float)iv0.z * rsc * cs0.z; xf[3] += (float)iv0.w * rsc * cs0.w;
    xf[4] += (float)iv1.x * rsc * cs1.x; xf[5] += (float)iv1.y * rsc * cs1.y;
    xf[6] += (float)iv1.z * rsc * cs1.z; xf[7] += (float)iv1.w * rsc * cs1.w;

    u16 xh[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) xh[i] = f2h(xf[i]);
    *(uint4*)(x_res + (long long)b * 1024 + d) = *(uint4*)xh;

    float ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ssq += xf[i] * xf[i];
    ssq = warp_sum(ssq);
    __shared__ float sm[4], sm_max[4];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = ssq;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 1024.0f) + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { xf[i] *= inv_rms * wf[i]; amax = fmaxf(amax, fabsf(xf[i])); }
    amax = warp_max(amax);
    if (lane == 0) sm_max[wid] = amax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    float sc = fmaxf(row_max, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(row_max, 1e-6f);
    if (tid == 0) out_sc[b] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)b * 1024 + d) = *(uint2*)qv;
}

extern "C" __global__ void f16_rmsnorm_q_1024(
    const u16* __restrict__ x_in,
    const u16* __restrict__ norm_w,
    const unsigned char* __restrict__ active,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    float eps
) {
    int b = blockIdx.x;
    if (active && !active[b]) return;
    int tid = threadIdx.x;
    int d = tid * 8;
    uint4 xu = *(const uint4*)(x_in + (long long)b * 1024 + d);
    uint4 wu = *(const uint4*)(norm_w + d);
    float xf[8], wf[8];
    u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
    u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
    u32_to_2f(wu.x, wf[0], wf[1]); u32_to_2f(wu.y, wf[2], wf[3]);
    u32_to_2f(wu.z, wf[4], wf[5]); u32_to_2f(wu.w, wf[6], wf[7]);

    float ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ssq += xf[i] * xf[i];
    ssq = warp_sum(ssq);
    __shared__ float sm[4], sm_max[4];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = ssq;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 1024.0f) + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { xf[i] *= inv_rms * wf[i]; amax = fmaxf(amax, fabsf(xf[i])); }
    amax = warp_max(amax);
    if (lane == 0) sm_max[wid] = amax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
    float sc = fmaxf(row_max, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(row_max, 1e-6f);
    if (tid == 0) out_sc[b] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)b * 1024 + d) = *(uint2*)qv;
}

extern "C" __global__ void dec_cq_norm_1024(
    const int* __restrict__ cq_i32,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ qn_w,
    const unsigned char* __restrict__ active,
    u16* __restrict__ cq_out,
    float eps
) {
    int b = blockIdx.x;
    if (active && !active[b]) return;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int idx = (b * 8 + h) * 128 + d;
    float qv = (float)cq_i32[idx] * row_sc[b] * col_sc[h * 128 + d];
    float q2 = warp_sum(qv * qv);
    __shared__ float sm[4];
    int wid = d >> 5, lane = d & 31;
    if (lane == 0) sm[wid] = q2;
    __syncthreads();
    float q_inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    cq_out[idx] = f2h(qv * q_inv * h2f(qn_w[d]));
}

extern "C" __global__ __launch_bounds__(128, 4) void cross_attn_q8_dp4a(
    const u16* __restrict__ q,
    const signed char* __restrict__ ck_i8,
    const u16* __restrict__ ck_sc,
    const signed char* __restrict__ cv_i8,
    const u16* __restrict__ cv_sc,
    const int* __restrict__ enc_starts,
    const int* __restrict__ enc_lens,
    const unsigned char* __restrict__ active,
    const int* __restrict__ active_ids,
    u16* __restrict__ out,
    int M_real
) {
    int i = blockIdx.x;
    if (active && !active[i]) return;
    int orig_b = active_ids ? active_ids[i] : i;
    int h = blockIdx.y;
    int start_t = enc_starts[orig_b], el = enc_lens[orig_b];
    int tid = threadIdx.x, qw = tid >> 3, lane = tid & 7, d_off = lane * 16;
    unsigned mask = 0xFFu << (((tid & 31) >> 3) * 8);

    uint4 q0 = *(const uint4*)(q + (i * 8 + h) * 128 + d_off);
    uint4 q1 = *(const uint4*)(q + (i * 8 + h) * 128 + d_off + 8);
    float qf[16];
    u32_to_2f(q0.x, qf[0], qf[1]);   u32_to_2f(q0.y, qf[2], qf[3]);
    u32_to_2f(q0.z, qf[4], qf[5]);   u32_to_2f(q0.w, qf[6], qf[7]);
    u32_to_2f(q1.x, qf[8], qf[9]);   u32_to_2f(q1.y, qf[10], qf[11]);
    u32_to_2f(q1.z, qf[12], qf[13]); u32_to_2f(q1.w, qf[14], qf[15]);
    float qg_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) qg_max = fmaxf(qg_max, fabsf(qf[j]));
    qg_max = fmaxf(qg_max, __shfl_xor_sync(mask, qg_max, 4));
    qg_max = fmaxf(qg_max, __shfl_xor_sync(mask, qg_max, 2));
    qg_max = fmaxf(qg_max, __shfl_xor_sync(mask, qg_max, 1));
    float q_sc_log2 = (fmaxf(qg_max, 1e-6f) * (1.0f / 127.0f)) * 1.4426950408889634f;
    float q_inv = 127.0f / fmaxf(qg_max, 1e-6f);
    signed char qs[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) qs[j] = f_to_i8(qf[j] * q_inv);
    int qp0 = *(const int*)(qs + 0), qp1 = *(const int*)(qs + 4);
    int qp2 = *(const int*)(qs + 8), qp3 = *(const int*)(qs + 12);

    long long bh_t = (long long)h * M_real + start_t;
    const signed char* ck_bh = ck_i8 + bh_t * 128 + d_off;
    const signed char* cv_bh = cv_i8 + bh_t * 128 + d_off;
    const u16* cks_bh = ck_sc + bh_t;
    const u16* cvs_bh = cv_sc + bh_t;

    float m_val = -1e30f, l_val = 0.0f, acc[16] = {0};
    auto dot_k = [&](int t) -> float {
        uint4 pk = *(const uint4*)(ck_bh + (long long)t * 128);
        int idot = dp4a_ss(qp0, (int)pk.x, dp4a_ss(qp1, (int)pk.y, dp4a_ss(qp2, (int)pk.z, dp4a_ss(qp3, (int)pk.w, 0))));
        idot += __shfl_xor_sync(mask, idot, 4);
        idot += __shfl_xor_sync(mask, idot, 2);
        idot += __shfl_xor_sync(mask, idot, 1);
        return (float)idot * (h2f(__ldg(&cks_bh[t])) * q_sc_log2);
    };
    auto accum_v = [&](u32 w0, u32 w1, u32 w2, u32 w3, float pv_sc) {
        u32 pw[4] = {w0, w1, w2, w3};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int word = (int)pw[w];
            acc[w * 4 + 0] += pv_sc * (float)(signed char)word;
            acc[w * 4 + 1] += pv_sc * (float)(signed char)(word >> 8);
            acc[w * 4 + 2] += pv_sc * (float)(signed char)(word >> 16);
            acc[w * 4 + 3] += pv_sc * (float)(signed char)(word >> 24);
        }
    };

    int t = qw;
    for (; t + 48 < el; t += 64) {
        float d0 = dot_k(t), d1 = dot_k(t + 16), d2 = dot_k(t + 32), d3 = dot_k(t + 48);
        uint4 pv0 = *(const uint4*)(cv_bh + (long long)t * 128);
        uint4 pv1 = *(const uint4*)(cv_bh + (long long)(t + 16) * 128);
        uint4 pv2 = *(const uint4*)(cv_bh + (long long)(t + 32) * 128);
        uint4 pv3 = *(const uint4*)(cv_bh + (long long)(t + 48) * 128);
        float mn = fmaxf(m_val, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
        float al = ex2_f(m_val - mn); m_val = mn;
        float p0 = ex2_f(d0 - mn), p1 = ex2_f(d1 - mn), p2 = ex2_f(d2 - mn), p3 = ex2_f(d3 - mn);
        l_val = l_val * al + (p0 + p1 + p2 + p3);
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] *= al;
        accum_v(pv0.x, pv0.y, pv0.z, pv0.w, p0 * h2f(__ldg(&cvs_bh[t])));
        accum_v(pv1.x, pv1.y, pv1.z, pv1.w, p1 * h2f(__ldg(&cvs_bh[t + 16])));
        accum_v(pv2.x, pv2.y, pv2.z, pv2.w, p2 * h2f(__ldg(&cvs_bh[t + 32])));
        accum_v(pv3.x, pv3.y, pv3.z, pv3.w, p3 * h2f(__ldg(&cvs_bh[t + 48])));
    }
    for (; t < el; t += 16) {
        float dpart = dot_k(t);
        uint4 pv = *(const uint4*)(cv_bh + (long long)t * 128);
        float mn = fmaxf(m_val, dpart), al = ex2_f(m_val - mn), p = ex2_f(dpart - mn);
        l_val = l_val * al + p; m_val = mn;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] *= al;
        accum_v(pv.x, pv.y, pv.z, pv.w, p * h2f(__ldg(&cvs_bh[t])));
    }

    __shared__ float sm_m[16], sm_l[16], sm_acc[16][128];
    if (lane == 0) { sm_m[qw] = m_val; sm_l[qw] = l_val; }
    #pragma unroll
    for (int j = 0; j < 16; ++j) sm_acc[qw][d_off + j] = acc[j];
    __syncthreads();

    float m_max = sm_m[0];
    #pragma unroll
    for (int w = 1; w < 16; ++w) m_max = fmaxf(m_max, sm_m[w]);
    float sum_l = 0.0f, sum_a = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        float lw = sm_l[w];
        if (lw > 0.0f) {
            float sc = ex2_f(sm_m[w] - m_max);
            sum_l += lw * sc;
            sum_a += sm_acc[w][tid] * sc;
        }
    }
    out[(i * 8 + h) * 128 + tid] = f2h(sum_l > 0.0f ? (sum_a / sum_l) : 0.0f);
}

extern "C" __global__ void dec_i32_swiglu_q_3072_g64(
    const int* __restrict__ in_i32,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const unsigned char* __restrict__ active,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int stride_M
) {
    int b = blockIdx.x;
    if (active && !active[b]) return;
    int tid = threadIdx.x;
    int c = tid * 8;
    float rsc = row_sc[b];
    const int* inp = in_i32 + (long long)b * 6144;
    int4 g0 = *(const int4*)(inp + c);
    int4 g1 = *(const int4*)(inp + c + 4);
    int4 u0 = *(const int4*)(inp + 3072 + c);
    int4 u1 = *(const int4*)(inp + 3072 + c + 4);
    float4 gc0 = __ldg((const float4*)(col_sc + c));
    float4 gc1 = __ldg((const float4*)(col_sc + c + 4));
    float4 uc0 = __ldg((const float4*)(col_sc + 3072 + c));
    float4 uc1 = __ldg((const float4*)(col_sc + 3072 + c + 4));

    float xf[8];
    xf[0] = fast_silu((float)g0.x * rsc * gc0.x) * ((float)u0.x * rsc * uc0.x);
    xf[1] = fast_silu((float)g0.y * rsc * gc0.y) * ((float)u0.y * rsc * uc0.y);
    xf[2] = fast_silu((float)g0.z * rsc * gc0.z) * ((float)u0.z * rsc * uc0.z);
    xf[3] = fast_silu((float)g0.w * rsc * gc0.w) * ((float)u0.w * rsc * uc0.w);
    xf[4] = fast_silu((float)g1.x * rsc * gc1.x) * ((float)u1.x * rsc * uc1.x);
    xf[5] = fast_silu((float)g1.y * rsc * gc1.y) * ((float)u1.y * rsc * uc1.y);
    xf[6] = fast_silu((float)g1.z * rsc * gc1.z) * ((float)u1.z * rsc * uc1.z);
    xf[7] = fast_silu((float)g1.w * rsc * gc1.w) * ((float)u1.w * rsc * uc1.w);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xf[i]));
    unsigned qmask = 0xFFu << (((tid & 31) >> 3) * 8);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    float row_max = fmaxf(amax, 1e-6f);
    float sc = row_max * (1.0f / 127.0f);
    float inv_sc = 127.0f / row_max;
    if ((tid & 7) == 0) out_sc[(long long)(tid >> 3) * stride_M + b] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)b * 3072 + c) = *(uint2*)qv;
}

extern "C" __global__ void dec_logits_argmax(
    const int* __restrict__ logits_i32,
    const float* __restrict__ col_sc,
    const int* __restrict__ d_pos,
    unsigned char* __restrict__ active,
    const int* __restrict__ active_ids,
    int* __restrict__ tok_next,
    int* __restrict__ seq_out,
    int* __restrict__ n_act_ptr,
    int B_orig,
    int eos_id
) {
    int i = blockIdx.x;
    int tid = threadIdx.x;
    int orig_b = active_ids ? active_ids[i] : i;
    if (!active[i]) {
        if (tid == 0) {
            int pos = d_pos[0];
            seq_out[(long long)(pos + 1) * B_orig + orig_b] = eos_id;
        }
        return;
    }
    const int* row = logits_i32 + (long long)i * 16384;
    float best_v = -1e30f;
    int best_i = 0;
    for (int c = tid * 4; c < 16384; c += 256 * 4) {
        int4 iv = *(const int4*)(row + c);
        float4 cs = *(const float4*)(col_sc + c);
        float v0 = (float)iv.x * cs.x; if (v0 > best_v) { best_v = v0; best_i = c; }
        float v1 = (float)iv.y * cs.y; if (v1 > best_v) { best_v = v1; best_i = c + 1; }
        float v2 = (float)iv.z * cs.z; if (v2 > best_v) { best_v = v2; best_i = c + 2; }
        float v3 = (float)iv.w * cs.w; if (v3 > best_v) { best_v = v3; best_i = c + 3; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0]; int bi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) { bv = sm_v[w]; bi = sm_i[w]; }
        }
        tok_next[i] = bi;
        int pos = d_pos[0];
        seq_out[(long long)(pos + 1) * B_orig + orig_b] = bi;
        if (bi == eos_id) {
            active[i] = 0;
        } else {
            atomicAdd(n_act_ptr, 1);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void dec_gemm_i8_i32_128x64(
    const signed char* __restrict__ A, const signed char* __restrict__ B, int* __restrict__ C,
    int M, int K, int N
) {
    int n_blk = blockIdx.x * 64, m_blk = blockIdx.y * 128;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    __shared__ __align__(16) signed char sm_A[2][128 * 64], sm_B[2][64 * 64];
    int acc[2][4][4] = {{{0}}};
    auto load_tile = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 256 + tid, r = idx >> 2, c16 = (idx & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r;
            bool okA = (gm < M && (k0 + c16) < K);
            cp_async_16_cg_z(&sm_A[stg][r * 64 + sw], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        }
        {
            int r = tid >> 2, c16 = (tid & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gn = n_blk + r;
            bool okB = (gn < N && (k0 + c16) < K);
            cp_async_16_cg_z(&sm_B[stg][r * 64 + sw], okB ? (B + (long long)gn * K + k0 + c16) : B, okB);
        }
        cp_async_commit();
    };
    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[2][4], br[4][2]; int ko = ks * 32;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15), c16 = ko + ((lane >> 4) * 16);
                ldmatrix_x4(ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], &sm_A[stg][r * 64 + (c16 ^ (((r >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                ldmatrix_x2(br[ni][0], br[ni][1], &sm_B[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                    ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], br[ni][0], br[ni][1],
                                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gr0 = m_blk + wm + mi * 16 + gid, gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gc = n_blk + wn + ni * 8 + tig * 2;
            if (gc < N) {
                if (gr0 < M) *(int2*)(C + (long long)gr0 * N + gc) = make_int2(acc[mi][ni][0], acc[mi][ni][1]);
                if (gr1 < M) *(int2*)(C + (long long)gr1 * N + gc) = make_int2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void dec_gemm_i8_i32_64x64(
    const signed char* __restrict__ A, const signed char* __restrict__ B, int* __restrict__ C,
    int M, int K, int N
) {
    int n_blk = blockIdx.x * 64, m_blk = blockIdx.y * 64;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    __shared__ __align__(16) signed char sm_A[2][64 * 64], sm_B[2][64 * 64];
    int acc[4][4] = {{0}};
    auto load_tile = [&](int stg, int k0) {
        int r = tid >> 2, c16 = (tid & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r, gn = n_blk + r;
        bool okK = ((k0 + c16) < K);
        cp_async_16_cg_z(&sm_A[stg][r * 64 + sw], (gm < M && okK) ? (A + (long long)gm * K + k0 + c16) : A, gm < M && okK);
        cp_async_16_cg_z(&sm_B[stg][r * 64 + sw], (gn < N && okK) ? (B + (long long)gn * K + k0 + c16) : B, gn < N && okK);
        cp_async_commit();
    };
    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[4], br[4][2]; int ko = ks * 32;
            int r = wm + (lane & 15), c16 = ko + ((lane >> 4) * 16);
            ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &sm_A[stg][r * 64 + (c16 ^ (((r >> 1) & 3) << 4))]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                ldmatrix_x2(br[ni][0], br[ni][1], &sm_B[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                mma_s8_m16n8k32(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1],
                                acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
        }
        __syncthreads();
    }
    int gr0 = m_blk + wm + gid, gr1 = gr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gc = n_blk + wn + ni * 8 + tig * 2;
        if (gc < N) {
            if (gr0 < M) *(int2*)(C + (long long)gr0 * N + gc) = make_int2(acc[ni][0], acc[ni][1]);
            if (gr1 < M) *(int2*)(C + (long long)gr1 * N + gc) = make_int2(acc[ni][2], acc[ni][3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void dec_ffn_gu_swiglu_q_128x64(
    const signed char* __restrict__ A, const signed char* __restrict__ B_gu,
    const float* __restrict__ row_sc, const float* __restrict__ col_sc,
    const unsigned char* __restrict__ active,
    signed char* __restrict__ out_i8, float* __restrict__ out_sc,
    int M, int K, int N_half
) {
    int n_blk = blockIdx.x * 64, m_blk = blockIdx.y * 128;
    if (m_blk >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    __shared__ union {
        struct { __align__(16) signed char sm_A[2][128 * 64], sm_Bg[2][64 * 64], sm_Bu[2][64 * 64]; } s;
        __align__(16) float sm_C[64][72];
    } u;
    int tg[2][4][4] = {{{0}}}, tu[2][4][4] = {{{0}}};
    auto load_tile = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 256 + tid, r = idx >> 2, c16 = (idx & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r;
            bool okA = (gm < M && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_A[stg][r * 64 + sw], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        }
        {
            int r = tid >> 2, c16 = (tid & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gn = n_blk + r;
            bool okB = (gn < N_half && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_Bg[stg][r * 64 + sw], okB ? (B_gu + (long long)gn * K + k0 + c16) : B_gu, okB);
            cp_async_16_cg_z(&u.s.sm_Bu[stg][r * 64 + sw], okB ? (B_gu + (long long)(N_half + gn) * K + k0 + c16) : B_gu, okB);
        }
        cp_async_commit();
    };
    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                u32 ar[4], br[4][2]; int ko = ks * 32;
                int r = wm + mi * 16 + (lane & 15), c16 = ko + ((lane >> 4) * 16);
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &u.s.sm_A[stg][r * 64 + (c16 ^ (((r >> 1) & 3) << 4))]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                    ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_Bg[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(tg[mi][ni][0], tg[mi][ni][1], tg[mi][ni][2], tg[mi][ni][3],
                                    ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1],
                                    tg[mi][ni][0], tg[mi][ni][1], tg[mi][ni][2], tg[mi][ni][3]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                    ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_Bu[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(tu[mi][ni][0], tu[mi][ni][1], tu[mi][ni][2], tu[mi][ni][3],
                                    ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1],
                                    tu[mi][ni][0], tu[mi][ni][1], tu[mi][ni][2], tu[mi][ni][3]);
            }
        }
        __syncthreads();
    }
    int r_base = tid >> 3, glane = tid & 7, c = glane * 8;
    unsigned qmask = 0xFFu << (((tid & 31) >> 3) * 8);
    int lr0 = (wid >> 1) * 16 + gid;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gr0 = m_blk + (wid >> 1) * 32 + mi * 16 + gid, gr1 = gr0 + 8;
        float r0 = (gr0 < M) ? __ldg(&row_sc[gr0]) : 0.0f, r1 = (gr1 < M) ? __ldg(&row_sc[gr1]) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int lc = wn + ni * 8 + tig * 2, gc = n_blk + lc;
            float2 cg = __ldg((const float2*)(col_sc + gc)), cu = __ldg((const float2*)(col_sc + N_half + gc));
            u.sm_C[lr0][lc]         = fast_silu((float)tg[mi][ni][0] * r0 * cg.x) * ((float)tu[mi][ni][0] * r0 * cu.x);
            u.sm_C[lr0][lc + 1]     = fast_silu((float)tg[mi][ni][1] * r0 * cg.y) * ((float)tu[mi][ni][1] * r0 * cu.y);
            u.sm_C[lr0 + 8][lc]     = fast_silu((float)tg[mi][ni][2] * r1 * cg.x) * ((float)tu[mi][ni][2] * r1 * cu.x);
            u.sm_C[lr0 + 8][lc + 1] = fast_silu((float)tg[mi][ni][3] * r1 * cg.y) * ((float)tu[mi][ni][3] * r1 * cu.y);
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sm = pass * 32 + r_base, gr = m_blk + (r_sm >> 4) * 32 + mi * 16 + (r_sm & 15);
            if (gr < M && (!active || active[gr])) {
                float4 f0 = *(const float4*)(&u.sm_C[r_sm][c]), f1 = *(const float4*)(&u.sm_C[r_sm][c + 4]);
                float xf[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w}, amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xf[i]));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
                float row_max = fmaxf(amax, 1e-6f);
                float sc = row_max * (1.0f / 127.0f), inv = 127.0f / row_max;
                if (glane == 0) out_sc[(long long)blockIdx.x * M + gr] = sc;
                signed char qv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv);
                *(uint2*)(out_i8 + (long long)gr * N_half + n_blk + c) = *(uint2*)qv;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void dec_ffn_gu_swiglu_q_64x64(
    const signed char* __restrict__ A, const signed char* __restrict__ B_gu,
    const float* __restrict__ row_sc, const float* __restrict__ col_sc,
    const unsigned char* __restrict__ active,
    signed char* __restrict__ out_i8, float* __restrict__ out_sc,
    int M, int K, int N_half
) {
    int n_blk = blockIdx.x * 64, m_blk = blockIdx.y * 64;
    if (m_blk >= M) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    __shared__ union {
        struct { __align__(16) signed char sm_A[2][64 * 64], sm_Bg[2][64 * 64], sm_Bu[2][64 * 64]; } s;
        __align__(16) float sm_C[64][72];
    } u;
    int tg[4][4] = {{0}}, tu[4][4] = {{0}};
    auto load_tile = [&](int stg, int k0) {
        int r = tid >> 2, c16 = (tid & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r, gn = n_blk + r;
        bool okK = ((k0 + c16) < K);
        cp_async_16_cg_z(&u.s.sm_A[stg][r * 64 + sw],  (gm < M && okK) ? (A + (long long)gm * K + k0 + c16) : A, gm < M && okK);
        cp_async_16_cg_z(&u.s.sm_Bg[stg][r * 64 + sw], (gn < N_half && okK) ? (B_gu + (long long)gn * K + k0 + c16) : B_gu, gn < N_half && okK);
        cp_async_16_cg_z(&u.s.sm_Bu[stg][r * 64 + sw], (gn < N_half && okK) ? (B_gu + (long long)(N_half + gn) * K + k0 + c16) : B_gu, gn < N_half && okK);
        cp_async_commit();
    };
    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[4], bg[4][2], bu[4][2]; int ko = ks * 32;
            int r = wm + (lane & 15), c16 = ko + ((lane >> 4) * 16);
            ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &u.s.sm_A[stg][r * 64 + (c16 ^ (((r >> 1) & 3) << 4))]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                ldmatrix_x2(bg[ni][0], bg[ni][1], &u.s.sm_Bg[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
                ldmatrix_x2(bu[ni][0], bu[ni][1], &u.s.sm_Bu[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_s8_m16n8k32(tg[ni][0], tg[ni][1], tg[ni][2], tg[ni][3], ar[0], ar[1], ar[2], ar[3], bg[ni][0], bg[ni][1], tg[ni][0], tg[ni][1], tg[ni][2], tg[ni][3]);
                mma_s8_m16n8k32(tu[ni][0], tu[ni][1], tu[ni][2], tu[ni][3], ar[0], ar[1], ar[2], ar[3], bu[ni][0], bu[ni][1], tu[ni][0], tu[ni][1], tu[ni][2], tu[ni][3]);
            }
        }
        __syncthreads();
    }
    int lr0 = wm + gid, gr0 = m_blk + lr0, gr1 = gr0 + 8;
    float r0 = (gr0 < M) ? __ldg(&row_sc[gr0]) : 0.0f, r1 = (gr1 < M) ? __ldg(&row_sc[gr1]) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int lc = wn + ni * 8 + tig * 2, gc = n_blk + lc;
        float2 cg = __ldg((const float2*)(col_sc + gc)), cu = __ldg((const float2*)(col_sc + N_half + gc));
        u.sm_C[lr0][lc]       = fast_silu((float)tg[ni][0] * r0 * cg.x) * ((float)tu[ni][0] * r0 * cu.x);
        u.sm_C[lr0][lc + 1]   = fast_silu((float)tg[ni][1] * r0 * cg.y) * ((float)tu[ni][1] * r0 * cu.y);
        u.sm_C[lr0 + 8][lc]   = fast_silu((float)tg[ni][2] * r1 * cg.x) * ((float)tu[ni][2] * r1 * cu.x);
        u.sm_C[lr0 + 8][lc + 1] = fast_silu((float)tg[ni][3] * r1 * cg.y) * ((float)tu[ni][3] * r1 * cu.y);
    }
    __syncthreads();
    int r_base = tid >> 3, glane = tid & 7, c = glane * 8;
    unsigned qmask = 0xFFu << (((tid & 31) >> 3) * 8);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = pass * 32 + r_base, gr = m_blk + r;
        if (gr < M && (!active || active[gr])) {
            float4 f0 = *(const float4*)(&u.sm_C[r][c]), f1 = *(const float4*)(&u.sm_C[r][c + 4]);
            float xf[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w}, amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xf[i]));
            amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
            float row_max = fmaxf(amax, 1e-6f);
            float sc = row_max * (1.0f / 127.0f), inv = 127.0f / row_max;
            if (glane == 0) out_sc[(long long)blockIdx.x * M + gr] = sc;
            signed char qv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv);
            *(uint2*)(out_i8 + (long long)gr * N_half + n_blk + c) = *(uint2*)qv;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void dec_lm_tile_argmax_128x64(
    const signed char* __restrict__ A, const signed char* __restrict__ B_lm,
    const float* __restrict__ col_sc, const unsigned char* __restrict__ active,
    float* __restrict__ part_v, int* __restrict__ part_i,
    int M, int K, int N
) {
    int n_blk = blockIdx.x * 64, m_blk = blockIdx.y * 128;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    __shared__ union {
        struct { __align__(16) signed char sm_A[2][128 * 64], sm_B[2][64 * 64]; } s;
        struct { float rv[128][2]; int ri[128][2]; } r;
    } u;
    int acc[2][4][4] = {{{0}}};
    auto load_tile = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 256 + tid, r = idx >> 2, c16 = (idx & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r;
            bool okA = (gm < M && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_A[stg][r * 64 + sw], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        }
        {
            int r = tid >> 2, c16 = (tid & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gn = n_blk + r;
            bool okB = (gn < N && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_B[stg][r * 64 + sw], okB ? (B_lm + (long long)gn * K + k0 + c16) : B_lm, okB);
        }
        cp_async_commit();
    };
    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[2][4], br[4][2]; int ko = ks * 32;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15), c16 = ko + ((lane >> 4) * 16);
                ldmatrix_x4(ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], &u.s.sm_A[stg][r * 64 + (c16 ^ (((r >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_B[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                    ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], br[ni][0], br[ni][1],
                                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        float bv0 = -1e30f, bv1 = -1e30f; int bi0 = 0, bi1 = 0;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gc = n_blk + wn + ni * 8 + tig * 2;
            float2 cs = __ldg((const float2*)(col_sc + gc));
            float v0 = (float)acc[mi][ni][0] * cs.x, v1 = (float)acc[mi][ni][1] * cs.y;
            float v2 = (float)acc[mi][ni][2] * cs.x, v3 = (float)acc[mi][ni][3] * cs.y;
            if (v0 > bv0 || (v0 == bv0 && gc < bi0)) { bv0 = v0; bi0 = gc; }
            if (v1 > bv0 || (v1 == bv0 && (gc + 1) < bi0)) { bv0 = v1; bi0 = gc + 1; }
            if (v2 > bv1 || (v2 == bv1 && gc < bi1)) { bv1 = v2; bi1 = gc; }
            if (v3 > bv1 || (v3 == bv1 && (gc + 1) < bi1)) { bv1 = v3; bi1 = gc + 1; }
        }
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
            if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        }
        if (tig == 0) {
            int r0 = wm + mi * 16 + gid, r1 = r0 + 8, slot = wid & 1;
            u.r.rv[r0][slot] = bv0; u.r.ri[r0][slot] = bi0;
            u.r.rv[r1][slot] = bv1; u.r.ri[r1][slot] = bi1;
        }
    }
    __syncthreads();
    if (tid < 128) {
        int gr = m_blk + tid;
        if (gr < M && (!active || active[gr])) {
            float v0 = u.r.rv[tid][0], v1 = u.r.rv[tid][1];
            int i0 = u.r.ri[tid][0], i1 = u.r.ri[tid][1];
            bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
            int idx = gr * 256 + blockIdx.x;
            part_v[idx] = pick1 ? v1 : v0;
            part_i[idx] = pick1 ? i1 : i0;
        }
    }
}

extern "C" __global__ void dec_lm_reduce_argmax256(
    const float* __restrict__ part_v, const int* __restrict__ part_i, const int* __restrict__ d_pos,
    unsigned char* __restrict__ active, const int* __restrict__ active_ids,
    int* __restrict__ tok_next, int* __restrict__ seq_out, int* __restrict__ n_act_ptr,
    int B_orig, int eos_id
) {
    int i = blockIdx.x, orig_b = active_ids ? active_ids[i] : i, lane = threadIdx.x;
    if (!active[i]) { if (lane == 0) seq_out[(long long)(d_pos[0] + 1) * B_orig + orig_b] = eos_id; return; }
    float bv = part_v[i * 256 + lane]; int bi = part_i[i * 256 + lane];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off); int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sm_v[8]; __shared__ int sm_i[8];
    int wid = lane >> 5;
    if ((lane & 31) == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
    __syncthreads();
    if (lane == 0) {
        float fv = sm_v[0]; int fi = sm_i[0];
        for (int w = 1; w < 8; ++w) if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) { fv = sm_v[w]; fi = sm_i[w]; }
        tok_next[i] = fi; seq_out[(long long)(d_pos[0] + 1) * B_orig + orig_b] = fi;
        if (fi == eos_id) active[i] = 0; else atomicAdd(n_act_ptr, 1);
    }
}

extern "C" __global__ void inc_pos_only(int* __restrict__ d_pos) {
    d_pos[0] += 1;
}

extern "C" __global__ void compact_active_state(
    unsigned char* __restrict__ active,
    int* __restrict__ active_ids,
    int* __restrict__ tok_d,
    int cur_B
) {
    if (threadIdx.x != 0) return;
    int w = 0;
    for (int r = 0; r < cur_B; ++r) {
        if (active[r]) {
            active_ids[w] = active_ids[r];
            tok_d[w] = tok_d[r];
            active[w] = 1;
            w++;
        }
    }
}

extern "C" __global__ void gather_rows_s8(
    const signed char* __restrict__ src,
    const int* __restrict__ indices,
    signed char* __restrict__ dst,
    int new_B,
    long long row_elems
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)new_B * row_elems;
    if (idx >= tot) return;
    int b_new = (int)(idx / row_elems);
    long long off = idx - (long long)b_new * row_elems;
    dst[idx] = src[(long long)indices[b_new] * row_elems + off];
}

extern "C" __global__ void enc_pack_rmsnorm_q_768(
    const u16* __restrict__ px_padded,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ in_row,
    const u16* __restrict__ norm_w,
    u16* __restrict__ px_pack,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    float eps,
    int M_real
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    int start = cu_seqlens[b];
    int el = cu_seqlens[b + 1] - start;
    if (t >= el) return;
    int tid = threadIdx.x;
    int d = tid * 8;
    int dst_row = start + t;
    uint4 xu = *(const uint4*)(px_padded + ((long long)in_row[b] + t) * 768 + d);
    *(uint4*)(px_pack + (long long)dst_row * 768 + d) = xu;
    uint4 wu = *(const uint4*)(norm_w + d);
    float xf[8], wf[8];
    u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
    u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
    u32_to_2f(wu.x, wf[0], wf[1]); u32_to_2f(wu.y, wf[2], wf[3]);
    u32_to_2f(wu.z, wf[4], wf[5]); u32_to_2f(wu.w, wf[6], wf[7]);

    float ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ssq += xf[i] * xf[i];
    ssq = warp_sum(ssq);
    __shared__ float sm_ssq[3];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm_ssq[wid] = ssq;
    __syncthreads();
    float inv_rms = rsqrtf((sm_ssq[0] + sm_ssq[1] + sm_ssq[2]) * (1.0f / 768.0f) + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        xf[i] *= inv_rms * wf[i];
        amax = fmaxf(amax, fabsf(xf[i]));
    }
    unsigned qmask = 0xFFu << ((lane >> 3) * 8);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    float sc = fmaxf(amax, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(amax, 1e-6f);
    if ((tid & 7) == 0) out_sc[(long long)(tid >> 3) * M_real + dst_row] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)dst_row * 768 + d) = *(uint2*)qv;
}

extern "C" __global__ void quant_768(
    const u16* __restrict__ x,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int M_real
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int d = tid * 8;
    uint4 xu = *(const uint4*)(x + (long long)row * 768 + d);
    float xf[8];
    u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
    u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xf[i]));
    unsigned qmask = 0xFFu << (((tid & 31) >> 3) * 8);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    float sc = fmaxf(amax, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(amax, 1e-6f);
    if ((tid & 7) == 0) out_sc[(long long)(tid >> 3) * M_real + row] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)row * 768 + d) = *(uint2*)qv;
}

extern "C" __global__ void f16_rmsnorm_q_768(
    const u16* __restrict__ x_res,
    const u16* __restrict__ norm_w,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    float eps,
    int M_real
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int d = tid * 8;
    uint4 xu = *(const uint4*)(x_res + (long long)row * 768 + d);
    uint4 wu = *(const uint4*)(norm_w + d);
    float xf[8], wf[8];
    u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
    u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
    u32_to_2f(wu.x, wf[0], wf[1]); u32_to_2f(wu.y, wf[2], wf[3]);
    u32_to_2f(wu.z, wf[4], wf[5]); u32_to_2f(wu.w, wf[6], wf[7]);

    float ssq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ssq += xf[i] * xf[i];
    ssq = warp_sum(ssq);
    __shared__ float sm_ssq[3];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm_ssq[wid] = ssq;
    __syncthreads();
    float inv_rms = rsqrtf((sm_ssq[0] + sm_ssq[1] + sm_ssq[2]) * (1.0f / 768.0f) + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        xf[i] *= inv_rms * wf[i];
        amax = fmaxf(amax, fabsf(xf[i]));
    }
    unsigned qmask = 0xFFu << ((lane >> 3) * 8);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    float sc = fmaxf(amax, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(amax, 1e-6f);
    if ((tid & 7) == 0) out_sc[(long long)(tid >> 3) * M_real + row] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)row * 768 + d) = *(uint2*)qv;
}

extern "C" __global__ __launch_bounds__(256, 2) void ffn_gu_g64_128x64_2s(
    const signed char* __restrict__ A,
    const signed char* __restrict__ B_gu,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ bias,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int M, int K, int N_half
) {
    int n_blk = blockIdx.x * 64, m_blk = blockIdx.y * 128;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;

    __shared__ union {
        struct { __align__(16) signed char sm_A[2][128 * 64], sm_Bg[2][64 * 64], sm_Bu[2][64 * 64]; } s;
        __align__(16) float sm_C[64][72];
    } u;

    float fg[2][4][4], fu[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            fg[mi][j][0] = fg[mi][j][1] = fg[mi][j][2] = fg[mi][j][3] = fu[mi][j][0] = fu[mi][j][1] = fu[mi][j][2] = fu[mi][j][3] = 0.0f;

    auto load_tile = [&](int stage, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 256 + tid, r = idx >> 2, c16 = (idx & 3) * 16, sw_c = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r;
            bool okA = (gm < M && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_A[stage][r * 64 + sw_c], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        }
        {
            int r = tid >> 2, c16 = (tid & 3) * 16, sw_c = c16 ^ (((r >> 1) & 3) << 4), gn = n_blk + r;
            bool okB = (gn < N_half && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_Bg[stage][r * 64 + sw_c], okB ? (B_gu + (long long)gn * K + k0 + c16) : B_gu, okB);
            cp_async_16_cg_z(&u.s.sm_Bu[stage][r * 64 + sw_c], okB ? (B_gu + (long long)(N_half + gn) * K + k0 + c16) : B_gu, okB);
        }
        cp_async_commit();
    };

    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);

    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();

        int stg = kt & 1;
        const float* rsc_k = row_sc + (long long)kt * M;
        const float* csc_k = col_sc + (long long)kt * (2 * N_half);

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int tg[4][4] = {{0}}, tu[4][4] = {{0}};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                u32 ar[4], br[4][2];
                int k_off = ks * 32;
                int ra = wm + mi * 16 + (lane & 15), ca = k_off + ((lane >> 4) * 16);
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &u.s.sm_A[stg][ra * 64 + (ca ^ (((ra >> 1) & 3) << 4))]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rb = wn + ni * 8 + (lane & 7), cb = k_off + (((lane >> 3) & 1) * 16);
                    ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_Bg[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(tg[ni][0], tg[ni][1], tg[ni][2], tg[ni][3], ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1], tg[ni][0], tg[ni][1], tg[ni][2], tg[ni][3]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rb = wn + ni * 8 + (lane & 7), cb = k_off + (((lane >> 3) & 1) * 16);
                    ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_Bu[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(tu[ni][0], tu[ni][1], tu[ni][2], tu[ni][3], ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1], tu[ni][0], tu[ni][1], tu[ni][2], tu[ni][3]);
            }
            int gr0 = m_blk + wm + mi * 16 + gid, gr1 = gr0 + 8;
            float r0 = (gr0 < M) ? __ldg(&rsc_k[gr0]) : 0.0f;
            float r1 = (gr1 < M) ? __ldg(&rsc_k[gr1]) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int gc = n_blk + wn + ni * 8 + tig * 2;
                float2 cs_g = __ldg((const float2*)(csc_k + gc));
                float2 cs_u = __ldg((const float2*)(csc_k + N_half + gc));
                fg[mi][ni][0] += (float)tg[ni][0] * r0 * cs_g.x;
                fg[mi][ni][1] += (float)tg[ni][1] * r0 * cs_g.y;
                fg[mi][ni][2] += (float)tg[ni][2] * r1 * cs_g.x;
                fg[mi][ni][3] += (float)tg[ni][3] * r1 * cs_g.y;
                fu[mi][ni][0] += (float)tu[ni][0] * r0 * cs_u.x;
                fu[mi][ni][1] += (float)tu[ni][1] * r0 * cs_u.y;
                fu[mi][ni][2] += (float)tu[ni][2] * r1 * cs_u.x;
                fu[mi][ni][3] += (float)tu[ni][3] * r1 * cs_u.y;
            }
        }
        __syncthreads();
    }

    int r_base = tid >> 3, glane = tid & 7, c = glane * 8;
    unsigned qmask = 0xFFu << (((tid & 31) >> 3) * 8);
    int lr0 = (wid >> 1) * 16 + gid;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int lc = wn + ni * 8 + tig * 2, gc = n_blk + lc;
            float gb0 = h2f(bias[gc]), gb1 = h2f(bias[gc + 1]);
            float ub0 = h2f(bias[N_half + gc]), ub1 = h2f(bias[N_half + gc + 1]);
            u.sm_C[lr0][lc]         = fast_silu(fg[mi][ni][0] + gb0) * (fu[mi][ni][0] + ub0);
            u.sm_C[lr0][lc + 1]     = fast_silu(fg[mi][ni][1] + gb1) * (fu[mi][ni][1] + ub1);
            u.sm_C[lr0 + 8][lc]     = fast_silu(fg[mi][ni][2] + gb0) * (fu[mi][ni][2] + ub0);
            u.sm_C[lr0 + 8][lc + 1] = fast_silu(fg[mi][ni][3] + gb1) * (fu[mi][ni][3] + ub1);
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sm = pass * 32 + r_base, gr = m_blk + (r_sm >> 4) * 32 + mi * 16 + (r_sm & 15);
            if (gr < M) {
                float4 f0 = *(const float4*)(&u.sm_C[r_sm][c]);
                float4 f1 = *(const float4*)(&u.sm_C[r_sm][c + 4]);
                float xf[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w}, amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xf[i]));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
                float sc = fmaxf(amax, 1e-6f) * (1.0f / 127.0f), inv_sc = 127.0f / fmaxf(amax, 1e-6f);
                if (glane == 0) out_sc[(long long)blockIdx.x * M + gr] = sc;
                signed char qv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(xf[i] * inv_sc);
                *(uint2*)(out_i8 + (long long)gr * N_half + n_blk + c) = *(uint2*)qv;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void gemm_s8_g64_64x128_res_f16(
    const signed char* __restrict__ A,
    const signed char* __restrict__ B,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ bias,
    u16* __restrict__ C_io,
    float res_scale,
    int M, int K, int N
) {
    int n_blk = blockIdx.x * 128, m_blk = blockIdx.y * 64;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 2) * 32, wn = (wid & 3) * 32;
    __shared__ union {
        struct { __align__(16) signed char sm_A[2][64 * 64], sm_B[2][128 * 64]; } s;
        __align__(16) u16 sm_C[64 * 136];
    } u;
    float f_acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) f_acc[i][j][0] = f_acc[i][j][1] = f_acc[i][j][2] = f_acc[i][j][3] = 0.0f;
    auto load_tile = [&](int stg, int k0) {
        {
            int r = tid >> 2, c16 = (tid & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r;
            bool okA = (gm < M && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_A[stg][r * 64 + sw], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 256 + tid, r = idx >> 2, c16 = (idx & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gn = n_blk + r;
            bool okB = (gn < N && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_B[stg][r * 64 + sw], okB ? (B + (long long)gn * K + k0 + c16) : B, okB);
        }
        cp_async_commit();
    };
    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1;
        const float* rsc_k = row_sc + (long long)kt * M;
        const float* csc_k = col_sc + (long long)kt * N;
        float cs0[4], cs1[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gc = n_blk + wn + ni * 8 + tig * 2;
            float2 cs = (gc < N) ? __ldg((const float2*)(csc_k + gc)) : make_float2(0.0f, 0.0f);
            cs0[ni] = cs.x; cs1[ni] = cs.y;
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int t_acc[4][4] = {{0}};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                u32 ar[4], br[4][2]; int ko = ks * 32;
                int r = wm + mi * 16 + (lane & 15), c16 = ko + ((lane >> 4) * 16);
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &u.s.sm_A[stg][r * 64 + (c16 ^ (((r >> 1) & 3) << 4))]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                    ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_B[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m16n8k32(t_acc[ni][0], t_acc[ni][1], t_acc[ni][2], t_acc[ni][3],
                                    ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1],
                                    t_acc[ni][0], t_acc[ni][1], t_acc[ni][2], t_acc[ni][3]);
            }
            int gr0 = m_blk + wm + mi * 16 + gid, gr1 = gr0 + 8;
            float r0 = (gr0 < M) ? __ldg(&rsc_k[gr0]) : 0.0f, r1 = (gr1 < M) ? __ldg(&rsc_k[gr1]) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                f_acc[mi][ni][0] += (float)t_acc[ni][0] * r0 * cs0[ni];
                f_acc[mi][ni][1] += (float)t_acc[ni][1] * r0 * cs1[ni];
                f_acc[mi][ni][2] += (float)t_acc[ni][2] * r1 * cs0[ni];
                f_acc[mi][ni][3] += (float)t_acc[ni][3] * r1 * cs1[ni];
            }
        }
        __syncthreads();
    }
    u16* sm_C = &u.sm_C[0];
    float eff_sc = (res_scale != 0.0f) ? res_scale : 1.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int lc = wn + ni * 8 + tig * 2, gc = n_blk + lc;
        float b0 = (bias && gc < N) ? h2f(bias[gc]) * eff_sc : 0.0f;
        float b1 = (bias && gc + 1 < N) ? h2f(bias[gc + 1]) * eff_sc : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int lr0 = wm + mi * 16 + gid;
            *(u32*)(sm_C + lr0 * 136 + lc)       = pack_h2(f_acc[mi][ni][0] * eff_sc + b0, f_acc[mi][ni][1] * eff_sc + b1);
            *(u32*)(sm_C + (lr0 + 8) * 136 + lc) = pack_h2(f_acc[mi][ni][2] * eff_sc + b0, f_acc[mi][ni][3] * eff_sc + b1);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx8 = s * 256 + tid, r = idx8 >> 4, c8 = (idx8 & 15) * 8, gm = m_blk + r, gn = n_blk + c8;
        if (gm < M && gn < N) {
            uint4 cur = *(const uint4*)(sm_C + r * 136 + c8);
            if (res_scale != 0.0f) {
                uint4 prv = *(const uint4*)(C_io + (long long)gm * N + gn);
                u32 o[4] = {add_h2(cur.x, prv.x), add_h2(cur.y, prv.y), add_h2(cur.z, prv.z), add_h2(cur.w, prv.w)};
                *(uint4*)(C_io + (long long)gm * N + gn) = *(uint4*)o;
            } else {
                *(uint4*)(C_io + (long long)gm * N + gn) = cur;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemm_s8_g64_128x128_res_f16(
    const signed char* __restrict__ A,
    const signed char* __restrict__ B,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ bias,
    u16* __restrict__ C_io,
    float res_scale,
    int M, int K, int N
) {
    int n_blk = blockIdx.x * 128, m_blk = blockIdx.y * 128;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    __shared__ union {
        struct { __align__(16) signed char sm_A[2][128 * 64], sm_B[2][128 * 64]; } s;
        __align__(16) u16 sm_C[64 * 136];
    } u;
    float f_acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) f_acc[i][j][0] = f_acc[i][j][1] = f_acc[i][j][2] = f_acc[i][j][3] = 0.0f;
    auto load_tile = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 256 + tid, r = idx >> 2, c16 = (idx & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r, gn = n_blk + r;
            bool okK = ((k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_A[stg][r * 64 + sw], (gm < M && okK) ? (A + (long long)gm * K + k0 + c16) : A, gm < M && okK);
            cp_async_16_cg_z(&u.s.sm_B[stg][r * 64 + sw], (gn < N && okK) ? (B + (long long)gn * K + k0 + c16) : B, gn < N && okK);
        }
        cp_async_commit();
    };
    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1;
        const float* rsc_k = row_sc + (long long)kt * M;
        const float* csc_k = col_sc + (long long)kt * N;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int t_acc[8][4] = {{0}};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                u32 ar[4], br[8][2]; int ko = ks * 32;
                int r = wm + mi * 16 + (lane & 15), c16 = ko + ((lane >> 4) * 16);
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &u.s.sm_A[stg][r * 64 + (c16 ^ (((r >> 1) & 3) << 4))]);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                    ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_B[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
                }
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni)
                    mma_s8_m16n8k32(t_acc[ni][0], t_acc[ni][1], t_acc[ni][2], t_acc[ni][3],
                                    ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1],
                                    t_acc[ni][0], t_acc[ni][1], t_acc[ni][2], t_acc[ni][3]);
            }
            int gr0 = m_blk + wm + mi * 16 + gid, gr1 = gr0 + 8;
            float r0 = (gr0 < M) ? __ldg(&rsc_k[gr0]) : 0.0f, r1 = (gr1 < M) ? __ldg(&rsc_k[gr1]) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int gc = n_blk + wn + ni * 8 + tig * 2;
                float2 cs = (gc < N) ? __ldg((const float2*)(csc_k + gc)) : make_float2(0.0f, 0.0f);
                f_acc[mi][ni][0] += (float)t_acc[ni][0] * r0 * cs.x;
                f_acc[mi][ni][1] += (float)t_acc[ni][1] * r0 * cs.y;
                f_acc[mi][ni][2] += (float)t_acc[ni][2] * r1 * cs.x;
                f_acc[mi][ni][3] += (float)t_acc[ni][3] * r1 * cs.y;
            }
        }
        __syncthreads();
    }
    float eff_sc = (res_scale != 0.0f) ? res_scale : 1.0f;
    float b0[8], b1[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int gc = n_blk + wn + ni * 8 + tig * 2;
        b0[ni] = (bias && gc < N) ? h2f(bias[gc]) * eff_sc : 0.0f;
        b1[ni] = (bias && gc + 1 < N) ? h2f(bias[gc + 1]) * eff_sc : 0.0f;
    }
    int lr0 = (wid >> 1) * 16 + gid;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int lc = wn + ni * 8 + tig * 2;
            *(u32*)(&u.sm_C[lr0 * 136 + lc])       = pack_h2(f_acc[mi][ni][0] * eff_sc + b0[ni], f_acc[mi][ni][1] * eff_sc + b1[ni]);
            *(u32*)(&u.sm_C[(lr0 + 8) * 136 + lc]) = pack_h2(f_acc[mi][ni][2] * eff_sc + b0[ni], f_acc[mi][ni][3] * eff_sc + b1[ni]);
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx8 = s * 256 + tid, r_sm = idx8 >> 4, c8 = (idx8 & 15) * 8;
            int gm = m_blk + (r_sm >> 4) * 32 + mi * 16 + (r_sm & 15), gn = n_blk + c8;
            if (gm < M && gn < N) {
                uint4 cur = *(const uint4*)(&u.sm_C[r_sm * 136 + c8]);
                if (res_scale != 0.0f) {
                    uint4 prv = *(const uint4*)(C_io + (long long)gm * N + gn);
                    u32 o[4] = {add_h2(cur.x, prv.x), add_h2(cur.y, prv.y), add_h2(cur.z, prv.z), add_h2(cur.w, prv.w)};
                    *(uint4*)(C_io + (long long)gm * N + gn) = *(uint4*)o;
                } else {
                    *(uint4*)(C_io + (long long)gm * N + gn) = cur;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void gemm_s8_g64_64x64_res_f16(
    const signed char* __restrict__ A,
    const signed char* __restrict__ B,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    u16* __restrict__ C_io,
    int M, int K, int N
) {
    int n_blk = blockIdx.x * 64, m_blk = blockIdx.y * 64;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    __shared__ __align__(16) signed char sm_A[2][64 * 64];
    __shared__ __align__(16) signed char sm_B[2][64 * 64];
    float f_acc[4][4] = {{0}};
    auto load_tile = [&](int stg, int k0) {
        int r = tid >> 2, c16 = (tid & 3) * 16, sw = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r, gn = n_blk + r;
        bool okK = ((k0 + c16) < K);
        cp_async_16_cg_z(&sm_A[stg][r * 64 + sw], (gm < M && okK) ? (A + (long long)gm * K + k0 + c16) : A, gm < M && okK);
        cp_async_16_cg_z(&sm_B[stg][r * 64 + sw], (gn < N && okK) ? (B + (long long)gn * K + k0 + c16) : B, gn < N && okK);
        cp_async_commit();
    };
    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1(); else cp_async_wait_0();
        __syncthreads();
        int stg = kt & 1, t_acc[4][4] = {{0}};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[4], br[4][2]; int ko = ks * 32;
            int r = wm + (lane & 15), c16 = ko + ((lane >> 4) * 16);
            ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &sm_A[stg][r * 64 + (c16 ^ (((r >> 1) & 3) << 4))]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int rb = wn + ni * 8 + (lane & 7), cb = ko + (((lane >> 3) & 1) * 16);
                ldmatrix_x2(br[ni][0], br[ni][1], &sm_B[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                mma_s8_m16n8k32(t_acc[ni][0], t_acc[ni][1], t_acc[ni][2], t_acc[ni][3],
                                ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1],
                                t_acc[ni][0], t_acc[ni][1], t_acc[ni][2], t_acc[ni][3]);
        }
        const float* rsc_k = row_sc + (long long)kt * M;
        const float* csc_k = col_sc + (long long)kt * N;
        int gr0 = m_blk + wm + gid, gr1 = gr0 + 8;
        float r0 = (gr0 < M) ? __ldg(&rsc_k[gr0]) : 0.0f, r1 = (gr1 < M) ? __ldg(&rsc_k[gr1]) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gc = n_blk + wn + ni * 8 + tig * 2;
            float2 cs = (gc < N) ? __ldg((const float2*)(csc_k + gc)) : make_float2(0.0f, 0.0f);
            f_acc[ni][0] += (float)t_acc[ni][0] * r0 * cs.x; f_acc[ni][1] += (float)t_acc[ni][1] * r0 * cs.y;
            f_acc[ni][2] += (float)t_acc[ni][2] * r1 * cs.x; f_acc[ni][3] += (float)t_acc[ni][3] * r1 * cs.y;
        }
        __syncthreads();
    }
    int gr0 = m_blk + wm + gid, gr1 = gr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gc = n_blk + wn + ni * 8 + tig * 2;
        if (gc < N) {
            if (gr0 < M) {
                u32 p = *(const u32*)(C_io + (long long)gr0 * N + gc);
                float p0, p1; u32_to_2f(p, p0, p1);
                *(u32*)(C_io + (long long)gr0 * N + gc) = pack_h2(f_acc[ni][0] + p0, f_acc[ni][1] + p1);
            }
            if (gr1 < M) {
                u32 p = *(const u32*)(C_io + (long long)gr1 * N + gc);
                float p0, p1; u32_to_2f(p, p0, p1);
                *(u32*)(C_io + (long long)gr1 * N + gc) = pack_h2(f_acc[ni][2] + p0, f_acc[ni][3] + p1);
            }
        }
    }
}

extern "C" __global__ void gemm_s8_g64_32x64_res_f16(
    const signed char* __restrict__ A,
    const signed char* __restrict__ B,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    u16* __restrict__ C_io,
    int M, int K, int N
) {
    int n_blk = blockIdx.x * 64, m_blk = blockIdx.y * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;

    __shared__ __align__(16) signed char sm_A[2][32 * 64];
    __shared__ __align__(16) signed char sm_B[2][64 * 64];
    float f_acc[4][4] = {{0}};

    auto load_tile = [&](int stage, int k0) {
        {
            int r = tid >> 2, c16 = (tid & 3) * 16, sw_c = c16 ^ (((r >> 1) & 3) << 4), gm = m_blk + r;
            bool okA = (gm < M && (k0 + c16) < K);
            cp_async_16_cg_z(&sm_A[stage][r * 64 + sw_c], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 128 + tid, r = idx >> 2, c16 = (idx & 3) * 16, sw_c = c16 ^ (((r >> 1) & 3) << 4), gn = n_blk + r;
            bool okB = (gn < N && (k0 + c16) < K);
            cp_async_16_cg_z(&sm_B[stage][r * 64 + sw_c], okB ? (B + (long long)gn * K + k0 + c16) : B, okB);
        }
        cp_async_commit();
    };

    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);

    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1();
        else cp_async_wait_0();
        __syncthreads();

        int stg = kt & 1, t_acc[4][4] = {{0}};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[4], br[4][2];
            int k_off = ks * 32;
            {
                int ra = wm + (lane & 15), ca = k_off + ((lane >> 4) * 16);
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &sm_A[stg][ra * 64 + (ca ^ (((ra >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int rb = wn + ni * 8 + (lane & 7), cb = k_off + (((lane >> 3) & 1) * 16);
                ldmatrix_x2(br[ni][0], br[ni][1], &sm_B[stg][rb * 64 + (cb ^ (((rb >> 1) & 3) << 4))]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                mma_s8_m16n8k32(t_acc[ni][0], t_acc[ni][1], t_acc[ni][2], t_acc[ni][3],
                                ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1],
                                t_acc[ni][0], t_acc[ni][1], t_acc[ni][2], t_acc[ni][3]);
        }

        const float* rsc_k = row_sc + (long long)kt * M;
        const float* csc_k = col_sc + (long long)kt * N;
        int gr0 = m_blk + wm + gid, gr1 = gr0 + 8;
        float r0 = (gr0 < M) ? __ldg(&rsc_k[gr0]) : 0.0f;
        float r1 = (gr1 < M) ? __ldg(&rsc_k[gr1]) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gc = n_blk + wn + ni * 8 + tig * 2;
            float2 cs = (gc < N) ? __ldg((const float2*)(csc_k + gc)) : make_float2(0.0f, 0.0f);
            f_acc[ni][0] += (float)t_acc[ni][0] * r0 * cs.x;
            f_acc[ni][1] += (float)t_acc[ni][1] * r0 * cs.y;
            f_acc[ni][2] += (float)t_acc[ni][2] * r1 * cs.x;
            f_acc[ni][3] += (float)t_acc[ni][3] * r1 * cs.y;
        }
        __syncthreads();
    }

    int gr0 = m_blk + wm + gid, gr1 = gr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gc = n_blk + wn + ni * 8 + tig * 2;
        if (gc < N) {
            if (gr0 < M) {
                u32 p = *(const u32*)(C_io + (long long)gr0 * N + gc);
                float p0, p1; u32_to_2f(p, p0, p1);
                *(u32*)(C_io + (long long)gr0 * N + gc) = pack_h2(f_acc[ni][0] + p0, f_acc[ni][1] + p1);
            }
            if (gr1 < M) {
                u32 p = *(const u32*)(C_io + (long long)gr1 * N + gc);
                float p0, p1; u32_to_2f(p, p0, p1);
                *(u32*)(C_io + (long long)gr1 * N + gc) = pack_h2(f_acc[ni][2] + p0, f_acc[ni][3] + p1);
            }
        }
    }
}

extern "C" __global__ void qkv_norm_rope_s8_g64_128x96_v2(
    const signed char* __restrict__ A,
    const signed char* __restrict__ B_qkv,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ qn_w,
    const u16* __restrict__ kn_w,
    const u16* __restrict__ cos_tab,
    const u16* __restrict__ sin_tab,
    const int* __restrict__ tok_t,
    u16* __restrict__ Q_out,
    u16* __restrict__ K_out,
    u16* __restrict__ V_out,
    float eps,
    int M,
    int K
) {
    int bh_idx = blockIdx.x;
    int m_blk = blockIdx.y * 128;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int n_blk = bh_idx * 96;
    int wm = wid * 16;

    __shared__ union {
        struct {
            __align__(16) signed char sm_A[2][128 * 64];
            __align__(16) signed char sm_B[2][96 * 64];
        } s;
        __align__(16) u16 sm_out[128 * 96];
    } u;

    float f_acc[12][4];
    #pragma unroll
    for (int j = 0; j < 12; ++j)
        f_acc[j][0] = f_acc[j][1] = f_acc[j][2] = f_acc[j][3] = 0.0f;

    auto load_tile = [&](int stage, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = s * 256 + tid;
            int r = idx >> 2;
            int c16 = (idx & 3) * 16;
            int sw_c = c16 ^ (((r >> 1) & 3) << 4);
            int gm = m_blk + r;
            bool okA = (gm < M && (k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_A[stage][r * 64 + sw_c], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        }
        {
            int r = tid >> 2;
            int c16 = (tid & 3) * 16;
            int sw_c = c16 ^ (((r >> 1) & 3) << 4);
            int gn = n_blk + r;
            bool okB = ((k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_B[stage][r * 64 + sw_c], okB ? (B_qkv + (long long)gn * K + k0 + c16) : B_qkv, okB);
        }
        if (tid < 128) {
            int idx = 256 + tid;
            int r = idx >> 2;
            int c16 = (idx & 3) * 16;
            int sw_c = c16 ^ (((r >> 1) & 3) << 4);
            int gn = n_blk + r;
            bool okB = ((k0 + c16) < K);
            cp_async_16_cg_z(&u.s.sm_B[stage][r * 64 + sw_c], okB ? (B_qkv + (long long)gn * K + k0 + c16) : B_qkv, okB);
        }
        cp_async_commit();
    };

    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);

    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1();
        else cp_async_wait_0();
        __syncthreads();

        int stg = kt & 1;
        int acc[12][4];
        #pragma unroll
        for (int j = 0; j < 12; ++j)
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[4], br[12][2];
            int k_off = ks * 32;
            {
                int r = wm + (lane & 15);
                int c16 = k_off + ((lane >> 4) * 16);
                int sw_c = c16 ^ (((r >> 1) & 3) << 4);
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &u.s.sm_A[stg][r * 64 + sw_c]);
            }
            #pragma unroll
            for (int ni = 0; ni < 12; ++ni) {
                int r = ni * 8 + (lane & 7);
                int c16 = k_off + (((lane >> 3) & 1) * 16);
                int sw_c = c16 ^ (((r >> 1) & 3) << 4);
                ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_B[stg][r * 64 + sw_c]);
            }
            #pragma unroll
            for (int ni = 0; ni < 12; ++ni)
                mma_s8_m16n8k32(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                ar[0], ar[1], ar[2], ar[3], br[ni][0], br[ni][1],
                                acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
        }
        __syncthreads();

        int gr0 = m_blk + wm + gid;
        int gr1 = gr0 + 8;
        const float* rsc_k = row_sc + (long long)kt * M;
        const float* csc_k = col_sc + (long long)kt * 2304;
        float rsc0 = (gr0 < M) ? rsc_k[gr0] : 0.0f;
        float rsc1 = (gr1 < M) ? rsc_k[gr1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 12; ++ni) {
            int gc = n_blk + ni * 8 + tig * 2;
            float cs0 = csc_k[gc], cs1 = csc_k[gc + 1];
            f_acc[ni][0] += (float)acc[ni][0] * rsc0 * cs0;
            f_acc[ni][1] += (float)acc[ni][1] * rsc0 * cs1;
            f_acc[ni][2] += (float)acc[ni][2] * rsc1 * cs0;
            f_acc[ni][3] += (float)acc[ni][3] * rsc1 * cs1;
        }
    }

    int kind = bh_idx >> 3;
    int h = bh_idx & 7;
    #pragma unroll
    for (int ni = 0; ni < 12; ++ni) {
        int lc = ni * 8 + tig * 2;
        *(u32*)(u.sm_out + (wm + gid) * 96 + lc)     = pack_h2(f_acc[ni][0], f_acc[ni][1]);
        *(u32*)(u.sm_out + (wm + gid + 8) * 96 + lc) = pack_h2(f_acc[ni][2], f_acc[ni][3]);
    }
    __syncthreads();

    if (kind == 2) {
        u16* dst_base = V_out + (long long)h * M * 96;
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            int idx = s * 256 + tid;
            int r = idx / 12;
            int c8 = (idx - r * 12) * 8;
            int gm = m_blk + r;
            if (gm < M) *(uint4*)(dst_base + (long long)gm * 96 + c8) = *(const uint4*)(u.sm_out + r * 96 + c8);
        }
        return;
    }

    const u16* nw = (kind == 0) ? qn_w : kn_w;
    float nw_a0 = h2f(nw[lane]);
    float nw_a1 = h2f(nw[lane + 48]);
    float nw_b0 = (lane < 16) ? h2f(nw[lane + 32]) : 0.0f;
    float nw_b1 = (lane < 16) ? h2f(nw[lane + 80]) : 0.0f;

    for (int lr = wid * 16; lr < (wid + 1) * 16; ++lr) {
        int gm = m_blk + lr;
        if (gm >= M) break;
        u16* rp = &u.sm_out[lr * 96];
        float xa0 = h2f(rp[lane]), xa1 = h2f(rp[lane + 48]);
        float xb0 = (lane < 16) ? h2f(rp[lane + 32]) : 0.0f;
        float xb1 = (lane < 16) ? h2f(rp[lane + 80]) : 0.0f;
        float ssq = warp_sum(xa0 * xa0 + xa1 * xa1 + xb0 * xb0 + xb1 * xb1);
        float inv_rms = rsqrtf(ssq * (1.0f / 96.0f) + eps);
        xa0 *= inv_rms * nw_a0; xa1 *= inv_rms * nw_a1;
        xb0 *= inv_rms * nw_b0; xb1 *= inv_rms * nw_b1;
        int t = tok_t[gm];
        float ca = h2f(cos_tab[t * 48 + lane]);
        float sa = h2f(sin_tab[t * 48 + lane]);
        rp[lane]      = f2h(xa0 * ca - xa1 * sa);
        rp[lane + 48] = f2h(xa1 * ca + xa0 * sa);
        if (lane < 16) {
            float cb = h2f(cos_tab[t * 48 + lane + 32]);
            float sb = h2f(sin_tab[t * 48 + lane + 32]);
            rp[lane + 32] = f2h(xb0 * cb - xb1 * sb);
            rp[lane + 80] = f2h(xb1 * cb + xb0 * sb);
        }
    }
    __syncthreads();
    u16* dst_base = ((kind == 0) ? Q_out : K_out) + (long long)h * M * 96;
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        int idx = s * 256 + tid;
        int r = idx / 12;
        int c8 = (idx - r * 12) * 8;
        int gm = m_blk + r;
        if (gm < M) *(uint4*)(dst_base + (long long)gm * 96 + c8) = *(const uint4*)(u.sm_out + r * 96 + c8);
    }
}

extern "C" __global__ void flash_attn_d96_varlen(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const int* __restrict__ cu_seqlens,
    u16* __restrict__ O,
    int M_real
) {
    int q_blk = blockIdx.x;
    int b = blockIdx.y;
    int h = blockIdx.z;
    int start = cu_seqlens[b];
    int el = cu_seqlens[b + 1] - start;
    int q_base_t = q_blk * 64;
    if (q_base_t >= el) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    __shared__ union {
        __align__(16) u16 sm_KV[2][2][32 * 104];
        __align__(16) u16 sm_Q[64 * 104];
        __align__(16) u16 sm_O[64 * 104];
    } u;

    const u16* Q_bh = Q + ((long long)h * M_real + start) * 96;
    const u16* K_bh = K + ((long long)h * M_real + start) * 96;
    const u16* V_bh = V + ((long long)h * M_real + start) * 96;

    u16* sm_Q = &u.sm_Q[0];
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        int idx = s * 128 + tid;
        int r = idx / 12;
        int c8 = (idx - r * 12) * 8;
        int gt = q_base_t + r;
        cp_async_16_ca_z(sm_Q + r * 104 + c8, (gt < el) ? (Q_bh + (long long)gt * 96 + c8) : Q_bh, gt < el);
    }
    cp_async_commit();
    cp_async_wait_0();
    __syncthreads();

    u32 qr[6][4];
    int q_row_w = wid * 16;
    #pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        ldmatrix_x4(qr[ks][0], qr[ks][1], qr[ks][2], qr[ks][3], sm_Q + (q_row_w + (lane & 15)) * 104 + ks * 16 + ((lane >> 4) * 8));
    }
    __syncthreads();

    auto load_kv = [&](int stg, int kv_t) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            int idx = s * 128 + tid;
            int r = idx / 12;
            int c8 = (idx - r * 12) * 8;
            int gt = kv_t + r;
            bool ok = (gt < el);
            cp_async_16_ca_z(&u.sm_KV[stg][0][r * 104 + c8], ok ? (K_bh + (long long)gt * 96 + c8) : K_bh, ok);
            cp_async_16_ca_z(&u.sm_KV[stg][1][r * 104 + c8], ok ? (V_bh + (long long)gt * 96 + c8) : V_bh, ok);
        }
        cp_async_commit();
    };

    float acc[12][4];
    #pragma unroll
    for (int j = 0; j < 12; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    int n_kv = (el + 31) >> 5;
    if (n_kv > 0) load_kv(0, 0);

    for (int kt = 0; kt < n_kv; ++kt) {
        int kv_t = kt * 32;
        if (kt + 1 < n_kv) load_kv((kt + 1) & 1, (kt + 1) * 32);
        if (kt + 1 < n_kv) cp_async_wait_1();
        else cp_async_wait_0();
        __syncthreads();

        int stg = kt & 1;
        const u16* sm_K = &u.sm_KV[stg][0][0];
        const u16* sm_V = &u.sm_KV[stg][1][0];

        float sr[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sr[nt][0] = sr[nt][1] = sr[nt][2] = sr[nt][3] = 0.0f;
            int n_base = nt * 8;
            #pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                u32 kr0, kr1;
                ldmatrix_x2(kr0, kr1, sm_K + (n_base + (lane & 7)) * 104 + ks * 16 + (((lane >> 3) & 1) * 8));
                mma_m16n8k16(sr[nt][0], sr[nt][1], sr[nt][2], sr[nt][3],
                             qr[ks][0], qr[ks][1], qr[ks][2], qr[ks][3], kr0, kr1,
                             sr[nt][0], sr[nt][1], sr[nt][2], sr[nt][3]);
            }
        }
        if (kv_t + 32 > el) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c_even = kv_t + nt * 8 + tig * 2;
                if (c_even >= el)     { sr[nt][0] = -1e30f; sr[nt][2] = -1e30f; }
                if (c_even + 1 >= el) { sr[nt][1] = -1e30f; sr[nt][3] = -1e30f; }
            }
        }

        float rmax0 = m0, rmax1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            rmax0 = fmaxf(rmax0, fmaxf(sr[nt][0], sr[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(sr[nt][2], sr[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float al0 = ex2_f(m0 - rmax0), al1 = ex2_f(m1 - rmax1);
        m0 = rmax0; m1 = rmax1;

        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sr[nt][0] = ex2_f(sr[nt][0] - m0);
            sr[nt][1] = ex2_f(sr[nt][1] - m0);
            sr[nt][2] = ex2_f(sr[nt][2] - m1);
            sr[nt][3] = ex2_f(sr[nt][3] - m1);
            rsum0 += sr[nt][0] + sr[nt][1];
            rsum1 += sr[nt][2] + sr[nt][3];
        }
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        l0 = l0 * al0 + rsum0; l1 = l1 * al1 + rsum1;

        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            acc[j][0] *= al0; acc[j][1] *= al0;
            acc[j][2] *= al1; acc[j][3] *= al1;
        }
        u32 p0_0 = pack_h2(sr[0][0], sr[0][1]), p0_1 = pack_h2(sr[0][2], sr[0][3]);
        u32 p0_2 = pack_h2(sr[1][0], sr[1][1]), p0_3 = pack_h2(sr[1][2], sr[1][3]);
        u32 p1_0 = pack_h2(sr[2][0], sr[2][1]), p1_1 = pack_h2(sr[2][2], sr[2][3]);
        u32 p1_2 = pack_h2(sr[3][0], sr[3][1]), p1_3 = pack_h2(sr[3][2], sr[3][3]);

        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            int d_col = j * 8;
            u32 vr0, vr1;
            ldmatrix_x2_trans(vr0, vr1, sm_V + (lane & 15) * 104 + d_col);
            mma_m16n8k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                         p0_0, p0_1, p0_2, p0_3, vr0, vr1,
                         acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            ldmatrix_x2_trans(vr0, vr1, sm_V + (16 + (lane & 15)) * 104 + d_col);
            mma_m16n8k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                         p1_0, p1_1, p1_2, p1_3, vr0, vr1,
                         acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    u16* sm_O = &u.sm_O[0];
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int d_col = j * 8 + tig * 2;
        *(u32*)(sm_O + (q_row_w + gid) * 104 + d_col)     = pack_h2(acc[j][0] * inv_l0, acc[j][1] * inv_l0);
        *(u32*)(sm_O + (q_row_w + gid + 8) * 104 + d_col) = pack_h2(acc[j][2] * inv_l1, acc[j][3] * inv_l1);
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        int idx = s * 128 + tid;
        int r = idx / 12;
        int c8 = (idx - r * 12) * 8;
        int gt = q_base_t + r;
        if (gt < el) {
            *(uint4*)(O + ((long long)(start + gt) * 8 + h) * 96 + c8) = *(const uint4*)(sm_O + r * 104 + c8);
        }
    }
}

extern "C" __global__ void pw1_glu_s8_g64_64x64(
    const signed char* __restrict__ A,
    const signed char* __restrict__ B_pw1,
    const float* __restrict__ row_sc,
    const float* __restrict__ col_sc,
    const u16* __restrict__ bias,
    u16* __restrict__ C_out,
    int M, int K, int N_half
) {
    int n_blk = blockIdx.x * 64;
    int m_blk = blockIdx.y * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int wm = (wid >> 1) * 16;
    int wn = (wid & 1) * 32;

    __shared__ union {
        struct {
            __align__(16) signed char sm_A[2][64 * 64];
            __align__(16) signed char sm_Bg[2][64 * 64];
            __align__(16) signed char sm_Bu[2][64 * 64];
        } s;
        __align__(16) u16 sm_C[64 * 72];
    } u;

    float fg[4][4], fu[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        fg[j][0]=fg[j][1]=fg[j][2]=fg[j][3]=fu[j][0]=fu[j][1]=fu[j][2]=fu[j][3]=0.0f;

    auto load_tile = [&](int stage, int k0) {
        int r = tid >> 2;
        int c16 = (tid & 3) * 16;
        int sw_c = c16 ^ (((r >> 1) & 3) << 4);
        int gm = m_blk + r;
        int gn = n_blk + r;
        bool okK = ((k0 + c16) < K);
        bool okA = (gm < M && okK);
        bool okB = (gn < N_half && okK);
        cp_async_16_cg_z(&u.s.sm_A[stage][r * 64 + sw_c], okA ? (A + (long long)gm * K + k0 + c16) : A, okA);
        cp_async_16_cg_z(&u.s.sm_Bg[stage][r * 64 + sw_c], okB ? (B_pw1 + (long long)gn * K + k0 + c16) : B_pw1, okB);
        cp_async_16_cg_z(&u.s.sm_Bu[stage][r * 64 + sw_c], okB ? (B_pw1 + (long long)(N_half + gn) * K + k0 + c16) : B_pw1, okB);
        cp_async_commit();
    };

    int n_tiles = K >> 6;
    if (n_tiles > 0) load_tile(0, 0);

    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 64);
        if (kt + 1 < n_tiles) cp_async_wait_1();
        else cp_async_wait_0();
        __syncthreads();

        int stg = kt & 1;
        int ag[4][4], au[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            ag[j][0]=ag[j][1]=ag[j][2]=ag[j][3]=au[j][0]=au[j][1]=au[j][2]=au[j][3]=0;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[4], bg[4][2], bu[4][2];
            int k_off = ks * 32;
            {
                int r = wm + (lane & 15);
                int c16 = k_off + ((lane >> 4) * 16);
                int sw_c = c16 ^ (((r >> 1) & 3) << 4);
                ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], &u.s.sm_A[stg][r * 64 + sw_c]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 8 + (lane & 7);
                int c16 = k_off + (((lane >> 3) & 1) * 16);
                int sw_c = c16 ^ (((r >> 1) & 3) << 4);
                ldmatrix_x2(bg[ni][0], bg[ni][1], &u.s.sm_Bg[stg][r * 64 + sw_c]);
                ldmatrix_x2(bu[ni][0], bu[ni][1], &u.s.sm_Bu[stg][r * 64 + sw_c]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_s8_m16n8k32(ag[ni][0], ag[ni][1], ag[ni][2], ag[ni][3],
                                ar[0], ar[1], ar[2], ar[3], bg[ni][0], bg[ni][1],
                                ag[ni][0], ag[ni][1], ag[ni][2], ag[ni][3]);
                mma_s8_m16n8k32(au[ni][0], au[ni][1], au[ni][2], au[ni][3],
                                ar[0], ar[1], ar[2], ar[3], bu[ni][0], bu[ni][1],
                                au[ni][0], au[ni][1], au[ni][2], au[ni][3]);
            }
        }
        __syncthreads();

        int gr0 = m_blk + wm + gid;
        int gr1 = gr0 + 8;
        float rsc0 = (gr0 < M) ? __ldg(&row_sc[(long long)kt * M + gr0]) : 0.0f;
        float rsc1 = (gr1 < M) ? __ldg(&row_sc[(long long)kt * M + gr1]) : 0.0f;
        const float* csc_k = col_sc + (long long)kt * (2 * N_half);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gc = n_blk + wn + ni * 8 + tig * 2;
            float2 acs = __ldg((const float2*)(csc_k + gc));
            float2 bcs = __ldg((const float2*)(csc_k + N_half + gc));
            fg[ni][0] += (float)ag[ni][0] * rsc0 * acs.x;
            fg[ni][1] += (float)ag[ni][1] * rsc0 * acs.y;
            fg[ni][2] += (float)ag[ni][2] * rsc1 * acs.x;
            fg[ni][3] += (float)ag[ni][3] * rsc1 * acs.y;
            fu[ni][0] += (float)au[ni][0] * rsc0 * bcs.x;
            fu[ni][1] += (float)au[ni][1] * rsc0 * bcs.y;
            fu[ni][2] += (float)au[ni][2] * rsc1 * bcs.x;
            fu[ni][3] += (float)au[ni][3] * rsc1 * bcs.y;
        }
    }

    u16* sm_C = &u.sm_C[0];
    int lr0 = wm + gid;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int lc = wn + ni * 8 + tig * 2;
        int gc = n_blk + lc;
        float ab0 = h2f(bias[gc]), ab1 = h2f(bias[gc + 1]);
        float bb0 = h2f(bias[N_half + gc]), bb1 = h2f(bias[N_half + gc + 1]);
        float v0 = (fg[ni][0] + ab0) * fast_sigmoid(fu[ni][0] + bb0);
        float v1 = (fg[ni][1] + ab1) * fast_sigmoid(fu[ni][1] + bb1);
        float v2 = (fg[ni][2] + ab0) * fast_sigmoid(fu[ni][2] + bb0);
        float v3 = (fg[ni][3] + ab1) * fast_sigmoid(fu[ni][3] + bb1);
        *(u32*)(sm_C + lr0 * 72 + lc)       = pack_h2(v0, v1);
        *(u32*)(sm_C + (lr0 + 8) * 72 + lc) = pack_h2(v2, v3);
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        int idx8 = s * 256 + tid;
        int r = idx8 >> 3;
        int c8 = (idx8 & 7) * 8;
        int gm = m_blk + r;
        int gn = n_blk + c8;
        if (gm < M && gn < N_half)
            *(uint4*)(C_out + (long long)gm * N_half + gn) = *(const uint4*)(sm_C + r * 72 + c8);
    }
}

extern "C" __global__ void dwconv9_silu_quant_768_varlen(
    const u16* __restrict__ glu,
    const u16* __restrict__ dw_w,
    const u16* __restrict__ dw_b,
    const int* __restrict__ cu_seqlens,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int M_real
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    int start = cu_seqlens[b];
    int el = cu_seqlens[b + 1] - start;
    if (t >= el) return;
    int tid = threadIdx.x;
    int c = tid * 8;
    float acc[8];
    uint4 bu = *(const uint4*)(dw_b + c);
    u32_to_2f(bu.x, acc[0], acc[1]); u32_to_2f(bu.y, acc[2], acc[3]);
    u32_to_2f(bu.z, acc[4], acc[5]); u32_to_2f(bu.w, acc[6], acc[7]);

    for (int k = 0; k < 9; ++k) {
        int tk = t + k - 4;
        if (tk >= 0 && tk < el) {
            uint4 xu = *(const uint4*)(glu + (long long)(start + tk) * 768 + c);
            uint4 wu = *(const uint4*)(dw_w + k * 768 + c);
            float xf[8], wf[8];
            u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
            u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
            u32_to_2f(wu.x, wf[0], wf[1]); u32_to_2f(wu.y, wf[2], wf[3]);
            u32_to_2f(wu.z, wf[4], wf[5]); u32_to_2f(wu.w, wf[6], wf[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += xf[i] * wf[i];
        }
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = fast_silu(acc[i]);
        amax = fmaxf(amax, fabsf(acc[i]));
    }
    unsigned qmask = 0xFFu << (((tid & 31) >> 3) * 8);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    float sc = fmaxf(amax, 1e-6f) * (1.0f / 127.0f);
    float inv_sc = 127.0f / fmaxf(amax, 1e-6f);
    int row = start + t;
    if ((tid & 7) == 0) out_sc[(long long)(tid >> 3) * M_real + row] = sc;
    signed char qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = f_to_i8(acc[i] * inv_sc);
    *(uint2*)(out_i8 + (long long)row * 768 + c) = *(uint2*)qv;
}

extern "C" __global__ void vad_stft_mag_im2col0_seq_f16(
    const short* __restrict__ pcm,
    const float* __restrict__ hann256,
    u16* __restrict__ col0,
    int start_f,
    int cur_nf,
    long long n_samples
) {
    int local_f = blockIdx.x;
    if (local_f >= cur_nf) return;
    int f = start_f + local_f;
    int tid = threadIdx.x;
    u16* dst_base = col0 + (long long)local_f * 4 * 400;

    __shared__ float sm_pcm[640];
    __shared__ float sm_re[2][256];
    __shared__ float sm_im[2][256];
    __shared__ u16 sm_mag[4][129];

    for (int j = tid; j < 576; j += 256) {
        long long samp_idx = (long long)f * 512 - 64 + j;
        sm_pcm[j] = (samp_idx >= 0 && samp_idx < n_samples) ? ((float)pcm[samp_idx] * (1.0f / 32768.0f)) : 0.0f;
    }
    __syncthreads();
    if (tid < 64) {
        sm_pcm[576 + tid] = sm_pcm[574 - tid];
    }
    __syncthreads();

    int grp = tid >> 7;
    int p = tid & 127;
    int off_even = grp * 256;
    int off_odd  = off_even + 128;

    float w_a = hann256[2 * p];
    float w_b = hann256[2 * p + 1];
    u32 rev_a = __brev((u32)(2 * p)) >> 24;
    u32 rev_b = __brev((u32)(2 * p + 1)) >> 24;
    sm_re[grp][rev_a] = sm_pcm[off_even + 2 * p] * w_a;
    sm_im[grp][rev_a] = sm_pcm[off_odd  + 2 * p] * w_a;
    sm_re[grp][rev_b] = sm_pcm[off_even + 2 * p + 1] * w_b;
    sm_im[grp][rev_b] = sm_pcm[off_odd  + 2 * p + 1] * w_b;
    __syncthreads();

    const float TWO_PI = 6.2831853071795864769f;
    #pragma unroll
    for (int stage = 0; stage < 8; ++stage) {
        int half_n = 1 << stage;
        int i0 = (p & ~(half_n - 1)) * 2 + (p & (half_n - 1));
        int i1 = i0 + half_n;
        int k = p & (half_n - 1);
        float ang = -TWO_PI * (float)k / (float)(half_n << 1);
        float ws, wc;
        __sincosf(ang, &ws, &wc);
        float u_r = sm_re[grp][i0], u_i = sm_im[grp][i0];
        float v_r = sm_re[grp][i1], v_i = sm_im[grp][i1];
        float t_r = wc * v_r - ws * v_i;
        float t_i = ws * v_r + wc * v_i;
        sm_re[grp][i0] = u_r + t_r;
        sm_im[grp][i0] = u_i + t_i;
        sm_re[grp][i1] = u_r - t_r;
        sm_im[grp][i1] = u_i - t_i;
        __syncthreads();
    }

    int k = p;
    int kn = (256 - k) & 255;
    float zp_r = sm_re[grp][k],  zp_i = sm_im[grp][k];
    float zn_r = sm_re[grp][kn], zn_i = sm_im[grp][kn];
    float xe_r = 0.5f * (zp_r + zn_r), xe_i = 0.5f * (zp_i - zn_i);
    float xo_r = 0.5f * (zp_i + zn_i), xo_i = 0.5f * (zn_r - zp_r);
    sm_mag[grp * 2 + 0][k] = f2h(sqrtf(xe_r * xe_r + xe_i * xe_i));
    sm_mag[grp * 2 + 1][k] = f2h(sqrtf(xo_r * xo_r + xo_i * xo_i));
    if (k == 0) {
        float z128_r = sm_re[grp][128], z128_i = sm_im[grp][128];
        sm_mag[grp * 2 + 0][128] = f2h(fabsf(z128_r));
        sm_mag[grp * 2 + 1][128] = f2h(fabsf(z128_i));
    }
    __syncthreads();

    if (tid < 129) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            u16* row = dst_base + t * 400;
            row[tid] = (t > 0) ? sm_mag[t - 1][tid] : (u16)0;
            row[129 + tid] = sm_mag[t][tid];
            row[258 + tid] = (t < 3) ? sm_mag[t + 1][tid] : (u16)0;
            if (tid < 13) row[387 + tid] = 0;
        }
    }
}

extern "C" __global__ void vad_enc0_f16_act_im2col1(
    const u16* __restrict__ e0,
    const float* __restrict__ bias,
    u16* __restrict__ col1
) {
    int m = blockIdx.x;
    int c = threadIdx.x;
    float b = bias[c];
    const u16* inp = e0 + (long long)m * 4 * 128;
    float v0 = fmaxf(h2f(inp[c]) + b, 0.0f);
    float v1 = fmaxf(h2f(inp[128 + c]) + b, 0.0f);
    float v2 = fmaxf(h2f(inp[256 + c]) + b, 0.0f);
    float v3 = fmaxf(h2f(inp[384 + c]) + b, 0.0f);
    u16* dst = col1 + (long long)m * 2 * 384;
    dst[c] = 0; dst[128 + c] = f2h(v0); dst[256 + c] = f2h(v1);
    dst[384 + c] = f2h(v1); dst[512 + c] = f2h(v2); dst[640 + c] = f2h(v3);
}

extern "C" __global__ void vad_lstm_head_w8_contig(
    const float* __restrict__ x_proj,
    const float* __restrict__ b_tot,
    const float* __restrict__ w_hh_t32,
    const float* __restrict__ head_w,
    float head_b,
    float* __restrict__ probs_out,
    int valid_core,
    int core,
    int ov,
    int skip_head
) {
    int w_base = blockIdx.x * 8;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int in_len = skip_head + valid_core;
    int nw = (valid_core + core - 1) / core;
    int w_cnt = min(8, nw - w_base);

    __shared__ float sm_h[8][128];
    __shared__ float sm_gates[8][512];

    float b0 = b_tot[tid], b1 = b_tot[256 + tid];
    sm_h[wid][lane] = 0.0f; sm_h[wid][32 + lane] = 0.0f;
    sm_h[wid][64 + lane] = 0.0f; sm_h[wid][96 + lane] = 0.0f;
    float c_st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float hw0 = head_w[lane], hw1 = head_w[32 + lane], hw2 = head_w[64 + lane], hw3 = head_w[96 + lane];
    __syncthreads();

    int cs[8], st_f[8], en_f[8];
    int max_len = 0;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int wu = w_base + u;
        if (wu < nw) {
            cs[u] = skip_head + wu * core;
            st_f[u] = max(0, cs[u] - ov);
            en_f[u] = min(in_len, cs[u] + core);
            max_len = max(max_len, en_f[u] - st_f[u]);
        } else {
            cs[u] = 0; st_f[u] = 0; en_f[u] = 0;
        }
    }

    for (int dt = 0; dt < max_len; ++dt) {
        float a0[8] = {0,0,0,0,0,0,0,0};
        float a1[8] = {0,0,0,0,0,0,0,0};
        for (int k = 0; k < 128; ++k) {
            float w0 = w_hh_t32[k * 512 + tid];
            float w1 = w_hh_t32[k * 512 + 256 + tid];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float hv = sm_h[u][k];
                a0[u] += w0 * hv;
                a1[u] += w1 * hv;
            }
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int f = st_f[u] + dt;
            bool ok = (u < w_cnt) && (f < en_f[u]);
            float xp0 = ok ? x_proj[(long long)f * 512 + tid] : 0.0f;
            float xp1 = ok ? x_proj[(long long)f * 512 + 256 + tid] : 0.0f;
            sm_gates[u][tid]       = a0[u] + b0 + xp0;
            sm_gates[u][256 + tid] = a1[u] + b1 + xp1;
        }
        __syncthreads();

        int mf = st_f[wid] + dt;
        if (wid < w_cnt && mf < en_f[wid]) {
            float log_acc = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int d = lane + r * 32;
                float gi = fast_sigmoid(sm_gates[wid][d]);
                float gf = fast_sigmoid(sm_gates[wid][128 + d]);
                float gg = tanhf(sm_gates[wid][256 + d]);
                float go = fast_sigmoid(sm_gates[wid][384 + d]);
                float cn = gf * c_st[r] + gi * gg;
                c_st[r] = cn;
                float hn = go * tanhf(cn);
                sm_h[wid][d] = hn;
                float hw = (r == 0) ? hw0 : ((r == 1) ? hw1 : ((r == 2) ? hw2 : hw3));
                log_acc += fmaxf(hn, 0.0f) * hw;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) log_acc += __shfl_xor_sync(0xFFFFFFFFu, log_acc, off);
            if (lane == 0 && mf >= cs[wid]) probs_out[mf - skip_head] = fast_sigmoid(log_acc + head_b);
        }
        __syncthreads();
    }
}

extern "C" __global__ void f16_mma_gemm_bias_act(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ bias,
    void* __restrict__ C,
    int M, int K, int N,
    int act, int bias_f32, int out_f32
) {
    int n_blk = blockIdx.x * 64;
    int m_blk = blockIdx.y * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;

    __shared__ union {
        struct {
            __align__(16) u16 sm_A[2][64 * 32];
            __align__(16) u16 sm_B[2][64 * 32];
        } s;
        __align__(16) u16 sm_C[64 * 72];
    } u;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    auto load_tile = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx8 = s * 128 + tid;
            int r = idx8 >> 2;
            int c8 = (idx8 & 3) * 8;
            int sw_c = c8 ^ (((r >> 1) & 3) << 3);
            int gm = m_blk + r;
            int gn = n_blk + r;
            int gk = k0 + c8;
            bool okA = (gm < M && gk < K);
            bool okB = (gn < N && gk < K);
            cp_async_16_cg_z(&u.s.sm_A[stg][r * 32 + sw_c], okA ? (A + (long long)gm * K + gk) : A, okA);
            cp_async_16_cg_z(&u.s.sm_B[stg][r * 32 + sw_c], okB ? (B + (long long)gn * K + gk) : B, okB);
        }
        cp_async_commit();
    };

    int n_tiles = (K + 31) >> 5;
    if (n_tiles > 0) load_tile(0, 0);

    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 32);
        if (kt + 1 < n_tiles) cp_async_wait_1();
        else cp_async_wait_0();
        __syncthreads();

        int stg = kt & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[2][4], br[4][2];
            int k_off = ks * 16;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c8 = k_off + ((lane >> 4) * 8);
                int sw_c = c8 ^ (((r >> 1) & 3) << 3);
                ldmatrix_x4(ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], &u.s.sm_A[stg][r * 32 + sw_c]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 8 + (lane & 7);
                int c8 = k_off + (((lane >> 3) & 1) * 8);
                int sw_c = c8 ^ (((r >> 1) & 3) << 3);
                ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_B[stg][r * 32 + sw_c]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_m16n8k16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                 ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], br[ni][0], br[ni][1],
                                 acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
        }
        __syncthreads();
    }

    auto apply_act = [&](float v) -> float {
        if (act == 1) return fmaxf(v, 0.0f);
        if (act == 2) return fast_silu(v);
        return v;
    };

    const float* bf = (const float*)bias;
    const u16* bh = (const u16*)bias;
    if (out_f32) {
        float* C32 = (float*)C;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int lc = wn + ni * 8 + tig * 2;
            int gc = n_blk + lc;
            if (gc < N) {
                float b0 = bf ? (bias_f32 ? bf[gc] : h2f(bh[gc])) : 0.0f;
                float b1 = bf ? (bias_f32 ? bf[gc + 1] : h2f(bh[gc + 1])) : 0.0f;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int gr0 = m_blk + wm + mi * 16 + gid;
                    int gr1 = gr0 + 8;
                    if (gr0 < M) { C32[(long long)gr0 * N + gc] = apply_act(acc[mi][ni][0] + b0); C32[(long long)gr0 * N + gc + 1] = apply_act(acc[mi][ni][1] + b1); }
                    if (gr1 < M) { C32[(long long)gr1 * N + gc] = apply_act(acc[mi][ni][2] + b0); C32[(long long)gr1 * N + gc + 1] = apply_act(acc[mi][ni][3] + b1); }
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int lc = wn + ni * 8 + tig * 2;
        int gc = n_blk + lc;
        float b0 = (bf && gc < N) ? (bias_f32 ? bf[gc] : h2f(bh[gc])) : 0.0f;
        float b1 = (bf && gc + 1 < N) ? (bias_f32 ? bf[gc + 1] : h2f(bh[gc + 1])) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int lr0 = wm + mi * 16 + gid;
            *(u32*)(&u.sm_C[lr0 * 72 + lc])       = pack_h2(apply_act(acc[mi][ni][0] + b0), apply_act(acc[mi][ni][1] + b1));
            *(u32*)(&u.sm_C[(lr0 + 8) * 72 + lc]) = pack_h2(apply_act(acc[mi][ni][2] + b0), apply_act(acc[mi][ni][3] + b1));
        }
    }
    __syncthreads();
    u16* C16 = (u16*)C;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx8 = s * 128 + tid;
        int r = idx8 >> 3;
        int c8 = (idx8 & 7) * 8;
        int gm = m_blk + r;
        int gn = n_blk + c8;
        if (gm < M && gn < N) *(uint4*)(C16 + (long long)gm * N + gn) = *(const uint4*)(&u.sm_C[r * 72 + c8]);
    }
}

extern "C" __global__ void f16_mma_128x64_2s(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ bias,
    void* __restrict__ C,
    int M, int K, int N,
    int act, int bias_f32, int out_f32
) {
    int n_blk = blockIdx.x * 64;
    int m_blk = blockIdx.y * 128;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;

    __shared__ union {
        struct {
            __align__(16) u16 sm_A[2][128 * 32];
            __align__(16) u16 sm_B[2][64 * 32];
        } s;
        __align__(16) u16 sm_C[128 * 72];
    } u;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    auto load_tile = [&](int stg, int k0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx8 = s * 256 + tid;
            int r = idx8 >> 2;
            int c8 = (idx8 & 3) * 8;
            int sw_c = c8 ^ (((r >> 1) & 3) << 3);
            int gm = m_blk + r;
            int gk = k0 + c8;
            bool okA = (gm < M && gk < K);
            cp_async_16_cg_z(&u.s.sm_A[stg][r * 32 + sw_c], okA ? (A + (long long)gm * K + gk) : A, okA);
        }
        {
            int r = tid >> 2;
            int c8 = (tid & 3) * 8;
            int sw_c = c8 ^ (((r >> 1) & 3) << 3);
            int gn = n_blk + r;
            int gk = k0 + c8;
            bool okB = (gn < N && gk < K);
            cp_async_16_cg_z(&u.s.sm_B[stg][r * 32 + sw_c], okB ? (B + (long long)gn * K + gk) : B, okB);
        }
        cp_async_commit();
    };

    int n_tiles = (K + 31) >> 5;
    if (n_tiles > 0) load_tile(0, 0);

    for (int kt = 0; kt < n_tiles; ++kt) {
        if (kt + 1 < n_tiles) load_tile((kt + 1) & 1, (kt + 1) * 32);
        if (kt + 1 < n_tiles) cp_async_wait_1();
        else cp_async_wait_0();
        __syncthreads();

        int stg = kt & 1;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 ar[2][4], br[4][2];
            int k_off = ks * 16;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm + mi * 16 + (lane & 15);
                int c8 = k_off + ((lane >> 4) * 8);
                int sw_c = c8 ^ (((r >> 1) & 3) << 3);
                ldmatrix_x4(ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], &u.s.sm_A[stg][r * 32 + sw_c]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int r = wn + ni * 8 + (lane & 7);
                int c8 = k_off + (((lane >> 3) & 1) * 8);
                int sw_c = c8 ^ (((r >> 1) & 3) << 3);
                ldmatrix_x2(br[ni][0], br[ni][1], &u.s.sm_B[stg][r * 32 + sw_c]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_m16n8k16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                 ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], br[ni][0], br[ni][1],
                                 acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
        }
        __syncthreads();
    }

    auto apply_act = [&](float v) -> float {
        if (act == 1) return fmaxf(v, 0.0f);
        if (act == 2) return fast_silu(v);
        return v;
    };

    const float* bf = (const float*)bias;
    const u16* bh = (const u16*)bias;
    if (out_f32) {
        float* C32 = (float*)C;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int lc = wn + ni * 8 + tig * 2;
            int gc = n_blk + lc;
            if (gc < N) {
                float b0 = bf ? (bias_f32 ? bf[gc] : h2f(bh[gc])) : 0.0f;
                float b1 = bf ? (bias_f32 ? bf[gc + 1] : h2f(bh[gc + 1])) : 0.0f;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int gr0 = m_blk + wm + mi * 16 + gid;
                    int gr1 = gr0 + 8;
                    if (gr0 < M) { C32[(long long)gr0 * N + gc] = apply_act(acc[mi][ni][0] + b0); C32[(long long)gr0 * N + gc + 1] = apply_act(acc[mi][ni][1] + b1); }
                    if (gr1 < M) { C32[(long long)gr1 * N + gc] = apply_act(acc[mi][ni][2] + b0); C32[(long long)gr1 * N + gc + 1] = apply_act(acc[mi][ni][3] + b1); }
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int lc = wn + ni * 8 + tig * 2;
        int gc = n_blk + lc;
        float b0 = (bf && gc < N) ? (bias_f32 ? bf[gc] : h2f(bh[gc])) : 0.0f;
        float b1 = (bf && gc + 1 < N) ? (bias_f32 ? bf[gc + 1] : h2f(bh[gc + 1])) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int lr0 = wm + mi * 16 + gid;
            *(u32*)(&u.sm_C[lr0 * 72 + lc])       = pack_h2(apply_act(acc[mi][ni][0] + b0), apply_act(acc[mi][ni][1] + b1));
            *(u32*)(&u.sm_C[(lr0 + 8) * 72 + lc]) = pack_h2(apply_act(acc[mi][ni][2] + b0), apply_act(acc[mi][ni][3] + b1));
        }
    }
    __syncthreads();
    u16* C16 = (u16*)C;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx8 = s * 256 + tid;
        int r = idx8 >> 3;
        int c8 = (idx8 & 7) * 8;
        int gm = m_blk + r;
        int gn = n_blk + c8;
        if (gm < M && gn < N) *(uint4*)(C16 + (long long)gm * N + gn) = *(const uint4*)(&u.sm_C[r * 72 + c8]);
    }
}

extern "C" __global__ void stft_512_mel(
    const short* __restrict__ pcm,
    const long long* __restrict__ starts,
    const int* __restrict__ lens,
    const float* __restrict__ win,
    const float* __restrict__ mel_fb,
    const int* __restrict__ mel_rng,
    float* __restrict__ mel_out,
    int T_mel,
    float pre_emp
) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int ln = lens[b];
    int fl = ln / 160 + 1;
    long long out_off = (long long)(b * T_mel + t) * 128;
    if (t >= fl) {
        mel_out[out_off + tid] = 0.0f;
        return;
    }

    __shared__ float2 sm[256];
    __shared__ float sm_pwr[257];
    long long st = starts[b];
    auto get_s = [&](int m) -> float {
        if (m < 56 || m >= 456) return 0.0f;
        int idx = t * 160 - 200 + (m - 56);
        if (idx < 0 || idx >= ln) return 0.0f;
        float cur = (float)pcm[st + idx] * (1.0f / 32768.0f);
        if (idx > 0) cur -= pre_emp * ((float)pcm[st + idx - 1] * (1.0f / 32768.0f));
        return cur * win[m - 56];
    };

    for (int i = 0; i < 2; ++i) {
        int n = tid + i * 128;
        float ev = get_s(2 * n);
        float od = get_s(2 * n + 1);
        int br = __brev(n) >> 24;
        sm[br] = make_float2(ev, od);
    }
    __syncthreads();

    const float TWO_PI = 6.2831853071795864769f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int half = 1 << s;
        int step = half << 1;
        int j = tid & (half - 1);
        int grp = tid >> s;
        int i0 = grp * step + j;
        int i1 = i0 + half;
        float ang = -TWO_PI * (float)j / (float)step;
        float c, si;
        __sincosf(ang, &si, &c);
        float2 u = sm[i0];
        float2 v = sm[i1];
        float vr = v.x * c - v.y * si;
        float vi = v.x * si + v.y * c;
        sm[i0] = make_float2(u.x + vr, u.y + vi);
        sm[i1] = make_float2(u.x - vr, u.y - vi);
        __syncthreads();
    }

    if (tid == 0) {
        float2 z0 = sm[0];
        float x0 = z0.x + z0.y;
        float x256 = z0.x - z0.y;
        sm_pwr[0] = x0 * x0;
        sm_pwr[256] = x256 * x256;
        float2 z128 = sm[128];
        sm_pwr[128] = z128.x * z128.x + z128.y * z128.y;
    } else {
        int k = tid;
        float2 zk = sm[k];
        float2 zmk = sm[256 - k];
        float ex = 0.5f * (zk.x + zmk.x),  ey = 0.5f * (zk.y - zmk.y);
        float ox = 0.5f * (zk.y + zmk.y),  oy = -0.5f * (zk.x - zmk.x);
        float ang = -TWO_PI * (float)k * (1.0f / 512.0f);
        float c, si;
        __sincosf(ang, &si, &c);
        float wx = ox * c - oy * si;
        float wy = ox * si + oy * c;
        float rx = ex + wx,  ry = ey + wy;
        float cx = ex - wx,  cy = ey - wy;
        sm_pwr[k]       = rx * rx + ry * ry;
        sm_pwr[256 - k] = cx * cx + cy * cy;
    }
    __syncthreads();

    int lo = mel_rng[tid * 2];
    int hi = mel_rng[tid * 2 + 1];
    const float* fb_row = mel_fb + tid * 257;
    float acc = 0.0f;
    for (int k = lo; k < hi; ++k) {
        acc += sm_pwr[k] * fb_row[k];
    }
    mel_out[out_off + tid] = acc;
}

extern "C" __global__ void mel_log_norm_f16(
    const float* __restrict__ mel,
    const int* __restrict__ fls,
    u16* __restrict__ out,
    int T_mel,
    float guard,
    float norm_eps
) {
    int c = blockIdx.x * 32 + threadIdx.x;
    int ty = threadIdx.y;
    int b = blockIdx.y;
    int fl = fls[b];
    const float* inp = mel + (long long)b * T_mel * 128;

    float sum = 0.0f;
    for (int t = ty; t < fl; t += 8) {
        sum += logf(inp[(long long)t * 128 + c] + guard);
    }
    __shared__ float sm[8][32];
    sm[ty][threadIdx.x] = sum;
    __syncthreads();
    if (ty == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int y = 0; y < 8; ++y) s += sm[y][threadIdx.x];
        sm[0][threadIdx.x] = s / (float)fl;
    }
    __syncthreads();
    float mean = sm[0][threadIdx.x];

    float vsum = 0.0f;
    for (int t = ty; t < fl; t += 8) {
        float d = logf(inp[(long long)t * 128 + c] + guard) - mean;
        vsum += d * d;
    }
    __syncthreads();
    sm[ty][threadIdx.x] = vsum;
    __syncthreads();
    if (ty == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int y = 0; y < 8; ++y) s += sm[y][threadIdx.x];
        float var = (fl > 1) ? (s / (float)(fl - 1)) : 0.0f;
        sm[1][threadIdx.x] = 1.0f / (sqrtf(var) + norm_eps);
    }
    __syncthreads();
    float inv_std = sm[1][threadIdx.x];

    u16* dst = out + (long long)b * T_mel * 128;
    for (int t = ty; t < T_mel; t += 8) {
        if (t < fl) {
            float lv = logf(inp[(long long)t * 128 + c] + guard);
            dst[(long long)t * 128 + c] = f2h((lv - mean) * inv_std);
        } else {
            dst[(long long)t * 128 + c] = (u16)0;
        }
    }
}

extern "C" __global__ void pre_conv0_dw2_fused(
    const u16* __restrict__ inp,
    const u16* __restrict__ w0,
    const u16* __restrict__ b0,
    const u16* __restrict__ w2,
    const u16* __restrict__ b2,
    u16* __restrict__ out,
    const int* __restrict__ fls,
    int T0, int T1, int T2
) {
    int c_blk = blockIdx.x * 64;
    int to_base = blockIdx.y * 16;
    int b = blockIdx.z;
    int fl_b = fls[b];
    int T1_b = (fl_b + 1) >> 1;
    int T2_b = (T1_b + 1) >> 1;
    if (to_base >= T2_b) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tig = lane & 3;

    __shared__ __align__(16) u16 sm_c0[3][64 * 64];
    __shared__ __align__(16) u16 sm_A[64 * 24];
    __shared__ __align__(16) u16 sm_W0[64 * 16];
    __shared__ __align__(16) u16 sm_W2[9 * 64];
    __shared__ float sm_b0[64];
    __shared__ float sm_b2[64];

    if (tid < 128) {
        int r = tid >> 1;
        int k8 = (tid & 1) * 8;
        int sw = k8 ^ ((r & 1) << 3);
        *(uint4*)(sm_W0 + r * 16 + sw) = *(const uint4*)(w0 + (c_blk + r) * 16 + k8);
    }
    if (tid < 72) {
        int k = tid >> 3;
        int ch8 = (tid & 7) * 8;
        *(uint4*)(sm_W2 + k * 64 + ch8) = *(const uint4*)(w2 + k * 256 + c_blk + ch8);
    }
    if (tid < 64) {
        sm_b0[tid] = h2f(b0[c_blk + tid]);
        sm_b2[tid] = h2f(b2[c_blk + tid]);
    }
    __syncthreads();

    u32 br0[8], br1[8];
    float rb0[8], rb1[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int nc = nt * 8 + (lane & 7);
        int kc = ((lane >> 3) & 1) * 8;
        int sw = kc ^ ((nc & 1) << 3);
        ldmatrix_x2(br0[nt], br1[nt], sm_W0 + nc * 16 + sw);
        int col = nt * 8 + tig * 2;
        rb0[nt] = sm_b0[col];
        rb1[nt] = sm_b0[col + 1];
    }

    const u16* bp = inp + (long long)b * T0 * 128;

    auto compute_t1_row = [&](int t1, int slot) {
        if (t1 < 0 || t1 >= T1_b) {
            #pragma unroll
            for (int s = 0; s < 4; ++s)
                *(uint4*)(&sm_c0[slot][(s * 128 + tid) * 8]) = make_uint4(0,0,0,0);
            __syncthreads();
            return;
        }
        if (tid < 64) {
            int f1 = tid;
            int it0 = t1 * 2 - 1;
            int if0 = f1 * 2 - 1;
            u16* dst = sm_A + f1 * 24;
            int idx = 0;
            #pragma unroll
            for (int dt = 0; dt < 3; ++dt) {
                int tt = it0 + dt;
                bool ok_t = (tt >= 0 && tt < fl_b);
                #pragma unroll
                for (int df = 0; df < 3; ++df) {
                    int ff = if0 + df;
                    dst[idx++] = (ok_t && ff >= 0 && ff < 128) ? bp[(long long)tt * 128 + ff] : (u16)0;
                }
            }
            #pragma unroll
            for (int k = 9; k < 16; ++k) dst[k] = 0;
        }
        __syncthreads();

        u32 ar[4];
        ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], sm_A + (wid * 16 + (lane & 15)) * 24 + ((lane >> 4) * 8));
        u16* dst_s = &sm_c0[slot][0];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c0=0, c1=0, c2=0, c3=0;
            mma_m16n8k16(c0, c1, c2, c3, ar[0], ar[1], ar[2], ar[3], br0[nt], br1[nt], 0,0,0,0);
            int col = nt * 8 + tig * 2;
            c0 = fast_silu(c0 + rb0[nt]); c1 = fast_silu(c1 + rb1[nt]);
            c2 = fast_silu(c2 + rb0[nt]); c3 = fast_silu(c3 + rb1[nt]);
            *(u32*)(dst_s + (wid * 16 + gid) * 64 + col)     = pack_h2(c0, c1);
            *(u32*)(dst_s + (wid * 16 + gid + 8) * 64 + col) = pack_h2(c2, c3);
        }
        __syncthreads();
    };

    int t1_init = to_base * 2 - 1;
    compute_t1_row(t1_init, 0);
    compute_t1_row(t1_init + 1, 1);

    int dt_lim = min(16, T2_b - to_base);
    int s0 = 0, s1 = 1, s2 = 2;
    for (int dt = 0; dt < dt_lim; ++dt) {
        int to = to_base + dt;
        compute_t1_row(to * 2 + 1, s2);

        u16* dst_base = out + ((long long)b * T2 + to) * 32 * 256 + c_blk;
        int slots[3] = {s0, s1, s2};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = p * 128 + tid;
            int fo = idx >> 3;
            int ch8 = (idx & 7) * 8;
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = sm_b2[ch8 + i];
            int if0 = fo * 2 - 1;
            #pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                int sl = slots[rt];
                #pragma unroll
                for (int df = 0; df < 3; ++df) {
                    int ff = if0 + df;
                    if (ff >= 0 && ff < 64) {
                        uint4 xu = *(const uint4*)(&sm_c0[sl][ff * 64 + ch8]);
                        uint4 wu = *(const uint4*)(&sm_W2[(rt * 3 + df) * 64 + ch8]);
                        float xf[8], wf[8];
                        u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
                        u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
                        u32_to_2f(wu.x, wf[0], wf[1]); u32_to_2f(wu.y, wf[2], wf[3]);
                        u32_to_2f(wu.z, wf[4], wf[5]); u32_to_2f(wu.w, wf[6], wf[7]);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[i] += xf[i] * wf[i];
                    }
                }
            }
            u32 o4[4] = {pack_h2(acc[0], acc[1]), pack_h2(acc[2], acc[3]), pack_h2(acc[4], acc[5]), pack_h2(acc[6], acc[7])};
            *(uint4*)(dst_base + (long long)fo * 256 + ch8) = *(uint4*)o4;
        }
        __syncthreads();
        compute_t1_row(to * 2 + 2, s0);
        int tmp = s1; s1 = s0; s0 = s2; s2 = tmp;
    }
}

extern "C" __global__ void pre_dwconv3x3_s2_256(
    const u16* __restrict__ inp,
    const u16* __restrict__ w,
    const u16* __restrict__ bias,
    u16* __restrict__ out,
    const int* __restrict__ fls,
    int T_in,
    int F_in,
    int T_out,
    int F_out
) {
    int fo = blockIdx.x;
    int to = blockIdx.y;
    int b  = blockIdx.z;
    int c  = threadIdx.x * 8;
    int fl_b = fls[b];
    int T1_b = (fl_b + 1) >> 1;
    int T2_b = (T1_b + 1) >> 1;
    int Te_b = (T2_b + 1) >> 1;
    if (to >= Te_b) {
        *(uint4*)(out + (((long long)b * T_out + to) * F_out + fo) * 256 + c) = make_uint4(0, 0, 0, 0);
        return;
    }
    uint4 bu = *(const uint4*)(bias + c);
    float acc[8];
    u32_to_2f(bu.x, acc[0], acc[1]); u32_to_2f(bu.y, acc[2], acc[3]);
    u32_to_2f(bu.z, acc[4], acc[5]); u32_to_2f(bu.w, acc[6], acc[7]);
    int it0 = to * 2 - 1;
    int if0 = fo * 2 - 1;
    const u16* bp = inp + (long long)b * T_in * F_in * 256 + c;
    int kidx = 0;
    #pragma unroll
    for (int dt = 0; dt < 3; ++dt) {
        int tt = it0 + dt;
        #pragma unroll
        for (int df = 0; df < 3; ++df) {
            int ff = if0 + df;
            if (tt >= 0 && tt < T2_b && ff >= 0 && ff < F_in) {
                uint4 xu = *(const uint4*)(bp + ((long long)tt * F_in + ff) * 256);
                uint4 wu = *(const uint4*)(w + kidx * 256 + c);
                float xf[8], wf[8];
                u32_to_2f(xu.x, xf[0], xf[1]); u32_to_2f(xu.y, xf[2], xf[3]);
                u32_to_2f(xu.z, xf[4], xf[5]); u32_to_2f(xu.w, xf[6], xf[7]);
                u32_to_2f(wu.x, wf[0], wf[1]); u32_to_2f(wu.y, wf[2], wf[3]);
                u32_to_2f(wu.z, wf[4], wf[5]); u32_to_2f(wu.w, wf[6], wf[7]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += xf[i] * wf[i];
            }
            ++kidx;
        }
    }
    u32 o[4] = {pack_h2(acc[0], acc[1]), pack_h2(acc[2], acc[3]), pack_h2(acc[4], acc[5]), pack_h2(acc[6], acc[7])};
    *(uint4*)(out + (((long long)b * T_out + to) * F_out + fo) * 256 + c) = *(uint4*)o;
}
"""


def compile_cubin(ptx_bytes, out_dir):
    """Compile the kernels for this GPU now. If it fails, the runner does it on its first run."""
    nvcuda, ctx = None, ctypes.c_void_p()
    try:
        nvcuda = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # System32 only
        dev, maj, min_ = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        if (nvcuda.cuInit(0) or nvcuda.cuDeviceGet(ctypes.byref(dev), 0)
                or nvcuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev)
                or nvcuda.cuDeviceGetAttribute(ctypes.byref(min_), 76, dev)
                or nvcuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)):  # linking needs a current context
            raise RuntimeError("no usable CUDA device")
        nvcuda.cuLinkCreate_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        nvcuda.cuLinkCreate_v2.restype = ctypes.c_int
        nvcuda.cuLinkAddData_v2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p)]
        nvcuda.cuLinkAddData_v2.restype = ctypes.c_int
        nvcuda.cuLinkComplete.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
        nvcuda.cuLinkComplete.restype = ctypes.c_int
        nvcuda.cuLinkDestroy.argtypes = [ctypes.c_void_p]
        nvcuda.cuLinkDestroy.restype = ctypes.c_int

        ls = ctypes.c_void_p()
        if nvcuda.cuLinkCreate_v2(0, None, None, ctypes.byref(ls)):
            raise RuntimeError("cuLinkCreate failed")
        try:
            buf = ctypes.create_string_buffer(ptx_bytes)
            cp, csz = ctypes.c_void_p(), ctypes.c_size_t()
            if (nvcuda.cuLinkAddData_v2(ls, 1, buf, len(ptx_bytes), b"kernels.ptx", 0, None, None)
                    or nvcuda.cuLinkComplete(ls, ctypes.byref(cp), ctypes.byref(csz))):
                raise RuntimeError("kernel linking failed")
            (Path(out_dir) / f"kernels_sm{maj.value}{min_.value}.cubin").write_bytes(ctypes.string_at(cp.value, csz.value))
        finally:
            nvcuda.cuLinkDestroy(ls)
    except Exception as e:
        print(f"Note: kernels will be compiled on the first run ({e}).")
    finally:
        if ctx.value:
            nvcuda.cuCtxDestroy_v2(ctx)


def compile_ptx(src_str, ptx_path):
    torch_lib = str(Path(torch.__file__).resolve().parent / "lib")
    os.add_dll_directory(torch_lib)
    os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
    _ = ctypes.CDLL(os.path.join(torch_lib, "nvrtc-builtins64_124.dll"))
    nvrtc = ctypes.CDLL(os.path.join(torch_lib, "nvrtc64_120_0.dll"))
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_str.encode("utf-8"), b"kernels.cu", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=compute_86")
    rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
    if rc != 0:
        lsz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
        log = ctypes.create_string_buffer(lsz.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.value.decode("utf-8", "replace"))
    sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
    ptx = ctypes.create_string_buffer(sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    ptx_bytes = ptx.raw[:-1]
    Path(ptx_path).write_bytes(ptx_bytes)
    compile_cubin(ptx_bytes, Path(ptx_path).parent)


def read_gguf(path, skip_prefixes=("ts.",)):
    def rstr(f):
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def rval(f, t):
        if t in (0, 1, 7):
            return struct.unpack("<B" if t != 1 else "<b", f.read(1))[0]
        if t in (2, 3):
            return struct.unpack("<H" if t == 2 else "<h", f.read(2))[0]
        if t in (4, 5, 6):
            return struct.unpack("<I" if t == 4 else ("<i" if t == 5 else "<f"), f.read(4))[0]
        if t in (10, 11, 12):
            return struct.unpack("<Q" if t == 10 else ("<q" if t == 11 else "<d"), f.read(8))[0]
        if t == 8:
            return rstr(f)
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            sz = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}.get(et)
            if sz and ln > 64:
                fmt = {0: "B", 1: "b", 7: "B", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 10: "Q", 11: "q", 12: "d"}[et]
                return np.frombuffer(f.read(sz * ln), dtype=np.dtype("<" + fmt)).tolist()
            return [rval(f, et) for _ in range(ln)]
        raise ValueError(f"Unknown GGUF type {t}")

    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        kvs = {}
        for _ in range(nkv):
            k = rstr(f)
            vt, = struct.unpack("<I", f.read(4))
            kvs[k] = rval(f, vt)
        align = kvs.get("general.alignment", 32)
        infos = []
        for _ in range(nt):
            nm = rstr(f)
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            infos.append((nm, dims, tt, off))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align

        tensors = {}
        for nm, dims, tt, off in infos:
            if any(nm.startswith(p) for p in skip_prefixes):
                continue
            f.seek(data_start + off)
            numel = 1
            for d in dims:
                numel *= d
            pt_shape = tuple(reversed(dims))
            if tt == 0:
                arr = np.frombuffer(f.read(4 * numel), dtype="<f4").reshape(pt_shape).copy()
                tensors[nm] = torch.from_numpy(arr)
            elif tt == 8:
                nb = numel // 32
                raw = np.frombuffer(f.read(34 * nb), dtype=np.uint8).reshape(nb, 34)
                scales = raw[:, :2].view(np.float16).astype(np.float32)
                qs = raw[:, 2:].view(np.int8).astype(np.float32)
                arr = (scales * qs).reshape(pt_shape)
                tensors[nm] = torch.from_numpy(arr)
            else:
                raise ValueError(f"Unsupported type {tt} for {nm}")
    return kvs, tensors


def build_fe_and_vad_weights(kvs, t, vt, out_dir):
    out_dir = Path(out_dir)
    chunks = []
    layout = {}
    cur_off = 0

    def add_arr(name, arr_np):
        nonlocal cur_off
        a = np.ascontiguousarray(arr_np)
        raw = a.tobytes()
        layout[name] = {"offset": cur_off, "nbytes": len(raw), "shape": list(a.shape), "dtype": str(a.dtype)}
        pad = (-len(raw)) % 256
        chunks.append(raw + (b"\x00" * pad))
        cur_off += len(raw) + pad

    # Silero VAD v6.2 weights
    add_arr("vad_stft_win", vt["frontend.stft_basis"].numpy()[0, :256].astype(np.float32))
    e0_wh = np.zeros((128, 400), dtype=np.float16)
    e0_wh[:, :387] = vt["enc.0.conv.weight"].permute(0, 2, 1).reshape(128, 387).numpy().astype(np.float16)
    add_arr("vad_e0_wh", e0_wh)
    add_arr("vad_e0_b", vt["enc.0.conv.bias"].numpy().astype(np.float32))
    add_arr("vad_e1_wh", vt["enc.1.conv.weight"].permute(0, 2, 1).reshape(64, 384).numpy().astype(np.float16))
    add_arr("vad_e1_b", vt["enc.1.conv.bias"].numpy().astype(np.float32))
    add_arr("vad_e2_w16", vt["enc.2.conv.weight"][:, :, 1:].permute(0, 2, 1).reshape(64, 128).numpy().astype(np.float16))
    add_arr("vad_e2_b", vt["enc.2.conv.bias"].numpy().astype(np.float32))
    add_arr("vad_e3_w16", vt["enc.3.conv.weight"][:, :, 1].numpy().astype(np.float16))
    add_arr("vad_e3_b", vt["enc.3.conv.bias"].numpy().astype(np.float32))
    add_arr("vad_l_ih16", vt["lstm.weight_ih"].numpy().astype(np.float16))
    add_arr("vad_l_hh", vt["lstm.weight_hh"].numpy().T.astype(np.float32))
    add_arr("vad_l_b", (vt["lstm.bias_ih"] + vt["lstm.bias_hh"]).numpy().astype(np.float32))
    add_arr("vad_h_w", vt["head.weight"].numpy().astype(np.float32))

    # Cohere Frontend + Pre-Encode weights
    add_arr("fe_win", t["frontend.window"].numpy().astype(np.float32))
    fb = t["frontend.mel_filterbank"].numpy().astype(np.float32)
    add_arr("fe_mel_fb", fb)
    mel_rng = np.array([
        (int((r != 0).argmax()), int(257 - (r[::-1] != 0).argmax())) if (r != 0).any() else (0, 0)
        for r in fb
    ], dtype=np.int32)
    add_arr("fe_mel_rng", mel_rng)
    c0_w = np.zeros((256, 16), dtype=np.float16)
    c0_w[:, :9] = t["enc.pre_encode.conv.0.weight"].reshape(256, 9).numpy().astype(np.float16)
    add_arr("fe_c0_w", c0_w)
    add_arr("fe_c0_b", t["enc.pre_encode.conv.0.bias"].numpy().astype(np.float16))
    add_arr("fe_c2_w", t["enc.pre_encode.conv.2.weight"].squeeze(1).reshape(256, 9).t().numpy().astype(np.float16))
    add_arr("fe_c2_b", t["enc.pre_encode.conv.2.bias"].numpy().astype(np.float16))
    add_arr("fe_c3_w", t["enc.pre_encode.conv.3.weight"].reshape(256, 256).numpy().astype(np.float16))
    add_arr("fe_c3_b", t["enc.pre_encode.conv.3.bias"].numpy().astype(np.float16))
    add_arr("fe_c5_w", t["enc.pre_encode.conv.5.weight"].squeeze(1).reshape(256, 9).t().numpy().astype(np.float16))
    add_arr("fe_c5_b", t["enc.pre_encode.conv.5.bias"].numpy().astype(np.float16))
    add_arr("fe_c6_w", t["enc.pre_encode.conv.6.weight"].reshape(256, 256).numpy().astype(np.float16))
    add_arr("fe_c6_b", t["enc.pre_encode.conv.6.bias"].numpy().astype(np.float16))
    ow_perm = t["enc.pre_encode.out.weight"].reshape(768, 256, 16).permute(0, 2, 1).reshape(768, 4096).numpy().astype(np.float16)
    add_arr("fe_ow", ow_perm)
    add_arr("fe_ob", t["enc.pre_encode.out.bias"].numpy().astype(np.float16))

    (out_dir / "fe_weights.bin").write_bytes(b"".join(chunks))
    (out_dir / "fe_layout.json").write_text(json.dumps({"total_bytes": cur_off, "tensors": layout}, indent=1), encoding="utf-8")


def build_encoder_weights(kvs, t, out_dir):
    out_dir = Path(out_dir)
    bn_eps = float(kvs["stt.cohere_v2.encoder.conv_bn_eps_f64"])
    hd = int(kvs["stt.cohere_v2.encoder.head_dim"])

    inv_f = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    frq = np.outer(np.arange(1024, dtype=np.float32), inv_f)

    chunks = []
    layout = {}
    cur_off = 0

    def add_arr(name, arr_np):
        nonlocal cur_off
        a = np.ascontiguousarray(arr_np)
        raw = a.tobytes()
        layout[name] = {"offset": cur_off, "nbytes": len(raw), "shape": list(a.shape), "dtype": str(a.dtype)}
        pad = (-len(raw)) % 256
        chunks.append(raw + (b"\x00" * pad))
        cur_off += len(raw) + pad

    def add_i8_g64(prefix, w_pt):
        n_out, k_in = w_pt.shape
        wf = w_pt.float().reshape(n_out, k_in // 64, 64)
        sc = wf.abs().amax(dim=2, keepdim=True).clamp(min=1e-6) / 127.0
        wi = torch.clamp(torch.round(wf / sc), -127, 127).to(torch.int8).reshape(n_out, k_in)
        add_arr(f"{prefix}_wi", wi.numpy())
        add_arr(f"{prefix}_sc", sc.squeeze(2).t().contiguous().numpy().astype(np.float32))

    add_arr("enc_cos", np.cos(frq).astype(np.float16))
    add_arr("enc_sin", np.sin(frq).astype(np.float16))
    add_arr("enc_final_norm", t["enc.final_norm.weight"].numpy().astype(np.float16))
    add_i8_g64("enc_proj", t["enc_dec_proj.weight"])

    q_scale = (hd ** -0.5) * 1.4426950408889634
    for i in range(int(kvs["stt.cohere_v2.encoder.n_layers"])):
        p = f"enc.blocks.{i}"
        for nm, short in (("norm_ff1.weight", "norm_ff1"), ("norm_attn.weight", "norm_attn"),
                          ("norm_conv.weight", "norm_conv"), ("norm_ff2.weight", "norm_ff2"),
                          ("ff1.down_proj.bias", "ff1_dn_b"), ("ff2.down_proj.bias", "ff2_dn_b"),
                          ("attn.linear_out.bias", "out_b"),
                          ("conv.pointwise1.bias", "pw1_b"), ("conv.pointwise2.bias", "pw2_b")):
            add_arr(f"e{i}_{short}", t[f"{p}.{nm}"].numpy().astype(np.float16))

        gu1_b = torch.cat([t[f"{p}.ff1.gate_proj.bias"], t[f"{p}.ff1.up_proj.bias"]], dim=0)
        gu2_b = torch.cat([t[f"{p}.ff2.gate_proj.bias"], t[f"{p}.ff2.up_proj.bias"]], dim=0)
        add_arr(f"e{i}_ff1_gu_b", gu1_b.numpy().astype(np.float16))
        add_arr(f"e{i}_ff2_gu_b", gu2_b.numpy().astype(np.float16))
        gu1_w = torch.cat([t[f"{p}.ff1.gate_proj.weight"], t[f"{p}.ff1.up_proj.weight"]], dim=0)
        gu2_w = torch.cat([t[f"{p}.ff2.gate_proj.weight"], t[f"{p}.ff2.up_proj.weight"]], dim=0)
        add_i8_g64(f"e{i}_ff1_gu", gu1_w)
        add_i8_g64(f"e{i}_ff2_gu", gu2_w)
        add_i8_g64(f"e{i}_ff1_dn", t[f"{p}.ff1.down_proj.weight"])
        add_i8_g64(f"e{i}_ff2_dn", t[f"{p}.ff2.down_proj.weight"])

        qkv_w = torch.cat([t[f"{p}.attn.linear_q.weight"], t[f"{p}.attn.linear_k.weight"], t[f"{p}.attn.linear_v.weight"]], dim=0)
        add_i8_g64(f"e{i}_qkv", qkv_w)
        add_i8_g64(f"e{i}_out", t[f"{p}.attn.linear_out.weight"])
        add_arr(f"e{i}_qn", (t[f"{p}.attn.q_norm.weight"].float().numpy() * q_scale).astype(np.float16))
        add_arr(f"e{i}_kn", t[f"{p}.attn.k_norm.weight"].numpy().astype(np.float16))
        add_i8_g64(f"e{i}_pw1", t[f"{p}.conv.pointwise1.weight"])
        add_i8_g64(f"e{i}_pw2", t[f"{p}.conv.pointwise2.weight"])

        sc = t[f"{p}.conv.bn.weight"].float() / torch.sqrt(t[f"{p}.conv.bn.running_var"].float() + bn_eps)
        dw_w_pt = (t[f"{p}.conv.depthwise.weight"].float() * sc.view(-1, 1, 1)).half()
        dw_b_pt = ((t[f"{p}.conv.depthwise.bias"].float() - t[f"{p}.conv.bn.running_mean"].float()) * sc + t[f"{p}.conv.bn.bias"].float()).half()
        add_arr(f"e{i}_dw_w", dw_w_pt.squeeze(1).t().contiguous().numpy().astype(np.float16))
        add_arr(f"e{i}_dw_b", dw_b_pt.numpy().astype(np.float16))

    (out_dir / "enc_weights.bin").write_bytes(b"".join(chunks))
    (out_dir / "enc_layout.json").write_text(json.dumps({"total_bytes": cur_off, "tensors": layout}, indent=1), encoding="utf-8")


def build_decoder_weights(kvs, t, out_dir):
    out_dir = Path(out_dir)
    hd = int(kvs["stt.cohere_v2.decoder.head_dim"])
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    freqs = np.outer(np.arange(520, dtype=np.float32), inv_freq)

    chunks = []
    layout = {}
    cur_off = 0

    def add_arr(name, arr_np):
        nonlocal cur_off
        a = np.ascontiguousarray(arr_np)
        raw = a.tobytes()
        layout[name] = {"offset": cur_off, "nbytes": len(raw), "shape": list(a.shape), "dtype": str(a.dtype)}
        pad = (-len(raw)) % 256
        chunks.append(raw + (b"\x00" * pad))
        cur_off += len(raw) + pad

    def add_i8(prefix, w_pt):
        wf = w_pt.float().numpy()
        sc = np.maximum(np.abs(wf).max(axis=1, keepdims=True), 1e-6) / 127.0
        wi = np.clip(np.round(wf / sc), -127, 127).astype(np.int8)
        add_arr(f"{prefix}_wi", wi)
        add_arr(f"{prefix}_sc", sc.reshape(-1).astype(np.float32))

    def add_i8_g64(prefix, w_pt):
        n_out, k_in = w_pt.shape
        wf = w_pt.float().reshape(n_out, k_in // 64, 64)
        sc = wf.abs().amax(dim=2, keepdim=True).clamp(min=1e-6) / 127.0
        wi = torch.clamp(torch.round(wf / sc), -127, 127).to(torch.int8).reshape(n_out, k_in)
        add_arr(f"{prefix}_wi", wi.numpy())
        add_arr(f"{prefix}_sc", sc.squeeze(2).t().contiguous().numpy().astype(np.float32))

    add_arr("dec_cos", np.cos(freqs).astype(np.float16))
    add_arr("dec_sin", np.sin(freqs).astype(np.float16))
    add_arr("emb_w", t["dec.embed.token.weight"].numpy().astype(np.float16))
    add_i8("lm", t["dec.embed.token.weight"])
    add_arr("final_norm", t["dec.final_norm.weight"].numpy().astype(np.float16))

    q_scale = hd ** -0.5
    for i in range(int(kvs["stt.cohere_v2.decoder.n_layers"])):
        p = f"dec.blocks.{i}"
        add_arr(f"l{i}_norm_self", t[f"{p}.norm_self.weight"].numpy().astype(np.float16))
        add_arr(f"l{i}_norm_cross", t[f"{p}.norm_cross.weight"].numpy().astype(np.float16))
        add_arr(f"l{i}_norm_ff", t[f"{p}.norm_ff.weight"].numpy().astype(np.float16))
        add_arr(f"l{i}_sqn", (t[f"{p}.self_attn.q_norm.weight"].float().numpy() * q_scale).astype(np.float16))
        add_arr(f"l{i}_skn", t[f"{p}.self_attn.k_norm.weight"].numpy().astype(np.float16))
        add_arr(f"l{i}_cqn", (t[f"{p}.cross_attn.q_norm.weight"].float().numpy() * q_scale).astype(np.float16))
        add_arr(f"l{i}_ckn", t[f"{p}.cross_attn.k_norm.weight"].numpy().astype(np.float16))
        add_i8(f"l{i}_self_qkv", torch.cat([t[f"{p}.self_attn.q.weight"], t[f"{p}.self_attn.k.weight"], t[f"{p}.self_attn.v.weight"]], dim=0))
        add_i8(f"l{i}_self_out", t[f"{p}.self_attn.out.weight"])
        add_i8(f"l{i}_cross_q", t[f"{p}.cross_attn.q.weight"])
        add_i8(f"l{i}_cross_kv", torch.cat([t[f"{p}.cross_attn.k.weight"], t[f"{p}.cross_attn.v.weight"]], dim=0))
        add_i8(f"l{i}_cross_out", t[f"{p}.cross_attn.out.weight"])
        add_i8(f"l{i}_ff_gu", torch.cat([t[f"{p}.ffn.gate_proj.weight"], t[f"{p}.ffn.up_proj.weight"]], dim=0))
        add_i8_g64(f"l{i}_ff_dn", t[f"{p}.ffn.down_proj.weight"])

    (out_dir / "dec_weights.bin").write_bytes(b"".join(chunks))
    (out_dir / "dec_layout.json").write_text(json.dumps({"total_bytes": cur_off, "tensors": layout}, indent=1), encoding="utf-8")


def prepare(gguf_path, vad_gguf_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_stat = Path(gguf_path).stat()
    vad_stat = Path(vad_gguf_path).stat()
    meta_path = out_dir / "meta.json"

    t0 = time.perf_counter()
    print(f"Preparing CUDA engines & weights in {out_dir}...")
    kvs, tensors = read_gguf(gguf_path, skip_prefixes=("ts.",))
    _, vad_t = read_gguf(vad_gguf_path, skip_prefixes=())

    meta = {
        "format_ver": 16,
        "gguf_name": Path(gguf_path).name,
        "gguf_size": gguf_stat.st_size,
        "gguf_mtime": gguf_stat.st_mtime_ns,
        "vad_size": vad_stat.st_size,
        "vad_mtime": vad_stat.st_mtime_ns,
        "pre_emphasis": float(kvs["stt.frontend.pre_emphasis"]),
        "log_zero_guard": float(kvs["stt.cohere_v2.frontend.log_zero_guard"]),
        "normalize_eps": float(kvs["stt.cohere_v2.frontend.normalize_eps_f64"]),
        "vad_head_b": float(vad_t["head.bias"].item()),
        "enc_eps": float(kvs["stt.cohere_v2.encoder.rms_norm_eps_f64"]),
        "dec_eps": float(kvs["stt.cohere_v2.decoder.rms_norm_eps_f64"]),
        "eos_id": int(kvs["tokenizer.ggml.eos_token_id"]),
        "vocab": kvs["tokenizer.ggml.tokens"],
        "prompt_prefix": [int(x) for x in kvs["stt.cohere_v2.prompt.prefix_token_ids"]],
        "lang_map": dict(zip(kvs["stt.cohere_v2.prompt.languages"], [int(x) for x in kvs["stt.cohere_v2.prompt.language_token_ids"]])),
        "style_map": dict(zip(kvs["stt.cohere_v2.prompt.transcript_styles"], [int(x) for x in kvs["stt.cohere_v2.prompt.transcript_style_token_ids"]])),
        "default_style": str(kvs["stt.cohere_v2.prompt.default_transcript_style"]),
        "max_gen_len": int(kvs["stt.cohere_v2.generation.max_length"]),
    }
    meta_path.unlink(missing_ok=True)

    for p in out_dir.glob("kernels_sm*.cubin"):
        p.unlink(missing_ok=True)
    compile_ptx(CUDA_SRC, out_dir / "kernels.ptx")
    build_fe_and_vad_weights(kvs, tensors, vad_t, out_dir)
    build_encoder_weights(kvs, tensors, out_dir)
    build_decoder_weights(kvs, tensors, out_dir)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"Prepared all engines in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    gguf = sys.argv[1] if len(sys.argv) > 1 else root / "models" / "cohere-transcribe-2.0-nano-Q8_0.gguf"
    vad = sys.argv[2] if len(sys.argv) > 2 else root / "models" / "silero-vad-v6.2-F32.gguf"
    out = sys.argv[3] if len(sys.argv) > 3 else root / "engines"
    prepare(gguf, vad, out)
