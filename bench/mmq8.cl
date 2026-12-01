// Microbenchmark: Q8_0 weights x Q8_0 activations on Mali via arm_dot, plus an fp32-activation variant.
// Layout matches the SOA layout in ggml-opencl: qw[M][K] int8 row-major, dw[M][K/32] half; qa[N][K] int8, da[N][K/32] half.
// dst[N][M] float. Each work-item computes R rows x T tokens.
// SPDX-License-Identifier: MIT
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#ifndef R
#define R 4
#endif
#ifndef T
#define T 4
#endif

#define DOT16(w, a, s) s += arm_dot((w).s0123, (a).s0123) + arm_dot((w).s4567, (a).s4567) + \
                            arm_dot((w).s89ab, (a).s89ab) + arm_dot((w).scdef, (a).scdef);

kernel void mm_q8_dot(global const char * qw, global const half * dw, global const char * qa, global const half * da,
                      global float * dst, int M, int N, int K) {
    const int r0 = get_global_id(0) * R;
    const int t0 = get_global_id(1) * T;
    if (r0 >= M || t0 >= N) return;
    const int nb = K / 32;
    float acc[R][T];
    for (int r = 0; r < R; r++) for (int t = 0; t < T; t++) acc[r][t] = 0.0f;
    for (int b = 0; b < nb; b++) {
        char16 al[T], ah[T]; float sa[T];
        for (int t = 0; t < T; t++) {
            const int tt = min(t0 + t, N - 1);
            global const char * p = qa + (size_t) tt * K + b * 32;
            al[t] = vload16(0, p); ah[t] = vload16(1, p); sa[t] = vload_half(tt * nb + b, da);
        }
        for (int r = 0; r < R; r++) {
            const int rr = min(r0 + r, M - 1);
            global const char * p = qw + (size_t) rr * K + b * 32;
            const char16 wl = vload16(0, p), wh = vload16(1, p);
            const float sw = vload_half(rr * nb + b, dw);
            for (int t = 0; t < T; t++) {
                int s = 0;
                DOT16(wl, al[t], s) DOT16(wh, ah[t], s)
                acc[r][t] += (float) s * sw * sa[t];
            }
        }
    }
    for (int t = 0; t < T; t++) for (int r = 0; r < R; r++)
        if (t0 + t < N && r0 + r < M) dst[(size_t)(t0 + t) * M + r0 + r] = acc[r][t];
}

kernel void mm_q8_f32(global const char * qw, global const half * dw, global const float * a, global const half * unused,
                      global float * dst, int M, int N, int K) {
    const int r0 = get_global_id(0) * R;
    const int t0 = get_global_id(1) * T;
    if (r0 >= M || t0 >= N) return;
    const int nb = K / 32;
    float acc[R][T];
    for (int r = 0; r < R; r++) for (int t = 0; t < T; t++) acc[r][t] = 0.0f;
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < R; r++) {
            const int rr = min(r0 + r, M - 1);
            global const char * p = qw + (size_t) rr * K + b * 32;
            const float16 wl = convert_float16(vload16(0, p)), wh = convert_float16(vload16(1, p));
            const float sw = vload_half(rr * nb + b, dw);
            for (int t = 0; t < T; t++) {
                const int tt = min(t0 + t, N - 1);
                global const float * q = a + (size_t) tt * K + b * 32;
                const float16 xl = vload16(0, q), xh = vload16(1, q);
                const float16 m = wl * xl + wh * xh;
                acc[r][t] += sw * (m.s0 + m.s1 + m.s2 + m.s3 + m.s4 + m.s5 + m.s6 + m.s7 +
                                   m.s8 + m.s9 + m.sa + m.sb + m.sc + m.sd + m.se + m.sf);
            }
        }
    }
    for (int t = 0; t < T; t++) for (int r = 0; r < R; r++)
        if (t0 + t < N && r0 + r < M) dst[(size_t)(t0 + t) * M + r0 + r] = acc[r][t];
}

// f32 -> Q8_0 in blocks of 32: one work-item per block.
kernel void quant_q8(global const float * x, global char * q, global half * d, int K) {
    const int blk = get_global_id(0);   // block index over the whole N x K/32 matrix
    global const float * p = x + (size_t) blk * 32;
    const float16 l = vload16(0, p), h = vload16(1, p);
    const float16 al = fabs(l), ah = fabs(h);
    float amax = fmax(fmax(fmax(al.s0, al.s1), fmax(al.s2, al.s3)), fmax(fmax(al.s4, al.s5), fmax(al.s6, al.s7)));
    amax = fmax(amax, fmax(fmax(fmax(al.s8, al.s9), fmax(al.sa, al.sb)), fmax(fmax(al.sc, al.sd), fmax(al.se, al.sf))));
    amax = fmax(amax, fmax(fmax(fmax(ah.s0, ah.s1), fmax(ah.s2, ah.s3)), fmax(fmax(ah.s4, ah.s5), fmax(ah.s6, ah.s7))));
    amax = fmax(amax, fmax(fmax(fmax(ah.s8, ah.s9), fmax(ah.sa, ah.sb)), fmax(fmax(ah.sc, ah.sd), fmax(ah.se, ah.sf))));
    const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
    vstore16(convert_char16_sat_rte(l * id), 0, q + (size_t) blk * 32);
    vstore16(convert_char16_sat_rte(h * id), 1, q + (size_t) blk * 32);
    vstore_half(dd, blk, d);
}

// Coalesced variant: 8 lanes per row, lane l reads 16 bytes (half a block) out of every 128 bytes of the row.
// Work-group (8, RG): RG rows; tokens in groups of T per work-item (third dimension). Lane sums are reduced in local memory.
#ifndef RG
#define RG 8
#endif
kernel void mm_q8_sg(global const char * qw, global const half * dw, global const char * qa, global const half * da,
                     global float * dst, int M, int N, int K) {
    const int lane = get_local_id(0), lr = get_local_id(1);
    const int row = get_group_id(1) * RG + lr;
    const int t0 = get_global_id(2) * T;
    const int nb = K / 32;
    local float red[RG][8][T];
    float acc[T];
    for (int t = 0; t < T; t++) acc[t] = 0.0f;
    const int rr = min(row, M - 1);
    global const char * wrow = qw + (size_t) rr * K;
    for (int off = lane * 16; off < K; off += 128) {
        const int b = off >> 5;
        const char16 w = vload16(0, wrow + off);
        const float sw = vload_half(rr * nb + b, dw);
        for (int t = 0; t < T; t++) {
            const int tt = min(t0 + t, N - 1);
            const char16 a = vload16(0, qa + (size_t) tt * K + off);
            const int s = arm_dot(w.s0123, a.s0123) + arm_dot(w.s4567, a.s4567) + arm_dot(w.s89ab, a.s89ab) + arm_dot(w.scdef, a.scdef);
            acc[t] += (float) s * sw * vload_half(tt * nb + b, da);
        }
    }
    for (int t = 0; t < T; t++) red[lr][lane][t] = acc[t];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < T && row < M && t0 + lane < N) {
        float s = 0.0f;
        for (int l = 0; l < 8; l++) s += red[lr][l][lane];
        dst[(size_t)(t0 + lane) * M + row] = s;
    }
}
