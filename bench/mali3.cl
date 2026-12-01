// Round 2: f16 variants with cheaper reductions, pre-converted weights, i8 with int loads.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#ifndef RM
#define RM 2
#endif
#ifndef RN
#define RN 16
#endif

// A: weights q8 -> half (scaled) per block, X half; per (r,t) reduce in half, one convert.
kernel void u_f16_hred(global const char *W, global const half *wd, global const half *X, global float *dst, int M, int N, int K) {
    const int r0 = get_global_id(0)*RM, t0 = get_global_id(1)*RN;
    if (r0 >= M || t0 >= N) return;
    const int KB = K/32;
    float acc[RM][RN];
    #pragma unroll
    for (int i=0;i<RM;i++)
        _Pragma("unroll") for (int j=0;j<RN;j++) acc[i][j]=0.0f;
    for (int kb=0; kb<KB; kb++) {
        half8 w[RM][4];
        #pragma unroll
        for (int i=0;i<RM;i++) {
            const int r = min(r0+i, M-1);
            global const char *p = W + (size_t)r*K + kb*32;
            const half s = wd[(size_t)r*KB + kb];
            #pragma unroll
            for (int q=0;q<4;q++) w[i][q] = convert_half8(vload8(q,p))*s;
        }
        #pragma unroll
        for (int j=0;j<RN;j++) {
            const int t = min(t0+j, N-1);
            global const half *xp = X + (size_t)t*K + kb*32;
            const half8 a0=vload8(0,xp), a1=vload8(1,xp), a2=vload8(2,xp), a3=vload8(3,xp);
            #pragma unroll
            for (int i=0;i<RM;i++) {
                half8 m = w[i][0]*a0; m = mad(w[i][1],a1,m); m = mad(w[i][2],a2,m); m = mad(w[i][3],a3,m);
                half4 b = m.lo + m.hi; half2 c = b.lo + b.hi;
                acc[i][j] += (float)(c.x + c.y);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<RN;j++) if (t0+j<N) for (int i=0;i<RM;i++) if (r0+i<M) dst[(size_t)(t0+j)*M + r0+i] = acc[i][j];
}

// B: half accumulators per (r,t) over a group of G blocks (half4 partial), flushed to float.
#ifndef G
#define G 4
#endif
kernel void u_f16_hacc(global const char *W, global const half *wd, global const half *X, global float *dst, int M, int N, int K) {
    const int r0 = get_global_id(0)*RM, t0 = get_global_id(1)*RN;
    if (r0 >= M || t0 >= N) return;
    const int KB = K/32;
    float acc[RM][RN];
    #pragma unroll
    for (int i=0;i<RM;i++)
        _Pragma("unroll") for (int j=0;j<RN;j++) acc[i][j]=0.0f;
    for (int kb=0; kb<KB; kb++) {
        half8 w[RM][4];
        #pragma unroll
        for (int i=0;i<RM;i++) {
            const int r = min(r0+i, M-1);
            global const char *p = W + (size_t)r*K + kb*32;
            const half s = wd[(size_t)r*KB + kb];
            #pragma unroll
            for (int q=0;q<4;q++) w[i][q] = convert_half8(vload8(q,p))*s;
        }
        #pragma unroll
        for (int j=0;j<RN;j++) {
            const int t = min(t0+j, N-1);
            global const half *xp = X + (size_t)t*K + kb*32;
            const half8 a0=vload8(0,xp), a1=vload8(1,xp), a2=vload8(2,xp), a3=vload8(3,xp);
            #pragma unroll
            for (int i=0;i<RM;i++) {
                half8 m = mad(w[i][0],a0, mad(w[i][1],a1, mad(w[i][2],a2, w[i][3]*a3)));
                half2 c = m.s01 + m.s23 + m.s45 + m.s67;
                acc[i][j] += (float)c.x + (float)c.y;
            }
        }
    }
    #pragma unroll
    for (int j=0;j<RN;j++) if (t0+j<N) for (int i=0;i<RM;i++) if (r0+i<M) dst[(size_t)(t0+j)*M + r0+i] = acc[i][j];
}

// C: weights pre-converted to half (already scaled), X half. No per-block conversion.
kernel void u_f16_prew(global const half *Wh, global const half *X, global float *dst, int M, int N, int K) {
    const int r0 = get_global_id(0)*RM, t0 = get_global_id(1)*RN;
    if (r0 >= M || t0 >= N) return;
    float acc[RM][RN];
    #pragma unroll
    for (int i=0;i<RM;i++)
        _Pragma("unroll") for (int j=0;j<RN;j++) acc[i][j]=0.0f;
    for (int k=0; k<K; k+=32) {
        half8 w[RM][4];
        #pragma unroll
        for (int i=0;i<RM;i++) {
            global const half *p = Wh + (size_t)min(r0+i, M-1)*K + k;
            #pragma unroll
            for (int q=0;q<4;q++) w[i][q] = vload8(q,p);
        }
        #pragma unroll
        for (int j=0;j<RN;j++) {
            global const half *xp = X + (size_t)min(t0+j, N-1)*K + k;
            const half8 a0=vload8(0,xp), a1=vload8(1,xp), a2=vload8(2,xp), a3=vload8(3,xp);
            #pragma unroll
            for (int i=0;i<RM;i++) {
                half8 m = w[i][0]*a0; m = mad(w[i][1],a1,m); m = mad(w[i][2],a2,m); m = mad(w[i][3],a3,m);
                half4 b = m.lo + m.hi; half2 c = b.lo + b.hi;
                acc[i][j] += (float)(c.x + c.y);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<RN;j++) if (t0+j<N) for (int i=0;i<RM;i++) if (r0+i<M) dst[(size_t)(t0+j)*M + r0+i] = acc[i][j];
}

// D: i8 with int loads (no char vector swizzles), arm_dot on as_char4.
kernel void u_i8_int(global const int *W, global const half *wd, global const int *X, global const float *xd,
                   global float *dst, int M, int N, int K) {
    const int r0 = get_global_id(0)*RM, t0 = get_global_id(1)*RN;
    if (r0 >= M || t0 >= N) return;
    const int KB = K/32, K4 = K/4;
    float acc[RM][RN];
    #pragma unroll
    for (int i=0;i<RM;i++)
        _Pragma("unroll") for (int j=0;j<RN;j++) acc[i][j]=0.0f;
    for (int kb=0; kb<KB; kb++) {
        int8 w[RM]; float ws[RM];
        #pragma unroll
        for (int i=0;i<RM;i++) {
            const int r = min(r0+i, M-1);
            w[i] = vload8(0, W + (size_t)r*K4 + kb*8); ws[i] = vload_half(0, wd + (size_t)r*KB + kb);
        }
        #pragma unroll
        for (int j=0;j<RN;j++) {
            const int t = min(t0+j, N-1);
            const int8 x = vload8(0, X + (size_t)t*K4 + kb*8); const float xs = xd[(size_t)t*KB+kb];
            #pragma unroll
            for (int i=0;i<RM;i++) {
                int s = arm_dot(as_char4(w[i].s0), as_char4(x.s0)) + arm_dot(as_char4(w[i].s1), as_char4(x.s1))
                      + arm_dot(as_char4(w[i].s2), as_char4(x.s2)) + arm_dot(as_char4(w[i].s3), as_char4(x.s3))
                      + arm_dot(as_char4(w[i].s4), as_char4(x.s4)) + arm_dot(as_char4(w[i].s5), as_char4(x.s5))
                      + arm_dot(as_char4(w[i].s6), as_char4(x.s6)) + arm_dot(as_char4(w[i].s7), as_char4(x.s7));
                acc[i][j] = mad((float)s, ws[i]*xs, acc[i][j]);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<RN;j++) if (t0+j<N) for (int i=0;i<RM;i++) if (r0+i<M) dst[(size_t)(t0+j)*M + r0+i] = acc[i][j];
}

// E: like C but accumulate the whole K-row in half8 per (r,t) with RM=1: acc half8[RN]; reduce once.
// Precision risk: K=1024..3072 sums in half; measured by err.
kernel void u_f16_prew_h8acc(global const half *Wh, global const half *X, global float *dst, int M, int N, int K) {
    const int r = get_global_id(0), t0 = get_global_id(1)*RN;
    if (r >= M || t0 >= N) return;
    float8 acc[RN];
    #pragma unroll
    for (int j=0;j<RN;j++) acc[j]=0.0f;
    global const half *p = Wh + (size_t)r*K;
    for (int k=0; k<K; k+=32) {
        const half8 w0=vload8(0,p+k), w1=vload8(1,p+k), w2=vload8(2,p+k), w3=vload8(3,p+k);
        #pragma unroll
        for (int j=0;j<RN;j++) {
            global const half *xp = X + (size_t)min(t0+j, N-1)*K + k;
            half8 m = w0*vload8(0,xp); m = mad(w1,vload8(1,xp),m); m = mad(w2,vload8(2,xp),m); m = mad(w3,vload8(3,xp),m);
            acc[j] += convert_float8(m);
        }
    }
    #pragma unroll
    for (int j=0;j<RN;j++) if (t0+j<N) { float4 b = acc[j].lo + acc[j].hi; dst[(size_t)(t0+j)*M + r] = b.x+b.y+b.z+b.w; }
}
