#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef RM
#define RM 4
#endif
#ifndef RN
#define RN 4
#endif
kernel void peak_f16(global float *out, int iters) {
    half8 a = (half8)((half)(get_global_id(0)&7)*(half)0.001h), b=(half8)(0.999h), c=(half8)(0.001h);
    half8 x0=a,x1=a+(half)1,x2=a+(half)2,x3=a+(half)3;
    for (int i=0;i<iters;i++){ x0=mad(x0,b,c);x1=mad(x1,b,c);x2=mad(x2,b,c);x3=mad(x3,b,c); }
    half8 s=x0+x1+x2+x3; out[get_global_id(0)]=(float)(s.s0+s.s7);
} // flops = 4*8*2*iters

// ---------- fp16 GEMM: W int8 dequantized to half on the fly, X half ----------
kernel void gemm_q8_f16(global const char *W, global const half *wd,
                        global const half *X, global float *dst, int M, int N, int K) {
    const int r0 = get_global_id(0)*RM;
    const int t0 = get_global_id(1)*RN;
    if (r0 >= M || t0 >= N) return;
    const int KB = K/32;
    float acc[RM][RN];
    for (int i=0;i<RM;i++) for (int j=0;j<RN;j++) acc[i][j]=0.0f;
    for (int kb=0; kb<KB; kb++) {
        half8 w[RM][4];
        for (int i=0;i<RM;i++) {
            const int r = min(r0+i, M-1);
            global const char *p = W + (size_t)r*K + kb*32;
            const half s = wd[(size_t)r*KB + kb];
            for (int q=0;q<4;q++) w[i][q] = convert_half8(vload8(q,p))*s;
        }
        for (int j=0;j<RN;j++) {
            const int t = min(t0+j, N-1);
            global const half *xp = X + (size_t)t*K + kb*32;
            const half8 a0=vload8(0,xp), a1=vload8(1,xp), a2=vload8(2,xp), a3=vload8(3,xp);
            for (int i=0;i<RM;i++) {
                half8 m = w[i][0]*a0; m = mad(w[i][1],a1,m); m = mad(w[i][2],a2,m); m = mad(w[i][3],a3,m);
                float8 f = convert_float8(m);
                float4 b = f.lo + f.hi; float2 c = b.lo + b.hi;
                acc[i][j] += c.x + c.y;
            }
        }
    }
    for (int j=0;j<RN;j++) if (t0+j<N) for (int i=0;i<RM;i++) if (r0+i<M)
        dst[(size_t)(t0+j)*M + r0+i] = acc[i][j];
}
