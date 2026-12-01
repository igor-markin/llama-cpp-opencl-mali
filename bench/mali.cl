// Mali (Bifrost) kernels: no local memory, register blocking, int8 dot.
#if defined(cl_arm_integer_dot_product_accumulate_int8)
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_accumulate_int8 : enable
#define DOT4(a,b,c) arm_dot_acc((a),(b),(c))
#elif defined(cl_arm_integer_dot_product_int8)
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#define DOT4(a,b,c) ((c) + arm_dot((a),(b)))
#else
#define DOT4(a,b,c) ((c) + (int)(a).s0*(b).s0 + (int)(a).s1*(b).s1 + (int)(a).s2*(b).s2 + (int)(a).s3*(b).s3)
#endif

#ifndef RM
#define RM 4
#endif
#ifndef RN
#define RN 4
#endif

// ---------- peaks ----------
kernel void peak_f32(global float *out, int iters) {
    float4 a = (float4)(get_global_id(0)*1e-7f), b = (float4)(0.999f), c=(float4)(1e-3f);
    float4 x0=a,x1=a+1,x2=a+2,x3=a+3,x4=a+4,x5=a+5,x6=a+6,x7=a+7;
    for (int i=0;i<iters;i++){
        x0=mad(x0,b,c);x1=mad(x1,b,c);x2=mad(x2,b,c);x3=mad(x3,b,c);
        x4=mad(x4,b,c);x5=mad(x5,b,c);x6=mad(x6,b,c);x7=mad(x7,b,c);
    }
    float4 s=x0+x1+x2+x3+x4+x5+x6+x7; out[get_global_id(0)]=s.x+s.y+s.z+s.w;
} // flops = 8*4*2*iters per WI


kernel void peak_dot(global int *out, int iters) {
    char4 a=(char4)((char)get_global_id(0),3,-2,5), b=(char4)(1,-1,2,7);
    int x0=1,x1=2,x2=3,x3=4,x4=5,x5=6,x6=7,x7=8;
    for (int i=0;i<iters;i++){
        x0=DOT4(a,b,x0);x1=DOT4(b,a,x1);x2=DOT4(a,a,x2);x3=DOT4(b,b,x3);
        x4=DOT4(a,b,x4);x5=DOT4(b,a,x5);x6=DOT4(a,a,x6);x7=DOT4(b,b,x7);
        a.s0 ^= (char)x0; // keep dependency light but non-constant
    }
    out[get_global_id(0)]=x0+x1+x2+x3+x4+x5+x6+x7;
} // ops = 8*8*iters (4 MAC = 8 ops)

kernel void bw_read(global const float4 *in, global float *out, int n4) {
    float4 s=0; int gs=get_global_size(0);
    for (int i=get_global_id(0); i<n4; i+=gs) s+=in[i];
    out[get_global_id(0)]=s.x+s.y+s.z+s.w;
}

// ---------- quantize activations: f32 [N][K] -> int8 [N][K] + float scale [N][K/32] ----------
kernel void quant_q8(global const float *x, global char *q, global float *d, int K) {
    const int b = get_global_id(0); // block index within row
    const int n = get_global_id(1);
    global const float *p = x + (size_t)n*K + b*32;
    float8 v0=vload8(0,p),v1=vload8(1,p),v2=vload8(2,p),v3=vload8(3,p);
    float8 m = fmax(fmax(fabs(v0),fabs(v1)),fmax(fabs(v2),fabs(v3)));
    float amax = fmax(fmax(fmax(m.s0,m.s1),fmax(m.s2,m.s3)),fmax(fmax(m.s4,m.s5),fmax(m.s6,m.s7)));
    float dd = amax/127.0f, id = dd>0 ? 1.0f/dd : 0.0f;
    global char *o = q + (size_t)n*K + b*32;
    vstore8(convert_char8_sat_rte(v0*id),0,o); vstore8(convert_char8_sat_rte(v1*id),1,o);
    vstore8(convert_char8_sat_rte(v2*id),2,o); vstore8(convert_char8_sat_rte(v3*id),3,o);
    d[(size_t)n*(K/32)+b] = dd;
}

// ---------- int8 GEMM: dst[N][M] = sum_k W[M][K] * X[N][K] ----------
// W: int8 row-major [M][K], wd: half [M][K/32]; X: int8 [N][K], xd: float [N][K/32]
// each work-item: RM rows x RN tokens. dim0 -> rows, dim1 -> tokens.
inline int dot32(char16 a0, char16 a1, char16 b0, char16 b1) {
    int s = 0;
    s = DOT4(a0.s0123,b0.s0123,s); s = DOT4(a0.s4567,b0.s4567,s);
    s = DOT4(a0.s89ab,b0.s89ab,s); s = DOT4(a0.scdef,b0.scdef,s);
    s = DOT4(a1.s0123,b1.s0123,s); s = DOT4(a1.s4567,b1.s4567,s);
    s = DOT4(a1.s89ab,b1.s89ab,s); s = DOT4(a1.scdef,b1.scdef,s);
    return s;
}

kernel void gemm_q8_i8(global const char *W, global const half *wd,
                       global const char *X, global const float *xd,
                       global float *dst, int M, int N, int K) {
    const int r0 = get_global_id(0)*RM;
    const int t0 = get_global_id(1)*RN;
    if (r0 >= M || t0 >= N) return;
    const int KB = K/32;
    float acc[RM][RN];
    for (int i=0;i<RM;i++) for (int j=0;j<RN;j++) acc[i][j]=0.0f;
    for (int kb=0; kb<KB; kb++) {
        char16 w0[RM], w1[RM]; float ws[RM];
        for (int i=0;i<RM;i++) {
            const int r = min(r0+i, M-1);
            global const char *p = W + (size_t)r*K + kb*32;
            w0[i]=vload16(0,p); w1[i]=vload16(1,p); ws[i]=vload_half(0, wd + (size_t)r*KB + kb);
        }
        for (int j=0;j<RN;j++) {
            const int t = min(t0+j, N-1);
            global const char *p = X + (size_t)t*K + kb*32;
            const char16 x0=vload16(0,p), x1=vload16(1,p); const float xs = xd[(size_t)t*KB+kb];
            for (int i=0;i<RM;i++) acc[i][j] = mad((float)dot32(w0[i],w1[i],x0,x1), ws[i]*xs, acc[i][j]);
        }
    }
    for (int j=0;j<RN;j++) if (t0+j<N) for (int i=0;i<RM;i++) if (r0+i<M)
        dst[(size_t)(t0+j)*M + r0+i] = acc[i][j];
}

