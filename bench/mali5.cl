#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
#ifndef H0
#define H0 1
#endif
#define D16(a,b) (arm_dot((a).s0123,(b).s0123)+arm_dot((a).s4567,(b).s4567)+arm_dot((a).s89ab,(b).s89ab)+arm_dot((a).scdef,(b).scdef))
kernel void r_i8_4x4(global const char *Wr, global const half *wdr, global const char *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int g = get_global_id(0), t0 = get_global_id(1)*4; const int r0 = g*4; if (r0>=M||t0>=N) return;
  const int KB = K/32, K16 = K/16;
  global const char *wp = Wr + ((size_t)(g/H0)*K16*4*H0 + (g%H0))*16;
  global const half *dp = wdr + (size_t)g*KB*4;
  global const char *x0p = X + (size_t)min(t0+0,N-1)*K; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const char *x1p = X + (size_t)min(t0+1,N-1)*K; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  global const char *x2p = X + (size_t)min(t0+2,N-1)*K; global const float *e2p = xd + (size_t)min(t0+2,N-1)*KB;
  global const char *x3p = X + (size_t)min(t0+3,N-1)*K; global const float *e3p = xd + (size_t)min(t0+3,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f; float a2_0=0.0f; float a2_1=0.0f; float a2_2=0.0f; float a2_3=0.0f; float a3_0=0.0f; float a3_1=0.0f; float a3_2=0.0f; float a3_3=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s0_2=0; int s0_3=0; int s1_0=0; int s1_1=0; int s1_2=0; int s1_3=0; int s2_0=0; int s2_1=0; int s2_2=0; int s2_3=0; int s3_0=0; int s3_1=0; int s3_2=0; int s3_3=0;
    for (int h=0; h<2; h++) { const int k16 = kb*2+h;
      const char16 x0 = vload16(k16, x0p);
      const char16 x1 = vload16(k16, x1p);
      const char16 x2 = vload16(k16, x2p);
      const char16 x3 = vload16(k16, x3p);
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 0*H0)*16);
        s0_0 += D16(w, x0);
        s0_1 += D16(w, x1);
        s0_2 += D16(w, x2);
        s0_3 += D16(w, x3);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 1*H0)*16);
        s1_0 += D16(w, x0);
        s1_1 += D16(w, x1);
        s1_2 += D16(w, x2);
        s1_3 += D16(w, x3);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 2*H0)*16);
        s2_0 += D16(w, x0);
        s2_1 += D16(w, x1);
        s2_2 += D16(w, x2);
        s2_3 += D16(w, x3);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 3*H0)*16);
        s3_0 += D16(w, x0);
        s3_1 += D16(w, x1);
        s3_2 += D16(w, x2);
        s3_3 += D16(w, x3);
      }
    }
    const float4 ws = vload_half4(kb, dp);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    const float xs2 = e2p[kb];
    const float xs3 = e3p[kb];
    a0_0 = mad((float)s0_0, ws.s0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws.s0*xs1, a0_1);
    a0_2 = mad((float)s0_2, ws.s0*xs2, a0_2);
    a0_3 = mad((float)s0_3, ws.s0*xs3, a0_3);
    a1_0 = mad((float)s1_0, ws.s1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws.s1*xs1, a1_1);
    a1_2 = mad((float)s1_2, ws.s1*xs2, a1_2);
    a1_3 = mad((float)s1_3, ws.s1*xs3, a1_3);
    a2_0 = mad((float)s2_0, ws.s2*xs0, a2_0);
    a2_1 = mad((float)s2_1, ws.s2*xs1, a2_1);
    a2_2 = mad((float)s2_2, ws.s2*xs2, a2_2);
    a2_3 = mad((float)s2_3, ws.s2*xs3, a2_3);
    a3_0 = mad((float)s3_0, ws.s3*xs0, a3_0);
    a3_1 = mad((float)s3_1, ws.s3*xs1, a3_1);
    a3_2 = mad((float)s3_2, ws.s3*xs2, a3_2);
    a3_3 = mad((float)s3_3, ws.s3*xs3, a3_3);
  }
  if (t0+0<N) { if (r0+3<M) vstore4((float4)(a0_0,a1_0,a2_0,a3_0), 0, dst + (size_t)(t0+0)*M + r0); else { if (r0+0<M) dst[(size_t)(t0+0)*M + r0+0] = a0_0; if (r0+1<M) dst[(size_t)(t0+0)*M + r0+1] = a1_0; if (r0+2<M) dst[(size_t)(t0+0)*M + r0+2] = a2_0; if (r0+3<M) dst[(size_t)(t0+0)*M + r0+3] = a3_0; } }
  if (t0+1<N) { if (r0+3<M) vstore4((float4)(a0_1,a1_1,a2_1,a3_1), 0, dst + (size_t)(t0+1)*M + r0); else { if (r0+0<M) dst[(size_t)(t0+1)*M + r0+0] = a0_1; if (r0+1<M) dst[(size_t)(t0+1)*M + r0+1] = a1_1; if (r0+2<M) dst[(size_t)(t0+1)*M + r0+2] = a2_1; if (r0+3<M) dst[(size_t)(t0+1)*M + r0+3] = a3_1; } }
  if (t0+2<N) { if (r0+3<M) vstore4((float4)(a0_2,a1_2,a2_2,a3_2), 0, dst + (size_t)(t0+2)*M + r0); else { if (r0+0<M) dst[(size_t)(t0+2)*M + r0+0] = a0_2; if (r0+1<M) dst[(size_t)(t0+2)*M + r0+1] = a1_2; if (r0+2<M) dst[(size_t)(t0+2)*M + r0+2] = a2_2; if (r0+3<M) dst[(size_t)(t0+2)*M + r0+3] = a3_2; } }
  if (t0+3<N) { if (r0+3<M) vstore4((float4)(a0_3,a1_3,a2_3,a3_3), 0, dst + (size_t)(t0+3)*M + r0); else { if (r0+0<M) dst[(size_t)(t0+3)*M + r0+0] = a0_3; if (r0+1<M) dst[(size_t)(t0+3)*M + r0+1] = a1_3; if (r0+2<M) dst[(size_t)(t0+3)*M + r0+2] = a2_3; if (r0+3<M) dst[(size_t)(t0+3)*M + r0+3] = a3_3; } }
}
kernel void r_i8_4x2(global const char *Wr, global const half *wdr, global const char *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int g = get_global_id(0), t0 = get_global_id(1)*2; const int r0 = g*4; if (r0>=M||t0>=N) return;
  const int KB = K/32, K16 = K/16;
  global const char *wp = Wr + ((size_t)(g/H0)*K16*4*H0 + (g%H0))*16;
  global const half *dp = wdr + (size_t)g*KB*4;
  global const char *x0p = X + (size_t)min(t0+0,N-1)*K; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const char *x1p = X + (size_t)min(t0+1,N-1)*K; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a2_0=0.0f; float a2_1=0.0f; float a3_0=0.0f; float a3_1=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s1_0=0; int s1_1=0; int s2_0=0; int s2_1=0; int s3_0=0; int s3_1=0;
    for (int h=0; h<2; h++) { const int k16 = kb*2+h;
      const char16 x0 = vload16(k16, x0p);
      const char16 x1 = vload16(k16, x1p);
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 0*H0)*16);
        s0_0 += D16(w, x0);
        s0_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 1*H0)*16);
        s1_0 += D16(w, x0);
        s1_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 2*H0)*16);
        s2_0 += D16(w, x0);
        s2_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 3*H0)*16);
        s3_0 += D16(w, x0);
        s3_1 += D16(w, x1);
      }
    }
    const float4 ws = vload_half4(kb, dp);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    a0_0 = mad((float)s0_0, ws.s0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws.s0*xs1, a0_1);
    a1_0 = mad((float)s1_0, ws.s1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws.s1*xs1, a1_1);
    a2_0 = mad((float)s2_0, ws.s2*xs0, a2_0);
    a2_1 = mad((float)s2_1, ws.s2*xs1, a2_1);
    a3_0 = mad((float)s3_0, ws.s3*xs0, a3_0);
    a3_1 = mad((float)s3_1, ws.s3*xs1, a3_1);
  }
  if (t0+0<N) { if (r0+3<M) vstore4((float4)(a0_0,a1_0,a2_0,a3_0), 0, dst + (size_t)(t0+0)*M + r0); else { if (r0+0<M) dst[(size_t)(t0+0)*M + r0+0] = a0_0; if (r0+1<M) dst[(size_t)(t0+0)*M + r0+1] = a1_0; if (r0+2<M) dst[(size_t)(t0+0)*M + r0+2] = a2_0; if (r0+3<M) dst[(size_t)(t0+0)*M + r0+3] = a3_0; } }
  if (t0+1<N) { if (r0+3<M) vstore4((float4)(a0_1,a1_1,a2_1,a3_1), 0, dst + (size_t)(t0+1)*M + r0); else { if (r0+0<M) dst[(size_t)(t0+1)*M + r0+0] = a0_1; if (r0+1<M) dst[(size_t)(t0+1)*M + r0+1] = a1_1; if (r0+2<M) dst[(size_t)(t0+1)*M + r0+2] = a2_1; if (r0+3<M) dst[(size_t)(t0+1)*M + r0+3] = a3_1; } }
}
kernel void r_i8_2x4(global const char *Wr, global const half *wdr, global const char *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int g = get_global_id(0), t0 = get_global_id(1)*4; const int r0 = g*2; if (r0>=M||t0>=N) return;
  const int KB = K/32, K16 = K/16;
  global const char *wp = Wr + ((size_t)(g/H0)*K16*2*H0 + (g%H0))*16;
  global const half *dp = wdr + (size_t)g*KB*2;
  global const char *x0p = X + (size_t)min(t0+0,N-1)*K; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const char *x1p = X + (size_t)min(t0+1,N-1)*K; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  global const char *x2p = X + (size_t)min(t0+2,N-1)*K; global const float *e2p = xd + (size_t)min(t0+2,N-1)*KB;
  global const char *x3p = X + (size_t)min(t0+3,N-1)*K; global const float *e3p = xd + (size_t)min(t0+3,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s0_2=0; int s0_3=0; int s1_0=0; int s1_1=0; int s1_2=0; int s1_3=0;
    for (int h=0; h<2; h++) { const int k16 = kb*2+h;
      const char16 x0 = vload16(k16, x0p);
      const char16 x1 = vload16(k16, x1p);
      const char16 x2 = vload16(k16, x2p);
      const char16 x3 = vload16(k16, x3p);
      { const char16 w = vload16(0, wp + ((size_t)k16*2*H0 + 0*H0)*16);
        s0_0 += D16(w, x0);
        s0_1 += D16(w, x1);
        s0_2 += D16(w, x2);
        s0_3 += D16(w, x3);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*2*H0 + 1*H0)*16);
        s1_0 += D16(w, x0);
        s1_1 += D16(w, x1);
        s1_2 += D16(w, x2);
        s1_3 += D16(w, x3);
      }
    }
    const float2 ws = vload_half2(kb, dp);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    const float xs2 = e2p[kb];
    const float xs3 = e3p[kb];
    a0_0 = mad((float)s0_0, ws.s0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws.s0*xs1, a0_1);
    a0_2 = mad((float)s0_2, ws.s0*xs2, a0_2);
    a0_3 = mad((float)s0_3, ws.s0*xs3, a0_3);
    a1_0 = mad((float)s1_0, ws.s1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws.s1*xs1, a1_1);
    a1_2 = mad((float)s1_2, ws.s1*xs2, a1_2);
    a1_3 = mad((float)s1_3, ws.s1*xs3, a1_3);
  }
  if (t0+0<N) { if (r0+0<M) dst[(size_t)(t0+0)*M + r0+0] = a0_0; if (r0+1<M) dst[(size_t)(t0+0)*M + r0+1] = a1_0; }
  if (t0+1<N) { if (r0+0<M) dst[(size_t)(t0+1)*M + r0+0] = a0_1; if (r0+1<M) dst[(size_t)(t0+1)*M + r0+1] = a1_1; }
  if (t0+2<N) { if (r0+0<M) dst[(size_t)(t0+2)*M + r0+0] = a0_2; if (r0+1<M) dst[(size_t)(t0+2)*M + r0+1] = a1_2; }
  if (t0+3<N) { if (r0+0<M) dst[(size_t)(t0+3)*M + r0+0] = a0_3; if (r0+1<M) dst[(size_t)(t0+3)*M + r0+1] = a1_3; }
}
kernel void r_i8_2x8(global const char *Wr, global const half *wdr, global const char *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int g = get_global_id(0), t0 = get_global_id(1)*8; const int r0 = g*2; if (r0>=M||t0>=N) return;
  const int KB = K/32, K16 = K/16;
  global const char *wp = Wr + ((size_t)(g/H0)*K16*2*H0 + (g%H0))*16;
  global const half *dp = wdr + (size_t)g*KB*2;
  global const char *x0p = X + (size_t)min(t0+0,N-1)*K; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const char *x1p = X + (size_t)min(t0+1,N-1)*K; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  global const char *x2p = X + (size_t)min(t0+2,N-1)*K; global const float *e2p = xd + (size_t)min(t0+2,N-1)*KB;
  global const char *x3p = X + (size_t)min(t0+3,N-1)*K; global const float *e3p = xd + (size_t)min(t0+3,N-1)*KB;
  global const char *x4p = X + (size_t)min(t0+4,N-1)*K; global const float *e4p = xd + (size_t)min(t0+4,N-1)*KB;
  global const char *x5p = X + (size_t)min(t0+5,N-1)*K; global const float *e5p = xd + (size_t)min(t0+5,N-1)*KB;
  global const char *x6p = X + (size_t)min(t0+6,N-1)*K; global const float *e6p = xd + (size_t)min(t0+6,N-1)*KB;
  global const char *x7p = X + (size_t)min(t0+7,N-1)*K; global const float *e7p = xd + (size_t)min(t0+7,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a0_4=0.0f; float a0_5=0.0f; float a0_6=0.0f; float a0_7=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f; float a1_4=0.0f; float a1_5=0.0f; float a1_6=0.0f; float a1_7=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s0_2=0; int s0_3=0; int s0_4=0; int s0_5=0; int s0_6=0; int s0_7=0; int s1_0=0; int s1_1=0; int s1_2=0; int s1_3=0; int s1_4=0; int s1_5=0; int s1_6=0; int s1_7=0;
    for (int h=0; h<2; h++) { const int k16 = kb*2+h;
      const char16 x0 = vload16(k16, x0p);
      const char16 x1 = vload16(k16, x1p);
      const char16 x2 = vload16(k16, x2p);
      const char16 x3 = vload16(k16, x3p);
      const char16 x4 = vload16(k16, x4p);
      const char16 x5 = vload16(k16, x5p);
      const char16 x6 = vload16(k16, x6p);
      const char16 x7 = vload16(k16, x7p);
      { const char16 w = vload16(0, wp + ((size_t)k16*2*H0 + 0*H0)*16);
        s0_0 += D16(w, x0);
        s0_1 += D16(w, x1);
        s0_2 += D16(w, x2);
        s0_3 += D16(w, x3);
        s0_4 += D16(w, x4);
        s0_5 += D16(w, x5);
        s0_6 += D16(w, x6);
        s0_7 += D16(w, x7);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*2*H0 + 1*H0)*16);
        s1_0 += D16(w, x0);
        s1_1 += D16(w, x1);
        s1_2 += D16(w, x2);
        s1_3 += D16(w, x3);
        s1_4 += D16(w, x4);
        s1_5 += D16(w, x5);
        s1_6 += D16(w, x6);
        s1_7 += D16(w, x7);
      }
    }
    const float2 ws = vload_half2(kb, dp);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    const float xs2 = e2p[kb];
    const float xs3 = e3p[kb];
    const float xs4 = e4p[kb];
    const float xs5 = e5p[kb];
    const float xs6 = e6p[kb];
    const float xs7 = e7p[kb];
    a0_0 = mad((float)s0_0, ws.s0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws.s0*xs1, a0_1);
    a0_2 = mad((float)s0_2, ws.s0*xs2, a0_2);
    a0_3 = mad((float)s0_3, ws.s0*xs3, a0_3);
    a0_4 = mad((float)s0_4, ws.s0*xs4, a0_4);
    a0_5 = mad((float)s0_5, ws.s0*xs5, a0_5);
    a0_6 = mad((float)s0_6, ws.s0*xs6, a0_6);
    a0_7 = mad((float)s0_7, ws.s0*xs7, a0_7);
    a1_0 = mad((float)s1_0, ws.s1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws.s1*xs1, a1_1);
    a1_2 = mad((float)s1_2, ws.s1*xs2, a1_2);
    a1_3 = mad((float)s1_3, ws.s1*xs3, a1_3);
    a1_4 = mad((float)s1_4, ws.s1*xs4, a1_4);
    a1_5 = mad((float)s1_5, ws.s1*xs5, a1_5);
    a1_6 = mad((float)s1_6, ws.s1*xs6, a1_6);
    a1_7 = mad((float)s1_7, ws.s1*xs7, a1_7);
  }
  if (t0+0<N) { if (r0+0<M) dst[(size_t)(t0+0)*M + r0+0] = a0_0; if (r0+1<M) dst[(size_t)(t0+0)*M + r0+1] = a1_0; }
  if (t0+1<N) { if (r0+0<M) dst[(size_t)(t0+1)*M + r0+0] = a0_1; if (r0+1<M) dst[(size_t)(t0+1)*M + r0+1] = a1_1; }
  if (t0+2<N) { if (r0+0<M) dst[(size_t)(t0+2)*M + r0+0] = a0_2; if (r0+1<M) dst[(size_t)(t0+2)*M + r0+1] = a1_2; }
  if (t0+3<N) { if (r0+0<M) dst[(size_t)(t0+3)*M + r0+0] = a0_3; if (r0+1<M) dst[(size_t)(t0+3)*M + r0+1] = a1_3; }
  if (t0+4<N) { if (r0+0<M) dst[(size_t)(t0+4)*M + r0+0] = a0_4; if (r0+1<M) dst[(size_t)(t0+4)*M + r0+1] = a1_4; }
  if (t0+5<N) { if (r0+0<M) dst[(size_t)(t0+5)*M + r0+0] = a0_5; if (r0+1<M) dst[(size_t)(t0+5)*M + r0+1] = a1_5; }
  if (t0+6<N) { if (r0+0<M) dst[(size_t)(t0+6)*M + r0+0] = a0_6; if (r0+1<M) dst[(size_t)(t0+6)*M + r0+1] = a1_6; }
  if (t0+7<N) { if (r0+0<M) dst[(size_t)(t0+7)*M + r0+0] = a0_7; if (r0+1<M) dst[(size_t)(t0+7)*M + r0+1] = a1_7; }
}
kernel void r_i8_8x2(global const char *Wr, global const half *wdr, global const char *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int g = get_global_id(0), t0 = get_global_id(1)*2; const int r0 = g*8; if (r0>=M||t0>=N) return;
  const int KB = K/32, K16 = K/16;
  global const char *wp = Wr + ((size_t)(g/H0)*K16*8*H0 + (g%H0))*16;
  global const half *dp = wdr + (size_t)g*KB*8;
  global const char *x0p = X + (size_t)min(t0+0,N-1)*K; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const char *x1p = X + (size_t)min(t0+1,N-1)*K; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a2_0=0.0f; float a2_1=0.0f; float a3_0=0.0f; float a3_1=0.0f; float a4_0=0.0f; float a4_1=0.0f; float a5_0=0.0f; float a5_1=0.0f; float a6_0=0.0f; float a6_1=0.0f; float a7_0=0.0f; float a7_1=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s1_0=0; int s1_1=0; int s2_0=0; int s2_1=0; int s3_0=0; int s3_1=0; int s4_0=0; int s4_1=0; int s5_0=0; int s5_1=0; int s6_0=0; int s6_1=0; int s7_0=0; int s7_1=0;
    for (int h=0; h<2; h++) { const int k16 = kb*2+h;
      const char16 x0 = vload16(k16, x0p);
      const char16 x1 = vload16(k16, x1p);
      { const char16 w = vload16(0, wp + ((size_t)k16*8*H0 + 0*H0)*16);
        s0_0 += D16(w, x0);
        s0_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*8*H0 + 1*H0)*16);
        s1_0 += D16(w, x0);
        s1_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*8*H0 + 2*H0)*16);
        s2_0 += D16(w, x0);
        s2_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*8*H0 + 3*H0)*16);
        s3_0 += D16(w, x0);
        s3_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*8*H0 + 4*H0)*16);
        s4_0 += D16(w, x0);
        s4_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*8*H0 + 5*H0)*16);
        s5_0 += D16(w, x0);
        s5_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*8*H0 + 6*H0)*16);
        s6_0 += D16(w, x0);
        s6_1 += D16(w, x1);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*8*H0 + 7*H0)*16);
        s7_0 += D16(w, x0);
        s7_1 += D16(w, x1);
      }
    }
    const float8 ws = vload_half8(kb, dp);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    a0_0 = mad((float)s0_0, ws.s0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws.s0*xs1, a0_1);
    a1_0 = mad((float)s1_0, ws.s1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws.s1*xs1, a1_1);
    a2_0 = mad((float)s2_0, ws.s2*xs0, a2_0);
    a2_1 = mad((float)s2_1, ws.s2*xs1, a2_1);
    a3_0 = mad((float)s3_0, ws.s3*xs0, a3_0);
    a3_1 = mad((float)s3_1, ws.s3*xs1, a3_1);
    a4_0 = mad((float)s4_0, ws.s4*xs0, a4_0);
    a4_1 = mad((float)s4_1, ws.s4*xs1, a4_1);
    a5_0 = mad((float)s5_0, ws.s5*xs0, a5_0);
    a5_1 = mad((float)s5_1, ws.s5*xs1, a5_1);
    a6_0 = mad((float)s6_0, ws.s6*xs0, a6_0);
    a6_1 = mad((float)s6_1, ws.s6*xs1, a6_1);
    a7_0 = mad((float)s7_0, ws.s7*xs0, a7_0);
    a7_1 = mad((float)s7_1, ws.s7*xs1, a7_1);
  }
  if (t0+0<N) { if (r0+0<M) dst[(size_t)(t0+0)*M + r0+0] = a0_0; if (r0+1<M) dst[(size_t)(t0+0)*M + r0+1] = a1_0; if (r0+2<M) dst[(size_t)(t0+0)*M + r0+2] = a2_0; if (r0+3<M) dst[(size_t)(t0+0)*M + r0+3] = a3_0; if (r0+4<M) dst[(size_t)(t0+0)*M + r0+4] = a4_0; if (r0+5<M) dst[(size_t)(t0+0)*M + r0+5] = a5_0; if (r0+6<M) dst[(size_t)(t0+0)*M + r0+6] = a6_0; if (r0+7<M) dst[(size_t)(t0+0)*M + r0+7] = a7_0; }
  if (t0+1<N) { if (r0+0<M) dst[(size_t)(t0+1)*M + r0+0] = a0_1; if (r0+1<M) dst[(size_t)(t0+1)*M + r0+1] = a1_1; if (r0+2<M) dst[(size_t)(t0+1)*M + r0+2] = a2_1; if (r0+3<M) dst[(size_t)(t0+1)*M + r0+3] = a3_1; if (r0+4<M) dst[(size_t)(t0+1)*M + r0+4] = a4_1; if (r0+5<M) dst[(size_t)(t0+1)*M + r0+5] = a5_1; if (r0+6<M) dst[(size_t)(t0+1)*M + r0+6] = a6_1; if (r0+7<M) dst[(size_t)(t0+1)*M + r0+7] = a7_1; }
}
kernel void r_i8_4x1(global const char *Wr, global const half *wdr, global const char *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int g = get_global_id(0), t0 = get_global_id(1)*1; const int r0 = g*4; if (r0>=M||t0>=N) return;
  const int KB = K/32, K16 = K/16;
  global const char *wp = Wr + ((size_t)(g/H0)*K16*4*H0 + (g%H0))*16;
  global const half *dp = wdr + (size_t)g*KB*4;
  global const char *x0p = X + (size_t)min(t0+0,N-1)*K; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  float a0_0=0.0f; float a1_0=0.0f; float a2_0=0.0f; float a3_0=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s1_0=0; int s2_0=0; int s3_0=0;
    for (int h=0; h<2; h++) { const int k16 = kb*2+h;
      const char16 x0 = vload16(k16, x0p);
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 0*H0)*16);
        s0_0 += D16(w, x0);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 1*H0)*16);
        s1_0 += D16(w, x0);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 2*H0)*16);
        s2_0 += D16(w, x0);
      }
      { const char16 w = vload16(0, wp + ((size_t)k16*4*H0 + 3*H0)*16);
        s3_0 += D16(w, x0);
      }
    }
    const float4 ws = vload_half4(kb, dp);
    const float xs0 = e0p[kb];
    a0_0 = mad((float)s0_0, ws.s0*xs0, a0_0);
    a1_0 = mad((float)s1_0, ws.s1*xs0, a1_0);
    a2_0 = mad((float)s2_0, ws.s2*xs0, a2_0);
    a3_0 = mad((float)s3_0, ws.s3*xs0, a3_0);
  }
  if (t0+0<N) { if (r0+3<M) vstore4((float4)(a0_0,a1_0,a2_0,a3_0), 0, dst + (size_t)(t0+0)*M + r0); else { if (r0+0<M) dst[(size_t)(t0+0)*M + r0+0] = a0_0; if (r0+1<M) dst[(size_t)(t0+0)*M + r0+1] = a1_0; if (r0+2<M) dst[(size_t)(t0+0)*M + r0+2] = a2_0; if (r0+3<M) dst[(size_t)(t0+0)*M + r0+3] = a3_0; } }
}
