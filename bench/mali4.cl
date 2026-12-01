#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable
kernel void x_i8_1x8(global const int *W, global const half *wd, global const int *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*1, t0=get_global_id(1)*8; if (r0>=M||t0>=N) return; const int KB=K/32, K4=K/4;
  global const int *w0p = W + (size_t)min(r0+0,M-1)*K4; global const half *d0p = wd + (size_t)min(r0+0,M-1)*KB;
  global const int *x0p = X + (size_t)min(t0+0,N-1)*K4; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const int *x1p = X + (size_t)min(t0+1,N-1)*K4; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  global const int *x2p = X + (size_t)min(t0+2,N-1)*K4; global const float *e2p = xd + (size_t)min(t0+2,N-1)*KB;
  global const int *x3p = X + (size_t)min(t0+3,N-1)*K4; global const float *e3p = xd + (size_t)min(t0+3,N-1)*KB;
  global const int *x4p = X + (size_t)min(t0+4,N-1)*K4; global const float *e4p = xd + (size_t)min(t0+4,N-1)*KB;
  global const int *x5p = X + (size_t)min(t0+5,N-1)*K4; global const float *e5p = xd + (size_t)min(t0+5,N-1)*KB;
  global const int *x6p = X + (size_t)min(t0+6,N-1)*K4; global const float *e6p = xd + (size_t)min(t0+6,N-1)*KB;
  global const int *x7p = X + (size_t)min(t0+7,N-1)*K4; global const float *e7p = xd + (size_t)min(t0+7,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a0_4=0.0f; float a0_5=0.0f; float a0_6=0.0f; float a0_7=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s0_2=0; int s0_3=0; int s0_4=0; int s0_5=0; int s0_6=0; int s0_7=0;
    for (int h=0; h<2; h++) { const int o = kb*8 + h*4;
      const int4 w0 = vload4(0, w0p + o);
      const int4 x0 = vload4(0, x0p + o);
      const int4 x1 = vload4(0, x1p + o);
      const int4 x2 = vload4(0, x2p + o);
      const int4 x3 = vload4(0, x3p + o);
      const int4 x4 = vload4(0, x4p + o);
      const int4 x5 = vload4(0, x5p + o);
      const int4 x6 = vload4(0, x6p + o);
      const int4 x7 = vload4(0, x7p + o);
      s0_0 += arm_dot(as_char4(w0.x),as_char4(x0.x)) + arm_dot(as_char4(w0.y),as_char4(x0.y)) + arm_dot(as_char4(w0.z),as_char4(x0.z)) + arm_dot(as_char4(w0.w),as_char4(x0.w));
      s0_1 += arm_dot(as_char4(w0.x),as_char4(x1.x)) + arm_dot(as_char4(w0.y),as_char4(x1.y)) + arm_dot(as_char4(w0.z),as_char4(x1.z)) + arm_dot(as_char4(w0.w),as_char4(x1.w));
      s0_2 += arm_dot(as_char4(w0.x),as_char4(x2.x)) + arm_dot(as_char4(w0.y),as_char4(x2.y)) + arm_dot(as_char4(w0.z),as_char4(x2.z)) + arm_dot(as_char4(w0.w),as_char4(x2.w));
      s0_3 += arm_dot(as_char4(w0.x),as_char4(x3.x)) + arm_dot(as_char4(w0.y),as_char4(x3.y)) + arm_dot(as_char4(w0.z),as_char4(x3.z)) + arm_dot(as_char4(w0.w),as_char4(x3.w));
      s0_4 += arm_dot(as_char4(w0.x),as_char4(x4.x)) + arm_dot(as_char4(w0.y),as_char4(x4.y)) + arm_dot(as_char4(w0.z),as_char4(x4.z)) + arm_dot(as_char4(w0.w),as_char4(x4.w));
      s0_5 += arm_dot(as_char4(w0.x),as_char4(x5.x)) + arm_dot(as_char4(w0.y),as_char4(x5.y)) + arm_dot(as_char4(w0.z),as_char4(x5.z)) + arm_dot(as_char4(w0.w),as_char4(x5.w));
      s0_6 += arm_dot(as_char4(w0.x),as_char4(x6.x)) + arm_dot(as_char4(w0.y),as_char4(x6.y)) + arm_dot(as_char4(w0.z),as_char4(x6.z)) + arm_dot(as_char4(w0.w),as_char4(x6.w));
      s0_7 += arm_dot(as_char4(w0.x),as_char4(x7.x)) + arm_dot(as_char4(w0.y),as_char4(x7.y)) + arm_dot(as_char4(w0.z),as_char4(x7.z)) + arm_dot(as_char4(w0.w),as_char4(x7.w));
    }
    const float ws0 = vload_half(kb, d0p);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    const float xs2 = e2p[kb];
    const float xs3 = e3p[kb];
    const float xs4 = e4p[kb];
    const float xs5 = e5p[kb];
    const float xs6 = e6p[kb];
    const float xs7 = e7p[kb];
    a0_0 = mad((float)s0_0, ws0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws0*xs1, a0_1);
    a0_2 = mad((float)s0_2, ws0*xs2, a0_2);
    a0_3 = mad((float)s0_3, ws0*xs3, a0_3);
    a0_4 = mad((float)s0_4, ws0*xs4, a0_4);
    a0_5 = mad((float)s0_5, ws0*xs5, a0_5);
    a0_6 = mad((float)s0_6, ws0*xs6, a0_6);
    a0_7 = mad((float)s0_7, ws0*xs7, a0_7);
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+0<M && t0+4<N) dst[(size_t)(t0+4)*M + r0+0] = a0_4;
  if (r0+0<M && t0+5<N) dst[(size_t)(t0+5)*M + r0+0] = a0_5;
  if (r0+0<M && t0+6<N) dst[(size_t)(t0+6)*M + r0+0] = a0_6;
  if (r0+0<M && t0+7<N) dst[(size_t)(t0+7)*M + r0+0] = a0_7;
}
kernel void x_i8_2x4(global const int *W, global const half *wd, global const int *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*2, t0=get_global_id(1)*4; if (r0>=M||t0>=N) return; const int KB=K/32, K4=K/4;
  global const int *w0p = W + (size_t)min(r0+0,M-1)*K4; global const half *d0p = wd + (size_t)min(r0+0,M-1)*KB;
  global const int *w1p = W + (size_t)min(r0+1,M-1)*K4; global const half *d1p = wd + (size_t)min(r0+1,M-1)*KB;
  global const int *x0p = X + (size_t)min(t0+0,N-1)*K4; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const int *x1p = X + (size_t)min(t0+1,N-1)*K4; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  global const int *x2p = X + (size_t)min(t0+2,N-1)*K4; global const float *e2p = xd + (size_t)min(t0+2,N-1)*KB;
  global const int *x3p = X + (size_t)min(t0+3,N-1)*K4; global const float *e3p = xd + (size_t)min(t0+3,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s0_2=0; int s0_3=0; int s1_0=0; int s1_1=0; int s1_2=0; int s1_3=0;
    for (int h=0; h<2; h++) { const int o = kb*8 + h*4;
      const int4 w0 = vload4(0, w0p + o);
      const int4 w1 = vload4(0, w1p + o);
      const int4 x0 = vload4(0, x0p + o);
      const int4 x1 = vload4(0, x1p + o);
      const int4 x2 = vload4(0, x2p + o);
      const int4 x3 = vload4(0, x3p + o);
      s0_0 += arm_dot(as_char4(w0.x),as_char4(x0.x)) + arm_dot(as_char4(w0.y),as_char4(x0.y)) + arm_dot(as_char4(w0.z),as_char4(x0.z)) + arm_dot(as_char4(w0.w),as_char4(x0.w));
      s0_1 += arm_dot(as_char4(w0.x),as_char4(x1.x)) + arm_dot(as_char4(w0.y),as_char4(x1.y)) + arm_dot(as_char4(w0.z),as_char4(x1.z)) + arm_dot(as_char4(w0.w),as_char4(x1.w));
      s0_2 += arm_dot(as_char4(w0.x),as_char4(x2.x)) + arm_dot(as_char4(w0.y),as_char4(x2.y)) + arm_dot(as_char4(w0.z),as_char4(x2.z)) + arm_dot(as_char4(w0.w),as_char4(x2.w));
      s0_3 += arm_dot(as_char4(w0.x),as_char4(x3.x)) + arm_dot(as_char4(w0.y),as_char4(x3.y)) + arm_dot(as_char4(w0.z),as_char4(x3.z)) + arm_dot(as_char4(w0.w),as_char4(x3.w));
      s1_0 += arm_dot(as_char4(w1.x),as_char4(x0.x)) + arm_dot(as_char4(w1.y),as_char4(x0.y)) + arm_dot(as_char4(w1.z),as_char4(x0.z)) + arm_dot(as_char4(w1.w),as_char4(x0.w));
      s1_1 += arm_dot(as_char4(w1.x),as_char4(x1.x)) + arm_dot(as_char4(w1.y),as_char4(x1.y)) + arm_dot(as_char4(w1.z),as_char4(x1.z)) + arm_dot(as_char4(w1.w),as_char4(x1.w));
      s1_2 += arm_dot(as_char4(w1.x),as_char4(x2.x)) + arm_dot(as_char4(w1.y),as_char4(x2.y)) + arm_dot(as_char4(w1.z),as_char4(x2.z)) + arm_dot(as_char4(w1.w),as_char4(x2.w));
      s1_3 += arm_dot(as_char4(w1.x),as_char4(x3.x)) + arm_dot(as_char4(w1.y),as_char4(x3.y)) + arm_dot(as_char4(w1.z),as_char4(x3.z)) + arm_dot(as_char4(w1.w),as_char4(x3.w));
    }
    const float ws0 = vload_half(kb, d0p);
    const float ws1 = vload_half(kb, d1p);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    const float xs2 = e2p[kb];
    const float xs3 = e3p[kb];
    a0_0 = mad((float)s0_0, ws0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws0*xs1, a0_1);
    a0_2 = mad((float)s0_2, ws0*xs2, a0_2);
    a0_3 = mad((float)s0_3, ws0*xs3, a0_3);
    a1_0 = mad((float)s1_0, ws1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws1*xs1, a1_1);
    a1_2 = mad((float)s1_2, ws1*xs2, a1_2);
    a1_3 = mad((float)s1_3, ws1*xs3, a1_3);
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+1<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+1] = a1_0;
  if (r0+1<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+1] = a1_1;
  if (r0+1<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+1] = a1_2;
  if (r0+1<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+1] = a1_3;
}
kernel void x_i8_2x8(global const int *W, global const half *wd, global const int *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*2, t0=get_global_id(1)*8; if (r0>=M||t0>=N) return; const int KB=K/32, K4=K/4;
  global const int *w0p = W + (size_t)min(r0+0,M-1)*K4; global const half *d0p = wd + (size_t)min(r0+0,M-1)*KB;
  global const int *w1p = W + (size_t)min(r0+1,M-1)*K4; global const half *d1p = wd + (size_t)min(r0+1,M-1)*KB;
  global const int *x0p = X + (size_t)min(t0+0,N-1)*K4; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const int *x1p = X + (size_t)min(t0+1,N-1)*K4; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  global const int *x2p = X + (size_t)min(t0+2,N-1)*K4; global const float *e2p = xd + (size_t)min(t0+2,N-1)*KB;
  global const int *x3p = X + (size_t)min(t0+3,N-1)*K4; global const float *e3p = xd + (size_t)min(t0+3,N-1)*KB;
  global const int *x4p = X + (size_t)min(t0+4,N-1)*K4; global const float *e4p = xd + (size_t)min(t0+4,N-1)*KB;
  global const int *x5p = X + (size_t)min(t0+5,N-1)*K4; global const float *e5p = xd + (size_t)min(t0+5,N-1)*KB;
  global const int *x6p = X + (size_t)min(t0+6,N-1)*K4; global const float *e6p = xd + (size_t)min(t0+6,N-1)*KB;
  global const int *x7p = X + (size_t)min(t0+7,N-1)*K4; global const float *e7p = xd + (size_t)min(t0+7,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a0_4=0.0f; float a0_5=0.0f; float a0_6=0.0f; float a0_7=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f; float a1_4=0.0f; float a1_5=0.0f; float a1_6=0.0f; float a1_7=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s0_2=0; int s0_3=0; int s0_4=0; int s0_5=0; int s0_6=0; int s0_7=0; int s1_0=0; int s1_1=0; int s1_2=0; int s1_3=0; int s1_4=0; int s1_5=0; int s1_6=0; int s1_7=0;
    for (int h=0; h<2; h++) { const int o = kb*8 + h*4;
      const int4 w0 = vload4(0, w0p + o);
      const int4 w1 = vload4(0, w1p + o);
      const int4 x0 = vload4(0, x0p + o);
      const int4 x1 = vload4(0, x1p + o);
      const int4 x2 = vload4(0, x2p + o);
      const int4 x3 = vload4(0, x3p + o);
      const int4 x4 = vload4(0, x4p + o);
      const int4 x5 = vload4(0, x5p + o);
      const int4 x6 = vload4(0, x6p + o);
      const int4 x7 = vload4(0, x7p + o);
      s0_0 += arm_dot(as_char4(w0.x),as_char4(x0.x)) + arm_dot(as_char4(w0.y),as_char4(x0.y)) + arm_dot(as_char4(w0.z),as_char4(x0.z)) + arm_dot(as_char4(w0.w),as_char4(x0.w));
      s0_1 += arm_dot(as_char4(w0.x),as_char4(x1.x)) + arm_dot(as_char4(w0.y),as_char4(x1.y)) + arm_dot(as_char4(w0.z),as_char4(x1.z)) + arm_dot(as_char4(w0.w),as_char4(x1.w));
      s0_2 += arm_dot(as_char4(w0.x),as_char4(x2.x)) + arm_dot(as_char4(w0.y),as_char4(x2.y)) + arm_dot(as_char4(w0.z),as_char4(x2.z)) + arm_dot(as_char4(w0.w),as_char4(x2.w));
      s0_3 += arm_dot(as_char4(w0.x),as_char4(x3.x)) + arm_dot(as_char4(w0.y),as_char4(x3.y)) + arm_dot(as_char4(w0.z),as_char4(x3.z)) + arm_dot(as_char4(w0.w),as_char4(x3.w));
      s0_4 += arm_dot(as_char4(w0.x),as_char4(x4.x)) + arm_dot(as_char4(w0.y),as_char4(x4.y)) + arm_dot(as_char4(w0.z),as_char4(x4.z)) + arm_dot(as_char4(w0.w),as_char4(x4.w));
      s0_5 += arm_dot(as_char4(w0.x),as_char4(x5.x)) + arm_dot(as_char4(w0.y),as_char4(x5.y)) + arm_dot(as_char4(w0.z),as_char4(x5.z)) + arm_dot(as_char4(w0.w),as_char4(x5.w));
      s0_6 += arm_dot(as_char4(w0.x),as_char4(x6.x)) + arm_dot(as_char4(w0.y),as_char4(x6.y)) + arm_dot(as_char4(w0.z),as_char4(x6.z)) + arm_dot(as_char4(w0.w),as_char4(x6.w));
      s0_7 += arm_dot(as_char4(w0.x),as_char4(x7.x)) + arm_dot(as_char4(w0.y),as_char4(x7.y)) + arm_dot(as_char4(w0.z),as_char4(x7.z)) + arm_dot(as_char4(w0.w),as_char4(x7.w));
      s1_0 += arm_dot(as_char4(w1.x),as_char4(x0.x)) + arm_dot(as_char4(w1.y),as_char4(x0.y)) + arm_dot(as_char4(w1.z),as_char4(x0.z)) + arm_dot(as_char4(w1.w),as_char4(x0.w));
      s1_1 += arm_dot(as_char4(w1.x),as_char4(x1.x)) + arm_dot(as_char4(w1.y),as_char4(x1.y)) + arm_dot(as_char4(w1.z),as_char4(x1.z)) + arm_dot(as_char4(w1.w),as_char4(x1.w));
      s1_2 += arm_dot(as_char4(w1.x),as_char4(x2.x)) + arm_dot(as_char4(w1.y),as_char4(x2.y)) + arm_dot(as_char4(w1.z),as_char4(x2.z)) + arm_dot(as_char4(w1.w),as_char4(x2.w));
      s1_3 += arm_dot(as_char4(w1.x),as_char4(x3.x)) + arm_dot(as_char4(w1.y),as_char4(x3.y)) + arm_dot(as_char4(w1.z),as_char4(x3.z)) + arm_dot(as_char4(w1.w),as_char4(x3.w));
      s1_4 += arm_dot(as_char4(w1.x),as_char4(x4.x)) + arm_dot(as_char4(w1.y),as_char4(x4.y)) + arm_dot(as_char4(w1.z),as_char4(x4.z)) + arm_dot(as_char4(w1.w),as_char4(x4.w));
      s1_5 += arm_dot(as_char4(w1.x),as_char4(x5.x)) + arm_dot(as_char4(w1.y),as_char4(x5.y)) + arm_dot(as_char4(w1.z),as_char4(x5.z)) + arm_dot(as_char4(w1.w),as_char4(x5.w));
      s1_6 += arm_dot(as_char4(w1.x),as_char4(x6.x)) + arm_dot(as_char4(w1.y),as_char4(x6.y)) + arm_dot(as_char4(w1.z),as_char4(x6.z)) + arm_dot(as_char4(w1.w),as_char4(x6.w));
      s1_7 += arm_dot(as_char4(w1.x),as_char4(x7.x)) + arm_dot(as_char4(w1.y),as_char4(x7.y)) + arm_dot(as_char4(w1.z),as_char4(x7.z)) + arm_dot(as_char4(w1.w),as_char4(x7.w));
    }
    const float ws0 = vload_half(kb, d0p);
    const float ws1 = vload_half(kb, d1p);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    const float xs2 = e2p[kb];
    const float xs3 = e3p[kb];
    const float xs4 = e4p[kb];
    const float xs5 = e5p[kb];
    const float xs6 = e6p[kb];
    const float xs7 = e7p[kb];
    a0_0 = mad((float)s0_0, ws0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws0*xs1, a0_1);
    a0_2 = mad((float)s0_2, ws0*xs2, a0_2);
    a0_3 = mad((float)s0_3, ws0*xs3, a0_3);
    a0_4 = mad((float)s0_4, ws0*xs4, a0_4);
    a0_5 = mad((float)s0_5, ws0*xs5, a0_5);
    a0_6 = mad((float)s0_6, ws0*xs6, a0_6);
    a0_7 = mad((float)s0_7, ws0*xs7, a0_7);
    a1_0 = mad((float)s1_0, ws1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws1*xs1, a1_1);
    a1_2 = mad((float)s1_2, ws1*xs2, a1_2);
    a1_3 = mad((float)s1_3, ws1*xs3, a1_3);
    a1_4 = mad((float)s1_4, ws1*xs4, a1_4);
    a1_5 = mad((float)s1_5, ws1*xs5, a1_5);
    a1_6 = mad((float)s1_6, ws1*xs6, a1_6);
    a1_7 = mad((float)s1_7, ws1*xs7, a1_7);
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+0<M && t0+4<N) dst[(size_t)(t0+4)*M + r0+0] = a0_4;
  if (r0+0<M && t0+5<N) dst[(size_t)(t0+5)*M + r0+0] = a0_5;
  if (r0+0<M && t0+6<N) dst[(size_t)(t0+6)*M + r0+0] = a0_6;
  if (r0+0<M && t0+7<N) dst[(size_t)(t0+7)*M + r0+0] = a0_7;
  if (r0+1<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+1] = a1_0;
  if (r0+1<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+1] = a1_1;
  if (r0+1<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+1] = a1_2;
  if (r0+1<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+1] = a1_3;
  if (r0+1<M && t0+4<N) dst[(size_t)(t0+4)*M + r0+1] = a1_4;
  if (r0+1<M && t0+5<N) dst[(size_t)(t0+5)*M + r0+1] = a1_5;
  if (r0+1<M && t0+6<N) dst[(size_t)(t0+6)*M + r0+1] = a1_6;
  if (r0+1<M && t0+7<N) dst[(size_t)(t0+7)*M + r0+1] = a1_7;
}
kernel void x_i8_4x4(global const int *W, global const half *wd, global const int *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*4, t0=get_global_id(1)*4; if (r0>=M||t0>=N) return; const int KB=K/32, K4=K/4;
  global const int *w0p = W + (size_t)min(r0+0,M-1)*K4; global const half *d0p = wd + (size_t)min(r0+0,M-1)*KB;
  global const int *w1p = W + (size_t)min(r0+1,M-1)*K4; global const half *d1p = wd + (size_t)min(r0+1,M-1)*KB;
  global const int *w2p = W + (size_t)min(r0+2,M-1)*K4; global const half *d2p = wd + (size_t)min(r0+2,M-1)*KB;
  global const int *w3p = W + (size_t)min(r0+3,M-1)*K4; global const half *d3p = wd + (size_t)min(r0+3,M-1)*KB;
  global const int *x0p = X + (size_t)min(t0+0,N-1)*K4; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const int *x1p = X + (size_t)min(t0+1,N-1)*K4; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  global const int *x2p = X + (size_t)min(t0+2,N-1)*K4; global const float *e2p = xd + (size_t)min(t0+2,N-1)*KB;
  global const int *x3p = X + (size_t)min(t0+3,N-1)*K4; global const float *e3p = xd + (size_t)min(t0+3,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f; float a2_0=0.0f; float a2_1=0.0f; float a2_2=0.0f; float a2_3=0.0f; float a3_0=0.0f; float a3_1=0.0f; float a3_2=0.0f; float a3_3=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s0_2=0; int s0_3=0; int s1_0=0; int s1_1=0; int s1_2=0; int s1_3=0; int s2_0=0; int s2_1=0; int s2_2=0; int s2_3=0; int s3_0=0; int s3_1=0; int s3_2=0; int s3_3=0;
    for (int h=0; h<2; h++) { const int o = kb*8 + h*4;
      const int4 w0 = vload4(0, w0p + o);
      const int4 w1 = vload4(0, w1p + o);
      const int4 w2 = vload4(0, w2p + o);
      const int4 w3 = vload4(0, w3p + o);
      const int4 x0 = vload4(0, x0p + o);
      const int4 x1 = vload4(0, x1p + o);
      const int4 x2 = vload4(0, x2p + o);
      const int4 x3 = vload4(0, x3p + o);
      s0_0 += arm_dot(as_char4(w0.x),as_char4(x0.x)) + arm_dot(as_char4(w0.y),as_char4(x0.y)) + arm_dot(as_char4(w0.z),as_char4(x0.z)) + arm_dot(as_char4(w0.w),as_char4(x0.w));
      s0_1 += arm_dot(as_char4(w0.x),as_char4(x1.x)) + arm_dot(as_char4(w0.y),as_char4(x1.y)) + arm_dot(as_char4(w0.z),as_char4(x1.z)) + arm_dot(as_char4(w0.w),as_char4(x1.w));
      s0_2 += arm_dot(as_char4(w0.x),as_char4(x2.x)) + arm_dot(as_char4(w0.y),as_char4(x2.y)) + arm_dot(as_char4(w0.z),as_char4(x2.z)) + arm_dot(as_char4(w0.w),as_char4(x2.w));
      s0_3 += arm_dot(as_char4(w0.x),as_char4(x3.x)) + arm_dot(as_char4(w0.y),as_char4(x3.y)) + arm_dot(as_char4(w0.z),as_char4(x3.z)) + arm_dot(as_char4(w0.w),as_char4(x3.w));
      s1_0 += arm_dot(as_char4(w1.x),as_char4(x0.x)) + arm_dot(as_char4(w1.y),as_char4(x0.y)) + arm_dot(as_char4(w1.z),as_char4(x0.z)) + arm_dot(as_char4(w1.w),as_char4(x0.w));
      s1_1 += arm_dot(as_char4(w1.x),as_char4(x1.x)) + arm_dot(as_char4(w1.y),as_char4(x1.y)) + arm_dot(as_char4(w1.z),as_char4(x1.z)) + arm_dot(as_char4(w1.w),as_char4(x1.w));
      s1_2 += arm_dot(as_char4(w1.x),as_char4(x2.x)) + arm_dot(as_char4(w1.y),as_char4(x2.y)) + arm_dot(as_char4(w1.z),as_char4(x2.z)) + arm_dot(as_char4(w1.w),as_char4(x2.w));
      s1_3 += arm_dot(as_char4(w1.x),as_char4(x3.x)) + arm_dot(as_char4(w1.y),as_char4(x3.y)) + arm_dot(as_char4(w1.z),as_char4(x3.z)) + arm_dot(as_char4(w1.w),as_char4(x3.w));
      s2_0 += arm_dot(as_char4(w2.x),as_char4(x0.x)) + arm_dot(as_char4(w2.y),as_char4(x0.y)) + arm_dot(as_char4(w2.z),as_char4(x0.z)) + arm_dot(as_char4(w2.w),as_char4(x0.w));
      s2_1 += arm_dot(as_char4(w2.x),as_char4(x1.x)) + arm_dot(as_char4(w2.y),as_char4(x1.y)) + arm_dot(as_char4(w2.z),as_char4(x1.z)) + arm_dot(as_char4(w2.w),as_char4(x1.w));
      s2_2 += arm_dot(as_char4(w2.x),as_char4(x2.x)) + arm_dot(as_char4(w2.y),as_char4(x2.y)) + arm_dot(as_char4(w2.z),as_char4(x2.z)) + arm_dot(as_char4(w2.w),as_char4(x2.w));
      s2_3 += arm_dot(as_char4(w2.x),as_char4(x3.x)) + arm_dot(as_char4(w2.y),as_char4(x3.y)) + arm_dot(as_char4(w2.z),as_char4(x3.z)) + arm_dot(as_char4(w2.w),as_char4(x3.w));
      s3_0 += arm_dot(as_char4(w3.x),as_char4(x0.x)) + arm_dot(as_char4(w3.y),as_char4(x0.y)) + arm_dot(as_char4(w3.z),as_char4(x0.z)) + arm_dot(as_char4(w3.w),as_char4(x0.w));
      s3_1 += arm_dot(as_char4(w3.x),as_char4(x1.x)) + arm_dot(as_char4(w3.y),as_char4(x1.y)) + arm_dot(as_char4(w3.z),as_char4(x1.z)) + arm_dot(as_char4(w3.w),as_char4(x1.w));
      s3_2 += arm_dot(as_char4(w3.x),as_char4(x2.x)) + arm_dot(as_char4(w3.y),as_char4(x2.y)) + arm_dot(as_char4(w3.z),as_char4(x2.z)) + arm_dot(as_char4(w3.w),as_char4(x2.w));
      s3_3 += arm_dot(as_char4(w3.x),as_char4(x3.x)) + arm_dot(as_char4(w3.y),as_char4(x3.y)) + arm_dot(as_char4(w3.z),as_char4(x3.z)) + arm_dot(as_char4(w3.w),as_char4(x3.w));
    }
    const float ws0 = vload_half(kb, d0p);
    const float ws1 = vload_half(kb, d1p);
    const float ws2 = vload_half(kb, d2p);
    const float ws3 = vload_half(kb, d3p);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    const float xs2 = e2p[kb];
    const float xs3 = e3p[kb];
    a0_0 = mad((float)s0_0, ws0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws0*xs1, a0_1);
    a0_2 = mad((float)s0_2, ws0*xs2, a0_2);
    a0_3 = mad((float)s0_3, ws0*xs3, a0_3);
    a1_0 = mad((float)s1_0, ws1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws1*xs1, a1_1);
    a1_2 = mad((float)s1_2, ws1*xs2, a1_2);
    a1_3 = mad((float)s1_3, ws1*xs3, a1_3);
    a2_0 = mad((float)s2_0, ws2*xs0, a2_0);
    a2_1 = mad((float)s2_1, ws2*xs1, a2_1);
    a2_2 = mad((float)s2_2, ws2*xs2, a2_2);
    a2_3 = mad((float)s2_3, ws2*xs3, a2_3);
    a3_0 = mad((float)s3_0, ws3*xs0, a3_0);
    a3_1 = mad((float)s3_1, ws3*xs1, a3_1);
    a3_2 = mad((float)s3_2, ws3*xs2, a3_2);
    a3_3 = mad((float)s3_3, ws3*xs3, a3_3);
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+1<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+1] = a1_0;
  if (r0+1<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+1] = a1_1;
  if (r0+1<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+1] = a1_2;
  if (r0+1<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+1] = a1_3;
  if (r0+2<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+2] = a2_0;
  if (r0+2<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+2] = a2_1;
  if (r0+2<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+2] = a2_2;
  if (r0+2<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+2] = a2_3;
  if (r0+3<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+3] = a3_0;
  if (r0+3<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+3] = a3_1;
  if (r0+3<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+3] = a3_2;
  if (r0+3<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+3] = a3_3;
}
kernel void x_i8_4x2(global const int *W, global const half *wd, global const int *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*4, t0=get_global_id(1)*2; if (r0>=M||t0>=N) return; const int KB=K/32, K4=K/4;
  global const int *w0p = W + (size_t)min(r0+0,M-1)*K4; global const half *d0p = wd + (size_t)min(r0+0,M-1)*KB;
  global const int *w1p = W + (size_t)min(r0+1,M-1)*K4; global const half *d1p = wd + (size_t)min(r0+1,M-1)*KB;
  global const int *w2p = W + (size_t)min(r0+2,M-1)*K4; global const half *d2p = wd + (size_t)min(r0+2,M-1)*KB;
  global const int *w3p = W + (size_t)min(r0+3,M-1)*K4; global const half *d3p = wd + (size_t)min(r0+3,M-1)*KB;
  global const int *x0p = X + (size_t)min(t0+0,N-1)*K4; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const int *x1p = X + (size_t)min(t0+1,N-1)*K4; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a2_0=0.0f; float a2_1=0.0f; float a3_0=0.0f; float a3_1=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s1_0=0; int s1_1=0; int s2_0=0; int s2_1=0; int s3_0=0; int s3_1=0;
    for (int h=0; h<2; h++) { const int o = kb*8 + h*4;
      const int4 w0 = vload4(0, w0p + o);
      const int4 w1 = vload4(0, w1p + o);
      const int4 w2 = vload4(0, w2p + o);
      const int4 w3 = vload4(0, w3p + o);
      const int4 x0 = vload4(0, x0p + o);
      const int4 x1 = vload4(0, x1p + o);
      s0_0 += arm_dot(as_char4(w0.x),as_char4(x0.x)) + arm_dot(as_char4(w0.y),as_char4(x0.y)) + arm_dot(as_char4(w0.z),as_char4(x0.z)) + arm_dot(as_char4(w0.w),as_char4(x0.w));
      s0_1 += arm_dot(as_char4(w0.x),as_char4(x1.x)) + arm_dot(as_char4(w0.y),as_char4(x1.y)) + arm_dot(as_char4(w0.z),as_char4(x1.z)) + arm_dot(as_char4(w0.w),as_char4(x1.w));
      s1_0 += arm_dot(as_char4(w1.x),as_char4(x0.x)) + arm_dot(as_char4(w1.y),as_char4(x0.y)) + arm_dot(as_char4(w1.z),as_char4(x0.z)) + arm_dot(as_char4(w1.w),as_char4(x0.w));
      s1_1 += arm_dot(as_char4(w1.x),as_char4(x1.x)) + arm_dot(as_char4(w1.y),as_char4(x1.y)) + arm_dot(as_char4(w1.z),as_char4(x1.z)) + arm_dot(as_char4(w1.w),as_char4(x1.w));
      s2_0 += arm_dot(as_char4(w2.x),as_char4(x0.x)) + arm_dot(as_char4(w2.y),as_char4(x0.y)) + arm_dot(as_char4(w2.z),as_char4(x0.z)) + arm_dot(as_char4(w2.w),as_char4(x0.w));
      s2_1 += arm_dot(as_char4(w2.x),as_char4(x1.x)) + arm_dot(as_char4(w2.y),as_char4(x1.y)) + arm_dot(as_char4(w2.z),as_char4(x1.z)) + arm_dot(as_char4(w2.w),as_char4(x1.w));
      s3_0 += arm_dot(as_char4(w3.x),as_char4(x0.x)) + arm_dot(as_char4(w3.y),as_char4(x0.y)) + arm_dot(as_char4(w3.z),as_char4(x0.z)) + arm_dot(as_char4(w3.w),as_char4(x0.w));
      s3_1 += arm_dot(as_char4(w3.x),as_char4(x1.x)) + arm_dot(as_char4(w3.y),as_char4(x1.y)) + arm_dot(as_char4(w3.z),as_char4(x1.z)) + arm_dot(as_char4(w3.w),as_char4(x1.w));
    }
    const float ws0 = vload_half(kb, d0p);
    const float ws1 = vload_half(kb, d1p);
    const float ws2 = vload_half(kb, d2p);
    const float ws3 = vload_half(kb, d3p);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    a0_0 = mad((float)s0_0, ws0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws0*xs1, a0_1);
    a1_0 = mad((float)s1_0, ws1*xs0, a1_0);
    a1_1 = mad((float)s1_1, ws1*xs1, a1_1);
    a2_0 = mad((float)s2_0, ws2*xs0, a2_0);
    a2_1 = mad((float)s2_1, ws2*xs1, a2_1);
    a3_0 = mad((float)s3_0, ws3*xs0, a3_0);
    a3_1 = mad((float)s3_1, ws3*xs1, a3_1);
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+1<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+1] = a1_0;
  if (r0+1<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+1] = a1_1;
  if (r0+2<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+2] = a2_0;
  if (r0+2<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+2] = a2_1;
  if (r0+3<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+3] = a3_0;
  if (r0+3<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+3] = a3_1;
}
kernel void x_i8_1x16(global const int *W, global const half *wd, global const int *X, global const float *xd, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*1, t0=get_global_id(1)*16; if (r0>=M||t0>=N) return; const int KB=K/32, K4=K/4;
  global const int *w0p = W + (size_t)min(r0+0,M-1)*K4; global const half *d0p = wd + (size_t)min(r0+0,M-1)*KB;
  global const int *x0p = X + (size_t)min(t0+0,N-1)*K4; global const float *e0p = xd + (size_t)min(t0+0,N-1)*KB;
  global const int *x1p = X + (size_t)min(t0+1,N-1)*K4; global const float *e1p = xd + (size_t)min(t0+1,N-1)*KB;
  global const int *x2p = X + (size_t)min(t0+2,N-1)*K4; global const float *e2p = xd + (size_t)min(t0+2,N-1)*KB;
  global const int *x3p = X + (size_t)min(t0+3,N-1)*K4; global const float *e3p = xd + (size_t)min(t0+3,N-1)*KB;
  global const int *x4p = X + (size_t)min(t0+4,N-1)*K4; global const float *e4p = xd + (size_t)min(t0+4,N-1)*KB;
  global const int *x5p = X + (size_t)min(t0+5,N-1)*K4; global const float *e5p = xd + (size_t)min(t0+5,N-1)*KB;
  global const int *x6p = X + (size_t)min(t0+6,N-1)*K4; global const float *e6p = xd + (size_t)min(t0+6,N-1)*KB;
  global const int *x7p = X + (size_t)min(t0+7,N-1)*K4; global const float *e7p = xd + (size_t)min(t0+7,N-1)*KB;
  global const int *x8p = X + (size_t)min(t0+8,N-1)*K4; global const float *e8p = xd + (size_t)min(t0+8,N-1)*KB;
  global const int *x9p = X + (size_t)min(t0+9,N-1)*K4; global const float *e9p = xd + (size_t)min(t0+9,N-1)*KB;
  global const int *x10p = X + (size_t)min(t0+10,N-1)*K4; global const float *e10p = xd + (size_t)min(t0+10,N-1)*KB;
  global const int *x11p = X + (size_t)min(t0+11,N-1)*K4; global const float *e11p = xd + (size_t)min(t0+11,N-1)*KB;
  global const int *x12p = X + (size_t)min(t0+12,N-1)*K4; global const float *e12p = xd + (size_t)min(t0+12,N-1)*KB;
  global const int *x13p = X + (size_t)min(t0+13,N-1)*K4; global const float *e13p = xd + (size_t)min(t0+13,N-1)*KB;
  global const int *x14p = X + (size_t)min(t0+14,N-1)*K4; global const float *e14p = xd + (size_t)min(t0+14,N-1)*KB;
  global const int *x15p = X + (size_t)min(t0+15,N-1)*K4; global const float *e15p = xd + (size_t)min(t0+15,N-1)*KB;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a0_4=0.0f; float a0_5=0.0f; float a0_6=0.0f; float a0_7=0.0f; float a0_8=0.0f; float a0_9=0.0f; float a0_10=0.0f; float a0_11=0.0f; float a0_12=0.0f; float a0_13=0.0f; float a0_14=0.0f; float a0_15=0.0f;
  for (int kb=0; kb<KB; kb++) {
    int s0_0=0; int s0_1=0; int s0_2=0; int s0_3=0; int s0_4=0; int s0_5=0; int s0_6=0; int s0_7=0; int s0_8=0; int s0_9=0; int s0_10=0; int s0_11=0; int s0_12=0; int s0_13=0; int s0_14=0; int s0_15=0;
    for (int h=0; h<2; h++) { const int o = kb*8 + h*4;
      const int4 w0 = vload4(0, w0p + o);
      const int4 x0 = vload4(0, x0p + o);
      const int4 x1 = vload4(0, x1p + o);
      const int4 x2 = vload4(0, x2p + o);
      const int4 x3 = vload4(0, x3p + o);
      const int4 x4 = vload4(0, x4p + o);
      const int4 x5 = vload4(0, x5p + o);
      const int4 x6 = vload4(0, x6p + o);
      const int4 x7 = vload4(0, x7p + o);
      const int4 x8 = vload4(0, x8p + o);
      const int4 x9 = vload4(0, x9p + o);
      const int4 x10 = vload4(0, x10p + o);
      const int4 x11 = vload4(0, x11p + o);
      const int4 x12 = vload4(0, x12p + o);
      const int4 x13 = vload4(0, x13p + o);
      const int4 x14 = vload4(0, x14p + o);
      const int4 x15 = vload4(0, x15p + o);
      s0_0 += arm_dot(as_char4(w0.x),as_char4(x0.x)) + arm_dot(as_char4(w0.y),as_char4(x0.y)) + arm_dot(as_char4(w0.z),as_char4(x0.z)) + arm_dot(as_char4(w0.w),as_char4(x0.w));
      s0_1 += arm_dot(as_char4(w0.x),as_char4(x1.x)) + arm_dot(as_char4(w0.y),as_char4(x1.y)) + arm_dot(as_char4(w0.z),as_char4(x1.z)) + arm_dot(as_char4(w0.w),as_char4(x1.w));
      s0_2 += arm_dot(as_char4(w0.x),as_char4(x2.x)) + arm_dot(as_char4(w0.y),as_char4(x2.y)) + arm_dot(as_char4(w0.z),as_char4(x2.z)) + arm_dot(as_char4(w0.w),as_char4(x2.w));
      s0_3 += arm_dot(as_char4(w0.x),as_char4(x3.x)) + arm_dot(as_char4(w0.y),as_char4(x3.y)) + arm_dot(as_char4(w0.z),as_char4(x3.z)) + arm_dot(as_char4(w0.w),as_char4(x3.w));
      s0_4 += arm_dot(as_char4(w0.x),as_char4(x4.x)) + arm_dot(as_char4(w0.y),as_char4(x4.y)) + arm_dot(as_char4(w0.z),as_char4(x4.z)) + arm_dot(as_char4(w0.w),as_char4(x4.w));
      s0_5 += arm_dot(as_char4(w0.x),as_char4(x5.x)) + arm_dot(as_char4(w0.y),as_char4(x5.y)) + arm_dot(as_char4(w0.z),as_char4(x5.z)) + arm_dot(as_char4(w0.w),as_char4(x5.w));
      s0_6 += arm_dot(as_char4(w0.x),as_char4(x6.x)) + arm_dot(as_char4(w0.y),as_char4(x6.y)) + arm_dot(as_char4(w0.z),as_char4(x6.z)) + arm_dot(as_char4(w0.w),as_char4(x6.w));
      s0_7 += arm_dot(as_char4(w0.x),as_char4(x7.x)) + arm_dot(as_char4(w0.y),as_char4(x7.y)) + arm_dot(as_char4(w0.z),as_char4(x7.z)) + arm_dot(as_char4(w0.w),as_char4(x7.w));
      s0_8 += arm_dot(as_char4(w0.x),as_char4(x8.x)) + arm_dot(as_char4(w0.y),as_char4(x8.y)) + arm_dot(as_char4(w0.z),as_char4(x8.z)) + arm_dot(as_char4(w0.w),as_char4(x8.w));
      s0_9 += arm_dot(as_char4(w0.x),as_char4(x9.x)) + arm_dot(as_char4(w0.y),as_char4(x9.y)) + arm_dot(as_char4(w0.z),as_char4(x9.z)) + arm_dot(as_char4(w0.w),as_char4(x9.w));
      s0_10 += arm_dot(as_char4(w0.x),as_char4(x10.x)) + arm_dot(as_char4(w0.y),as_char4(x10.y)) + arm_dot(as_char4(w0.z),as_char4(x10.z)) + arm_dot(as_char4(w0.w),as_char4(x10.w));
      s0_11 += arm_dot(as_char4(w0.x),as_char4(x11.x)) + arm_dot(as_char4(w0.y),as_char4(x11.y)) + arm_dot(as_char4(w0.z),as_char4(x11.z)) + arm_dot(as_char4(w0.w),as_char4(x11.w));
      s0_12 += arm_dot(as_char4(w0.x),as_char4(x12.x)) + arm_dot(as_char4(w0.y),as_char4(x12.y)) + arm_dot(as_char4(w0.z),as_char4(x12.z)) + arm_dot(as_char4(w0.w),as_char4(x12.w));
      s0_13 += arm_dot(as_char4(w0.x),as_char4(x13.x)) + arm_dot(as_char4(w0.y),as_char4(x13.y)) + arm_dot(as_char4(w0.z),as_char4(x13.z)) + arm_dot(as_char4(w0.w),as_char4(x13.w));
      s0_14 += arm_dot(as_char4(w0.x),as_char4(x14.x)) + arm_dot(as_char4(w0.y),as_char4(x14.y)) + arm_dot(as_char4(w0.z),as_char4(x14.z)) + arm_dot(as_char4(w0.w),as_char4(x14.w));
      s0_15 += arm_dot(as_char4(w0.x),as_char4(x15.x)) + arm_dot(as_char4(w0.y),as_char4(x15.y)) + arm_dot(as_char4(w0.z),as_char4(x15.z)) + arm_dot(as_char4(w0.w),as_char4(x15.w));
    }
    const float ws0 = vload_half(kb, d0p);
    const float xs0 = e0p[kb];
    const float xs1 = e1p[kb];
    const float xs2 = e2p[kb];
    const float xs3 = e3p[kb];
    const float xs4 = e4p[kb];
    const float xs5 = e5p[kb];
    const float xs6 = e6p[kb];
    const float xs7 = e7p[kb];
    const float xs8 = e8p[kb];
    const float xs9 = e9p[kb];
    const float xs10 = e10p[kb];
    const float xs11 = e11p[kb];
    const float xs12 = e12p[kb];
    const float xs13 = e13p[kb];
    const float xs14 = e14p[kb];
    const float xs15 = e15p[kb];
    a0_0 = mad((float)s0_0, ws0*xs0, a0_0);
    a0_1 = mad((float)s0_1, ws0*xs1, a0_1);
    a0_2 = mad((float)s0_2, ws0*xs2, a0_2);
    a0_3 = mad((float)s0_3, ws0*xs3, a0_3);
    a0_4 = mad((float)s0_4, ws0*xs4, a0_4);
    a0_5 = mad((float)s0_5, ws0*xs5, a0_5);
    a0_6 = mad((float)s0_6, ws0*xs6, a0_6);
    a0_7 = mad((float)s0_7, ws0*xs7, a0_7);
    a0_8 = mad((float)s0_8, ws0*xs8, a0_8);
    a0_9 = mad((float)s0_9, ws0*xs9, a0_9);
    a0_10 = mad((float)s0_10, ws0*xs10, a0_10);
    a0_11 = mad((float)s0_11, ws0*xs11, a0_11);
    a0_12 = mad((float)s0_12, ws0*xs12, a0_12);
    a0_13 = mad((float)s0_13, ws0*xs13, a0_13);
    a0_14 = mad((float)s0_14, ws0*xs14, a0_14);
    a0_15 = mad((float)s0_15, ws0*xs15, a0_15);
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+0<M && t0+4<N) dst[(size_t)(t0+4)*M + r0+0] = a0_4;
  if (r0+0<M && t0+5<N) dst[(size_t)(t0+5)*M + r0+0] = a0_5;
  if (r0+0<M && t0+6<N) dst[(size_t)(t0+6)*M + r0+0] = a0_6;
  if (r0+0<M && t0+7<N) dst[(size_t)(t0+7)*M + r0+0] = a0_7;
  if (r0+0<M && t0+8<N) dst[(size_t)(t0+8)*M + r0+0] = a0_8;
  if (r0+0<M && t0+9<N) dst[(size_t)(t0+9)*M + r0+0] = a0_9;
  if (r0+0<M && t0+10<N) dst[(size_t)(t0+10)*M + r0+0] = a0_10;
  if (r0+0<M && t0+11<N) dst[(size_t)(t0+11)*M + r0+0] = a0_11;
  if (r0+0<M && t0+12<N) dst[(size_t)(t0+12)*M + r0+0] = a0_12;
  if (r0+0<M && t0+13<N) dst[(size_t)(t0+13)*M + r0+0] = a0_13;
  if (r0+0<M && t0+14<N) dst[(size_t)(t0+14)*M + r0+0] = a0_14;
  if (r0+0<M && t0+15<N) dst[(size_t)(t0+15)*M + r0+0] = a0_15;
}
kernel void x_f16_1x8(global const half *Wh, global const half *X, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*1, t0=get_global_id(1)*8; if (r0>=M||t0>=N) return;
  global const half *w0p = Wh + (size_t)min(r0+0,M-1)*K;
  global const half *x0p = X + (size_t)min(t0+0,N-1)*K;
  global const half *x1p = X + (size_t)min(t0+1,N-1)*K;
  global const half *x2p = X + (size_t)min(t0+2,N-1)*K;
  global const half *x3p = X + (size_t)min(t0+3,N-1)*K;
  global const half *x4p = X + (size_t)min(t0+4,N-1)*K;
  global const half *x5p = X + (size_t)min(t0+5,N-1)*K;
  global const half *x6p = X + (size_t)min(t0+6,N-1)*K;
  global const half *x7p = X + (size_t)min(t0+7,N-1)*K;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a0_4=0.0f; float a0_5=0.0f; float a0_6=0.0f; float a0_7=0.0f;
  for (int k=0; k<K; k+=32) {
    half8 m0_0=0; half8 m0_1=0; half8 m0_2=0; half8 m0_3=0; half8 m0_4=0; half8 m0_5=0; half8 m0_6=0; half8 m0_7=0;
    for (int h=0; h<4; h++) { const int o = k + h*8;
      const half8 w0 = vload8(0, w0p + o);
      const half8 x0 = vload8(0, x0p + o);
      const half8 x1 = vload8(0, x1p + o);
      const half8 x2 = vload8(0, x2p + o);
      const half8 x3 = vload8(0, x3p + o);
      const half8 x4 = vload8(0, x4p + o);
      const half8 x5 = vload8(0, x5p + o);
      const half8 x6 = vload8(0, x6p + o);
      const half8 x7 = vload8(0, x7p + o);
      m0_0 = mad(w0, x0, m0_0);
      m0_1 = mad(w0, x1, m0_1);
      m0_2 = mad(w0, x2, m0_2);
      m0_3 = mad(w0, x3, m0_3);
      m0_4 = mad(w0, x4, m0_4);
      m0_5 = mad(w0, x5, m0_5);
      m0_6 = mad(w0, x6, m0_6);
      m0_7 = mad(w0, x7, m0_7);
    }
    { half4 b = m0_0.lo + m0_0.hi; half2 c = b.lo + b.hi; a0_0 += (float)(c.x + c.y); }
    { half4 b = m0_1.lo + m0_1.hi; half2 c = b.lo + b.hi; a0_1 += (float)(c.x + c.y); }
    { half4 b = m0_2.lo + m0_2.hi; half2 c = b.lo + b.hi; a0_2 += (float)(c.x + c.y); }
    { half4 b = m0_3.lo + m0_3.hi; half2 c = b.lo + b.hi; a0_3 += (float)(c.x + c.y); }
    { half4 b = m0_4.lo + m0_4.hi; half2 c = b.lo + b.hi; a0_4 += (float)(c.x + c.y); }
    { half4 b = m0_5.lo + m0_5.hi; half2 c = b.lo + b.hi; a0_5 += (float)(c.x + c.y); }
    { half4 b = m0_6.lo + m0_6.hi; half2 c = b.lo + b.hi; a0_6 += (float)(c.x + c.y); }
    { half4 b = m0_7.lo + m0_7.hi; half2 c = b.lo + b.hi; a0_7 += (float)(c.x + c.y); }
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+0<M && t0+4<N) dst[(size_t)(t0+4)*M + r0+0] = a0_4;
  if (r0+0<M && t0+5<N) dst[(size_t)(t0+5)*M + r0+0] = a0_5;
  if (r0+0<M && t0+6<N) dst[(size_t)(t0+6)*M + r0+0] = a0_6;
  if (r0+0<M && t0+7<N) dst[(size_t)(t0+7)*M + r0+0] = a0_7;
}
kernel void x_f16_2x4(global const half *Wh, global const half *X, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*2, t0=get_global_id(1)*4; if (r0>=M||t0>=N) return;
  global const half *w0p = Wh + (size_t)min(r0+0,M-1)*K;
  global const half *w1p = Wh + (size_t)min(r0+1,M-1)*K;
  global const half *x0p = X + (size_t)min(t0+0,N-1)*K;
  global const half *x1p = X + (size_t)min(t0+1,N-1)*K;
  global const half *x2p = X + (size_t)min(t0+2,N-1)*K;
  global const half *x3p = X + (size_t)min(t0+3,N-1)*K;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f;
  for (int k=0; k<K; k+=32) {
    half8 m0_0=0; half8 m0_1=0; half8 m0_2=0; half8 m0_3=0; half8 m1_0=0; half8 m1_1=0; half8 m1_2=0; half8 m1_3=0;
    for (int h=0; h<4; h++) { const int o = k + h*8;
      const half8 w0 = vload8(0, w0p + o);
      const half8 w1 = vload8(0, w1p + o);
      const half8 x0 = vload8(0, x0p + o);
      const half8 x1 = vload8(0, x1p + o);
      const half8 x2 = vload8(0, x2p + o);
      const half8 x3 = vload8(0, x3p + o);
      m0_0 = mad(w0, x0, m0_0);
      m0_1 = mad(w0, x1, m0_1);
      m0_2 = mad(w0, x2, m0_2);
      m0_3 = mad(w0, x3, m0_3);
      m1_0 = mad(w1, x0, m1_0);
      m1_1 = mad(w1, x1, m1_1);
      m1_2 = mad(w1, x2, m1_2);
      m1_3 = mad(w1, x3, m1_3);
    }
    { half4 b = m0_0.lo + m0_0.hi; half2 c = b.lo + b.hi; a0_0 += (float)(c.x + c.y); }
    { half4 b = m0_1.lo + m0_1.hi; half2 c = b.lo + b.hi; a0_1 += (float)(c.x + c.y); }
    { half4 b = m0_2.lo + m0_2.hi; half2 c = b.lo + b.hi; a0_2 += (float)(c.x + c.y); }
    { half4 b = m0_3.lo + m0_3.hi; half2 c = b.lo + b.hi; a0_3 += (float)(c.x + c.y); }
    { half4 b = m1_0.lo + m1_0.hi; half2 c = b.lo + b.hi; a1_0 += (float)(c.x + c.y); }
    { half4 b = m1_1.lo + m1_1.hi; half2 c = b.lo + b.hi; a1_1 += (float)(c.x + c.y); }
    { half4 b = m1_2.lo + m1_2.hi; half2 c = b.lo + b.hi; a1_2 += (float)(c.x + c.y); }
    { half4 b = m1_3.lo + m1_3.hi; half2 c = b.lo + b.hi; a1_3 += (float)(c.x + c.y); }
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+1<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+1] = a1_0;
  if (r0+1<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+1] = a1_1;
  if (r0+1<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+1] = a1_2;
  if (r0+1<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+1] = a1_3;
}
kernel void x_f16_2x8(global const half *Wh, global const half *X, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*2, t0=get_global_id(1)*8; if (r0>=M||t0>=N) return;
  global const half *w0p = Wh + (size_t)min(r0+0,M-1)*K;
  global const half *w1p = Wh + (size_t)min(r0+1,M-1)*K;
  global const half *x0p = X + (size_t)min(t0+0,N-1)*K;
  global const half *x1p = X + (size_t)min(t0+1,N-1)*K;
  global const half *x2p = X + (size_t)min(t0+2,N-1)*K;
  global const half *x3p = X + (size_t)min(t0+3,N-1)*K;
  global const half *x4p = X + (size_t)min(t0+4,N-1)*K;
  global const half *x5p = X + (size_t)min(t0+5,N-1)*K;
  global const half *x6p = X + (size_t)min(t0+6,N-1)*K;
  global const half *x7p = X + (size_t)min(t0+7,N-1)*K;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a0_4=0.0f; float a0_5=0.0f; float a0_6=0.0f; float a0_7=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f; float a1_4=0.0f; float a1_5=0.0f; float a1_6=0.0f; float a1_7=0.0f;
  for (int k=0; k<K; k+=32) {
    half8 m0_0=0; half8 m0_1=0; half8 m0_2=0; half8 m0_3=0; half8 m0_4=0; half8 m0_5=0; half8 m0_6=0; half8 m0_7=0; half8 m1_0=0; half8 m1_1=0; half8 m1_2=0; half8 m1_3=0; half8 m1_4=0; half8 m1_5=0; half8 m1_6=0; half8 m1_7=0;
    for (int h=0; h<4; h++) { const int o = k + h*8;
      const half8 w0 = vload8(0, w0p + o);
      const half8 w1 = vload8(0, w1p + o);
      const half8 x0 = vload8(0, x0p + o);
      const half8 x1 = vload8(0, x1p + o);
      const half8 x2 = vload8(0, x2p + o);
      const half8 x3 = vload8(0, x3p + o);
      const half8 x4 = vload8(0, x4p + o);
      const half8 x5 = vload8(0, x5p + o);
      const half8 x6 = vload8(0, x6p + o);
      const half8 x7 = vload8(0, x7p + o);
      m0_0 = mad(w0, x0, m0_0);
      m0_1 = mad(w0, x1, m0_1);
      m0_2 = mad(w0, x2, m0_2);
      m0_3 = mad(w0, x3, m0_3);
      m0_4 = mad(w0, x4, m0_4);
      m0_5 = mad(w0, x5, m0_5);
      m0_6 = mad(w0, x6, m0_6);
      m0_7 = mad(w0, x7, m0_7);
      m1_0 = mad(w1, x0, m1_0);
      m1_1 = mad(w1, x1, m1_1);
      m1_2 = mad(w1, x2, m1_2);
      m1_3 = mad(w1, x3, m1_3);
      m1_4 = mad(w1, x4, m1_4);
      m1_5 = mad(w1, x5, m1_5);
      m1_6 = mad(w1, x6, m1_6);
      m1_7 = mad(w1, x7, m1_7);
    }
    { half4 b = m0_0.lo + m0_0.hi; half2 c = b.lo + b.hi; a0_0 += (float)(c.x + c.y); }
    { half4 b = m0_1.lo + m0_1.hi; half2 c = b.lo + b.hi; a0_1 += (float)(c.x + c.y); }
    { half4 b = m0_2.lo + m0_2.hi; half2 c = b.lo + b.hi; a0_2 += (float)(c.x + c.y); }
    { half4 b = m0_3.lo + m0_3.hi; half2 c = b.lo + b.hi; a0_3 += (float)(c.x + c.y); }
    { half4 b = m0_4.lo + m0_4.hi; half2 c = b.lo + b.hi; a0_4 += (float)(c.x + c.y); }
    { half4 b = m0_5.lo + m0_5.hi; half2 c = b.lo + b.hi; a0_5 += (float)(c.x + c.y); }
    { half4 b = m0_6.lo + m0_6.hi; half2 c = b.lo + b.hi; a0_6 += (float)(c.x + c.y); }
    { half4 b = m0_7.lo + m0_7.hi; half2 c = b.lo + b.hi; a0_7 += (float)(c.x + c.y); }
    { half4 b = m1_0.lo + m1_0.hi; half2 c = b.lo + b.hi; a1_0 += (float)(c.x + c.y); }
    { half4 b = m1_1.lo + m1_1.hi; half2 c = b.lo + b.hi; a1_1 += (float)(c.x + c.y); }
    { half4 b = m1_2.lo + m1_2.hi; half2 c = b.lo + b.hi; a1_2 += (float)(c.x + c.y); }
    { half4 b = m1_3.lo + m1_3.hi; half2 c = b.lo + b.hi; a1_3 += (float)(c.x + c.y); }
    { half4 b = m1_4.lo + m1_4.hi; half2 c = b.lo + b.hi; a1_4 += (float)(c.x + c.y); }
    { half4 b = m1_5.lo + m1_5.hi; half2 c = b.lo + b.hi; a1_5 += (float)(c.x + c.y); }
    { half4 b = m1_6.lo + m1_6.hi; half2 c = b.lo + b.hi; a1_6 += (float)(c.x + c.y); }
    { half4 b = m1_7.lo + m1_7.hi; half2 c = b.lo + b.hi; a1_7 += (float)(c.x + c.y); }
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+0<M && t0+4<N) dst[(size_t)(t0+4)*M + r0+0] = a0_4;
  if (r0+0<M && t0+5<N) dst[(size_t)(t0+5)*M + r0+0] = a0_5;
  if (r0+0<M && t0+6<N) dst[(size_t)(t0+6)*M + r0+0] = a0_6;
  if (r0+0<M && t0+7<N) dst[(size_t)(t0+7)*M + r0+0] = a0_7;
  if (r0+1<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+1] = a1_0;
  if (r0+1<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+1] = a1_1;
  if (r0+1<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+1] = a1_2;
  if (r0+1<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+1] = a1_3;
  if (r0+1<M && t0+4<N) dst[(size_t)(t0+4)*M + r0+1] = a1_4;
  if (r0+1<M && t0+5<N) dst[(size_t)(t0+5)*M + r0+1] = a1_5;
  if (r0+1<M && t0+6<N) dst[(size_t)(t0+6)*M + r0+1] = a1_6;
  if (r0+1<M && t0+7<N) dst[(size_t)(t0+7)*M + r0+1] = a1_7;
}
kernel void x_f16_4x4(global const half *Wh, global const half *X, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*4, t0=get_global_id(1)*4; if (r0>=M||t0>=N) return;
  global const half *w0p = Wh + (size_t)min(r0+0,M-1)*K;
  global const half *w1p = Wh + (size_t)min(r0+1,M-1)*K;
  global const half *w2p = Wh + (size_t)min(r0+2,M-1)*K;
  global const half *w3p = Wh + (size_t)min(r0+3,M-1)*K;
  global const half *x0p = X + (size_t)min(t0+0,N-1)*K;
  global const half *x1p = X + (size_t)min(t0+1,N-1)*K;
  global const half *x2p = X + (size_t)min(t0+2,N-1)*K;
  global const half *x3p = X + (size_t)min(t0+3,N-1)*K;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a1_2=0.0f; float a1_3=0.0f; float a2_0=0.0f; float a2_1=0.0f; float a2_2=0.0f; float a2_3=0.0f; float a3_0=0.0f; float a3_1=0.0f; float a3_2=0.0f; float a3_3=0.0f;
  for (int k=0; k<K; k+=32) {
    half8 m0_0=0; half8 m0_1=0; half8 m0_2=0; half8 m0_3=0; half8 m1_0=0; half8 m1_1=0; half8 m1_2=0; half8 m1_3=0; half8 m2_0=0; half8 m2_1=0; half8 m2_2=0; half8 m2_3=0; half8 m3_0=0; half8 m3_1=0; half8 m3_2=0; half8 m3_3=0;
    for (int h=0; h<4; h++) { const int o = k + h*8;
      const half8 w0 = vload8(0, w0p + o);
      const half8 w1 = vload8(0, w1p + o);
      const half8 w2 = vload8(0, w2p + o);
      const half8 w3 = vload8(0, w3p + o);
      const half8 x0 = vload8(0, x0p + o);
      const half8 x1 = vload8(0, x1p + o);
      const half8 x2 = vload8(0, x2p + o);
      const half8 x3 = vload8(0, x3p + o);
      m0_0 = mad(w0, x0, m0_0);
      m0_1 = mad(w0, x1, m0_1);
      m0_2 = mad(w0, x2, m0_2);
      m0_3 = mad(w0, x3, m0_3);
      m1_0 = mad(w1, x0, m1_0);
      m1_1 = mad(w1, x1, m1_1);
      m1_2 = mad(w1, x2, m1_2);
      m1_3 = mad(w1, x3, m1_3);
      m2_0 = mad(w2, x0, m2_0);
      m2_1 = mad(w2, x1, m2_1);
      m2_2 = mad(w2, x2, m2_2);
      m2_3 = mad(w2, x3, m2_3);
      m3_0 = mad(w3, x0, m3_0);
      m3_1 = mad(w3, x1, m3_1);
      m3_2 = mad(w3, x2, m3_2);
      m3_3 = mad(w3, x3, m3_3);
    }
    { half4 b = m0_0.lo + m0_0.hi; half2 c = b.lo + b.hi; a0_0 += (float)(c.x + c.y); }
    { half4 b = m0_1.lo + m0_1.hi; half2 c = b.lo + b.hi; a0_1 += (float)(c.x + c.y); }
    { half4 b = m0_2.lo + m0_2.hi; half2 c = b.lo + b.hi; a0_2 += (float)(c.x + c.y); }
    { half4 b = m0_3.lo + m0_3.hi; half2 c = b.lo + b.hi; a0_3 += (float)(c.x + c.y); }
    { half4 b = m1_0.lo + m1_0.hi; half2 c = b.lo + b.hi; a1_0 += (float)(c.x + c.y); }
    { half4 b = m1_1.lo + m1_1.hi; half2 c = b.lo + b.hi; a1_1 += (float)(c.x + c.y); }
    { half4 b = m1_2.lo + m1_2.hi; half2 c = b.lo + b.hi; a1_2 += (float)(c.x + c.y); }
    { half4 b = m1_3.lo + m1_3.hi; half2 c = b.lo + b.hi; a1_3 += (float)(c.x + c.y); }
    { half4 b = m2_0.lo + m2_0.hi; half2 c = b.lo + b.hi; a2_0 += (float)(c.x + c.y); }
    { half4 b = m2_1.lo + m2_1.hi; half2 c = b.lo + b.hi; a2_1 += (float)(c.x + c.y); }
    { half4 b = m2_2.lo + m2_2.hi; half2 c = b.lo + b.hi; a2_2 += (float)(c.x + c.y); }
    { half4 b = m2_3.lo + m2_3.hi; half2 c = b.lo + b.hi; a2_3 += (float)(c.x + c.y); }
    { half4 b = m3_0.lo + m3_0.hi; half2 c = b.lo + b.hi; a3_0 += (float)(c.x + c.y); }
    { half4 b = m3_1.lo + m3_1.hi; half2 c = b.lo + b.hi; a3_1 += (float)(c.x + c.y); }
    { half4 b = m3_2.lo + m3_2.hi; half2 c = b.lo + b.hi; a3_2 += (float)(c.x + c.y); }
    { half4 b = m3_3.lo + m3_3.hi; half2 c = b.lo + b.hi; a3_3 += (float)(c.x + c.y); }
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+1<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+1] = a1_0;
  if (r0+1<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+1] = a1_1;
  if (r0+1<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+1] = a1_2;
  if (r0+1<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+1] = a1_3;
  if (r0+2<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+2] = a2_0;
  if (r0+2<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+2] = a2_1;
  if (r0+2<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+2] = a2_2;
  if (r0+2<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+2] = a2_3;
  if (r0+3<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+3] = a3_0;
  if (r0+3<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+3] = a3_1;
  if (r0+3<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+3] = a3_2;
  if (r0+3<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+3] = a3_3;
}
kernel void x_f16_4x2(global const half *Wh, global const half *X, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*4, t0=get_global_id(1)*2; if (r0>=M||t0>=N) return;
  global const half *w0p = Wh + (size_t)min(r0+0,M-1)*K;
  global const half *w1p = Wh + (size_t)min(r0+1,M-1)*K;
  global const half *w2p = Wh + (size_t)min(r0+2,M-1)*K;
  global const half *w3p = Wh + (size_t)min(r0+3,M-1)*K;
  global const half *x0p = X + (size_t)min(t0+0,N-1)*K;
  global const half *x1p = X + (size_t)min(t0+1,N-1)*K;
  float a0_0=0.0f; float a0_1=0.0f; float a1_0=0.0f; float a1_1=0.0f; float a2_0=0.0f; float a2_1=0.0f; float a3_0=0.0f; float a3_1=0.0f;
  for (int k=0; k<K; k+=32) {
    half8 m0_0=0; half8 m0_1=0; half8 m1_0=0; half8 m1_1=0; half8 m2_0=0; half8 m2_1=0; half8 m3_0=0; half8 m3_1=0;
    for (int h=0; h<4; h++) { const int o = k + h*8;
      const half8 w0 = vload8(0, w0p + o);
      const half8 w1 = vload8(0, w1p + o);
      const half8 w2 = vload8(0, w2p + o);
      const half8 w3 = vload8(0, w3p + o);
      const half8 x0 = vload8(0, x0p + o);
      const half8 x1 = vload8(0, x1p + o);
      m0_0 = mad(w0, x0, m0_0);
      m0_1 = mad(w0, x1, m0_1);
      m1_0 = mad(w1, x0, m1_0);
      m1_1 = mad(w1, x1, m1_1);
      m2_0 = mad(w2, x0, m2_0);
      m2_1 = mad(w2, x1, m2_1);
      m3_0 = mad(w3, x0, m3_0);
      m3_1 = mad(w3, x1, m3_1);
    }
    { half4 b = m0_0.lo + m0_0.hi; half2 c = b.lo + b.hi; a0_0 += (float)(c.x + c.y); }
    { half4 b = m0_1.lo + m0_1.hi; half2 c = b.lo + b.hi; a0_1 += (float)(c.x + c.y); }
    { half4 b = m1_0.lo + m1_0.hi; half2 c = b.lo + b.hi; a1_0 += (float)(c.x + c.y); }
    { half4 b = m1_1.lo + m1_1.hi; half2 c = b.lo + b.hi; a1_1 += (float)(c.x + c.y); }
    { half4 b = m2_0.lo + m2_0.hi; half2 c = b.lo + b.hi; a2_0 += (float)(c.x + c.y); }
    { half4 b = m2_1.lo + m2_1.hi; half2 c = b.lo + b.hi; a2_1 += (float)(c.x + c.y); }
    { half4 b = m3_0.lo + m3_0.hi; half2 c = b.lo + b.hi; a3_0 += (float)(c.x + c.y); }
    { half4 b = m3_1.lo + m3_1.hi; half2 c = b.lo + b.hi; a3_1 += (float)(c.x + c.y); }
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+1<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+1] = a1_0;
  if (r0+1<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+1] = a1_1;
  if (r0+2<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+2] = a2_0;
  if (r0+2<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+2] = a2_1;
  if (r0+3<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+3] = a3_0;
  if (r0+3<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+3] = a3_1;
}
kernel void x_f16_1x16(global const half *Wh, global const half *X, global float *dst, int M, int N, int K) {
  const int r0=get_global_id(0)*1, t0=get_global_id(1)*16; if (r0>=M||t0>=N) return;
  global const half *w0p = Wh + (size_t)min(r0+0,M-1)*K;
  global const half *x0p = X + (size_t)min(t0+0,N-1)*K;
  global const half *x1p = X + (size_t)min(t0+1,N-1)*K;
  global const half *x2p = X + (size_t)min(t0+2,N-1)*K;
  global const half *x3p = X + (size_t)min(t0+3,N-1)*K;
  global const half *x4p = X + (size_t)min(t0+4,N-1)*K;
  global const half *x5p = X + (size_t)min(t0+5,N-1)*K;
  global const half *x6p = X + (size_t)min(t0+6,N-1)*K;
  global const half *x7p = X + (size_t)min(t0+7,N-1)*K;
  global const half *x8p = X + (size_t)min(t0+8,N-1)*K;
  global const half *x9p = X + (size_t)min(t0+9,N-1)*K;
  global const half *x10p = X + (size_t)min(t0+10,N-1)*K;
  global const half *x11p = X + (size_t)min(t0+11,N-1)*K;
  global const half *x12p = X + (size_t)min(t0+12,N-1)*K;
  global const half *x13p = X + (size_t)min(t0+13,N-1)*K;
  global const half *x14p = X + (size_t)min(t0+14,N-1)*K;
  global const half *x15p = X + (size_t)min(t0+15,N-1)*K;
  float a0_0=0.0f; float a0_1=0.0f; float a0_2=0.0f; float a0_3=0.0f; float a0_4=0.0f; float a0_5=0.0f; float a0_6=0.0f; float a0_7=0.0f; float a0_8=0.0f; float a0_9=0.0f; float a0_10=0.0f; float a0_11=0.0f; float a0_12=0.0f; float a0_13=0.0f; float a0_14=0.0f; float a0_15=0.0f;
  for (int k=0; k<K; k+=32) {
    half8 m0_0=0; half8 m0_1=0; half8 m0_2=0; half8 m0_3=0; half8 m0_4=0; half8 m0_5=0; half8 m0_6=0; half8 m0_7=0; half8 m0_8=0; half8 m0_9=0; half8 m0_10=0; half8 m0_11=0; half8 m0_12=0; half8 m0_13=0; half8 m0_14=0; half8 m0_15=0;
    for (int h=0; h<4; h++) { const int o = k + h*8;
      const half8 w0 = vload8(0, w0p + o);
      const half8 x0 = vload8(0, x0p + o);
      const half8 x1 = vload8(0, x1p + o);
      const half8 x2 = vload8(0, x2p + o);
      const half8 x3 = vload8(0, x3p + o);
      const half8 x4 = vload8(0, x4p + o);
      const half8 x5 = vload8(0, x5p + o);
      const half8 x6 = vload8(0, x6p + o);
      const half8 x7 = vload8(0, x7p + o);
      const half8 x8 = vload8(0, x8p + o);
      const half8 x9 = vload8(0, x9p + o);
      const half8 x10 = vload8(0, x10p + o);
      const half8 x11 = vload8(0, x11p + o);
      const half8 x12 = vload8(0, x12p + o);
      const half8 x13 = vload8(0, x13p + o);
      const half8 x14 = vload8(0, x14p + o);
      const half8 x15 = vload8(0, x15p + o);
      m0_0 = mad(w0, x0, m0_0);
      m0_1 = mad(w0, x1, m0_1);
      m0_2 = mad(w0, x2, m0_2);
      m0_3 = mad(w0, x3, m0_3);
      m0_4 = mad(w0, x4, m0_4);
      m0_5 = mad(w0, x5, m0_5);
      m0_6 = mad(w0, x6, m0_6);
      m0_7 = mad(w0, x7, m0_7);
      m0_8 = mad(w0, x8, m0_8);
      m0_9 = mad(w0, x9, m0_9);
      m0_10 = mad(w0, x10, m0_10);
      m0_11 = mad(w0, x11, m0_11);
      m0_12 = mad(w0, x12, m0_12);
      m0_13 = mad(w0, x13, m0_13);
      m0_14 = mad(w0, x14, m0_14);
      m0_15 = mad(w0, x15, m0_15);
    }
    { half4 b = m0_0.lo + m0_0.hi; half2 c = b.lo + b.hi; a0_0 += (float)(c.x + c.y); }
    { half4 b = m0_1.lo + m0_1.hi; half2 c = b.lo + b.hi; a0_1 += (float)(c.x + c.y); }
    { half4 b = m0_2.lo + m0_2.hi; half2 c = b.lo + b.hi; a0_2 += (float)(c.x + c.y); }
    { half4 b = m0_3.lo + m0_3.hi; half2 c = b.lo + b.hi; a0_3 += (float)(c.x + c.y); }
    { half4 b = m0_4.lo + m0_4.hi; half2 c = b.lo + b.hi; a0_4 += (float)(c.x + c.y); }
    { half4 b = m0_5.lo + m0_5.hi; half2 c = b.lo + b.hi; a0_5 += (float)(c.x + c.y); }
    { half4 b = m0_6.lo + m0_6.hi; half2 c = b.lo + b.hi; a0_6 += (float)(c.x + c.y); }
    { half4 b = m0_7.lo + m0_7.hi; half2 c = b.lo + b.hi; a0_7 += (float)(c.x + c.y); }
    { half4 b = m0_8.lo + m0_8.hi; half2 c = b.lo + b.hi; a0_8 += (float)(c.x + c.y); }
    { half4 b = m0_9.lo + m0_9.hi; half2 c = b.lo + b.hi; a0_9 += (float)(c.x + c.y); }
    { half4 b = m0_10.lo + m0_10.hi; half2 c = b.lo + b.hi; a0_10 += (float)(c.x + c.y); }
    { half4 b = m0_11.lo + m0_11.hi; half2 c = b.lo + b.hi; a0_11 += (float)(c.x + c.y); }
    { half4 b = m0_12.lo + m0_12.hi; half2 c = b.lo + b.hi; a0_12 += (float)(c.x + c.y); }
    { half4 b = m0_13.lo + m0_13.hi; half2 c = b.lo + b.hi; a0_13 += (float)(c.x + c.y); }
    { half4 b = m0_14.lo + m0_14.hi; half2 c = b.lo + b.hi; a0_14 += (float)(c.x + c.y); }
    { half4 b = m0_15.lo + m0_15.hi; half2 c = b.lo + b.hi; a0_15 += (float)(c.x + c.y); }
  }
  if (r0+0<M && t0+0<N) dst[(size_t)(t0+0)*M + r0+0] = a0_0;
  if (r0+0<M && t0+1<N) dst[(size_t)(t0+1)*M + r0+0] = a0_1;
  if (r0+0<M && t0+2<N) dst[(size_t)(t0+2)*M + r0+0] = a0_2;
  if (r0+0<M && t0+3<N) dst[(size_t)(t0+3)*M + r0+0] = a0_3;
  if (r0+0<M && t0+4<N) dst[(size_t)(t0+4)*M + r0+0] = a0_4;
  if (r0+0<M && t0+5<N) dst[(size_t)(t0+5)*M + r0+0] = a0_5;
  if (r0+0<M && t0+6<N) dst[(size_t)(t0+6)*M + r0+0] = a0_6;
  if (r0+0<M && t0+7<N) dst[(size_t)(t0+7)*M + r0+0] = a0_7;
  if (r0+0<M && t0+8<N) dst[(size_t)(t0+8)*M + r0+0] = a0_8;
  if (r0+0<M && t0+9<N) dst[(size_t)(t0+9)*M + r0+0] = a0_9;
  if (r0+0<M && t0+10<N) dst[(size_t)(t0+10)*M + r0+0] = a0_10;
  if (r0+0<M && t0+11<N) dst[(size_t)(t0+11)*M + r0+0] = a0_11;
  if (r0+0<M && t0+12<N) dst[(size_t)(t0+12)*M + r0+0] = a0_12;
  if (r0+0<M && t0+13<N) dst[(size_t)(t0+13)*M + r0+0] = a0_13;
  if (r0+0<M && t0+14<N) dst[(size_t)(t0+14)*M + r0+0] = a0_14;
  if (r0+0<M && t0+15<N) dst[(size_t)(t0+15)*M + r0+0] = a0_15;
}
