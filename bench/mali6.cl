#pragma OPENCL EXTENSION cl_khr_fp16 : enable
kernel void a_f_4x4(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*4, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const float *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const float *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s2_2=0.0f; float s2_3=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s3_2=0.0f; float s3_3=0.0f;
  for (int k=0; k<K; k+=4) {
    const float4 a0 = vload_half4(0, p0+k);
    const float4 a1 = vload_half4(0, p1+k);
    const float4 a2 = vload_half4(0, p2+k);
    const float4 a3 = vload_half4(0, p3+k);
    const float4 b0 = vload4(0, q0+k);
    const float4 b1 = vload4(0, q1+k);
    const float4 b2 = vload4(0, q2+k);
    const float4 b3 = vload4(0, q3+k);
    s0_0 += dot(a0, b0); s0_1 += dot(a0, b1); s0_2 += dot(a0, b2); s0_3 += dot(a0, b3);
    s1_0 += dot(a1, b0); s1_1 += dot(a1, b1); s1_2 += dot(a1, b2); s1_3 += dot(a1, b3);
    s2_0 += dot(a2, b0); s2_1 += dot(a2, b1); s2_2 += dot(a2, b2); s2_3 += dot(a2, b3);
    s3_0 += dot(a3, b0); s3_1 += dot(a3, b1); s3_2 += dot(a3, b2); s3_3 += dot(a3, b3);
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; if (m0+2<M) Dh[(size_t)(n0+2)*M + m0+2] = s2_2; if (m0+3<M) Dh[(size_t)(n0+2)*M + m0+3] = s3_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; if (m0+2<M) Dh[(size_t)(n0+3)*M + m0+2] = s2_3; if (m0+3<M) Dh[(size_t)(n0+3)*M + m0+3] = s3_3; }
}
kernel void a_f_4x2(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*2, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s3_0=0.0f; float s3_1=0.0f;
  for (int k=0; k<K; k+=4) {
    const float4 a0 = vload_half4(0, p0+k);
    const float4 a1 = vload_half4(0, p1+k);
    const float4 a2 = vload_half4(0, p2+k);
    const float4 a3 = vload_half4(0, p3+k);
    const float4 b0 = vload4(0, q0+k);
    const float4 b1 = vload4(0, q1+k);
    s0_0 += dot(a0, b0); s0_1 += dot(a0, b1);
    s1_0 += dot(a1, b0); s1_1 += dot(a1, b1);
    s2_0 += dot(a2, b0); s2_1 += dot(a2, b1);
    s3_0 += dot(a3, b0); s3_1 += dot(a3, b1);
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
}
kernel void a_f_2x4(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*2, n0 = get_global_id(1)*4, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const float *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const float *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f;
  for (int k=0; k<K; k+=4) {
    const float4 a0 = vload_half4(0, p0+k);
    const float4 a1 = vload_half4(0, p1+k);
    const float4 b0 = vload4(0, q0+k);
    const float4 b1 = vload4(0, q1+k);
    const float4 b2 = vload4(0, q2+k);
    const float4 b3 = vload4(0, q3+k);
    s0_0 += dot(a0, b0); s0_1 += dot(a0, b1); s0_2 += dot(a0, b2); s0_3 += dot(a0, b3);
    s1_0 += dot(a1, b0); s1_1 += dot(a1, b1); s1_2 += dot(a1, b2); s1_3 += dot(a1, b3);
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; }
}
kernel void a_f_8x2(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*8, n0 = get_global_id(1)*2, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const half *p4 = Ah + (size_t)min(m0+4,M-1)*K;
  global const half *p5 = Ah + (size_t)min(m0+5,M-1)*K;
  global const half *p6 = Ah + (size_t)min(m0+6,M-1)*K;
  global const half *p7 = Ah + (size_t)min(m0+7,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s4_0=0.0f; float s4_1=0.0f; float s5_0=0.0f; float s5_1=0.0f; float s6_0=0.0f; float s6_1=0.0f; float s7_0=0.0f; float s7_1=0.0f;
  for (int k=0; k<K; k+=4) {
    const float4 a0 = vload_half4(0, p0+k);
    const float4 a1 = vload_half4(0, p1+k);
    const float4 a2 = vload_half4(0, p2+k);
    const float4 a3 = vload_half4(0, p3+k);
    const float4 a4 = vload_half4(0, p4+k);
    const float4 a5 = vload_half4(0, p5+k);
    const float4 a6 = vload_half4(0, p6+k);
    const float4 a7 = vload_half4(0, p7+k);
    const float4 b0 = vload4(0, q0+k);
    const float4 b1 = vload4(0, q1+k);
    s0_0 += dot(a0, b0); s0_1 += dot(a0, b1);
    s1_0 += dot(a1, b0); s1_1 += dot(a1, b1);
    s2_0 += dot(a2, b0); s2_1 += dot(a2, b1);
    s3_0 += dot(a3, b0); s3_1 += dot(a3, b1);
    s4_0 += dot(a4, b0); s4_1 += dot(a4, b1);
    s5_0 += dot(a5, b0); s5_1 += dot(a5, b1);
    s6_0 += dot(a6, b0); s6_1 += dot(a6, b1);
    s7_0 += dot(a7, b0); s7_1 += dot(a7, b1);
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; if (m0+4<M) Dh[(size_t)(n0+0)*M + m0+4] = s4_0; if (m0+5<M) Dh[(size_t)(n0+0)*M + m0+5] = s5_0; if (m0+6<M) Dh[(size_t)(n0+0)*M + m0+6] = s6_0; if (m0+7<M) Dh[(size_t)(n0+0)*M + m0+7] = s7_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; if (m0+4<M) Dh[(size_t)(n0+1)*M + m0+4] = s4_1; if (m0+5<M) Dh[(size_t)(n0+1)*M + m0+5] = s5_1; if (m0+6<M) Dh[(size_t)(n0+1)*M + m0+6] = s6_1; if (m0+7<M) Dh[(size_t)(n0+1)*M + m0+7] = s7_1; }
}
kernel void a_f_2x8(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*2, n0 = get_global_id(1)*8, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const float *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const float *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  global const float *q4 = Bh + (size_t)min(n0+4,N-1)*K;
  global const float *q5 = Bh + (size_t)min(n0+5,N-1)*K;
  global const float *q6 = Bh + (size_t)min(n0+6,N-1)*K;
  global const float *q7 = Bh + (size_t)min(n0+7,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s0_4=0.0f; float s0_5=0.0f; float s0_6=0.0f; float s0_7=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s1_4=0.0f; float s1_5=0.0f; float s1_6=0.0f; float s1_7=0.0f;
  for (int k=0; k<K; k+=4) {
    const float4 a0 = vload_half4(0, p0+k);
    const float4 a1 = vload_half4(0, p1+k);
    const float4 b0 = vload4(0, q0+k);
    const float4 b1 = vload4(0, q1+k);
    const float4 b2 = vload4(0, q2+k);
    const float4 b3 = vload4(0, q3+k);
    const float4 b4 = vload4(0, q4+k);
    const float4 b5 = vload4(0, q5+k);
    const float4 b6 = vload4(0, q6+k);
    const float4 b7 = vload4(0, q7+k);
    s0_0 += dot(a0, b0); s0_1 += dot(a0, b1); s0_2 += dot(a0, b2); s0_3 += dot(a0, b3); s0_4 += dot(a0, b4); s0_5 += dot(a0, b5); s0_6 += dot(a0, b6); s0_7 += dot(a0, b7);
    s1_0 += dot(a1, b0); s1_1 += dot(a1, b1); s1_2 += dot(a1, b2); s1_3 += dot(a1, b3); s1_4 += dot(a1, b4); s1_5 += dot(a1, b5); s1_6 += dot(a1, b6); s1_7 += dot(a1, b7);
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; }
  if (n0+4<N) { if (m0+0<M) Dh[(size_t)(n0+4)*M + m0+0] = s0_4; if (m0+1<M) Dh[(size_t)(n0+4)*M + m0+1] = s1_4; }
  if (n0+5<N) { if (m0+0<M) Dh[(size_t)(n0+5)*M + m0+0] = s0_5; if (m0+1<M) Dh[(size_t)(n0+5)*M + m0+1] = s1_5; }
  if (n0+6<N) { if (m0+0<M) Dh[(size_t)(n0+6)*M + m0+0] = s0_6; if (m0+1<M) Dh[(size_t)(n0+6)*M + m0+1] = s1_6; }
  if (n0+7<N) { if (m0+0<M) Dh[(size_t)(n0+7)*M + m0+0] = s0_7; if (m0+1<M) Dh[(size_t)(n0+7)*M + m0+1] = s1_7; }
}
kernel void a_f_4x8(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*8, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const float *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const float *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  global const float *q4 = Bh + (size_t)min(n0+4,N-1)*K;
  global const float *q5 = Bh + (size_t)min(n0+5,N-1)*K;
  global const float *q6 = Bh + (size_t)min(n0+6,N-1)*K;
  global const float *q7 = Bh + (size_t)min(n0+7,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s0_4=0.0f; float s0_5=0.0f; float s0_6=0.0f; float s0_7=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s1_4=0.0f; float s1_5=0.0f; float s1_6=0.0f; float s1_7=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s2_2=0.0f; float s2_3=0.0f; float s2_4=0.0f; float s2_5=0.0f; float s2_6=0.0f; float s2_7=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s3_2=0.0f; float s3_3=0.0f; float s3_4=0.0f; float s3_5=0.0f; float s3_6=0.0f; float s3_7=0.0f;
  for (int k=0; k<K; k+=4) {
    const float4 a0 = vload_half4(0, p0+k);
    const float4 a1 = vload_half4(0, p1+k);
    const float4 a2 = vload_half4(0, p2+k);
    const float4 a3 = vload_half4(0, p3+k);
    const float4 b0 = vload4(0, q0+k);
    const float4 b1 = vload4(0, q1+k);
    const float4 b2 = vload4(0, q2+k);
    const float4 b3 = vload4(0, q3+k);
    const float4 b4 = vload4(0, q4+k);
    const float4 b5 = vload4(0, q5+k);
    const float4 b6 = vload4(0, q6+k);
    const float4 b7 = vload4(0, q7+k);
    s0_0 += dot(a0, b0); s0_1 += dot(a0, b1); s0_2 += dot(a0, b2); s0_3 += dot(a0, b3); s0_4 += dot(a0, b4); s0_5 += dot(a0, b5); s0_6 += dot(a0, b6); s0_7 += dot(a0, b7);
    s1_0 += dot(a1, b0); s1_1 += dot(a1, b1); s1_2 += dot(a1, b2); s1_3 += dot(a1, b3); s1_4 += dot(a1, b4); s1_5 += dot(a1, b5); s1_6 += dot(a1, b6); s1_7 += dot(a1, b7);
    s2_0 += dot(a2, b0); s2_1 += dot(a2, b1); s2_2 += dot(a2, b2); s2_3 += dot(a2, b3); s2_4 += dot(a2, b4); s2_5 += dot(a2, b5); s2_6 += dot(a2, b6); s2_7 += dot(a2, b7);
    s3_0 += dot(a3, b0); s3_1 += dot(a3, b1); s3_2 += dot(a3, b2); s3_3 += dot(a3, b3); s3_4 += dot(a3, b4); s3_5 += dot(a3, b5); s3_6 += dot(a3, b6); s3_7 += dot(a3, b7);
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; if (m0+2<M) Dh[(size_t)(n0+2)*M + m0+2] = s2_2; if (m0+3<M) Dh[(size_t)(n0+2)*M + m0+3] = s3_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; if (m0+2<M) Dh[(size_t)(n0+3)*M + m0+2] = s2_3; if (m0+3<M) Dh[(size_t)(n0+3)*M + m0+3] = s3_3; }
  if (n0+4<N) { if (m0+0<M) Dh[(size_t)(n0+4)*M + m0+0] = s0_4; if (m0+1<M) Dh[(size_t)(n0+4)*M + m0+1] = s1_4; if (m0+2<M) Dh[(size_t)(n0+4)*M + m0+2] = s2_4; if (m0+3<M) Dh[(size_t)(n0+4)*M + m0+3] = s3_4; }
  if (n0+5<N) { if (m0+0<M) Dh[(size_t)(n0+5)*M + m0+0] = s0_5; if (m0+1<M) Dh[(size_t)(n0+5)*M + m0+1] = s1_5; if (m0+2<M) Dh[(size_t)(n0+5)*M + m0+2] = s2_5; if (m0+3<M) Dh[(size_t)(n0+5)*M + m0+3] = s3_5; }
  if (n0+6<N) { if (m0+0<M) Dh[(size_t)(n0+6)*M + m0+0] = s0_6; if (m0+1<M) Dh[(size_t)(n0+6)*M + m0+1] = s1_6; if (m0+2<M) Dh[(size_t)(n0+6)*M + m0+2] = s2_6; if (m0+3<M) Dh[(size_t)(n0+6)*M + m0+3] = s3_6; }
  if (n0+7<N) { if (m0+0<M) Dh[(size_t)(n0+7)*M + m0+0] = s0_7; if (m0+1<M) Dh[(size_t)(n0+7)*M + m0+1] = s1_7; if (m0+2<M) Dh[(size_t)(n0+7)*M + m0+2] = s2_7; if (m0+3<M) Dh[(size_t)(n0+7)*M + m0+3] = s3_7; }
}
kernel void a_hb_4x4(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*4, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const float *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const float *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s2_2=0.0f; float s2_3=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s3_2=0.0f; float s3_3=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 a2 = vload8(0, p2+k);
    const half8 a3 = vload8(0, p3+k);
    const half8 b0 = convert_half8(vload8(0, q0+k));
    const half8 b1 = convert_half8(vload8(0, q1+k));
    const half8 b2 = convert_half8(vload8(0, q2+k));
    const half8 b3 = convert_half8(vload8(0, q3+k));
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi)); s0_2 += (float)(dot(a0.lo, b2.lo) + dot(a0.hi, b2.hi)); s0_3 += (float)(dot(a0.lo, b3.lo) + dot(a0.hi, b3.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi)); s1_2 += (float)(dot(a1.lo, b2.lo) + dot(a1.hi, b2.hi)); s1_3 += (float)(dot(a1.lo, b3.lo) + dot(a1.hi, b3.hi));
    s2_0 += (float)(dot(a2.lo, b0.lo) + dot(a2.hi, b0.hi)); s2_1 += (float)(dot(a2.lo, b1.lo) + dot(a2.hi, b1.hi)); s2_2 += (float)(dot(a2.lo, b2.lo) + dot(a2.hi, b2.hi)); s2_3 += (float)(dot(a2.lo, b3.lo) + dot(a2.hi, b3.hi));
    s3_0 += (float)(dot(a3.lo, b0.lo) + dot(a3.hi, b0.hi)); s3_1 += (float)(dot(a3.lo, b1.lo) + dot(a3.hi, b1.hi)); s3_2 += (float)(dot(a3.lo, b2.lo) + dot(a3.hi, b2.hi)); s3_3 += (float)(dot(a3.lo, b3.lo) + dot(a3.hi, b3.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; if (m0+2<M) Dh[(size_t)(n0+2)*M + m0+2] = s2_2; if (m0+3<M) Dh[(size_t)(n0+2)*M + m0+3] = s3_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; if (m0+2<M) Dh[(size_t)(n0+3)*M + m0+2] = s2_3; if (m0+3<M) Dh[(size_t)(n0+3)*M + m0+3] = s3_3; }
}
kernel void a_hb_4x2(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*2, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s3_0=0.0f; float s3_1=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 a2 = vload8(0, p2+k);
    const half8 a3 = vload8(0, p3+k);
    const half8 b0 = convert_half8(vload8(0, q0+k));
    const half8 b1 = convert_half8(vload8(0, q1+k));
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi));
    s2_0 += (float)(dot(a2.lo, b0.lo) + dot(a2.hi, b0.hi)); s2_1 += (float)(dot(a2.lo, b1.lo) + dot(a2.hi, b1.hi));
    s3_0 += (float)(dot(a3.lo, b0.lo) + dot(a3.hi, b0.hi)); s3_1 += (float)(dot(a3.lo, b1.lo) + dot(a3.hi, b1.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
}
kernel void a_hb_2x4(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*2, n0 = get_global_id(1)*4, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const float *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const float *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 b0 = convert_half8(vload8(0, q0+k));
    const half8 b1 = convert_half8(vload8(0, q1+k));
    const half8 b2 = convert_half8(vload8(0, q2+k));
    const half8 b3 = convert_half8(vload8(0, q3+k));
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi)); s0_2 += (float)(dot(a0.lo, b2.lo) + dot(a0.hi, b2.hi)); s0_3 += (float)(dot(a0.lo, b3.lo) + dot(a0.hi, b3.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi)); s1_2 += (float)(dot(a1.lo, b2.lo) + dot(a1.hi, b2.hi)); s1_3 += (float)(dot(a1.lo, b3.lo) + dot(a1.hi, b3.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; }
}
kernel void a_hb_8x2(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*8, n0 = get_global_id(1)*2, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const half *p4 = Ah + (size_t)min(m0+4,M-1)*K;
  global const half *p5 = Ah + (size_t)min(m0+5,M-1)*K;
  global const half *p6 = Ah + (size_t)min(m0+6,M-1)*K;
  global const half *p7 = Ah + (size_t)min(m0+7,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s4_0=0.0f; float s4_1=0.0f; float s5_0=0.0f; float s5_1=0.0f; float s6_0=0.0f; float s6_1=0.0f; float s7_0=0.0f; float s7_1=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 a2 = vload8(0, p2+k);
    const half8 a3 = vload8(0, p3+k);
    const half8 a4 = vload8(0, p4+k);
    const half8 a5 = vload8(0, p5+k);
    const half8 a6 = vload8(0, p6+k);
    const half8 a7 = vload8(0, p7+k);
    const half8 b0 = convert_half8(vload8(0, q0+k));
    const half8 b1 = convert_half8(vload8(0, q1+k));
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi));
    s2_0 += (float)(dot(a2.lo, b0.lo) + dot(a2.hi, b0.hi)); s2_1 += (float)(dot(a2.lo, b1.lo) + dot(a2.hi, b1.hi));
    s3_0 += (float)(dot(a3.lo, b0.lo) + dot(a3.hi, b0.hi)); s3_1 += (float)(dot(a3.lo, b1.lo) + dot(a3.hi, b1.hi));
    s4_0 += (float)(dot(a4.lo, b0.lo) + dot(a4.hi, b0.hi)); s4_1 += (float)(dot(a4.lo, b1.lo) + dot(a4.hi, b1.hi));
    s5_0 += (float)(dot(a5.lo, b0.lo) + dot(a5.hi, b0.hi)); s5_1 += (float)(dot(a5.lo, b1.lo) + dot(a5.hi, b1.hi));
    s6_0 += (float)(dot(a6.lo, b0.lo) + dot(a6.hi, b0.hi)); s6_1 += (float)(dot(a6.lo, b1.lo) + dot(a6.hi, b1.hi));
    s7_0 += (float)(dot(a7.lo, b0.lo) + dot(a7.hi, b0.hi)); s7_1 += (float)(dot(a7.lo, b1.lo) + dot(a7.hi, b1.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; if (m0+4<M) Dh[(size_t)(n0+0)*M + m0+4] = s4_0; if (m0+5<M) Dh[(size_t)(n0+0)*M + m0+5] = s5_0; if (m0+6<M) Dh[(size_t)(n0+0)*M + m0+6] = s6_0; if (m0+7<M) Dh[(size_t)(n0+0)*M + m0+7] = s7_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; if (m0+4<M) Dh[(size_t)(n0+1)*M + m0+4] = s4_1; if (m0+5<M) Dh[(size_t)(n0+1)*M + m0+5] = s5_1; if (m0+6<M) Dh[(size_t)(n0+1)*M + m0+6] = s6_1; if (m0+7<M) Dh[(size_t)(n0+1)*M + m0+7] = s7_1; }
}
kernel void a_hb_2x8(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*2, n0 = get_global_id(1)*8, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const float *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const float *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  global const float *q4 = Bh + (size_t)min(n0+4,N-1)*K;
  global const float *q5 = Bh + (size_t)min(n0+5,N-1)*K;
  global const float *q6 = Bh + (size_t)min(n0+6,N-1)*K;
  global const float *q7 = Bh + (size_t)min(n0+7,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s0_4=0.0f; float s0_5=0.0f; float s0_6=0.0f; float s0_7=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s1_4=0.0f; float s1_5=0.0f; float s1_6=0.0f; float s1_7=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 b0 = convert_half8(vload8(0, q0+k));
    const half8 b1 = convert_half8(vload8(0, q1+k));
    const half8 b2 = convert_half8(vload8(0, q2+k));
    const half8 b3 = convert_half8(vload8(0, q3+k));
    const half8 b4 = convert_half8(vload8(0, q4+k));
    const half8 b5 = convert_half8(vload8(0, q5+k));
    const half8 b6 = convert_half8(vload8(0, q6+k));
    const half8 b7 = convert_half8(vload8(0, q7+k));
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi)); s0_2 += (float)(dot(a0.lo, b2.lo) + dot(a0.hi, b2.hi)); s0_3 += (float)(dot(a0.lo, b3.lo) + dot(a0.hi, b3.hi)); s0_4 += (float)(dot(a0.lo, b4.lo) + dot(a0.hi, b4.hi)); s0_5 += (float)(dot(a0.lo, b5.lo) + dot(a0.hi, b5.hi)); s0_6 += (float)(dot(a0.lo, b6.lo) + dot(a0.hi, b6.hi)); s0_7 += (float)(dot(a0.lo, b7.lo) + dot(a0.hi, b7.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi)); s1_2 += (float)(dot(a1.lo, b2.lo) + dot(a1.hi, b2.hi)); s1_3 += (float)(dot(a1.lo, b3.lo) + dot(a1.hi, b3.hi)); s1_4 += (float)(dot(a1.lo, b4.lo) + dot(a1.hi, b4.hi)); s1_5 += (float)(dot(a1.lo, b5.lo) + dot(a1.hi, b5.hi)); s1_6 += (float)(dot(a1.lo, b6.lo) + dot(a1.hi, b6.hi)); s1_7 += (float)(dot(a1.lo, b7.lo) + dot(a1.hi, b7.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; }
  if (n0+4<N) { if (m0+0<M) Dh[(size_t)(n0+4)*M + m0+0] = s0_4; if (m0+1<M) Dh[(size_t)(n0+4)*M + m0+1] = s1_4; }
  if (n0+5<N) { if (m0+0<M) Dh[(size_t)(n0+5)*M + m0+0] = s0_5; if (m0+1<M) Dh[(size_t)(n0+5)*M + m0+1] = s1_5; }
  if (n0+6<N) { if (m0+0<M) Dh[(size_t)(n0+6)*M + m0+0] = s0_6; if (m0+1<M) Dh[(size_t)(n0+6)*M + m0+1] = s1_6; }
  if (n0+7<N) { if (m0+0<M) Dh[(size_t)(n0+7)*M + m0+0] = s0_7; if (m0+1<M) Dh[(size_t)(n0+7)*M + m0+1] = s1_7; }
}
kernel void a_hb_4x8(global const half *A, global const float *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*8, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const float *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const float *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const float *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const float *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const float *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  global const float *q4 = Bh + (size_t)min(n0+4,N-1)*K;
  global const float *q5 = Bh + (size_t)min(n0+5,N-1)*K;
  global const float *q6 = Bh + (size_t)min(n0+6,N-1)*K;
  global const float *q7 = Bh + (size_t)min(n0+7,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s0_4=0.0f; float s0_5=0.0f; float s0_6=0.0f; float s0_7=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s1_4=0.0f; float s1_5=0.0f; float s1_6=0.0f; float s1_7=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s2_2=0.0f; float s2_3=0.0f; float s2_4=0.0f; float s2_5=0.0f; float s2_6=0.0f; float s2_7=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s3_2=0.0f; float s3_3=0.0f; float s3_4=0.0f; float s3_5=0.0f; float s3_6=0.0f; float s3_7=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 a2 = vload8(0, p2+k);
    const half8 a3 = vload8(0, p3+k);
    const half8 b0 = convert_half8(vload8(0, q0+k));
    const half8 b1 = convert_half8(vload8(0, q1+k));
    const half8 b2 = convert_half8(vload8(0, q2+k));
    const half8 b3 = convert_half8(vload8(0, q3+k));
    const half8 b4 = convert_half8(vload8(0, q4+k));
    const half8 b5 = convert_half8(vload8(0, q5+k));
    const half8 b6 = convert_half8(vload8(0, q6+k));
    const half8 b7 = convert_half8(vload8(0, q7+k));
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi)); s0_2 += (float)(dot(a0.lo, b2.lo) + dot(a0.hi, b2.hi)); s0_3 += (float)(dot(a0.lo, b3.lo) + dot(a0.hi, b3.hi)); s0_4 += (float)(dot(a0.lo, b4.lo) + dot(a0.hi, b4.hi)); s0_5 += (float)(dot(a0.lo, b5.lo) + dot(a0.hi, b5.hi)); s0_6 += (float)(dot(a0.lo, b6.lo) + dot(a0.hi, b6.hi)); s0_7 += (float)(dot(a0.lo, b7.lo) + dot(a0.hi, b7.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi)); s1_2 += (float)(dot(a1.lo, b2.lo) + dot(a1.hi, b2.hi)); s1_3 += (float)(dot(a1.lo, b3.lo) + dot(a1.hi, b3.hi)); s1_4 += (float)(dot(a1.lo, b4.lo) + dot(a1.hi, b4.hi)); s1_5 += (float)(dot(a1.lo, b5.lo) + dot(a1.hi, b5.hi)); s1_6 += (float)(dot(a1.lo, b6.lo) + dot(a1.hi, b6.hi)); s1_7 += (float)(dot(a1.lo, b7.lo) + dot(a1.hi, b7.hi));
    s2_0 += (float)(dot(a2.lo, b0.lo) + dot(a2.hi, b0.hi)); s2_1 += (float)(dot(a2.lo, b1.lo) + dot(a2.hi, b1.hi)); s2_2 += (float)(dot(a2.lo, b2.lo) + dot(a2.hi, b2.hi)); s2_3 += (float)(dot(a2.lo, b3.lo) + dot(a2.hi, b3.hi)); s2_4 += (float)(dot(a2.lo, b4.lo) + dot(a2.hi, b4.hi)); s2_5 += (float)(dot(a2.lo, b5.lo) + dot(a2.hi, b5.hi)); s2_6 += (float)(dot(a2.lo, b6.lo) + dot(a2.hi, b6.hi)); s2_7 += (float)(dot(a2.lo, b7.lo) + dot(a2.hi, b7.hi));
    s3_0 += (float)(dot(a3.lo, b0.lo) + dot(a3.hi, b0.hi)); s3_1 += (float)(dot(a3.lo, b1.lo) + dot(a3.hi, b1.hi)); s3_2 += (float)(dot(a3.lo, b2.lo) + dot(a3.hi, b2.hi)); s3_3 += (float)(dot(a3.lo, b3.lo) + dot(a3.hi, b3.hi)); s3_4 += (float)(dot(a3.lo, b4.lo) + dot(a3.hi, b4.hi)); s3_5 += (float)(dot(a3.lo, b5.lo) + dot(a3.hi, b5.hi)); s3_6 += (float)(dot(a3.lo, b6.lo) + dot(a3.hi, b6.hi)); s3_7 += (float)(dot(a3.lo, b7.lo) + dot(a3.hi, b7.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; if (m0+2<M) Dh[(size_t)(n0+2)*M + m0+2] = s2_2; if (m0+3<M) Dh[(size_t)(n0+2)*M + m0+3] = s3_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; if (m0+2<M) Dh[(size_t)(n0+3)*M + m0+2] = s2_3; if (m0+3<M) Dh[(size_t)(n0+3)*M + m0+3] = s3_3; }
  if (n0+4<N) { if (m0+0<M) Dh[(size_t)(n0+4)*M + m0+0] = s0_4; if (m0+1<M) Dh[(size_t)(n0+4)*M + m0+1] = s1_4; if (m0+2<M) Dh[(size_t)(n0+4)*M + m0+2] = s2_4; if (m0+3<M) Dh[(size_t)(n0+4)*M + m0+3] = s3_4; }
  if (n0+5<N) { if (m0+0<M) Dh[(size_t)(n0+5)*M + m0+0] = s0_5; if (m0+1<M) Dh[(size_t)(n0+5)*M + m0+1] = s1_5; if (m0+2<M) Dh[(size_t)(n0+5)*M + m0+2] = s2_5; if (m0+3<M) Dh[(size_t)(n0+5)*M + m0+3] = s3_5; }
  if (n0+6<N) { if (m0+0<M) Dh[(size_t)(n0+6)*M + m0+0] = s0_6; if (m0+1<M) Dh[(size_t)(n0+6)*M + m0+1] = s1_6; if (m0+2<M) Dh[(size_t)(n0+6)*M + m0+2] = s2_6; if (m0+3<M) Dh[(size_t)(n0+6)*M + m0+3] = s3_6; }
  if (n0+7<N) { if (m0+0<M) Dh[(size_t)(n0+7)*M + m0+0] = s0_7; if (m0+1<M) Dh[(size_t)(n0+7)*M + m0+1] = s1_7; if (m0+2<M) Dh[(size_t)(n0+7)*M + m0+2] = s2_7; if (m0+3<M) Dh[(size_t)(n0+7)*M + m0+3] = s3_7; }
}
kernel void a_hh_4x4(global const half *A, global const half *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*4, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const half *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const half *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const half *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const half *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const half *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s2_2=0.0f; float s2_3=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s3_2=0.0f; float s3_3=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 a2 = vload8(0, p2+k);
    const half8 a3 = vload8(0, p3+k);
    const half8 b0 = vload8(0, q0+k);
    const half8 b1 = vload8(0, q1+k);
    const half8 b2 = vload8(0, q2+k);
    const half8 b3 = vload8(0, q3+k);
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi)); s0_2 += (float)(dot(a0.lo, b2.lo) + dot(a0.hi, b2.hi)); s0_3 += (float)(dot(a0.lo, b3.lo) + dot(a0.hi, b3.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi)); s1_2 += (float)(dot(a1.lo, b2.lo) + dot(a1.hi, b2.hi)); s1_3 += (float)(dot(a1.lo, b3.lo) + dot(a1.hi, b3.hi));
    s2_0 += (float)(dot(a2.lo, b0.lo) + dot(a2.hi, b0.hi)); s2_1 += (float)(dot(a2.lo, b1.lo) + dot(a2.hi, b1.hi)); s2_2 += (float)(dot(a2.lo, b2.lo) + dot(a2.hi, b2.hi)); s2_3 += (float)(dot(a2.lo, b3.lo) + dot(a2.hi, b3.hi));
    s3_0 += (float)(dot(a3.lo, b0.lo) + dot(a3.hi, b0.hi)); s3_1 += (float)(dot(a3.lo, b1.lo) + dot(a3.hi, b1.hi)); s3_2 += (float)(dot(a3.lo, b2.lo) + dot(a3.hi, b2.hi)); s3_3 += (float)(dot(a3.lo, b3.lo) + dot(a3.hi, b3.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; if (m0+2<M) Dh[(size_t)(n0+2)*M + m0+2] = s2_2; if (m0+3<M) Dh[(size_t)(n0+2)*M + m0+3] = s3_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; if (m0+2<M) Dh[(size_t)(n0+3)*M + m0+2] = s2_3; if (m0+3<M) Dh[(size_t)(n0+3)*M + m0+3] = s3_3; }
}
kernel void a_hh_4x2(global const half *A, global const half *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*2, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const half *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const half *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const half *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s3_0=0.0f; float s3_1=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 a2 = vload8(0, p2+k);
    const half8 a3 = vload8(0, p3+k);
    const half8 b0 = vload8(0, q0+k);
    const half8 b1 = vload8(0, q1+k);
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi));
    s2_0 += (float)(dot(a2.lo, b0.lo) + dot(a2.hi, b0.hi)); s2_1 += (float)(dot(a2.lo, b1.lo) + dot(a2.hi, b1.hi));
    s3_0 += (float)(dot(a3.lo, b0.lo) + dot(a3.hi, b0.hi)); s3_1 += (float)(dot(a3.lo, b1.lo) + dot(a3.hi, b1.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
}
kernel void a_hh_2x4(global const half *A, global const half *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*2, n0 = get_global_id(1)*4, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const half *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const half *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const half *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const half *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 b0 = vload8(0, q0+k);
    const half8 b1 = vload8(0, q1+k);
    const half8 b2 = vload8(0, q2+k);
    const half8 b3 = vload8(0, q3+k);
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi)); s0_2 += (float)(dot(a0.lo, b2.lo) + dot(a0.hi, b2.hi)); s0_3 += (float)(dot(a0.lo, b3.lo) + dot(a0.hi, b3.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi)); s1_2 += (float)(dot(a1.lo, b2.lo) + dot(a1.hi, b2.hi)); s1_3 += (float)(dot(a1.lo, b3.lo) + dot(a1.hi, b3.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; }
}
kernel void a_hh_8x2(global const half *A, global const half *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*8, n0 = get_global_id(1)*2, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const half *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const half *p4 = Ah + (size_t)min(m0+4,M-1)*K;
  global const half *p5 = Ah + (size_t)min(m0+5,M-1)*K;
  global const half *p6 = Ah + (size_t)min(m0+6,M-1)*K;
  global const half *p7 = Ah + (size_t)min(m0+7,M-1)*K;
  global const half *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const half *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s4_0=0.0f; float s4_1=0.0f; float s5_0=0.0f; float s5_1=0.0f; float s6_0=0.0f; float s6_1=0.0f; float s7_0=0.0f; float s7_1=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 a2 = vload8(0, p2+k);
    const half8 a3 = vload8(0, p3+k);
    const half8 a4 = vload8(0, p4+k);
    const half8 a5 = vload8(0, p5+k);
    const half8 a6 = vload8(0, p6+k);
    const half8 a7 = vload8(0, p7+k);
    const half8 b0 = vload8(0, q0+k);
    const half8 b1 = vload8(0, q1+k);
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi));
    s2_0 += (float)(dot(a2.lo, b0.lo) + dot(a2.hi, b0.hi)); s2_1 += (float)(dot(a2.lo, b1.lo) + dot(a2.hi, b1.hi));
    s3_0 += (float)(dot(a3.lo, b0.lo) + dot(a3.hi, b0.hi)); s3_1 += (float)(dot(a3.lo, b1.lo) + dot(a3.hi, b1.hi));
    s4_0 += (float)(dot(a4.lo, b0.lo) + dot(a4.hi, b0.hi)); s4_1 += (float)(dot(a4.lo, b1.lo) + dot(a4.hi, b1.hi));
    s5_0 += (float)(dot(a5.lo, b0.lo) + dot(a5.hi, b0.hi)); s5_1 += (float)(dot(a5.lo, b1.lo) + dot(a5.hi, b1.hi));
    s6_0 += (float)(dot(a6.lo, b0.lo) + dot(a6.hi, b0.hi)); s6_1 += (float)(dot(a6.lo, b1.lo) + dot(a6.hi, b1.hi));
    s7_0 += (float)(dot(a7.lo, b0.lo) + dot(a7.hi, b0.hi)); s7_1 += (float)(dot(a7.lo, b1.lo) + dot(a7.hi, b1.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; if (m0+4<M) Dh[(size_t)(n0+0)*M + m0+4] = s4_0; if (m0+5<M) Dh[(size_t)(n0+0)*M + m0+5] = s5_0; if (m0+6<M) Dh[(size_t)(n0+0)*M + m0+6] = s6_0; if (m0+7<M) Dh[(size_t)(n0+0)*M + m0+7] = s7_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; if (m0+4<M) Dh[(size_t)(n0+1)*M + m0+4] = s4_1; if (m0+5<M) Dh[(size_t)(n0+1)*M + m0+5] = s5_1; if (m0+6<M) Dh[(size_t)(n0+1)*M + m0+6] = s6_1; if (m0+7<M) Dh[(size_t)(n0+1)*M + m0+7] = s7_1; }
}
kernel void a_hh_2x8(global const half *A, global const half *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*2, n0 = get_global_id(1)*8, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const half *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const half *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const half *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const half *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  global const half *q4 = Bh + (size_t)min(n0+4,N-1)*K;
  global const half *q5 = Bh + (size_t)min(n0+5,N-1)*K;
  global const half *q6 = Bh + (size_t)min(n0+6,N-1)*K;
  global const half *q7 = Bh + (size_t)min(n0+7,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s0_4=0.0f; float s0_5=0.0f; float s0_6=0.0f; float s0_7=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s1_4=0.0f; float s1_5=0.0f; float s1_6=0.0f; float s1_7=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 b0 = vload8(0, q0+k);
    const half8 b1 = vload8(0, q1+k);
    const half8 b2 = vload8(0, q2+k);
    const half8 b3 = vload8(0, q3+k);
    const half8 b4 = vload8(0, q4+k);
    const half8 b5 = vload8(0, q5+k);
    const half8 b6 = vload8(0, q6+k);
    const half8 b7 = vload8(0, q7+k);
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi)); s0_2 += (float)(dot(a0.lo, b2.lo) + dot(a0.hi, b2.hi)); s0_3 += (float)(dot(a0.lo, b3.lo) + dot(a0.hi, b3.hi)); s0_4 += (float)(dot(a0.lo, b4.lo) + dot(a0.hi, b4.hi)); s0_5 += (float)(dot(a0.lo, b5.lo) + dot(a0.hi, b5.hi)); s0_6 += (float)(dot(a0.lo, b6.lo) + dot(a0.hi, b6.hi)); s0_7 += (float)(dot(a0.lo, b7.lo) + dot(a0.hi, b7.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi)); s1_2 += (float)(dot(a1.lo, b2.lo) + dot(a1.hi, b2.hi)); s1_3 += (float)(dot(a1.lo, b3.lo) + dot(a1.hi, b3.hi)); s1_4 += (float)(dot(a1.lo, b4.lo) + dot(a1.hi, b4.hi)); s1_5 += (float)(dot(a1.lo, b5.lo) + dot(a1.hi, b5.hi)); s1_6 += (float)(dot(a1.lo, b6.lo) + dot(a1.hi, b6.hi)); s1_7 += (float)(dot(a1.lo, b7.lo) + dot(a1.hi, b7.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; }
  if (n0+4<N) { if (m0+0<M) Dh[(size_t)(n0+4)*M + m0+0] = s0_4; if (m0+1<M) Dh[(size_t)(n0+4)*M + m0+1] = s1_4; }
  if (n0+5<N) { if (m0+0<M) Dh[(size_t)(n0+5)*M + m0+0] = s0_5; if (m0+1<M) Dh[(size_t)(n0+5)*M + m0+1] = s1_5; }
  if (n0+6<N) { if (m0+0<M) Dh[(size_t)(n0+6)*M + m0+0] = s0_6; if (m0+1<M) Dh[(size_t)(n0+6)*M + m0+1] = s1_6; }
  if (n0+7<N) { if (m0+0<M) Dh[(size_t)(n0+7)*M + m0+0] = s0_7; if (m0+1<M) Dh[(size_t)(n0+7)*M + m0+1] = s1_7; }
}
kernel void a_hh_4x8(global const half *A, global const half *B, global float *D, int K, int M, int N, int r2) {
  const int m0 = get_global_id(0)*4, n0 = get_global_id(1)*8, h = get_global_id(2); if (m0>=M||n0>=N) return;
  global const half *Ah = A + (size_t)(h/r2)*M*K; global const half *Bh = B + (size_t)h*N*K;
  global const half *p0 = Ah + (size_t)min(m0+0,M-1)*K;
  global const half *p1 = Ah + (size_t)min(m0+1,M-1)*K;
  global const half *p2 = Ah + (size_t)min(m0+2,M-1)*K;
  global const half *p3 = Ah + (size_t)min(m0+3,M-1)*K;
  global const half *q0 = Bh + (size_t)min(n0+0,N-1)*K;
  global const half *q1 = Bh + (size_t)min(n0+1,N-1)*K;
  global const half *q2 = Bh + (size_t)min(n0+2,N-1)*K;
  global const half *q3 = Bh + (size_t)min(n0+3,N-1)*K;
  global const half *q4 = Bh + (size_t)min(n0+4,N-1)*K;
  global const half *q5 = Bh + (size_t)min(n0+5,N-1)*K;
  global const half *q6 = Bh + (size_t)min(n0+6,N-1)*K;
  global const half *q7 = Bh + (size_t)min(n0+7,N-1)*K;
  float s0_0=0.0f; float s0_1=0.0f; float s0_2=0.0f; float s0_3=0.0f; float s0_4=0.0f; float s0_5=0.0f; float s0_6=0.0f; float s0_7=0.0f; float s1_0=0.0f; float s1_1=0.0f; float s1_2=0.0f; float s1_3=0.0f; float s1_4=0.0f; float s1_5=0.0f; float s1_6=0.0f; float s1_7=0.0f; float s2_0=0.0f; float s2_1=0.0f; float s2_2=0.0f; float s2_3=0.0f; float s2_4=0.0f; float s2_5=0.0f; float s2_6=0.0f; float s2_7=0.0f; float s3_0=0.0f; float s3_1=0.0f; float s3_2=0.0f; float s3_3=0.0f; float s3_4=0.0f; float s3_5=0.0f; float s3_6=0.0f; float s3_7=0.0f;
  for (int k=0; k<K; k+=8) {
    const half8 a0 = vload8(0, p0+k);
    const half8 a1 = vload8(0, p1+k);
    const half8 a2 = vload8(0, p2+k);
    const half8 a3 = vload8(0, p3+k);
    const half8 b0 = vload8(0, q0+k);
    const half8 b1 = vload8(0, q1+k);
    const half8 b2 = vload8(0, q2+k);
    const half8 b3 = vload8(0, q3+k);
    const half8 b4 = vload8(0, q4+k);
    const half8 b5 = vload8(0, q5+k);
    const half8 b6 = vload8(0, q6+k);
    const half8 b7 = vload8(0, q7+k);
    s0_0 += (float)(dot(a0.lo, b0.lo) + dot(a0.hi, b0.hi)); s0_1 += (float)(dot(a0.lo, b1.lo) + dot(a0.hi, b1.hi)); s0_2 += (float)(dot(a0.lo, b2.lo) + dot(a0.hi, b2.hi)); s0_3 += (float)(dot(a0.lo, b3.lo) + dot(a0.hi, b3.hi)); s0_4 += (float)(dot(a0.lo, b4.lo) + dot(a0.hi, b4.hi)); s0_5 += (float)(dot(a0.lo, b5.lo) + dot(a0.hi, b5.hi)); s0_6 += (float)(dot(a0.lo, b6.lo) + dot(a0.hi, b6.hi)); s0_7 += (float)(dot(a0.lo, b7.lo) + dot(a0.hi, b7.hi));
    s1_0 += (float)(dot(a1.lo, b0.lo) + dot(a1.hi, b0.hi)); s1_1 += (float)(dot(a1.lo, b1.lo) + dot(a1.hi, b1.hi)); s1_2 += (float)(dot(a1.lo, b2.lo) + dot(a1.hi, b2.hi)); s1_3 += (float)(dot(a1.lo, b3.lo) + dot(a1.hi, b3.hi)); s1_4 += (float)(dot(a1.lo, b4.lo) + dot(a1.hi, b4.hi)); s1_5 += (float)(dot(a1.lo, b5.lo) + dot(a1.hi, b5.hi)); s1_6 += (float)(dot(a1.lo, b6.lo) + dot(a1.hi, b6.hi)); s1_7 += (float)(dot(a1.lo, b7.lo) + dot(a1.hi, b7.hi));
    s2_0 += (float)(dot(a2.lo, b0.lo) + dot(a2.hi, b0.hi)); s2_1 += (float)(dot(a2.lo, b1.lo) + dot(a2.hi, b1.hi)); s2_2 += (float)(dot(a2.lo, b2.lo) + dot(a2.hi, b2.hi)); s2_3 += (float)(dot(a2.lo, b3.lo) + dot(a2.hi, b3.hi)); s2_4 += (float)(dot(a2.lo, b4.lo) + dot(a2.hi, b4.hi)); s2_5 += (float)(dot(a2.lo, b5.lo) + dot(a2.hi, b5.hi)); s2_6 += (float)(dot(a2.lo, b6.lo) + dot(a2.hi, b6.hi)); s2_7 += (float)(dot(a2.lo, b7.lo) + dot(a2.hi, b7.hi));
    s3_0 += (float)(dot(a3.lo, b0.lo) + dot(a3.hi, b0.hi)); s3_1 += (float)(dot(a3.lo, b1.lo) + dot(a3.hi, b1.hi)); s3_2 += (float)(dot(a3.lo, b2.lo) + dot(a3.hi, b2.hi)); s3_3 += (float)(dot(a3.lo, b3.lo) + dot(a3.hi, b3.hi)); s3_4 += (float)(dot(a3.lo, b4.lo) + dot(a3.hi, b4.hi)); s3_5 += (float)(dot(a3.lo, b5.lo) + dot(a3.hi, b5.hi)); s3_6 += (float)(dot(a3.lo, b6.lo) + dot(a3.hi, b6.hi)); s3_7 += (float)(dot(a3.lo, b7.lo) + dot(a3.hi, b7.hi));
  }
  global float *Dh = D + (size_t)h*N*M;
  if (n0+0<N) { if (m0+0<M) Dh[(size_t)(n0+0)*M + m0+0] = s0_0; if (m0+1<M) Dh[(size_t)(n0+0)*M + m0+1] = s1_0; if (m0+2<M) Dh[(size_t)(n0+0)*M + m0+2] = s2_0; if (m0+3<M) Dh[(size_t)(n0+0)*M + m0+3] = s3_0; }
  if (n0+1<N) { if (m0+0<M) Dh[(size_t)(n0+1)*M + m0+0] = s0_1; if (m0+1<M) Dh[(size_t)(n0+1)*M + m0+1] = s1_1; if (m0+2<M) Dh[(size_t)(n0+1)*M + m0+2] = s2_1; if (m0+3<M) Dh[(size_t)(n0+1)*M + m0+3] = s3_1; }
  if (n0+2<N) { if (m0+0<M) Dh[(size_t)(n0+2)*M + m0+0] = s0_2; if (m0+1<M) Dh[(size_t)(n0+2)*M + m0+1] = s1_2; if (m0+2<M) Dh[(size_t)(n0+2)*M + m0+2] = s2_2; if (m0+3<M) Dh[(size_t)(n0+2)*M + m0+3] = s3_2; }
  if (n0+3<N) { if (m0+0<M) Dh[(size_t)(n0+3)*M + m0+0] = s0_3; if (m0+1<M) Dh[(size_t)(n0+3)*M + m0+1] = s1_3; if (m0+2<M) Dh[(size_t)(n0+3)*M + m0+2] = s2_3; if (m0+3<M) Dh[(size_t)(n0+3)*M + m0+3] = s3_3; }
  if (n0+4<N) { if (m0+0<M) Dh[(size_t)(n0+4)*M + m0+0] = s0_4; if (m0+1<M) Dh[(size_t)(n0+4)*M + m0+1] = s1_4; if (m0+2<M) Dh[(size_t)(n0+4)*M + m0+2] = s2_4; if (m0+3<M) Dh[(size_t)(n0+4)*M + m0+3] = s3_4; }
  if (n0+5<N) { if (m0+0<M) Dh[(size_t)(n0+5)*M + m0+0] = s0_5; if (m0+1<M) Dh[(size_t)(n0+5)*M + m0+1] = s1_5; if (m0+2<M) Dh[(size_t)(n0+5)*M + m0+2] = s2_5; if (m0+3<M) Dh[(size_t)(n0+5)*M + m0+3] = s3_5; }
  if (n0+6<N) { if (m0+0<M) Dh[(size_t)(n0+6)*M + m0+0] = s0_6; if (m0+1<M) Dh[(size_t)(n0+6)*M + m0+1] = s1_6; if (m0+2<M) Dh[(size_t)(n0+6)*M + m0+2] = s2_6; if (m0+3<M) Dh[(size_t)(n0+6)*M + m0+3] = s3_6; }
  if (n0+7<N) { if (m0+0<M) Dh[(size_t)(n0+7)*M + m0+0] = s0_7; if (m0+1<M) Dh[(size_t)(n0+7)*M + m0+1] = s1_7; if (m0+2<M) Dh[(size_t)(n0+7)*M + m0+2] = s2_7; if (m0+3<M) Dh[(size_t)(n0+7)*M + m0+3] = s3_7; }
}
kernel void cvt_h(global const float *x, global half *y, int n) { const int i = get_global_id(0)*8; if (i < n) vstore8(convert_half8(vload8(0, x+i)), 0, y+i); }
