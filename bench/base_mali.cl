#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define MR 2
#define MT 8
kernel void kernel_mul_mm_q8_0_f32_mali(global const char * qw, global const half * dw,
        global const char * src1, ulong off1, global char * dst, ulong offd, int M, int N, int K) {
    const int r0 = get_global_id(0) * MR;
    const int t0 = get_global_id(1) * MT;
    if (r0 >= M || t0 >= N) return;
    global const float * a = (global const float *)(src1 + off1);
    global float * d = (global float *)(dst + offd);
    const int nb = K / 32;
    float acc[MR][MT];
    for (int r = 0; r < MR; r++) for (int t = 0; t < MT; t++) acc[r][t] = 0.0f;
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < MR; r++) {
            const int rr = min(r0 + r, M - 1);
            global const char * p = qw + (size_t) rr * K + b * 32;
            const float16 wl = convert_float16(vload16(0, p)), wh = convert_float16(vload16(1, p));
            const float sw = vload_half(rr * nb + b, dw);
            for (int t = 0; t < MT; t++) {
                const int tt = min(t0 + t, N - 1);
                global const float * q = a + (size_t) tt * K + b * 32;
                const float16 m = wl * vload16(0, q) + wh * vload16(1, q);
                acc[r][t] += sw * (m.s0 + m.s1 + m.s2 + m.s3 + m.s4 + m.s5 + m.s6 + m.s7 +
                                   m.s8 + m.s9 + m.sa + m.sb + m.sc + m.sd + m.se + m.sf);
            }
        }
    }
    for (int t = 0; t < MT; t++) for (int r = 0; r < MR; r++)
        if (t0 + t < N && r0 + r < M) d[(size_t)(t0 + t) * M + r0 + r] = acc[r][t];
}
