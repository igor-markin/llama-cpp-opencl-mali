// Q8_0 matrix-multiply microbenchmark for Mali: mmbench file.cl M N K R T [reps]
// Prints time and GOPS for mm_q8_dot and mm_q8_sg (with activation quantization) and mm_q8_f32,
// and checks the result against a CPU reference. Env RG sets the rows per work-group for mm_q8_sg.
// SPDX-License-Identifier: MIT
#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define CK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { fprintf(stderr, "%s: %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static unsigned short f2h(float f) {   // float -> half (round to nearest, no NaN/inf handling)
    unsigned int x; memcpy(&x, &f, 4);
    unsigned int s = (x >> 16) & 0x8000; int e = ((x >> 23) & 0xff) - 127 + 15; unsigned int m = x & 0x7fffff;
    if (e <= 0) return s; if (e >= 31) return s | 0x7c00;
    unsigned int h = s | (e << 10) | (m >> 13); if (m & 0x1000) h++; return h;
}
static float h2f(unsigned short h) {
    unsigned int s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
    if (!e) x = s; else x = s | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f;
}

int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "mmbench file.cl M N K R T [reps]\n"); return 2; }
    const int M = atoi(argv[2]), N = atoi(argv[3]), K = atoi(argv[4]), R = atoi(argv[5]), T = atoi(argv[6]);
    const int reps = argc > 7 ? atoi(argv[7]) : 5, nb = K / 32;
    FILE * f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    char * src = malloc(n + 1); fread(src, 1, n, f); src[n] = 0; fclose(f);

    cl_platform_id pl; cl_device_id dev; CK(clGetPlatformIDs(1, &pl, NULL)); CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
    cl_int err; cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CK(err);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err); CK(err);
    cl_program prog = clCreateProgramWithSource(ctx, 1, (const char **) &src, NULL, &err); CK(err);
    char opts[160]; snprintf(opts, sizeof opts, "-cl-std=CL2.0 -cl-mad-enable -DR=%d -DT=%d -DRG=%d", R, T, getenv("RG") ? atoi(getenv("RG")) : 8);
    if (clBuildProgram(prog, 1, &dev, opts, NULL, NULL) != CL_SUCCESS) {
        char log[16384]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); fprintf(stderr, "%s\n", log); return 1;
    }
    cl_kernel kd = clCreateKernel(prog, "mm_q8_dot", &err); CK(err);
    cl_kernel kf = clCreateKernel(prog, "mm_q8_f32", &err); CK(err);
    cl_kernel kq = clCreateKernel(prog, "quant_q8", &err); CK(err);
    cl_kernel ksg = clCreateKernel(prog, "mm_q8_sg", &err); CK(err);
    const int RG = getenv("RG") ? atoi(getenv("RG")) : 8;

    signed char * qw = malloc((size_t) M * K); unsigned short * dw = malloc((size_t) M * nb * 2);
    float * a = malloc((size_t) N * K * 4); float * ref = malloc((size_t) N * M * 4); float * out = malloc((size_t) N * M * 4);
    srand(1);
    for (size_t i = 0; i < (size_t) M * K; i++) qw[i] = (signed char)(rand() % 255 - 127);
    for (size_t i = 0; i < (size_t) M * nb; i++) dw[i] = f2h(0.0005f + (rand() % 1000) * 1e-6f);
    for (size_t i = 0; i < (size_t) N * K; i++) a[i] = ((rand() % 2001) - 1000) * 1e-3f;
    for (int t = 0; t < N; t++) for (int r = 0; r < M; r++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double) qw[(size_t) r * K + k] * h2f(dw[(size_t) r * nb + k / 32]) * a[(size_t) t * K + k];
        ref[(size_t) t * M + r] = (float) s;
    }
    cl_mem bqw = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t) M * K, qw, &err); CK(err);
    cl_mem bdw = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t) M * nb * 2, dw, &err); CK(err);
    cl_mem ba = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t) N * K * 4, a, &err); CK(err);
    cl_mem bqa = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t) N * K, NULL, &err); CK(err);
    cl_mem bda = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t) N * nb * 2, NULL, &err); CK(err);
    cl_mem bd = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t) N * M * 4, NULL, &err); CK(err);

    size_t gq = (size_t) N * nb;
    CK(clSetKernelArg(kq, 0, sizeof(cl_mem), &ba)); CK(clSetKernelArg(kq, 1, sizeof(cl_mem), &bqa));
    CK(clSetKernelArg(kq, 2, sizeof(cl_mem), &bda)); CK(clSetKernelArg(kq, 3, sizeof(int), &K));
    size_t g[2] = { (size_t)((M + R - 1) / R), (size_t)((N + T - 1) / T) };
    cl_kernel ks[3] = { kd, kf, ksg }; const char * nm[3] = { "mm_q8_dot (+quant)", "mm_q8_f32", "mm_q8_sg (+quant)" };
    for (int v = 0; v < 3; v++) {
        cl_kernel k = ks[v];
        CK(clSetKernelArg(k, 0, sizeof(cl_mem), &bqw)); CK(clSetKernelArg(k, 1, sizeof(cl_mem), &bdw));
        CK(clSetKernelArg(k, 2, sizeof(cl_mem), v == 1 ? &ba : &bqa)); CK(clSetKernelArg(k, 3, sizeof(cl_mem), v == 1 ? &bdw : &bda));
        CK(clSetKernelArg(k, 4, sizeof(cl_mem), &bd));
        CK(clSetKernelArg(k, 5, sizeof(int), &M)); CK(clSetKernelArg(k, 6, sizeof(int), &N)); CK(clSetKernelArg(k, 7, sizeof(int), &K));
        double best = 1e9;
        for (int i = 0; i < reps + 1; i++) {
            double t0 = now();
            if (v != 1) CK(clEnqueueNDRangeKernel(q, kq, 1, NULL, &gq, NULL, 0, NULL, NULL));
            if (v == 2) {
                size_t g3[3] = { 8, (size_t)((M + RG - 1) / RG) * RG, (size_t)((N + T - 1) / T) }, l3[3] = { 8, (size_t) RG, 1 };
                CK(clEnqueueNDRangeKernel(q, k, 3, NULL, g3, l3, 0, NULL, NULL));
            } else CK(clEnqueueNDRangeKernel(q, k, 2, NULL, g, NULL, 0, NULL, NULL));
            CK(clFinish(q));
            double t = now() - t0; if (i && t < best) best = t;
        }
        CK(clEnqueueReadBuffer(q, bd, CL_TRUE, 0, (size_t) N * M * 4, out, 0, NULL, NULL));
        double num = 0, den = 0, dot = 0, n2 = 0;
        for (size_t i = 0; i < (size_t) N * M; i++) { num += (out[i] - ref[i]) * (double)(out[i] - ref[i]); den += ref[i] * (double) ref[i]; }
        for (int t = 0; t < N; t++) { double d = 0, x = 0, y = 0; for (int r = 0; r < M; r++) { double o = out[(size_t)t*M+r], e = ref[(size_t)t*M+r]; d += o*e; x += o*o; y += e*e; } dot += d / sqrt(x*y); n2++; }
        printf("%-20s M=%d N=%d K=%d R=%d T=%d: %.2f ms, %.1f GOPS, rel. error %.2e, mean cosine per token %.6f\n",
               nm[v], M, N, K, R, T, best * 1e3, 2.0 * M * N * K / best / 1e9, sqrt(num / den), dot / n2);
    }
    return 0;
}
