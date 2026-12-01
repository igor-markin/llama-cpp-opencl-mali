// Mali-G76 microbenchmarks and Q8_0 GEMM variants.
// Build: gcc -O2 -o bench bench.c -lOpenCL -lm
// Run:   ./bench [dir-with-.cl]   (OCL_ICD_VENDORS must point at the Mali shim)
#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static cl_context ctx; static cl_command_queue q; static cl_device_id dev;
static const char *dir = ".";
#define CK(x) do { cl_int e_ = (x); if (e_) { fprintf(stderr, "ERR %d at %s:%d (%s)\n", e_, __FILE__, __LINE__, #x); exit(1);} } while (0)

static char *readf(const char *name) {
    char p[512]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); fread(b, 1, n, f); b[n] = 0; fclose(f); return b;
}
static cl_program build(const char *file, const char *opts) {
    char *src = readf(file); cl_int e;
    cl_program p = clCreateProgramWithSource(ctx, 1, (const char **)&src, NULL, &e); CK(e);
    e = clBuildProgram(p, 1, &dev, opts, NULL, NULL);
    if (e) {
        size_t n; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &n);
        char *log = malloc(n + 1); clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, n, log, NULL); log[n] = 0;
        fprintf(stderr, "build %s [%s] failed %d:\n%s\n", file, opts, e, log); free(src); return NULL;
    }
    free(src); return p;
}
static double run(cl_kernel k, int dim, const size_t *g, const size_t *l, int reps) {
    cl_event ev; cl_ulong a, b; double best = 1e30;
    for (int r = 0; r < reps; r++) {
        cl_int e = clEnqueueNDRangeKernel(q, k, dim, NULL, g, l, 0, NULL, &ev);
        if (e) { fprintf(stderr, "enqueue err %d\n", e); return -1; }
        CK(clWaitForEvents(1, &ev));
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof a, &a, NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof b, &b, NULL);
        clReleaseEvent(ev);
        double t = (b - a) * 1e-9; if (r > 0 && t < best) best = t; // first run = warmup
    }
    return best;
}
static cl_mem buf(size_t n, void *host) {
    cl_int e; cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE | (host ? CL_MEM_COPY_HOST_PTR : 0), n, host, &e); CK(e); return m;
}
static uint16_t f2h(float f) { // round-to-nearest fp16
    union { float f; uint32_t u; } v = { f }; uint32_t x = v.u, s = (x >> 16) & 0x8000; int ex = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (ex <= 0) return s; if (ex >= 31) return s | 0x7c00;
    uint32_t h = s | (ex << 10) | (m >> 13); if (m & 0x1000) h++; return h;
}
static float h2f(uint16_t h) {
    uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff; union { uint32_t u; float f; } v;
    if (!e) { v.f = m / 16777216.0f; v.u |= s; return v.f; }
    v.u = s | ((e - 15 + 127) << 23) | (m << 13); return v.f;
}
static float frand(void) { return (float)rand() / RAND_MAX * 2 - 1; }

static void info(void) {
    char s[8192]; cl_uint u; size_t z; cl_ulong ul;
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof s, s, NULL); printf("device: %s\n", s);
    clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof s, s, NULL); printf("version: %s\n", s);
    clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof s, s, NULL); printf("driver: %s\n", s);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof u, &u, NULL); printf("compute units: %u\n", u);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof u, &u, NULL); printf("max clock MHz: %u\n", u);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof z, &z, NULL); printf("max wg: %zu\n", z);
    clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof ul, &ul, NULL); printf("global cache: %llu\n", (unsigned long long)ul);
    clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_TYPE, sizeof u, &u, NULL); printf("local mem type: %s\n", u == CL_LOCAL ? "dedicated" : "global");
    clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof s, s, NULL); printf("extensions: %s\n", s);
}

static void peaks(void) {
    cl_program p = build("mali.cl", "-cl-fast-relaxed-math"); if (!p) return;
    cl_int e; size_t G = 4 * 3 * 8 * 64 * 4, L = 64; int it = 4096;
    cl_mem o = buf(G * 4, NULL);
    cl_program p16 = build("mali_f16.cl", "-cl-fast-relaxed-math");
    const char *names[] = { "peak_f32", "peak_f16", "peak_dot" }; double ops[] = { 64.0, 64.0, 64.0 };
    for (int i = 0; i < 3; i++) {
        if (i == 1 && !p16) continue;
        cl_kernel k = clCreateKernel(i == 1 ? p16 : p, names[i], &e); if (e) { printf("%s: create err %d\n", names[i], e); continue; }
        clSetKernelArg(k, 0, sizeof o, &o); clSetKernelArg(k, 1, sizeof it, &it);
        double t = run(k, 1, &G, &L, 4);
        printf("%s: %.1f G ops/s\n", names[i], G * ops[i] * it / t * 1e-9);
        clReleaseKernel(k);
    }
    size_t n = 64 << 20; cl_mem in = buf(n, NULL); int n4 = n / 16; size_t Gb = 4 * 384 * 4, Lb = 64;
    cl_mem ob = buf(Gb * 4, NULL);
    { float *z = calloc(1, n); CK(clEnqueueWriteBuffer(q, in, 1, 0, n, z, 0, NULL, NULL)); free(z); }
    cl_kernel k = clCreateKernel(p, "bw_read", &e); CK(e);
    clSetKernelArg(k, 0, sizeof in, &in); clSetKernelArg(k, 1, sizeof ob, &ob); clSetKernelArg(k, 2, sizeof n4, &n4);
    double t = run(k, 1, &Gb, &Lb, 4); printf("bw_read: %.1f GB/s\n", n / t * 1e-9);
    clReleaseKernel(k); clReleaseMemObject(in); clReleaseMemObject(ob); clReleaseMemObject(o); clReleaseProgram(p);
}

// one GEMM problem: W[M][K] q8_0 (int8 + half scale per 32), X[N][K] f32
typedef struct { int M, N, K; int8_t *W; uint16_t *wd; float *X; float *ref; int8_t *Xq; float *xd; float *refq; } prob;

static void mkprob(prob *P, int M, int N, int K) {
    P->M = M; P->N = N; P->K = K; int KB = K / 32;
    P->W = malloc((size_t)M * K); P->wd = malloc((size_t)M * KB * 2); P->X = malloc((size_t)N * K * 4);
    P->Xq = malloc((size_t)N * K); P->xd = malloc((size_t)N * KB * 4);
    for (size_t i = 0; i < (size_t)M * K; i++) P->W[i] = (int8_t)(rand() % 255 - 127);
    for (size_t i = 0; i < (size_t)M * KB; i++) P->wd[i] = f2h(0.001f + 0.01f * fabsf(frand()));
    for (size_t i = 0; i < (size_t)N * K; i++) P->X[i] = frand() * (i % 97 == 0 ? 20 : 1);
    for (int n = 0; n < N; n++) for (int b = 0; b < KB; b++) { // CPU quantization, same rule as quant_q8
        float a = 0; for (int i = 0; i < 32; i++) a = fmaxf(a, fabsf(P->X[(size_t)n * K + b * 32 + i]));
        float d = a / 127, id = d > 0 ? 1 / d : 0; P->xd[(size_t)n * KB + b] = d;
        for (int i = 0; i < 32; i++) P->Xq[(size_t)n * K + b * 32 + i] = (int8_t)lrintf(P->X[(size_t)n * K + b * 32 + i] * id);
    }
    P->ref = malloc((size_t)N * M * 4); P->refq = malloc((size_t)N * M * 4);
    for (int n = 0; n < N; n++) for (int m = 0; m < M; m++) {
        double s = 0, sq = 0;
        for (int b = 0; b < KB; b++) {
            double d = h2f(P->wd[(size_t)m * KB + b]); long iq = 0; double sf = 0;
            for (int i = 0; i < 32; i++) {
                int8_t w = P->W[(size_t)m * K + b * 32 + i];
                sf += w * (double)P->X[(size_t)n * K + b * 32 + i]; iq += w * P->Xq[(size_t)n * K + b * 32 + i];
            }
            s += d * sf; sq += d * P->xd[(size_t)n * KB + b] * iq;
        }
        P->ref[(size_t)n * M + m] = s; P->refq[(size_t)n * M + m] = sq;
    }
}
static double relerr(const float *a, const float *r, size_t n) {
    double e = 0, s = 0; for (size_t i = 0; i < n; i++) { e += (a[i] - r[i]) * (double)(a[i] - r[i]); s += r[i] * (double)r[i]; }
    return sqrt(e / s);
}

static void gemms(void) {
    int shapes[][2] = { { 1024, 1024 }, { 2048, 1024 }, { 3072, 1024 }, { 1024, 3072 } };
    int Ns[] = { 16, 128, 512 };
    int cfg[][2] = { { 2, 8 }, { 4, 4 }, { 4, 8 }, { 8, 4 }, { 8, 8 }, { 2, 16 } };
    const int NC = sizeof cfg / sizeof cfg[0];
    cl_program pi8[16], pf16[16]; cl_int e;
    for (int c = 0; c < NC; c++) {
        char o[128]; snprintf(o, sizeof o, "-cl-fast-relaxed-math -DRM=%d -DRN=%d", cfg[c][0], cfg[c][1]);
        pi8[c] = build("mali.cl", o); pf16[c] = build("mali_f16.cl", o);
    }
    cl_program pb = build("base_mali.cl", "");
    cl_program pu = build("upstream_q8.cl", "");
    for (int s = 0; s < 4; s++) for (int ni = 0; ni < 3; ni++) {
        prob P; mkprob(&P, shapes[s][0], Ns[ni], shapes[s][1]);
        int M = P.M, N = P.N, K = P.K, KB = K / 32; double flop = 2.0 * M * N * K;
        printf("\n== M=%d N=%d K=%d ==\n", M, N, K);
        cl_mem W = buf((size_t)M * K, P.W), wd = buf((size_t)M * KB * 2, P.wd), X = buf((size_t)N * K * 4, P.X);
        cl_mem Xq = buf((size_t)N * K, NULL), xd = buf((size_t)N * KB * 4, NULL), D = buf((size_t)N * M * 4, NULL);
        uint16_t *Xh = malloc((size_t)N * K * 2); for (size_t i = 0; i < (size_t)N * K; i++) Xh[i] = f2h(P.X[i]);
        cl_mem XH = buf((size_t)N * K * 2, Xh);
        float *out = malloc((size_t)N * M * 4);
        // baseline: current patch kernel (fp32, 2x8)
        if (pb) {
            cl_kernel k = clCreateKernel(pb, "kernel_mul_mm_q8_0_f32_mali", &e); CK(e); cl_ulong z = 0;
            clSetKernelArg(k, 0, sizeof W, &W); clSetKernelArg(k, 1, sizeof wd, &wd); clSetKernelArg(k, 2, sizeof X, &X);
            clSetKernelArg(k, 3, sizeof z, &z); clSetKernelArg(k, 4, sizeof D, &D); clSetKernelArg(k, 5, sizeof z, &z);
            clSetKernelArg(k, 6, 4, &M); clSetKernelArg(k, 7, 4, &N); clSetKernelArg(k, 8, 4, &K);
            size_t g[] = { (M + 1) / 2, (N + 7) / 8 }; double t = run(k, 2, g, NULL, 4);
            CK(clEnqueueReadBuffer(q, D, 1, 0, (size_t)N * M * 4, out, 0, NULL, NULL));
            printf("base f32 2x8      : %7.2f ms %6.1f GOPS err %.2e\n", t * 1e3, flop / t * 1e-9, relerr(out, P.ref, (size_t)N * M));
            clReleaseKernel(k);
        }
        // upstream tiled local-memory kernel
        if (pu && N >= 32) {
            cl_kernel k = clCreateKernel(pu, "kernel_mul_mm_q8_0_f32_l4_lm", &e); CK(e); cl_ulong z = 0; int one = 1, zero = 0;
            int bsa = K * M, bsb = K * N, bsd = M * N;
            int a = 0; clSetKernelArg(k, a++, sizeof W, &W); clSetKernelArg(k, a++, sizeof wd, &wd); clSetKernelArg(k, a++, sizeof X, &X);
            clSetKernelArg(k, a++, 8, &z); clSetKernelArg(k, a++, sizeof D, &D); clSetKernelArg(k, a++, 8, &z);
            clSetKernelArg(k, a++, 4, &K); clSetKernelArg(k, a++, 4, &M); clSetKernelArg(k, a++, 4, &one); clSetKernelArg(k, a++, 4, &N);
            clSetKernelArg(k, a++, 4, &one); clSetKernelArg(k, a++, 4, &K); clSetKernelArg(k, a++, 4, &K); clSetKernelArg(k, a++, 4, &M);
            clSetKernelArg(k, a++, 4, &bsa); clSetKernelArg(k, a++, 4, &bsb); clSetKernelArg(k, a++, 4, &bsd);
            clSetKernelArg(k, a++, 4, &one); clSetKernelArg(k, a++, 4, &one); (void)zero;
            size_t g[] = { (size_t)((M + 63) / 64) * 128, (size_t)(N + 63) / 64, 1 }, l[] = { 128, 1, 1 };
            double t = run(k, 3, g, l, 3);
            if (t > 0) {
                CK(clEnqueueReadBuffer(q, D, 1, 0, (size_t)N * M * 4, out, 0, NULL, NULL));
                printf("upstream l4_lm    : %7.2f ms %6.1f GOPS err %.2e\n", t * 1e3, flop / t * 1e-9, relerr(out, P.ref, (size_t)N * M));
            }
            clReleaseKernel(k);
        }
        // activation quantization cost
        double tq = 0;
        if (pi8[0]) {
            cl_kernel k = clCreateKernel(pi8[0], "quant_q8", &e); CK(e);
            clSetKernelArg(k, 0, sizeof X, &X); clSetKernelArg(k, 1, sizeof Xq, &Xq); clSetKernelArg(k, 2, sizeof xd, &xd); clSetKernelArg(k, 3, 4, &K);
            size_t g[] = { KB, N }; tq = run(k, 2, g, NULL, 4);
            printf("quant_q8          : %7.3f ms\n", tq * 1e3);
            clReleaseKernel(k);
        }
        for (int c = 0; c < NC; c++) {
            if (!pi8[c]) continue;
            int RMv = cfg[c][0], RNv = cfg[c][1];
            size_t g[] = { (M + RMv - 1) / RMv, (N + RNv - 1) / RNv };
            cl_kernel k = clCreateKernel(pi8[c], "gemm_q8_i8", &e); CK(e);
            clSetKernelArg(k, 0, sizeof W, &W); clSetKernelArg(k, 1, sizeof wd, &wd); clSetKernelArg(k, 2, sizeof Xq, &Xq);
            clSetKernelArg(k, 3, sizeof xd, &xd); clSetKernelArg(k, 4, sizeof D, &D);
            clSetKernelArg(k, 5, 4, &M); clSetKernelArg(k, 6, 4, &N); clSetKernelArg(k, 7, 4, &K);
            double t = run(k, 2, g, NULL, 4);
            CK(clEnqueueReadBuffer(q, D, 1, 0, (size_t)N * M * 4, out, 0, NULL, NULL));
            printf("i8  %dx%-2d          : %7.2f ms %6.1f GOPS (with quant %6.1f) err_vs_q %.2e err_vs_f32 %.2e\n", RMv, RNv, t * 1e3,
                   flop / t * 1e-9, flop / (t + tq) * 1e-9, relerr(out, P.refq, (size_t)N * M), relerr(out, P.ref, (size_t)N * M));
            clReleaseKernel(k);
            if (!pf16[c]) continue;
            k = clCreateKernel(pf16[c], "gemm_q8_f16", &e); CK(e);
            clSetKernelArg(k, 0, sizeof W, &W); clSetKernelArg(k, 1, sizeof wd, &wd); clSetKernelArg(k, 2, sizeof XH, &XH);
            clSetKernelArg(k, 3, sizeof D, &D); clSetKernelArg(k, 4, 4, &M); clSetKernelArg(k, 5, 4, &N); clSetKernelArg(k, 6, 4, &K);
            t = run(k, 2, g, NULL, 4);
            CK(clEnqueueReadBuffer(q, D, 1, 0, (size_t)N * M * 4, out, 0, NULL, NULL));
            printf("f16 %dx%-2d          : %7.2f ms %6.1f GOPS err_vs_f32 %.2e\n", RMv, RNv, t * 1e3, flop / t * 1e-9, relerr(out, P.ref, (size_t)N * M));
            clReleaseKernel(k);
        }
        clReleaseMemObject(W); clReleaseMemObject(wd); clReleaseMemObject(X); clReleaseMemObject(Xq); clReleaseMemObject(xd);
        clReleaseMemObject(D); clReleaseMemObject(XH); free(Xh); free(out);
        free(P.W); free(P.wd); free(P.X); free(P.Xq); free(P.xd); free(P.ref); free(P.refq);
        fflush(stdout);
    }
}

static void round2(void) {
    int shapes[][3] = { { 3072, 1024, 512 }, { 1024, 3072, 512 }, { 2048, 1024, 128 }, { 1024, 1024, 16 } };
    int RMs[] = { 1, 2 }, RNs[] = { 8, 16, 32 };
    cl_int e;
    for (int s = 0; s < 4; s++) {
        prob P; mkprob(&P, shapes[s][0], shapes[s][2], shapes[s][1]);
        int M = P.M, N = P.N, K = P.K, KB = K / 32; double flop = 2.0 * M * N * K;
        printf("\n== round2 M=%d N=%d K=%d ==\n", M, N, K);
        uint16_t *Xh = malloc((size_t)N * K * 2); for (size_t i = 0; i < (size_t)N * K; i++) Xh[i] = f2h(P.X[i]);
        uint16_t *Wh = malloc((size_t)M * K * 2);
        for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) Wh[(size_t)m * K + k] = f2h(P.W[(size_t)m * K + k] * h2f(P.wd[(size_t)m * KB + k / 32]));
        cl_mem W = buf((size_t)M * K, P.W), wd = buf((size_t)M * KB * 2, P.wd), XH = buf((size_t)N * K * 2, Xh), WH = buf((size_t)M * K * 2, Wh);
        cl_mem Xq = buf((size_t)N * K, P.Xq), xd = buf((size_t)N * KB * 4, P.xd), D = buf((size_t)N * M * 4, NULL);
        float *out = malloc((size_t)N * M * 4);
        for (int a = 0; a < 2; a++) for (int b = 0; b < 3; b++) {
            int RMv = RMs[a], RNv = RNs[b];
            char o[128]; snprintf(o, sizeof o, "-cl-fast-relaxed-math -DRM=%d -DRN=%d", RMv, RNv);
            cl_program p = build("mali2.cl", o); if (!p) continue;
            const char *names[] = { "f16_hred", "f16_hacc", "f16_prew", "i8_int", "f16_prew_h8acc" };
            for (int kidx = 0; kidx < 5; kidx++) {
                if (kidx == 4 && RMv != 1) continue;
                cl_kernel k = clCreateKernel(p, names[kidx], &e); if (e) { printf("%s create err %d\n", names[kidx], e); continue; }
                int ai = 0;
                if (kidx == 0 || kidx == 1) { clSetKernelArg(k, ai++, sizeof W, &W); clSetKernelArg(k, ai++, sizeof wd, &wd); clSetKernelArg(k, ai++, sizeof XH, &XH); }
                else if (kidx == 2 || kidx == 4) { clSetKernelArg(k, ai++, sizeof WH, &WH); clSetKernelArg(k, ai++, sizeof XH, &XH); }
                else { clSetKernelArg(k, ai++, sizeof W, &W); clSetKernelArg(k, ai++, sizeof wd, &wd); clSetKernelArg(k, ai++, sizeof Xq, &Xq); clSetKernelArg(k, ai++, sizeof xd, &xd); }
                clSetKernelArg(k, ai++, sizeof D, &D); clSetKernelArg(k, ai++, 4, &M); clSetKernelArg(k, ai++, 4, &N); clSetKernelArg(k, ai++, 4, &K);
                size_t g[] = { (size_t)(M + RMv - 1) / RMv, (size_t)(N + RNv - 1) / RNv };
                double t = run(k, 2, g, NULL, 4);
                if (t > 0) {
                    CK(clEnqueueReadBuffer(q, D, 1, 0, (size_t)N * M * 4, out, 0, NULL, NULL));
                    printf("%-15s %dx%-2d : %8.2f ms %6.1f GOPS err %.2e\n", names[kidx], RMv, RNv, t * 1e3, flop / t * 1e-9,
                           relerr(out, kidx == 3 ? P.refq : P.ref, (size_t)N * M));
                }
                // work-group sizes for the f16_hred kernel at 2x16 and 2x8
                if (kidx == 0 && RMv == 2 && (RNv == 16 || RNv == 8)) {
                    size_t ls[][2] = { { 4, 1 }, { 8, 1 }, { 16, 1 }, { 32, 1 }, { 64, 1 }, { 8, 2 }, { 4, 4 }, { 16, 4 } };
                    for (int li = 0; li < 8; li++) {
                        if (g[0] % ls[li][0] || g[1] % ls[li][1]) continue;
                        double tl = run(k, 2, g, ls[li], 4);
                        if (tl > 0) printf("   lws %2zux%-2zu        : %8.2f ms %6.1f GOPS\n", ls[li][0], ls[li][1], tl * 1e3, flop / tl * 1e-9);
                    }
                }
                clReleaseKernel(k); fflush(stdout);
            }
            clReleaseProgram(p);
        }
        clReleaseMemObject(W); clReleaseMemObject(wd); clReleaseMemObject(XH); clReleaseMemObject(WH); clReleaseMemObject(Xq);
        clReleaseMemObject(xd); clReleaseMemObject(D); free(out); free(Xh); free(Wh);
        free(P.W); free(P.wd); free(P.X); free(P.Xq); free(P.xd); free(P.ref); free(P.refq);
    }
}

static void round3(void) {
    int shapes[][3] = { { 3072, 1024, 512 }, { 2048, 1024, 128 }, { 1024, 1024, 16 } };
    cl_int e;
    cl_program p4 = build("mali4.cl", "-cl-fast-relaxed-math");
    for (int s = 0; s < 3; s++) {
        prob P; mkprob(&P, shapes[s][0], shapes[s][2], shapes[s][1]);
        int M = P.M, N = P.N, K = P.K, KB = K / 32; double flop = 2.0 * M * N * K;
        printf("\n== round3 M=%d N=%d K=%d ==\n", M, N, K);
        uint16_t *Xh = malloc((size_t)N * K * 2); for (size_t i = 0; i < (size_t)N * K; i++) Xh[i] = f2h(P.X[i]);
        uint16_t *Wh = malloc((size_t)M * K * 2);
        for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) Wh[(size_t)m * K + k] = f2h(P.W[(size_t)m * K + k] * h2f(P.wd[(size_t)m * KB + k / 32]));
        cl_mem W = buf((size_t)M * K, P.W), wd = buf((size_t)M * KB * 2, P.wd), XH = buf((size_t)N * K * 2, Xh), WH = buf((size_t)M * K * 2, Wh);
        cl_mem Xq = buf((size_t)N * K, P.Xq), xd = buf((size_t)N * KB * 4, P.xd), D = buf((size_t)N * M * 4, NULL);
        float *out = malloc((size_t)N * M * 4);
        int RMs[] = { 2, 4 }, RNs[] = { 4, 8, 16 };
        for (int a = 0; a < 2; a++) for (int b = 0; b < 3; b++) {
            int RMv = RMs[a], RNv = RNs[b];
            char o[128]; snprintf(o, sizeof o, "-cl-fast-relaxed-math -DRM=%d -DRN=%d", RMv, RNv);
            cl_program p = build("mali3.cl", o); if (!p) continue;
            const char *names[] = { "u_f16_hred", "u_i8_int" };
            for (int kidx = 0; kidx < 2; kidx++) {
                cl_kernel k = clCreateKernel(p, names[kidx], &e); if (e) { printf("%s create err %d\n", names[kidx], e); continue; }
                int ai = 0;
                if (kidx == 0) { clSetKernelArg(k, ai++, sizeof W, &W); clSetKernelArg(k, ai++, sizeof wd, &wd); clSetKernelArg(k, ai++, sizeof XH, &XH); }
                else { clSetKernelArg(k, ai++, sizeof W, &W); clSetKernelArg(k, ai++, sizeof wd, &wd); clSetKernelArg(k, ai++, sizeof Xq, &Xq); clSetKernelArg(k, ai++, sizeof xd, &xd); }
                clSetKernelArg(k, ai++, sizeof D, &D); clSetKernelArg(k, ai++, 4, &M); clSetKernelArg(k, ai++, 4, &N); clSetKernelArg(k, ai++, 4, &K);
                size_t g[] = { (size_t)(M + RMv - 1) / RMv, (size_t)(N + RNv - 1) / RNv };
                double t = run(k, 2, g, NULL, 4);
                if (t > 0) {
                    CK(clEnqueueReadBuffer(q, D, 1, 0, (size_t)N * M * 4, out, 0, NULL, NULL));
                    printf("%-12s %dx%-2d : %8.2f ms %6.1f GOPS err %.2e\n", names[kidx], RMv, RNv, t * 1e3, flop / t * 1e-9, relerr(out, kidx ? P.refq : P.ref, (size_t)N * M));
                }
                clReleaseKernel(k); fflush(stdout);
            }
            clReleaseProgram(p);
        }
        if (p4) {
            int cfg[][2] = { { 1, 8 }, { 2, 4 }, { 2, 8 }, { 4, 4 }, { 4, 2 }, { 1, 16 } };
            for (int c = 0; c < 6; c++) for (int f = 0; f < 2; f++) {
                char nm[64]; snprintf(nm, sizeof nm, "x_%s_%dx%d", f ? "f16" : "i8", cfg[c][0], cfg[c][1]);
                cl_kernel k = clCreateKernel(p4, nm, &e); if (e) { printf("%s create err %d\n", nm, e); continue; }
                int ai = 0;
                if (f) { clSetKernelArg(k, ai++, sizeof WH, &WH); clSetKernelArg(k, ai++, sizeof XH, &XH); }
                else { clSetKernelArg(k, ai++, sizeof W, &W); clSetKernelArg(k, ai++, sizeof wd, &wd); clSetKernelArg(k, ai++, sizeof Xq, &Xq); clSetKernelArg(k, ai++, sizeof xd, &xd); }
                clSetKernelArg(k, ai++, sizeof D, &D); clSetKernelArg(k, ai++, 4, &M); clSetKernelArg(k, ai++, 4, &N); clSetKernelArg(k, ai++, 4, &K);
                size_t g[] = { (size_t)(M + cfg[c][0] - 1) / cfg[c][0], (size_t)(N + cfg[c][1] - 1) / cfg[c][1] };
                double t = run(k, 2, g, NULL, 4);
                if (t > 0) {
                    CK(clEnqueueReadBuffer(q, D, 1, 0, (size_t)N * M * 4, out, 0, NULL, NULL));
                    printf("%-17s : %8.2f ms %6.1f GOPS err %.2e\n", nm, t * 1e3, flop / t * 1e-9, relerr(out, f ? P.ref : P.refq, (size_t)N * M));
                }
                size_t ls[][2] = { { 4, 1 }, { 4, 4 }, { 16, 1 }, { 1, 16 } };
                for (int li = 0; li < 4; li++) {
                    if (g[0] % ls[li][0] || g[1] % ls[li][1]) continue;
                    double tl = run(k, 2, g, ls[li], 3);
                    if (tl > 0) printf("   lws %2zux%-2zu        : %8.2f ms %6.1f GOPS\n", ls[li][0], ls[li][1], tl * 1e3, flop / tl * 1e-9);
                }
                clReleaseKernel(k); fflush(stdout);
            }
        }
        clReleaseMemObject(W); clReleaseMemObject(wd); clReleaseMemObject(XH); clReleaseMemObject(WH); clReleaseMemObject(Xq);
        clReleaseMemObject(xd); clReleaseMemObject(D); free(out); free(Xh); free(Wh);
        free(P.W); free(P.wd); free(P.X); free(P.Xq); free(P.xd); free(P.ref); free(P.refq);
    }
}

// round4: ACL-style reshaped weights (see gen_mali5.py)
static void round4(void) {
    int shapes[][3] = { { 3072, 1024, 512 }, { 1024, 3072, 512 }, { 2048, 1024, 128 }, { 1024, 1024, 16 }, { 3072, 1024, 94 } };
    int tiles[][2] = { { 4, 4 }, { 4, 2 }, { 2, 4 }, { 2, 8 }, { 8, 2 }, { 4, 1 } };
    int H0s[] = { 1, 2, 4 };
    cl_int e;
    for (int s = 0; s < 5; s++) {
        prob P; mkprob(&P, shapes[s][0], shapes[s][2], shapes[s][1]);
        int M = P.M, N = P.N, K = P.K, KB = K / 32, K16 = K / 16; double flop = 2.0 * M * N * K;
        printf("\n== round4 M=%d N=%d K=%d ==\n", M, N, K);
        cl_mem Xq = buf((size_t)N * K, P.Xq), xd = buf((size_t)N * KB * 4, P.xd), D = buf((size_t)N * M * 4, NULL);
        float *out = malloc((size_t)N * M * 4);
        int8_t *Wr = malloc((size_t)M * K + 64 * K); uint16_t *wdr = malloc((size_t)(M + 8) * KB * 2);
        double best = 0; char bestn[96] = "";
        for (int ti = 0; ti < 6; ti++) for (int hi = 0; hi < 3; hi++) {
            int RW = tiles[ti][0], RT = tiles[ti][1], H0 = H0s[hi];
            int G = M / RW; if (G % H0) continue;
            for (int g = 0; g < G; g++) for (int k16 = 0; k16 < K16; k16++) for (int r = 0; r < RW; r++)
                memcpy(Wr + ((((size_t)(g / H0) * K16 + k16) * RW + r) * H0 + g % H0) * 16, P.W + (size_t)(g * RW + r) * K + k16 * 16, 16);
            for (int g = 0; g < G; g++) for (int kb = 0; kb < KB; kb++) for (int r = 0; r < RW; r++)
                wdr[((size_t)g * KB + kb) * RW + r] = P.wd[(size_t)(g * RW + r) * KB + kb];
            cl_mem W = buf((size_t)M * K, Wr), WD = buf((size_t)M * KB * 2, wdr);
            char o[128]; snprintf(o, sizeof o, "-cl-fast-relaxed-math -DH0=%d", H0);
            cl_program p = build("mali5.cl", o);
            char nm[64]; snprintf(nm, sizeof nm, "r_i8_%dx%d", RW, RT);
            cl_kernel k = p ? clCreateKernel(p, nm, &e) : NULL;
            if (k && !e) {
                int ai = 0;
                clSetKernelArg(k, ai++, sizeof W, &W); clSetKernelArg(k, ai++, sizeof WD, &WD); clSetKernelArg(k, ai++, sizeof Xq, &Xq); clSetKernelArg(k, ai++, sizeof xd, &xd);
                clSetKernelArg(k, ai++, sizeof D, &D); clSetKernelArg(k, ai++, 4, &M); clSetKernelArg(k, ai++, 4, &N); clSetKernelArg(k, ai++, 4, &K);
                size_t ls[][2] = { { 0, 0 }, { 4, 4 }, { 8, 4 }, { 4, 8 }, { 16, 2 }, { 2, 16 }, { 8, 8 }, { 16, 4 }, { 32, 1 } };
                for (int li = 0; li < 9; li++) {
                    size_t g2[2] = { (size_t)G, (size_t)(N + RT - 1) / RT };
                    if (li) { g2[0] = (g2[0] + ls[li][0] - 1) / ls[li][0] * ls[li][0]; g2[1] = (g2[1] + ls[li][1] - 1) / ls[li][1] * ls[li][1]; }
                    double t = run(k, 2, g2, li ? ls[li] : NULL, 6);
                    if (t <= 0) continue;
                    double err = 0;
                    if (li == 0) { CK(clEnqueueReadBuffer(q, D, 1, 0, (size_t)N * M * 4, out, 0, NULL, NULL)); err = relerr(out, P.refq, (size_t)N * M); }
                    double gops = flop / t * 1e-9;
                    printf("%-9s H0=%d lws %2zux%-2zu : %7.2f ms %6.1f GOPS%s", nm, H0, ls[li][0], ls[li][1], t * 1e3, gops, li ? "\n" : "");
                    if (li == 0) printf(" err %.2e\n", err);
                    if (gops > best) { best = gops; snprintf(bestn, sizeof bestn, "%s H0=%d lws %zux%zu", nm, H0, ls[li][0], ls[li][1]); }
                }
                clReleaseKernel(k);
            } else printf("%s H0=%d: build/create failed\n", nm, H0);
            if (p) clReleaseProgram(p);
            clReleaseMemObject(W); clReleaseMemObject(WD); fflush(stdout);
        }
        printf("BEST M=%d N=%d K=%d: %s %.1f GOPS\n", M, N, K, bestn, best);
        clReleaseMemObject(Xq); clReleaseMemObject(xd); clReleaseMemObject(D); free(out); free(Wr); free(wdr);
        free(P.W); free(P.wd); free(P.X); free(P.Xq); free(P.xd); free(P.ref); free(P.refq);
    }
}

// round5: attention products (see gen_mali6.py)
static void round5(void) {
    int shapes[][5] = { { 128, 512, 512, 16, 2 }, { 512, 128, 512, 16, 2 }, { 128, 32, 32, 16, 2 }, { 32, 128, 32, 16, 2 } }; // K M N H r2
    const char *snames[] = { "KQ n=512", "KQV n=512", "KQ n=32", "KQV n=32" };
    int tiles[][2] = { { 4, 4 }, { 4, 2 }, { 2, 4 }, { 8, 2 }, { 2, 8 }, { 4, 8 } };
    const char *vars[] = { "f", "hb", "hh" };
    cl_int e;
    cl_program p = build("mali6.cl", "-cl-fast-relaxed-math");
    if (!p) return;
    for (int s = 0; s < 4; s++) {
        int K = shapes[s][0], M = shapes[s][1], N = shapes[s][2], H = shapes[s][3], r2 = shapes[s][4];
        double flop = 2.0 * K * M * N * H;
        printf("\n== round5 %s: K=%d M=%d N=%d heads=%d ==\n", snames[s], K, M, N, H);
        size_t na = (size_t)(H / r2) * M * K, nb = (size_t)H * N * K, nd = (size_t)H * N * M;
        uint16_t *Ah = malloc(na * 2); float *Af = malloc(na * 4); float *B = malloc(nb * 4); uint16_t *Bh = malloc(nb * 2);
        for (size_t i = 0; i < na; i++) { Ah[i] = f2h(frand() * 2); Af[i] = h2f(Ah[i]); }
        for (size_t i = 0; i < nb; i++) { B[i] = frand() * 2; Bh[i] = f2h(B[i]); }
        float *ref = malloc(nd * 4), *out = malloc(nd * 4);
        for (int h = 0; h < H; h++) for (int n = 0; n < N; n++) for (int m = 0; m < M; m++) {
            double acc = 0; const float *a = Af + ((size_t)(h / r2) * M + m) * K, *b = B + ((size_t)h * N + n) * K;
            for (int k = 0; k < K; k++) acc += (double)a[k] * b[k];
            ref[((size_t)h * N + n) * M + m] = acc;
        }
        cl_mem dA = buf(na * 2, Ah), dB = buf(nb * 4, B), dBh = buf(nb * 2, Bh), dD = buf(nd * 4, NULL);
        { // conversion cost
            cl_kernel k = clCreateKernel(p, "cvt_h", &e); int n = (int)nb;
            clSetKernelArg(k, 0, sizeof dB, &dB); clSetKernelArg(k, 1, sizeof dBh, &dBh); clSetKernelArg(k, 2, 4, &n);
            size_t g = (nb + 7) / 8; double t = run(k, 1, &g, NULL, 6);
            printf("cvt_h (B f32->f16)            : %7.3f ms\n", t * 1e3); clReleaseKernel(k);
        }
        double best = 0; char bestn[96] = "";
        for (int v = 0; v < 3; v++) for (int ti = 0; ti < 6; ti++) {
            int TM = tiles[ti][0], TN = tiles[ti][1];
            char nm[64]; snprintf(nm, sizeof nm, "a_%s_%dx%d", vars[v], TM, TN);
            cl_kernel k = clCreateKernel(p, nm, &e); if (e) { printf("%s create err %d\n", nm, e); continue; }
            cl_mem bb = v == 2 ? dBh : dB;
            clSetKernelArg(k, 0, sizeof dA, &dA); clSetKernelArg(k, 1, sizeof bb, &bb); clSetKernelArg(k, 2, sizeof dD, &dD);
            clSetKernelArg(k, 3, 4, &K); clSetKernelArg(k, 4, 4, &M); clSetKernelArg(k, 5, 4, &N); clSetKernelArg(k, 6, 4, &r2);
            size_t ls[][3] = { { 0, 0, 0 }, { 4, 4, 1 }, { 2, 16, 1 }, { 8, 8, 1 }, { 16, 2, 1 }, { 8, 4, 1 }, { 4, 16, 1 } };
            for (int li = 0; li < 7; li++) {
                size_t g[3] = { (size_t)(M + TM - 1) / TM, (size_t)(N + TN - 1) / TN, (size_t)H };
                if (li) { g[0] = (g[0] + ls[li][0] - 1) / ls[li][0] * ls[li][0]; g[1] = (g[1] + ls[li][1] - 1) / ls[li][1] * ls[li][1]; }
                double t = run(k, 3, g, li ? ls[li] : NULL, 6);
                if (t <= 0) continue;
                double gops = flop / t * 1e-9;
                printf("%-10s lws %2zux%-2zu : %7.3f ms %6.1f GOPS", nm, ls[li][0], ls[li][1], t * 1e3, gops);
                if (li == 0) { CK(clEnqueueReadBuffer(q, dD, 1, 0, nd * 4, out, 0, NULL, NULL)); printf(" err %.2e", relerr(out, ref, nd)); }
                printf("\n");
                if (gops > best) { best = gops; snprintf(bestn, sizeof bestn, "%s lws %zux%zu", nm, ls[li][0], ls[li][1]); }
            }
            clReleaseKernel(k); fflush(stdout);
        }
        printf("BEST %s: %s %.1f GOPS\n", snames[s], bestn, best);
        clReleaseMemObject(dA); clReleaseMemObject(dB); clReleaseMemObject(dBh); clReleaseMemObject(dD);
        free(Ah); free(Af); free(B); free(Bh); free(ref); free(out);
    }
    clReleaseProgram(p);
}

int main(int argc, char **argv) {
    if (argc > 1) dir = argv[1];
    const char *what = argc > 2 ? argv[2] : "all";
    cl_platform_id pl; CK(clGetPlatformIDs(1, &pl, NULL));
    CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_ALL, 1, &dev, NULL));
    cl_int e; ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &e); CK(e);
    q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &e); CK(e);
    srand(1);
    info();
    if (!strcmp(what, "all") || !strcmp(what, "peaks")) peaks();
    if (!strcmp(what, "all") || !strcmp(what, "gemm")) gemms();
    if (!strcmp(what, "round2")) round2();
    if (!strcmp(what, "round3")) round3();
    if (!strcmp(what, "round4")) round4();
    if (!strcmp(what, "round5")) round5();
    return 0;
}
