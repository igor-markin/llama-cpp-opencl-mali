// Reference: how fast ARM Compute Library's own OpenCL GEMMs run on this Mali.
// Times CLGEMM (f32, f16) and CLGEMMLowpMatrixMultiplyCore (int8 -> int32) on
// Qwen3-Embedding-0.6B shapes. dst[N x M] = X[N x K] * W^T  (W given as [K x M]).
//
// Build (prebuilt ACL release, aarch64 linux, with OpenCL):
//   g++ -O2 -std=c++17 acl_gemm.cpp -I$ACL -I$ACL/include -L$ACL/lib -larm_compute -o acl_gemm
//   (older releases also need -larm_compute_core)
// Run:
//   LD_LIBRARY_PATH=$ACL/lib OCL_ICD_VENDORS=... ./acl_gemm [tuner: 0|1|2]
//   tuner 0 = none, 1 = CLTuner rapid, 2 = CLTuner normal (slower first run, best kernels)
#include "arm_compute/core/Types.h"
#include "arm_compute/runtime/CL/CLFunctions.h"
#include "arm_compute/runtime/CL/CLScheduler.h"
#include "arm_compute/runtime/CL/CLTuner.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace arm_compute;

static double time_it(IFunction &f, int reps) {
    f.run();
    CLScheduler::get().sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) f.run();
    CLScheduler::get().sync();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count() / reps;
}

static void fill(CLTensor &t, int kind) {
    t.map(true);
    const size_t n = t.info()->total_size();
    uint8_t *p = t.buffer();
    if (kind == 0) { float *f = (float *)p; for (size_t i = 0; i < n / 4; i++) f[i] = (rand() % 2000 - 1000) / 1000.0f; }
    else if (kind == 1) { uint16_t *h = (uint16_t *)p; for (size_t i = 0; i < n / 2; i++) h[i] = 0x3000 + (rand() % 0x400); }
    else { for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(rand() % 255); }
    t.unmap();
}

int main(int argc, char **argv) {
    const int tmode = argc > 1 ? atoi(argv[1]) : 1;
    CLTuner tuner(tmode > 0);
    if (tmode == 1) tuner.set_tuner_mode(CLTunerMode::RAPID);
    if (tmode == 2) tuner.set_tuner_mode(CLTunerMode::NORMAL);
    CLScheduler::get().default_init(tmode > 0 ? &tuner : nullptr);

    const int shapes[][3] = { // M (out features), K, N (tokens)
        { 3072, 1024, 512 }, { 1024, 3072, 512 }, { 2048, 1024, 128 }, { 1024, 1024, 16 }, { 3072, 1024, 94 } };
    printf("tuner mode %d\n", tmode);
    for (auto &s : shapes) {
        const int M = s[0], K = s[1], N = s[2];
        const double ops = 2.0 * M * N * K;
        // ACL TensorShape is (width, height): A = N x K -> (K, N); B = K x M -> (M, K); D = (M, N)
        for (int dt = 0; dt < 3; dt++) {
            CLTensor a, b, d;
            if (dt < 2) {
                DataType ty = dt == 0 ? DataType::F32 : DataType::F16;
                a.allocator()->init(TensorInfo(TensorShape(K, N), 1, ty));
                b.allocator()->init(TensorInfo(TensorShape(M, K), 1, ty));
                d.allocator()->init(TensorInfo(TensorShape(M, N), 1, ty));
                CLGEMM gemm;
                gemm.configure(&a, &b, nullptr, &d, 1.0f, 0.0f, GEMMInfo(false, false, true /* reshape_b_only_on_first_run */));
                a.allocator()->allocate(); b.allocator()->allocate(); d.allocator()->allocate();
                fill(a, dt); fill(b, dt);
                double t = time_it(gemm, 10);
                printf("M=%4d K=%4d N=%3d %-5s %8.2f ms %7.1f GOPS\n", M, K, N, dt == 0 ? "f32" : "f16", t * 1e3, ops / t * 1e-9);
            } else {
                a.allocator()->init(TensorInfo(TensorShape(K, N), 1, DataType::QASYMM8_SIGNED, QuantizationInfo(0.05f, 0)));
                b.allocator()->init(TensorInfo(TensorShape(M, K), 1, DataType::QASYMM8_SIGNED, QuantizationInfo(0.05f, 0)));
                d.allocator()->init(TensorInfo(TensorShape(M, N), 1, DataType::S32));
                CLGEMMLowpMatrixMultiplyCore gemm;
                gemm.configure(&a, &b, nullptr, &d, GEMMInfo(false, false, true));
                a.allocator()->allocate(); b.allocator()->allocate(); d.allocator()->allocate();
                fill(a, 2); fill(b, 2);
                double t = time_it(gemm, 10);
                printf("M=%4d K=%4d N=%3d %-5s %8.2f ms %7.1f GOPS\n", M, K, N, "int8", t * 1e3, ops / t * 1e-9);
            }
            fflush(stdout);
        }
    }
    return 0;
}
