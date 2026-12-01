# llama-cpp-opencl-mali

A patch for the OpenCL backend of [llama.cpp](https://github.com/ggml-org/llama.cpp)
(ggml-opencl) that makes it run on **ARM Mali** GPUs. Upstream supports only
Adreno and Intel GPUs. Developed and tested on a Mali-G76 MC4 (driver r20p0)
in a Xiaomi Redmi Note 8 Pro running Ubuntu Touch, with the
[mali-opencl-hybris](https://github.com/igor-markin/mali-opencl-hybris) shim
giving glibc programs access to the Android OpenCL driver.

Base commit: [`441d045`](https://github.com/ggml-org/llama.cpp/commit/441d0459869d534e94919e61c2193b4b7e8ef4a4)
(2026-12-01). Only `ggml/src/ggml-opencl/ggml-opencl.cpp` is changed.

**Status: experimental.** The patch produces correct results on Mali, but on
this phone the GPU is slower than the CPU (see [Results](#results)).

## What the patch changes

- Detects Mali devices as a separate GPU family (`GPU_FAMILY::MALI`).
- **Soft-fails kernel builds on Mali.** Programs that do not compile on the
  driver leave their kernels null instead of aborting, and the ops stay on the
  CPU. `GGML_OPENCL_MALI_PROGRAMS=name1,name2` builds only programs whose
  source mentions one of the names, to cut startup time.
- **Subgroup workaround.** On r20p0 a kernel with two `sub_group_reduce_add`
  calls fails `clCreateKernel` with `CL_OUT_OF_HOST_MEMORY`. Every program
  gets a prelude that calls the builtins through non-inlined wrappers.
- **Work-group sizes.** Subgroup size 8 for the norm and softmax kernels.
  The work-group doubling loops no longer overshoot the device limit
  (512 > 384 broke `set_rows`). r20p0 has no non-uniform work-groups, so when
  the global size is not a multiple of the local one the local size is left
  to the driver.
- **MUL_MAT routing.** On Mali only f32, f16 and Q8_0 weights with f32
  activations go to the GPU, for K % 16 == 0 and more than one token. The
  `mul_mv` kernels need `sub_group_shuffle`/`N_SIMDWIDTH`, which the driver
  lacks, so matrix-vector products stay on the CPU.
- **New Q8_0 × F32 GEMM kernel for Mali** (`kernel_mul_mm_q8_0_f32_mali`):
  2 rows × 8 tokens per work-item, no local memory. On a 3072×1024×32 product
  it runs at about 22 GOPS, about 6× the stock tiled `mul_mm_q8_0_f32_l4_lm`
  kernel (3.7 GOPS) on the same GPU.
- **Profiling.** With `GGML_OPENCL_PROFILING=ON`, falls back to
  `CL_PROFILING_COMMAND_END` when `COMMAND_COMPLETE` is unsupported (-30).
- **Diagnostics.** On an enqueue error Mali logs the kernel name, global and
  local sizes, and the op.

## Build

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 441d0459869d534e94919e61c2193b4b7e8ef4a4
git apply /path/to/llama-cpp-opencl-mali-441d045.patch

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF \
  -DGGML_CPU_KLEIDIAI=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --target llama-server llama-embedding -j8
```

Built natively on the phone (Ubuntu 24.04, gcc 13, cmake 3.28) with the
OpenCL headers and `ocl-icd-opencl-dev`.

## Run

```sh
export OCL_ICD_VENDORS=/opt/mali-opencl-hybris/vendors   # see mali-opencl-hybris
./build/bin/llama-server -m model-Q8_0.gguf -ngl 99 --flash-attn off ...
```

Flash attention must stay off: its prefill kernels fail with -54 on r20p0.

## Tests

`test-backend-ops -b GPUOpenCL` on the Mali-G76, for the ops used by
Qwen3-Embedding-0.6B:

| Op | Result |
|---|---|
| MUL_MAT (f32, f16, q8_0) | 316/316 |
| SOFT_MAX | 241/241 |
| SET_ROWS | 67/67 |
| SWIGLU | 24/24 |
| CPY | 149/149 |
| MUL | 94/94 |
| CONT | 85/85 |
| NORM | 61/61 |
| GET_ROWS | 40/40 |
| RMS_NORM | 35/35 |
| DUP | 7/7 |
| SCALE | 4/4 |

Other types and ops either are not supported on Mali (they run on the CPU) or
were not checked. Known failures: `FLASH_ATTN_EXT`, and 9 of 690 `ROPE`
cases (f16 input, NeoX mode). The embedding model uses f32 ROPE, which passes.

## Results

Qwen3-Embedding-0.6B Q8_0, `llama-server --embedding --pooling last`, same
phone. The CPU column is the same model on the CPU with KleidiAI (8 threads).

| | GPU (this patch) | CPU + KleidiAI |
|---|---|---|
| Query | 2.3 s | 0.17 s |
| Document chunk (up to 512 tokens) | 17.6 s | 1.4 s |
| Server RAM | 1832 MB | 1381 MB |
| Peak SoC temperature | 46 °C | 83 °C |
| Cosine to fp32 reference (queries) | 0.9996 | 0.984 |

The GPU is about 12× slower on this phone. The matrix multiply reaches about
20 GOPS on the Mali-G76 MC4 at 806 MHz, while the CPU (2× Cortex-A76 +
6× Cortex-A55) with KleidiAI reaches about 155. The GPU result is closer to fp32 because it keeps
activations in float32, while KleidiAI quantizes them to int8. The GPU path
also runs much cooler.

The GPU set was smaller: 57 queries, 100 titles and 10 of the 80 chunks.

## Benchmarks

The microbenchmark for the Q8_0 kernels and the scripts behind the numbers
above are in [bench/](bench/).

## License

MIT, see [LICENSE](LICENSE). llama.cpp is also MIT-licensed:
Copyright (c) 2023-2026 The ggml authors.
