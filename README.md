# llama-cpp-opencl-mali

A patch for the OpenCL backend of [llama.cpp](https://github.com/ggml-org/llama.cpp)
(ggml-opencl) that makes it run on **ARM Mali** GPUs. Upstream supports only
Adreno and Intel GPUs. Developed and tested on a Mali-G76 MC4 (driver r20p0)
in a Xiaomi Redmi Note 8 Pro running Ubuntu Touch, with the
[mali-opencl-hybris](https://github.com/igor-markin/mali-opencl-hybris) shim
giving glibc programs access to the Android OpenCL driver.

Base commit: [`441d045`](https://github.com/ggml-org/llama.cpp/commit/441d0459869d534e94919e61c2193b4b7e8ef4a4)
(2026-12-01). Only `ggml/src/ggml-opencl/ggml-opencl.cpp` is changed.

**Status: experimental.** Current version: `llama-cpp-opencl-mali-441d045-v5.patch`
(full patch against `441d045`; `v4-to-v5.diff` is the step from v4). The patch
produces correct results on Mali. On this phone v5 is about 1.8–1.9× slower than the
CPU with KleidiAI, but runs much cooler and leaves the CPU free
(see [Results](#results)). Earlier versions are kept for reference.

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
- **v2–v3: Mali GEMM kernels** (`kernel_mali_*`). No local memory (it is
  emulated in global memory on Bifrost), accumulators in explicit scalar
  registers (arrays and wide vectors spill on r20p0). Activations are quantized
  to int8 per block of 32, like KleidiAI, and multiplied with `arm_dot`
  (`GGML_OPENCL_MALI_MM=i8x`), or converted to fp16 (`f16`). Own attention
  kernel for the f16/f32 KQ and KQV products with GQA broadcast (`att2`).
- **v4: repacked Q8_0 weights.** At load time every `blk.*` Q8_0 weight is
  repacked in place the way ARM Compute Library reshapes its right-hand
  matrix: groups of 4 rows, each 16-byte K slice of the 4 rows contiguous,
  neighbouring groups interleaved in pairs. `kernel_mali_mm_q8_rs` computes
  4 rows × 2 tokens per work-item with a 2×16 work-group: 141–148 GOPS
  instead of ~60. `get_tensor` undoes the repack, so the CPU can still read
  the weights. `GGML_OPENCL_MALI_RS=0` turns it off,
  `GGML_OPENCL_MALI_RS_LWS=AxB` sets the work-group, attention uses 4×4
  (`GGML_OPENCL_MALI_ATT_LWS`).
- **v5: fp16 attention.** The KQ and KQV products convert Q (or the softmax
  output) to fp16 first and multiply in fp16 by 8, summing in float
  (`kernel_mali_att3_f16`, 4×4 per work-item, work-group 2×16): about 80 GOPS
  instead of ~20–25. `GGML_OPENCL_MALI_ATT=2` returns to the v4 kernel.
  One-token Q8_0 products go to the GPU only for repacked weights.
- **Profiling.** With `GGML_OPENCL_PROFILING=ON`, falls back to
  `CL_PROFILING_COMMAND_END` when `COMMAND_COMPLETE` is unsupported (-30).
- **Diagnostics.** On an enqueue error Mali logs the kernel name, global and
  local sizes, and the op.

## Build

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 441d0459869d534e94919e61c2193b4b7e8ef4a4
git apply /path/to/llama-cpp-opencl-mali-441d045-v5.patch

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

These are for the first patch; v3 passed 740/740 MUL_MAT cases. v4 only
repacks weights named `blk.*`, so the default test run does not reach it. With
`GGML_OPENCL_MALI_RS_ALL=1` (repack every eligible Q8_0 tensor) the first 138
MUL_MAT cases pass, then a case with a strided view of the weights stops on an
assert: v4 refuses such views instead of computing them wrong. Model weights
are never views.

Other types and ops either are not supported on Mali (they run on the CPU) or
were not checked. Known failures: `FLASH_ATTN_EXT`, and 9 of 690 `ROPE`
cases (f16 input, NeoX mode). The embedding model uses f32 ROPE, which passes.

## Results

Qwen3-Embedding-0.6B Q8_0, `llama-server --embedding --pooling last`, same
phone, 57 queries and 10 document chunks (282 tokens on average). The CPU
column is the same model on the CPU with KleidiAI (8 threads).

| | first kernel (`MALI_MM=f32`) | v3 (i8x) | v4 | v5 | CPU + KleidiAI |
|---|---|---|---|---|---|
| Query | 1.81 s | 0.67 s | 0.37 s | **0.32 s** | 0.17 s |
| Document chunk | 16.5 s | 6.9 s | 3.3 s | **2.6 s** | 1.4 s |
| Q8_0 matrix multiply | ~20 GOPS | ~60 GOPS | ~145 GOPS | ~145 GOPS | ~155 GOPS |
| Attention products | | ~20 GOPS | ~20–25 GOPS | ~80 GOPS | |
| Server RAM | 1832 MB¹ | | 1703 MB | 1759 MB | 1381 MB |
| Peak SoC temperature | 46 °C¹ | | 47 °C | 54 °C | 83 °C |

¹ First patch release, measured on a slightly different set (query 2.3 s, chunk 17.6 s there).

Vectors: v5 is at cosine ≥ 0.9992 to v4 (fp16 attention). v4 matches v3 exactly (cosine 1.0000) and the first kernel, which kept
float32 activations, at 0.9995 (queries) and 0.9996 (chunks). The first patch
was 0.9996 to an fp32 reference; KleidiAI on the CPU was 0.984.

Why the first patch was slow: its kernels were written for Adreno. On Mali
they were bound by loads and by register spills, and the attention products
spilled 128 registers of accumulators. The GPU itself is fast: fp16 FMA
reaches 492 GOPS and int8 `arm_dot` 457. ARM Compute Library gets up to
246 GOPS (int8, no block scales) and 194 (f16) on our shapes; v4 reaches about
60% of that with Q8_0 block scales.

## Benchmarks

The microbenchmark for the Q8_0 kernels and the scripts behind the numbers
above are in [bench/](bench/).

## License

MIT, see [LICENSE](LICENSE). llama.cpp is also MIT-licensed:
Copyright (c) 2023-2026 The ggml authors.
