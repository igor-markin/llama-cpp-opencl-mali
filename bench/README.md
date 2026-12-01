# Mali microbenchmarks

`bench.c` measures, on the Mali GPU:

- peak fp32 FMA, fp16 FMA and int8 `arm_dot` throughput, and global read bandwidth;
- Q8_0 GEMM kernels on Qwen3-Embedding-0.6B shapes (K=1024/3072, M=1024..3072, N=16/128/512 tokens):
  - `base_mali.cl`: the kernel from the current patch (fp32 activations, 2 rows x 8 tokens);
  - `upstream_q8.cl`: stock llama.cpp `kernel_mul_mm_q8_0_f32_l4_lm` (local-memory tiles);
  - `mali.cl` `gemm_q8_i8`: int8 activations (quantized per 32, like KleidiAI) with `arm_dot`, weights kept in registers, RM x RN block per work-item;
  - `mali_f16.cl` `gemm_q8_f16`: weights dequantized to fp16, fp16 activations.

Each variant is checked against a CPU reference (`err` = relative L2 error).

```sh
sh run.sh          # all
sh run.sh peaks    # only peaks
sh run.sh gemm     # only GEMMs
```
