# bench

Tools used to measure the patch on the Mali-G76.

## mmbench: Q8_0 matrix-multiply microbenchmark

Standalone OpenCL program that times three kernels from `mmq8.cl` on one
M×K Q8_0 weight matrix and N float tokens, and checks each result against a
CPU reference:

- `mm_q8_dot`: activations quantized to Q8_0, dot products with `arm_dot`
  (`cl_arm_integer_dot_product_int8`);
- `mm_q8_f32`: float activations, weights converted to float, FMA. This is the
  kernel the patch puts into ggml-opencl (as `kernel_mul_mm_q8_0_f32_mali`,
  R=2, T=8);
- `mm_q8_sg`: coalesced reads, 8 lanes per row, lanes reduced in local memory.

The weight layout is the SOA layout ggml-opencl uses for Q8_0: int8 quants
row-major, one half scale per block of 32.

```sh
gcc -O2 -o mmbench mmbench.c -lOpenCL -lm
OCL_ICD_VENDORS=/opt/mali-opencl-hybris/vendors ./mmbench mmq8.cl 3072 32 1024 2 8 5
#                                                          M    N  K    R T reps
```

R and T are the rows and tokens per work-item. `RG=8` (environment) sets the
rows per work-group for `mm_q8_sg`.

Mali-G76 MC4, r20p0, 806 MHz, M=3072 N=32 K=1024, R=2 T=8:

```
mm_q8_dot (+quant)   14.08 ms, 14.3 GOPS, rel. error 3.77e-03, mean cosine per token 0.999993
mm_q8_f32             9.30 ms, 21.6 GOPS, rel. error 1.41e-07, mean cosine per token 1.000000
mm_q8_sg (+quant)     9.53 ms, 21.1 GOPS, rel. error 3.77e-03, mean cosine per token 0.999993
```

The stock `kernel_mul_mm_q8_0_f32_l4_lm` reached about 3.7 GOPS on the same
GPU.

## embed_bench.py: end-to-end embedding speed and vectors

Talks to a running `llama-server --embedding --pooling last` with a
Qwen3-Embedding model. Queries get the model's query instruction; texts are
tokenized without special tokens, cut to 511 tokens and get EOS appended, as
in sentence-transformers. Needs Python 3 and numpy.

```sh
python3 embed_bench.py --url http://127.0.0.1:8080 --queries q.txt --docs d.txt --out gpu.npz --pid <server pid>
# {"queries": 57, "q_avg_s": 2.3, "docs": 10, "doc_avg_s": 17.6, "doc_avg_tokens": ..., "server_peak_rss_mb": 1832}
```

`q.txt` and `d.txt` hold one text per line, or a JSON list of strings.
`--pid` adds the server's peak RSS from `/proc/<pid>/status`.

## compare.py: cosine between two runs

```sh
python3 compare.py cpu.npz gpu.npz
# queries: mean 0.98xx min ... | docs: mean ... min ...
```

Run the same files once on the GPU (`-ngl 99`) and once on the CPU, or against
a float32 reference, to see how far the vectors drift.

Note: with `-ngl 0` llama.cpp may still offload large-batch ops to the GPU
backend. Use `--no-op-offload`, or a CPU-only build, for a clean CPU baseline.
